"""Trains and evaluates the learned M3 ranker (LightGBM LambdaRank) and writes the model files.

Run from backend/scoring (needs the `ml` extra):
    uv sync --extra ml
    uv run python tools/train_ranker.py                      # all three class modes, default sizes
    uv run python tools/train_ranker.py --modes inter --train 1500 --test 800

For each class mode (matric, inter, university) it:
1. generates synthetic students and a simulated counsellor panel (tools/ml_synth.py: a pipeline test, not
   evidence) and builds one row per (student, candidate path) with ranker.build_matrix, the same function the
   recommender uses at serving time;
2. runs a 5-fold cross-validation grouped by student (no student is in both the training and the scoring part);
3. trains the final model on all training students and scores it on fresh students against an independent
   draw of the panel's labels: NDCG@3, top-3 overlap and top-1 hit rate, for the model and for the congruence
   baseline, with a paired bootstrap 95% interval on the NDCG@3 difference (V5);
4. runs the fairness check (V6): the gap in the rate of a STEM first choice between two groups of students who
   have matched interest and ability scores (the groups here are random, so it tests the pipeline, not people);
5. saves models/ranker_<mode>.txt, adds the model to models/ranker_manifest.json and writes the evaluation
   report (models/ranker_eval.json and models/RANKER_EVAL.md).

A model is written with `promoted: false`. The promotion rule in scoring.json (NDCG@3 up by at least .05 with a
confidence interval above 0, and the fairness checks) is evaluated and reported, but a model trained on
synthetic labels is never promoted: that needs the real counsellor panel's labels (see docs/architecture/ML_RANKER.md).
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ml_synth as ms

from rahyaab_scoring import congruence
from rahyaab_scoring import ranker as rk

ROOT = Path(__file__).resolve().parents[3]
FRAMEWORKS = ROOT / "design" / "game" / "frameworks"
DEFAULT_OUT = Path(__file__).resolve().parents[1] / "models"
PANEL_SEED = 79
TRAIN_DRAW, EVAL_DRAW = (
    1,
    2,
)  # two independent noise draws of the same panel: train on one, score on the other
PROMOTION_MIN_GAIN = 0.05  # scoring.json m3_recommender.promotion_rule
FAIRNESS_MAX_GAP = 0.10  # scoring.json fairness.stem_top1_rate_gap_max
BLOCKER = (
    "trained on synthetic students and a simulated panel; needs the real counsellor panel labels (V5) and "
    "pilot data before it can replace congruence (scoring.json promotion_rule)"
)


def lgb_params(seed: int, max_label: int = 9, **overrides: Any) -> dict[str, Any]:
    """LightGBM settings. `max_label` is the largest Borda label (3 per rater); `overrides` replace any setting."""
    params: dict[str, Any] = {
        "objective": "lambdarank",
        "metric": "ndcg",
        "ndcg_eval_at": [3],
        "label_gain": list(range(max_label + 1)),  # linear gain: the label is a Borda sum
        "lambdarank_truncation_level": 10,
        "learning_rate": 0.05,
        "num_leaves": 15,
        "min_data_in_leaf": 40,
        "feature_fraction": 0.8,
        "bagging_fraction": 0.8,
        "bagging_freq": 1,
        "lambda_l2": 1.0,
        "monotone_constraints": list(rk.MONOTONE),
        "monotone_constraints_method": "intermediate",
        "seed": seed,
        "deterministic": True,
        "force_row_wise": True,
        "num_threads": 1,
        "verbosity": -1,
    }
    return {**params, **overrides}


# ------------------------------------------------------------------------------------------------ data
def matrix(cases: Sequence[ms.Case]) -> tuple[np.ndarray, list[int]]:
    """Stacked feature rows for the cases and the number of paths of each (the LambdaRank group sizes)."""
    blocks = [rk.build_matrix(c.student, c.paths) for c in cases]
    return np.vstack(blocks), [len(c.paths) for c in cases]


def labels(cases: Sequence[ms.Case], panel: ms.Panel, draw: int) -> list[list[int]]:
    return [panel.relevance(c, draw) for c in cases]


def fit(
    cases: Sequence[ms.Case], rel: list[list[int]], rounds: int, seed: int, **overrides: Any
) -> lgb.Booster:
    x, sizes = matrix(cases)
    y = np.asarray([v for r in rel for v in r], dtype=np.float64)
    data = lgb.Dataset(x, label=y, group=sizes, feature_name=list(rk.FEATURE_NAMES), free_raw_data=False)
    max_label = max((v for r in rel for v in r), default=0)
    params = lgb_params(seed, max(9, max_label), **overrides)
    return lgb.train(params, data, num_boost_round=rounds)


# ------------------------------------------------------------------------------------------------ metrics
def ndcg3(order: Sequence[int], rel: Sequence[int]) -> float:
    gains = [rel[i] for i in order[:3]]
    dcg = sum(g / math.log2(k + 2) for k, g in enumerate(gains))
    ideal = sorted(rel, reverse=True)[:3]
    idcg = sum(g / math.log2(k + 2) for k, g in enumerate(ideal))
    return dcg / idcg if idcg > 0 else 1.0


def order_from_scores(case: ms.Case, scores: Sequence[float]) -> list[int]:
    """Path indices, best first. Same tie rule as the recommender: rounded score, then path id."""
    return sorted(range(len(case.paths)), key=lambda i: (-round(scores[i], 10), case.paths[i].path_id))


def baseline_order(case: ms.Case, min_diff: float) -> list[int]:
    fits = [
        congruence.path_fit(
            p.path_id,
            case.student.theta,
            p.riasec,
            case.student.ability,
            p.abilities,
            case.student.marks,
            p.subjects,
            min_diff,
        )
        for p in case.paths
    ]
    ranked = [f.path_id for f in congruence.rank(fits, top=len(fits))]
    pos = {p.path_id: i for i, p in enumerate(case.paths)}
    return [pos[pid] for pid in ranked]


def panel_top3(case: ms.Case, rel: Sequence[int], consensus: dict[str, float]) -> set[int]:
    idx = sorted(range(len(case.paths)), key=lambda i: (-rel[i], -consensus[case.paths[i].path_id], i))
    return set(idx[:3])


def per_case_metrics(
    cases: Sequence[ms.Case],
    orders: Sequence[Sequence[int]],
    rel: Sequence[Sequence[int]],
    panel: ms.Panel,
) -> dict[str, np.ndarray]:
    ndcg, overlap, hit = [], [], []
    for c, order, r in zip(cases, orders, rel, strict=True):
        top = panel_top3(c, r, panel.consensus(c))
        ndcg.append(ndcg3(order, r))
        overlap.append(len(set(order[:3]) & top) / 3.0)
        hit.append(1.0 if order[0] in top else 0.0)
    return {"ndcg3": np.asarray(ndcg), "overlap3": np.asarray(overlap), "top1_hit": np.asarray(hit)}


def bootstrap_ci(diffs: np.ndarray, seed: int, resamples: int = 2000) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    means = diffs[rng.integers(0, len(diffs), size=(resamples, len(diffs)))].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)


def _stem_strata(cases: Sequence[ms.Case]) -> np.ndarray:
    """Matched strata: quintile of the student's R+I interest x tertile of mean measured ability (or none)."""
    stem_interest = []
    ability = []
    for c in cases:
        phi = dict(zip(congruence.RIASEC, congruence.student_profile(c.student.theta), strict=True))
        stem_interest.append((phi["R"] + phi["I"]) / 2.0)
        measured = [v for v in c.student.ability.values() if v is not None]
        ability.append(sum(congruence.phi(v) for v in measured) / len(measured) if measured else math.nan)
    si, ab = np.asarray(stem_interest), np.asarray(ability)
    si_bin = np.digitize(si, np.quantile(si, [0.2, 0.4, 0.6, 0.8]))
    ab_bin = np.full(len(ab), 3)
    ok = ~np.isnan(ab)
    ab_bin[ok] = np.digitize(ab[ok], np.quantile(ab[ok], [1 / 3, 2 / 3]))
    return si_bin * 4 + ab_bin


def stem_gap(cases: Sequence[ms.Case], first_choice: Sequence[str], seed: int) -> dict[str, Any]:
    """Gap in the STEM-first-choice rate between group 1 and group 0 at matched interest and ability."""
    strata = _stem_strata(cases)
    group = np.asarray([c.gender for c in cases])
    stem = np.asarray([1.0 if pid in ms.STEM_PATHS else 0.0 for pid in first_choice])

    def gap(idx: np.ndarray) -> float:
        num, den = 0.0, 0
        for s in np.unique(strata[idx]):
            m = idx[strata[idx] == s]
            a, b = m[group[m] == 0], m[group[m] == 1]
            if len(a) >= 5 and len(b) >= 5:
                num += len(m) * (stem[b].mean() - stem[a].mean())
                den += len(m)
        return num / den if den else 0.0

    everyone = np.arange(len(cases))
    rng = np.random.default_rng(seed)
    boots = [gap(rng.integers(0, len(cases), size=len(cases))) for _ in range(300)]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    g = gap(everyone)
    return {
        "gap": round(g, 4),
        "ci95": [round(float(lo), 4), round(float(hi), 4)],
        "passes": bool(abs(g) <= FAIRNESS_MAX_GAP),
    }


# ------------------------------------------------------------------------------------------------ one mode
def train_mode(
    mode: str,
    *,
    n_train: int,
    n_test: int,
    seed: int,
    rounds: int,
    folds: int,
    out_dir: Path,
    version: str,
    streams: Any,
    scoring: Any,
) -> dict[str, Any]:
    min_diff = float(scoring["m3_recommender"]["congruence"]["min_differentiation"]["value"])
    panel = ms.Panel(PANEL_SEED)
    train = ms.generate(mode, n_train, seed, streams, scoring)
    test = ms.generate(mode, n_test, seed + 1, streams, scoring)
    train_rel, train_eval_rel = labels(train, panel, TRAIN_DRAW), labels(train, panel, EVAL_DRAW)

    # 1) cross-validation grouped by student
    cv_model, cv_base = [], []
    for k in range(folds):
        tr = [i for i in range(len(train)) if i % folds != k]
        te = [i for i in range(len(train)) if i % folds == k]
        booster = fit([train[i] for i in tr], [train_rel[i] for i in tr], rounds, seed)
        held = [train[i] for i in te]
        x, sizes = matrix(held)
        pred, start = booster.predict(x, num_threads=1), 0
        orders = []
        for c, n in zip(held, sizes, strict=True):
            orders.append(order_from_scores(c, pred[start : start + n]))
            start += n
        rels = [train_eval_rel[i] for i in te]
        cv_model.append(per_case_metrics(held, orders, rels, panel)["ndcg3"].mean())
        cv_base.append(
            per_case_metrics(held, [baseline_order(c, min_diff) for c in held], rels, panel)["ndcg3"].mean()
        )

    # 2) final model, saved, reloaded through the serving path, scored on fresh students
    booster = fit(train, train_rel, rounds, seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    model_file = f"ranker_{mode}.txt"
    booster.save_model(str(out_dir / model_file))
    entry = {
        "model_id": f"m3-lgbm-lambdarank-{mode}-{version}",
        "kind": "ranker",
        "class_mode": mode,
        "file": model_file,
        "sha256": rk.file_sha256(out_dir / model_file),
        "promoted": False,
        "promotion_blocker": BLOCKER,
        "trained_on": "synthetic",
        "n_train_students": n_train,
        "seed": seed,
        "rounds": rounds,
        "lightgbm_version": lgb.__version__,
        "eval_report": "ranker_eval.json",
    }
    update_manifest(out_dir, mode, entry)
    served, why = rk.try_load(mode, out_dir, require_promoted=False)
    if served is None:
        raise RuntimeError(f"the model just written does not load: {why}")

    test_rel = labels(test, panel, EVAL_DRAW)
    x, sizes = matrix(test)
    batch = booster.predict(x, num_threads=1)
    orders, parity, start, firsts = [], 0.0, 0, []
    for c, n in zip(test, sizes, strict=True):
        via_serving = served.score(c.student, c.paths)
        parity = max(parity, float(np.max(np.abs(np.asarray(via_serving) - batch[start : start + n]))))
        orders.append(order_from_scores(c, via_serving))
        firsts.append(c.paths[orders[-1][0]].path_id)
        start += n
    base_orders = [baseline_order(c, min_diff) for c in test]
    # Ceiling: the panel's own noiseless opinion scored against the same noisy labels. Nothing can do better
    # than this on average, so it shows how much of the possible gain a model has taken.
    oracle_orders = []
    for c in test:
        consensus = panel.consensus(c)
        oracle_orders.append(order_from_scores(c, [consensus[p.path_id] for p in c.paths]))
    oracle = per_case_metrics(test, oracle_orders, test_rel, panel)
    m_model = per_case_metrics(test, orders, test_rel, panel)
    m_base = per_case_metrics(test, base_orders, test_rel, panel)
    diffs = m_model["ndcg3"] - m_base["ndcg3"]
    lo, hi = bootstrap_ci(diffs, seed)
    fair_model = stem_gap(test, firsts, seed)
    fair_base = stem_gap(test, [c.paths[o[0]].path_id for c, o in zip(test, base_orders, strict=True)], seed)
    meets = bool(diffs.mean() >= PROMOTION_MIN_GAIN and lo > 0 and fair_model["passes"])

    by_kind = {}
    for kind, _ in ms.KINDS:
        idx = np.asarray([i for i, c in enumerate(test) if c.kind == kind])
        if len(idx):
            by_kind[kind] = {
                "n": len(idx),
                "ndcg3_model": round(float(m_model["ndcg3"][idx].mean()), 4),
                "ndcg3_congruence": round(float(m_base["ndcg3"][idx].mean()), 4),
            }
    gain = booster.feature_importance(importance_type="gain")
    top_features = sorted(zip(rk.FEATURE_NAMES, gain, strict=True), key=lambda kv: -kv[1])[:10]
    total = float(gain.sum()) or 1.0
    return {
        "mode": mode,
        "model_id": entry["model_id"],
        "data": "synthetic students + simulated counsellor panel (pipeline test, not evidence)",
        "n_train": n_train,
        "n_test": n_test,
        "mean_candidate_paths": round(float(np.mean(sizes)), 2),
        "cv": {
            "folds": folds,
            "ndcg3_model_mean": round(float(np.mean(cv_model)), 4),
            "ndcg3_model_sd": round(float(np.std(cv_model)), 4),
            "ndcg3_congruence_mean": round(float(np.mean(cv_base)), 4),
            "ndcg3_congruence_sd": round(float(np.std(cv_base)), 4),
        },
        "test": {
            "ndcg3_model": round(float(m_model["ndcg3"].mean()), 4),
            "ndcg3_congruence": round(float(m_base["ndcg3"].mean()), 4),
            "ndcg3_ceiling_panel_consensus": round(float(oracle["ndcg3"].mean()), 4),
            "ndcg3_gain": round(float(diffs.mean()), 4),
            "ndcg3_gain_ci95": [round(lo, 4), round(hi, 4)],
            "overlap3_model": round(float(m_model["overlap3"].mean()), 4),
            "overlap3_congruence": round(float(m_base["overlap3"].mean()), 4),
            "top1_hit_model": round(float(m_model["top1_hit"].mean()), 4),
            "top1_hit_congruence": round(float(m_base["top1_hit"].mean()), 4),
            "serving_parity_max_abs_diff": parity,
        },
        "by_persona": by_kind,
        "fairness_stem_top1_gap": {
            "model": fair_model,
            "congruence": fair_base,
            "max_allowed": FAIRNESS_MAX_GAP,
        },
        "top_features_by_gain": [[n, round(g / total, 4)] for n, g in top_features],
        "promotion": {
            "rule": f"NDCG@3 gain >= {PROMOTION_MIN_GAIN}, 95% CI above 0, fairness gap <= {FAIRNESS_MAX_GAP}",
            "meets_rule_on_synthetic_data": meets,
            "promoted": False,
            "blocker": BLOCKER,
        },
    }


def update_manifest(out_dir: Path, mode: str, entry: dict[str, Any]) -> None:
    path = out_dir / rk.MANIFEST_NAME
    old: dict[str, Any] = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    same = old.get("feature_version") == rk.FEATURE_VERSION and old.get("features") == list(rk.FEATURE_NAMES)
    models = dict(old.get("models", {})) if same else {}
    models[mode] = entry
    doc = {
        "schema": 1,
        "feature_version": rk.FEATURE_VERSION,
        "features": list(rk.FEATURE_NAMES),
        "feature_groups": rk.FEATURE_GROUP,
        "monotone_constraints": dict(zip(rk.FEATURE_NAMES, rk.MONOTONE, strict=True)),
        "models": dict(sorted(models.items())),
    }
    path.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")


def write_reports(out_dir: Path, report: dict[str, Any]) -> None:
    path = out_dir / "ranker_eval.json"
    old = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {"modes": {}}
    old["modes"].update(report)
    old["note"] = (
        "Synthetic students and a simulated counsellor panel: a pipeline test, NOT evidence of real-world "
        "accuracy. Re-run on the real panel labels (V5) before any claim."
    )
    path.write_text(json.dumps(old, indent=1) + "\n", encoding="utf-8")
    lines = [
        "# Learned ranker: evaluation report",
        "",
        "> **Synthetic data.** Students and counsellors are simulated (`tools/ml_synth.py`). These numbers show the",
        "> pipeline works; they say nothing about real students or real counsellors. No model here is promoted.",
        "",
        (
            "| Mode | Candidate paths | NDCG@3 model | NDCG@3 congruence | Ceiling | Gain (95% CI) | "
            "Top-1 hit model / congruence | STEM gap model | Meets rule on synthetic |"
        ),
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for mode, r in sorted(old["modes"].items()):
        t = r["test"]
        lines.append(
            f"| {mode} | {r['mean_candidate_paths']} | {t['ndcg3_model']} | {t['ndcg3_congruence']} | "
            f"{t['ndcg3_ceiling_panel_consensus']} | {t['ndcg3_gain']} ({t['ndcg3_gain_ci95'][0]} to {t['ndcg3_gain_ci95'][1]}) | "
            f"{t['top1_hit_model']} / {t['top1_hit_congruence']} | "
            f"{r['fairness_stem_top1_gap']['model']['gap']} | {r['promotion']['meets_rule_on_synthetic_data']} |"
        )
    lines += ["", "Cross-validation (grouped by student), NDCG@3:", ""]
    for mode, r in sorted(old["modes"].items()):
        c = r["cv"]
        lines.append(
            f"- {mode}: model {c['ndcg3_model_mean']} (sd {c['ndcg3_model_sd']}), congruence "
            f"{c['ndcg3_congruence_mean']} (sd {c['ndcg3_congruence_sd']}), {c['folds']} folds"
        )
    (out_dir / "RANKER_EVAL.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--modes", nargs="+", default=list(ms.MODES), choices=list(ms.MODES))
    ap.add_argument("--train", type=int, default=3000, help="synthetic students to train on, per mode")
    ap.add_argument("--test", type=int, default=1500, help="fresh synthetic students to score on, per mode")
    ap.add_argument("--rounds", type=int, default=300)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument(
        "--version", default="2026.12.0", help="model version label (kept out of the clock on purpose)"
    )
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()
    random.seed(args.seed)
    streams = json.loads((FRAMEWORKS / "streams.json").read_text(encoding="utf-8"))
    scoring = json.loads((FRAMEWORKS / "scoring.json").read_text(encoding="utf-8"))
    report: dict[str, Any] = {}
    for mode in args.modes:
        r = train_mode(
            mode, n_train=args.train, n_test=args.test, seed=args.seed, rounds=args.rounds, folds=args.folds,
            out_dir=args.out, version=args.version, streams=streams, scoring=scoring,
        )  # fmt: skip
        report[mode] = r
        t = r["test"]
        print(
            f"{mode:<10} NDCG@3 model {t['ndcg3_model']:.4f} vs congruence {t['ndcg3_congruence']:.4f} "
            f"(gain {t['ndcg3_gain']:+.4f}, CI {t['ndcg3_gain_ci95']}), top-1 hit {t['top1_hit_model']:.3f} vs "
            f"{t['top1_hit_congruence']:.3f}, STEM gap {r['fairness_stem_top1_gap']['model']['gap']:+.3f}, "
            f"meets rule on synthetic: {r['promotion']['meets_rule_on_synthetic_data']}"
        )
    write_reports(args.out, report)
    print(f"wrote models and reports to {args.out}")


if __name__ == "__main__":
    main()
