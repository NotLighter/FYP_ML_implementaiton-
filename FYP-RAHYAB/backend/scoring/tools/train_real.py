"""Trains and evaluates the learned ranker on the REAL counsellor panel's labels (V5).

Run from backend/scoring (needs the `ml` extra), with the panel_label export:
    uv run python tools/train_real.py --labels panel_label_export.json
    uv run python tools/train_real.py --labels labels.csv --modes inter university --repeats 10

With 100 to 150 vignettes there are only about 30 to 60 per class mode, so there is no separate test set:
the evaluation is repeated K-fold cross-validation, where every vignette is scored by models that never saw it,
then compared with the congruence ranking on the same vignettes (NDCG@3, top-3 overlap, a paired bootstrap 95%
interval on the NDCG@3 gain). The panel's own agreement (how much its raters overlap) is printed too: if the
raters barely agree with each other, no ranker can match them, and the labels are the problem, not the model.

The model is saved to models_panel/ (not models/, so the synthetic models are not overwritten) with
`trained_on: panel` and `promoted: false`. Promotion stays a human decision: read the report, run the fairness
check on consented demographics (V6, not done here: vignettes carry no group labels), then set `promoted: true`.
See docs/architecture/ML_RANKER.md.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ml_synth as ms
import real_labels as rl
import train_ranker as tr

from rahyaab_scoring import ranker as rk

DEFAULT_OUT = Path(__file__).resolve().parents[1] / "models_panel"
MIN_VIGNETTES = 20  # below this a cross-validation says nothing


def top3_overlap(order: list[int], rel: list[int], cases_paths: list[str]) -> float:
    """Share of the panel's top 3 (by Borda points, ties by path id) that the ranking also puts in its top 3."""
    panel = sorted(range(len(rel)), key=lambda i: (-rel[i], cases_paths[i]))[:3]
    return len(set(order[:3]) & set(panel)) / 3.0


def cross_validate(
    cases: list[ms.Case],
    rel: list[list[int]],
    *,
    rounds: int,
    folds: int,
    repeats: int,
    seed: int,
    **overrides: Any,
) -> np.ndarray:
    """Per-vignette NDCG@3 of out-of-fold predictions, averaged over the repeats."""
    total = np.zeros(len(cases))
    for r in range(repeats):
        order = list(range(len(cases)))
        random.Random(seed + r).shuffle(order)
        for k in range(folds):
            held = sorted(order[k::folds])
            kept = [i for i in range(len(cases)) if i not in set(held)]
            booster = tr.fit([cases[i] for i in kept], [rel[i] for i in kept], rounds, seed + r, **overrides)
            x, sizes = tr.matrix([cases[i] for i in held])
            pred, start = booster.predict(x, num_threads=1), 0
            for i, n in zip(held, sizes, strict=True):
                total[i] += tr.ndcg3(tr.order_from_scores(cases[i], pred[start : start + n]), rel[i])
                start += n
    return total / repeats


def train_panel_mode(
    data: rl.Dataset, scoring: Any, *, rounds: int, folds: int, repeats: int, seed: int,
    out_dir: Path, version: str, **overrides: Any,
) -> dict[str, Any]:  # fmt: skip
    min_diff = float(scoring["m3_recommender"]["congruence"]["min_differentiation"]["value"])
    cases, rel = data.cases, data.relevance
    model = cross_validate(cases, rel, rounds=rounds, folds=folds, repeats=repeats, seed=seed, **overrides)
    base_orders = [tr.baseline_order(c, min_diff) for c in cases]
    base = np.asarray([tr.ndcg3(o, r) for o, r in zip(base_orders, rel, strict=True)])
    diffs = model - base
    lo, hi = tr.bootstrap_ci(diffs, seed)
    overlap_base = float(
        np.mean(
            [
                top3_overlap(o, r, [p.path_id for p in c.paths])
                for o, r, c in zip(base_orders, rel, cases, strict=True)
            ]
        )
    )

    booster = tr.fit(cases, rel, rounds, seed, **overrides)
    out_dir.mkdir(parents=True, exist_ok=True)
    name = f"ranker_{data.mode}.txt"
    booster.save_model(str(out_dir / name))
    entry = {
        "model_id": f"m3-lgbm-lambdarank-{data.mode}-panel-{version}",
        "kind": "ranker",
        "class_mode": data.mode,
        "file": name,
        "sha256": rk.file_sha256(out_dir / name),
        "promoted": False,
        "promotion_blocker": "promotion is a manual decision: review this evaluation and run the fairness check (V6)",
        "trained_on": "panel",
        "n_train_students": len(cases),
        "seed": seed,
        "rounds": rounds,
        "lightgbm_version": lgb.__version__,
        "eval_report": "ranker_eval_panel.json",
    }
    tr.update_manifest(out_dir, data.mode, entry)
    gain = float(diffs.mean())
    return {
        "mode": data.mode,
        "model_id": entry["model_id"],
        "data": "real counsellor panel labels on the vignette set",
        "n_vignettes": len(cases),
        "raters_per_vignette_mean": round(float(np.mean(data.raters)), 2),
        "rater_agreement_top3_overlap": None if data.agreement is None else round(data.agreement, 4),
        "skipped_label_rows": data.skipped_rows,
        "settings": {"rounds": rounds, "folds": folds, "repeats": repeats, **overrides},
        "cv": {
            "ndcg3_model": round(float(model.mean()), 4),
            "ndcg3_congruence": round(float(base.mean()), 4),
            "ndcg3_gain": round(gain, 4),
            "ndcg3_gain_ci95": [round(lo, 4), round(hi, 4)],
            "top3_overlap_congruence": round(overlap_base, 4),
        },
        "promotion": {
            "rule": f"NDCG@3 gain >= {tr.PROMOTION_MIN_GAIN}, 95% CI above 0, and the fairness check (not run here)",
            "meets_rule_except_fairness": bool(gain >= tr.PROMOTION_MIN_GAIN and lo > 0),
            "promoted": False,
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--labels", type=Path, required=True, help="panel_label export (JSON or CSV)")
    ap.add_argument("--vignettes", type=Path, default=tr.FRAMEWORKS / "vignettes.json")
    ap.add_argument("--modes", nargs="+", default=list(ms.MODES), choices=list(ms.MODES))
    ap.add_argument("--rounds", type=int, default=100)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--num-leaves", type=int, default=7)
    ap.add_argument("--min-data-in-leaf", type=int, default=10)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--version", default="2026.12.0")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    a = ap.parse_args()
    streams = json.loads((tr.FRAMEWORKS / "streams.json").read_text(encoding="utf-8"))
    scoring = json.loads((tr.FRAMEWORKS / "scoring.json").read_text(encoding="utf-8"))
    vignettes = json.loads(a.vignettes.read_text(encoding="utf-8"))
    if vignettes.get("synthetic"):
        print("WARNING: this vignette set is marked synthetic; results are a pipeline test only.")
    datasets = rl.build(vignettes, rl.read_rows(a.labels), streams, scoring)
    report: dict[str, Any] = {}
    for mode in a.modes:
        data = datasets.get(mode)
        if data is None or len(data.cases) < MIN_VIGNETTES:
            print(
                f"{mode}: skipped ({0 if data is None else len(data.cases)} labelled vignettes, need {MIN_VIGNETTES})"
            )
            continue
        r = train_panel_mode(
            data, scoring, rounds=a.rounds, folds=a.folds, repeats=a.repeats, seed=a.seed, out_dir=a.out,
            version=a.version, num_leaves=a.num_leaves, min_data_in_leaf=a.min_data_in_leaf,
        )  # fmt: skip
        report[mode] = r
        c = r["cv"]
        print(
            f"{mode:<10} n={r['n_vignettes']} NDCG@3 model {c['ndcg3_model']:.4f} vs congruence "
            f"{c['ndcg3_congruence']:.4f} (gain {c['ndcg3_gain']:+.4f}, CI {c['ndcg3_gain_ci95']}); "
            f"rater agreement {r['rater_agreement_top3_overlap']}"
        )
    if report:
        a.out.mkdir(parents=True, exist_ok=True)
        (a.out / "ranker_eval_panel.json").write_text(
            json.dumps({"modes": report}, indent=1) + "\n", encoding="utf-8"
        )
        print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
