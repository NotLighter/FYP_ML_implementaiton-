"""Hyperparameter search and multi-seed stability for the learned ranker. Built to be split across machines.

Each trial is one random LightGBM setting (the same trial number gives the same setting on every machine), scored
by K-fold cross-validation NDCG@3 under several seeds. A shard runs the trials whose number is i mod n.

On five PCs (from backend/scoring, after `uv sync --extra ml`), PC number 0 to 4:
    uv run python tools/sweep_ranker.py --mode inter --trials 200 --seeds 5 --shard 0/5 --out sweep
    uv run python tools/sweep_ranker.py --mode inter --trials 200 --seeds 5 --shard 1/5 --out sweep
    ...
Copy the five sweep/shard_*.jsonl files into one folder, then:
    uv run python tools/sweep_ranker.py --summarize sweep

Re-running a shard continues where it stopped (finished trial and seed pairs are skipped). With --labels (the
real panel_label export, see real_labels.py) the search runs on the real vignettes instead of synthetic students;
that is the run that matters once labels exist. The best setting is passed to train_real.py or train_ranker.py
through their --num-leaves, --min-data-in-leaf and --rounds flags (train_ranker.py uses its built-in values
unless you edit lgb_params).
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ml_synth as ms
import real_labels as rl
import train_ranker as tr

SPACE: dict[str, list[Any]] = {
    "num_leaves": [7, 15, 31],
    "learning_rate": [0.03, 0.05, 0.1],
    "min_data_in_leaf": [10, 20, 40, 80],
    "feature_fraction": [0.6, 0.8, 1.0],
    "lambda_l2": [0.0, 1.0, 10.0],
    "rounds": [100, 200, 300, 500],
}


def trial_config(trial: int) -> dict[str, Any]:
    rng = random.Random(10_000 + trial)
    return {k: rng.choice(v) for k, v in SPACE.items()}


def cv_ndcg(
    cases: list[ms.Case],
    rel_train: list[list[int]],
    rel_eval: list[list[int]],
    cfg: dict[str, Any],
    folds: int,
    seed: int,
) -> float:
    rounds = int(cfg["rounds"])
    overrides = {k: v for k, v in cfg.items() if k != "rounds"}
    scores = []
    for k in range(folds):
        kept = [i for i in range(len(cases)) if i % folds != k]
        held = [i for i in range(len(cases)) if i % folds == k]
        booster = tr.fit([cases[i] for i in kept], [rel_train[i] for i in kept], rounds, seed, **overrides)
        x, sizes = tr.matrix([cases[i] for i in held])
        pred, start = booster.predict(x, num_threads=1), 0
        for i, n in zip(held, sizes, strict=True):
            scores.append(tr.ndcg3(tr.order_from_scores(cases[i], pred[start : start + n]), rel_eval[i]))
            start += n
    return float(np.mean(scores))


def done_pairs(path: Path) -> set[tuple[int, int]]:
    if not path.is_file():
        return set()
    rows = (json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip())
    return {(r["trial"], r["seed"]) for r in rows if "trial" in r}


def run(a: argparse.Namespace) -> None:
    index, count = (int(x) for x in a.shard.split("/"))
    streams = json.loads((tr.FRAMEWORKS / "streams.json").read_text(encoding="utf-8"))
    scoring = json.loads((tr.FRAMEWORKS / "scoring.json").read_text(encoding="utf-8"))
    real = None
    if a.labels:
        vignettes = json.loads((tr.FRAMEWORKS / "vignettes.json").read_text(encoding="utf-8"))
        real = rl.build(vignettes, rl.read_rows(a.labels), streams, scoring).get(a.mode)
        if real is None or not real.cases:
            raise SystemExit(f"no labelled vignettes for mode {a.mode}")
    panel = ms.Panel(tr.PANEL_SEED)
    a.out.mkdir(parents=True, exist_ok=True)
    out = a.out / f"shard_{index}.jsonl"
    finished = done_pairs(out)
    data: dict[int, tuple[list[ms.Case], list[list[int]], list[list[int]]]] = {}
    for trial in range(index, a.trials, count):
        for seed in range(a.seeds):
            if (trial, seed) in finished:
                continue
            if seed not in data:
                if real is not None:
                    data[seed] = (real.cases, real.relevance, real.relevance)
                else:
                    cs = ms.generate(a.mode, a.train, 100 + seed, streams, scoring)
                    data[seed] = (cs, tr.labels(cs, panel, tr.TRAIN_DRAW), tr.labels(cs, panel, tr.EVAL_DRAW))
            cases, rel_train, rel_eval = data[seed]
            cfg = trial_config(trial)
            value = cv_ndcg(cases, rel_train, rel_eval, cfg, a.folds, seed)
            with out.open("a", encoding="utf-8") as f:
                f.write(
                    json.dumps({"trial": trial, "seed": seed, "config": cfg, "ndcg3": round(value, 5)}) + "\n"
                )
            print(f"trial {trial} seed {seed}: NDCG@3 {value:.4f} {cfg}", flush=True)


def summarize(directory: Path) -> None:
    by_trial: dict[int, list[float]] = {}
    configs: dict[int, dict[str, Any]] = {}
    for path in sorted(directory.glob("*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                by_trial.setdefault(r["trial"], []).append(r["ndcg3"])
                configs[r["trial"]] = r["config"]
    ranked = sorted(by_trial, key=lambda t: -statistics.fmean(by_trial[t]))
    print(f"{len(ranked)} trials, {sum(map(len, by_trial.values()))} runs")
    print("rank  trial  mean NDCG@3  sd      seeds  config")
    for rank, t in enumerate(ranked[:10], 1):
        v = by_trial[t]
        sd = statistics.pstdev(v) if len(v) > 1 else 0.0
        print(f"{rank:>4}  {t:>5}  {statistics.fmean(v):.4f}      {sd:.4f}  {len(v):>5}  {configs[t]}")
    if ranked:
        best = configs[ranked[0]]
        print(
            "\nbest setting as flags:",
            f"--num-leaves {best['num_leaves']} --min-data-in-leaf {best['min_data_in_leaf']} --rounds {best['rounds']}",
        )
        print("(learning_rate, feature_fraction and lambda_l2 are set in lgb_params in train_ranker.py)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "--summarize", type=Path, help="merge every *.jsonl in this folder and print the best settings"
    )
    ap.add_argument("--mode", default="inter", choices=list(ms.MODES))
    ap.add_argument("--trials", type=int, default=200)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--shard", default="0/1", help="i/n: run the trials whose number is i modulo n")
    ap.add_argument("--train", type=int, default=1500, help="synthetic students per seed")
    ap.add_argument("--folds", type=int, default=3)
    ap.add_argument("--labels", type=Path, help="real panel_label export: search on the real vignettes")
    ap.add_argument("--out", type=Path, default=Path("sweep"))
    a = ap.parse_args()
    summarize(a.summarize) if a.summarize else run(a)


if __name__ == "__main__":
    main()
