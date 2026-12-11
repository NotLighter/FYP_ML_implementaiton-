"""Loads the real counsellor panel's rankings (V5) as training data for the learned ranker.

Inputs:
- the vignette set (design/game/frameworks/vignettes.json): per vignette an id, grade, board, six interest
  scores 0-100 and an ability band (developing, solid, strong) for some families;
- the panel's labels, exported from the `panel_label` table (vignette_id, rater_id, ranked_streams: the rater's
  top 3 path ids, best first) as JSON (a list of rows, or {"rows": [...]}) or CSV (ranked_streams as a JSON list
  or `a|b|c`).

How a vignette becomes a student (what the model sees), and what it cannot see:
- Interest: score / 100 is the Phi value, so theta is its inverse normal (clipped to 0.01-0.99).
- Ability: the middle of each third of the normal curve: developing -0.97, solid 0, strong +0.97. Families a
  vignette does not mention are unmeasured (empty), as for a student who skipped those puzzles.
- Evidence: complete (coverage 1, no repeated-pair agreement), with the standard error of a full three-round play.
- Marks: vignettes have none, so the marks columns stay empty and the model learns nothing about marks from
  them. If marks matter for the panel's judgement, add them to the research vignette set.

The label of a path is the Borda sum over raters (3 / 2 / 1 for first to third, 0 for unranked), the same as the
synthetic panel in ml_synth.py. Rankings that name a path the student is not offered, or repeat a path, are
skipped and counted.
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field
from pathlib import Path
from statistics import NormalDist
from typing import Any

import ml_synth as ms

from rahyaab_scoring import congruence, interests, recommend
from rahyaab_scoring import ranker as rk
from rahyaab_scoring.congruence import RIASEC

BAND_THETA = {"developing": -0.97, "solid": 0.0, "strong": 0.97}  # medians of the three thirds of N(0, 1)
_NORMAL = NormalDist()


def theta_from_score(score: float) -> float:
    return _NORMAL.inv_cdf(min(0.99, max(0.01, score / 100.0)))


def reference_se() -> float:
    """Mean standard error of a full, consistent three-round play (what a vignette's evidence stands for)."""
    play = [interests.Choice(p, p.split("-")[0]) for _ in range(3) for p in interests.PAIRS]
    se = interests.score(play).se
    return sum(se.values()) / len(se)


def vignette_student(v: dict[str, Any], se_mean: float) -> rk.StudentFeatures:
    theta = {t: theta_from_score(float(v["riasec"][t])) for t in RIASEC}
    bands = v.get("abilities", {})
    ability = {f: BAND_THETA[bands[f]] if bands.get(f) in BAND_THETA else None for f in rk.FAMILIES}
    return rk.StudentFeatures(
        theta=theta,
        se_mean=se_mean,
        differentiation=congruence.differentiation(theta),
        coverage=1.0,
        agreement=None,
        ability=ability,
        marks=None,
        grade=int(v["grade"]),
    )


def read_rows(path: Path) -> list[dict[str, Any]]:
    """The raw label rows, from JSON or CSV."""
    if path.suffix.lower() == ".csv":
        with path.open(newline="", encoding="utf-8") as f:
            rows: list[dict[str, Any]] = list(csv.DictReader(f))
    else:
        doc = json.loads(path.read_text(encoding="utf-8"))
        rows = doc["rows"] if isinstance(doc, dict) else doc
    for r in rows:
        ranked = r["ranked_streams"]
        if isinstance(ranked, str):
            ranked = json.loads(ranked) if ranked.lstrip().startswith("[") else ranked.split("|")
        r["ranked_streams"] = [str(x).strip() for x in ranked]
    return rows


@dataclass
class Dataset:
    mode: str
    cases: list[ms.Case] = field(default_factory=list)
    relevance: list[list[int]] = field(default_factory=list)
    raters: list[int] = field(default_factory=list)  # raters per case
    agreement: float | None = None  # mean pairwise top-3 overlap between raters (1 = they always agree)
    skipped_rows: int = 0


def build(
    vignettes: dict[str, Any], rows: list[dict[str, Any]], streams: Any, scoring: Any
) -> dict[str, Dataset]:
    """One Dataset per class mode that has labelled vignettes."""
    by_vignette: dict[str, list[list[str]]] = {}
    for r in rows:
        by_vignette.setdefault(str(r["vignette_id"]), []).append(r["ranked_streams"])
    se = reference_se()
    out: dict[str, Dataset] = {}
    overlaps: dict[str, list[float]] = {}
    for v in vignettes["items"]:
        group = recommend.SUPPORTED_GRADES.get(int(v["grade"]))
        if group is None or v["id"] not in by_vignette:
            continue
        mode = recommend.MODE_FOR[group]
        data = out.setdefault(mode, Dataset(mode))
        paths = ms.candidate_paths(streams, scoring, group, v.get("board"))
        index = {p.path_id: i for i, p in enumerate(paths)}
        valid = []
        for ranking in by_vignette[v["id"]]:
            if len(ranking) == 3 and len(set(ranking)) == 3 and all(x in index for x in ranking):
                valid.append(ranking)
            else:
                data.skipped_rows += 1
        if not valid:
            continue
        points = [0] * len(paths)
        for ranking in valid:
            for place, pid in enumerate(ranking):
                points[index[pid]] += 3 - place
        student = vignette_student(v, se)
        data.cases.append(ms.Case(len(data.cases), "vignette", int(v["grade"]), 0, student, paths))
        data.relevance.append(points)
        data.raters.append(len(valid))
        for i, a in enumerate(valid):
            for b in valid[i + 1 :]:
                overlaps.setdefault(mode, []).append(len(set(a) & set(b)) / 3.0)
    for mode, vals in overlaps.items():
        out[mode].agreement = sum(vals) / len(vals)
    return out
