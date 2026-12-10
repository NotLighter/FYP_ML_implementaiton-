"""Learned M3 ranker: LightGBM LambdaRank with TreeSHAP explanations (candidate (c) in scoring.json).

The congruence formula (congruence.py) stays the default and the fallback. A learned ranker replaces it only
when it has been trained on the counsellor panel's labels and passes the promotion rule in scoring.json
(`promotion_rule`: NDCG@3 up by at least .05 with a confidence interval that excludes 0, and the fairness
checks). Until then a model file is marked `promoted: false` in its manifest and `load_ranker` does not return
it unless the caller asks for it explicitly (`require_promoted=False`).

What the model sees, per (student, candidate path) row:
- the student's six interest scores on the Phi scale, differentiation, coverage, repeated-pair agreement and
  the mean standard error (all from interests.py);
- the six ability scores (empty when a family was not measured) and which families the path needs;
- the path's O*NET-derived RIASEC profile (streams.json);
- the three congruence terms (interest shape, ability support, marks support) so the model can learn
  corrections to the formula instead of rediscovering it.
Gender, district, school type, board and device are never features (scoring.json `excluded_features`).

Explanations: LightGBM's `pred_contrib` returns exact TreeSHAP values. They are summed per feature group
(interest, ability, marks, context) so the recommender can say which kind of evidence pushed a path up.

Reproducibility (RFC-0003): inference is single-threaded and deterministic, and the model file's SHA-256 is
checked against the manifest on load, so the same inputs and the same model id always give the same result.
`lightgbm` is an optional dependency (`uv sync --extra ml`); without it, or without a valid model file,
`load_ranker` returns None and the caller keeps the congruence ranking.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from rahyaab_scoring import abilities, congruence, interests
from rahyaab_scoring.congruence import RIASEC

FEATURE_VERSION = "f1"
FAMILIES = tuple(abilities.FAMILY_NAMES.values())  # planning, logic, numerical, spatial, abstract, verbal
GROUPS = ("interest", "ability", "marks", "context")
MANIFEST_NAME = "ranker_manifest.json"

# (name, SHAP group, monotone constraint). A constraint of +1 says: more of this never lowers the score.
_SPEC: tuple[tuple[str, str, int], ...] = (
    *((f"student_{t}", "interest", 0) for t in RIASEC),
    ("differentiation", "interest", 0),
    ("coverage", "interest", 0),
    ("agreement", "interest", 0),
    ("se_mean", "interest", 0),
    ("grade", "context", 0),
    ("n_paths", "context", 0),
    *((f"path_{t}", "interest", 0) for t in RIASEC),
    ("interest_r", "interest", 1),
    ("interest_cos", "interest", 1),
    ("top_type_match", "interest", 1),
    ("code_overlap", "interest", 1),
    ("student_on_path_top", "interest", 1),
    *((f"ability_{f}", "ability", 0) for f in FAMILIES),
    *((f"requires_{f}", "ability", 0) for f in FAMILIES),
    ("ability_support", "ability", 1),
    ("ability_min", "ability", 1),
    ("n_required", "ability", 0),
    ("n_measured", "ability", 0),
    ("marks_overall", "marks", 0),
    ("marks_support", "marks", 1),
)
FEATURE_NAMES: tuple[str, ...] = tuple(n for n, _, _ in _SPEC)
FEATURE_GROUP: dict[str, str] = {n: g for n, g, _ in _SPEC}
MONOTONE: tuple[int, ...] = tuple(m for _, _, m in _SPEC)
_GROUP_INDEX: dict[str, list[int]] = {g: [i for i, (_, gg, _) in enumerate(_SPEC) if gg == g] for g in GROUPS}
_NAN = float("nan")


@dataclass(frozen=True)
class StudentFeatures:
    """Everything about the student the ranker reads (all from M1, M2 and the marks screen)."""

    theta: Mapping[str, float]  # RIASEC interest scores
    se_mean: float
    differentiation: float
    coverage: float
    agreement: float | None
    ability: Mapping[str, float | None]  # by family name; None = not measured
    marks: Mapping[str, float] | None
    grade: int


@dataclass(frozen=True)
class PathInfo:
    """One candidate path: its RIASEC profile, the ability families it needs and the marks subjects that count."""

    path_id: str
    riasec: Mapping[str, float]
    abilities: Sequence[str]
    subjects: Sequence[str] = ()


@dataclass(frozen=True)
class Explained:
    """A path's ranker score and, per feature group, how much that group moved the score (TreeSHAP sum)."""

    path_id: str
    score: float
    by_group: dict[str, float]


def student_features(
    scores: interests.InterestScores,
    theta_ability: Mapping[str, float | None],
    marks: Mapping[str, float] | None,
    grade: int,
) -> StudentFeatures:
    return StudentFeatures(
        theta=scores.theta,
        se_mean=sum(scores.se.values()) / len(scores.se),
        differentiation=congruence.differentiation(scores.theta),
        coverage=scores.coverage,
        agreement=scores.agreement,
        ability=dict(theta_ability),
        marks=dict(marks) if marks else None,
        grade=grade,
    )


def _top(profile: Sequence[float], k: int) -> list[str]:
    """The k highest types; ties go to the earlier type in R-I-A-S-E-C order, so the result is deterministic."""
    return sorted(RIASEC, key=lambda t: (-profile[RIASEC.index(t)], RIASEC.index(t)))[:k]


def build_matrix(student: StudentFeatures, paths: Sequence[PathInfo]) -> np.ndarray:
    """One row per path, columns in FEATURE_NAMES order. Missing values are NaN (LightGBM routes them natively).

    Training and serving both call this function, so they cannot drift apart."""
    phi = congruence.student_profile(student.theta)
    student_top3 = set(_top(phi, 3))
    student_top1 = _top(phi, 1)[0]
    measured = [f for f in FAMILIES if student.ability.get(f) is not None]
    marks_overall = student.marks["overall"] / 100.0 if student.marks and "overall" in student.marks else _NAN
    rows: list[list[float]] = []
    for p in paths:
        pvec = [p.riasec[t] for t in RIASEC]
        path_top2 = _top(pvec, 2)
        r = congruence.pearson(phi, pvec)
        ab = congruence.ability_support(student.ability, p.abilities)
        required_phi = [
            congruence.phi(v)
            for f in p.abilities
            if (v := student.ability.get(f)) is not None and math.isfinite(v)
        ]
        ms = congruence.marks_support(student.marks, p.subjects)
        row = {
            **{f"student_{t}": phi[i] for i, t in enumerate(RIASEC)},
            "differentiation": student.differentiation,
            "coverage": student.coverage,
            "agreement": _NAN if student.agreement is None else student.agreement,
            "se_mean": student.se_mean,
            "grade": float(student.grade),
            "n_paths": float(len(paths)),
            **{f"path_{t}": pvec[i] for i, t in enumerate(RIASEC)},
            "interest_r": _NAN if r is None else r,
            "interest_cos": congruence.cosine(phi, pvec),
            "top_type_match": 1.0 if student_top1 in path_top2 else 0.0,
            "code_overlap": float(len(student_top3 & set(_top(pvec, 3)))),
            "student_on_path_top": sum(phi[RIASEC.index(t)] for t in path_top2) / len(path_top2),
            **{f"ability_{f}": _NAN if (v := student.ability.get(f)) is None else float(v) for f in FAMILIES},
            **{f"requires_{f}": 1.0 if f in p.abilities else 0.0 for f in FAMILIES},
            "ability_support": _NAN if ab is None else ab,
            "ability_min": min(required_phi) if required_phi else _NAN,
            "n_required": float(len(p.abilities)),
            "n_measured": float(len(measured)),
            "marks_overall": marks_overall,
            "marks_support": _NAN if ms is None else ms,
        }
        rows.append([row[name] for name in FEATURE_NAMES])
    return np.asarray(rows, dtype=np.float64).reshape(len(paths), len(FEATURE_NAMES))


class Ranker:
    """A loaded LightGBM LambdaRank model for one class mode (matric, inter or university)."""

    def __init__(self, booster: Any, manifest_entry: Mapping[str, Any], class_mode: str) -> None:
        self._booster = booster
        self.class_mode = class_mode
        self.model_id: str = str(manifest_entry["model_id"])
        self.promoted: bool = bool(manifest_entry.get("promoted", False))
        self.trained_on: str = str(manifest_entry.get("trained_on", "unknown"))

    def score(self, student: StudentFeatures, paths: Sequence[PathInfo]) -> list[float]:
        x = build_matrix(student, paths)
        out = np.asarray(self._booster.predict(x, num_threads=1), dtype=np.float64)
        if out.shape != (len(paths),) or not np.all(np.isfinite(out)):
            raise ValueError("ranker returned a score that is not finite")
        return [float(v) for v in out]

    def explain(self, student: StudentFeatures, paths: Sequence[PathInfo]) -> list[Explained]:
        """Score and per-group TreeSHAP for every path. The group sums plus the base value equal the score."""
        x = build_matrix(student, paths)
        contrib = np.asarray(self._booster.predict(x, pred_contrib=True, num_threads=1), dtype=np.float64)
        if contrib.shape != (len(paths), len(FEATURE_NAMES) + 1) or not np.all(np.isfinite(contrib)):
            raise ValueError("ranker returned a contribution that is not finite")
        out: list[Explained] = []
        for p, row in zip(paths, contrib, strict=True):
            by_group = {g: float(row[idx].sum()) for g, idx in _GROUP_INDEX.items()}
            out.append(Explained(p.path_id, float(row.sum()), by_group))
        return out

    def order(self, student: StudentFeatures, paths: Sequence[PathInfo]) -> list[str]:
        """Path ids, best first; ties broken by path id so the order is deterministic."""
        scores = self.score(student, paths)
        ranked = sorted(zip(paths, scores, strict=True), key=lambda ps: (-round(ps[1], 10), ps[0].path_id))
        return [p.path_id for p, _ in ranked]


def default_models_dir() -> Path:
    """RAHYAAB_RANKER_DIR if set, otherwise backend/scoring/models next to the package source."""
    env = os.environ.get("RAHYAAB_RANKER_DIR")
    return Path(env) if env else Path(__file__).resolve().parents[2] / "models"


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def try_load(
    class_mode: str, models_dir: Path | None = None, *, require_promoted: bool = True
) -> tuple[Ranker | None, str | None]:
    """Load the ranker for a class mode. Returns (ranker, None) or (None, why it was not loaded)."""
    try:
        import lightgbm
    except ImportError:
        return None, "lightgbm_not_installed"
    directory = models_dir or default_models_dir()
    manifest_path = directory / MANIFEST_NAME
    if not manifest_path.is_file():
        return None, "no_manifest"
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None, "bad_manifest"
    if manifest.get("feature_version") != FEATURE_VERSION or manifest.get("features") != list(FEATURE_NAMES):
        return None, "feature_mismatch"
    entry = (manifest.get("models") or {}).get(class_mode)
    if not isinstance(entry, dict):
        return None, "no_model_for_mode"
    if require_promoted and not entry.get("promoted", False):
        return None, "not_promoted"
    model_path = directory / str(entry.get("file", ""))
    if not model_path.is_file():
        return None, "model_file_missing"
    if file_sha256(model_path) != entry.get("sha256"):
        return None, "sha256_mismatch"
    try:
        booster = lightgbm.Booster(model_file=str(model_path))
    except Exception:  # noqa: BLE001  (any LightGBM load failure means: keep the congruence ranking)
        return None, "model_unreadable"
    if booster.num_feature() != len(FEATURE_NAMES):
        return None, "feature_mismatch"
    return Ranker(booster, entry, class_mode), None


def load_ranker(
    class_mode: str, models_dir: Path | None = None, *, require_promoted: bool = True
) -> Ranker | None:
    """The ranker for a class mode, or None (keep the congruence ranking). See try_load for the reason."""
    return try_load(class_mode, models_dir, require_promoted=require_promoted)[0]
