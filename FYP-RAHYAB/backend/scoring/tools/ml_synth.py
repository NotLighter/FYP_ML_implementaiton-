"""Synthetic students and a simulated counsellor panel for the M3 learned ranker.

THIS IS A PIPELINE TEST, NOT EVIDENCE. No real student and no real counsellor is involved. It exists so the
training, evaluation, explanation and loading code can be built and tested before the pilot, and it is replaced
by the real panel labels (`panel_label` table, vignettes ranked blind by 3 counsellors, V5) when they exist.

Students (`generate`):
- Interests: a persona with 1-3 dominant RIASEC types plays the real forced-choice schedule (15 pairs, shown
  1-3 times), and the choices go through the production scorer interests.score. So theta, SE, coverage and
  repeated-pair agreement have the distribution the real scorer produces.
- Abilities: a latent ability per family (one general factor plus a family part) answers Rasch puzzles at the
  four Naya Shehar levels, and the answers go through abilities.score, so unmeasured families are real gaps.
- Marks: Matric or class-9 percentages related to the latent abilities, present for about 70% of students.
- Gender: drawn at random, independent of every trait, and used ONLY by the fairness check. It is never a
  feature and the simulated counsellors never see it.

Counsellor panel (`Panel`): three simulated raters who see what a real vignette shows (the student's observed
interest and ability scores and marks), not the latent truth. They judge differently from the congruence
formula on purpose, otherwise a learned ranker could only rediscover the formula:
- they lean on Holland's code (do the student's top three types match the path's top three, in order),
- they rely more on interests when the profile is clearly differentiated, and more on abilities and marks when
  it is flat,
- they steer away from a path whose required ability is clearly weak, or whose subjects' marks are low (a
  penalty, not a smooth average),
- each rater has their own weights and per-path noise.
Each rater's top 3 gives Borda points 3/2/1; the sum over raters (0-9) is the relevance label.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Any

from rahyaab_scoring import abilities, congruence, interests, rules
from rahyaab_scoring import ranker as rk
from rahyaab_scoring.congruence import RIASEC

MODES: dict[str, tuple[str, tuple[int, ...]]] = {
    "matric": ("8", (8,)),
    "inter": ("9-10", (9, 10)),
    "university": ("11-12", (11, 12)),
}
BOARDS = ("FBISE", "PUNJAB", "SINDH", "KPK", "BALOCHISTAN", "AJK", "CAMBRIDGE", "OTHER", None)
KINDS = (("clear", 0.60), ("noisy", 0.25), ("random", 0.08), ("few", 0.07))
SUBJECT_ABILITY = {  # which abilities drive each school subject's marks
    "math": ("numerical", "logic"),
    "physics": ("numerical", "spatial"),
    "chemistry": ("logic", "verbal"),
    "biology": ("verbal", "planning"),
    "computer": ("logic", "abstract"),
    "english": ("verbal",),
    "urdu": ("verbal",),
}
# Paths counted as STEM for the fairness check (V6): science, engineering, computing and medicine routes.
STEM_PATHS = frozenset(
    {
        "matric_science_bio", "matric_science_cs", "matric_tech_computer", "pre_medical", "pre_engineering",
        "ics", "general_science", "a_level_medical", "a_level_engineering", "a_level_computing", "medicine",
        "engineering", "computer_science", "natural_sciences", "engineering_technology", "pharmacy", "it_skills",
    }
)  # fmt: skip


@dataclass
class Case:
    """One synthetic student with the candidate paths of their class."""

    index: int
    kind: str
    grade: int
    gender: int  # synthetic, independent of every trait; used only by the fairness check
    student: rk.StudentFeatures
    paths: list[rk.PathInfo]


def _pick(rng: random.Random, options: tuple[tuple[str, float], ...]) -> str:
    x, acc = rng.random(), 0.0
    for name, p in options:
        acc += p
        if x < acc:
            return name
    return options[-1][0]


def _play(rng: random.Random, kind: str) -> list[interests.Choice]:
    """Forced choices from a persona: `clear` and `noisy` follow tastes, `random` taps, `few` stops early."""
    dominant = rng.sample(RIASEC, rng.choice([1, 2, 2, 3]))
    lift = {"clear": 2.0, "noisy": 0.9, "random": 0.0, "few": 2.0}[kind]
    taste = {t: rng.gauss(0, 0.6) + (lift if t in dominant else 0.0) for t in RIASEC}
    rounds = 1 if kind == "few" else rng.choice([2, 2, 2, 3])
    out: list[interests.Choice] = []
    for _ in range(rounds):
        pairs = list(interests.PAIRS)
        rng.shuffle(pairs)
        for pair in pairs[: rng.randint(3, 12) if kind == "few" else len(pairs)]:
            a, b = pair.split("-")
            shown = f"{a}-{b}" if rng.random() < 0.5 else f"{b}-{a}"
            p_a = 0.5 if kind == "random" else 1.0 / (1.0 + math.exp(-(taste[a] - taste[b])))
            out.append(interests.Choice(shown, a if rng.random() < p_a else b))
    return out


def _abilities(rng: random.Random) -> tuple[dict[str, float | None], dict[str, float]]:
    """Latent ability per family and the Rasch estimate a student gets from playing the puzzles."""
    g = rng.gauss(0, 1)
    latent = {f: 0.6 * g + 0.8 * rng.gauss(0, 1) for f in abilities.FAMILY_NAMES.values()}
    answers: list[abilities.Response] = []
    for code, name in abilities.FAMILY_NAMES.items():
        if rng.random() > 0.85:
            continue  # this family was not played
        for i in range(rng.randint(4, 10)):
            b = abilities.LEVEL_DIFFICULTY[rng.randint(1, 4)]
            correct = rng.random() < 1.0 / (1.0 + math.exp(-(latent[name] - b)))
            answers.append(abilities.Response(f"{code}-{i}", code, correct, b))
    return abilities.score(answers).theta(), latent


def _marks(rng: random.Random, latent: dict[str, float]) -> dict[str, float] | None:
    if rng.random() > 0.70:
        return None
    g = sum(latent.values()) / len(latent)
    overall = min(98.0, max(35.0, 62.0 + 11.0 * g + rng.gauss(0, 7)))
    marks = {"overall": round(overall, 1)}
    for subject, fams in SUBJECT_ABILITY.items():
        if rng.random() < 0.8:
            z = sum(latent[f] for f in fams) / len(fams) - g
            marks[subject] = round(min(99.0, max(30.0, overall + 5.0 * z + rng.gauss(0, 6))), 1)
    return marks


def _paths(streams: Any, scoring: Any, group: str, board: str | None) -> list[rk.PathInfo]:
    marks_subjects = scoring["m3_recommender"]["congruence"].get("marks_subjects", {})
    out = []
    for p in streams["by_class"][group]["paths"]:
        if rules.offered_on(p, board) and rules.for_o_level_student(p, False):
            subjects = [
                s for s in (p.get("subjects") or marks_subjects.get(p["id"], [])) if isinstance(s, str)
            ]
            out.append(rk.PathInfo(p["id"], p["riasec"], p.get("abilities", []), subjects))
    return out


def candidate_paths(streams: Any, scoring: Any, group: str, board: str | None) -> list[rk.PathInfo]:
    """The paths a student of this class and board is offered (the same filter the recommender applies)."""
    return _paths(streams, scoring, group, board)


def generate(mode: str, n: int, seed: int, streams: Any, scoring: Any) -> list[Case]:
    group, grades = MODES[mode]
    rng = random.Random(seed)
    cases: list[Case] = []
    for index in range(n):
        kind = _pick(rng, KINDS)
        grade = rng.choice(grades)
        scores = interests.score(_play(rng, kind))
        theta_ability, latent = _abilities(rng)
        marks = _marks(rng, latent)
        paths = _paths(streams, scoring, group, rng.choice(BOARDS))
        student = rk.student_features(scores, theta_ability, marks, grade)
        cases.append(Case(index, kind, grade, rng.randint(0, 1), student, paths))
    return cases


# ------------------------------------------------------------------------------------------------ the panel
def _holland(student_top: list[str], path_top: list[str]) -> float:
    """Iachan-style code agreement in [0, 1]: matching letters score by rank, in the same place more."""
    total = 0.0
    for i, s in enumerate(student_top):
        for j, p in enumerate(path_top):
            if s == p:
                total += (3 - i) * (3 - j) * (1.5 if i == j else 1.0)
    return total / 21.0


def _top3(profile: list[float]) -> list[str]:
    return sorted(RIASEC, key=lambda t: (-profile[RIASEC.index(t)], RIASEC.index(t)))[:3]


def utility(student: rk.StudentFeatures, path: rk.PathInfo, w: dict[str, float]) -> float:
    """How good a counsellor thinks this path is for the student. Not the congruence formula (see module doc)."""
    phi = congruence.student_profile(student.theta)
    pvec = [path.riasec[t] for t in RIASEC]
    r = congruence.pearson(phi, pvec)
    interest = 0.65 * _holland(_top3(phi), _top3(pvec)) + 0.35 * (0.5 if r is None else (r + 1.0) / 2.0)
    clarity = min(1.0, max(0.0, (student.differentiation - 0.2) / 0.6))
    w_interest = w["interest"] * (0.35 + 0.35 * clarity)
    parts, weights, penalty = [interest], [w_interest], 0.0

    measured = [v for f in path.abilities if (v := student.ability.get(f)) is not None and math.isfinite(v)]
    if measured:
        parts.append(sum(1.0 / (1.0 + math.exp(-2.0 * (v + 0.2))) for v in measured) / len(measured))
        weights.append(w["ability"] * 0.30)
        if min(measured) < -0.7:
            penalty -= 0.30  # a clearly weak required ability: counsellors steer away
    avg_marks = congruence.marks_support(student.marks, path.subjects)
    if avg_marks is not None:
        parts.append(min(1.0, max(0.0, (avg_marks * 100.0 - 45.0) / 40.0)))
        weights.append(w["marks"] * 0.20)
        if avg_marks < 0.5:
            penalty -= 0.25  # low marks where the path needs them
    return sum(p * x for p, x in zip(parts, weights, strict=True)) / sum(weights) + penalty


class Panel:
    """Three simulated counsellors with their own weights and noise (fixed by `seed`)."""

    def __init__(self, seed: int, raters: int = 3) -> None:
        rng = random.Random(seed)
        self.raters = [
            {
                "interest": math.exp(rng.gauss(0, 0.15)),
                "ability": math.exp(rng.gauss(0, 0.15)),
                "marks": math.exp(rng.gauss(0, 0.15)),
                "noise": rng.uniform(0.04, 0.09),
            }
            for _ in range(raters)
        ]

    def consensus(self, case: Case) -> dict[str, float]:
        """The panel's noiseless mean utility per path: the tie-break and the "true" panel opinion."""
        out: dict[str, float] = {}
        for p in case.paths:
            vals = [utility(case.student, p, r) for r in self.raters]
            out[p.path_id] = sum(vals) / len(vals)
        return out

    def relevance(self, case: Case, draw: int) -> list[int]:
        """Borda points (3/2/1 for each rater's top 3, summed: 0-9), in the order of `case.paths`.

        `draw` selects the noise: the same panel judges the same student differently on another draw, which is
        what lets a model be trained on one draw and scored against an independent one."""
        rng = random.Random(draw * 1_000_003 + case.index)
        points = [0] * len(case.paths)
        for r in self.raters:
            noisy = [utility(case.student, p, r) + rng.gauss(0, r["noise"]) for p in case.paths]
            for place, i in enumerate(sorted(range(len(noisy)), key=lambda k: (-noisy[k], k))[:3]):
                points[i] += 3 - place
        return points
