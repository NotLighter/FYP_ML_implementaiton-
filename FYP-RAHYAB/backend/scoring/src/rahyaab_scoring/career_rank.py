"""Careers within a recommended path, ranked by the student's interests (extends M3, FR-61).

`careers.json` lists the 121 O*NET jobs the paths lead to, each with its two strongest interest types and the
paths that lead there. For a path the student was recommended, this ranks the jobs behind it:

    match = 0.6 * Phi(theta of the career's first type) + 0.4 * Phi(theta of its second type)

on the same Phi scale as the path fit. It is a transparent rule, not a learned model: the careers file has no
outcome data to learn from, and a job's two letters are all the profile we hold for it. Ties go to the O*NET
code, so the order is deterministic.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from rahyaab_scoring import congruence
from rahyaab_scoring.congruence import RIASEC

TYPE_WEIGHTS = (0.6, 0.4)  # the first (strongest) type counts a little more than the second


def career_match(student_phi: Mapping[str, float], types: list[str]) -> float:
    """Weighted mean of the student's interest on the career's types, in [0, 1]."""
    known = [t for t in types if t in student_phi][: len(TYPE_WEIGHTS)]
    if not known:
        return 0.0
    weights = TYPE_WEIGHTS[: len(known)]
    return sum(w * student_phi[t] for w, t in zip(weights, known, strict=True)) / sum(weights)


def rank_careers(
    theta_riasec: Mapping[str, float], path_id: str, careers: Mapping[str, Any], top: int = 5
) -> list[dict[str, Any]]:
    """The student's best-matching careers behind one path, best first."""
    student_phi = dict(zip(RIASEC, congruence.student_profile(theta_riasec), strict=True))
    scored = [
        (career_match(student_phi, [t for t in c.get("types", []) if isinstance(t, str)]), c)
        for c in careers.get("careers", [])
        if path_id in c.get("paths", [])
    ]
    scored.sort(key=lambda mc: (-round(mc[0], 12), str(mc[1].get("code", ""))))
    return [
        {"code": c["code"], "title": c["title"], "types": list(c.get("types", [])), "match": round(m, 4)}
        for m, c in scored[:top]
    ]
