"""Careers behind a recommended path, ranked by the student's interests (career_rank.py)."""

import json
from pathlib import Path

import pytest

from rahyaab_scoring import career_rank

FRAMEWORKS = Path(__file__).resolve().parents[3] / "design" / "game" / "frameworks"
CAREERS = json.loads((FRAMEWORKS / "careers.json").read_text(encoding="utf-8"))
STREAMS = json.loads((FRAMEWORKS / "streams.json").read_text(encoding="utf-8"))


def theta(**kw: float) -> dict[str, float]:
    base = dict.fromkeys("RIASEC", 0.0)
    base.update(kw)
    return base


def test_careers_come_only_from_the_path_and_best_match_first() -> None:
    out = career_rank.rank_careers(theta(I=2.0, R=1.0), "pre_medical", CAREERS, top=5)
    assert 0 < len(out) <= 5
    allowed = {c["code"] for c in CAREERS["careers"] if "pre_medical" in c["paths"]}
    assert {c["code"] for c in out} <= allowed
    matches = [c["match"] for c in out]
    assert matches == sorted(matches, reverse=True)
    assert all(0.0 <= m <= 1.0 for m in matches)


def test_interest_drives_the_order() -> None:
    """ICS leads to jobs typed (I, C) and (C, I): a student high on I and low on C gets an I-first job on top."""
    investigative = career_rank.rank_careers(theta(I=3.0, C=-3.0), "ics", CAREERS, top=1)
    conventional = career_rank.rank_careers(theta(C=3.0, I=-3.0), "ics", CAREERS, top=1)
    assert investigative[0]["types"][0] == "I"
    assert conventional[0]["types"][0] == "C"
    assert investigative[0]["code"] != conventional[0]["code"]


def test_unknown_path_is_empty_and_order_is_deterministic() -> None:
    assert career_rank.rank_careers(theta(), "no_such_path", CAREERS) == []
    a = career_rank.rank_careers(theta(R=0.5), "engineering", CAREERS, top=10)
    b = career_rank.rank_careers(theta(R=0.5), "engineering", CAREERS, top=10)
    assert a == b


def test_every_path_the_scorer_can_recommend_has_careers() -> None:
    """If a path were added to streams.json without careers, its card would show no jobs: fail here instead."""
    for level in ("8", "9-10", "11-12"):
        for p in STREAMS["by_class"][level]["paths"]:
            if "o_a_level" in p.get("situations", []):
                continue  # the A Level bundles are only ranked for O Level students (rules.for_o_level_student)
            assert career_rank.rank_careers(theta(), p["id"], CAREERS, top=1), p["id"]


@pytest.mark.parametrize(
    ("types", "expected"), [(["R", "I"], 0.6 * 0.9 + 0.4 * 0.1), (["R"], 0.9), ([], 0.0)]
)
def test_match_weights_the_first_type_more(types: list[str], expected: float) -> None:
    phi = {"R": 0.9, "I": 0.1}
    assert career_rank.career_match(phi, types) == pytest.approx(expected)
