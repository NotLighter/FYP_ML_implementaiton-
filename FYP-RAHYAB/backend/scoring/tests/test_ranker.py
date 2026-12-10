"""Learned M3 ranker: features, loading rules, explanations and the recommender integration (ranker.py).

The feature tests need only numpy. Everything that trains or loads a model needs the optional `ml` extra
(`uv sync --extra ml`) and is skipped without it, as CI does without the extra.
"""

import json
import math
import shutil
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from rahyaab_scoring import interests, ranker, recommend
from rahyaab_scoring.interests import PAIRS, Choice

SCORING_ROOT = Path(__file__).resolve().parents[1]
FRAMEWORKS = SCORING_ROOT.parents[1] / "design" / "game" / "frameworks"
STREAMS = json.loads((FRAMEWORKS / "streams.json").read_text(encoding="utf-8"))
SCORING = json.loads((FRAMEWORKS / "scoring.json").read_text(encoding="utf-8"))
CAREERS = json.loads((FRAMEWORKS / "careers.json").read_text(encoding="utf-8"))
NAN = float("nan")


def play(prefer: str, rounds: int = 2) -> list[Choice]:
    out = []
    for _ in range(rounds):
        for pair in PAIRS:
            a, b = pair.split("-")
            out.append(Choice(pair, a if prefer.index(a) < prefer.index(b) else b))
    return out


def student(prefer: str = "IRCSEA", ability: dict[str, float | None] | None = None, marks: Any = None) -> Any:
    return ranker.student_features(interests.score(play(prefer)), ability or {}, marks, grade=10)


def paths(level: str = "9-10", n: int = 6) -> list[ranker.PathInfo]:
    return [
        ranker.PathInfo(p["id"], p["riasec"], p.get("abilities", []), ["math", "physics"])
        for p in STREAMS["by_class"][level]["paths"][:n]
    ]


# ------------------------------------------------------------------------------------------------ features
def test_feature_spec_is_consistent() -> None:
    names = ranker.FEATURE_NAMES
    assert len(set(names)) == len(names) == len(ranker.MONOTONE)
    assert set(ranker.FEATURE_GROUP.values()) <= set(ranker.GROUPS)
    assert set(ranker.FEATURE_GROUP) == set(names)


def test_protected_attributes_are_never_features() -> None:
    """scoring.json excluded_features: gender, district, school type and device. Board is not a feature either."""
    banned = ("gender", "district", "school", "device", "board", "sex")
    assert not [n for n in ranker.FEATURE_NAMES if any(b in n for b in banned)]
    assert set(SCORING["m3_recommender"]["excluded_features"]) == {
        "gender",
        "district",
        "school_type",
        "device",
    }


def test_matrix_shape_and_missing_values_are_nan() -> None:
    ps = paths()
    x = ranker.build_matrix(student(), ps)
    assert x.shape == (len(ps), len(ranker.FEATURE_NAMES))
    col = {n: i for i, n in enumerate(ranker.FEATURE_NAMES)}
    assert math.isnan(x[0, col["ability_logic"]]) and math.isnan(x[0, col["ability_support"]])
    assert math.isnan(x[0, col["marks_support"]]) and math.isnan(x[0, col["marks_overall"]])
    assert x[0, col["n_measured"]] == 0 and x[0, col["n_paths"]] == len(ps)
    assert not math.isnan(x[0, col["interest_r"]]) and not math.isnan(x[0, col["student_R"]])


def test_matrix_uses_ability_and_marks_when_present() -> None:
    ps = [ranker.PathInfo("p", {t: 0.5 for t in "RIASEC"} | {"I": 0.9}, ["numerical", "logic"], ["math"])]
    s = student(ability={"numerical": 1.0, "logic": None}, marks={"overall": 80.0, "math": 90.0})
    x = ranker.build_matrix(s, ps)
    col = {n: i for i, n in enumerate(ranker.FEATURE_NAMES)}
    assert x[0, col["ability_numerical"]] == pytest.approx(1.0)
    assert x[0, col["requires_numerical"]] == 1.0 and x[0, col["requires_spatial"]] == 0.0
    assert x[0, col["marks_support"]] == pytest.approx(0.9) and x[0, col["marks_overall"]] == pytest.approx(
        0.8
    )
    assert x[0, col["n_measured"]] == 1 and x[0, col["n_required"]] == 2
    assert x[0, col["ability_min"]] == pytest.approx(x[0, col["ability_support"]])  # one measured family


def test_matrix_is_deterministic_and_order_follows_paths() -> None:
    ps = paths()
    base = ranker.build_matrix(student(), ps)
    assert np.array_equal(
        base, ranker.build_matrix(student(), ps), equal_nan=True
    )  # NaN marks missing values
    flipped = ranker.build_matrix(student(), ps[::-1])
    assert np.array_equal(flipped[::-1], base, equal_nan=True)  # one row per path, in the order given


# ------------------------------------------------------------------------------------------------ loading
def test_without_lightgbm_or_manifest_the_loader_returns_none(tmp_path: Path) -> None:
    assert ranker.load_ranker("inter", tmp_path) is None
    assert ranker.try_load("inter", tmp_path)[1] in {"no_manifest", "lightgbm_not_installed"}


@pytest.fixture(scope="module")
def trained(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A tiny model for the `inter` mode, trained by the real training script on a few synthetic students."""
    pytest.importorskip("lightgbm")
    tools = str(SCORING_ROOT / "tools")
    sys.path.insert(0, tools)
    try:
        import train_ranker
    finally:
        sys.path.remove(tools)
    out = tmp_path_factory.mktemp("models")
    train_ranker.train_mode(
        "inter", n_train=160, n_test=80, seed=5, rounds=15, folds=2, out_dir=out, version="test",
        streams=STREAMS, scoring=SCORING,
    )  # fmt: skip
    return out


def test_a_synthetic_model_is_never_promoted_and_needs_an_explicit_request(trained: Path) -> None:
    manifest = json.loads((trained / ranker.MANIFEST_NAME).read_text(encoding="utf-8"))
    entry = manifest["models"]["inter"]
    assert entry["promoted"] is False and entry["trained_on"] == "synthetic" and entry["promotion_blocker"]
    assert manifest["features"] == list(ranker.FEATURE_NAMES)
    assert ranker.try_load("inter", trained) == (None, "not_promoted")
    assert ranker.try_load("university", trained) == (None, "no_model_for_mode")
    r = ranker.load_ranker("inter", trained, require_promoted=False)
    assert r is not None and r.class_mode == "inter" and r.model_id == entry["model_id"] and not r.promoted


def test_a_changed_model_file_or_feature_list_is_refused(trained: Path, tmp_path: Path) -> None:
    shutil.copytree(trained, tmp_path / "m")
    d = tmp_path / "m"
    model = d / "ranker_inter.txt"
    model.write_text(model.read_text(encoding="utf-8") + "\n# edited\n", encoding="utf-8")
    assert ranker.try_load("inter", d, require_promoted=False) == (None, "sha256_mismatch")
    model.unlink()
    assert ranker.try_load("inter", d, require_promoted=False) == (None, "model_file_missing")
    manifest = json.loads((d / ranker.MANIFEST_NAME).read_text(encoding="utf-8"))
    manifest["features"] = manifest["features"][:-1]
    (d / ranker.MANIFEST_NAME).write_text(json.dumps(manifest), encoding="utf-8")
    assert ranker.try_load("inter", d, require_promoted=False) == (None, "feature_mismatch")


def test_a_promoted_model_loads_by_default(trained: Path, tmp_path: Path) -> None:
    shutil.copytree(trained, tmp_path / "m")
    path = tmp_path / "m" / ranker.MANIFEST_NAME
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest["models"]["inter"]["promoted"] = True
    path.write_text(json.dumps(manifest), encoding="utf-8")
    assert ranker.load_ranker("inter", tmp_path / "m") is not None


# ------------------------------------------------------------------------------------------------ scoring
def test_scores_are_finite_deterministic_and_match_the_explanation(trained: Path) -> None:
    r = ranker.load_ranker("inter", trained, require_promoted=False)
    assert r is not None
    s, ps = student(ability={"numerical": 0.8, "logic": 0.3}, marks={"overall": 75.0}), paths()
    a, b = r.score(s, ps), r.score(s, ps)
    assert a == b and all(math.isfinite(v) for v in a)
    explained = r.explain(s, ps)
    assert [e.path_id for e in explained] == [p.path_id for p in ps]
    for e, score in zip(explained, a, strict=True):
        assert e.score == pytest.approx(score, abs=1e-9)  # base value + the group sums is the model's score
        assert set(e.by_group) == set(ranker.GROUPS)
    assert r.order(s, ps) == [
        p.path_id for p in sorted(ps, key=lambda p: (-round(a[ps.index(p)], 10), p.path_id))
    ]


def test_the_monotone_constraints_hold(trained: Path) -> None:
    """More ability support or a better marks result never lowers a path's score, all else equal."""
    r = ranker.load_ranker("inter", trained, require_promoted=False)
    assert r is not None
    ps = [paths()[0]]
    weak = r.score(
        student(ability={f: -2.0 for f in ranker.FAMILIES}, marks={"overall": 40.0, "math": 40.0}), ps
    )[0]
    strong = r.score(
        student(ability={f: 2.0 for f in ranker.FAMILIES}, marks={"overall": 90.0, "math": 90.0}), ps
    )[0]
    assert strong >= weak


# ------------------------------------------------------------------------------------------------ recommender
CONTEXT = recommend.Context(grade=10, weeks_played=4)


def _run(r: Any = None, careers: Any = None) -> recommend.Result:
    return recommend.recommend(
        play("IRCSEA", 3),
        CONTEXT,
        STREAMS,
        SCORING,
        {"numerical": 0.7, "logic": 0.4},
        ranker=r,
        careers=careers,
    )


def test_without_a_ranker_nothing_changes() -> None:
    base = _run()
    assert "ranker" not in base.model_versions and "ranker" not in base.extras
    assert "ranker_fallback" not in base.extras and "careers" not in base.extras
    assert _run().input_hash == base.input_hash


def test_a_ranker_orders_the_cards_and_is_recorded(trained: Path) -> None:
    r = ranker.load_ranker("inter", trained, require_promoted=False)
    base, learned = _run(), _run(r)
    ids = [c["stream_id"] for c in learned.ranked]
    assert len(ids) == 3 == len(set(ids))
    assert learned.model_versions["ranker"] == r.model_id and learned.input_hash != base.input_hash  # type: ignore[union-attr]
    info = learned.extras["ranker"]
    assert info["promoted"] is False and info["trained_on"] == "synthetic" and set(info["scores"]) == set(ids)
    scores = [info["scores"][i] for i in ids]
    assert scores == sorted(scores, reverse=True)  # the cards are in the model's order
    assert all(set(g) == set(ranker.GROUPS) for g in info["shap"].values())
    assert learned.mode == base.mode == "inter" and learned.confidence == base.confidence
    for card in learned.ranked:  # fit and band stay on the congruence scale, and each card keeps 2-3 reasons
        assert card["fit_band"] in {"strong", "good", "worth_a_look"} and 2 <= len(card["reasons"]) <= 3
    assert _run(r).input_hash == learned.input_hash  # same inputs, same model, same stored result


def test_a_ranker_for_another_mode_or_a_failing_ranker_falls_back_to_congruence(trained: Path) -> None:
    base = _run()
    real = ranker.load_ranker("inter", trained, require_promoted=False)
    assert real is not None
    wrong_mode = ranker.Ranker(real._booster, {"model_id": "x", "promoted": False}, "university")
    out = _run(wrong_mode)
    assert out.extras["ranker_fallback"] == "other_mode" and out.input_hash == base.input_hash

    class Broken(ranker.Ranker):
        def explain(self, student: Any, paths: Any) -> Any:
            raise RuntimeError("boom")

    broken = Broken(real._booster, {"model_id": "x", "promoted": False}, "inter")
    out = _run(broken)
    assert out.extras["ranker_fallback"] == "ranker_error" and out.input_hash == base.input_hash
    assert [c["stream_id"] for c in out.ranked] == [c["stream_id"] for c in base.ranked]


def test_careers_are_added_for_each_card_when_asked() -> None:
    out = _run(careers=CAREERS)
    assert set(out.extras["careers"]) == {c["stream_id"] for c in out.ranked}
    assert all(jobs for jobs in out.extras["careers"].values())
    assert _run().input_hash == out.input_hash  # careers are extra output, not an input of the result


def test_registry_sql_is_inactive_and_quotes_values(trained: Path) -> None:
    tools = str(SCORING_ROOT / "tools")
    sys.path.insert(0, tools)
    try:
        import ranker_registry_sql
    finally:
        sys.path.remove(tools)
    manifest = json.loads((trained / ranker.MANIFEST_NAME).read_text(encoding="utf-8"))
    (sql,) = ranker_registry_sql.statements(manifest, "s3://bucket/it's/")
    assert "'ranker'" in sql and sql.rstrip().endswith("false);")  # registered inactive, never active
    assert manifest["models"]["inter"]["sha256"] in sql and "it''s" in sql
