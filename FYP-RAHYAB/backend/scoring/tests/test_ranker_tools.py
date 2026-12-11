"""The real-label loader, the panel trainer and the sweep script (tools/real_labels.py, train_real.py, sweep_ranker.py).

They need the optional `ml` extra and run on tiny sizes with fake panel rankings, so they take seconds.
"""

import csv
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from rahyaab_scoring import congruence

ROOT = Path(__file__).resolve().parents[1]
FRAMEWORKS = ROOT.parents[1] / "design" / "game" / "frameworks"
STREAMS = json.loads((FRAMEWORKS / "streams.json").read_text(encoding="utf-8"))
SCORING = json.loads((FRAMEWORKS / "scoring.json").read_text(encoding="utf-8"))
VIGNETTES = json.loads((FRAMEWORKS / "vignettes.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def tools() -> SimpleNamespace:
    pytest.importorskip("lightgbm")
    sys.path.insert(0, str(ROOT / "tools"))
    try:
        import ml_synth
        import real_labels
        import sweep_ranker
        import train_real
    finally:
        sys.path.remove(str(ROOT / "tools"))
    return SimpleNamespace(ms=ml_synth, rl=real_labels, sweep=sweep_ranker, real=train_real)


def fake_rows(tools: SimpleNamespace, raters: int = 3) -> list[dict[str, Any]]:
    """Three fake raters per vignette: overlapping but different top 3s, by rotating the candidate list."""
    rows = []
    for v in VIGNETTES["items"]:
        group = {8: "8", 9: "9-10", 10: "9-10", 11: "11-12", 12: "11-12"}[v["grade"]]
        ids = [p.path_id for p in tools.ms.candidate_paths(STREAMS, SCORING, group, v.get("board"))]
        for r in range(raters):
            top = ids[r : r + 3] if r < 2 else ids[:3][::-1]
            rows.append({"vignette_id": v["id"], "rater_id": f"r{r}", "ranked_streams": top})
    return rows


def test_interest_and_ability_conversion(tools: SimpleNamespace) -> None:
    assert congruence.phi(tools.rl.theta_from_score(70.0)) == pytest.approx(0.70, abs=1e-6)
    assert tools.rl.theta_from_score(0.0) == tools.rl.theta_from_score(1.0) < -2.0  # clipped, never infinite
    v = {
        "grade": 9,
        "riasec": dict.fromkeys("RIASEC", 50),
        "abilities": {"logic": "strong", "spatial": "developing"},
    }
    s = tools.rl.vignette_student(v, 0.3)
    assert s.ability["logic"] == pytest.approx(0.97) and s.ability["spatial"] == pytest.approx(-0.97)
    assert s.ability["verbal"] is None and s.marks is None and s.coverage == 1.0 and s.agreement is None


def test_dataset_builds_borda_labels_per_mode_and_counts_bad_rows(tools: SimpleNamespace) -> None:
    rows = fake_rows(tools)
    rows.append(
        {"vignette_id": VIGNETTES["items"][0]["id"], "rater_id": "bad", "ranked_streams": ["nope", "x", "y"]}
    )
    rows.append({"vignette_id": "unknown_vignette", "rater_id": "r0", "ranked_streams": ["a", "b", "c"]})
    sets = tools.rl.build(VIGNETTES, rows, STREAMS, SCORING)
    assert set(sets) == {"matric", "inter", "university"}
    inter = sets["inter"]
    assert len(inter.cases) == len(inter.relevance) == len(inter.raters)
    assert inter.skipped_rows == 1 and all(n == 3 for n in inter.raters[1:])
    for case, rel in zip(inter.cases, inter.relevance, strict=True):
        assert (
            len(rel) == len(case.paths) and sum(rel) == 6 * inter.raters[case.index]
        )  # 3+2+1 per valid rater
        assert max(rel) <= 9
    assert 0.0 < (inter.agreement or 0.0) < 1.0  # the fake raters overlap but do not always agree


def test_json_and_csv_exports_read_the_same(tools: SimpleNamespace, tmp_path: Path) -> None:
    rows = fake_rows(tools)[:6]
    (tmp_path / "a.json").write_text(json.dumps({"rows": rows}), encoding="utf-8")
    (tmp_path / "b.json").write_text(json.dumps(rows), encoding="utf-8")
    with (tmp_path / "c.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["vignette_id", "rater_id", "ranked_streams"])
        w.writeheader()
        for i, r in enumerate(rows):  # both accepted forms: a JSON list and a|b|c
            w.writerow(
                {
                    **r,
                    "ranked_streams": json.dumps(r["ranked_streams"])
                    if i % 2
                    else "|".join(r["ranked_streams"]),
                }
            )
    expected = [r["ranked_streams"] for r in rows]
    for name in ("a.json", "b.json", "c.csv"):
        assert [r["ranked_streams"] for r in tools.rl.read_rows(tmp_path / name)] == expected


def test_panel_training_writes_an_unpromoted_panel_model(tools: SimpleNamespace, tmp_path: Path) -> None:
    from rahyaab_scoring import ranker

    data = tools.rl.build(VIGNETTES, fake_rows(tools), STREAMS, SCORING)["inter"]
    r = tools.real.train_panel_mode(
        data,
        SCORING,
        rounds=5,
        folds=2,
        repeats=1,
        seed=1,
        out_dir=tmp_path,
        version="t",
        num_leaves=4,
        min_data_in_leaf=5,
    )
    assert r["n_vignettes"] == len(data.cases) and 0.0 <= r["cv"]["ndcg3_model"] <= 1.0
    assert r["promotion"]["promoted"] is False
    entry = json.loads((tmp_path / ranker.MANIFEST_NAME).read_text(encoding="utf-8"))["models"]["inter"]
    assert (
        entry["trained_on"] == "panel"
        and entry["promoted"] is False
        and entry["model_id"].endswith("panel-t")
    )
    assert ranker.try_load("inter", tmp_path) == (None, "not_promoted")
    assert ranker.load_ranker("inter", tmp_path, require_promoted=False) is not None


def test_sweep_shards_resume_and_summarize(
    tools: SimpleNamespace, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert (
        tools.sweep.trial_config(3) == tools.sweep.trial_config(3) != tools.sweep.trial_config(4)
    )  # same on every PC
    args = SimpleNamespace(
        shard="0/2", mode="inter", trials=4, seeds=1, train=120, folds=2, labels=None, out=tmp_path
    )
    tools.sweep.run(args)
    first = (tmp_path / "shard_0.jsonl").read_text(encoding="utf-8").splitlines()
    assert sorted(json.loads(x)["trial"] for x in first) == [0, 2]  # shard 0 of 2 runs trials 0 and 2
    tools.sweep.run(args)  # resuming adds nothing
    assert (tmp_path / "shard_0.jsonl").read_text(encoding="utf-8").splitlines() == first
    capsys.readouterr()
    tools.sweep.summarize(tmp_path)
    assert "2 trials" in capsys.readouterr().out
