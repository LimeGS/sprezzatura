"""The pre-B4 design freezes all decisions on S5 calibration cubes."""

import pytest
from fiber9q.tracing import diag_plan as p
from test_map_study import _bindings, _record
from test_refinement import _cohort


def cohort():
    co = _cohort()
    co.splits["calibration"] = [
        {
            **co.splits["validation"][i],
            "id": f"cal{i}",
            "split": "calibration",
            "scroll": "s5",
        }
        for i in range(3)
    ]
    return co


def test_protocol(tmp_path):
    co = cohort()
    spec = p.protocol(co, "cpu", _bindings(tmp_path))
    assert spec["network_windows"] == 97
    assert spec["calibration_traces"] == 1764
    assert len(p.ENSEMBLES) == 18
    assert len(p.ALL) == 22 and "qual" not in p.INTERNAL
    assert p.ENSEMBLES["E2_logit"] == ((0.7, 0, 0.3), "logit")
    assert p.ENSEMBLES["E6_rank"] == ((0.5, 0.25, 0.25), "rank")
    for role, field, bad in (
        ("validation", "scroll", "s3"),
        ("calibration", "split", "train"),
        ("calibration", "id", "cube2"),
    ):
        co = cohort()
        co.splits[role][0][field] = bad
        with pytest.raises(ValueError):
            p.protocol(co, "cpu", _bindings(tmp_path))


def test_freeze_and_deduplication():
    rec = _record(cohort().splits["calibration"][0], 256, 12)["traces"][0]
    rows = [p.pool(k, pair, "grid", [rec] * 3) for k in p.INTERNAL for pair in p.GRID]
    assert len(rows) == 588
    assert rows[0]["trace_s"] == pytest.approx(0.9)
    tied = p.select(rows)
    assert all(v == [1000, 250] for v in tied["parameters"].values())
    assert len(p.schedule(tied)) == 22
    for r in rows:
        if (
            r["model"] == "E4_rank"
            and r["temperature"] == 1.25
            and r["threshold"] == 0.1
        ):
            r["balanced_continuity"] = 0.5
        if r["model"] == "v2":
            r["skeleton_recall"] = 0.9
    chosen = p.select(rows[::-1])
    assert chosen["finalists"]["overall"] == chosen["finalists"]["rank"] == "E4_rank"
    assert chosen["parameters"]["E4_rank"] == [1250, 100]
    assert chosen["parameters"]["qual"] == [1000, 250]
    assert len(p.schedule(chosen)) == 23
    for bad in (
        rows[:-1],
        rows[1:] + [rows[1]],
        [dict(rows[0], model="qual")] + rows[1:],
        [dict(rows[0], mode="tuned")] + rows[1:],
    ):
        with pytest.raises(ValueError):
            p.select(bad)
