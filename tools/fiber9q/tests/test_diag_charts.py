"""Exercise all paired pre-B4 charts with synthetic trace summaries."""

from itertools import product

import numpy as np
import pytest
from fiber9q.tracing import diag_charts as charts


def _data():
    candidates = ["v2", "b3_6000", "b3_10000"] + [
        f"E{i}_{method}" for i in range(1, 7) for method in ("prob", "logit", "rank")
    ]
    finalists = {key: f"E6_{key}" for key in ("prob", "logit", "rank")}
    finalists["overall"] = "E6_rank"
    cal, val, cubes = [], [], []
    for i, model in enumerate(candidates + ["qual"]):
        if model != "qual":
            for t, h in product(
                (1, 1.25, 1.5, 2), (0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4)
            ):
                cal.append(
                    {
                        "mode": "grid",
                        "model": model,
                        "temperature": t,
                        "threshold": h,
                        "balanced_continuity": 0.28 + 0.005 * i - (h - 0.15 * t) ** 2,
                        "skeleton_recall": 0.5 + 0.004 * i - 0.3 * h + 0.04 * t,
                    }
                )
        for mode in ("base",) if model == "qual" else ("base", "tuned"):
            diff = 0 if mode == "base" or i == 0 else 0.003 * (i % 9 - 3)
            row = {
                "mode": mode,
                "model": model,
                "temperature": 1.5 if diff else 1,
                "threshold": 0.15 if diff else 0.25,
                "balanced_continuity": 0.31 + 0.003 * i + diff,
                "skeleton_recall": 0.61 - 0.004 * i - diff,
                "axial_deg": 7.1 + i / 10 if i else None,
                "fragmentation_rate": 0.08 - i / 500 if i else None,
                "predicted_paths": 34500 - 150 * i,
                "trace_s": 10 + 0.12 * i,
            }
            val.append(row)
            for j in range(8):
                cubes.append(
                    dict(
                        row,
                        cube=f"s1_00497_01497_{3497 + j:05d}_256",
                        balanced_continuity=row["balanced_continuity"] - 0.0008 * i * j,
                    )
                )
    return cal, val, cubes, finalists


def test_render_all_diagnostics(tmp_path):
    pytest.importorskip("matplotlib")
    from matplotlib.image import imread

    cal, val, cubes, finalists = _data()
    assert (len(cal), len(val), len(cubes)) == (588, 43, 344)
    charts.plot(tmp_path, cal[::-1], val[::-1], cubes[::-1], finalists)
    assert len(charts.FIGURES) == 5
    assert {p.name for p in tmp_path.iterdir()} == set(charts.FIGURES)
    for name in charts.FIGURES:
        img = imread(tmp_path / name)
        assert img.shape[0] >= 1000 and img.shape[1] >= 1500 and img.std() > 0.08


@pytest.mark.parametrize("table", [0, 1, 2])
def test_reject_incomplete_grid_or_duplicate_result(tmp_path, table):
    data = _data()
    data[table][0] = data[table][-1]
    with pytest.raises(ValueError):
        charts.plot(tmp_path, *data)
    assert not list(tmp_path.iterdir())


def test_paired_delta_uses_same_cube_tuned_v2_and_fixed_qual():
    _, _, rows, _ = _data()
    for row in rows:
        if row["mode"] == "base" and row["model"] == "v2":
            row["balanced_continuity"] = 0
    ids = sorted({r["cube"] for r in rows})
    data = {(r["cube"], r["model"], r["mode"]): r for r in rows}
    panel = charts._delta(data, ids, ["b3_6000", "qual"], "balanced_continuity")
    np.testing.assert_allclose(panel[0], -0.3 - np.arange(8) * 0.08)
    np.testing.assert_allclose(panel[1], 6.3 - np.arange(8) * 1.68)


@pytest.mark.parametrize("table", [1, 2])
def test_reject_mismatched_operating_point(tmp_path, table):
    data = _data()
    data[table][1]["threshold"] = 0.12
    with pytest.raises(ValueError, match="setting"):
        charts.plot(tmp_path, *data)
    assert not list(tmp_path.iterdir())
