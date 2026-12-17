"""Render complete matched panels, including missing profile support."""

import numpy as np
import pytest
from fiber9q.tracing import map_charts as charts


def _data():
    rows, stats, cubes = [], {}, []
    x = np.linspace(0, 36, 17)
    for i, model in enumerate(("b3_6000", "b3_10000", "v2", "qual")):
        stats[model] = {"temperatures": []}
        for t in (1.0, 0.75, 0.5, 0.35, 0.25):
            width = 14 + 5 * t - i * 2
            p = np.exp(-((x / width) ** 2))
            row = {
                "model": model,
                "temperature": t,
                "balanced_continuity": 0.2 + 0.035 * i - 0.04 * (t - 0.7) ** 2,
                "skeleton_recall": 0.49 + 0.02 * i + t * 0.08,
                "entropy_bits": 0.3 * t / (1 + i),
                "intermediate_share": 0.15 * t / (1 + i),
                "top10_exact": 0.65 + i * 0.05,
                "top10_near": 0.74 + i * 0.03,
                "radii_um": x.tolist(),
                "mean_profile": p.tolist(),
                "fwhm_um": width * 2,
                "peak_abs_um": 3 - i * 0.4 + t**2,
                "contrast": 0.43 + i * 0.09 - 0.2 * t,
            }
            for radius, key in zip([0.5, 1, 2, 3], charts._TUBE, strict=True):
                row[key] = np.abs(p - (x <= radius * 9)).mean()
            rows.append(row)
            hist = np.arange(100) ** (1 + i)
            stats[model]["temperatures"].append(
                {"temperature": t, "histogram": hist.tolist()}
            )
            for j in range(8):
                cubes.append(
                    {
                        **row,
                        "cube": f"s1_00497_01497_{3497 + j:05d}_256",
                        "peak_abs_um": None if j == 1 else row["peak_abs_um"] + j / 3,
                    }
                )
    return rows, stats, cubes


def test_chart_render(tmp_path):
    pytest.importorskip("matplotlib")
    from matplotlib.image import imread

    rows, stats, cubes = _data()
    for row in rows:
        if row["model"] == "qual":
            row.update(fwhm_um=None, mean_profile=[None] * 17)
    charts.plot(tmp_path, rows[::-1], stats, cubes[::-1])
    for name in ("summary", "profiles", "shape"):
        image = imread(tmp_path / f"{name}.png")
        assert image.shape[0] >= 1000 and image.shape[1] >= 1500 and image.std() > 0.08


def test_reject_matrix_errors(tmp_path):
    pytest.importorskip("matplotlib")
    rows, stats, cubes = _data()
    with pytest.raises(ValueError):
        charts.plot(tmp_path, rows[:-1], stats, cubes)
    with pytest.raises(ValueError):
        charts.plot(tmp_path, rows, stats, cubes + [cubes[-1]])


def test_require_distinct_b3_steps():
    rows, _, cubes = _data()
    assert len(rows) == 20 and len(cubes) == 160
    assert tuple(charts._MODELS) == ("b3_6000", "b3_10000", "v2", "qual")
    assert [m[0] for m in charts._MODELS.values()] == [
        "B3-6000",
        "B3-10000",
        "V2-6000",
        "Qual V2",
    ]
    for model in ("b3_6000", "b3_10000"):
        with pytest.raises(ValueError):
            charts._matrix([r for r in rows if r["model"] != model])
        with pytest.raises(ValueError):
            charts._matrix(
                [
                    {**r, "model": "b3" if r["model"] == model else r["model"]}
                    for r in rows
                ]
            )
