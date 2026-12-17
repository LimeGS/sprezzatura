"""Anchor selection, profile metrology and template controls on analytic fields."""

import json
import struct

import numpy as np
import pytest
from fiber9q.tracing import map_profiles as m


def _tube(tmp_path, traces):
    """Write separate subvoxel XYZ lines along Z. Each step is half a sample."""
    shape = [25, 31, 21]
    truth = tmp_path / "truth.bin"
    with truth.open("wb") as handle:
        handle.write(struct.pack("<I", len(traces)))
        for f, x, y in traces:
            handle.write(struct.pack("<IiI", f, 1, 33))
            for z in np.arange(4, 20.25, 0.5):
                handle.write(struct.pack("<3f", x, y, z))
    row = {
        "scroll": "s1a",
        "split": "validation",
        "voxel_size_um": 9,
        "shape": shape,
        "counts": {"instances": len(traces), "points": 33 * len(traces)},
    }
    return row, truth, np.zeros((2, *shape), np.float32)


def test_crossings_and_templates():
    x = m._GRID
    y = np.maximum(1 - abs(x - 0.5) / 2, 0)
    row = m._summary(y[None])
    assert row["fwhm_um"] == pytest.approx(18.0)
    assert row["peak_signed_um"] == row["peak_abs_um"] == 4.5
    assert row["contrast"] == 0.75
    assert row["mean_profile"][0] == 0.75
    row = m._summary(np.exp(-0.5 * (x / 1.5) ** 2)[None])
    assert row["gaussian_mae_r2"] == pytest.approx(0.0)
    assert row["fwhm_um"] == pytest.approx(9 * 1.5 * np.sqrt(8 * np.log(2)), abs=0.2)
    row = m._summary(((abs(x) <= 1) * 1.0)[None])
    assert row["tube_mae_r1"] == 0.0
    assert row["tube_mae_r2"] > 0 and row["peak_abs_um"] == 0.0


def test_censored_missing_and_split_maxima_are_not_perfect():
    x = m._GRID
    signals = np.array(
        [
            np.exp(-0.01 * x * x),
            np.zeros_like(x),
            np.ones_like(x),
            np.exp(-((x - 2) ** 2)),
            np.exp(-((abs(x) - 1) ** 2)),
        ]
    )
    row = m._summary(signals)
    assert row["support"] == 5 and row["detected"] == 1 and row["undetected"] == 4
    assert row["fwhm_censored"] == 1 and row["fwhm_valid"] == 0
    assert row["fwhm_um"] is None
    assert row["mean_profile"][0] == pytest.approx(signals[:, m._MID].mean())


def test_preinterpolation_temperature_and_zyx():
    xyz = np.zeros((2, 2, 2, 2))
    xyz[0, 0, 0, 0] = 0.1
    xyz[1, 0, 0, 0] = 0.1
    xyz[1, 0, 0, 1] = 1.0
    positions = np.array(
        [[[0.0, 0.0, 0.5], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]]
    )
    values = m._sample(xyz, positions)
    np.testing.assert_allclose(values[0, 0], [0.6, 0.2, 0.0, 1.0])
    np.testing.assert_allclose(values[2, 0], [(1 + 1 / 17) / 2, 1 / 17, 0.0, 1.0])
    xyz[0, 0, 0, 1] = 0.5
    with pytest.raises(ValueError, match="Invalid response"):
        m._sample(xyz, positions)


def test_oblique_rays_family_split_and_valid_widths(tmp_path):
    row, truth, maps = _tube(tmp_path, [(1, 9.0, 8.0), (2, 9.0, 23.0)])
    _, y, x = np.indices(row["shape"])
    maps[0] = np.exp(-0.5 * ((x - 9.0) ** 2 + (y - 8.0) ** 2))
    out = m.profiles(row, truth, maps)
    assert json.loads(json.dumps(out, allow_nan=False)) == out
    assert [s["temperature"] for s in out] == list(m.TEMPERATURES)
    for s in out:
        assert s["support"] == 200
        assert s["detected"] == s["fwhm_valid"] == 100
        assert s["by_family"]["v"]["detected"] == 100
        assert s["by_family"]["h"]["detected"] == 0
        assert s["by_family"]["h"]["peak_abs_um"] is None
        assert s["peak_abs_um"] == 0.0
        assert s["radii_um"] == list(np.arange(0, 36.01, 2.25))
        assert s["mean_profile"][0] == pytest.approx(0.5)
    assert out[0]["fwhm_um"] == pytest.approx(9 * np.sqrt(8 * np.log(2)), abs=2.0)
    assert out[0]["contrast"] < out[-1]["contrast"]


def test_ambiguous_neighbours_and_faces_excluded(tmp_path):
    row, truth, maps = _tube(
        tmp_path, [(1, 9.0, 8.0), (255, 9.0, 10.0), (2, 3.0, 23.0)]
    )
    for s in m.profiles(row, truth, maps):
        assert s["support"] == s["retained_anchors"] == 0
        assert s["mean_profile"] == [None] * 17
        assert s["contrast"] is None and s["gaussian_mae_r2"] is None
        assert s["tube_mae_r0_5"] is None
    with pytest.raises(ValueError, match="validation"):
        m.profiles({**row, "split": "test"}, truth, maps)
    with pytest.raises(ValueError, match="maps"):
        m.profiles(row, truth, maps[:, 1:])
    truth.write_bytes(truth.read_bytes()[:-1])
    with pytest.raises(ValueError, match="size"):
        m.profiles(row, truth, maps)
