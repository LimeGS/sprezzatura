"""Position-matched width and separation checks on analytic response fields."""

import json
import struct

import numpy as np
import pytest
from fiber9q.tracing import diag_geometry as g
from fiber9q.tracing import map_profiles


def _fixture(tmp_path, traces):
    points = np.arange(6, 23, 0.5)
    truth = tmp_path / "truth.bin"
    with truth.open("wb") as out:
        out.write(struct.pack("<I", len(traces)))
        for f, parent, x, y, direction in traces:
            out.write(struct.pack("<IiI", f, parent, len(points)))
            for z in points[:: (direction or 1)]:
                pos = (x, y, z) if direction else (z, y, x)
                out.write(struct.pack("<3f", *pos))
    row = {
        "id": "synthetic",
        "split": "validation",
        "scroll": "s1a",
        "voxel_size_um": 9,
        "shape": [30, 36, 30],
        "counts": {"instances": len(traces), "points": len(points) * len(traces)},
    }
    return row, truth, np.indices(row["shape"])


def _map(tmp_path, name, v, h=None):
    path = tmp_path / name
    np.asarray([v, h if h is not None else np.zeros_like(v)], dtype="<f4").tofile(path)
    return path


def test_profile_intersection_and_uncensored_population(tmp_path):
    row, truth, (_, y, x) = _fixture(tmp_path, [(1, 1, 10, 8, 1), (1, 2, 10, 25, 1)])
    a = np.exp(-0.5 * ((x - 10) ** 2 + (y - 8) ** 2))
    b = np.exp(-0.12 * ((x - 10) ** 2 + (y - 25) ** 2))
    paths = {
        "both": _map(tmp_path, "both", np.maximum(a, b)),
        "first": _map(tmp_path, "first", a),
        "broad": _map(tmp_path, "broad", np.maximum(a, b**0.2)),
    }
    doc = g.measure(row, truth, paths)
    assert json.loads(json.dumps(doc, allow_nan=False)) == doc
    profiles = doc["profiles"]
    first = profiles["first"]
    broad = profiles["broad"]
    assert first["support"] == 208
    assert first["undetected"] == broad["fwhm_censored"] == 104
    assert first["common_peaks"] == first["common_widths"] == 104
    assert first["fwhm_um"] == pytest.approx(profiles["both"]["fwhm_um"])
    assert first["peak_abs_um"] == 0.0
    assert first["mean_profile"][0] == pytest.approx(0.5)
    assert first["contrast"] < profiles["both"]["contrast"]
    assert broad["fwhm_um"] == pytest.approx(first["fwhm_um"], abs=0.01)
    assert doc["parallels"]["both"]["support"] == 0
    paths["second"] = _map(tmp_path, "second", b)
    profile = g.measure(row, truth, paths)["profiles"]["first"]
    assert profile["common_widths"] == profile["common_peaks"] == 0
    assert profile["fwhm_um"] is None and profile["peak_abs_um"] is None


def test_profiles_match_reference_including_saturated_plateaux():
    rng = np.random.default_rng(12)
    signals = rng.choice([0, 0.25, 0.5, 1], size=(69, len(map_profiles._GRID)))
    x = map_profiles._GRID
    signals = np.vstack((signals, 0.7 + 0.2 * np.exp(-(x**2)), np.exp(-((x - 1) ** 2))))
    ref = map_profiles._summary(signals)
    got = g._profiles({"m": signals})["m"]
    for key in (
        "detected",
        "undetected",
        "fwhm_valid",
        "fwhm_censored",
        "peak_abs_um",
        "fwhm_um",
        "mean_profile",
        "contrast",
    ):
        assert got[key] == ref[key]


def test_same_family_pairs_and_missing_replies(tmp_path):
    row, truth, (_, y, x) = _fixture(tmp_path, [(2, 1, 8, 10, 1), (2, 2, 14, 10, -1)])
    lines = (y == 10) & ((x == 8) | (x == 14))
    zeros = np.zeros_like(lines)
    paths = {
        "sharp": _map(tmp_path, "sharp", zeros, lines),
        "bridge": _map(tmp_path, "bridge", zeros, (y == 10) & (x >= 8) & (x <= 14)),
    }
    a = g.measure(row, truth, paths)
    sharp, bridge = a["parallels"].values()
    assert sharp["support"] == sharp["common"] == sharp["two_peaks"] == 1
    assert sharp["valley_depth"] == 1.0
    assert bridge["valley_depth"] == bridge["two_peak_rate"] == 0.0
    assert bridge["both"] == 1
    assert [w["support"] for w in sharp["by_distance"].values()] == [1, 0, 0]
    paths["wrong"] = _map(tmp_path, "wrong", lines)
    b = g.measure(row, truth, paths)
    assert b["parallels"]["sharp"]["common"] == 0
    assert b["parallels"]["sharp"]["valley_depth"] is None
    assert b["parallels"]["wrong"]["both"] == 0
    assert b["parallels"]["wrong"]["two_peak_rate"] == 0.0


@pytest.mark.parametrize(
    "other",
    [
        (1, 1, 14, 10, 1),
        (2, 2, 14, 10, 1),
        (255, 2, 14, 10, 1),
        (1, 2, 14, 15, 0),
        (1, 2, 9, 10, 1),
        (1, 2, 20, 10, 1),
        # An oblique sample along the same neighbour exceeds three voxels.
        # Its nearest transverse sample is still below the 27 µm limit.
        (1, 2, 10.96, 10, 1),
    ],
)
def test_no_same_parent_mixed_crossing_or_duplicate_pairs(tmp_path, other):
    row, truth, _ = _fixture(tmp_path, [(1, 1, 8, 10, 1), other])
    assert not len(g._pairs(row, truth)[1])


def test_nearest_pair_at_lower_limit_is_included(tmp_path):
    row, truth, _ = _fixture(tmp_path, [(1, 1, 8, 10, 1), (1, 2, 11, 10, 1)])
    np.testing.assert_array_equal(g._pairs(row, truth)[2], [3.0])


def test_empty_paired_support_plot_and_validation(tmp_path):
    row, truth, (_, y, x) = _fixture(tmp_path, [(1, 1, 8, 10, 1), (1, 2, 13, 10, 1)])
    path = _map(tmp_path, "zero", x * 0)
    keys = ["b3_6000", "b3_10000", "v2", "qual", "E1_prob", "E3_logit", "E5_rank"]
    paths = dict.fromkeys(keys, path)
    a = g.measure(row, truth, paths)
    _map(tmp_path, "zero", (y == 10) & ((x == 8) | (x == 13)))
    b = g.measure({**row, "id": "next"}, truth, paths)
    c = g.aggregate([a, b])
    assert json.loads(json.dumps(c, allow_nan=False)) == c
    assert c["order"] == keys
    assert c["profiles"]["qual"]["fwhm_um"] is None
    q = c["parallels"]["qual"]
    assert q["support"] == 2 and q["valley_depth"] == 1.0
    assert q["two_peak_rate"] == 0.5
    g.plot(tmp_path, c)
    for name in ("profiles.png", "parallels.png"):
        assert (tmp_path / name).read_bytes().startswith(b"\x89PNG")
    with pytest.raises(ValueError, match="paired"):
        g.aggregate([a, a])
    with pytest.raises(ValueError, match="validation"):
        g.measure({**row, "split": "calibration"}, truth, paths)
    path.write_bytes(b"invalid")
    with pytest.raises(ValueError, match="map"):
        g.measure(row, truth, paths)


def test_interpolation_and_saddle_reject_monotone_shoulders():
    rng = np.random.default_rng(173)
    loc = rng.uniform(0, 7, (17, 33, 3))
    vh = rng.uniform(0, 0.5, (2, 8, 8, 8)).astype("<f4")
    assert np.array_equal(g._sample(vh, loc), map_profiles._sample(vh, loc)[0])
    with pytest.raises(ValueError, match="response"):
        g._sample(vh + 1, loc)
    ramp = abs(g._AXIS - 0.5)
    peaks = np.maximum(0.8, 1 - abs(ramp - 0.5))
    both, depth, separate = g._saddle(np.stack([ramp, peaks]), np.array([6, 6]))
    assert both.tolist() == [True, True]
    assert depth.tolist() == pytest.approx([1, 0.2])
    assert separate.tolist() == [False, True]
