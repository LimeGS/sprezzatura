"""Presence measurements use held validation support and equal voxel budgets."""

import csv
import json
import struct

import numpy as np
import pytest
from fiber9q.tracing import refine_maps as maps


def _fixture(tmp_path, sites, name="one"):
    # Each run crosses two samples in one voxel in the native XYZ convention.
    shape = [4, 5, 7]
    row = {
        "shape": shape,
        "id": name,
        "scroll": "s1a",
        "split": "validation",
        "voxel_size_um": 9,
        "counts": {"instances": len(sites), "points": 2 * len(sites)},
    }
    t = tmp_path / "truth.bin"
    with t.open("wb") as stream:
        stream.write(struct.pack("<I", len(sites)))
        for f, z, y, x in sites:
            stream.write(struct.pack("<IiI6f", f, 1, 2, x, y, z, x + 0.1, y, z))
    return row, t, np.zeros((2, *shape), dtype="<f4")


def _compare(row, t, left, right):
    v2 = t.with_name("v2.bin")
    qual = t.with_name("qual.bin")
    left.tofile(v2)
    right.tofile(qual)
    return maps.compare_cube(row, v2, qual, t)


def test_family_and_distance(tmp_path):
    row, t, p = _fixture(
        tmp_path,
        [(1, 1, 1, 4), (2, 3, 4, 2), (255, 0, 0, 0), (1, 2, 2, 2), (2, 2, 2, 2)],
    )
    zyx, family = maps.annotated_cells(row, t)
    assert zyx.tolist() == [[1, 1, 4], [3, 4, 2]] and family.tolist() == [1, 2]
    q = p.copy()
    p[:, 1, 1, 4] = [0.4, 0.1]  # Above or equal to threshold in total.
    p[0, 3, 4, 2] = 0.8  # Wrong family directly on H.
    p[1, 3, 4, 1] = 0.9  # Correct H one voxel away.
    q[0, 1, 2, 5] = 0.8  # Diagonal outside 9 µm.
    q[:, 3, 4, 2] = 0.25  # Equal channels, no family vote.
    result = _compare(row, t, p, q)
    stats = maps._pooled([result])
    all_axes, v, h = stats[3:6]
    assert all_axes["value"] == 0.5 and all_axes["support"] == 2
    assert all_axes["v2_recall"] == 1 and all_axes["v2_family_recall"] == 0.5
    assert all_axes["qual_recall"] == 0.5 and all_axes["qual_family_recall"] == 0
    assert all_axes["v2_family_recall_1vx"] == 1
    assert all_axes["qual_family_recall_1vx"] == 0
    assert all_axes["delta_family_recall_pp"] == 50
    assert v["v2_family_recall"] == 1 and h["v2_family_recall"] == 0
    assert all_axes["map_dice"] == pytest.approx(2 / 5)
    assert all_axes["map_mae"] == pytest.approx(2.5 / 140)
    assert stats[6]["v2_recall"] == 0.5


def test_ties_and_no_wrap(tmp_path):
    row, t, p = _fixture(tmp_path, [(1, 0, 1, 0)])
    p[0, 0, 0, 6] = 1
    result = _compare(row, t, p, p)
    for r in maps._pooled([result]):
        if r["mode"] == "density":
            assert r["v2_density"] == r["value"] == r["qual_density"]
            assert r["map_dice"] == 1 and r["qual_tie_share"] == 139 / 140
        elif r["family"] == "h":
            assert r["v2_recall"] is None and r["delta_recall_pp"] is None
        else:
            assert r["v2_recall_1vx"] == 0
    mask, ties = maps._mask(np.zeros((1 << 20) + 3), 0, 1 + (1 << 20))
    assert ties == len(mask)
    assert mask[:-2].all() and not mask[-2:].any()


def test_publish_uses_micro_average(tmp_path):
    row, t, p = _fixture(tmp_path, [(1, 1, 1, 4)])
    p[0, 1, 1, 4] = 0.9
    one = _compare(row, t, p, p)
    row, t, p = _fixture(tmp_path, [(2, 1, 1, 4), (1, 2, 2, 2)], "two")
    two = _compare(row, t, p, p)
    expected = maps.publish_maps(tmp_path, [one, two])
    assert json.loads((tmp_path / "presence.json").read_text()) == expected
    assert expected["summary"][0]["support"] == 3
    assert expected["summary"][0]["v2_family_recall"] == 1 / 3
    assert (
        len(list(csv.DictReader((tmp_path / "presence.csv").read_text().splitlines())))
        == 54
    )
    with pytest.raises(ValueError):
        maps.publish_maps(tmp_path, [one, one])
    with pytest.raises(ValueError):
        maps.publish_maps(tmp_path, [])


@pytest.mark.parametrize("value", [-1, 1.01, np.nan, np.inf, 0.55])
def test_invalid_probabilities(tmp_path, value):
    row, t, p = _fixture(tmp_path, [(1, 0, 0, 0)])
    q = p.copy()
    q[:, -1, -1, -1] = value
    with pytest.raises(ValueError):
        _compare(row, t, p, q)


def test_integrity(tmp_path):
    row, t, p = _fixture(tmp_path, [(1, 0, 0, 0)])
    for field, bad in (("scroll", "s3"), ("split", "test"), ("voxel_size_um", 8)):
        with pytest.raises(ValueError):
            _compare({**row, field: bad}, t, p, p)
    with pytest.raises(ValueError):
        _compare(row, t, p, p[0])
    t.write_bytes(t.read_bytes() + b"x")
    with pytest.raises(ValueError):
        _compare(row, t, p, p)


def test_family_swap_invisible_in_total_and_corrupt_pairs(tmp_path):
    row, t, p = _fixture(tmp_path, [(1, 1, 1, 4)])
    p[0, 1, 1, 4] = 1
    one = _compare(row, t, p, p[::-1])
    r = maps._pooled([one])[3]
    assert r["map_dice"] == 1 and r["map_mae"] == 0
    assert r["map_mae_v"] == r["map_mae_h"] == 1 / 140
    assert r["delta_family_recall_pp"] == 100
    one["counts"][-1]["qual"]["positive"] += 1
    with pytest.raises(ValueError, match="budgets"):
        maps._pooled([one])
    one["counts"][0]["qual"]["v"]["support"] += 1
    with pytest.raises(ValueError, match="support"):
        maps._pooled([one])


def _trace(path, *lines):
    path.write_bytes(
        b"SPZFIBR1"
        + b"".join(struct.pack("<BI6f", family, 2, *a, *b) for family, a, b in lines)
    )
    return path


def test_lattice_coverage_without_cross_curve_links(tmp_path):
    row, t, p = _fixture(
        tmp_path, [(1, 1, 1, 1), (1, 1, 1, 3), (1, 1, 1, 5), (2, 3, 3, 2)]
    )
    p[0, 1, 1, [1, 3]] = 0.9
    p[1, 3, 3, 2] = 0.9
    raw = tmp_path / "p.f32"
    p.tofile(raw)
    left = _trace(
        tmp_path / "v2.traces",
        (0, (0, 1, 1), (1, 1, 1)),
        (0, (5, 1, 1), (6, 1, 1)),
        (1, (0, 3, 2), (6, 3, 2)),
    )
    right = _trace(
        tmp_path / "qual.traces", (0, (0, 1, 1), (6, 1, 1)), (0, (0, 3, 3), (6, 3, 3))
    )
    rec = maps.compare_cube(row, raw, raw, t, traces=(left, right))
    doc = maps.publish_maps(tmp_path, [rec])
    r, v, h = doc["summary"][3:6]
    assert r["v2_lattice_trace_recall"] == 0.5
    assert r["v2_lattice_both"] == 0.25 and r["v2_lattice_map_only"] == 0.5
    assert r["v2_lattice_trace_only"] == 0.25
    assert r["v2_lattice_trace_recall_1vx"] == 0.75
    assert r["v2_lattice_both_1vx"] == 0.5 and r["v2_lattice_map_only_1vx"] == 0.25
    assert r["v2_lattice_trace_only_1vx"] == 0.25
    assert (
        v["qual_lattice_trace_recall"] == 1
        and v["v2_lattice_trace_recall_1vx"] == 2 / 3
    )
    assert h["qual_lattice_trace_recall_1vx"] == 0
    assert r["delta_lattice_trace_recall_pp"] == -25
    assert all(
        x["v2_lattice_trace_recall_1vx"] == 0.75
        for x in doc["summary"]
        if x["family"] == "all"
    )


def test_lattice_rejects_bad_inputs(tmp_path):
    row, t, p = _fixture(tmp_path, [(1, 1, 1, 3)])
    raw = tmp_path / "p.f32"
    p.tofile(raw)
    path = _trace(tmp_path / "empty")
    stats = maps.compare_cube(row, raw, raw, t, traces=(path, path))
    assert maps._pooled([stats])[0]["v2_lattice_trace_recall_1vx"] == 0
    with pytest.raises(ValueError, match="Mixed"):
        maps._pooled([stats, maps.compare_cube(row, raw, raw, t)])
    for bad in [
        b"",
        b"SPZFIBR1z",
        b"SPZFIBR1" + struct.pack("<BI6f", 0, 2, 0, 0, 0, 0, 0, 5),
    ]:
        path.write_bytes(bad)
        with pytest.raises(ValueError):
            maps.compare_cube(row, raw, raw, t, traces=(path, path))
