"""Control equal-density comparisons, paired gains and physical gaps before tracing."""

import csv
import json
import struct

import numpy as np
import pytest
from fiber9q.tracing import diag_maps as dm
from fiber9q.tracing import refine_maps as ref


def _fixture(root, runs, shape=(4, 5, 25)):
    truth = root / "truth.bin"
    with truth.open("wb") as out:
        out.write(struct.pack("<I", len(runs)))
        for family, xyz in runs:
            # Deliberately reuse a parent across disconnected runs.
            out.write(struct.pack("<IiI", family, 7, len(xyz)))
            out.write(np.asarray(xyz, "<f4").tobytes())
    row = {
        "id": "a",
        "shape": list(shape),
        "counts": {"points": sum(len(x) for _, x in runs), "instances": len(runs)},
        "scroll": "s1a",
        "split": "validation",
        "voxel_size_um": 9,
    }
    names = ["v2", "b3_6000", "b3_10000", "qual"] + [
        f"E{i}_{mode}" for i in range(1, 7) for mode in ("prob", "logit", "rank")
    ]
    paths = {model: root / model for model in names}
    array = np.zeros((2, *shape), dtype="<f4")
    for path in paths.values():
        array.tofile(path)
    return row, truth, paths, array


def _pick(rows, **keys):
    (row,) = [r for r in rows if all(r[k] == v for k, v in keys.items())]
    return row


def test_paired_complementarity_and_lattice(tmp_path):
    runs = [
        (f, [(x, 2, 2), (x + 0.1, 2, 2)])
        for f, x in [(1, 1), (2, 6), (1, 12), (1, 19), (255, 21)]
    ]
    row, truth, paths, p = _fixture(tmp_path, runs)
    p[0, 2, 2, 1] = 1
    p[:, 2, 2, 6] = 0.5  # Abstain at equal probabilities
    p[1, 2, 3, 6] = 0.5  # Correct at one voxel
    p[0, 2, 3, 13] = 0.5  # Diagonal outside tolerance
    p[0, 2, 2, 21] = 1
    p.tofile(paths["v2"])
    p[:] = 0
    p[1, 2, 2, 6] = 1
    p.tofile(paths["b3_6000"])
    p[:] = 0
    p[0, 2, 2, 12] = 1
    p.tofile(paths["b3_10000"])
    p[0, 2, 2, 19] = 1
    p.tofile(paths["qual"])
    doc = dm.measure(row, truth, paths)
    assert len(doc["density"]) == 22 * 3 * 3
    res = _pick(doc["density"], model="v2", budget=10, family="all")
    assert (res["support"], res["exact"], res["near"]) == (4, 0.25, 0.5)
    h = _pick(doc["density"], model="v2", budget=10, family="h")
    assert h["near"] == 1 and h["exact"] == 0
    oracle = _pick(doc["complementarity"], model="oracle", tolerance=0)
    assert (
        oracle["both"],
        oracle["v2_only"],
        oracle["model_only"],
        oracle["neither"],
    ) == (1, 0, 2, 1)
    pair = _pick(doc["complementarity"], model="b3_6000", tolerance=1)
    assert (pair["both"], pair["v2_only"], pair["model_only"], pair["neither"]) == (
        1,
        1,
        0,
        2,
    )
    qual = _pick(doc["complementarity"], model="qual", tolerance=1)
    assert qual["unique"] == 1
    pattern = _pick(doc["patterns"], tolerance=0, v2=0, b3_6000=0, b3_10000=1, qual=1)
    assert pattern["count"] == 1
    assert sum(r["count"] for r in doc["patterns"] if r["tolerance"] == 1) == 4
    assert _pick(doc["gaps"], model="v2")["runs"] == 4
    assert json.loads(json.dumps(doc, allow_nan=False)) == doc


def test_physical_gaps_use_arc_length_and_respect_run_boundaries(tmp_path):
    runs = [(1, [(x, y, 2) for x in np.arange(0, 20.1, 0.5)]) for y in [1, 3]]
    row, truth, paths, p = _fixture(tmp_path, runs)
    # On each run the one-voxel neighbourhood covers [0,1.5] and [16.5,20].
    p[0, 2, 1::2, [0, 18, 19]] = 1
    p.tofile(paths["v2"])
    result = dm.measure(row, truth, paths)
    v = _pick(result["gaps"], model="v2")
    assert v["length_um"] == 360
    assert v["covered_fraction"] == 0.25
    assert v["long_gap_fraction"] == 0.75
    assert v["continuous_fraction"] == 3.5 / 20
    assert v["max_gap_um"] == v["mean_longest_gap_um"] == 135
    b = _pick(result["gaps"], model="b3_6000")
    assert b["max_gap_um"] == 180
    assert b["covered_fraction"] == b["continuous_fraction"] == 0


def test_distinct_crossings_and_zero_length_edges(tmp_path):
    # After crossing x=.5, before y=.5, only the middle cell is within one voxel.
    a, b = (0.375, 0.125, 0), (0.875, 0.625, 0)
    row, truth, paths, p = _fixture(tmp_path, [(1, [a, b, b, a])])
    p[0, 0, 0, 2] = 1
    p.tofile(paths["v2"])
    g = _pick(dm.measure(row, truth, paths)["gaps"], model="v2")
    assert g["length_um"] == pytest.approx(9 * np.sqrt(2))
    assert g["continuous_fraction"] == pytest.approx(0.25)
    assert g["covered_fraction"] == pytest.approx(0.5)
    assert g["max_gap_um"] == pytest.approx(g["length_um"] / 4)
    assert g["long_gap_fraction"] == 0


def test_equal_scores_match_prior_rules_and_aggregation(tmp_path):
    runs = [(1, [(x, 0, 0), (x + 0.125, 0, 0)]) for x in (1, 7)]
    row, truth, paths, p = _fixture(tmp_path, runs, shape=(3, 3, 10))
    p[0] = 1
    p.tofile(paths["v2"])
    one = dm.measure(row, truth, paths)
    baseline = ref._pooled([ref.compare_cube(row, paths["v2"], paths["qual"], truth)])
    for s in baseline:
        if s["mode"] == "density":
            r = _pick(
                one["density"], model="v2", budget=s["value"] * 100, family=s["family"]
            )
            assert r["exact"] == s["v2_family_recall"]
            assert r["near"] == s["v2_family_recall_1vx"]
    row, truth, paths, p = _fixture(tmp_path, [(1, [(1, 0.75, 0), (1, 1.25, 0)])])
    two = dm.measure({**row, "id": "b"}, truth, paths)
    summary = dm.aggregate([one, two])
    r = _pick(summary["density"], model="v2", budget=10, family="all")
    assert r["support"] == 3 and r["exact"] == 2 / 3
    g = _pick(summary["gaps"], model="v2")
    assert g["covered_fraction"] == pytest.approx(1 / 3)
    assert g["mean_longest_gap_um"] == 1.5
    assert json.loads(json.dumps(summary, allow_nan=False)) == summary
    dm.plot(tmp_path, summary)
    for key in ("gaps", "density", "complementarity", "patterns"):
        if key != "patterns":
            assert (tmp_path / f"{key}.png").read_bytes().startswith(b"\x89PNG")
        with (tmp_path / f"{key}.csv").open() as stream:
            assert len(list(csv.DictReader(stream))) == 3 * len(summary[key])
    with pytest.raises(ValueError):
        dm.aggregate([one, one])
    two["density"][0]["model"] = "wrong"
    with pytest.raises(ValueError):
        dm.aggregate([one, two])
    p[0, 1, 2, 3] = np.nan
    p.tofile(paths["E6_rank"])
    with pytest.raises(ValueError):
        dm.measure(row, truth, paths)
