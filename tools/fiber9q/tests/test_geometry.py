"""Boundary, sparse truth and native ridge regressions for the 9 µm head."""

import json
import os
from pathlib import Path

import numpy as np
import pytest
import torch
from fiber9q import geometry as g


def ribbons(n=24):
    z, y, x = np.indices((n, n, n)) - n // 2
    t = np.zeros((1, 16, n, n, n), np.float32)
    t[:, 1] = 3 - (x + 2.3) ** 2 - (y + 2.3) ** 2 / 4
    t[:, 2] = 3 - (x - 2.3) ** 2 - (z - 2.3) ** 2 / 4
    return t


def batch(origin=(0, 0, 0), cube="a"):
    return {"window": {"cube": cube, "origin_zyx": list(origin), "split": "validation"}}


def test_no_worker_is_diagnostic_only():
    x = torch.from_numpy(ribbons()).bfloat16()
    r = g.compare(x, x, {})
    assert not r["passed"] and r["maps_passed"] and r["penalty"] == 0
    assert r["violations"] == ["native_ridge_missing"]
    assert r["risk_metric"] != "ridge-margin-v1"
    assert not g.summarize([r], [])["passed"]
    json.dumps(r, allow_nan=False)


def test_no_edges_or_unknowns_as_negatives():
    x = ribbons()
    y = np.full_like(x[:, 0], 255, dtype=np.uint8)
    y[0, 1, 10, 10] = 1
    y[0, 14, 1, 14] = 2
    centre = y != 255
    x[:, 4] = -1
    x[:, 7] = np.arctanh(0.5)
    b = {
        "semantic": y,
        "centre": centre,
        "direction_valid": centre,
        "offset_valid": centre,
        "direction": -x[:, 4:7],
        "offset": np.zeros_like(x[:, 7:10]),
    }
    r = g.truth(x, b)
    assert r["reviewed_fpr"] is None and r["reviewed_voxels"] == 0
    assert r["annotated_voxels"] == 2 and r["recall_exact"] == 1
    assert r["axis_balanced_accuracy"] == 1 and r["axial_deg"] == 0
    assert r["offset_median_samples"] == pytest.approx(0.25)
    assert r["link_recall"] is None and r["false_bridge_rate"] is None
    y[0, 2, 10, 10] = 0
    assert g.truth(x, b)["reviewed_fpr"] == 1
    json.dumps(r, allow_nan=False)


def test_rim_is_not_hidden_by_core():
    x = ribbons()
    y = x.copy()
    y[:, 1, 0] = -1000
    r = g.compare(x, y, {})
    assert r["metrics"]["dice_by_family"] == [1.0, 1.0]
    assert "edge.v.dice" in r["violations"] and r["penalty"] > 1


def test_one_weak_bridge_can_preserve_dice_and_break_connectivity():
    x = np.zeros_like(ribbons())
    x[:, 0] = 4
    x[:, 1, 8:16, 8:16, 8:11] = 8
    x[:, 1, 8:16, 8:16, 12:16] = 8
    x[:, 1, 10, 10, 11] = 4.01
    y = x.copy()
    y[:, 1, 10, 10, 11] = 4.03
    r = g.compare(x, y, {})
    assert r["metrics"]["dice_by_family"][0] > 0.995
    assert r["metrics"]["probability_mae"] < 0.001
    assert "v.connectivity" in r["violations"]
    assert r["metrics"]["full"]["v"]["topology"]["merges"] == 1
    assert g.compare(y, x, {})["metrics"]["full"]["v"]["topology"]["splits"] == 1


def test_geometry_heads_and_padded_signed_links():
    x = ribbons()
    x[:, 4] = 1
    x[:, 10, 0, 0, :2] = [2, -2]
    y = x.copy()
    y[:, 4] = -1
    b = {"edge_index": np.array([[0, 1, 2**32]]), "edge_sign": np.array([[1, -1, 0]])}
    assert g.compare(x, y, b)["maps_passed"]
    y[:, 4] = 0
    y[:, 5] = 1
    y[:, 7] = 1
    y[:, 10] *= -1
    r = g.compare(x, y, b)
    assert {
        "axis_median_deg",
        "offset_median_samples",
        "new_bridges",
        "new_breaks",
    } <= set(r["violations"])
    assert r["metrics"]["heads"]["axis_median_deg"] == 90


def test_seams_use_the_same_physical_points():
    x = ribbons()
    y = np.roll(x, -4, axis=4)
    a, b = batch(), batch((0, 0, 4))
    r = g.overlap(x, x, a, y, y, b)
    assert r["passed"] and r["metrics"]["v"]["reference_mae"] == 0
    assert r["metrics"]["voxels"] == 24 * 24 * 20
    assert not g.overlap(x, x, a, y, x, b)["passed"]
    for invalid in (a, batch((0, 0, 24)), batch((0, 1, 0), "other")):
        with pytest.raises(ValueError):
            g.overlap(x, x, a, y, y, invalid)


def test_bad_input_fails_closed():
    x = ribbons()
    with pytest.raises(ValueError):
        g.compare(x, x, {}, border=7)
    x[:, 15, 0, 0, 0] = np.inf
    with pytest.raises(ValueError, match="nonfinite"):
        g.compare(x, x, {})


def test_native_ridge_and_nonempty_evidence():
    worker = os.getenv("SPREZZATURA_NN")
    if not worker:
        worker = Path(__file__).resolve().parents[3] / "build/cpp/sprezzatura-nn"
        if not worker.is_file():
            pytest.skip("set SPREZZATURA_NN to a built native ridge worker")
    x = ribbons()
    y = np.roll(x, -4, axis=4)
    seam = g.overlap(x, x, batch(), y, y, batch((0, 0, 4)))
    r = g.compare(x, x, {}, worker=worker)
    assert all(row["matched_nodes"] >= 1 for row in r["metrics"]["ridge"])
    assert r["risk_metric"] == "ridge-margin-v1" and r["passed"]
    assert g.summarize([r], [seam])["passed"]
    assert not g.summarize([r], [])["passed"]
    empty = np.zeros_like(x)
    empty[:, 0] = 10
    no_evidence = g.compare(empty, empty, {}, worker=worker)
    assert no_evidence["passed"]
    assert not g.summarize([no_evidence], [seam])["passed"]
    shifted = g.compare(x, y, {}, worker=worker)
    assert "max_unmatched[0]" in shifted["violations"]
    assert not g.summarize([r, shifted], [seam])["passed"]
    json.dumps(shifted, allow_nan=False)


def test_link_survival_requires_two_detected_endpoints():
    x = ribbons()
    x[:, 3, :, 10, 10] = 10
    y = x.copy()
    y[:, 3, 1, 10, 10] = -10
    b = {"edge_index": np.array([[10 * 24 + 10]]), "edge_sign": np.array([[1]])}
    r = g.compare(x, y, b)
    assert r["metrics"]["heads"]["new_breaks"] == 0
    assert "lost_continuity" in r["violations"]
    b["edge_index"][0, 0] = 24**3 - 1
    with pytest.raises(ValueError, match="boundary"):
        g.compare(x, y, b)
