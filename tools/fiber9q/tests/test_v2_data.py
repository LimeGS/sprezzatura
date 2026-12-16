"""Exercise the V2 directed sampler without using the held-out scroll."""

import json

import numpy as np
import pytest
import torch
from fiber9.sparse import edges
from fiber9q import data
from fiber9q.v2_data import _kind, _pools, train_dataset
from torch.utils.data import DataLoader


def _cohort(tmp_path, monkeypatch, *, simple=False, reviewed=False):
    # Two lines one voxel apart, plus a third line through the first.
    a = np.arange(1, 29, 0.5, dtype="f4")
    q = np.full_like(a, 11)
    lines = [
        np.stack(points, 1) for points in ((a, q, q), (q, a, q + 1), (q + 7, a, q))
    ]
    if simple:
        lines = lines[:1]
    ids = np.repeat(np.arange(1, len(lines) + 1, dtype="i4"), len(a))
    np.savez(
        tmp_path / "labels.npz",
        instances=ids,
        parent=ids,
        families=np.minimum(ids, 2).astype("u1"),
        points_zyx=np.vstack(lines),
    )
    ct = np.random.default_rng(7).integers(256, size=(32,) * 3, dtype="u1")
    np.save(tmp_path / "ct.npy", ct)
    row = {
        "id": "case",
        "split": "train",
        "scroll": "s5",
        "shape": list(ct.shape),
        "voxel_size_um": 9,
        "annotations": "labels.npz",
        "ct": "ct.npy",
    }
    if reviewed:
        bg = np.zeros_like(ct)
        bg[-1, -1, -1] = 1
        np.save(tmp_path / "background.npy", bg)
        row["background"] = "background.npy"
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps([row]))
    monkeypatch.setattr(data, "_verified", lambda _: ("fixture", {"train": [row]}))
    return data.Cohort(path)


def test_candidates_use_exact_axes_parent_and_tangent_rules():
    # Flattened voxels [0, 0, 7] and [0, 1, 0] must never form a link.
    v = np.array([[0, 0, 7], [0, 1, 0], [0, 5, 0], [1, 5, 0], [5, 5, 0], [5, 5, 1]])
    cells = {
        "v": v,
        "ids": np.arange(1, 7),
        "parent": np.array([1, 2, 3, 3, 4, 5]),
        "family": np.array([1, 2, 1, 2, 1, 2]),
        "valid": np.array([1, 1, 1, 1, 0, 1], bool),
    }
    reg = {"ct": np.empty((8,) * 3), "cells": cells}
    np.testing.assert_array_equal(_pools(reg, 8)["link"], [[0, 3, 0]])
    cells["family"][:] = 255
    assert all(len(p) == 0 for p in _pools(reg, 8).values())
    cells["family"][1] = 1
    # Keep only ambiguous sites near a known tangent.
    assert len(_pools(reg, 8)["uncertain"]) == 0
    cells["family"][-1] = 2
    np.testing.assert_array_equal(_pools(reg, 8)["uncertain"], [[5, 5, 0]])


def test_families_and_modes_remain_balanced(tmp_path, monkeypatch):
    c = _cohort(tmp_path, monkeypatch)
    ds = train_dataset(c, 40, 8, seed=7)
    for group in range(5):
        for slot in range(2):
            indices = range(group * 8 + slot, (group + 1) * 8, 2)
            assert sorted(_kind(i) for i in indices) == [0, 0, 1, 2]
            assert sorted(ds.descriptor(i)[1] for i in indices if not _kind(i)) == [
                1,
                2,
            ]
    for i in range(len(ds)):
        row = ds[i]
        assert row["sample_kind"].item() == _kind(i)
        if _kind(i) == 1:
            assert (edges(row)[1] == -1).any()
        if _kind(i) == 2:
            assert (row["centre"] & (row["instances"] == 0)).any()
    for i in (-1, len(ds)):
        with pytest.raises(IndexError):
            ds[i]


def test_absolute_resume_across_workers(tmp_path, monkeypatch):
    c = _cohort(tmp_path, monkeypatch)
    full = train_dataset(c, 14, 16, seed=141)
    tail = train_dataset(c, 8, 16, seed=141, start=6)
    loader = DataLoader(tail, batch_size=2, collate_fn=data.collate, num_workers=2)
    for step, batch in enumerate(loader):
        i = 6 + 2 * step
        expected = data.collate([full[i], full[i + 1]])
        assert batch["sample_kind"].shape == (2,)
        assert (batch["sample_kind"] == 0).sum() == 1
        for name in expected:
            assert torch.equal(batch[name], expected[name]), name


def test_fallback_keeps_exact_original_and_rejects_wrong_role(tmp_path, monkeypatch):
    c = _cohort(tmp_path, monkeypatch, simple=True)
    ds = train_dataset(c, 8, 8, seed=72)
    original = c.train(8, 8, seed=72)
    for i in range(8):
        row = ds[i]
        assert row.pop("sample_kind") == 0
        for k, v in original[i].items():
            assert torch.equal(row[k], v)
    c._parts["train"][0]["split"] = "search"
    with pytest.raises(ValueError, match="S5"):
        train_dataset(c, 8, 8, seed=72)


def test_reviewed_background_draw_keeps_priority(tmp_path, monkeypatch):
    c = _cohort(tmp_path, monkeypatch, reviewed=True)
    ds = train_dataset(c, 8, 8, seed=72)
    assert _kind(1) == 1 and ds.descriptor(1)[2]
    row = ds[1]
    assert row["sample_kind"] == 0
    assert (row["semantic"] == 0).sum() == 1
