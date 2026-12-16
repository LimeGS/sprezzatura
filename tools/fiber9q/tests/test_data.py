"""Synthetic regression tests for spatial isolation and sub-voxel targets."""

from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest
import torch
from fiber9q import data


def _raw_rows():
    rows = []
    for scroll, count in (("s5", 15), ("s1a", 8), ("s3", 7)):
        for i in range(count):
            name = f"{scroll}_{i}"
            rows.append(
                {
                    "id": name,
                    "split": data.SPLIT[scroll],
                    "scroll": scroll,
                    "source": {"origin_zyx": [i * 256, 0, 0], "shape": [64] * 3},
                    "ct_sha256": "ct" + name,
                    "annotations_sha256": "ann" + name,
                }
            )
    return rows


def test_split_rank_is_fixed_and_duplicate_guard_is_physical():
    rows = _raw_rows()
    split = data._partition(rows[::-1])
    assert {s: len(v) for s, v in split.items()} == data.COUNTS
    assert split == data._partition(rows)
    assert split["train"][-1]["id"] == "s5_8"
    assert split["calibration"][0]["id"] == "s5_9"
    assert split["search"][0]["id"] == "s5_12"
    assert {r["scroll"] for r in split["test"]} == {"s3"}
    with pytest.raises(ValueError, match="roles"):
        data._partition(rows[:-1])
    for shift in (1, 196):
        wrong = deepcopy(rows)
        wrong[9]["source"]["origin_zyx"][0] -= shift
        with pytest.raises(ValueError, match="guard"):
            data._partition(wrong)
    for key in ("ct_sha256", "annotations_sha256"):
        wrong = deepcopy(rows)
        wrong[10][key] = rows[0][key]
        with pytest.raises(ValueError, match="Duplicate"):
            data._partition(wrong)


def _cube(tmp_path: Path, name: str = "unit"):
    ct = np.random.default_rng(33).integers(0, 240, size=(36, 36, 36), dtype="u1")
    ct[30, 7, 11] = 255
    z = np.arange(1.0, 34.0, 0.5)
    main = np.stack((z, np.full_like(z, 7.125), np.full_like(z, 11.25)), axis=1)
    cross = np.stack((np.full_like(z, 7.0), z, np.full_like(z, 11.25)), axis=1)
    n = len(z)
    idx = np.repeat([1, 2], n)
    p = np.vstack((main, cross)).astype("f4")
    np.save(tmp_path / (name + ".npy"), ct)
    np.savez(
        tmp_path / (name + ".npz"),
        points_zyx=p,
        instances=idx.astype("i4"),
        parent=idx.astype("i4"),
        families=idx.astype("u1"),
    )
    return {
        "id": name,
        "ct": name + ".npy",
        "annotations": name + ".npz",
        "shape": list(ct.shape),
        "voxel_size_um": 9.0,
        "split": "train",
        "scroll": "s5",
        "source": {"origin_zyx": [0, 0, 0]},
    }


def test_offsets_xyz_and_collision_mask(tmp_path):
    reg = data._region(tmp_path, _cube(tmp_path), 32)
    row = data._sample(reg, np.zeros(3, dtype=int), 32)
    assert row["offset_valid"][20, 7, 11]
    torch.testing.assert_close(
        row["offset"][:, 20, 7, 11], torch.tensor([0.25, 0.125, 0.0])
    )
    assert row["centre"][7, 7, 11] and not row["offset_valid"][7, 7, 11]
    assert row["offset"].abs().max() <= 0.5
    assert (row["offset_valid"] <= row["direction_valid"]).all()


def test_windows_and_resume(tmp_path, monkeypatch):
    import json

    row = _cube(tmp_path)
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps([row]))
    rows = {s: [row] for s in data.COUNTS}
    monkeypatch.setattr(data, "_verified", lambda _: ("source", rows))
    cohort = data.Cohort(manifest)
    with pytest.raises(ValueError, match="final"):
        list(cohort.windows("test", 8))
    with pytest.raises(ValueError):
        list(cohort.windows("validation", 8, 0))
    for patch in (8, 16):
        batches = list(cohort.windows("validation", patch))
        meta = [batch["window"] for batch in batches]
        assert [w["kind"] for w in meta] == [
            "anchor",
            "overlap",
            "border",
            "hard",
            "extreme",
        ]
        a, b = (np.asarray(w["origin_zyx"]) for w in meta[:2])
        assert np.all(np.abs(a - b) < patch) and not np.array_equal(a, b)
        assert any(c in (0, 36 - patch) for c in meta[2]["origin_zyx"])
        assert len({tuple(w["origin_zyx"]) for w in meta}) == 5
        assert len({w["sha256"] for w in meta}) == 5
        assert [w["window"] for w in cohort.windows("validation", patch, 1)] == meta[:1]
        assert all(b["ct"].shape == (1, 1, patch, patch, patch) for b in batches)
    original = cohort.train(10, 16)
    resumed = cohort.train(3, 16, start=7)
    for i in range(3):
        a, b = original[i + 7], resumed[i]
        for k, v in a.items():
            assert torch.equal(v, b[k]), k
        mask = (a["semantic"] == 1) & a["offset_valid"]
        if mask.any():
            assert torch.allclose(
                a["offset"][0, mask].abs(), torch.full_like(a["offset"][0, mask], 0.25)
            )


def test_review_and_transform_required_before_repartition(monkeypatch):
    c = data.Cube(*data.SOURCES[0].split())
    record = {
        "id": c.id,
        "source": {
            "shape": [c.size] * 3,
            "voxel_size_um": data.SOURCE_UM,
            "source_step_per_output_voxel": data.STRIDE,
            "output_zero_in_source_zyx": (c.origin + c.offset).tolist(),
        },
        "split": data.SPLIT[c.scroll],
        "excluded_metadata": [],
        "counts": {"instances": 12368, "metadata": 44},
        "background": "human.npy",
        "background_sha256": "verified_digest",
    }
    monkeypatch.setattr(data, "verify", lambda *a, **kw: ("digest", [record]))
    monkeypatch.setattr(data, "_partition", lambda rows: rows)
    with pytest.raises(ValueError, match="human review"):
        data._verified(None)
    review = {
        "protocol": "fiber9-review-v1",
        "reviewer": "human",
        "added_voxels": 1,
        "slices": [{"index": 7, "marked_voxels": 1}],
        "background_sha256": "stale_digest",
    }
    record["background_reviews"] = [review]
    with pytest.raises(ValueError, match="human review"):
        data._verified(None)
    review["background_sha256"] = "verified_digest"
    assert data._verified(None)[1] == [record]
    record["source"]["output_zero_in_source_zyx"][1] += 1
    with pytest.raises(ValueError, match="source geometry"):
        data._verified(None)


def test_collate_preserves_real_index_zero_and_ragged_coverage(tmp_path):
    reg = data._region(tmp_path, _cube(tmp_path), 16)
    rows = [data._sample(reg, np.zeros(3, dtype=int), 16) for _ in range(2)]
    for mask in ("centre", "offset_valid"):
        rows[1][mask].zero_()
        rows[0][mask][0, 0, 0] = True
    batch = data.collate(rows)
    assert "edge_index" in batch and "edge_sign" in batch
    for key, mask in (("centre", "centre"), ("offset", "offset_valid")):
        indices = batch[key + "_index"]
        valid = batch[key + "_sign"]
        assert indices.dtype == torch.long and valid.dtype == torch.bool
        assert valid[0, 0] and indices[0, 0] == 0
        assert not valid[1].any() and not indices[1].any()
        assert torch.equal(indices[0], torch.where(rows[0][mask].flatten())[0])
        assert data.collate([rows[1]])[key + "_index"].shape == (1, 0)


def test_augmentation_reflects_both_vectors_and_sparse_supervision(tmp_path):
    reg = data._region(tmp_path, _cube(tmp_path), 16)
    start = np.zeros(3, dtype=int)
    base = data._sample(reg, start, 16)
    for seed in range(12):
        rng = np.random.default_rng(seed)
        flip = np.random.default_rng(seed).random(3) < 0.5
        axes = tuple(int(i) - 3 for i in np.flatnonzero(flip))
        sample = data._sample(reg, start, 16, rng, True)
        for key in ("semantic", "centre", "offset_valid", "direction_valid"):
            assert torch.equal(sample[key], torch.flip(base[key], axes))
        for key in ("offset", "direction"):
            signs = torch.tensor(np.where(flip[::-1], -1, 1)).view(3, 1, 1, 1)
            assert torch.equal(sample[key], torch.flip(base[key], axes) * signs)


def test_rare_family_kept_in_overlapping_pair_when_spatially_isolated():
    shape = (32,) * 3
    sparse = np.array([[5, 9, 10]])
    dense = np.argwhere(np.ones((5, 5, 5), dtype=bool)) + 22
    reg = {
        "ct": np.zeros(shape, dtype="u1"),
        "cells": {
            "v": np.vstack((sparse, dense)),
            "family": np.r_[1, np.full(len(dense), 2)],
            "ids": np.r_[1, np.full(len(dense), 2)],
        },
    }
    poses = data._origins(reg, 8)
    for name in ("anchor", "overlap"):
        kind, origin = next(poses)
        assert kind == name
        assert (origin <= sparse).all() and (sparse < origin + 8).all()
