"""Check sparse B3 crop selection and preservation of V2 labels."""

import json

import numpy as np
import pytest
import torch
from fiber9.sparse import edges
from fiber9q import data, v2_data
from fiber9q.b3.data import _kind, _parallel_centres, train_dataset
from torch.utils.data import DataLoader


def _cohort(tmp_path, monkeypatch, *, reviewed=False):
    a = np.arange(1, 29, 0.5, dtype="f4")
    q = np.full_like(a, 12)
    lines = [
        np.stack(coords, 1)
        for coords in ((a, q, q), (a, q, q + 2), (q, a, q), (q, a, q + 3))
    ]
    ids = np.repeat(np.arange(1, 5, dtype="i4"), len(a))
    np.savez(
        tmp_path / "labels.npz",
        instances=ids,
        parent=ids,
        families=(1 + (ids > 2)).astype("u1"),
        points_zyx=np.vstack(lines),
    )
    ct = np.random.default_rng(42).integers(256, size=(32,) * 3, dtype="u1")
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
        bg[0, 0, 0] = 1
        np.save(tmp_path / "background.npy", bg)
        row["background"] = "background.npy"
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps([row]))
    monkeypatch.setattr(data, "_verified", lambda _: ("fixture", {"train": [row]}))
    return data.Cohort(path)


def test_valid_parallel_pairs_only():
    # XYZ tangent along X with a separation on the array's Z axis.
    cells = {
        "v": np.array([[1, 1, 1], [5, 1, 1]]),
        "tangent": np.array([[1, 0, 0], [-1, 0, 0]]),
        "valid": np.array([True, True]),
        "family": np.array([1, 1]),
        "parent": np.array([1, 2]),
        "ids": np.array([3, 4]),
    }
    np.testing.assert_array_equal(_parallel_centres(cells, 1), [[3, 1, 1]])
    assert not len(_parallel_centres(cells, 2))
    for key, value in (
        ("valid", False),
        ("family", 2),
        ("family", 255),
        ("parent", 1),
        ("parent", 0),
        ("ids", 3),
        ("ids", 0),
        ("tangent", [0, 1, 0]),
        ("v", [6, 1, 1]),
        ("v", [1, 1, 3]),
    ):
        alt = {**cells, key: cells[key].copy()}
        alt[key][1] = value
        assert not len(_parallel_centres(alt, 1)), key


def test_b3_preserves_v2_draws_and_supervision(tmp_path, monkeypatch):
    cohort = _cohort(tmp_path, monkeypatch)
    ds = train_dataset(cohort, 32, 8, seed=7)
    v2 = v2_data.train_dataset(cohort, 32, 8, seed=7)
    families = []
    for group in range(4):
        indices = range(8 * group, 8 * (group + 1))
        assert sorted(map(_kind, indices)) == [0, 0, 0, 0, 1, 1, 2, 3]
        assert sorted(ds.descriptor(i)[1] for i in indices if not _kind(i)) == [
            1,
            1,
            2,
            2,
        ]
        for i in indices:
            row = ds[i]
            assert row["sample_kind"] == _kind(i)
            if _kind(i) != 3:
                for key, value in v2[i].items():
                    assert torch.equal(value, row[key]), key
                continue
            family = ds.descriptor(i)[1]
            families.append(family)
            known = (row["semantic"] == family) & row["direction_valid"]
            assert row["parent"][known].unique().numel() == 2
            assert (row["semantic"][~row["centre"]] == 255).all()
            # Two parallel runs of one family supply no negative links.
            row["direction_valid"] = known
            assert not (edges(row)[1] == -1).any()
    assert sorted(families) == [1, 1, 2, 2]
    for i in (-1, len(ds)):
        with pytest.raises(IndexError):
            ds[i]


def test_b3_review_priority_and_fallback(tmp_path, monkeypatch):
    cohort = _cohort(tmp_path, monkeypatch, reviewed=True)
    ds = train_dataset(cohort, 8, 8, seed=7)
    original = v2_data.train_dataset(cohort, 8, 8, seed=7)
    ix = next(i for i in range(8) if _kind(i) == 3)
    record, family, _ = ds.descriptor(ix)
    monkeypatch.setattr(ds, "descriptor", lambda _: (record, family, True))
    row = ds[ix]
    assert row["sample_kind"] == 0
    assert (row["semantic"] == 0).sum() == 1
    monkeypatch.setattr(ds, "descriptor", lambda _: (record, family, False))
    monkeypatch.setattr(
        "fiber9q.b3.data._parallel_centres", lambda *_: np.empty((0, 3), dtype=int)
    )
    fallback = ds[ix]
    assert fallback["sample_kind"] == 2
    for k, v in original[ix].items():
        assert torch.equal(fallback[k], v)
    cohort._parts["train"][0]["split"] = "validation"
    with pytest.raises(ValueError, match="S5"):
        train_dataset(cohort, 8, 8, seed=7)


def test_b3_exact_resume_across_workers(tmp_path, monkeypatch):
    cohort = _cohort(tmp_path, monkeypatch)
    full = train_dataset(cohort, 19, 16, seed=11)
    tail = train_dataset(cohort, 14, 16, seed=11, start=5)
    loader = DataLoader(tail, batch_size=2, collate_fn=data.collate, num_workers=2)
    for step, batch in enumerate(loader):
        i = 5 + 2 * step
        expected = data.collate([full[i], full[i + 1]])
        for key in expected:
            assert torch.equal(batch[key], expected[key]), key
