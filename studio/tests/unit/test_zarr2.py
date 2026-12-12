"""Zarr v2 preview reader: bounded, chunk-aware and honest about missing data."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from studio_contracts import zarr2


def write_array(
    root: Path,
    data: np.ndarray,
    chunks: tuple[int, ...],
    level: str = "0",
    skip_chunks: set[tuple[int, ...]] | None = None,
) -> None:
    directory = root / level
    directory.mkdir(parents=True)
    (directory / ".zarray").write_text(
        json.dumps(
            {
                "zarr_format": 2,
                "shape": list(data.shape),
                "chunks": list(chunks),
                "dtype": data.dtype.str,
                "compressor": None,
                "filters": None,
                "fill_value": 0,
                "order": "C",
                "dimension_separator": ".",
            }
        )
    )
    for index in np.ndindex(*(int(np.ceil(size / chunk)) for size, chunk in zip(data.shape, chunks))):
        if skip_chunks and index in skip_chunks:
            continue
        start = tuple(i * c for i, c in zip(index, chunks))
        stop = tuple(min(s, c * (i + 1)) for s, c, i in zip(data.shape, chunks, index))
        chunk = data[tuple(slice(a, b) for a, b in zip(start, stop))]
        (directory / ".".join(str(part) for part in index)).write_bytes(chunk.tobytes(order="C"))


def test_region_read_is_exact_and_half_open(tmp_path):
    data = np.arange(4 * 5 * 6, dtype="<u2").reshape(4, 5, 6)
    write_array(tmp_path, data, (2, 2, 3))
    values, present = zarr2.read_region(tmp_path, (1, 1, 2), (3, 4, 5), level="0")
    assert values.dtype == np.dtype("<u2")
    assert np.array_equal(values, data[1:3, 1:4, 2:5])
    assert present.all()


def test_missing_chunks_stay_marked_instead_of_measuring_air(tmp_path):
    data = np.full((4, 4, 4), 7, dtype="<u2")
    write_array(tmp_path, data, (2, 2, 4), skip_chunks={(1, 1, 0)})
    values, present = zarr2.read_region(tmp_path, (0, 0, 0), (4, 4, 4))
    assert present[2:4, 2:4, :].sum() == 0
    assert not present[2:4, 2:4, :].any()
    assert present[0:2, 0:2, :].all()
    assert (values[2:4, 2:4, :] == 0).all()


def test_region_outside_shape_is_rejected(tmp_path):
    write_array(tmp_path, np.zeros((2, 2, 2), dtype="<u2"), (2, 2, 2))
    with pytest.raises(zarr2.ZarrError):
        zarr2.read_region(tmp_path, (0, 0, 0), (3, 2, 2))
    with pytest.raises(zarr2.ZarrError):
        zarr2.read_region(tmp_path, (1, 0, 0), (1, 2, 2))


def test_zarr_v3_metadata_is_refused(tmp_path):
    directory = tmp_path / "0"
    directory.mkdir(parents=True)
    (directory / ".zarray").write_text(json.dumps({"zarr_format": 3, "shape": [1, 1, 1], "chunks": [1, 1, 1]}))
    with pytest.raises(zarr2.ZarrError):
        zarr2.read_meta(directory)


def test_png_marks_missing_pixels_and_reports_budget(tmp_path):
    values = np.linspace(0, 100, 16, dtype=np.float32).reshape(4, 4)
    present = np.ones((4, 4), dtype=bool)
    present[0, 0] = False
    payload, stats = zarr2.plane_to_png(values, present)
    assert payload.startswith(b"\x89PNG\r\n\x1a\n")
    assert stats["missing"] is True
    assert stats["vmin"] <= stats["vmax"]


def test_levels_are_sorted_by_resolution(tmp_path):
    write_array(tmp_path, np.zeros((2, 2, 2), dtype="<u2"), (2, 2, 2), level="0")
    write_array(tmp_path, np.zeros((1, 1, 1), dtype="<u2"), (1, 1, 1), level="1")
    assert zarr2.levels(tmp_path) == ["0", "1"]
