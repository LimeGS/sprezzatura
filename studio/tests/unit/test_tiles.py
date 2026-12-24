"""Tiles are decoded only by the science service (CLI image), never by the API."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from studio_contracts import zarr2


def write_store(root: Path, shape=(4, 8, 6), chunks=(2, 4, 3)) -> Path:
    level = root / "0"
    level.mkdir(parents=True)
    (level / ".zarray").write_text(
        json.dumps(
            {
                "zarr_format": 2,
                "shape": list(shape),
                "chunks": list(chunks),
                "dtype": "<u2",
                "compressor": None,
                "filters": None,
                "fill_value": 0,
                "order": "C",
                "dimension_separator": ".",
            }
        )
    )
    data = np.arange(np.prod(shape), dtype="<u2").reshape(shape)
    for index in np.ndindex(*(int(np.ceil(s / c)) for s, c in zip(shape, chunks))):
        start = tuple(i * c for i, c in zip(index, chunks))
        stop = tuple(min(s, c * (i + 1)) for s, c, i in zip(shape, chunks, index))
        (level / ".".join(map(str, index))).write_bytes(data[tuple(slice(a, b) for a, b in zip(start, stop))].tobytes())
    return root


def test_plane_windows_follow_displayed_rows_and_columns():
    shape = (4, 8, 6)
    xy_start, xy_stop, xy_axis = zarr2.plane_region(shape, "xy", 1, (2, 6, 1, 5))
    assert (xy_start, xy_stop, xy_axis) == ((1, 2, 1), (2, 6, 5), 0)
    xz_start, xz_stop, xz_axis = zarr2.plane_region(shape, "xz", 3, (1, 3, 2, 5))
    assert (xz_start, xz_stop, xz_axis) == ((1, 3, 2), (3, 4, 5), 1)
    yz_start, yz_stop, yz_axis = zarr2.plane_region(shape, "yz", 2, (0, 4, 0, 6))
    assert (yz_start, yz_stop, yz_axis) == ((0, 0, 2), (4, 6, 3), 2)


@pytest.mark.parametrize(
    "plane,index,window",
    [
        ("xy", 4, (0, 4, 0, 4)),
        ("xy", 0, (0, 9, 0, 4)),
        ("xz", 8, (0, 4, 0, 4)),
        ("yz", 6, (0, 4, 0, 4)),
        ("xy", 0, (4, 0, 0, 4)),
    ],
)
def test_invalid_plane_geometry_is_rejected(plane, index, window):
    with pytest.raises(zarr2.ZarrError):
        zarr2.plane_region((4, 8, 6), plane, index, window)


def _service(monkeypatch, root):
    from studio_preview import main

    monkeypatch.setattr(main, "managed_roots", lambda: [root])
    main.CACHE._items.clear()
    return TestClient(main.app), {"X-Preview-Token": "test-preview-token"}


@pytest.mark.parametrize("plane", ["xy", "xz", "yz"])
def test_service_returns_png_for_every_plane(tmp_path, monkeypatch, plane):
    store = write_store(tmp_path / "store")
    client, headers = _service(monkeypatch, tmp_path)
    response = client.post(
        "/tile",
        headers=headers,
        json={"path": str(store), "level": "0", "plane": plane, "index": 0, "window": [0, 2, 0, 3]},
    )
    assert response.status_code == 200, response.text
    assert response.content.startswith(b"\x89PNG")


def test_tile_budget_and_store_type_are_enforced(tmp_path, monkeypatch):
    from studio_preview import main

    store = write_store(tmp_path / "store")
    client, headers = _service(monkeypatch, tmp_path)
    monkeypatch.setattr(main, "MAX_PIXELS", 10)
    body = {"path": str(store), "level": "0", "plane": "xy", "index": 0, "window": [0, 4, 0, 6]}
    assert client.post("/tile", headers=headers, json=body).status_code == 413
    file_path = tmp_path / "file.bin"
    file_path.write_bytes(b"x")
    assert client.post("/tile", headers=headers, json={**body, "path": str(file_path)}).status_code == 403
    assert client.post("/tile", headers={"X-Preview-Token": "wrong"}, json=body).status_code == 401


def test_api_has_no_in_process_tile_renderer():
    from studio_api.services import artifacts

    assert not hasattr(artifacts, "tile_bytes")
