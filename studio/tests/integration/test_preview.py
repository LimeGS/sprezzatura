"""The preview pool is isolated, bounded and token-authenticated."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from studio_api.settings import settings
from studio_preview.main import app

TOKEN = {"X-Preview-Token": "test-preview-token"}


def make_store(name: str, shape=(2, 8, 8), chunks=(1, 4, 4), write_chunks=True) -> Path:
    root = settings().data_root / "managed-data" / name
    level = root / "0"
    level.mkdir(parents=True, exist_ok=True)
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
    if write_chunks:
        data = np.arange(np.prod(shape), dtype="<u2").reshape(shape)
        for index in np.ndindex(*(int(np.ceil(s / c)) for s, c in zip(shape, chunks))):
            start = tuple(i * c for i, c in zip(index, chunks))
            stop = tuple(min(s, c * (i + 1)) for s, c, i in zip(shape, chunks, index))
            (level / ".".join(map(str, index))).write_bytes(
                data[tuple(slice(a, b) for a, b in zip(start, stop))].tobytes()
            )
    return root


@pytest.fixture()
def preview():
    with TestClient(app) as client:
        yield client


def test_health_is_public(preview):
    assert preview.get("/healthz").json()["service"] == "studio-preview"


def test_tile_requires_the_preview_token(preview):
    store = make_store("tiles-auth")
    body = {"path": str(store), "level": "0", "plane": "xy", "index": 0, "window": [0, 4, 0, 4]}
    assert preview.post("/tile", json=body).status_code == 401
    assert preview.post("/tile", json=body, headers={"X-Preview-Token": "wrong"}).status_code == 401


def test_paths_outside_managed_roots_are_refused(preview):
    response = preview.post(
        "/tile",
        headers=TOKEN,
        json={"path": "/etc", "level": "0", "plane": "xy", "index": 0, "window": [0, 1, 0, 1]},
    )
    assert response.status_code == 403


def test_valid_tile_is_png_and_cacheable(preview):
    store = make_store("tiles-ok")
    body = {"path": str(store), "level": "0", "plane": "xy", "index": 0, "window": [0, 4, 0, 4]}
    first = preview.post("/tile", json=body, headers=TOKEN)
    assert first.status_code == 200, first.text
    assert first.headers["content-type"] == "image/png"
    assert first.content.startswith(b"\x89PNG")
    second = preview.post("/tile", json=body, headers=TOKEN)
    assert second.headers["x-cache"] == "HIT"
    (store / "0/0.0.0").write_bytes(b"bad")
    assert preview.post("/tile", json=body, headers=TOKEN).status_code == 422
    (store / "0/zarr.json").write_text("{}")
    assert preview.post("/tile", json=body, headers=TOKEN).status_code == 422


def test_planes_are_transposed_for_xz_and_yz(preview):
    store = make_store("tiles-planes")
    for plane in ("xz", "yz"):
        response = preview.post(
            "/tile",
            headers=TOKEN,
            json={"path": str(store), "level": "0", "plane": plane, "index": 1, "window": [0, 2, 0, 4]},
        )
        assert response.status_code == 200, (plane, response.text)
        assert response.content.startswith(b"\x89PNG")


def test_pixel_and_index_budgets_are_enforced(preview):
    store = make_store("tiles-budget", shape=(4, 2000, 2000), chunks=(1, 64, 64), write_chunks=False)
    large = preview.post(
        "/tile",
        headers=TOKEN,
        json={"path": str(store), "level": "0", "plane": "xy", "index": 0, "window": [0, 2000, 0, 2000]},
    )
    assert large.status_code == 413
    index = preview.post(
        "/tile",
        headers=TOKEN,
        json={"path": str(store), "level": "0", "plane": "xy", "index": 9, "window": [0, 4, 0, 4]},
    )
    assert index.status_code == 422
    window = preview.post(
        "/tile",
        headers=TOKEN,
        json={"path": str(store), "level": "0", "plane": "xy", "index": 0, "window": [4, 0, 0, 4]},
    )
    assert window.status_code == 422


def test_missing_chunks_render_but_stay_marked(preview):
    store = make_store("tiles-missing", write_chunks=False)
    response = preview.post(
        "/tile",
        headers=TOKEN,
        json={"path": str(store), "level": "0", "plane": "xy", "index": 0, "window": [0, 8, 0, 8]},
    )
    assert response.status_code == 200
    assert response.content.startswith(b"\x89PNG")


def test_mesh_render_cache_hits_bypass_science_semaphore_and_invalidate_on_change(preview, monkeypatch):
    from studio_preview import main as preview_main

    from tests.unit.test_science_mesh import chart

    root = settings().data_root / "managed-data" / "mesh-render-cache"
    root.mkdir(parents=True, exist_ok=True)
    directory, name, *_ = chart(root)
    obj_path = directory / (name + ".obj")
    geo_args = {"root": str(root), "path": str(obj_path), "family": "chart", "part": "geometry"}
    tex_args = {"root": str(root), "path": str(obj_path), "family": "chart", "part": "texture"}

    first_geo = preview.post("/science/mesh.render", json={"args": geo_args}, headers=TOKEN)
    assert first_geo.status_code == 200, first_geo.text
    assert first_geo.headers["x-cache"] == "MISS"

    first_tex = preview.post("/science/mesh.render", json={"args": tex_args}, headers=TOKEN)
    assert first_tex.status_code == 200, first_tex.text
    assert first_tex.headers["x-cache"] == "MISS"
    assert first_tex.content.startswith(b"\x89PNG")

    # Occupy every slot in the SCIENCE semaphore; cached hits must still succeed immediately.
    monkeypatch.setattr(preview_main, "SCIENCE_WAIT_SECONDS", 0.05)
    for _ in range(preview_main.SCIENCE_CONCURRENCY):
        assert preview_main.SCIENCE.acquire(blocking=False)
    try:
        hit_geo = preview.post("/science/mesh.render", json={"args": geo_args}, headers=TOKEN)
        assert hit_geo.status_code == 200, hit_geo.text
        assert hit_geo.headers["x-cache"] == "HIT"
        assert hit_geo.content == first_geo.content

        hit_tex = preview.post("/science/mesh.render", json={"args": tex_args}, headers=TOKEN)
        assert hit_tex.status_code == 200, hit_tex.text
        assert hit_tex.headers["x-cache"] == "HIT"
        assert hit_tex.content == first_tex.content
    finally:
        for _ in range(preview_main.SCIENCE_CONCURRENCY):
            preview_main.SCIENCE.release()

    # Modifying a publication file on disk invalidates the cache and fails checksum validation.
    png_path = directory / (name + ".png")
    png_path.write_bytes(png_path.read_bytes() + b"corrupt")
    tampered = preview.post("/science/mesh.render", json={"args": tex_args}, headers=TOKEN)
    assert tampered.status_code == 422
    assert "checksum" in tampered.json()["message"]


@pytest.mark.parametrize(
    "name,args",
    [
        ("probe.flatten_settings", {"path": "/etc/passwd"}),
        ("probe.field_continuation", {"run": "/etc"}),
        ("field.range", {"kind": "npy", "path": "/etc/passwd"}),
        ("geometry.zarr_inventory", {"root": "/etc"}),
        ("geometry.lasagna_boxes", {"path": "/etc/passwd", "ct": {}}),
        ("geometry.ct_frame", {"source": "/etc", "parameters": {}}),
        ("coverage.compute", {"paths": {"source": "/etc"}, "parameters": {}}),
        ("coverage.compute", {"paths": {}, "parameters": {}, "source": "/etc"}),
        ("mesh.describe", {"root": "/etc", "path": "/etc/passwd"}),
        ("mesh.describe_batch", {"root": "/etc", "paths": ["/etc/passwd"]}),
    ],
)
def test_science_endpoint_rejects_paths_outside_managed_roots(preview, monkeypatch, name, args):
    from studio_preview import main as preview_main

    called = False

    def should_not_run(**kwargs):
        nonlocal called
        called = True
        return {}

    monkeypatch.setattr(preview_main, "resolve", lambda _name: (should_not_run, False))
    response = preview.post(f"/science/{name}", headers=TOKEN, json={"args": args})
    assert response.status_code == 403, (name, args, response.text)
    assert response.json()["code"] == "PATH_OUTSIDE_ROOTS"
    assert called is False


def test_describe_batch_rejects_mixed_managed_and_outside_paths(preview, monkeypatch):
    from studio_preview import main as preview_main

    managed_dir = settings().data_root / "workspaces" / "batch-check"
    managed_dir.mkdir(parents=True, exist_ok=True)
    allowed_file = managed_dir / "ok.obj"
    allowed_file.write_text("v 0 0 0\n")

    called = False

    def should_not_run(**kwargs):
        nonlocal called
        called = True
        return []

    monkeypatch.setattr(preview_main, "resolve", lambda _name: (should_not_run, False))
    response = preview.post(
        "/science/mesh.describe_batch",
        headers=TOKEN,
        json={"args": {"root": str(managed_dir), "paths": [str(allowed_file), "/etc/passwd"]}},
    )
    assert response.status_code == 403, response.text
    assert response.json()["code"] == "PATH_OUTSIDE_ROOTS"
    assert called is False


def test_science_probe_lasagna_rejects_client_override(preview, monkeypatch):
    from studio_preview import main as preview_main

    seen: list[object] = []

    def fake_lasagna(lasagna_python=None):
        seen.append(lasagna_python)
        return None

    monkeypatch.setattr(preview_main, "resolve", lambda _name: (fake_lasagna, False))
    refused = preview.post(
        "/science/probe.lasagna",
        headers=TOKEN,
        json={"args": {"lasagna_python": "/nonexistent/probe-sentinel"}},
    )
    assert refused.status_code == 403, refused.text
    assert refused.json()["code"] == "SERVER_OWNED_PATH"
    assert seen == []

    allowed = preview.post(
        "/science/probe.lasagna",
        headers=TOKEN,
        json={"args": {"lasagna_python": None}},
    )
    assert allowed.status_code == 200, allowed.text
    assert allowed.json() == {"result": None}
    assert seen == [None]
