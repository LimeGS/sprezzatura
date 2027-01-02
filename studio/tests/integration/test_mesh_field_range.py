"""Field-range proposal for winding-level selection stays bounded and read-only."""

from __future__ import annotations

import hashlib

import numpy as np
from studio_api.db import SessionLocal
from studio_api.models import Resource, ResourceLocation, ResourceRevision
from studio_api.services import engine as engine_service
from studio_api.settings import settings
from test_mesh_extraction import make_engine_run


def range_for(client, headers, project_id, source_id):
    return client.get(
        f"/v1/projects/{project_id}/mesh-field-range",
        headers=headers,
        params={"source_id": source_id},
    )


def test_npy_range_ignores_nonfinite_cells(client, headers, project_id):
    from test_mesh_extraction import asset

    source, path = asset(project_id)
    values = np.load(path)
    values[0, 0, 0] = np.nan
    values[4, 5, 6] = -7.5
    np.save(path, values)
    response = range_for(client, headers, project_id, source)
    assert response.status_code == 200, response.text
    assert response.json()["available"] is True
    assert response.json()["phi_min"] == -7.5
    assert response.json()["phi_max"] == 6.0


def test_legacy_chunked_checkpoint_is_rejected(client, headers, project_id):
    from studio_api.services.paths import managed_data_root

    field = managed_data_root(project_id) / "range-field"
    field.mkdir(parents=True)
    with SessionLocal() as session:
        resource = Resource(
            project_id=project_id,
            name="Chunk range",
            kind="field_blocks_checkpoint",
            status="AVAILABLE",
            created_by="dev",
        )
        session.add(resource)
        session.flush()
        revision = ResourceRevision(
            resource_id=resource.id,
            revision_no=1,
            content_sha256=hashlib.sha256(b"chunks").hexdigest(),
            bytes=1,
            scientific_meta={
                "resource_kind": "field_blocks_checkpoint",
                "verification_scope": "FULL_FILE_SHA256",
                "inspection": {"kind": "npz", "shape": [2, 2, 2], "dtype": "float32"},
            },
            created_by="dev",
        )
        session.add(revision)
        session.flush()
        session.add(ResourceLocation(revision_id=revision.id, path=str(field), size=1, is_managed=True, read_only=True))
        session.commit()
        rid = revision.id
    response = range_for(client, headers, project_id, f"asset:{rid}")
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "MESH_SOURCE_UNSUPPORTED"


def test_engine_field_product_range_returns_min_max_and_shape(client, headers, project_id, monkeypatch, tmp_path):
    monkeypatch.setattr(settings(), "data_root", tmp_path)
    monkeypatch.setenv("STUDIO_PREVIEW_ROOTS", str(tmp_path))
    monkeypatch.setattr(settings(), "engine_sha256", "a" * 64)
    (tmp_path / "engine").mkdir(mode=0o700, exist_ok=True)
    run_id = "e" * 32
    field_path = tmp_path / "eng-field.npy"
    arr = np.indices((4, 5, 6))[2].astype("float32")
    arr[0, 0, 0] = np.nan
    arr[3, 4, 5] = 9.25
    np.save(field_path, arr)
    raw = field_path.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    # Omit grid in recipe so shape_zyx must be parsed via storage.npy_header (no numpy in API).
    make_engine_run(project_id, run_id, status="SUCCEEDED", products={"field.npy": raw}, recipe={"schema": "x"})

    class FakeQueue:
        def status(self, folder):
            return {"status": "SUCCEEDED", "command": "run", "products": {"field.npy": sha}}

        def open_product(self, folder, product_name):
            return field_path.open("rb"), sha

    monkeypatch.setattr(engine_service, "queue", lambda: FakeQueue())
    response = range_for(client, headers, project_id, f"engine:{run_id}/field.npy")
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["available"] is True
    assert body["phi_min"] == 0.0
    assert body["phi_max"] == 9.25
    assert body["shape_zyx"] == [4, 5, 6]


def test_unknown_source_is_not_silently_estimated(client, headers, project_id):
    response = range_for(client, headers, project_id, "asset:00000000-0000-0000-0000-000000000000")
    assert response.status_code == 404
