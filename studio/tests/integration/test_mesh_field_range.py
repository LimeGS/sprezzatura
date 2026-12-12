"""Field-range proposal for winding-level selection stays bounded and read-only."""

from __future__ import annotations

import hashlib
import json

import numpy as np
from studio_api.db import SessionLocal
from studio_api.models import Resource, ResourceLocation, ResourceRevision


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


def test_chunked_range_adds_offsets_without_a_writer(client, headers, project_id):
    from studio_api.services.paths import managed_data_root

    field = managed_data_root(project_id) / "range-field"
    field.mkdir(parents=True)
    for index, value in enumerate((-3.0, 2.5)):
        np.savez(
            field / f"chunk-{index}.npz",
            delta=np.full((2, 2, 2), value, dtype="float32"),
            offset=np.array(-10.0),
            observed=np.ones((2, 2, 2), dtype="uint8"),
        )
    (field / "CHECKPOINT.json").write_text(
        json.dumps(
            {
                "chunk": 64,
                "shape": [2, 2, 2],
                "identity": {
                    "geometry": {
                        "frame": "fixture",
                        "voxel_um": 1,
                        "origin_xyz": [0, 0, 0],
                        "spacing_xyz": [1, 1, 1],
                        "shape_zyx": [2, 2, 2],
                        "sheet_step": 1,
                    }
                },
            }
        )
    )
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
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["available"] is True
    assert body["phi_min"] == -13.0 and body["phi_max"] == -7.5


def test_unknown_source_is_not_silently_estimated(client, headers, project_id):
    response = range_for(client, headers, project_id, "asset:00000000-0000-0000-0000-000000000000")
    assert response.status_code == 404
