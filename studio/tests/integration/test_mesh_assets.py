"""Native C++ engine field product discovery and project isolation."""

from __future__ import annotations

import hashlib

import numpy as np
from studio_api.services import engine as engine_service
from studio_api.settings import settings
from test_mesh_extraction import make_engine_run


def test_native_field_products_order_status_filter_and_isolation(client, headers, project_id, monkeypatch, tmp_path):
    monkeypatch.setattr(settings(), "data_root", tmp_path)
    monkeypatch.setattr(settings(), "engine_sha256", "a" * 64)
    (tmp_path / "engine").mkdir(mode=0o700, exist_ok=True)
    other = client.post("/v1/projects", headers=headers, json={"name": "OtherA", "slug": "other-assets"}).json()["id"]

    field_file = tmp_path / "f.npy"
    np.save(field_file, np.zeros((4, 4, 4), dtype="float32"))
    raw = field_file.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()

    succeeded = "1" * 32
    paused = "2" * 32
    running = "3" * 32
    failed = "4" * 32
    foreign = "5" * 32
    make_engine_run(
        project_id,
        succeeded,
        status="SUCCEEDED",
        products={"field.npy": raw, "a~field.npy": raw, "mesh.obj": b"v 0 0 0\n"},
    )
    make_engine_run(project_id, paused, status="PAUSED", products={"b~field.npy": raw})
    make_engine_run(project_id, running, status="RUNNING", products={"field.npy": raw})
    make_engine_run(project_id, failed, status="FAILED", products={"field.npy": raw})
    make_engine_run(other, foreign, status="SUCCEEDED", products={"field.npy": raw})

    class FakeQueue:
        def status(self, folder):
            return {
                succeeded: {
                    "status": "SUCCEEDED",
                    "command": "run",
                    "products": {"field.npy": sha, "a~field.npy": sha, "mesh.obj": sha},
                },
                paused: {"status": "PAUSED", "command": "run", "products": {"b~field.npy": sha}},
                running: {"status": "RUNNING", "command": "run", "products": {"field.npy": sha}},
                failed: {"status": "FAILED", "command": "run", "products": {"field.npy": sha}},
                foreign: {"status": "SUCCEEDED", "command": "run", "products": {"field.npy": sha}},
            }[folder.name]

    monkeypatch.setattr(engine_service, "queue", lambda: FakeQueue())
    resp = client.get(f"/v1/projects/{project_id}/mesh-sources", headers=headers)
    assert resp.status_code == 200, resp.text
    ids = [s["id"] for s in resp.json()["sources"]]
    assert ids == [
        f"engine:{succeeded}/field.npy",
        f"engine:{succeeded}/a~field.npy",
        f"engine:{paused}/b~field.npy",
    ]
