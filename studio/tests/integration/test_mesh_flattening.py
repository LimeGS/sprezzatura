"""Native C++ sprezzatura mesh flattening submission and real C++ end-to-end execution."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest
from studio_api.db import SessionLocal
from studio_api.models import Resource, ResourceLocation, ResourceRevision
from studio_api.services import engine as engine_service
from studio_api.settings import settings
from test_mesh_extraction import make_engine_run


def _register_asset(project_id: str, path: Path, kind: str, name: str, meta: dict) -> str:
    data = path.read_bytes()
    sha = hashlib.sha256(data).hexdigest()
    with SessionLocal() as session:
        resource = Resource(project_id=project_id, name=name, kind=kind, status="AVAILABLE", created_by="dev")
        session.add(resource)
        session.flush()
        revision = ResourceRevision(
            resource_id=resource.id,
            revision_no=1,
            content_sha256=sha,
            bytes=len(data),
            scientific_meta={"resource_kind": kind, "verification_scope": "FULL_FILE_SHA256", **meta},
            created_by="dev",
        )
        session.add(revision)
        session.flush()
        session.add(
            ResourceLocation(
                revision_id=revision.id,
                path=str(path),
                size=len(data),
                is_managed=True,
                read_only=True,
                verified_sha256=sha,
            )
        )
        session.commit()
        return revision.id


def test_flatten_mesh_validation_and_error_codes(client, headers, project_id, monkeypatch, tmp_path):
    monkeypatch.setattr(settings(), "data_root", tmp_path)
    monkeypatch.setattr(settings(), "engine_sha256", "a" * 64)
    monkeypatch.setattr(settings(), "engine_cudss_sha256", None)
    monkeypatch.setattr(settings(), "engine_surface_cuda_sha256", None)
    (tmp_path / "engine").mkdir(mode=0o700, exist_ok=True)
    other = client.post("/v1/projects", headers=headers, json={"name": "OtherF", "slug": "other-flat"}).json()["id"]

    ok_id = "1" * 32
    no_obj_id = "2" * 32
    running_id = "3" * 32
    other_id = "4" * 32
    obj_path = tmp_path / "mesh.obj"
    obj_path.write_bytes(b"v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n")
    raw = obj_path.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    make_engine_run(project_id, ok_id, status="SUCCEEDED", products={"mesh.obj": raw})
    make_engine_run(project_id, no_obj_id, status="SUCCEEDED", products={"field.npy": b"abc"})
    make_engine_run(project_id, running_id, status="RUNNING", products={"mesh.obj": raw})
    make_engine_run(other, other_id, status="SUCCEEDED", products={"mesh.obj": raw})

    class FakeQueue:
        def status(self, folder):
            return {
                ok_id: {"status": "SUCCEEDED", "products": {"mesh.obj": sha}},
                no_obj_id: {"status": "SUCCEEDED", "products": {"field.npy": sha}},
                running_id: {"status": "RUNNING", "products": {"mesh.obj": sha}},
                other_id: {"status": "SUCCEEDED", "products": {"mesh.obj": sha}},
            }[folder.name]

    monkeypatch.setattr(engine_service, "queue", lambda: FakeQueue())
    url = f"/v1/projects/{project_id}/mesh-flatten"
    mesh_rev = _register_asset(project_id, obj_path, "mesh", "sample.obj", {"inspection": {"kind": "mesh_obj"}})

    assert client.post(url, headers=headers, json={}).status_code == 422
    both = client.post(url, headers=headers, json={"run_id": ok_id, "mesh_revision_id": mesh_rev})
    assert both.status_code == 422 and both.json()["error"]["code"] == "FLATTEN_SOURCE_INVALID"
    bad_id = client.post(url, headers=headers, json={"run_id": "nope"})
    assert bad_id.status_code == 422
    prod_asset = client.post(url, headers=headers, json={"mesh_revision_id": mesh_rev, "product": "mesh.obj"})
    assert prod_asset.status_code == 422 and prod_asset.json()["error"]["code"] == "FLATTEN_SOURCE_INVALID"
    missing = client.post(url, headers=headers, json={"run_id": "9" * 32})
    assert missing.status_code == 404 and missing.json()["error"]["code"] == "ENGINE_NOT_FOUND"
    cross = client.post(url, headers=headers, json={"run_id": other_id})
    assert cross.status_code == 404 and cross.json()["error"]["code"] == "ENGINE_NOT_FOUND"
    not_ready = client.post(url, headers=headers, json={"run_id": running_id})
    assert not_ready.status_code == 409 and not_ready.json()["error"]["code"] == "MESH_NOT_READY"
    no_obj = client.post(url, headers=headers, json={"run_id": no_obj_id})
    assert no_obj.status_code == 409 and no_obj.json()["error"]["code"] == "MESH_NOT_READY"
    bad_prod = client.post(url, headers=headers, json={"run_id": ok_id, "product": "absent.obj"})
    assert bad_prod.status_code == 404 and bad_prod.json()["error"]["code"] == "MESH_NOT_READY"
    no_ct_offsets = client.post(url, headers=headers, json={"run_id": ok_id, "offsets_um": [0.0]})
    assert no_ct_offsets.status_code == 422 and no_ct_offsets.json()["error"]["code"] == "FLATTEN_OPTIONS_INVALID"
    no_cuda = client.post(url, headers=headers, json={"run_id": ok_id, "flattening": "cuda-slim"})
    assert no_cuda.status_code == 409 and no_cuda.json()["error"]["code"] == "FLATTEN_RUNTIME_UNAVAILABLE"
    field_path = tmp_path / "wrong-kind.npy"
    np.save(field_path, np.zeros((4, 4, 4), dtype="float32"))
    wrong_mesh_rev = _register_asset(
        project_id, field_path, "field_array", "not-a-mesh.npy", {"inspection": {"kind": "npy", "shape": [4, 4, 4]}}
    )
    bad_kind = client.post(url, headers=headers, json={"mesh_revision_id": wrong_mesh_rev})
    assert bad_kind.status_code == 422 and bad_kind.json()["error"]["code"] == "FLATTEN_SOURCE_INVALID"
    bad_ct = client.post(url, headers=headers, json={"mesh_revision_id": mesh_rev, "ct_revision_id": mesh_rev})
    assert bad_ct.status_code == 422 and bad_ct.json()["error"]["code"] == "FLATTEN_OPTIONS_INVALID"


def test_flatten_mesh_dispatches_pins_asset_ct_and_is_idempotent(client, headers, project_id, monkeypatch, tmp_path):
    monkeypatch.setattr(settings(), "data_root", tmp_path)
    monkeypatch.setattr(settings(), "engine_sha256", "a" * 64)
    monkeypatch.setattr(settings(), "engine_cudss_sha256", "c" * 64)
    monkeypatch.setattr(settings(), "engine_surface_cuda_sha256", "d" * 64)
    monkeypatch.setattr(settings(), "native_only", True)
    (tmp_path / "engine").mkdir(mode=0o700, exist_ok=True)

    obj_path = tmp_path / "sample.obj"
    obj_path.write_bytes(b"v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n")
    ct_path = tmp_path / "ct.npy"
    np.save(ct_path, np.zeros((4, 4, 4), dtype="uint8"))
    mesh_rev = _register_asset(project_id, obj_path, "mesh", "sample.obj", {"inspection": {"kind": "mesh_obj"}})
    ct_rev = _register_asset(
        project_id,
        ct_path,
        "ct",
        "sample-ct.npy",
        {
            "inspection": {
                "kind": "npy",
                "shape": [4, 4, 4],
                "geometry": {"origin_xyz": [1.0, 2.0, 3.0], "spacing_xyz": [9.0, 9.0, 9.0]},
            }
        },
    )

    captured: list[tuple] = []

    def fake_start(start_payload, context, session, idempotency_key):
        captured.append((start_payload, idempotency_key))
        return {"run_id": "f" * 32, "status": "QUEUED", "operation": start_payload.operation}

    monkeypatch.setattr(engine_service, "start", fake_start)
    url = f"/v1/projects/{project_id}/mesh-flatten"

    r1 = client.post(
        url,
        headers={**headers, "Idempotency-Key": "flat-1"},
        json={
            "mesh_revision_id": mesh_rev,
            "ct_revision_id": ct_rev,
            "flattening": "cuda-slim",
            "pitch_um": 12.5,
            "offsets_um": [-8.0, 0.0, 8.0],
            "frame": "pherc/turn-1",
        },
    )
    assert r1.status_code == 202, r1.text
    payload1, key1 = captured[-1]
    assert key1 == "flat-1"
    assert payload1.operation == "run"
    assert payload1.inputs == {"mesh.obj": mesh_rev, "ct.npy": ct_rev}
    assert payload1.recipe["frame"] == "pherc/turn-1"
    assert payload1.recipe["ct"] == "ct.npy"
    assert payload1.recipe["grid"] == {
        "shape_zyx": [4, 4, 4],
        "origin_xyz": [1.0, 2.0, 3.0],
        "spacing_xyz": [9.0, 9.0, 9.0],
    }
    assert payload1.recipe["surface"] == {
        "flattening": "cuda-slim",
        "pitch_um": 12.5,
        "cudss": "c" * 64,
        "offsets_um": [-8.0, 0.0, 8.0],
    }

    r2 = client.post(
        url,
        headers={**headers, "Idempotency-Key": "flat-2"},
        json={"mesh_revision_id": mesh_rev, "flattening": "fibre-slim"},
    )
    assert r2.status_code == 202, r2.text
    assert captured[-1][0].recipe["surface"]["surface_cuda"] == "d" * 64


def test_real_cpp_extract_then_mesh_flatten_end_to_end(client, headers, project_id, monkeypatch, tmp_path):
    engine_env = os.environ.get("STUDIO_TEST_ENGINE", "")
    if not engine_env:
        pytest.skip("STUDIO_TEST_ENGINE is not configured")
    binary = Path(engine_env).resolve(strict=True)
    monkeypatch.setattr(settings(), "data_root", tmp_path)
    monkeypatch.setattr(settings(), "engine_sha256", hashlib.sha256(binary.read_bytes()).hexdigest())
    monkeypatch.setattr(settings(), "engine_cudss_sha256", None)
    monkeypatch.setattr(settings(), "engine_surface_cuda_sha256", None)
    monkeypatch.setattr(settings(), "native_only", True)
    settings().ensure_directories()
    root = tmp_path / "engine"
    root.mkdir(mode=0o700)
    worker_env = {"PATH": "/nonexistent", "HOME": str(tmp_path)}

    def tick(expected: int = 0) -> dict:
        proc = subprocess.run(
            [str(binary), "worker", "--root", str(root), "--queue", "pending", "--once"],
            capture_output=True,
            timeout=60,
            env=worker_env,
        )
        assert proc.returncode == expected, (proc.stdout, proc.stderr)
        return json.loads(proc.stdout)

    assert tick()["status"] == "IDLE"

    field_path = tmp_path / "field.npy"
    np.save(field_path, np.indices((8, 8, 8))[2].astype("float32"))
    field_rev = _register_asset(
        project_id,
        field_path,
        "field_array",
        "synthetic-field.npy",
        {"inspection": {"kind": "npy", "shape": [8, 8, 8], "dtype": "float32"}},
    )

    extract_resp = client.post(
        f"/v1/projects/{project_id}/engine/runs",
        headers={**headers, "Idempotency-Key": "e2e-extract"},
        json={
            "operation": "run",
            "until": "mesh",
            "inputs": {"field.npy": field_rev},
            "recipe": {
                "schema": "sprezzatura-native-v1",
                "frame": "test/mesh",
                "calibration": "mesh-extractor",
                "sheet_step": 1.0,
                "grid": {"shape_zyx": [8, 8, 8], "origin_xyz": [0.0, 0.0, 0.0], "spacing_xyz": [10.0, 10.0, 10.0]},
                "field": "field.npy",
                "surface": {"level": 3.5, "extractor": "surface-nets", "flattening": "lscm", "pitch_um": 19.2},
            },
        },
    )
    assert extract_resp.status_code == 202, extract_resp.text
    extract_id = extract_resp.json()["run_id"]
    assert tick(expected=3)["status"] == "PAUSED"

    extract_state = client.get(f"/v1/projects/{project_id}/engine/runs/{extract_id}", headers=headers)
    assert extract_state.status_code == 200, extract_state.text
    extract_body = extract_state.json()
    assert extract_body["status"] == "PAUSED", extract_body
    obj_products = [name for name in extract_body["products"] if name.endswith(".obj")]
    assert obj_products, extract_body["products"]

    flat_resp = client.post(
        f"/v1/projects/{project_id}/mesh-flatten",
        headers={**headers, "Idempotency-Key": "e2e-flatten"},
        json={"run_id": extract_id, "flattening": "lscm", "pitch_um": 19.2, "frame": "test/flat"},
    )
    assert flat_resp.status_code == 202, flat_resp.text
    flat_id = flat_resp.json()["run_id"]
    assert tick()["status"] == "SUCCEEDED"

    flat_state = client.get(f"/v1/projects/{project_id}/engine/runs/{flat_id}", headers=headers)
    assert flat_state.status_code == 200, flat_state.text
    flat_body = flat_state.json()
    assert flat_body["status"] == "SUCCEEDED", flat_body
    products = set(flat_body["products"])
    assert any(p.endswith("uv.obj") for p in products), products
    assert any(p.endswith("xyz.npy") for p in products), products
