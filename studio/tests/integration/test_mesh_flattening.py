"""Mesh extraction can chain a Studio-configured flattening export."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from studio_api.db import SessionLocal
from studio_api.models import Attempt, Run


def flatten_request(source, **followups):
    from test_mesh_extraction import request

    body = request(source)
    body["parameters"]["followups"] = followups
    return body


def test_followups_require_flatten_before_tifxyz(client, headers, project_id):
    from test_mesh_extraction import asset

    source, _ = asset(project_id)
    body = flatten_request(source, flatten=False, tifxyz=True)
    response = client.post(f"/v1/projects/{project_id}/plans", headers=headers, json=body)
    assert response.status_code == 422, response.text
    assert response.json()["error"]["code"] == "MESH_FOLLOWUPS_INVALID"


def test_completed_mesh_creates_the_export_run_with_a_studio_config(client, headers, project_id, worker, monkeypatch):
    from studio_adapters.mesh_extract import run_mesh
    from studio_api.services import capabilities, flattening
    from test_mesh_extraction import asset, claim

    monkeypatch.setattr(capabilities, "cuda_slim_sha256", lambda: None)
    source, _ = asset(project_id)
    body = flatten_request(source, flatten=True, tifxyz=True, solver="lscm", scope="sheet")
    created = client.post(
        f"/v1/projects/{project_id}/runs",
        headers={**headers, "Idempotency-Key": "flatten-once"},
        json={**body, "name": "Flatten chain"},
    )
    assert created.status_code == 202, created.text
    run = created.json()
    assignment = claim(client, worker)
    with SessionLocal() as session:
        config = session.get(Run, run["id"]).frozen_request["config"]
    run_mesh(config, assignment["output_path"])
    monkeypatch.setattr(flattening, "ct_source", lambda session, source_run: ("https://example.org/ct.zarr", 8.64))
    response = client.post(
        f"/v1/workers/attempts/{assignment['attempt_id']}/complete", headers=worker, json={"exit_code": 0}
    )
    assert response.status_code == 200, response.text
    assert response.json()["run_state"] == "COMPLETED"

    with SessionLocal() as session:
        attempt = session.get(Attempt, assignment["attempt_id"])
        record = (attempt.supervisor or {})["followups"]
        assert record["status"] == "created", record
        export = session.get(Run, record["run_id"])
        parameters = export.request["parameters"]
        assert parameters["flattening_solver"] == "lscm" and parameters["scope"] == "sheet"
        assert "export_tifxyz" not in parameters  # CLI 2.0 always writes TIFXYZ
        assert parameters["source"] == "https://example.org/ct.zarr" and parameters["voxel_um"] == 8.64
        assert parameters["mesh_bundle"].endswith("cli-output")
        matrix = json.loads(Path(parameters["flattening_config"]).read_text())
        assert matrix["output_frame"]["voxel_um"] == 1
        assert matrix["pitch_um"] == 19.2 and matrix["disk_reserve_gib"] == 8
        assert "app_run" not in matrix
        assert export.state == "QUEUED"


def test_mesh_without_a_ct_source_records_why_flattening_was_not_created(
    client, headers, project_id, worker, monkeypatch
):
    from studio_adapters.mesh_extract import run_mesh
    from studio_api.services import capabilities
    from test_mesh_extraction import asset, claim

    monkeypatch.setattr(capabilities, "cuda_slim_sha256", lambda: "1" * 64)
    source, _ = asset(project_id)
    body = flatten_request(source, flatten=True)
    created = client.post(
        f"/v1/projects/{project_id}/runs",
        headers={**headers, "Idempotency-Key": "flatten-no-ct"},
        json={**body, "name": "Flatten without CT"},
    )
    assert created.status_code == 202, created.text
    assignment = claim(client, worker)
    with SessionLocal() as session:
        config = session.get(Run, created.json()["id"]).frozen_request["config"]
    run_mesh(config, assignment["output_path"])
    response = client.post(
        f"/v1/workers/attempts/{assignment['attempt_id']}/complete", headers=worker, json={"exit_code": 0}
    )
    assert response.status_code == 200 and response.json()["run_state"] == "COMPLETED"
    with SessionLocal() as session:
        record = (session.get(Attempt, assignment["attempt_id"]).supervisor or {})["followups"]
        assert record["status"] == "failed" and "original CT" in record["reason"]


def test_config_is_content_addressed_and_rejects_missing_frame(tmp_path):
    from studio_api.errors import ApiError
    from studio_api.services import flattening

    value = flattening.config({"frame": "frame", "origin_xyz": [0, 0, 1.5], "voxel_um": 1.0})
    first = flattening.publish(value, tmp_path)
    second = flattening.publish(value, tmp_path)
    assert first == second and first.parent.name == "flattening-configs"
    assert json.loads(first.read_text())["output_frame"]["origin_xyz_um"] == [0, 0, 1.5]
    with pytest.raises(ApiError):
        flattening.config({"frame": "", "origin_xyz": [0, 0, 0], "voxel_um": 1.0})


def completed_mesh(client, headers, project_id, worker, key):
    from studio_adapters.mesh_extract import run_mesh
    from test_mesh_extraction import asset, claim, request

    source, _ = asset(project_id)
    created = client.post(
        f"/v1/projects/{project_id}/runs",
        headers={**headers, "Idempotency-Key": key},
        json={**request(source), "name": "Extract only"},
    )
    assert created.status_code == 202, created.text
    assignment = claim(client, worker)
    with SessionLocal() as session:
        config = session.get(Run, created.json()["id"]).frozen_request["config"]
    run_mesh(config, assignment["output_path"])
    response = client.post(
        f"/v1/workers/attempts/{assignment['attempt_id']}/complete", headers=worker, json={"exit_code": 0}
    )
    assert response.status_code == 200 and response.json()["run_state"] == "COMPLETED", response.text
    return created.json()["id"]


def test_standalone_flattener_flattens_a_finished_extraction(client, headers, project_id, worker, monkeypatch):
    from studio_api.services import flattening

    mesh_run = completed_mesh(client, headers, project_id, worker, "extract-then-flatten")
    monkeypatch.setattr(flattening, "ct_source", lambda session, source_run: ("https://example.org/ct.zarr", 8.64))
    body = {"run_id": mesh_run, "solver": "lscm", "scope": "patches"}
    url = f"/v1/projects/{project_id}/mesh-flatten"
    first = client.post(url, headers={**headers, "Idempotency-Key": "flatten-standalone"}, json=body)
    assert first.status_code == 202, first.text
    again = client.post(url, headers={**headers, "Idempotency-Key": "flatten-standalone"}, json=body)
    assert again.status_code == 202 and again.json()["id"] == first.json()["id"]
    with SessionLocal() as session:
        export = session.get(Run, first.json()["id"])
        parameters = export.request["parameters"]
        assert export.state == "QUEUED"
        assert parameters["flattening_solver"] == "lscm" and parameters["scope"] == "patches"
        assert "export_tifxyz" not in parameters and parameters["mesh_bundle"].endswith("cli-output")
        assert "app_run" not in json.loads(Path(parameters["flattening_config"]).read_text())


def test_flattener_defaults_to_the_cli_default_sheet_route(client, headers, project_id, worker, monkeypatch):
    from studio_api.services import capabilities, flattening

    monkeypatch.setattr(capabilities, "cuda_slim_sha256", lambda: "1" * 64)
    mesh_run = completed_mesh(client, headers, project_id, worker, "extract-then-default")
    monkeypatch.setattr(flattening, "ct_source", lambda session, source_run: ("https://example.org/ct.zarr", 8.64))
    url = f"/v1/projects/{project_id}/mesh-flatten"
    created = client.post(url, headers={**headers, "Idempotency-Key": "flatten-default"}, json={"run_id": mesh_run})
    assert created.status_code == 202, created.text
    with SessionLocal() as session:
        export = session.get(Run, created.json()["id"])
        parameters = export.request["parameters"]
        assert export.request["recipe_id"] == flattening.NATIVE_RECIPE
        # No matrix selection and no matrix config: export-sheets takes its default route.
        assert not {"flattening_solver", "scope", "flattening_method", "flattening_config"} & set(parameters)
        assert parameters["source"] == "https://example.org/ct.zarr" and parameters["voxel_um"] == 8.64
    from test_mesh_extraction import claim

    assignment = claim(client, worker)
    assert assignment["env"]["STUDIO_CUDA_SLIM_SHA256"] == "1" * 64
    refused = client.post(url, headers=headers, json={"run_id": mesh_run, "solver": "native", "scope": "patches"})
    assert refused.status_code == 422


def test_standalone_flattener_refuses_runs_it_cannot_flatten(client, headers, project_id, worker):
    mesh_run = completed_mesh(client, headers, project_id, worker, "extract-no-ct")
    url = f"/v1/projects/{project_id}/mesh-flatten"
    missing = client.post(url, headers=headers, json={"run_id": "nope"})
    assert missing.status_code == 404
    invalid = client.post(url, headers=headers, json={"run_id": mesh_run, "solver": "arap"})
    assert invalid.status_code == 422
    legacy = client.post(url, headers=headers, json={"run_id": mesh_run, "tifxyz": False})
    assert legacy.status_code == 422
    no_ct = client.post(url, headers=headers, json={"run_id": mesh_run, "solver": "lscm"})
    assert no_ct.status_code == 409 and no_ct.json()["error"]["code"] == "FLATTEN_CT_UNAVAILABLE"


def test_follow_up_always_exports_tifxyz(client, headers, project_id, worker, monkeypatch):
    from studio_adapters.mesh_extract import run_mesh
    from studio_api.services import flattening
    from test_mesh_extraction import asset, claim

    source, _ = asset(project_id)
    created = client.post(
        f"/v1/projects/{project_id}/runs",
        headers={**headers, "Idempotency-Key": "flatten-no-tif"},
        json={**flatten_request(source, flatten=True, tifxyz=False, solver="lscm"), "name": "Chain"},
    )
    assert created.status_code == 202, created.text
    assignment = claim(client, worker)
    with SessionLocal() as session:
        config = session.get(Run, created.json()["id"]).frozen_request["config"]
    run_mesh(config, assignment["output_path"])
    monkeypatch.setattr(flattening, "ct_source", lambda session, source_run: ("https://example.org/ct.zarr", 8.64))
    response = client.post(
        f"/v1/workers/attempts/{assignment['attempt_id']}/complete", headers=worker, json={"exit_code": 0}
    )
    assert response.status_code == 200, response.text
    with SessionLocal() as session:
        record = (session.get(Attempt, assignment["attempt_id"]).supervisor or {})["followups"]
        assert record["status"] == "created", record
        assert "export_tifxyz" not in session.get(Run, record["run_id"]).request["parameters"]


def test_mesh_cpu_with_historical_flatboi_refuses_native_slim(client, headers, project_id, monkeypatch):
    from studio_api.services import capabilities
    from test_mesh_extraction import asset

    source, _ = asset(project_id)
    monkeypatch.setattr(capabilities, "runtime", lambda: {"flatboi": "/historical/AppRun", "gpus": []})
    response = client.post(
        f"/v1/projects/{project_id}/plans", headers=headers, json=flatten_request(source, flatten=True)
    )
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "FLATTEN_RUNTIME_UNAVAILABLE"


def test_mesh_matrix_slim_never_changes_algorithm(client, headers, project_id, monkeypatch):
    from studio_api.services import capabilities
    from test_mesh_extraction import asset

    source, _ = asset(project_id)
    monkeypatch.setattr(capabilities, "runtime", lambda: {"flatboi": "/historical/AppRun"})
    response = client.post(
        f"/v1/projects/{project_id}/plans",
        headers=headers,
        json=flatten_request(source, flatten=True, solver="slim", scope="patches"),
    )
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "FLATTEN_BACKEND_UNSUPPORTED"
