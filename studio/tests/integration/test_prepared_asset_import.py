import hashlib
import json
import shutil
from pathlib import Path

import pytest
from studio_api.db import SessionLocal
from studio_api.models import Attempt, ImportJob, Run
from studio_api.services.resources import process_import_job, resource_dict
from studio_api.settings import settings
from test_run_lifecycle import claim


@pytest.fixture(autouse=True)
def preparation_capacity(monkeypatch):
    # These lifecycle fixtures write tiny receipts; capacity cases have their own tests.
    usage = shutil.disk_usage(settings().data_root)
    monkeypatch.setattr(shutil, "disk_usage", lambda path: usage._replace(free=100 << 30))


@pytest.mark.parametrize("budget", [-1, True, "bad", 0])
def test_prepared_import_rejects_invalid_budget(client, headers, project_id, request_body, budget):
    response = client.post(
        f"/v1/projects/{project_id}/imports",
        headers=headers,
        json={
            "name": "invalid budget",
            "mode": "prepared_assets",
            "preparation_parameters": {"field_spacing_um": 40.0, "roi": [0, 8, 0, 8, 0, 8], "bounded_gib": budget},
            "preparation_inputs": request_body["input_revisions"],
        },
    )
    assert response.status_code == 422


def test_prepared_import_queues_bounded_worker_and_does_not_publish_early(client, headers, project_id, request_body):
    params = {
        "device": "cpu",
        "field_spacing_um": 40.0,
        "roi": [0, 8, 0, 8, 0, 8],
        "bounded_gib": 0.0625,
        "cache_gib": 0.25,
        "reserve_gib": 0,
    }
    response = client.post(
        f"/v1/projects/{project_id}/imports",
        headers=headers,
        json={
            "name": "prepared pair",
            "mode": "prepared_assets",
            "preparation_parameters": params,
            "preparation_inputs": request_body["input_revisions"],
        },
    )
    assert response.status_code == 202, response.text
    with SessionLocal() as db:
        job = db.get(ImportJob, response.json()["id"])
        process_import_job(db, job, settings(), correlation_id="test")
        assert job.state == "PREPARING"
        producer = db.get(Run, job.request["producer_run_id"])
        assert producer.frozen_request["bounded_preparation"] is True
        assert producer.frozen_request["until"] == "fibres"
        assert job.resource_id is None
        process_import_job(db, job, settings(), correlation_id="test")
        assert job.request["producer_run_id"] == producer.id
        producer.state = "FAILED"
        db.flush()
        process_import_job(db, job, settings(), correlation_id="test")
        assert job.state == "PREPARATION_BLOCKED"
        assert job.resource_id is None
        assert job.request["producer_run_id"] == producer.id
        producer.state = "QUEUED"
        db.flush()
        process_import_job(db, job, settings(), correlation_id="test")
        assert job.state == "PREPARING"
        assert job.error is None


def test_prepared_import_requires_pinned_pair(client, headers, project_id):
    response = client.post(
        f"/v1/projects/{project_id}/imports",
        headers=headers,
        json={"name": "missing pair", "mode": "prepared_assets", "preparation_parameters": {"field_spacing_um": 40.0}},
    )
    assert response.status_code == 422


def test_direct_pair_requires_resolution_not_manual_prepared_import(client, headers, project_id, request_body):
    response = client.post(f"/v1/projects/{project_id}/plans", headers=headers, json=request_body)
    assert response.status_code == 201
    assert response.json()["state"] != "READY"
    codes = {e["code"] for e in response.json()["preflight"]["errors"]}
    assert "FIELD_SPACING_REQUIRED" in codes
    assert "ASSET_PREPARATION_REQUIRED" not in codes


@pytest.mark.parametrize("corrupt", [False, True])
def test_completed_import_is_a_bound_reusable_asset(client, headers, project_id, request_body, worker, corrupt):
    parameters = {
        "device": "cpu",
        "field_spacing_um": 40.0,
        "roi": [0, 8, 0, 8, 0, 8],
        "bounded_gib": 0.0625,
        "cache_gib": 0.25,
        "reserve_gib": 0,
    }
    response = client.post(
        f"/v1/projects/{project_id}/imports",
        headers=headers,
        json={
            "name": "prepared pair",
            "mode": "prepared_assets",
            "preparation_parameters": parameters,
            "preparation_inputs": request_body["input_revisions"],
        },
    )
    job_id = response.json()["id"]
    with SessionLocal() as db:
        job = db.get(ImportJob, job_id)
        process_import_job(db, job, settings(), correlation_id="test")
        db.commit()
    assignment = claim(client, worker)
    output = Path(assignment["output_path"])
    output.mkdir()
    inventory = {}
    for name in (
        "PREPARED.json",
        "FIBRES.json",
        "source.sqlite",
        "products.sqlite",
        "coarse/COARSE.json",
        "fibres/fibres.sqlite",
    ):
        path = output / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"prepared fixture")
        inventory[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    seal = json.dumps({"schema": "winding-prepared-asset-v1", "files": inventory}).encode()
    (output / "PREPARED_ASSET.json").write_bytes(seal)
    (output / "RUN.json").write_text(
        json.dumps(
            {
                "schema": "winding-field-run-v1",
                "status": "PAUSED",
                "implementation_sha256": "producer",
                "prepared_asset_sha256": hashlib.sha256(seal).hexdigest(),
                "config": {"bounded_preparation": True, "fibres": "x", "lasagna_input": "y"},
                "stages": {
                    name: {"receipt": receipt, "sha256": "a" * 64}
                    for name, receipt in [("prepare", "PREPARED.json"), ("fibres", "FIBRES.json")]
                },
            }
        )
    )
    with SessionLocal() as db:
        job = db.get(ImportJob, job_id)
        db.get(Run, job.request["producer_run_id"]).state = "PAUSED"
        db.get(Attempt, assignment["attempt_id"]).state = "EXITED"
        db.flush()
        if corrupt:
            from studio_api.errors import ApiError

            (output / "fibres/fibres.sqlite").write_bytes(b"changed")
            with pytest.raises(ApiError, match="inventory"):
                process_import_job(db, job, settings(), correlation_id="test")
            assert job.resource_id is None
            return
        (output / "PREPARED_ASSET.json").unlink()
        process_import_job(db, job, settings(), correlation_id="test")
        assert job.state == "PREPARATION_BLOCKED"
        assert job.resource_id is None
        (output / "PREPARED_ASSET.json").write_bytes(seal)
        resource = process_import_job(db, job, settings(), correlation_id="test")
        assert job.state == "COMPLETED"
        revision_id = resource_dict(db, resource)["latest_revision_id"]
        db.commit()
    body = {"recipe_id": request_body["recipe_id"], "parameters": {"prepared_asset_revision_id": revision_id}}
    response = client.post(f"/v1/projects/{project_id}/plans", headers=headers, json=body)
    assert response.status_code == 201, response.text
    plan = response.json()
    assert plan["state"] == "READY", plan
    assert "--reuse-from" in plan["preview"]["argv"]
    assert plan["preview"]["effective_parameters"]["until"] == "field"
    started = client.post(
        f"/v1/projects/{project_id}/runs",
        headers=headers,
        json={**body, "name": "prepared field", "plan_id": plan["id"]},
    )
    assert started.status_code == 202, started.text
    consumer = claim(client, worker)
    assert consumer["run_id"] == started.json()["id"]
    body["parameters"]["field_spacing_um"] = 80.0
    response = client.post(f"/v1/projects/{project_id}/plans", headers=headers, json=body)
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "PREPARED_GEOMETRY_MISMATCH"
