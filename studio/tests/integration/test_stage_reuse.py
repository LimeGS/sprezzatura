"""Reuse selects a project-owned completed attempt, never a client filesystem path."""

import hashlib

import pytest
from studio_api.db import SessionLocal
from studio_api.models import Attempt, Run
from test_run_lifecycle import claim

RECIPE = "ct.run.afv-lasagna.qual-v2.native"


def test_plan_and_dispatch_pin_latest_donor_output(client, headers, project_id, worker, donor, request_body):
    run_id, _, output = donor
    request_body["parameters"]["reuse_run_id"] = run_id
    before = (output / "RUN.json").read_bytes()
    response = client.post(f"/v1/projects/{project_id}/plans", headers=headers, json=request_body)
    assert response.status_code == 201, response.text
    plan = response.json()
    assert plan["state"] == "READY", plan["preflight"]
    argv = plan["preview"]["argv"]
    assert argv[argv.index("--reuse-from") + 1] == str(output)
    assert argv[argv.index("--reuse-from-sha256") + 1] == hashlib.sha256(before).hexdigest()
    response = client.post(
        f"/v1/projects/{project_id}/runs",
        headers=headers,
        json={**request_body, "name": "reuse", "plan_id": plan["id"]},
    )
    assert response.status_code == 202, response.text
    assignment = claim(client, worker)
    assert "--reuse-from" in assignment["argv"]
    assert assignment["argv"][assignment["argv"].index("--until") + 1] == "field"
    assert (output / "RUN.json").read_bytes() == before


@pytest.mark.parametrize("change", ["active", "missing", "project", "incomplete", "symlink", "outside"])
def test_rejects_unavailable_or_unsafe_donor(client, headers, project_id, donor, request_body, change, tmp_path):
    run_id, attempt_id, output = donor
    with SessionLocal() as db:
        if change == "active":
            db.get(Run, run_id).state = "RUNNING"
        elif change == "project":
            from studio_api.models import Project

            other = Project(name="other", slug="other", created_by="dev")
            db.add(other)
            db.flush()
            db.get(Run, run_id).project_id = other.id
        elif change == "outside":
            attempt = db.get(Attempt, attempt_id)
            attempt.compiled = {**attempt.compiled, "output_path": str(tmp_path)}
        db.commit()
    if change == "incomplete":
        (output / "RUN.json").write_text("{}")
    if change == "symlink":
        (output / "RUN.json").rename(output / "hidden.json")
        (output / "RUN.json").symlink_to(output / "hidden.json")
    request_body["parameters"]["reuse_run_id"] = "not-found" if change == "missing" else run_id
    response = client.post(f"/v1/projects/{project_id}/plans", headers=headers, json=request_body)
    assert response.status_code in (404, 409, 422), response.text


@pytest.mark.parametrize("key", ["reuse_from", "reuse_from_sha256", "reuse_run_id"])
def test_reuse_controls_cannot_be_overridden_by_resources(client, headers, project_id, request_body, key):
    request_body["input_revisions"][key] = request_body["input_revisions"]["source"]
    response = client.post(f"/v1/projects/{project_id}/plans", headers=headers, json=request_body)
    assert response.status_code == 422, response.text
    assert response.json()["error"]["code"] == "SERVER_OWNED_PATH"


def test_rejects_client_reuse_path(client, headers, project_id, request_body):
    request_body["parameters"].update(reuse_from="/arbitrary", reuse_from_sha256="a" * 64)
    response = client.post(f"/v1/projects/{project_id}/plans", headers=headers, json=request_body)
    assert response.status_code == 422, response.text
    assert response.json()["error"]["code"] == "SERVER_OWNED_PATH"


def test_donor_changed_after_plan_requires_new_plan(client, headers, project_id, donor, request_body):
    run_id, _, output = donor
    request_body["parameters"]["reuse_run_id"] = run_id
    response = client.post(f"/v1/projects/{project_id}/plans", headers=headers, json=request_body)
    assert response.status_code == 201, response.text
    plan = response.json()
    path = output / "RUN.json"
    path.write_bytes(path.read_bytes() + b"\n")
    response = client.post(
        f"/v1/projects/{project_id}/runs",
        headers=headers,
        json={**request_body, "name": "stale", "plan_id": plan["id"]},
    )
    assert response.status_code == 409, response.text
    assert response.json()["error"]["code"] == "REUSE_SOURCE_CHANGED"


@pytest.mark.parametrize("dispatched", [False, True, "lost"])
def test_donor_retry_is_coordinated_with_consumer_dispatch(
    client, headers, project_id, worker, donor, request_body, dispatched
):
    run_id, _, _ = donor
    request_body["parameters"]["reuse_run_id"] = run_id
    plan = client.post(f"/v1/projects/{project_id}/plans", headers=headers, json=request_body).json()
    response = client.post(
        f"/v1/projects/{project_id}/runs",
        headers=headers,
        json={**request_body, "name": "consumer", "plan_id": plan["id"]},
    )
    assert response.status_code == 202, response.text
    consumer = response.json()
    if dispatched:
        assignment = claim(client, worker)
        assert assignment["run_id"] == consumer["id"]
        if dispatched == "lost":
            from datetime import datetime, timedelta, timezone

            from studio_api.services.worker_service import reconcile_stale
            from studio_api.settings import settings

            with SessionLocal() as db:
                db.get(Attempt, assignment["attempt_id"]).heartbeat_at = datetime.now(timezone.utc) - timedelta(days=1)
                db.flush()
                assert consumer["id"] in reconcile_stale(db, settings())
                db.commit()
    current = client.get(f"/v1/projects/{project_id}/runs/{run_id}", headers=headers).json()
    response = client.post(
        f"/v1/projects/{project_id}/runs/{run_id}/actions",
        headers=headers,
        json={"action": "retry", "expected_revision": current["revision"], "payload": {}},
    )
    if dispatched:
        assert response.status_code == 409, response.text
        assert response.json()["error"]["code"] == "REUSE_SOURCE_IN_USE"
    else:
        assert response.status_code == 202, response.text
        # Keep the retried donor out of the worker queue to select the stale consumer.
        with SessionLocal() as db:
            db.get(Run, run_id).state = "STOPPED"
            db.commit()
        result = client.post("/v1/workers/claim", headers=worker, json={})
        assert result.status_code == 200 and result.json()["assignment"] is None, result.text
        saved = client.get(f"/v1/projects/{project_id}/runs/{consumer['id']}", headers=headers).json()
        assert saved["state"] == "BLOCKED"


def test_sqlite_dispatch_holds_write_exclusion_during_donor_validation(
    client, headers, project_id, worker, donor, request_body, monkeypatch
):
    import sqlite3

    from studio_api.services import plans
    from studio_api.settings import settings

    run_id, _, _ = donor
    request_body["parameters"]["reuse_run_id"] = run_id
    plan = client.post(f"/v1/projects/{project_id}/plans", headers=headers, json=request_body).json()
    response = client.post(
        f"/v1/projects/{project_id}/runs",
        headers=headers,
        json={**request_body, "name": "consumer", "plan_id": plan["id"]},
    )
    assert response.status_code == 202, response.text
    original = plans.resolve_reuse_source

    def race(session, project, donor_id):
        result = original(session, project, donor_id)
        # A competing lifecycle writer must wait until claim commits its dispatch.
        db = sqlite3.connect(settings().database_url.removeprefix("sqlite:///"), timeout=0)
        try:
            with pytest.raises(sqlite3.OperationalError, match="locked"):
                db.execute("UPDATE runs SET revision=revision+1 WHERE id=?", (donor_id,))
        finally:
            db.rollback()
            db.close()
        return result

    monkeypatch.setattr(plans, "resolve_reuse_source", race)
    assert claim(client, worker)["run_id"] == response.json()["id"]
