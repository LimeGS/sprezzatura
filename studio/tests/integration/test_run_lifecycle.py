"""End-to-end run lifecycle through the public API, with a simulated worker."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from studio_api.settings import settings

RECIPE = "ct.demo.classical"


def make_plan(client, headers, project_id, recipe=RECIPE, parameters=None):
    response = client.post(
        f"/v1/projects/{project_id}/plans",
        headers=headers,
        json={"recipe_id": recipe, "parameters": parameters or {}, "input_revisions": {}},
    )
    assert response.status_code == 201, response.text
    return response.json()


def make_run(client, headers, project_id, name="demo", recipe=RECIPE, parameters=None, plan=True):
    plan = make_plan(client, headers, project_id, recipe, parameters)
    response = client.post(
        f"/v1/projects/{project_id}/runs",
        headers=headers,
        json={
            "name": name,
            "recipe_id": recipe,
            "parameters": parameters or {},
            "input_revisions": {},
            "plan_id": plan["id"] if plan else None,
        },
    )
    assert response.status_code == 202, response.text
    return response.json(), plan


def claim(client, worker):
    response = client.post("/v1/workers/claim", headers={"X-Worker-Token": worker["X-Worker-Token"]})
    assert response.status_code == 200, response.text
    return response.json()["assignment"]


def write_receipts(assignment):
    output = Path(assignment["output_path"])
    output.mkdir(parents=True, exist_ok=True)
    (output / "RUN.json").write_text(
        json.dumps({"status": "COMPLETE", "config": {"until": "render"}, "stages": {"render": {"status": "done"}}})
    )
    (output / "surfaces").mkdir(exist_ok=True)
    (output / "surfaces" / "STATUS.json").write_text(json.dumps({"status": "COMPLETE"}))


def test_plan_preflight_is_ready_and_previews_the_server_output(client, headers, project_id):
    plan = make_plan(client, headers, project_id)
    assert plan["state"] == "READY"
    assert plan["preflight"]["ok"] is True
    assert plan["preflight"]["errors"] == []
    assert plan["preview"]["argv"]
    assert "$OUTPUT" not in " ".join(plan["preview"]["argv"])


@pytest.mark.parametrize(
    "cuda,mps,explicit,expected",
    [
        (True, True, None, "cuda"),
        (False, True, None, "mps"),
        (False, False, None, "cpu"),
        (True, True, "cpu", "cpu"),
        (True, True, "mps", "mps"),
    ],
)
def test_device_priority_is_frozen_for_preview_and_dispatch(
    client, headers, project_id, worker, monkeypatch, cuda, mps, explicit, expected
):
    from studio_api.services import capabilities

    monkeypatch.setattr(capabilities, "_torch_state", lambda value=None: ("test", cuda, mps))
    parameters = {"device": explicit} if explicit else {}
    run, plan = make_run(client, headers, project_id, name="device", parameters=parameters)
    assert plan["preflight"]["ok"], plan["preflight"]
    argv = plan["preview"]["argv"]
    assert argv[argv.index("--device") + 1] == expected
    assert run["frozen_request"]["device"] == expected
    assignment = claim(client, worker)
    assert assignment is not None
    assert assignment["argv"][assignment["argv"].index("--device") + 1] == expected


def test_explicit_unavailable_device_is_not_silently_replaced(client, headers, project_id, monkeypatch):
    from studio_api.services import capabilities

    monkeypatch.setattr(capabilities, "_torch_state", lambda value=None: ("test", False, False))
    for device in ("cuda", "mps"):
        plan = make_plan(client, headers, project_id, parameters={"device": device})
        assert not plan["preflight"]["ok"]
        assert any(error["code"] == "ACCELERATOR_UNAVAILABLE" for error in plan["preflight"]["errors"])


def test_new_native_ct_plan_defaults_to_slim_and_keeps_field_terminal(client, headers, project_id, monkeypatch):
    from studio_api.services import capabilities

    monkeypatch.setattr(capabilities, "_lasagna_runtime_error", lambda *args: None)
    plan = make_plan(
        client,
        headers,
        project_id,
        recipe="ct.run.ct-only.qual-v2.native",
        parameters={"scroll": "PHerc0175A", "scan": "20250521115057", "ct_mode": "stream", "until": "field"},
    )
    assert plan["preflight"]["ok"], plan["preflight"]
    argv = plan["preview"]["argv"]
    assert argv[argv.index("--flattening-method") + 1] == "slim"
    assert argv[argv.index("--until") + 1] == "field"


def test_happy_path_completes_and_publishes_the_bundle(client, headers, project_id, worker):
    run, plan = make_run(client, headers, project_id, name="happy")
    assignment = claim(client, worker)
    assert assignment["run_id"] == run["id"]
    assert assignment["argv"][0]
    write_receipts(assignment)

    heartbeat = client.post(
        f"/v1/workers/attempts/{assignment['attempt_id']}/heartbeat",
        headers={"X-Worker-Token": worker["X-Worker-Token"]},
        json={"process_identity": {"pid": 1}},
    )
    assert heartbeat.status_code == 200

    complete = client.post(
        f"/v1/workers/attempts/{assignment['attempt_id']}/complete",
        headers={"X-Worker-Token": worker["X-Worker-Token"]},
        json={"exit_code": 0, "killed": False, "process_identity": {"pid": 1}},
    )
    assert complete.status_code == 200, complete.text

    final = client.get(f"/v1/projects/{project_id}/runs/{run['id']}", headers=headers).json()
    assert final["state"] == "COMPLETED"
    assert final["numerical_state"] in {"MEASURED", "UNMEASURED"}
    assert final["publication_state"] == "PUBLISHED"

    artifacts = client.get(f"/v1/projects/{project_id}/artifacts", headers=headers, params={"run_id": run["id"]})
    assert artifacts.status_code == 200
    assert len(artifacts.json()["artifacts"]) >= 1

    events = client.get(f"/v1/projects/{project_id}/runs/{run['id']}/events", headers=headers)
    types = [event["type"] for event in events.json()["events"]]
    assert {"run.created", "run.dispatched", "run.finished"} <= set(types)

    resources = client.get(f"/v1/projects/{project_id}/resources", headers=headers).json()["resources"]
    assert any(resource["kind"] == "run_bundle" for resource in resources)
    assert plan["id"]


def test_run_outputs_list_and_serve_only_viewable_files(client, headers, project_id):
    from studio_api.services.paths import run_output_path

    run, _ = make_run(client, headers, project_id, name="viewer")
    output = run_output_path(run["id"])
    (output / "flat").mkdir(parents=True)
    (output / "flat" / "chart-000000001.png").write_bytes(b"\x89PNG\r\n\x1a\n")
    (output / "meshes").mkdir()
    (output / "meshes" / "level-0001.obj").write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n")
    (output / "level--1.obj").write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n")
    (output / "overview.png").write_bytes(b"\x89PNG\r\n\x1a\n")
    (output / "RUN.json").write_text(json.dumps({"status": "COMPLETE"}))

    listing = client.get(f"/v1/projects/{project_id}/runs/{run['id']}/outputs", headers=headers)
    assert listing.status_code == 200, listing.text
    body = listing.json()
    assert body["exists"] is True
    assert [item["path"] for item in body["sheets"]] == ["overview.png", "flat/chart-000000001.png"]
    assert [item["path"] for item in body["meshes"]] == ["level--1.obj", "meshes/level-0001.obj"]
    assert body["truncated"] is False

    file_url = f"/v1/projects/{project_id}/runs/{run['id']}/outputs/file"
    sheet = client.get(file_url, headers=headers, params={"path": "flat/chart-000000001.png"})
    assert sheet.status_code == 200
    assert sheet.headers["content-type"] == "image/png"

    mesh = client.get(file_url, headers=headers, params={"path": "meshes/level-0001.obj"})
    assert mesh.status_code == 200
    assert mesh.text.startswith("v 0 0 0")
    root_mesh = client.get(file_url, headers=headers, params={"path": "level--1.obj"})
    assert root_mesh.status_code == 200
    assert root_mesh.text.startswith("v 0 0 0")

    traversal = client.get(file_url, headers=headers, params={"path": "../RUN.json"})
    assert traversal.status_code == 422
    unsupported = client.get(file_url, headers=headers, params={"path": "RUN.json"})
    assert unsupported.status_code == 415
    missing = client.get(file_url, headers=headers, params={"path": "flat/none.png"})
    assert missing.status_code == 404


def test_freshly_claimed_attempt_is_not_declared_stale(client, headers, project_id, worker):
    from datetime import datetime, timedelta, timezone

    from studio_api.db import session_scope
    from studio_api.models import Attempt
    from studio_api.services import worker_service
    from studio_api.settings import settings

    run, _ = make_run(client, headers, project_id, name="fresh-claim")
    assignment = claim(client, worker)

    with session_scope() as session:
        assert worker_service.reconcile_stale(session, settings()) == []

    beat = client.post(
        f"/v1/workers/attempts/{assignment['attempt_id']}/heartbeat",
        headers={"X-Worker-Token": worker["X-Worker-Token"]},
        json={"process_identity": {"pid": 1}},
    )
    assert beat.status_code == 200, beat.text

    with session_scope() as session:
        attempt = session.get(Attempt, assignment["attempt_id"])
        attempt.heartbeat_at = datetime.now(timezone.utc) - timedelta(seconds=600)
    with session_scope() as session:
        assert worker_service.reconcile_stale(session, settings()) == [run["id"]]

    final = client.get(f"/v1/projects/{project_id}/runs/{run['id']}/state", headers=headers).json()
    assert final["state"] == "RECONCILIATION_REQUIRED"


def test_action_rejects_a_stale_revision(client, headers, project_id, worker):
    run, _ = make_run(client, headers, project_id, name="stale")
    claim(client, worker)
    response = client.post(
        f"/v1/projects/{project_id}/runs/{run['id']}/actions",
        headers=headers,
        json={"action": "stop", "expected_revision": 999},
    )
    assert response.status_code == 409
    assert response.json()["error"]["code"] == "STALE_REVISION"


def test_stop_is_cooperative_then_force_kill(client, headers, project_id, worker):
    run, _ = make_run(client, headers, project_id, name="stoppable")
    assignment = claim(client, worker)
    # A synthetic demo has no verified stop contract, so the UI must not offer it.
    current = client.get(f"/v1/projects/{project_id}/runs/{run['id']}/state", headers=headers).json()
    assert "stop" not in current["allowed_actions"]

    # The scheduler/operator can still mark a stop; the worker is told cooperatively.
    from studio_api.db import session_scope
    from studio_api.models import Run

    with session_scope() as session:
        record = session.get(Run, run["id"])
        record.state = "STOP_REQUESTED"
        record.execution_state = "STOP_REQUESTED"
        record.stop_requested = True
        record.revision += 1
    beat = client.post(
        f"/v1/workers/attempts/{assignment['attempt_id']}/heartbeat",
        headers={"X-Worker-Token": worker["X-Worker-Token"]},
        json={"process_identity": {"pid": 1}},
    )
    assert beat.json()["stop"] is True

    current = client.get(f"/v1/projects/{project_id}/runs/{run['id']}/state", headers=headers).json()
    assert "force_kill" in current["allowed_actions"]
    force = client.post(
        f"/v1/projects/{project_id}/runs/{run['id']}/actions",
        headers=headers,
        json={"action": "force_kill", "expected_revision": current["revision"]},
    )
    assert force.status_code == 202, force.text
    beat = client.post(
        f"/v1/workers/attempts/{assignment['attempt_id']}/heartbeat",
        headers={"X-Worker-Token": worker["X-Worker-Token"]},
        json={"process_identity": {"pid": 1}},
    )
    assert beat.json()["force_kill"] is True


def test_run_create_is_idempotent_and_conflicts_on_reuse(client, headers, project_id):
    plan = make_plan(client, headers, project_id)
    body = {
        "name": "idempotent",
        "recipe_id": RECIPE,
        "parameters": {},
        "input_revisions": {},
        "plan_id": plan["id"],
    }
    first = client.post(f"/v1/projects/{project_id}/runs", headers={**headers, "Idempotency-Key": "k1"}, json=body)
    second = client.post(f"/v1/projects/{project_id}/runs", headers={**headers, "Idempotency-Key": "k1"}, json=body)
    assert first.status_code == second.status_code == 202
    assert first.json()["id"] == second.json()["id"]

    conflict = client.post(
        f"/v1/projects/{project_id}/runs",
        headers={**headers, "Idempotency-Key": "k1"},
        json={**body, "name": "different"},
    )
    assert conflict.status_code == 409
    assert conflict.json()["error"]["code"] == "IDEMPOTENCY_CONFLICT"


def test_sse_stream_terminates_with_a_terminal_event(client, headers, project_id, worker):
    run, _ = make_run(client, headers, project_id, name="streamed")
    assignment = claim(client, worker)
    write_receipts(assignment)
    client.post(
        f"/v1/workers/attempts/{assignment['attempt_id']}/complete",
        headers={"X-Worker-Token": worker["X-Worker-Token"]},
        json={"exit_code": 0, "killed": False, "process_identity": {"pid": 1}},
    )
    with client.stream(
        "GET",
        f"/v1/projects/{project_id}/runs/{run['id']}/events",
        headers={**headers, "Accept": "text/event-stream"},
    ) as response:
        assert response.status_code == 200
        body = "".join(chunk for chunk in response.iter_text())
    assert "event: run.finished" in body
    assert "event: terminal" in body
    assert '"state": "COMPLETED"' in body


def test_invalid_plan_cannot_start_a_run(client, headers, project_id):
    response = client.post(
        f"/v1/projects/{project_id}/plans",
        headers=headers,
        json={"recipe_id": "ct.run.ct-only.qual-v2.native", "parameters": {}, "input_revisions": {}},
    )
    assert response.status_code == 201
    plan = response.json()
    assert plan["state"] == "INVALID"
    run = client.post(
        f"/v1/projects/{project_id}/runs",
        headers=headers,
        json={"name": "invalid", "recipe_id": "ct.run.ct-only.qual-v2.native", "parameters": {}, "input_revisions": {}},
    )
    assert run.status_code == 422
    assert run.json()["error"]["code"] == "PREFLIGHT_FAILED"


def test_settings_are_reachable_for_the_scheduler():
    assert settings().data_root.is_dir()


def test_the_original_process_reattaches_after_an_api_outage(client, headers, project_id, worker):
    from datetime import datetime, timedelta, timezone

    from studio_api.db import session_scope
    from studio_api.models import Attempt
    from studio_api.services import worker_service
    from studio_api.settings import settings

    run, _ = make_run(client, headers, project_id, name="outage")
    assignment = claim(client, worker)
    token = {"X-Worker-Token": worker["X-Worker-Token"]}
    url = f"/v1/workers/attempts/{assignment['attempt_id']}/heartbeat"
    assert client.post(url, headers=token, json={"process_identity": {"pid": 1}}).status_code == 200
    with session_scope() as session:
        attempt = session.get(Attempt, assignment["attempt_id"])
        attempt.heartbeat_at = datetime.now(timezone.utc) - timedelta(seconds=600)
        fencing = attempt.fencing_token
    with session_scope() as session:
        assert worker_service.reconcile_stale(session, settings()) == [run["id"]]

    # Without the fencing token the closed attempt stays closed.
    assert client.post(url, headers=token, json={"process_identity": {"pid": 1}}).status_code == 409
    beat = client.post(url, headers=token, json={"process_identity": {"pid": 1}, "fencing_token": fencing})
    assert beat.status_code == 200, beat.text
    state = client.get(f"/v1/projects/{project_id}/runs/{run['id']}/state", headers=headers).json()
    assert state["state"] == "RUNNING"
    events = client.get(f"/v1/projects/{project_id}/runs/{run['id']}/events", headers=headers).json()["events"]
    assert "run.reattached" in {event["type"] for event in events}


def test_a_failed_attempt_reports_the_engine_error(client, headers, project_id, worker):
    from studio_api.db import session_scope
    from studio_api.models import Attempt

    run, _ = make_run(client, headers, project_id, name="failing")
    assignment = claim(client, worker)
    output = Path(assignment["output_path"])
    output.parent.mkdir(parents=True, exist_ok=True)
    Path(f"{output}.events.jsonl").write_text(
        '{"v":1,"run_id":"r","attempt":1,"seq":0,"event":"run.start"}\n'
        '{"v":1,"run_id":"r","attempt":1,"seq":1,"event":"error",'
        '"message":"sweep 3 needs 9 bytes, 1 free in /x: No space left on device","class":"resource"}\n'
        '{"v":1,"run_id":"r","attempt":1,"seq":2,"event":"run.end","status":"error","exit_code":1}\n'
        '{"v":1,"run_id":"r","attempt":1,"seq":3,"event":"run.e'
    )
    complete = client.post(
        f"/v1/workers/attempts/{assignment['attempt_id']}/complete",
        headers={"X-Worker-Token": worker["X-Worker-Token"]},
        json={"exit_code": 1, "killed": False, "process_identity": {"pid": 1}},
    )
    assert complete.status_code == 200, complete.text
    with session_scope() as session:
        failure = session.get(Attempt, assignment["attempt_id"]).observation["failure"]
    assert failure["class"] == "resource"
    assert "No space left on device" in failure["message"]
    assert failure["source"] == "events"
