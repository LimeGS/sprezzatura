"""Stage actions run CLI commands on a run's own output; run references read completed runs."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from studio_api.db import SessionLocal
from studio_api.models import Attempt, Run
from test_run_lifecycle import claim, make_run


def _host(client, headers, project_id, worker, operation_id, name, state="COMPLETED"):
    run, _ = make_run(client, headers, project_id, name=name)
    assignment = claim(client, worker)
    output = Path(assignment["output_path"])
    output.mkdir(parents=True, exist_ok=True)
    (output / "RUN.json").write_text(json.dumps({"status": "COMPLETE"}))
    with SessionLocal() as db:
        saved = db.get(Run, run["id"])
        saved.operation_id = operation_id
        saved.state = state
        saved.execution_state = state
        saved.frozen_request = {**(saved.frozen_request or {}), "output": str(output)}
        attempt = db.get(Attempt, assignment["attempt_id"])
        attempt.state = "EXITED"
        attempt.exit_code = 0
        db.commit()
    return run["id"], output


def _get(client, headers, project_id, run_id):
    response = client.get(f"/v1/projects/{project_id}/runs/{run_id}", headers=headers)
    assert response.status_code == 200, response.text
    return response.json()


def _act(client, headers, project_id, run_id, payload):
    revision = _get(client, headers, project_id, run_id)["revision"]
    return client.post(
        f"/v1/projects/{project_id}/runs/{run_id}/actions",
        headers=headers,
        json={"action": "stage", "expected_revision": revision, "payload": payload},
    )


def test_stage_runs_a_cli_command_on_the_run_output(client, headers, project_id, worker):
    run_id, output = _host(client, headers, project_id, worker, "wf.run", "host")
    current = _get(client, headers, project_id, run_id)
    assert "stage" in current["allowed_actions"]
    assert "wf.mesh" in current["stage_operations"]
    response = _act(client, headers, project_id, run_id, {"operation_id": "wf.mesh", "parameters": {"offline": False}})
    assert response.status_code == 202, response.text
    assignment = claim(client, worker)
    assert assignment["run_id"] == run_id
    argv = assignment["argv"]
    assert "mesh" in argv and str(output) in argv and "--no-offline" in argv
    with SessionLocal() as db:
        assert db.get(Attempt, assignment["attempt_id"]).action == "stage"
    complete = client.post(
        f"/v1/workers/attempts/{assignment['attempt_id']}/complete",
        headers={"X-Worker-Token": worker["X-Worker-Token"]},
        json={"exit_code": 0, "killed": False, "process_identity": {"pid": 1}},
    )
    assert complete.status_code == 200, complete.text


@pytest.mark.parametrize(
    "payload,code",
    [
        ({"operation_id": "wf.scroll_tiles"}, "STAGE_UNSUPPORTED"),
        ({"operation_id": "wf.mesh", "parameters": {"run": "/etc"}}, "STAGE_PARAMETER_NOT_ALLOWED"),
        ({"operation_id": "wf.mesh", "parameters": {"_cli_config": "/etc/passwd"}}, "STAGE_PARAMETER_NOT_ALLOWED"),
        ({"operation_id": "wf.mesh", "parameters": {"offline": "yes"}}, "INVALID_STAGE"),
    ],
)
def test_stage_rejects_unknown_operations_and_server_owned_parameters(
    client, headers, project_id, worker, payload, code
):
    run_id, _ = _host(client, headers, project_id, worker, "wf.run", "host")
    response = _act(client, headers, project_id, run_id, payload)
    assert response.status_code == 422, response.text
    assert response.json()["error"]["code"] == code


def test_stage_is_not_offered_while_the_run_is_active(client, headers, project_id, worker):
    run_id, _ = _host(client, headers, project_id, worker, "wf.run", "host", state="RUNNING")
    assert "stage" not in _get(client, headers, project_id, run_id)["allowed_actions"]
    response = _act(client, headers, project_id, run_id, {"operation_id": "wf.status"})
    assert response.status_code == 409


def test_scroll_tiles_is_a_stage_of_the_plan_run(client, headers, project_id, worker):
    run_id, output = _host(client, headers, project_id, worker, "wf.scroll_plan", "plan")
    response = _act(client, headers, project_id, run_id, {"operation_id": "wf.scroll_tiles", "parameters": {"jobs": 2}})
    assert response.status_code == 202, response.text
    argv = claim(client, worker)["argv"]
    assert argv[argv.index("tiles") + 1] == str(output)
    assert argv[argv.index("--jobs") + 1] == "2"
    rejected = _act(
        client,
        headers,
        project_id,
        run_id,
        {"operation_id": "wf.scroll_tiles", "parameters": {"executable": ["sh", "-c"]}},
    )
    assert rejected.status_code in {409, 422}


def _merge_plan(client, headers, project_id, reference, parameters=None):
    return client.post(
        f"/v1/projects/{project_id}/plans",
        headers=headers,
        json={"recipe_id": "scroll.merge", "parameters": parameters or {}, "input_revisions": {"plan": reference}},
    )


def test_run_reference_resolves_a_completed_producer_server_side(client, headers, project_id, worker):
    run_id, output = _host(client, headers, project_id, worker, "wf.scroll_plan", "plan")
    response = _merge_plan(client, headers, project_id, f"run:{run_id}")
    assert response.status_code == 201, response.text
    plan = response.json()
    assert plan["state"] == "READY", plan["preflight"]
    argv = plan["preview"]["argv"]
    assert argv[argv.index("merge") + 1] == str(output)
    created = client.post(
        f"/v1/projects/{project_id}/runs",
        headers=headers,
        json={
            "name": "merge",
            "recipe_id": "scroll.merge",
            "parameters": {},
            "input_revisions": {"plan": f"run:{run_id}"},
            "plan_id": plan["id"],
        },
    )
    assert created.status_code == 202, created.text
    # The producer cannot be rerun under a queued consumer.
    rerun = _act(client, headers, project_id, run_id, {"operation_id": "wf.scroll_tiles"})
    assert rerun.status_code == 409
    assert rerun.json()["error"]["code"] == "RUN_REFERENCE_IN_USE"


@pytest.mark.parametrize("case", ["wrong-kind", "active", "missing", "escape", "path", "cli-config"])
def test_run_reference_rejects_unsafe_or_unavailable_sources(client, headers, project_id, worker, case):
    if case == "wrong-kind":
        run_id, _ = _host(client, headers, project_id, worker, "wf.run", "coarse")
        response = _merge_plan(client, headers, project_id, f"run:{run_id}")
        assert response.status_code == 422 and response.json()["error"]["code"] == "RUN_REFERENCE_KIND"
    elif case == "active":
        run_id, _ = _host(client, headers, project_id, worker, "wf.scroll_plan", "plan", state="RUNNING")
        response = _merge_plan(client, headers, project_id, f"run:{run_id}")
        assert response.status_code == 409
    elif case == "missing":
        response = _merge_plan(client, headers, project_id, "run:does-not-exist")
        assert response.status_code == 404
    elif case == "escape":
        run_id, _ = _host(client, headers, project_id, worker, "wf.scroll_plan", "plan")
        response = _merge_plan(client, headers, project_id, f"run:{run_id}/../../..")
        assert response.status_code in {409, 422}
    elif case == "path":
        response = client.post(
            f"/v1/projects/{project_id}/plans",
            headers=headers,
            json={"recipe_id": "scroll.merge", "parameters": {"plan": "/etc"}},
        )
        assert response.status_code == 422
    else:
        run_id, _ = _host(client, headers, project_id, worker, "wf.scroll_plan", "plan")
        response = _merge_plan(client, headers, project_id, f"run:{run_id}", {"_cli_config": "/etc/passwd"})
        assert response.status_code == 422 and response.json()["error"]["code"] == "PARAMETER_NOT_ALLOWED"


def test_run_reference_is_refused_where_the_recipe_has_no_reference(client, headers, project_id, worker):
    run_id, _ = _host(client, headers, project_id, worker, "wf.run", "host")
    response = client.post(
        f"/v1/projects/{project_id}/plans",
        headers=headers,
        json={"recipe_id": "ct.inspect", "input_revisions": {"source": f"run:{run_id}"}},
    )
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "RUN_REFERENCE_UNSUPPORTED"


def test_site_reads_the_directory_that_holds_one_render(client, headers, project_id, worker):
    run_id, output = _host(client, headers, project_id, worker, "wf.scroll_render_ct", "render")
    response = client.post(
        f"/v1/projects/{project_id}/plans",
        headers=headers,
        json={"recipe_id": "scroll.site", "input_revisions": {"renders": f"run:{run_id}"}},
    )
    assert response.status_code == 201, response.text
    argv = response.json()["preview"]["argv"]
    assert argv[argv.index("site") + 1] == str(output.parent)


def test_field_advice_is_a_read_only_stage_whose_source_studio_supplies(client, headers, project_id, worker):
    run_id, output = _host(client, headers, project_id, worker, "wf.run", "advised")
    assert "wf.field_advice" in _get(client, headers, project_id, run_id)["stage_operations"]
    refused = _act(
        client, headers, project_id, run_id, {"operation_id": "wf.field_advice", "parameters": {"source": "/etc"}}
    )
    assert refused.status_code == 422 and refused.json()["error"]["code"] == "STAGE_PARAMETER_NOT_ALLOWED"
    response = _act(client, headers, project_id, run_id, {"operation_id": "wf.field_advice"})
    assert response.status_code == 202, response.text
    argv = claim(client, worker)["argv"]
    assert argv[argv.index("field-advice") + 1] == str(output) and "/etc" not in argv


def _converge_plan(client, headers, project_id, reference, parameters=None):
    return client.post(
        f"/v1/projects/{project_id}/plans",
        headers=headers,
        json={
            "recipe_id": "field.converge",
            "parameters": {"max_sweeps": 4, **(parameters or {})},
            "input_revisions": {"source": reference},
        },
    )


def test_field_converge_writes_a_fresh_generation_from_a_completed_run(client, headers, project_id, worker):
    run_id, output = _host(client, headers, project_id, worker, "wf.run", "prepared")
    response = _converge_plan(client, headers, project_id, f"run:{run_id}")
    assert response.status_code == 201, response.text
    argv = response.json()["preview"]["argv"]
    assert argv[argv.index("field-converge") + 1] == str(output)
    assert "--output" in argv and argv[argv.index("--output") + 1] != str(output)
    # --resume would continue the referenced run's workspace in place.
    refused = _converge_plan(client, headers, project_id, f"run:{run_id}", {"resume": True})
    assert refused.status_code == 422 and refused.json()["error"]["code"] == "PARAMETER_NOT_ALLOWED"


def test_counted_density_manifest_feeds_later_runs_as_a_file_reference(client, headers, project_id, worker):
    run_id, output = _host(client, headers, project_id, worker, "wf.scroll_counted_density", "counted")
    (output / "counted.lasagna.json").write_text("{}")
    with SessionLocal() as db:
        from studio_api.services.stages import resolve_run_reference

        resolved = resolve_run_reference(
            db, project_id, f"run:{run_id}/counted.lasagna.json", ("wf.scroll_counted_density",)
        )
        assert resolved["path"] == str(output / "counted.lasagna.json")
        with pytest.raises(Exception):
            resolve_run_reference(db, project_id, f"run:{run_id}/missing.json", ("wf.scroll_counted_density",))
        with pytest.raises(Exception):
            resolve_run_reference(db, project_id, f"run:{run_id}/counted.lasagna.json", ("wf.run",))


@pytest.mark.parametrize(
    "stage,saved,blocked",
    [
        ("wf.flatten", {"surface_output": "native"}, False),
        ("wf.flatten", {"surface_output": "atlas", "flattening_method": "default"}, False),
        ("wf.assemble", {"surface_output": "native", "flattening_method": "slim"}, True),
        ("wf.render", {"surface_output": "native", "flattening_method": "slim"}, True),
    ],
)
def test_stage_rechecks_saved_flattening_route_at_claim(
    client, headers, project_id, worker, monkeypatch, stage, saved, blocked
):
    from studio_api.services import capabilities

    run_id, output = _host(client, headers, project_id, worker, "wf.run", "surface-stage")
    (output / "RUN.json").write_text(json.dumps({"config": saved, "status": "COMPLETE"}))
    monkeypatch.setattr(capabilities, "cuda_slim_sha256", lambda: None)
    response = _act(client, headers, project_id, run_id, {"operation_id": stage})
    assert response.status_code == 202, response.text
    assignment = claim(client, worker)
    assert (assignment is None) == blocked
    if blocked:
        assert _get(client, headers, project_id, run_id)["state"] == "BLOCKED"
    else:
        assert "STUDIO_CUDA_SLIM_SHA256" not in assignment["env"]
