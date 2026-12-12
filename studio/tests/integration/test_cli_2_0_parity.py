"""CLI 2.0.0 (b470128) features through Studio: prior run references, field-solver
preflight, stage and resume flags, and the chained flattening directory."""

from __future__ import annotations

import json

import pytest
from studio_api.db import SessionLocal
from studio_api.models import Run
from test_cli_stages import _get, _host
from test_run_lifecycle import claim

RECIPE = "ct.run.ct-only.classical.native"
CT = {"scroll": "PHerc0490A", "scan": "20250521151210", "ct_mode": "stream", "until": "field"}


def _plan(client, headers, project_id, parameters=None, inputs=None, recipe=RECIPE):
    return client.post(
        f"/v1/projects/{project_id}/plans",
        headers=headers,
        json={"recipe_id": recipe, "parameters": {**CT, **(parameters or {})}, "input_revisions": inputs or {}},
    )


def _codes(plan: dict) -> set[str]:
    return {issue["code"] for issue in plan["preflight"]["errors"]}


def _prior(client, headers, project_id, worker, *, field=True):
    run_id, output = _host(client, headers, project_id, worker, "wf.run", "coarse")
    if field:
        (output / "FIELD.json").write_text(json.dumps({"geometry": {}}))
    return run_id, output


def test_plain_plan_is_ready(client, headers, project_id):
    response = _plan(client, headers, project_id)
    assert response.status_code == 201, response.text
    assert response.json()["state"] == "READY", response.json()["preflight"]


def test_field_prior_is_a_run_reference(client, headers, project_id, worker):
    run_id, output = _prior(client, headers, project_id, worker)
    response = _plan(
        client,
        headers,
        project_id,
        {"field_orientation": "prior-gradient"},
        {"field_prior": f"run:{run_id}"},
    )
    assert response.status_code == 201, response.text
    plan = response.json()
    assert plan["state"] == "READY", plan["preflight"]
    argv = plan["preview"]["argv"]
    assert argv[argv.index("--field-prior") + 1] == str(output)
    assert argv[argv.index("--field-orientation") + 1] == "prior-gradient"
    recipe = client.get(f"/v1/recipes/{RECIPE}", headers=headers).json()
    assert recipe["run_references"]["field_prior"] == ["wf.run"]


def test_field_prior_refuses_a_raw_path_and_a_run_without_a_field(client, headers, project_id, worker):
    raw = _plan(client, headers, project_id, {"field_prior": "/etc"})
    assert raw.status_code == 422 and raw.json()["error"]["code"] == "SERVER_OWNED_PATH"
    run_id, _ = _prior(client, headers, project_id, worker, field=False)
    response = _plan(client, headers, project_id, inputs={"field_prior": f"run:{run_id}"})
    assert response.status_code == 422 and response.json()["error"]["code"] == "FIELD_PRIOR_INCOMPLETE"


@pytest.mark.parametrize(
    "parameters,code",
    [
        ({"field_orientation": "prior-gradient"}, "FIELD_PRIOR_REQUIRED"),
        ({"field_colours": 8}, "FIELD_COLOURS_NEEDS_COARSE"),
        ({"field_coarse_factor": 8, "field_local_workers": 2}, "FIELD_LOCAL_NEEDS_COLOURS"),
        ({"field_coarse_factor": 8, "field_colours": 8, "field_local_workers": 65}, "FIELD_LOCAL_WORKERS"),
        ({"field_coarse_factor": 8, "field_colours": 8, "field_local_devices": "gpu0"}, "FIELD_LOCAL_DEVICES"),
        ({"field_coarse_factor": 8, "field_colours": 8, "field_local_devices": "cuda:0"}, "ACCELERATOR_UNAVAILABLE"),
        ({"field_coarse_factor": 8, "field_colours": 8, "field_memory": "disk"}, "FIELD_COLOURS_NEEDS_RAM"),
        ({"field_coarse_factor": 1}, "FIELD_COARSE_FACTOR"),
        ({"field_orientation_max_disagreement": 0.5}, "FIELD_ORIENTATION_CHECK"),
        ({"field_scope": "supported"}, "FIELD_PRIOR_REQUIRED"),
        ({"disk_estimate_fraction": 0.0}, "DISK_ESTIMATE_FRACTION"),
    ],
)
def test_preflight_refuses_what_the_cli_config_refuses(client, headers, project_id, parameters, code):
    response = _plan(client, headers, project_id, parameters)
    assert response.status_code == 201, response.text
    plan = response.json()
    assert plan["state"] != "READY"
    assert code in _codes(plan), plan["preflight"]


def test_scope_supported_with_schwarz_is_refused(client, headers, project_id, worker):
    run_id, _ = _prior(client, headers, project_id, worker)
    response = _plan(
        client,
        headers,
        project_id,
        {"field_scope": "supported", "field_coarse_factor": 8},
        {"field_prior": f"run:{run_id}"},
    )
    assert "FIELD_SCOPE_WITH_COARSE" in _codes(response.json())


def test_colour_batches_on_cpu_are_ready(client, headers, project_id):
    response = _plan(
        client,
        headers,
        project_id,
        {"field_coarse_factor": 8, "field_colours": 8, "field_local_workers": 2, "field_local_devices": "cpu,cpu"},
    )
    plan = response.json()
    assert plan["state"] == "READY", plan["preflight"]
    argv = plan["preview"]["argv"]
    assert argv[argv.index("--field-colours") + 1] == "8"
    assert argv[argv.index("--field-local-devices") + 1] == "cpu,cpu"


def test_recipe_schema_has_no_argparse_sentinel_and_integer_choices(client, headers):
    properties = client.get(f"/v1/recipes/{RECIPE}", headers=headers).json()["parameters"]["properties"]
    assert all(schema.get("default") != "==SUPPRESS==" for schema in properties.values())
    assert properties["field_colours"]["type"] == "integer" and properties["field_colours"]["enum"] == [0, 8]


def test_run_detail_lists_stage_and_resume_flags(client, headers, project_id, worker):
    run_id, _ = _host(client, headers, project_id, worker, "wf.run", "host")
    detail = _get(client, headers, project_id, run_id)
    assert detail["stage_parameters"]["wf.mesh"] == {"offline": detail["stage_parameters"]["wf.mesh"]["offline"]}
    assert detail["stage_parameters"]["wf.status"] == {}
    plan_id, _ = _host(client, headers, project_id, worker, "wf.scroll_plan", "plan")
    tiles = _get(client, headers, project_id, plan_id)["stage_parameters"]["wf.scroll_tiles"]
    assert set(tiles) == {"gpus", "ids", "jobs"}


def _resume(client, headers, project_id, run_id, payload):
    revision = _get(client, headers, project_id, run_id)["revision"]
    return client.post(
        f"/v1/projects/{project_id}/runs/{run_id}/actions",
        headers=headers,
        json={"action": "resume", "expected_revision": revision, "payload": payload},
    )


def _stopped_run(client, headers, project_id, worker):
    run_id, _ = _host(client, headers, project_id, worker, "wf.run", "stopped", state="STOPPED")
    with SessionLocal() as db:
        saved = db.get(Run, run_id)
        saved.frozen_request = {**saved.frozen_request, "until": "render", "extra_surface_seconds": 5}
        db.commit()
    return run_id


def test_resume_can_change_its_own_flags(client, headers, project_id, worker, cuda_slim_science):
    run_id = _stopped_run(client, headers, project_id, worker)
    detail = _get(client, headers, project_id, run_id)
    assert set(detail["resume_parameters"]) == {"device", "extra_surface_seconds", "offline", "set"}
    response = _resume(
        client, headers, project_id, run_id, {"parameters": {"extra_surface_seconds": 30, "offline": False}}
    )
    assert response.status_code == 202, response.text
    argv = claim(client, worker)["argv"]
    assert "resume" in argv
    assert argv[argv.index("--extra-surface-seconds") + 1] == "30"
    assert "--no-offline" in argv


@pytest.mark.parametrize(
    "parameters,code",
    [
        ({"field_sweeps": 9}, "RESUME_PARAMETER_NOT_ALLOWED"),
        ({"run": "/etc"}, "RESUME_PARAMETER_NOT_ALLOWED"),
        ({"extra_surface_seconds": -1}, "INVALID_RESUME"),
        ({"offline": "no"}, "INVALID_RESUME"),
    ],
)
def test_resume_refuses_other_flags_and_bad_values(client, headers, project_id, worker, parameters, code):
    run_id = _stopped_run(client, headers, project_id, worker)
    response = _resume(client, headers, project_id, run_id, {"parameters": parameters})
    assert response.status_code == 422, response.text
    assert response.json()["error"]["code"] == code


def _mesh_plan(client, headers, project_id, recipe="prepared.mesh", parameters=None, inputs=None):
    return client.post(
        f"/v1/projects/{project_id}/plans",
        headers=headers,
        json={"recipe_id": recipe, "parameters": parameters or {}, "input_revisions": inputs or {}},
    )


def test_then_flatten_is_a_checkbox_and_studio_assigns_the_directory(
    client, headers, project_id, worker, cuda_slim_science
):
    schema = client.get("/v1/recipes/prepared.mesh", headers=headers).json()["parameters"]["properties"]
    assert schema["then_flatten"]["type"] == "boolean"
    response = _mesh_plan(client, headers, project_id, parameters={"then_flatten": True})
    assert response.status_code == 201, response.text
    plan = response.json()
    argv = plan["preview"]["argv"]
    output = argv[argv.index("--output") + 1]
    assert argv[argv.index("--then-flatten") + 1] == output + "-flatten"
    created = client.post(
        f"/v1/projects/{project_id}/runs",
        headers=headers,
        json={
            "name": "chain",
            "recipe_id": "prepared.mesh",
            "parameters": {"then_flatten": True},
            "input_revisions": {},
            "plan_id": plan["id"],
        },
    )
    assert created.status_code == 202, created.text
    assignment = claim(client, worker)
    argv = assignment["argv"]
    assert argv[argv.index("--then-flatten") + 1] == assignment["output_path"] + "-flatten"


@pytest.mark.parametrize(
    "recipe,parameters,code",
    [
        ("prepared.mesh", {"then_flatten": "/tmp/elsewhere"}, "INVALID_PARAMETER"),
        ("prepared.mesh", {"then_flatten": True, "flatten_cli_config": "/etc/passwd"}, "SERVER_OWNED_PATH"),
        ("prepared.render", {"then_flatten": True}, "THEN_FLATTEN_UNSUPPORTED"),
        ("prepared.mesh", {"then_flatten": True, "parallel_levels": 2}, "THEN_FLATTEN_UNSUPPORTED"),
    ],
)
def test_then_flatten_refuses_paths_and_unsupported_actions(client, headers, project_id, recipe, parameters, code):
    response = _mesh_plan(client, headers, project_id, recipe, parameters)
    assert response.status_code == 422, response.text
    assert response.json()["error"]["code"] == code


def test_disk_estimate_fraction_reaches_argv(client, headers, project_id):
    plan = _plan(client, headers, project_id, {"disk_estimate_fraction": 0.35}).json()
    assert plan["state"] == "READY", plan["preflight"]
    argv = plan["preview"]["argv"]
    assert argv[argv.index("--disk-estimate-fraction") + 1] == "0.34999999999999998"


def _moveable_run(client, headers, project_id, worker, stages=("prepare", "fibres"), **frozen):
    run_id, output = _host(client, headers, project_id, worker, "wf.run", "move", state="STOPPED")
    (output / "RUN.json").write_text(json.dumps({"stages": {stage: {} for stage in stages}}))
    with SessionLocal() as db:
        saved = db.get(Run, run_id)
        saved.frozen_request = {**saved.frozen_request, "until": "render", "device": "cpu", **frozen}
        db.commit()
    return run_id, output


def test_resume_can_move_a_run_to_another_device_before_its_field(
    client, headers, project_id, worker, cuda_slim_science
):
    run_id, _ = _moveable_run(client, headers, project_id, worker, device="cuda:0")
    response = _resume(client, headers, project_id, run_id, {"parameters": {"device": "cpu"}})
    assert response.status_code == 202, response.text
    argv = claim(client, worker)["argv"]
    assert argv[argv.index("--device") + 1] == "cpu"


@pytest.mark.parametrize(
    "stages,frozen,device,status,code",
    [
        (("prepare",), {}, "cuda:0", 409, "RESUME_DEVICE_TOO_EARLY"),
        (("prepare", "fibres", "field"), {}, "cuda:0", 409, "RESUME_DEVICE_AFTER_FIELD"),
        (("prepare", "fibres"), {"bounded_preparation": True}, "cuda:0", 409, "RESUME_DEVICE_UNSUPPORTED"),
        (("prepare", "fibres"), {}, "cuda:0", 409, "ACCELERATOR_UNAVAILABLE"),
        (("prepare", "fibres"), {}, "gpu0", 422, "INVALID_RESUME"),
    ],
)
def test_resume_device_refuses_what_the_cli_refuses(
    client, headers, project_id, worker, stages, frozen, device, status, code
):
    run_id, _ = _moveable_run(client, headers, project_id, worker, stages, **frozen)
    response = _resume(client, headers, project_id, run_id, {"parameters": {"device": device}})
    assert response.status_code == status, response.text
    assert response.json()["error"]["code"] == code


def test_prepared_ranges_writes_one_file_in_its_output_directory(client, headers, project_id):
    plan = _mesh_plan(client, headers, project_id, "prepared.ranges", {"ranges_workers": 4})
    assert plan.status_code == 201, plan.text
    argv = plan.json()["preview"]["argv"]
    assert plan.json()["state"] == "READY", plan.json()["preflight"]
    assert argv[1:3] == ["prepared", "ranges"]
    assert argv[argv.index("--output") + 1].endswith("/ranges.json")
    assert argv[argv.index("--ranges-workers") + 1] == "4"


def test_tile_ranges_is_a_reference_to_a_ranges_run(client, headers, project_id, worker):
    run_id, output = _host(client, headers, project_id, worker, "wf.prepared_ranges", "ranges")
    (output / "ranges.json").write_text("{}")
    response = _mesh_plan(client, headers, project_id, inputs={"tile_ranges": f"run:{run_id}"})
    assert response.status_code == 201, response.text
    argv = response.json()["preview"]["argv"]
    assert argv[argv.index("--tile-ranges") + 1] == str(output / "ranges.json")
    other, _ = _host(client, headers, project_id, worker, "wf.run", "notranges")
    wrong = _mesh_plan(client, headers, project_id, inputs={"tile_ranges": f"run:{other}"})
    assert wrong.status_code == 422 and wrong.json()["error"]["code"] == "RUN_REFERENCE_KIND"
    raw = _mesh_plan(client, headers, project_id, parameters={"tile_ranges": "/etc/passwd"})
    assert raw.status_code == 422 and raw.json()["error"]["code"] == "SERVER_OWNED_PATH"


@pytest.mark.parametrize(
    "recipe,parameters,code",
    [
        ("prepared.ranges", {"parallel_levels": 2}, "RANGES_FLAG"),
        ("prepared.ranges", {"ranges_workers": 0}, "RANGES_WORKERS"),
        ("prepared.mesh", {"ranges_workers": 2}, "RANGES_WORKERS"),
    ],
)
def test_surface_actions_refuse_flags_of_another_action(client, headers, project_id, recipe, parameters, code):
    response = _mesh_plan(client, headers, project_id, recipe, parameters)
    assert response.status_code == 201, response.text
    assert code in _codes(response.json()), response.json()["preflight"]
