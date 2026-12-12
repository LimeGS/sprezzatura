"""CLI 2.0.1/2.0.2 (f031ffc) surface through Studio: export-spiral-crossings, resume --set,
export-sheets --resume --extra-surface-seconds and the new run flags."""

from __future__ import annotations

import pytest
from studio_api.db import SessionLocal
from studio_api.models import Run
from test_cli_2_0_parity import _plan, _resume, _stopped_run
from test_cli_stages import _get, _host
from test_run_lifecycle import claim

SPIRAL = "export.spiral_crossings"


def _spiral_plan(client, headers, project_id, parameters=None, inputs=None):
    return client.post(
        f"/v1/projects/{project_id}/plans",
        headers=headers,
        json={
            "recipe_id": SPIRAL,
            "parameters": {"fit_voxel_um": 9.6, **(parameters or {})},
            "input_revisions": inputs or {},
        },
    )


def test_spiral_crossings_reads_a_field_run_and_writes_a_named_store(client, headers, project_id, worker):
    run_id, output = _host(client, headers, project_id, worker, "wf.run", "field")
    (output / "FIELD.json").write_text("{}")
    response = _spiral_plan(client, headers, project_id, {"w_range": [-1.5, -0.5, 2, 3]}, {"run": f"run:{run_id}"})
    assert response.status_code == 201, response.text
    plan = response.json()
    assert plan["state"] == "READY", plan["preflight"]
    argv = plan["preview"]["argv"]
    assert argv[argv.index("export-spiral-crossings") - 1 :][1] == "export-spiral-crossings"
    assert argv[argv.index("--run") + 1] == str(output)
    assert float(argv[argv.index("--fit-voxel-um") + 1]) == 9.6
    # One --w-range per band.
    bands = [argv[index + 1 : index + 3] for index, item in enumerate(argv) if item == "--w-range"]
    assert bands == [["-1.5", "-0.5"], ["2", "3"]]
    # The CLI refuses an existing --output: Studio passes a named store inside the run directory.
    assert argv[argv.index("--output") + 1].endswith("/crossings")
    recipe = client.get(f"/v1/recipes/{SPIRAL}", headers=headers).json()
    assert recipe["run_references"]["run"] == ["wf.run"]


@pytest.mark.parametrize(
    "parameters,code",
    [
        ({}, "FIELD_SOURCE_REQUIRED"),
        ({"field_config": "x", "w_range": [1, 0]}, "W_RANGE_ORDER"),
        ({"field_config": "x", "min_crossings": 1}, "MIN_CROSSINGS"),
        ({"field_config": "x", "w_range": [0, 1, 2]}, "INVALID_TYPE"),
    ],
)
def test_spiral_crossings_preflight_refuses_what_the_cli_refuses(client, headers, project_id, parameters, code):
    response = _spiral_plan(client, headers, project_id, parameters)
    if response.status_code == 422:
        assert response.json()["error"]["code"] in {code, "SERVER_OWNED_PATH"}, response.text
        return
    assert response.status_code == 201, response.text
    plan = response.json()
    assert plan["state"] != "READY"
    assert code in {issue["code"] for issue in plan["preflight"]["errors"]}, plan["preflight"]


def test_resume_set_passes_one_flag_per_setting(client, headers, project_id, worker, cuda_slim_science):
    run_id = _stopped_run(client, headers, project_id, worker)
    detail = _get(client, headers, project_id, run_id)
    assert detail["resume_parameters"]["set"]["type"] == "array"
    response = _resume(
        client, headers, project_id, run_id, {"parameters": {"set": ["field_memory=disk", "import_workers=4"]}}
    )
    assert response.status_code == 202, response.text
    argv = claim(client, worker)["argv"]
    settings = [argv[index + 1] for index, item in enumerate(argv) if item == "--set"]
    assert settings == ["field_memory=disk", "import_workers=4"]


@pytest.mark.parametrize("value", [["memory"], ["=4"], "memory=ram"])
def test_resume_set_refuses_what_is_not_key_value(client, headers, project_id, worker, value):
    run_id = _stopped_run(client, headers, project_id, worker)
    response = _resume(client, headers, project_id, run_id, {"parameters": {"set": value}})
    assert response.status_code == 422, response.text
    assert response.json()["error"]["code"] == "INVALID_RESUME"


def test_export_sheets_resume_can_add_surface_seconds(client, headers, project_id, worker, cuda_slim_science):
    run_id, output = _host(client, headers, project_id, worker, "wf.export_sheets", "sheets", state="STOPPED")
    with SessionLocal() as db:
        saved = db.get(Run, run_id)
        saved.frozen_request = {"source": "/data/field", "output": str(output), "level": 0}
        db.commit()
    detail = _get(client, headers, project_id, run_id)
    assert set(detail["resume_parameters"]) == {"extra_surface_seconds"}
    refused = _resume(client, headers, project_id, run_id, {"parameters": {"device": "cpu"}})
    assert refused.status_code == 422 and refused.json()["error"]["code"] == "RESUME_PARAMETER_NOT_ALLOWED"
    response = _resume(client, headers, project_id, run_id, {"parameters": {"extra_surface_seconds": 3600}})
    assert response.status_code == 202, response.text
    argv = claim(client, worker)["argv"]
    assert "export-sheets" in argv and "--resume" in argv
    assert argv[argv.index("--extra-surface-seconds") + 1] == "3600"


def test_run_offers_observation_disk_and_flattening_scope(client, headers, project_id):
    properties = client.get("/v1/recipes/ct.run.ct-only.classical.native", headers=headers).json()["parameters"][
        "properties"
    ]
    assert properties["field_observation_disk"]["enum"] == ["auto", "off"]
    assert properties["flattening_scope"]["enum"] == ["charts", "sheet"]
    response = _plan(client, headers, project_id, {"field_observation_disk": "off", "flattening_scope": "sheet"})
    assert response.status_code == 201, response.text
    argv = response.json()["preview"]["argv"]
    assert argv[argv.index("--field-observation-disk") + 1] == "off"
    assert argv[argv.index("--flattening-scope") + 1] == "sheet"


@pytest.mark.parametrize(
    "parameters",
    [
        {"flattening_scope": "sheet", "flattening_method": "default"},
        {"flattening_scope": "sheet", "surface_output": "atlas"},
    ],
)
def test_sheet_scope_needs_native_slim(client, headers, project_id, parameters):
    response = _plan(client, headers, project_id, parameters)
    assert response.status_code == 201, response.text
    plan = response.json()
    assert plan["state"] != "READY"
    assert "FLATTENING_SCOPE_NEEDS_NATIVE_SLIM" in {issue["code"] for issue in plan["preflight"]["errors"]}


def _field_run(client, headers, project_id, worker, name="field"):
    run_id, output = _host(client, headers, project_id, worker, "wf.run", name)
    (output / "FIELD.json").write_text("{}")
    return run_id, output


def _recipe_plan(client, headers, project_id, recipe_id, parameters, inputs):
    return client.post(
        f"/v1/projects/{project_id}/plans",
        headers=headers,
        json={"recipe_id": recipe_id, "parameters": parameters, "input_revisions": inputs},
    )


def test_export_sheets_reads_a_studio_field_run(client, headers, project_id, worker, cuda_slim_science):
    run_id, output = _field_run(client, headers, project_id, worker)
    recipe = client.get("/v1/recipes/export.sheets.run", headers=headers).json()
    assert recipe["run_references"]["run"] == ["wf.run"]
    assert {"run", "output", "levels"} <= set(recipe["parameters"]["required"])
    response = _recipe_plan(
        client, headers, project_id, "export.sheets.run", {"levels": [-66.0, -65.0]}, {"run": f"run:{run_id}"}
    )
    assert response.status_code == 201, response.text
    plan = response.json()
    assert plan["state"] == "READY", plan["preflight"]
    argv = plan["preview"]["argv"]
    assert "export-sheets" in argv
    assert argv[argv.index("--run") + 1] == str(output)
    assert "--source" not in argv and "--level" not in argv
    assert argv[argv.index("--output") + 1] != str(output)


@pytest.mark.parametrize(
    "parameters,code",
    [
        ({}, "EXPORT_RUN_LEVELS"),
        ({"levels": [1.0], "level": 0}, "EXPORT_RUN_FIXED"),
        ({"levels": [1.0], "flattening_method": "patches"}, "EXPORT_RUN_METHOD"),
    ],
)
def test_export_sheets_run_preflight_refuses_what_the_cli_refuses(
    client, headers, project_id, worker, parameters, code
):
    run_id, _ = _field_run(client, headers, project_id, worker)
    response = _recipe_plan(client, headers, project_id, "export.sheets.run", parameters, {"run": f"run:{run_id}"})
    assert response.status_code == 201, response.text
    plan = response.json()
    assert plan["state"] != "READY"
    assert code in {issue["code"] for issue in plan["preflight"]["errors"]}, plan["preflight"]


def test_tifxyz_reads_a_studio_field_run(client, headers, project_id, worker):
    run_id, output = _field_run(client, headers, project_id, worker)
    recipe = client.get("/v1/recipes/tifxyz.direct", headers=headers).json()
    assert recipe["run_references"]["field_run"] == ["wf.run"]
    response = _recipe_plan(client, headers, project_id, "tifxyz.direct", {}, {"field_run": f"run:{run_id}"})
    assert response.status_code == 201, response.text
    argv = response.json()["preview"]["argv"]
    assert str(output) in argv[argv.index("tifxyz") + 1 :]


@pytest.mark.parametrize("recipe_id,name", [("export.sheets.run", "run"), ("tifxyz.direct", "field_run")])
def test_field_run_reference_needs_a_completed_field(client, headers, project_id, worker, recipe_id, name):
    run_id, _ = _host(client, headers, project_id, worker, "wf.run", "nofield")
    parameters = {"levels": [1.0]} if name == "run" else {}
    response = _recipe_plan(client, headers, project_id, recipe_id, parameters, {name: f"run:{run_id}"})
    assert response.status_code == 422, response.text
    assert response.json()["error"]["code"] == "FIELD_RUN_INCOMPLETE"
