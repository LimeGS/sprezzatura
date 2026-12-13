"""Run explicitly against the integrated contract via make test-candidate-api."""

import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest
from studio_adapters.base import Capabilities
from studio_adapters.generic import validate_parameters
from studio_adapters.registry import registry
from studio_api.db import SessionLocal
from studio_api.models import Membership
from studio_api.settings import settings
from studio_contracts.digests import file_sha256
from studio_contracts.snapshot import load_contract
from studio_worker.launcher import containerize, validate_cli_argv
from test_cli_stages import _host
from test_mcp import call
from test_resources_flow import npy_bytes, process_imports, upload_bytes
from test_run_lifecycle import claim

CAPABILITIES = Capabilities("python", "winding-field", False)


def _required_value(name, spec, work):
    if spec["choices"]:
        return spec["choices"][0]
    if name.endswith("_sha256"):
        return "a" * 64
    if name == "output":
        return str(work / "cli-output")
    return {
        "path": str(work / name),
        "string": name,
        "list": ["first", "second"],
        "int": 1,
        "float": 1.5,
        "float_list": [1.0, 2.0],
        "int_list": [1, 2],
    }[spec["value_kind"]]


@pytest.mark.parametrize("operation_id", sorted(load_contract().operations))
def test_candidate_adapter_reaches_the_correct_image_entrypoint(operation_id, tmp_path):
    """Exercise the adapter/worker boundary for every installed parser without starting Docker."""
    adapter = registry().get(operation_id)
    contract = load_contract().operation(operation_id)
    values = {
        name: _required_value(name, spec, tmp_path) for name, spec in contract["parameters"].items() if spec["required"]
    }
    assert validate_parameters(adapter, values).ok
    command = adapter.compile(values, "candidate")
    image = "wf-cli@sha256:" + "a" * 64
    env = {"STUDIO_WORKER_CONTAINER_IMAGE": image, "STUDIO_ENV": "production", "STUDIO_OPERATION_ID": operation_id}
    docker = containerize(command.argv, env, tmp_path, output_path=command.output_path)
    assert docker[:4] == ["docker", "run", "--rm", "--init"]
    assert f"studio.operation={operation_id}" in docker
    assert f"{tmp_path}:{tmp_path}" in docker
    tail = validate_cli_argv(command.argv)
    if contract["execution"] == "module":
        module = contract["module"]
        assert command.argv == ["python", "-m", module, *tail]
        assert docker[docker.index("--entrypoint") :] == [
            "--entrypoint",
            "/opt/winding-field/bin/python",
            image,
            "-I",
            "-m",
            module,
            *tail,
        ]
        # Confirm that the wheel exposes this module as an executable parser.
        result = subprocess.run(
            [os.environ["WINDING_FIELD_CLI_PYTHON"], "-I", "-m", module, "--help"],
            cwd=tmp_path,
            check=True,
            capture_output=True,
        )
        assert b"--output" in result.stdout
    else:
        assert command.argv == ["winding-field", *tail]
        assert contract["invocation"] and tail[: len(contract["invocation"])] == contract["invocation"]
        assert "--entrypoint" not in docker
        assert docker[docker.index(image) + 1 :] == tail


def test_all_routes_and_schema(client, headers):
    data = client.get("/v1/operations", headers=headers).json()
    assert len(data["operations"]) == len(data["coverage"]) == 59
    assert all(row["implementation_status"] == "IMPLEMENTED" and row["endpoint"] for row in data["coverage"])
    recipes = client.get("/v1/recipes", headers=headers).json()["recipes"]
    for recipe in recipes:
        op = load_contract().operation(recipe["operation_id"])
        assert set(recipe["parameters"]["properties"]) == set(op["parameters"])
    turns = next(r for r in recipes if r["id"] == "spiral.extract")["parameters"]["properties"]["turns"]
    assert turns["items"] == {"type": "integer"} and turns["minItems"] == turns["maxItems"] == 2
    for adapter in registry().adapters():
        result = adapter.preflight({"not_a_cli_parameter": True}, CAPABILITIES)
        assert "UNKNOWN_PARAMETER" in [err.code for err in result.errors]


@pytest.mark.parametrize(
    ("operation", "request_args", "code"),
    [
        ("wf.calibrate_spiral", {}, "FIELD_REQUIRED"),
        ("wf.correct_field", {"config": "x"}, "CORRECTION_INPUT"),
        ("wf.extract_spiral", {"config": "x", "turns": [2, 1]}, "TURN_ORDER"),
        ("wf.extract_spiral", {"config": "x", "turns": [True, 1]}, "INVALID_TYPE"),
        ("wf.extract_spiral", {"config": "x", "turns": [1, 2, 3]}, "INVALID_TYPE"),
        ("wf.cut_range", {"range": "x", "z_samples": 1}, "CUT_LIMIT"),
        ("wf.run", {"prediction": "winding-surface", "lasagna_input": "x"}, "WINDING_LASAGNA_CONFLICT"),
        ("wf.plan", {"field_orientation": "tile-sync"}, "WINDING_REQUIRED"),
        ("wf.scroll_plan", {"surface_model": "lasagna"}, "LASAGNA_INPUT_REQUIRED"),
        ("wf.plan", {"fibre_long_lags_um": [2, 1]}, "LONG_PAIR_LAGS"),
        ("wf.run", {"fibre_long_lags_um": [1, 2], "field_pair_scope": "block"}, "LONG_PAIR_SCOPE"),
    ],
)
def test_invalid(operation, request_args, code):
    outcome = registry().get(operation).preflight(request_args, CAPABILITIES)
    assert code in [issue.code for issue in outcome.errors]


@pytest.mark.parametrize(
    ("recipe", "cmd", "parameters"),
    [
        ("spiral.extract", "extract-spiral", {"turns": [-2, 2], "umbilicus_point": [0, 0, 0, 1, 1, 1]}),
        ("spiral.calibrate", "calibrate-spiral", {"no_ct": True}),
        ("field.correct", "correct-field", {}),
        ("field.correct", "correct-field", {"patch_weight": 1.0}),
        ("range.cut", "cut-range", {"overlap_ticks": 0}),
    ],
)
def test_plans_and_dispatch(client, headers, project_id, worker, recipe, cmd, parameters, monkeypatch):
    if recipe == "range.cut":
        run_id, _ = _host(client, headers, project_id, worker, "wf.extract_range", "Range producer")
        revisions = {"range": f"run:{run_id}"}
    else:
        array = np.linspace(-2, 2, 4 * 5 * 6, dtype="<f4").reshape(4, 5, 6)
        upload = upload_bytes(client, headers, project_id, "field.npy", npy_bytes(array))
        job = client.post(
            f"/v1/projects/{project_id}/imports",
            headers=headers,
            json={"name": "Field", "kind_hint": "field_array", "mode": "upload", "upload_id": upload["id"]},
        )
        assert job.status_code == 202
        assert process_imports(settings()) >= 1
        (resource,) = client.get(f"/v1/projects/{project_id}/resources", headers=headers).json()["resources"]
        revisions = {"field_path": resource["latest_revision_id"]}
        if recipe == "field.correct":
            revisions["verified_patches" if "patch_weight" in parameters else "fibres_afv"] = resource[
                "latest_revision_id"
            ]
    body = {"recipe_id": recipe, "parameters": parameters, "input_revisions": revisions}
    args = {"path": {"project_id": project_id}, "body": body}
    plan = call(client, "create_plan", args)["structuredContent"]
    assert plan["status"] == 201, plan
    assert plan["body"]["state"] == "READY", plan["body"]["preflight"]
    run = client.post(
        f"/v1/projects/{project_id}/runs", headers=headers, json={**body, "plan_id": plan["body"]["id"], "name": recipe}
    )
    assert run.status_code == 202, run.text
    assignment = claim(client, worker)
    assert assignment["argv"][:2] == ["winding-field", cmd]
    if "patch_weight" in parameters:
        assert "--verified-patches" in assignment["argv"]
    if recipe == "spiral.extract":
        argv = assignment["argv"]
        assert argv[argv.index("--turns") + 1 : argv.index("--turns") + 3] == ["-2", "2"]
        assert argv.count("--umbilicus-point") == 2
    bad = client.post(
        f"/v1/projects/{project_id}/plans",
        headers=headers,
        json={**body, "parameters": {"output": "/tmp/user-supplied"}},
    )
    assert bad.status_code == 422
    if "field_path" in revisions:
        bad_revision = client.post(
            f"/v1/projects/{project_id}/plans",
            headers=headers,
            json={**body, "input_revisions": {**revisions, "output": revisions["field_path"]}},
        )
        assert bad_revision.status_code == 422
    monkeypatch.setattr(settings(), "dev_admin", False)
    with SessionLocal() as session:
        session.add(Membership(project_id=project_id, subject="reader", role="viewer"))
        session.commit()
    assert call(client, "create_plan", args, user="reader")["structuredContent"]["status"] == 403


@pytest.mark.parametrize("recipe", ["admin.doctor", "admin.models", "admin.tifxyz_build"])
def test_operator_cannot_schedule_admin(client, project_id, recipe, monkeypatch):
    monkeypatch.setattr(settings(), "dev_admin", False)
    with SessionLocal() as session:
        session.add(Membership(project_id=project_id, subject="limited", role="operator"))
        session.commit()
    args = {"path": {"project_id": project_id}, "body": {"recipe_id": recipe, "parameters": {}, "input_revisions": {}}}
    assert call(client, "create_plan", args, user="limited")["structuredContent"]["status"] == 403


@pytest.mark.parametrize(
    ("operation", "name", "receipt"),
    [
        (
            "wf.calibrate_spiral",
            "SPIRAL-CALIBRATION.json",
            dict(schema="winding-spiral-calibration-v1", settings={}, umbilicus={}, apply_estimates=False),
        ),
        (
            "wf.correct_field",
            "CORRECTION.json",
            dict(schema="winding-field-correction-v1", status="NO_GAIN", binding={}, score={}, sha256="f" * 64),
        ),
        (
            "wf.extract_spiral",
            "SPIRAL.json",
            dict(
                version="spiral-grid-v1",
                status="EMPTY",
                recipe_sha256="a" * 64,
                turns_requested=[0, 1],
                turns_written=0,
                per_turn=[],
            ),
        ),
        ("wf.cut_range", "PIECES.json", dict(schema="winding-range-pieces-v1", status="EMPTY", faces={}, pieces=[])),
    ],
)
def test_receipts(operation, name, receipt, tmp_path):
    adapter = registry().get(operation)
    file = tmp_path / name
    file.write_text(json.dumps(receipt))
    result = adapter.observe(tmp_path)
    assert result.publication_state == "PUBLISHED"
    assert result.numerical_state == "UNMEASURED"
    file.write_text("{}")
    assert adapter.observe(tmp_path).publication_state == "UNVERIFIED"


@pytest.mark.parametrize("action", ["clone", "retry"])
def test_admin_run_cannot_be_requeued_by_operator(client, headers, project_id, worker, monkeypatch, action):
    run_id, _ = _host(client, headers, project_id, worker, "wf.models", "admin download", state="FAILED")
    url = f"/v1/projects/{project_id}/runs/{run_id}"
    admin = client.get(url, headers=headers).json()
    assert action in admin["allowed_actions"]
    monkeypatch.setattr(settings(), "dev_admin", False)
    with SessionLocal() as session:
        session.add(Membership(project_id=project_id, subject="limited", role="operator"))
        session.commit()
    limited = {"X-Studio-User": "limited"}
    detail = client.get(url, headers=limited).json()
    result = client.post(
        f"{url}/actions", headers=limited, json={"action": action, "expected_revision": admin["revision"]}
    )
    assert result.status_code == 403, result.text
    assert result.json()["error"]["code"] == "ADMIN_REQUIRED"
    assert action not in detail["allowed_actions"]
    assert client.get(url, headers=limited).json()["revision"] == admin["revision"]


def test_admin_experiment_cannot_be_launched_by_operator(client, headers, project_id, monkeypatch):
    url = f"/v1/projects/{project_id}/experiments"
    body = {"name": "admin trial", "recipe_id": "admin.models", "sweep": {}}
    saved = client.post(url, headers=headers, json=body)
    assert saved.status_code == 201, saved.text
    monkeypatch.setattr(settings(), "dev_admin", False)
    with SessionLocal() as session:
        session.add(Membership(project_id=project_id, subject="limited", role="operator"))
        session.commit()
    limited = {"X-Studio-User": "limited"}
    item = f"{url}/{saved.json()['id']}"
    assert client.post(f"{item}/launch", headers=limited).status_code == 403
    assert client.get(item, headers=limited).json()["state"] == "FROZEN"
    assert client.post(url, headers=limited, json=body).status_code == 403


def test_installed_tifxyz_cpu_build_publishes_verified_pair(client, headers, project_id, worker):
    """Use the installed CLI for the build. Only the CLI loads its library for the ABI self-check."""
    project = f"/v1/projects/{project_id}"
    body = {
        "recipe_id": "admin.tifxyz_build",
        "parameters": {"backend": "cpu"},
        "input_revisions": {},
        "name": "CPU predicates",
    }
    run = client.post(project + "/runs", headers=headers, json=body)
    assert run.status_code == 202, run.text
    job = claim(client, worker)
    assert job["operation_id"] == "wf.tifxyz_build" and job["run_id"] == run.json()["id"]
    assert job["argv"][:3] == ["python", "-m", "winding_field.tifxyz_build"]
    args = validate_cli_argv(job["argv"])
    assert args == ["--backend", "cpu", "--output", job["output_path"], "--compiler", "c++"]
    subprocess.run([os.environ["WINDING_FIELD_CLI_PYTHON"], "-I", *job["argv"][1:]], cwd=job["workspace"], check=True)
    complete = client.post(
        f"/v1/workers/attempts/{job['attempt_id']}/complete",
        headers={"X-Worker-Token": worker["X-Worker-Token"]},
        json={"exit_code": 0, "killed": False},
    )
    assert complete.status_code == 200 and complete.json()["run_state"] == "COMPLETED", complete.text
    rows = client.get(project + "/artifacts", params={"run_id": job["run_id"]}, headers=headers).json()["artifacts"]
    assert len(rows) == 2 and {row["relative_path"] for row in rows} == {"accelerator.json", "predicates.so"}
    for row in rows:
        assert row["verified"] and row["sha256"] == file_sha256(Path(job["output_path"]) / row["relative_path"])


def test_mcp_cpu_demo_publishes_installed_cli_receipts(client, headers, project_id, worker, capsys):
    """Exercise a host wheel with the actual claim. Production workers still require a pinned image."""
    path = {"project_id": project_id}
    body = {"recipe_id": "ct.demo.classical", "parameters": {"device": "cpu"}, "input_revisions": {}}
    plan = call(client, "create_plan", {"path": path, "body": body})["structuredContent"]
    assert plan["status"] == 201 and plan["body"]["state"] == "READY", plan
    project = f"/v1/projects/{project_id}"
    saved = client.post(
        project + "/runs",
        headers=headers,
        json={**body, "plan_id": plan["body"]["id"], "name": "Installed CPU demo"},
    )
    assert saved.status_code == 202, saved.text
    run_id = saved.json()["id"]
    job = claim(client, worker)
    assert job["run_id"] == run_id and job["operation_id"] == "wf.demo"
    workspace = Path(job["workspace"])
    output = Path(job["output_path"])
    assert output == workspace / "cli-output" and workspace.resolve().is_relative_to(settings().data_root.resolve())
    argv = validate_cli_argv(job["argv"])
    assert argv[0] == "demo"
    assert argv[argv.index("--device") + 1] == "cpu"
    assert argv[argv.index("--prediction") + 1] == "classical"
    assert argv[argv.index("--output") + 1] == str(output)
    # Only this disposable test harness substitutes a process for the container boundary.
    python = os.environ["WINDING_FIELD_CLI_PYTHON"]
    subprocess.run(
        [python, "-I", "-m", "winding_field", *argv],
        check=True,
        cwd=workspace,
        env=os.environ
        | {"CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"},
    )
    assert (output / "index.html").stat().st_size > 0
    run = json.loads((output / "RUN.json").read_bytes())
    field = json.loads((output / "FIELD.json").read_bytes())
    assert run["status"] == "COMPLETE" and field["status"] == "FIELD_READY"
    assert run["config"]["device"] == "cpu"
    assert run["stages"]["field"]["receipt"] == "FIELD.json"
    field_sha = file_sha256(output / "FIELD.json")
    assert run["stages"]["field"]["sha256"] == field_sha
    assert field["checkpoint_sha256"] == file_sha256(output / "field" / "CHECKPOINT.json")
    done = client.post(
        f"/v1/workers/attempts/{job['attempt_id']}/complete",
        headers={"X-Worker-Token": worker["X-Worker-Token"]},
        json={"exit_code": 0, "killed": False},
    )
    assert done.status_code == 200, done.text
    result = client.get(f"{project}/runs/{run_id}", headers=headers).json()
    assert (result["state"], result["publication_state"], result["physical_review"]) == (
        "COMPLETED",
        "PUBLISHED",
        "UNVALIDATED",
    )
    assert result["latest_attempt"]["observation"]["receipts"]["field"] == field
    assert result["numerical_state"] == ("RECORDED" if field["solver"]["local_solves_converged"] else "NOT_CONVERGED")
    query = {"run_id": run_id, "kind": "field_receipt"}
    rest = client.get(project + "/artifacts", params=query, headers=headers)
    mcp = call(client, "list_artifacts", {"path": path, "query": query})["structuredContent"]
    assert mcp["status"] == rest.status_code == 200
    assert mcp["body"] == rest.json()
    (artifact,) = mcp["body"]["artifacts"]
    assert artifact["verified"] and artifact["relative_path"] == "FIELD.json" and artifact["sha256"] == field_sha
    with capsys.disabled():
        print(
            json.dumps(
                {
                    "scope": "studio-host-cpu-demo",
                    "status": "PASS",
                    "contract": load_contract().data["contract_digest"],
                    "field_sha256": field_sha,
                    "checkpoint_sha256": field["checkpoint_sha256"],
                    "numerical_state": result["numerical_state"],
                    "physical_review": result["physical_review"],
                }
            ),
            flush=True,
        )
