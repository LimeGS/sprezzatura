"""Studio assigns project inputs and image tools for dedicated module jobs."""

import pytest
from sqlalchemy import select
from studio_api.db import SessionLocal
from studio_api.models import Plan, Run
from studio_api.services import capabilities
from test_run_lifecycle import claim, make_plan, make_run


@pytest.fixture(autouse=True)
def image_tools(monkeypatch):
    monkeypatch.setattr(
        capabilities,
        "runtime",
        lambda: {
            "python_executable": "python",
            "torch": ["test", True, False],
            "native_tools": {"c++": "/usr/bin/c++", "nvcc": "/usr/local/cuda/bin/nvcc"},
        },
    )


@pytest.mark.parametrize("field", ["compiler", "host_compiler"])
@pytest.mark.parametrize("channel", ["parameters", "input_revisions"])
def test_no_client_compiler(client, headers, project_id, field, channel):
    body = {"recipe_id": "admin.tifxyz_build", "parameters": {"backend": "cpu"}, "input_revisions": {}}
    body[channel][field] = "/tmp/compiler"
    result = client.post(f"/v1/projects/{project_id}/plans", headers=headers, json=body)
    assert result.status_code == 422, result.text
    assert result.json()["error"]["code"] == "PARAMETER_NOT_ALLOWED"


@pytest.mark.parametrize(
    "backend, tools", [("cpu", ["--compiler", "c++"]), ("cuda", ["--compiler", "nvcc", "--host-compiler", "g++"])]
)
def test_only_image_tools_reach_the_worker(client, headers, project_id, worker, backend, tools):
    _, plan = make_run(client, headers, project_id, recipe="admin.tifxyz_build", parameters={"backend": backend})
    for argv in (plan["preview"]["argv"], claim(client, worker)["argv"]):
        assert argv[argv.index("--compiler") :] == tools


def test_cuda_build_requires_image_nvcc(client, headers, project_id, monkeypatch):
    runtime = capabilities.runtime()
    del runtime["native_tools"]["nvcc"]
    monkeypatch.setattr(capabilities, "runtime", lambda: runtime)
    plan = make_plan(client, headers, project_id, recipe="admin.tifxyz_build", parameters={"backend": "cuda"})
    assert plan["state"] == "INVALID"
    assert "TOOL_UNAVAILABLE" in [issue["code"] for issue in plan["preflight"]["errors"]]


@pytest.mark.parametrize("field", ["source_export", "mesh_bundle", "config", "all"])
def test_patch_paths_must_come_from_project_revisions(client, headers, project_id, field):
    inputs = {"source_export", "mesh_bundle", "config"}
    direct = inputs if field == "all" else {field}
    parameters = {"source_identity_sha256": "a" * 64, **{key: f"/tmp/{key}" for key in direct}}
    revisions = dict.fromkeys(inputs - direct, "revision")
    body = {"recipe_id": "patch.continue", "parameters": parameters, "input_revisions": revisions}
    result = client.post(f"/v1/projects/{project_id}/plans", headers=headers, json=body)
    assert result.status_code == 422, result.text
    assert result.json()["error"]["code"] == "SERVER_OWNED_PATH"


def test_patch_binding_and_digest(client, headers, project_id, worker, ct):
    path, revision = ct
    project = f"/v1/projects/{project_id}"
    revisions = dict.fromkeys(("source_export", "mesh_bundle", "config"), revision)
    body = {
        "recipe_id": "patch.continue",
        "parameters": {"source_identity_sha256": "a" * 64},
        "input_revisions": revisions,
    }
    for value in ("/tmp/digest", "g" * 64, "a" * 63, 12):
        bad = {**body, "parameters": {"source_identity_sha256": value}}
        assert client.post(project + "/plans", headers=headers, json=bad).status_code == 422
    swapped = {**body, "input_revisions": {**revisions, "source_identity_sha256": revision}}
    assert client.post(project + "/plans", headers=headers, json=swapped).status_code == 422
    response = client.post(project + "/runs", headers=headers, json={**body, "name": "patch continuation"})
    assert response.status_code == 202, response.text
    argv = claim(client, worker)["argv"]
    for key in revisions:
        assert argv[argv.index("--" + key.replace("_", "-")) + 1] == str(path)
    assert argv[argv.index("--source-identity-sha256") + 1] == "a" * 64


def test_stale_module_plan_and_queued_run_are_refused(client, headers, project_id, worker):
    recipe = "admin.tifxyz_build"
    params = {"backend": "cpu"}
    plan = make_plan(client, headers, project_id, recipe=recipe, parameters=params)
    run, _ = make_run(client, headers, project_id, recipe=recipe, parameters=params)
    with SessionLocal() as session:
        saved = session.get(Plan, plan["id"])
        saved.payload = {
            **saved.payload,
            "merged_parameters": {**saved.payload["merged_parameters"], "compiler": "/tmp/compiler"},
        }
        queued = session.get(Run, run["id"])
        queued.frozen_request = {**queued.frozen_request, "compiler": "/tmp/compiler"}
        session.commit()
    request = {"recipe_id": recipe, "parameters": params, "input_revisions": {}, "plan_id": plan["id"], "name": "stale"}
    response = client.post(f"/v1/projects/{project_id}/runs", headers=headers, json=request)
    assert response.status_code == 409, response.text
    assert claim(client, worker) is None


def test_module_retry_uses_the_new_workspace_for_claim_and_completion(client, headers, project_id, worker):
    from pathlib import Path

    from studio_api.models import Artifact, ResourceRevision
    from studio_api.services.artifacts import artifact_path

    run, _ = make_run(client, headers, project_id, recipe="admin.tifxyz_build", parameters={"backend": "cpu"})
    first = claim(client, worker)

    def complete(job, code):
        response = client.post(
            f"/v1/workers/attempts/{job['attempt_id']}/complete",
            headers={"X-Worker-Token": worker["X-Worker-Token"]},
            json={"exit_code": code, "killed": False},
        )
        assert response.status_code == 200, response.text
        return response.json()

    first_root = Path(first["output_path"])
    first_root.mkdir()
    (first_root / "FAILED.json").write_text('{"error":"first attempt failed"}')
    assert complete(first, 1)["run_state"] == "FAILED"
    url = f"/v1/projects/{project_id}/runs/{run['id']}"
    current = client.get(url, headers=headers).json()
    response = client.post(
        url + "/actions", headers=headers, json={"action": "retry", "expected_revision": current["revision"]}
    )
    assert response.status_code == 202, response.text
    retry = claim(client, worker)
    assert retry is not None
    output = Path(retry["output_path"])
    assert output == Path(first["output_path"]).with_name("cli-output-2")
    assert retry["argv"][retry["argv"].index("--output") + 1] == str(output)
    output.mkdir()
    from test_module_receipts import write_accelerator

    write_accelerator(output)
    assert complete(retry, 0)["run_state"] == "COMPLETED"
    with SessionLocal() as session:
        saved = session.get(Run, run["id"])
        for job, receipt in ((first, "FAILED.json"), (retry, "accelerator.json")):
            item = session.scalars(
                select(Artifact).filter_by(attempt_id=job["attempt_id"], relative_path=receipt)
            ).one()
            assert artifact_path(item, saved).parent == Path(job["output_path"])
        bundle = session.get(ResourceRevision, item.resource_revision_id)
        assert {member["path"] for member in bundle.scientific_meta["members"]} == {"accelerator.json", "predicates.so"}


def test_module_output_rejects_unassigned_paths_and_symlinks(client, headers, project_id):
    from pathlib import Path

    from studio_api.errors import ApiError
    from studio_api.services.paths import mesh_output_path

    run, _ = make_run(client, headers, project_id, recipe="admin.tifxyz_build", parameters={"backend": "cpu"})
    with SessionLocal() as session:
        saved = session.get(Run, run["id"])
        root = Path(saved.frozen_request["output"]).parent
        (root / "cli-output-2").symlink_to(root / "logs", target_is_directory=True)
        for invalid in (
            "cli-output-2",
            "cli-output-1",
            "cli-output-1001",
            "logs",
            "logs/cli-output",
            "../other/cli-output",
        ):
            with pytest.raises(ApiError):
                mesh_output_path(saved, str(root / invalid))
