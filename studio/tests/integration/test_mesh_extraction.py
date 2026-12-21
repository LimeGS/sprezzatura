"""Mesh-only jobs pin existing sources and never mutate producer work."""

import hashlib
import json
import socket
from pathlib import Path

import numpy as np
import pytest
from studio_api.db import SessionLocal
from studio_api.models import Attempt, Resource, ResourceLocation, ResourceRevision, Run
from test_run_lifecycle import claim, make_run


def asset(project_id, *, name="Example field", geometry=None):
    from studio_api.services.paths import managed_data_root

    path = managed_data_root(project_id) / "mesh-fixture.npy"
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, np.indices((5, 6, 7))[2].astype("float32"))
    with SessionLocal() as session:
        resource = Resource(project_id=project_id, name=name, kind="field_array", status="AVAILABLE", created_by="dev")
        session.add(resource)
        session.flush()
        revision = ResourceRevision(
            resource_id=resource.id,
            revision_no=1,
            content_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            bytes=path.stat().st_size,
            scientific_meta={
                "resource_kind": "field_array",
                "verification_scope": "FULL_FILE_SHA256",
                "inspection": {
                    "kind": "npy",
                    "shape": [5, 6, 7],
                    "dtype": "float32",
                    **({"geometry": geometry} if geometry else {}),
                },
            },
            created_by="dev",
        )
        session.add(revision)
        session.flush()
        session.add(
            ResourceLocation(
                revision_id=revision.id, path=str(path), size=path.stat().st_size, is_managed=True, read_only=True
            )
        )
        session.commit()
        return "asset:" + revision.id, path


GEOMETRY = dict(
    frame="test-world",
    voxel_um=1.0,
    origin_xyz=[0.0, 0.0, 0.0],
    spacing_xyz=[2.0, 3.0, 4.0],
    shape_zyx=[5, 6, 7],
    sheet_step=1.0,
)


def request(source, **parameters):
    return dict(
        recipe_id="prepared.field.mesh",
        parameters=dict(
            source_id=source,
            levels=[2.5],
            support_policy="stored",
            diagnostic_ack=True,
            geometry=GEOMETRY,
            **parameters,
        ),
        input_revisions={},
    )


def test_mesh_sources_and_mesh_only_plan_freeze_geometry_and_keep_source(client, headers, project_id, worker):
    source, path = asset(project_id)
    before = path.read_bytes()
    response = client.get(f"/v1/projects/{project_id}/mesh-sources", headers=headers)
    assert response.status_code == 200
    item = next(s for s in response.json()["sources"] if s["id"] == source)
    assert item["kind"] == "npy" and item["shape_zyx"] == [5, 6, 7] and item["geometry"] is None
    plan = client.post(f"/v1/projects/{project_id}/plans", headers=headers, json=request(source))
    assert plan.status_code == 201, plan.text
    assert plan.json()["state"] == "READY", plan.text
    run = client.post(
        f"/v1/projects/{project_id}/runs",
        headers={**headers, "Idempotency-Key": "mesh-once"},
        json={**request(source), "name": "Mesh test", "plan_id": plan.json()["id"]},
    )
    assert run.status_code == 202, run.text
    assignment = claim(client, worker)
    assert assignment["argv"][1:5] == ["-m", "winding_field", "prepared", "mesh"]
    assert not any("surfaces" == arg or "wf.run" == arg for arg in assignment["argv"])
    with SessionLocal() as session:
        saved = session.get(Run, run.json()["id"])
        config = json.loads(Path(saved.frozen_request["config"]).read_text())
        assert config["geometry"] == GEOMETRY and config["levels"] == [2.5]
        assert config["field"]["path"] == str(path)
    assert path.read_bytes() == before


@pytest.mark.parametrize("change", ["no_ack", "wrong_shape", "no_geometry", "invalid_levels", "invalid_execution"])
def test_mesh_plan_rejects_incomplete_or_misleading_input(client, headers, project_id, change):
    source, _ = asset(project_id)
    body = request(source)
    if change == "no_ack":
        body["parameters"]["diagnostic_ack"] = False
    elif change == "wrong_shape":
        body["parameters"]["geometry"] = {**GEOMETRY, "shape_zyx": [7, 6, 5]}
    elif change == "no_geometry":
        body["parameters"].pop("geometry")
    elif change == "invalid_levels":
        body["parameters"]["levels"] = []
    else:
        body["parameters"]["execution"] = "bad"
    response = client.post(f"/v1/projects/{project_id}/plans", headers=headers, json=body)
    assert response.status_code == 422 or response.status_code == 201 and response.json()["state"] == "INVALID"


def test_mesh_source_mutation_after_plan_is_rejected_at_creation(client, headers, project_id):
    source, path = asset(project_id)
    plan = client.post(f"/v1/projects/{project_id}/plans", headers=headers, json=request(source))
    assert plan.status_code == 201 and plan.json()["state"] == "READY", plan.text
    np.save(path, np.zeros((5, 6, 7), dtype="float32"))
    response = client.post(
        f"/v1/projects/{project_id}/runs",
        headers={**headers, "Idempotency-Key": "changed"},
        json={**request(source), "name": "Changed", "plan_id": plan.json()["id"]},
    )
    assert response.status_code == 409, response.text


def test_mesh_source_cannot_cross_projects(client, headers, project_id):
    source, _ = asset(project_id)
    other = client.post("/v1/projects", headers=headers, json={"name": "Other", "slug": "other-mesh"}).json()["id"]
    response = client.post(f"/v1/projects/{other}/plans", headers=headers, json=request(source))
    assert response.status_code in (403, 404)


def test_active_checkpoint_is_unavailable_without_reading_it(client, headers, project_id, worker):
    run, assignment = make_run(client, headers, project_id)
    claim(client, worker)
    with SessionLocal() as session:
        session.get(Run, run["id"]).operation_id = "wf.run"
        session.commit()
    response = client.get(f"/v1/projects/{project_id}/mesh-sources", headers=headers)
    assert response.status_code == 200
    item = next(s for s in response.json()["sources"] if s["id"] == "run:" + run["id"])
    assert item["available"] is False and item["reason"]
    response = client.post(f"/v1/projects/{project_id}/plans", headers=headers, json=request("run:" + run["id"]))
    assert response.status_code in (409, 422)


def stopped_source(client, headers, project_id, worker):
    run, _ = make_run(client, headers, project_id, name="Stopped field")
    assignment = claim(client, worker)
    output = Path(assignment["output_path"])
    (output / "field").mkdir(parents=True)
    checkpoint = {
        "shape": [5, 6, 7],
        "chunk": 4,
        "identity": {"source_identity": {"geometry": GEOMETRY}},
        "progress": {"sweep": 1, "next_block": 0},
        "chunks": {},
    }
    (output / "field/CHECKPOINT.json").write_text(json.dumps(checkpoint))
    with SessionLocal() as session:
        producer = session.get(Run, run["id"])
        producer.operation_id = "wf.run"
        producer.state = "PAUSED"
        attempt = session.get(Attempt, assignment["attempt_id"])
        attempt.state = "EXITED"
        attempt.exit_code = 0
        session.commit()
    return run, output


def test_stopped_checkpoint_preserves_embedded_geometry_and_blocks_resume_during_queued_consumer(
    client, headers, project_id, worker
):
    producer, root = stopped_source(client, headers, project_id, worker)
    body = request("run:" + producer["id"])
    plan = client.post(f"/v1/projects/{project_id}/plans", headers=headers, json=body)
    assert plan.status_code == 201 and plan.json()["state"] == "READY", plan.text
    mesh = client.post(
        f"/v1/projects/{project_id}/runs",
        headers=headers,
        json={**body, "name": "Checkpoint mesh", "plan_id": plan.json()["id"]},
    )
    assert mesh.status_code == 202, mesh.text
    current = client.get(f"/v1/projects/{project_id}/runs/{producer['id']}", headers=headers).json()
    response = client.post(
        f"/v1/projects/{project_id}/runs/{producer['id']}/actions",
        headers=headers,
        json={"action": "resume", "expected_revision": current["revision"]},
    )
    assert response.status_code == 409, response.text
    assert response.json()["error"]["code"] == "MESH_SOURCE_IN_USE"


def test_sources_paginate_across_assets_and_workflow_runs(client, headers, project_id, worker):
    asset(project_id)
    producer, _ = stopped_source(client, headers, project_id, worker)
    page1 = client.get(f"/v1/projects/{project_id}/mesh-sources?limit=1", headers=headers).json()
    assert len(page1["sources"]) == 1 and page1["next_cursor"]
    page2 = client.get(
        f"/v1/projects/{project_id}/mesh-sources", headers=headers, params={"limit": 1, "cursor": page1["next_cursor"]}
    ).json()
    assert page2["sources"][0]["id"] == "run:" + producer["id"] and page2["next_cursor"] is None


def test_registered_checkpoint_with_active_external_writer_is_rejected(client, headers, project_id, worker):
    import fcntl

    producer, root = stopped_source(client, headers, project_id, worker)
    lock = root / "field/.writer.lock"
    with lock.open("w") as stream:
        fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        response = client.post(
            f"/v1/projects/{project_id}/plans", headers=headers, json=request("run:" + producer["id"])
        )
        assert response.status_code == 409, response.text


def test_npy_bound_sidecar_preserves_original_units_and_is_pinned(client, headers, project_id):
    source, path = asset(project_id)
    sidecar = path.with_name(path.name + ".json")
    declared = {
        **GEOMETRY,
        "voxel_um": 9.6,
        "spacing_xyz": [32.0, 32.0, 32.0],
        "step": 1.192497988541921,
        "field_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }
    declared.pop("sheet_step")
    sidecar.write_text(json.dumps(declared))
    response = client.get(f"/v1/projects/{project_id}/mesh-sources", headers=headers)
    found = next(s for s in response.json()["sources"] if s["id"] == source)
    assert found["geometry"]["spacing_xyz"] == [32.0, 32.0, 32.0]
    assert found["geometry"]["voxel_um"] == 9.6
    body = request(source)
    body["parameters"].pop("geometry")
    plan = client.post(f"/v1/projects/{project_id}/plans", headers=headers, json=body)
    assert plan.status_code == 201 and plan.json()["state"] == "READY", plan.text
    declared["origin_xyz"] = [1.0, 2.0, 3.0]
    sidecar.write_text(json.dumps(declared))
    run = client.post(
        f"/v1/projects/{project_id}/runs",
        headers=headers,
        json={**body, "name": "Changed geometry", "plan_id": plan.json()["id"]},
    )
    assert run.status_code == 409


def test_stopped_mesh_job_has_explicit_same_output_resume(client, headers, project_id):
    source, _ = asset(project_id)
    body = request(source)
    created = client.post(f"/v1/projects/{project_id}/runs", headers=headers, json={**body, "name": "Resumable mesh"})
    assert created.status_code == 202, created.text
    rid = created.json()["id"]
    with SessionLocal() as session:
        mesh = session.get(Run, rid)
        mesh.state = "STOPPED"
        mesh.execution_state = "STOPPED"
        session.add(Attempt(run_id=rid, attempt_no=1, action="start", state="EXITED", exit_code=0))
        original = mesh.frozen_request["output"]
        session.commit()
    current = client.get(f"/v1/projects/{project_id}/runs/{rid}", headers=headers).json()
    assert "resume" in current["allowed_actions"]
    response = client.post(
        f"/v1/projects/{project_id}/runs/{rid}/actions",
        headers=headers,
        json={"action": "resume", "expected_revision": current["revision"]},
    )
    assert response.status_code in (200, 202), response.text
    with SessionLocal() as session:
        frozen = session.get(Run, rid).frozen_request
        assert frozen["__resume_parameters"]["output"] == original and frozen["__resume_parameters"]["resume"] is True


def test_stream_registration_is_metadata_only_managed_and_admitted(client, headers, project_id, monkeypatch):
    from studio_adapters import zarr_field
    from studio_api.services.paths import managed_data_root

    from tests.unit.test_zarr_field import URL, bundle

    # The in-memory HTTP fixture has no network. Exercise real URL checks against
    # a deterministic DNS answer for this one host, as in test_zarr_field.
    addresses = []

    def resolve(host, port, *, type):
        assert (host, port, type) == ("huggingface.co", 443, socket.SOCK_STREAM)
        addresses.append(host)
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("18.1.2.3", 443))]

    _, transport, _, _, _ = bundle()
    with monkeypatch.context() as context, transport:
        context.setattr(socket, "getaddrinfo", resolve)
        descriptor = zarr_field.inspect_stream(URL, client=transport)
    assert addresses
    inspected = []

    def inspect(url):
        inspected.append(url)
        return descriptor

    monkeypatch.setattr(zarr_field, "inspect_stream", inspect)
    response = client.post(
        f"/v1/projects/{project_id}/mesh-streams", headers=headers, json={"url": URL, "name": "Pinned streamed field"}
    )
    assert response.status_code == 201, response.text
    source = response.json()
    assert inspected == [URL] and source["kind"] == "zarr" and source["geometry"] == descriptor["geometry"]
    with SessionLocal() as session:
        location = session.query(ResourceLocation).filter_by(revision_id=source["id"].split(":")[1]).one()
        assert Path(location.path).is_relative_to(managed_data_root(project_id))
        assert json.loads(Path(location.path).read_text()) == descriptor
    body = request(source["id"])
    body["parameters"].pop("geometry")
    response = client.post(f"/v1/projects/{project_id}/plans", headers=headers, json=body)
    assert response.status_code == 201 and response.json()["state"] == "READY", response.text


def test_changed_source_at_worker_claim_is_blocked_without_launch(client, headers, project_id, worker):
    source, path = asset(project_id)
    response = client.post(
        f"/v1/projects/{project_id}/runs", headers=headers, json={**request(source), "name": "Claim mutation"}
    )
    assert response.status_code == 202, response.text
    np.save(path, np.zeros((5, 6, 7), dtype="float32"))
    claimed = client.post("/v1/workers/claim", headers=worker, json={"worker_id": worker["worker_id"]})
    assert claimed.status_code == 200 and claimed.json()["assignment"] is None, claimed.text
    run = client.get(f"/v1/projects/{project_id}/runs/{response.json()['id']}", headers=headers).json()
    assert run["state"] == "BLOCKED" and run["attempt_count"] == 0


def test_viewer_can_list_but_not_register_or_launch_meshes(client, headers, project_id, monkeypatch):
    from studio_api.models import Membership
    from studio_api.settings import settings

    with SessionLocal() as session:
        session.add(Membership(project_id=project_id, subject="mesh-reader", role="viewer"))
        session.commit()
    monkeypatch.setattr(settings(), "dev_admin", False)
    reader = {"X-Studio-User": "mesh-reader"}
    assert client.get(f"/v1/projects/{project_id}/mesh-sources", headers=reader).status_code == 200
    assert (
        client.post(
            f"/v1/projects/{project_id}/mesh-streams",
            headers=reader,
            json={"url": "https://huggingface.co/datasets/owner/data"},
        ).status_code
        == 403
    )
    assert (
        client.post(f"/v1/projects/{project_id}/plans", headers=reader, json=request("asset:not-allowed")).status_code
        == 403
    )


def mesh_assignment(client, headers, project_id, worker):
    source, _ = asset(project_id)
    response = client.post(
        f"/v1/projects/{project_id}/runs", headers=headers, json={**request(source), "name": "Lifecycle mesh"}
    )
    assert response.status_code == 202, response.text
    return response.json(), claim(client, worker)


def complete_mesh(client, worker, assignment, exit_code):
    response = client.post(
        f"/v1/workers/attempts/{assignment['attempt_id']}/complete", headers=worker, json={"exit_code": exit_code}
    )
    assert response.status_code == 200, response.text
    return response.json()


def test_running_mesh_supports_cooperative_stop_through_studio(client, headers, project_id, worker):
    run, assignment = mesh_assignment(client, headers, project_id, worker)
    current = client.get(f"/v1/projects/{project_id}/runs/{run['id']}", headers=headers).json()
    assert "stop" in current["allowed_actions"]
    stopped = client.post(
        f"/v1/projects/{project_id}/runs/{run['id']}/actions",
        headers=headers,
        json={"action": "stop", "expected_revision": current["revision"]},
    )
    assert stopped.status_code == 202, stopped.text
    heartbeat = client.post(f"/v1/workers/attempts/{assignment['attempt_id']}/heartbeat", headers=worker, json={})
    assert heartbeat.status_code == 200 and heartbeat.json()["stop"] is True
    result = complete_mesh(client, worker, assignment, 0)
    assert result["run_state"] == "STOPPED"


@pytest.mark.parametrize(
    "status,exit_code,expected", [("EXTRACTING", 2, "FAILED"), ("CHECKPOINTED_STOP", 0, "STOPPED")]
)
def test_mesh_failure_and_checkpoint_status_leave_recovery_actions(
    client, headers, project_id, worker, status, exit_code, expected
):
    run, assignment = mesh_assignment(client, headers, project_id, worker)
    output = Path(assignment["output_path"])
    output.mkdir(parents=True)
    (output / "STATUS.json").write_text(json.dumps({"status": status, "next_tile": 1, "total_tiles": 2}))
    assert complete_mesh(client, worker, assignment, exit_code)["run_state"] == expected
    current = client.get(f"/v1/projects/{project_id}/runs/{run['id']}", headers=headers).json()
    assert {"resume", "retry"} <= set(current["allowed_actions"])


def test_mesh_retry_completion_outputs_downloads_and_receipts_use_retry_root(client, headers, project_id, worker):
    from studio_adapters.mesh_extract import run_mesh

    run, first = mesh_assignment(client, headers, project_id, worker)
    # Simulate an admitted blocked extraction, then use the public Retry action.
    with SessionLocal() as session:
        session.get(Attempt, first["attempt_id"]).state = "EXITED"
        session.get(Run, run["id"]).state = "BLOCKED"
        session.commit()
    current = client.get(f"/v1/projects/{project_id}/runs/{run['id']}", headers=headers).json()
    response = client.post(
        f"/v1/projects/{project_id}/runs/{run['id']}/actions",
        headers=headers,
        json={"action": "retry", "expected_revision": current["revision"]},
    )
    assert response.status_code == 202, response.text
    retry = claim(client, worker)
    assert retry["output_path"] != first["output_path"]
    with SessionLocal() as session:
        config = session.get(Run, run["id"]).frozen_request["config"]
    run_mesh(config, retry["output_path"])
    result = complete_mesh(client, worker, retry, 0)
    assert result["run_state"] == "COMPLETED", result
    response = client.get(f"/v1/projects/{project_id}/runs/{run['id']}/outputs", headers=headers)
    assert response.status_code == 200 and response.json()["meshes"], response.text
    mesh = response.json()["meshes"][0]
    download = client.get(
        f"/v1/projects/{project_id}/runs/{run['id']}/outputs/file", headers=headers, params={"path": mesh["path"]}
    )
    assert download.status_code == 200 and b"v " in download.content
    from studio_api.models import Artifact
    from studio_api.services.artifacts import artifact_path

    with SessionLocal() as session:
        saved = session.get(Run, run["id"])
        receipt = session.query(Artifact).filter_by(run_id=run["id"], kind="mesh_receipt").one()
        assert artifact_path(receipt, saved).parent == Path(retry["output_path"])


@pytest.mark.parametrize("identity", [{"source_identity": "legacy"}, "legacy"])
def test_incompatible_checkpoint_is_unavailable_without_breaking_catalog(client, headers, project_id, worker, identity):
    producer, root = stopped_source(client, headers, project_id, worker)
    checkpoint = root / "field/CHECKPOINT.json"
    value = json.loads(checkpoint.read_text())
    value["identity"] = identity
    checkpoint.write_text(json.dumps(value))
    response = client.get(f"/v1/projects/{project_id}/mesh-sources", headers=headers)
    assert response.status_code == 200, response.text
    source = next(s for s in response.json()["sources"] if s["id"] == "run:" + producer["id"])
    assert source["available"] is False and source["reason"]


def test_mesh_many_level_publication_uses_output_receipt_budget(tmp_path):
    from studio_adapters.registry import get_adapter
    from studio_api.services.mesh_extraction import observe_mesh

    (tmp_path / "STATUS.json").write_text(json.dumps({"status": "MESH_READY", "levels": ["level" * 100] * 4096}))
    (tmp_path / "MESH.json").write_text(json.dumps({"schema": "winding-mesh-v1", "status": "MESH_READY"}))
    result = observe_mesh(get_adapter("wf.prepared_mesh").observe(tmp_path, {"status": "EXITED"}), tmp_path, 0)
    assert result.execution_state == "COMPLETE"


def test_mesh_retry_output_cannot_escape_run_workspace(client, headers, project_id):
    from studio_api.errors import ApiError
    from studio_api.services.paths import mesh_output_path

    source, _ = asset(project_id)
    response = client.post(
        f"/v1/projects/{project_id}/runs", headers=headers, json={**request(source), "name": "Output guard"}
    )
    with SessionLocal() as session:
        run = session.get(Run, response.json()["id"])
        with pytest.raises(ApiError):
            mesh_output_path(run, str(Path(run.frozen_request["output"]).parents[1] / "other-run/cli-output"))


def test_concurrent_geometry_declarations(client, headers, project_id):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    source, _ = asset(project_id)
    url = f"/v1/projects/{project_id}/mesh-sources"
    gate = Barrier(2, timeout=10)

    def submit(frame):
        gate.wait()
        body = {"source_id": source, "geometry": {**GEOMETRY, "frame": frame}}
        return client.put(url + "/geometry", headers=headers, json=body)

    with ThreadPoolExecutor(max_workers=2) as pool:
        responses = list(pool.map(submit, ["one", "two"]))
    assert sorted(r.status_code for r in responses) == [200, 409]
    winner = next(r.json()["geometry"] for r in responses if r.status_code == 200)
    listed = client.get(url, headers=headers).json()["sources"]
    assert next(s for s in listed if s["id"] == source)["geometry"] == winner


def test_bare_npy_geometry_is_declared_once_and_prefilled(client, headers, project_id):
    source, _ = asset(project_id)
    url = f"/v1/projects/{project_id}/mesh-sources/geometry"
    declared = {k: v for k, v in GEOMETRY.items() if k != "shape_zyx"}
    for extra in ({"shape_zyx": [2, 2, 2]}, {"shape_zyx": [5.0, 6, 7]}, {"extra": 2}):
        response = client.put(url, headers=headers, json={"source_id": source, "geometry": declared | extra})
        assert response.status_code == 422, response.text
        listed = client.get(f"/v1/projects/{project_id}/mesh-sources", headers=headers).json()["sources"]
        assert next(s for s in listed if s["id"] == source)["geometry"] is None
    response = client.put(url, headers=headers, json={"source_id": source, "geometry": declared})
    assert response.status_code == 200, response.text
    assert response.json()["geometry"] == GEOMETRY
    listed = client.get(f"/v1/projects/{project_id}/mesh-sources", headers=headers).json()["sources"]
    assert next(s for s in listed if s["id"] == source)["geometry"] == GEOMETRY
    assert client.put(url, headers=headers, json={"source_id": source, "geometry": declared}).status_code == 200
    changed = {**declared, "voxel_um": 2.0}
    response = client.put(url, headers=headers, json={"source_id": source, "geometry": changed})
    assert response.status_code == 409, response.text
    body = request(source)
    body["parameters"].pop("geometry")
    plan = client.post(f"/v1/projects/{project_id}/plans", headers=headers, json=body)
    assert plan.status_code == 201 and plan.json()["state"] == "READY", plan.text


def test_known_or_non_asset_geometry_is_not_declarable(client, headers, project_id):
    source, _ = asset(project_id, geometry=GEOMETRY)
    url = f"/v1/projects/{project_id}/mesh-sources/geometry"
    other = {**GEOMETRY, "voxel_um": 3.0}
    assert client.put(url, headers=headers, json={"source_id": source, "geometry": other}).status_code == 409
    response = client.put(url, headers=headers, json={"source_id": "run:missing", "geometry": GEOMETRY})
    assert response.status_code in (404, 422), response.text
