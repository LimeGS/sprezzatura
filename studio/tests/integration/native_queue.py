"""Mandatory integration target. Requires the CMake-built executable."""

import base64
import hashlib
import importlib.util
import json
import os
import subprocess
from pathlib import Path

from sprezzatura.worker import WorkerQueue
from studio_api.settings import settings
from studio_scheduler.main import process_imports
from test_mcp import call
from test_resources_flow import upload_bytes


def test_native_queue(client, headers, project_id, monkeypatch, tmp_path):
    submissions = []
    real_submit = WorkerQueue.submit

    def observed(self, *args, **kwargs):
        response = real_submit(self, *args, **kwargs)
        submissions.append(response["attempt_id"])
        return response

    monkeypatch.setattr(WorkerQueue, "submit", observed)
    assert importlib.util.find_spec("winding_field") is None
    binary = Path(os.environ["STUDIO_TEST_ENGINE"]).resolve(strict=True)
    monkeypatch.setattr(settings(), "engine_sha256", hashlib.sha256(binary.read_bytes()).hexdigest())
    root = tmp_path / "engine"
    monkeypatch.setattr(settings(), "data_root", tmp_path)
    settings().ensure_directories()
    root.mkdir(mode=0o700)

    worker_env = {"PATH": "/nonexistent", "HOME": str(tmp_path)}

    def execute(*args, expected=0):
        proc = subprocess.run([binary, *args], capture_output=True, timeout=45, env=worker_env)
        assert proc.returncode == expected, (proc.stdout, proc.stderr)
        return json.loads(proc.stdout)

    def tick(expected=0):
        return execute("worker", "--root", root, "--queue", "pending", "--once", expected=expected)

    assert tick()["status"] == "IDLE"
    queue = WorkerQueue(root, settings().engine_sha256)
    queue.check_runtime()
    runtime = root / "pending/runtime.json"
    original = runtime.read_bytes()
    runtime.write_text(json.dumps({**json.loads(original), "catalogue_sha256": "0" * 64}))
    import pytest
    from sprezzatura.worker import QueueError

    with pytest.raises(QueueError, match="incompatible"):
        queue.check_runtime()
    runtime.write_bytes(original)
    if settings().native_only:
        catalog = client.get("/v1/operations", headers=headers).json()
        assert {op["invocation"] for op in catalog["operations"]} == {
            "run",
            "sheets",
            "prepared build",
            "scroll run",
            "scroll merge",
            "scroll tiles",
            "scroll prepare",
            "scroll solve",
        }
        assert catalog["runtime_identity"]["binary_sha256"] == settings().engine_sha256
        assert client.get("/readyz").status_code == 503
        assert client.get("/v1/recipes", headers=headers).status_code == 404
        assert client.post(f"/v1/projects/{project_id}/plans", headers=headers, json={}).status_code in (404, 405)
    demo = tmp_path / "demo"
    execute("demo", "--output", demo)
    upload = upload_bytes(client, headers, project_id, "ct.npy", (demo / "ct.npy").read_bytes())
    url = f"/v1/projects/{project_id}"
    job = client.post(
        url + "/imports",
        headers=headers,
        json={"name": "Scan", "kind_hint": "ct", "mode": "upload", "upload_id": upload["id"]},
    )
    assert job.status_code == 202, job.text
    assert process_imports(settings()) >= 1
    revision = client.get(url + "/resources", headers=headers).json()["resources"][0]["latest_revision_id"]
    recipe = json.loads((demo / "recipe.json").read_bytes())
    body = {"inputs": {"ct.npy": revision}, "recipe": recipe, "iterations": 0}
    path = {"project_id": project_id}
    key = {"Idempotency-Key": "native-retry"}
    posted = call(client, "start_engine_run", {"path": path, "body": body, "headers": key})
    assert not posted["isError"], posted
    run = posted["structuredContent"]["body"]["run_id"]
    route = url + "/engine/runs/" + run
    assert submissions == [client.get(route, headers=headers).json()["attempt_id"]]
    path["run_id"] = run
    retry = client.post(url + "/engine/runs", headers={**headers, **key}, json=body)
    assert len(submissions) == 1
    assert retry.status_code == 202 and retry.json()["run_id"] == run
    assert (
        client.post(url + "/engine/runs", headers={**headers, **key}, json={**body, "iterations": 1}).status_code == 409
    )
    assert len(list((root / "pending/inbox").glob("*.json"))) == 1

    def status():
        return client.get(route, headers=headers).json()

    assert status()["status"] == "QUEUED"
    assert client.post(route, headers=headers, json={"action": "resume"}).status_code == 409
    assert tick(3)["status"] == "PAUSED"
    assert status()["result"]["status"] == "PAUSED"
    assert client.post(route, headers=headers, json={"action": "resume"}).status_code == 202
    assert tick()["status"] == "SUCCEEDED"
    assert status()["result"]["status"] == "COMPLETE"
    product = next(root.glob("*/" + run + "/work/product"))
    for relative in ["field/data/field.npy", "prepare/data/observed.npy"]:
        assert (product / relative).read_bytes() == (demo / "run" / relative).read_bytes()
    result = call(client, "continue_engine_run", {"path": path, "body": {"action": "verify", "chunk": 4}})
    assert not result["isError"], result
    assert tick()["status"] == "SUCCEEDED"
    checked = call(client, "get_engine_run", {"path": path})["structuredContent"]["body"]
    assert checked["result"]["streamed"]["global_converged"] is True, checked
    mesh = product / "mesh/data/mesh.obj"
    assert checked["products"]["mesh.obj"] == hashlib.sha256(mesh.read_bytes()).hexdigest()
    assert client.get(route + "/products/mesh.obj", headers=headers).content == mesh.read_bytes()
    download = call(
        client, "download_engine_product", {"path": {**path, "name": "mesh.obj"}, "headers": {"Range": "bytes=1-12"}}
    )
    assert not download["isError"], download
    assert base64.b64decode(download["structuredContent"]["body_base64"]) == mesh.read_bytes()[1:13]
    assert client.get(route + "/products/recipe.json", headers=headers).status_code == 404
    history = call(client, "list_engine_runs", {"path": {"project_id": project_id}})
    assert history["structuredContent"]["body"]["runs"][0]["run_id"] == run
    mesh.write_bytes(b"altered")
    assert client.get(route + "/products/mesh.obj", headers=headers).status_code == 409
    receipt = root / "pending" / "results" / checked["attempt_id"] / "result.json"
    # A file in a sibling workspace must not be a valid source.
    recipe["ct"] = str(product.parent / "ct.npy")
    bad = client.post(url + "/engine/runs", headers=headers, json=body)
    assert bad.status_code == 202
    assert tick(1)["status"] == "FAILED"
    assert client.get(url + "/engine/runs/" + bad.json()["run_id"], headers=headers).json()["status"] == "FAILED"
    listing = url + "/engine/runs?limit=1"
    first = client.get(listing, headers=headers).json()
    second = client.get(listing + "&cursor=" + first["next_cursor"], headers=headers).json()
    assert {first["runs"][0]["run_id"], second["runs"][0]["run_id"]} == {run, bad.json()["run_id"]}
    assert second["next_cursor"] is None

    def submit(operation, config, inputs=None, expected=0, **extra):
        start = client.post(
            url + "/engine/runs",
            headers=headers,
            json={"operation": operation, "recipe": config, "inputs": inputs or {"ct.npy": revision}, **extra},
        )
        assert start.status_code == 202, start.text
        endpoint = url + "/engine/runs/" + start.json()["run_id"]
        assert submissions[-1] == start.json()["attempt_id"]
        tick(expected)
        state = client.get(endpoint, headers=headers).json()
        assert state["status"] == ("PAUSED" if expected == 3 else "SUCCEEDED"), (operation, state)
        return endpoint

    recipe["ct"] = "ct.npy"
    recipe["grid"]["origin_xyz"] = [0, 0, 0]
    sheet = {**recipe, "surface": dict(recipe["surface"])}
    sheet["surface"]["levels"] = [sheet["surface"].pop("level"), 3.15]
    submit("sheets", sheet)
    source = {key: value for key, value in recipe.items() if key != "surface"}
    source["solver"] = {"method": "schwarz", "chunk": 32, "rtol": 1e-8}
    submit("scroll prepare", source)
    volume = {
        "schema": "sprezzatura-volume-v1",
        "source": "source.json",
        "surface": {"level": 2.15, "slab_cells": 2, "pitch_um": 1.0, "offsets_um": [0]},
    }
    submit("scroll run", volume, iterations=0, source=source, expected=3)

    bindings = {}
    observations = {}

    def bind(stem, stage="prepare"):
        name = stem + ".npy"
        registration = upload_bytes(
            client, headers, project_id, name, (demo / "run" / stage / "data" / name).read_bytes()
        )
        imported = client.post(
            url + "/imports",
            headers=headers,
            json={"name": name, "kind_hint": "ct", "mode": "upload", "upload_id": registration["id"]},
        )
        assert imported.status_code == 202, imported.text
        assert process_imports(settings()) >= 1
        item = client.get(url + "/imports/" + imported.json()["id"], headers=headers).json()
        return item["resource"]["latest_revision_id"]

    for stem in ("target", "weights", "observed"):
        name = stem + ".npy"
        bindings[name] = bind(stem)
        observations[stem] = name
    prepared = {key: value for key, value in recipe.items() if key not in ("ct", "surface")}
    prepared["observations"] = observations
    session = submit("prepared build", prepared, bindings, iterations=0, expected=3)
    for action in ("resume", "verify"):
        assert client.post(session, headers=headers, json={"action": action}).status_code == 202
        assert tick()["status"] == "SUCCEEDED"
    sweep = submit("scroll solve", {**prepared, "solver": {"method": "schwarz", "maxiter": 1000}}, bindings)
    assert client.post(sweep, headers=headers, json={"action": "verify", "chunk": 4}).status_code == 422
    assert client.post(sweep, headers=headers, json={"action": "verify"}).status_code == 202
    assert tick()["status"] == "SUCCEEDED"
    tiles = submit(
        "scroll tiles",
        {
            "schema": "sprezzatura-scroll-v1",
            "shape_zyx": [6, 8, 32],
            "origin_xyz": [0, 0, 0],
            "level_spacing_um": 1,
            "field_spacing_um": 1,
            "tile_nodes": 64,
            "overlap_nodes": 16,
            "frame": recipe["frame"],
            "calibration": recipe["calibration"],
            "sheet_step": 1,
            "observations": observations,
            "solver": {"rtol": 1e-6},
        },
        bindings,
    )
    assert client.post(tiles, headers=headers, json={"action": "verify", "chunk": 3}).status_code == 202
    assert tick()["status"] == "SUCCEEDED"
    assert client.get(tiles, headers=headers).json()["result"]["global_converged"] is True

    merge = {key: value for key, value in prepared.items() if key not in ("observations", "solver")}
    merge["merge"] = {"overlap": 1, "join": "none", "tiles": [{"lo": [0, 0, 0], "field": "field.npy"}]}
    endpoint = submit("scroll merge", merge, {"field.npy": bind("field", "field")})
    merged = client.get(endpoint, headers=headers).json()
    assert merged["result"]["last_stage"] == "field"

    # A CPU-only run cannot silently stand in for an explicit CUDA request.
    solver = {"device": "cuda:0", "mode": "resident"}
    request = {"recipe": {**recipe, "solver": solver}, "inputs": {"ct.npy": revision}, "until": "prepare"}
    start = url + "/engine/runs"
    monkeypatch.setattr(settings(), "engine_cuda_sha256", None)
    assert client.post(start, headers=headers, json=request).status_code == 422
    assert tick()["status"] == "IDLE"
    plugin = tmp_path / "unloadable.so"
    plugin.write_bytes(b"not a shared library")
    pin = hashlib.sha256(plugin.read_bytes()).hexdigest()
    monkeypatch.setattr(settings(), "engine_cuda_sha256", pin)
    for key, value in (("device", "cuda:1"), ("mode", "session"), ("dtype", "float32"), ("method", "schwarz")):
        altered = {**request, "recipe": {**recipe, "solver": {**solver, key: value}}}
        assert client.post(start, headers=headers, json=altered).status_code == 422
    for path, sha in ((plugin, "0" * 64), (binary, pin), (root / "plugin.so", pin)):
        if path.parent == root:
            path.write_bytes(plugin.read_bytes())
        worker_env.update(WF_CUDA_LIBRARY=str(path), STUDIO_ENGINE_CUDA_SHA256=sha)
        assert client.post(start, headers=headers, json=request).status_code == 202
        assert tick(1)["status"] == "FAILED"
    worker_env.update(WF_CUDA_LIBRARY=str(plugin), STUDIO_ENGINE_CUDA_SHA256=pin)
    scheduled = call(client, "start_engine_run", {"path": {"project_id": project_id}, "body": request})
    assert not scheduled["isError"], scheduled
    gpu_run = start + "/" + scheduled["structuredContent"]["body"]["run_id"]
    assert tick(3)["status"] == "PAUSED"
    staged = client.get(gpu_run, headers=headers).json()
    assert staged["cuda_sha256"] == pin and staged["result"]["last_stage"] == "prepare"
    monkeypatch.setattr(settings(), "engine_cuda_sha256", "a" * 64)
    assert client.post(gpu_run, headers=headers, json={"action": "resume"}).status_code == 409
    monkeypatch.setattr(settings(), "engine_cuda_sha256", pin)
    assert client.post(gpu_run, headers=headers, json={"action": "resume"}).status_code == 202
    assert tick(1)["status"] == "FAILED"
    assert client.get(gpu_run, headers=headers).json()["status"] == "FAILED"

    receipt.write_bytes(receipt.read_bytes() + b" ")
    assert client.get(route, headers=headers).status_code == 409
    assert any(
        r["status"] == "INVALID_RECEIPT" for r in client.get(url + "/engine/runs", headers=headers).json()["runs"]
    )
