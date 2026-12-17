"""Mandatory integration target. Requires the CMake-built executable."""

import hashlib
import importlib.util
import json
import os
import subprocess
from pathlib import Path

from studio_api.settings import settings
from studio_scheduler.main import process_imports
from test_mcp import call
from test_resources_flow import upload_bytes


def test_native_queue(client, headers, project_id, monkeypatch, tmp_path):
    assert importlib.util.find_spec("winding_field") is None
    binary = Path(os.environ["STUDIO_TEST_ENGINE"]).resolve(strict=True)
    monkeypatch.setattr(settings(), "engine_sha256", hashlib.sha256(binary.read_bytes()).hexdigest())
    root = tmp_path / "engine"
    monkeypatch.setattr(settings(), "data_root", tmp_path)
    settings().ensure_directories()
    root.mkdir(mode=0o700)

    def execute(*args, expected=0):
        proc = subprocess.run(
            [binary, *args], capture_output=True, timeout=45, env={"PATH": "/nonexistent", "HOME": str(tmp_path)}
        )
        assert proc.returncode == expected, (proc.stdout, proc.stderr)
        return json.loads(proc.stdout)

    def tick(expected=0):
        return execute("worker", "--root", root, "--queue", "pending", "--once", expected=expected)

    assert tick()["status"] == "IDLE"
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
    posted = call(client, "start_engine_run", {"path": path, "body": body})
    assert not posted["isError"], posted
    run = posted["structuredContent"]["body"]["run_id"]
    route = url + "/engine/runs/" + run
    path["run_id"] = run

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
    receipt = root / "pending" / "results" / checked["attempt_id"] / "result.json"
    # A file in a sibling workspace must not be a valid source.
    recipe["ct"] = str(product.parent / "ct.npy")
    bad = client.post(url + "/engine/runs", headers=headers, json=body)
    assert bad.status_code == 202
    assert tick(1)["status"] == "FAILED"
    assert client.get(url + "/engine/runs/" + bad.json()["run_id"], headers=headers).json()["status"] == "FAILED"
    receipt.write_bytes(receipt.read_bytes() + b" ")
    assert client.get(route, headers=headers).status_code == 409
