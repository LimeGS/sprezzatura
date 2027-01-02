"""Mandatory integration target. Requires the CMake-built executable."""

import base64
import fcntl
import hashlib
import importlib.util
import io
import json
import os
import re
import secrets
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np
import pytest
import yaml
from jsonschema import Draft202012Validator
from sprezzatura.worker import WorkerQueue
from studio_api.settings import settings
from studio_scheduler.main import process_imports
from test_mcp import call, rpc
from test_resources_flow import upload_bytes


@pytest.fixture(autouse=True)
def pilot_database(monkeypatch, tmp_path):
    """Use a disposable PostgreSQL instance for the private pilot acceptance run."""
    if os.environ.get("STUDIO_PILOT_POSTGRES") != "1":
        yield
        return
    from studio_api import db

    password = secrets.token_hex(32)
    socket = tmp_path / "pg"
    socket.mkdir()
    # The private pytest parent restricts access. Keep ownership on the host.
    socket.chmod(0o777)
    compose = yaml.safe_load((Path(__file__).resolve().parents[2] / "docker-compose.yml").read_text())
    postgres_image = compose["services"]["db"]["image"]
    container = subprocess.check_output(
        [
            "docker",
            "run",
            "--rm",
            "-d",
            "--network=none",
            "-v",
            f"{socket}:/pg",
            "-e",
            "POSTGRES_PASSWORD",
            postgres_image,
            "-c",
            "unix_socket_directories=/var/run/postgresql,/pg",
        ],
        env={**os.environ, "POSTGRES_PASSWORD": password},
        text=True,
    ).strip()
    try:
        deadline = time.monotonic() + 60
        while subprocess.call(["docker", "exec", container, "pg_isready", "-q", "-h", "127.0.0.1", "-U", "postgres"]):
            if time.monotonic() > deadline:
                raise TimeoutError("PostgreSQL startup")
            time.sleep(0.25)
        monkeypatch.setattr(
            settings(), "database_url", f"postgresql+psycopg://postgres:{password}@/postgres?host={socket}"
        )
        db.reset_engine()
        assert db.engine().dialect.name == "postgresql"
        yield
    finally:
        db.reset_engine()
        subprocess.run(["docker", "rm", "-f", container], check=True)


def test_native_capability_states(client, headers, monkeypatch, tmp_path):
    from sprezzatura.worker import CATALOGUE_SHA256, encode

    monkeypatch.setattr(settings(), "native_only", True)
    monkeypatch.setenv("STUDIO_DATA_ROOT", str(tmp_path))
    monkeypatch.setattr(settings(), "data_root", tmp_path)
    monkeypatch.setattr(settings(), "engine_sha256", "b" * 64)
    monkeypatch.setattr(settings(), "engine_cuda_sha256", "c" * 64)
    monkeypatch.setattr(settings(), "engine_provider_sha256", "d" * 64)
    monkeypatch.setattr(settings(), "engine_online_fetch", True)
    monkeypatch.setattr(settings(), "engine_inference_cuda", False)
    root = tmp_path / "engine"
    root.mkdir(mode=0o700)
    pending = root / "pending"
    pending.mkdir(mode=0o700)

    def capabilities(status):
        response = client.get("/v1/capabilities", headers=headers)
        assert response.status_code == 200 and str(root) not in response.text and "e" * 64 not in response.text
        info = response.json()["engine"]
        assert info["worker_status"] == status and info["release_qualified"] is False
        return info

    capabilities("UNKNOWN")
    runtime = pending / "runtime.json"
    identity = {
        "schema": "sprezzatura-queue-runtime-v1",
        "binary_sha256": settings().engine_sha256,
        "catalogue_sha256": CATALOGUE_SHA256,
        "online_fetch_compiled": False,
        "cuda_probe_sha256": "f" * 64,
        "policy": {
            "provider_sha256": "d" * 64,
            "checkpoints": ["e" * 64],
            "inference_cuda": True,
            "online_fetch": True,
        },
    }
    runtime.write_bytes(encode(identity))
    info = capabilities("OFFLINE")
    assert info["cuda_authorized"] and info["cuda_probe_succeeded"] and not info["cuda_probe_matches"]
    assert not info["online_fetch_authorized"] and not info["cuda_slim_authorized"]
    assert info["provider_identity_matches"] and info["inference_authorized"] and not info["inference_cuda_authorized"]
    fd = os.open(pending, os.O_DIRECTORY | os.O_RDONLY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        identity.update(online_fetch_compiled=True, cuda_probe_sha256=settings().engine_cuda_sha256)
        runtime.write_bytes(encode(identity))
        info = capabilities("ONLINE")
        assert info["cuda_probe_matches"] and info["online_fetch_authorized"]
        (pending / "STOP").touch()
        capabilities("DRAINING")
        runtime.write_bytes(encode({**identity, "online_fetch_compiled": 1}))
        capabilities("UNKNOWN")
    finally:
        os.close(fd)


def test_active_attempt_events_and_stop(client, project_id, monkeypatch, tmp_path):
    """Simulate a claimed assignment with a writer paused halfway through a line."""
    from sprezzatura.worker import CATALOGUE_SHA256, Controls, digest, encode
    from studio_api.audit import audit
    from studio_api.db import SessionLocal
    from studio_api.models import Membership, Project
    from studio_api.services.engine import project_dir, queue

    monkeypatch.setenv("STUDIO_DATA_ROOT", str(tmp_path))
    monkeypatch.setattr(settings(), "data_root", tmp_path)
    monkeypatch.setattr(settings(), "dev_admin", False)
    monkeypatch.setattr(settings(), "engine_sha256", "b" * 64)
    root = tmp_path / "engine"
    pending = root / "pending"
    for directory in (root, pending, pending / "inbox", pending / "claimed"):
        directory.mkdir(mode=0o700)
    runtime = pending / "runtime.json"
    identity = {
        "schema": "sprezzatura-queue-runtime-v1",
        "binary_sha256": settings().engine_sha256,
        "catalogue_sha256": CATALOGUE_SHA256,
        "online_fetch_compiled": True,
    }
    runtime.write_bytes(encode(identity))
    run = project_dir(project_id) / ("a" * 32)
    work = run / "work"
    run.mkdir(mode=0o700)
    work.mkdir(mode=0o700)
    worker = queue()
    worker.submit(run, worker.prepare(run, "run", {}, None, Controls()))
    meta = json.loads((run / "current.json").read_bytes())
    attempt = meta["attempt_id"]
    with SessionLocal() as session:
        other = Project(slug="other", name="Other", created_by="operator")
        session.add(other)
        session.flush()
        other_id = other.id
        session.add(Membership(project_id=other_id, subject="operator", role="operator"))
        for role in ("viewer", "operator"):
            session.add(Membership(project_id=project_id, subject=role, role=role))
        audit(
            session,
            project_id=project_id,
            actor="operator",
            action="engine.submit",
            object_type="engine_run",
            object_id=run.name,
            detail=meta,
        )
        session.commit()
    path = {"project_id": project_id, "run_id": run.name}
    route = f"/v1/projects/{project_id}/engine/runs/{run.name}"
    events = route + f"/attempts/{attempt}/events"
    event_path = {**path, "attempt_id": attempt}
    viewer = {"X-Studio-User": "viewer"}
    operator = {"X-Studio-User": "operator"}
    stop = {"action": "stop", "expected_attempt_id": attempt}
    marker = work / (".stop-" + meta["assignment_sha256"])
    claim = pending / "claimed" / (attempt + ".json")
    (pending / "inbox" / claim.name).rename(claim)
    assert client.get(events, headers={"X-Studio-User": "outsider"}).status_code == 403
    denied = call(client, "engine_attempt_events", {"path": event_path}, user="outsider")
    assert denied["structuredContent"]["status"] == 403
    assert client.post(route, headers=viewer, json=stop).status_code == 403
    denied = call(client, "continue_engine_run", {"path": path, "body": stop}, user="viewer")
    assert denied["structuredContent"]["status"] == 403
    assert client.post(route.replace(project_id, other_id), headers=operator, json=stop).status_code == 404
    other_path = {**event_path, "project_id": other_id}
    denied = call(client, "engine_attempt_events", {"path": other_path}, user="operator")
    assert denied["structuredContent"]["status"] == 404
    runtime.write_bytes(encode({**identity, "binary_sha256": "d" * 64}))
    assert client.post(route, headers=operator, json=stop).status_code == 409
    assert not marker.exists()
    runtime.write_bytes(encode(identity))

    def page(cursor):
        query = {"cursor": cursor, "limit": 1}
        response = client.get(events, headers=viewer, params=query)
        assert response.status_code == 200 and "secret" not in response.text
        mirror = call(client, "engine_attempt_events", {"path": event_path, "query": query}, user="viewer")
        assert mirror["structuredContent"]["body"] == response.json()
        return response.json()

    log = work / (".events-" + meta["assignment_sha256"] + ".jsonl")
    first = b'{"event":"run.start","seq":0,"command":"/secret"}\n'
    log.write_bytes(first + b'{"event":"reco')
    start = page(0)
    assert start["status"] == "RUNNING" and not start["terminal"]
    assert start["events"][0]["seq"] == 0 and start["next_cursor"] == len(first)
    waiting = page(start["next_cursor"])
    assert waiting["events"] == [] and waiting["next_cursor"] == len(first)
    assert client.get(events, headers=viewer, params={"cursor": 1}).status_code == 422
    requested = client.post(route, headers=operator, json=stop)
    assert requested.status_code == 202 and requested.json()["status"] == "STOP_REQUESTED"
    repeated = call(client, "continue_engine_run", {"path": path, "body": stop}, user="operator")
    assert repeated["structuredContent"]["body"] == requested.json()
    assert marker.read_bytes() == b""
    active = client.get(route, headers=viewer).json()
    assert active["status"] == "RUNNING" and active["stop_requested"] and "exit_code" not in active

    with log.open("ab") as stream:
        stream.write(b'vered","seq":1,"stage":"field"}\n{"event":"error","seq":2,"message":"secret"}\n')
    recovered = page(waiting["next_cursor"])
    assert recovered["events"][0]["event"] == "recovered" and recovered["events"][0]["seq"] == 1
    result = pending / "results" / attempt
    result.mkdir(parents=True)
    failed = {
        "schema": "sprezzatura-queue-event-v1",
        "attempt_id": attempt,
        "assignment_sha256": meta["assignment_sha256"],
        "status": "FAILED",
        "exit_code": 1,
    }
    raw = encode({**failed, "error": "invalid solver /secret token=secret"})
    (result / "result.json").write_bytes(raw)
    (result / "event.json").write_bytes(encode({**failed, "result_sha256": digest(raw)}))
    last = page(recovered["next_cursor"])
    assert last["events"][0]["seq"] == 2 and last["next_cursor"] is None
    assert last["terminal"] and last["status"] == "FAILED" and last["diagnostic"]["field"] == "solver"
    final = client.post(route, headers=operator, json=stop).json()
    assert final["status"] == "FAILED" and final["exit_code"] == 1 and "secret" not in str(final)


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
    monkeypatch.setenv("STUDIO_DATA_ROOT", str(tmp_path))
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
    from sprezzatura.worker import QueueError

    with pytest.raises(QueueError, match="incompatible"):
        queue.check_runtime()
    runtime.write_bytes(original)
    schemas = {
        entry["name"]: Draft202012Validator(entry["outputSchema"])
        for entry in rpc(client, "tools/list")["result"]["tools"]
    }
    if settings().native_only:
        catalog = client.get("/v1/operations", headers=headers).json()
        discovered = call(client, "operations")["structuredContent"]
        schemas["operations"].validate(discovered)
        assert discovered["body"] == catalog
        assert {op["invocation"] for op in catalog["operations"]} == {
            "run",
            "sheets",
            "prepared build",
            "scroll run",
            "scroll merge",
            "scroll tiles",
            "scroll prepare",
            "scroll solve",
            "consensus",
            "classify-predicates",
            "orient-grid",
            "micrometre-mesh",
            "mesh-ct-chunks",
            "choose-human-seed",
            "save-cuts",
            "materialize-predictions",
            "mesh-store",
            "stream-triangles",
            "build-ranges",
            "query-ranges",
            "assemble-patches",
            "scroll site",
            "hash",
            "inspect",
            "verify-tifxyz",
            "plan",
            "scroll plan",
            "demo",
            "doctor",
            "wfrows",
            "fetch-zarr",
            "infer",
            "infer-tiles",
            "fibres",
            "winding",
            "prepare-chart",
            "split-charts",
            "recover-chart",
            "recover-tiles",
            "recover-field",
            "decimate-obj",
            "cut-handles",
            "build-pyramid",
            "tifxyz-guide",
            "field-topology",
            "solve-arrival",
            "query-uvw",
            "export-uvw",
            "export-lasagna",
            "split-afv",
            "export-afv",
            "split-fibres",
            "split-geometry",
            "calibrate-spiral",
            "correct-field",
            "export-spiral-crossings",
            "spiral-quality",
            "splice-turns",
            "audit-surface",
            "extract-range",
            "join-ranges",
            "cut-range",
            "extract-sheet",
            "resources inspect",
            "multi-turn",
            "reconstruct",
            "benchmark",
        }
        assert catalog["runtime_identity"]["binary_sha256"] == settings().engine_sha256
        info = client.get("/v1/capabilities", headers=headers).json()["engine"]
        schemas["capabilities"].validate(call(client, "capabilities")["structuredContent"])
        assert info["worker_status"] == "OFFLINE" and not info["release_qualified"]
        assert isinstance(info["online_fetch_compiled"], bool) and not info["online_fetch_authorized"]
        assert not info["cuda_probe_matches"]
        assert client.get("/readyz").status_code == 503
        assert client.get("/v1/recipes", headers=headers).status_code == 404
        unavailable = client.post(
            f"/v1/projects/{project_id}/imports", headers=headers, json={"mode": "prepared_assets", "name": "legacy"}
        )
        assert unavailable.status_code == 422 and unavailable.json()["error"]["code"] == "PREPARATION_UNAVAILABLE"
        assert process_imports(settings()) == 0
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
    with monkeypatch.context() as patch:
        from types import SimpleNamespace

        patch.setattr("studio_api.services.engine.shutil.disk_usage", lambda _: SimpleNamespace(free=0))
        refused = client.post(url + "/engine/runs", headers=headers, json=body)
        assert refused.status_code == 409 and refused.json()["error"]["code"] == "INSUFFICIENT_STORAGE"
    before = set(root.rglob("*"))
    runtime.write_text("{}")
    for _ in range(2):
        assert client.post(url + "/engine/runs", headers=headers, json=body).status_code >= 400
    runtime.write_bytes(original)
    assert not [p for p in set(root.rglob("*")) - before if p.is_file() or len(p.name) == 32]
    path = {"project_id": project_id}
    key = {"Idempotency-Key": "native-retry"}
    posted = call(client, "start_engine_run", {"path": path, "body": body, "headers": key})
    assert not posted["isError"], posted
    schemas["start_engine_run"].validate(posted["structuredContent"])
    run = posted["structuredContent"]["body"]["run_id"]
    route = url + "/engine/runs/" + run
    assert submissions == [client.get(route, headers=headers).json()["attempt_id"]]
    path["run_id"] = run
    reordered = {**body, "recipe": dict(reversed(recipe.items()))}
    retry = client.post(url + "/engine/runs", headers={**headers, **key}, json=reordered)
    assert len(submissions) == 1
    assert retry.status_code == 202 and retry.json()["run_id"] == run
    assert (
        client.post(url + "/engine/runs", headers={**headers, **key}, json={**body, "iterations": 1}).status_code == 409
    )
    assert len(list((root / "pending/inbox").glob("*.json"))) == 1

    def status():
        response = client.get(route, headers=headers).json()
        envelope = call(client, "get_engine_run", {"path": path})["structuredContent"]
        schemas["get_engine_run"].validate(envelope)
        assert envelope["body"] == response
        if "session_cursor" in response and response["command"] == "run":
            cursor = response["session_cursor"]
            assert cursor == response["result"]["session_cursor"]
            bad = {**cursor, "iterations": "0"}
            for change in ({"session_cursor": bad}, {"result": {**response["result"], "session_cursor": bad}}):
                assert not schemas["get_engine_run"].is_valid({**envelope, "body": {**response, **change}})
        return response

    assert status()["status"] == "QUEUED"

    def events(attempt, expected):
        after = 0
        items = []
        event_path = {**path, "attempt_id": attempt}
        while True:
            query = {"cursor": after, "limit": 2}
            page = client.get(route + f"/attempts/{attempt}/events", headers=headers, params=query)
            assert page.status_code == 200, page.text
            assert str(root) not in page.text
            result = page.json()
            mirror = call(client, "engine_attempt_events", {"path": event_path, "query": query})
            schemas["engine_attempt_events"].validate(mirror["structuredContent"])
            assert mirror["structuredContent"]["body"] == result
            assert result["status"] == expected
            items.extend(result["events"])
            if not result["next_cursor"]:
                break
            assert result["next_cursor"] > after
            after = result["next_cursor"]
            if expected == "QUEUED":
                break
        assert [item["seq"] for item in items] == list(range(len(items)))
        return items

    assert not events(status()["attempt_id"], "QUEUED")
    assert client.get(route + "/attempts/" + "0" * 32 + "/events", headers=headers).status_code == 404
    assert client.post(route, headers=headers, json={"action": "resume"}).status_code == 409
    assert tick(3)["status"] == "PAUSED"
    assert status()["result"]["status"] == "PAUSED"
    assert status()["exit_code"] == 3
    paused = status()["attempt_id"]
    assert events(paused, "PAUSED")[-1]["event"] == "run.end"
    logs_http = client.get(route + f"/attempts/{paused}/logs", headers=headers, params={"level": "INFO"})
    assert logs_http.status_code == 200 and str(root) not in logs_http.text
    logs_mcp = call(
        client,
        "engine_attempt_logs",
        {"path": {**path, "attempt_id": paused}, "query": {"level": "INFO"}},
    )
    schemas["engine_attempt_logs"].validate(logs_mcp["structuredContent"])
    assert logs_mcp["structuredContent"]["body"] == logs_http.json()
    report_http = client.get(route + f"/attempts/{paused}/report", headers=headers)
    assert report_http.status_code == 200 and str(root) not in report_http.text
    report_mcp = call(client, "engine_attempt_report", {"path": {**path, "attempt_id": paused}})
    schemas["engine_attempt_report"].validate(report_mcp["structuredContent"])
    assert report_mcp["structuredContent"]["body"] == report_http.json()
    assert report_http.json()["event_count"] >= 2
    from studio_api.services import idempotency

    begin = idempotency.begin

    def check_lock_order(*args):
        # A waiting continuation must leave the database writer available to the publisher.
        fd = os.open(next(root.glob("*/" + run + "/work")), os.O_RDONLY | os.O_DIRECTORY)
        try:
            with pytest.raises(BlockingIOError):
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        finally:
            os.close(fd)
        return begin(*args)

    with monkeypatch.context() as race:
        race.setattr(idempotency, "begin", check_lock_order)
        resume = client.post(route, headers={**headers, **key}, json={"action": "resume"})
    assert resume.status_code == 202
    replay = call(client, "continue_engine_run", {"path": path, "headers": key, "body": {"action": "resume"}})
    assert replay["structuredContent"]["body"] == resume.json()
    stop = {"action": "stop", "expected_attempt_id": resume.json()["attempt_id"]}
    assert client.post(route, headers=headers, json={"action": "stop"}).status_code == 422
    assert client.post(route, headers=headers, json={**stop, "expected_attempt_id": paused}).status_code == 409
    assert client.post(route, headers=headers, json={**stop, "iterations": 1}).status_code == 422
    assert client.post(route, headers=headers, json=stop).json()["status"] == "STOP_REQUESTED"
    again = call(client, "continue_engine_run", {"path": path, "body": stop})
    assert again["structuredContent"]["body"]["status"] == "STOP_REQUESTED"
    assert tick(3)["status"] == "PAUSED"
    assert status()["stop_requested"] and status()["result"]["reason"] == "stop"
    assert client.post(route, headers=headers, json=stop).json()["status"] == "PAUSED"
    assert client.post(route, headers=headers, json={"action": "resume"}).status_code == 202
    assert client.post(route, headers=headers, json=stop).status_code == 409
    assert tick()["status"] == "SUCCEEDED"
    assert status()["exit_code"] == 0 and not status()["stop_requested"]
    assert status()["result"]["status"] == "COMPLETE"
    assert events(paused, "PAUSED")[0]["event"] == "run.start"
    history = []
    params = {"limit": 1}
    while True:
        response = client.get(route + "/attempts", headers=headers, params=params)
        assert response.status_code == 200 and str(root) not in response.text
        page = response.json()
        assert (
            call(client, "list_engine_attempts", {"path": path, "query": params})["structuredContent"]["body"] == page
        )
        history.extend(item["attempt_id"] for item in page["attempts"])
        if page["next_cursor"] is None:
            break
        assert page["next_cursor"] not in history[:-1]
        params["cursor"] = page["next_cursor"]
    assert history == [status()["attempt_id"], stop["expected_attempt_id"], paused]
    assert client.get(route + "/attempts", headers=headers, params={"cursor": "0" * 32}).status_code == 422
    completed = events(status()["attempt_id"], "SUCCEEDED")
    assert any(event["event"] == "stage.end" for event in completed)
    steps = [e["done"] for e in completed if e["event"] == "progress" and e["stage"] == "field"]
    product = next(root.glob("*/" + run + "/work/product"))
    iterations = json.loads((product / "field/receipt.json").read_bytes())["result"]["iterations"]
    assert steps == list(range(1, iterations + 1))
    for relative in ["field/data/field.npy", "prepare/data/observed.npy"]:
        assert (product / relative).read_bytes() == (demo / "run" / relative).read_bytes()
    result = call(client, "continue_engine_run", {"path": path, "body": {"action": "verify", "chunk": 4}})
    assert not result["isError"], result
    assert tick()["status"] == "SUCCEEDED"
    checked = call(client, "get_engine_run", {"path": path})["structuredContent"]["body"]
    assert checked["result"]["streamed"]["global_converged"] is True, checked
    verification = events(checked["attempt_id"], "SUCCEEDED")
    assert verification[0]["event"] == "run.start"
    assert verification[-1]["event"] == "run.end" and verification[-1]["exit_code"] == 0
    mesh = product / "mesh/data/mesh.obj"
    assert checked["products"]["mesh.obj"] == hashlib.sha256(mesh.read_bytes()).hexdigest()
    assert client.get(route + "/products/mesh.obj", headers=headers).content == mesh.read_bytes()
    download = call(
        client, "download_engine_product", {"path": {**path, "name": "mesh.obj"}, "headers": {"Range": "bytes=1-12"}}
    )
    assert not download["isError"], download
    assert base64.b64decode(download["structuredContent"]["body_base64"]) == mesh.read_bytes()[1:13]
    assert client.get(route + "/products/recipe.json", headers=headers).status_code == 404
    manifest = product / "RUN.json"
    saved = manifest.read_bytes()
    retry_key = {"Idempotency-Key": "verify-again"}
    retry_body = {"action": "verify", "chunk": 4}
    queued = client.post(route, headers={**headers, **retry_key}, json=retry_body)
    assert queued.status_code == 202
    manifest.write_bytes(saved + b" ")
    assert tick(1)["status"] == "FAILED"
    assert client.get(route + "/products/mesh.obj", headers=headers).status_code == 409
    assert client.post(route, headers=headers, json=retry_body).status_code == 409
    manifest.write_bytes(saved)
    failed = status()
    assert failed["verification_refused"]
    assert failed["diagnostic"]["category"] == "manifest_mismatch"
    assert failed["diagnostic"]["field"] == "manifest_sha256"
    assert "chunk" not in failed["diagnostic"]["hint"]
    assert call(client, "get_engine_run", {"path": path})["structuredContent"]["body"] == failed
    assert not events(failed["attempt_id"], "FAILED")
    assert failed["status"] == "FAILED" and failed["attempt_id"] == queued.json()["attempt_id"]
    assert failed["publication_attempt_id"] == checked["attempt_id"]
    assert failed["products"] == checked["products"] and "result" not in failed
    assert client.get(route + "/products/mesh.obj", headers=headers).content == mesh.read_bytes()
    replay = call(client, "continue_engine_run", {"path": path, "body": retry_body, "headers": retry_key})
    assert replay["structuredContent"]["body"] == queued.json()
    assert tick()["status"] == "IDLE"
    current = product.parent.parent / "current.json"
    failed_current = current.read_bytes()
    assert client.post(route, headers=headers, json=retry_body).status_code == 202
    assert tick()["status"] == "SUCCEEDED"
    checked = status()
    assert checked["products"] == failed["products"] and "publication_attempt_id" not in checked
    # A residual failure is also FAILED/1, but it must invalidate the publication.
    failure = root / "pending/results" / queued.json()["attempt_id"]
    event = json.loads((failure / "event.json").read_bytes())
    record = json.loads((failure / "result.json").read_bytes())
    record.pop("verification_refused", None)
    record["error"] = "streamed global residual exceeded tolerance"
    raw = json.dumps(record).encode()
    event["result_sha256"] = hashlib.sha256(raw).hexdigest()
    (failure / "result.json").write_bytes(raw)
    (failure / "event.json").write_text(json.dumps(event))
    saved_current = current.read_bytes()
    current.write_bytes(failed_current)
    assert status()["status"] == "FAILED" and "products" not in status()
    assert client.get(route + "/products/mesh.obj", headers=headers).status_code == 404
    current.write_bytes(saved_current)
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

    # Interrupt the producer after database commit but before the atomic move.
    from studio_api.db import SessionLocal
    from studio_api.models import IdempotencyRecord
    from studio_api.services.engine import OUTBOX, intent_digest, reconcile

    with SessionLocal() as fresh:
        broken = IdempotencyRecord(
            scope=OUTBOX,
            key="e" * 32,
            resource_id="unrelated-project",
            response_code=202,
            request_digest=intent_digest({}),
            response={},
        )
        fresh.add(broken)
        fresh.commit()

    def interrupt(*args):
        raise OSError("interrupted publication")

    recovery_headers = {**headers, "Idempotency-Key": "crash-after-commit"}
    recovery_body = {**body, "recipe": {**recipe, "ct": "ct.npy"}}
    with monkeypatch.context() as fault:
        fault.setattr("sprezzatura.worker._publish", interrupt)
        failed = client.post(url + "/engine/runs", headers=recovery_headers, json=recovery_body)
        assert failed.status_code == 503, failed.text
    assert tick()["status"] == "IDLE"
    with SessionLocal() as fresh:
        reconcile(fresh)
        reconcile(fresh)
        assert fresh.get(IdempotencyRecord, broken.id) is not None
    retry = client.post(url + "/engine/runs", headers=recovery_headers, json=recovery_body)
    assert retry.status_code == 202, retry.text
    assert tick(3)["status"] == "PAUSED"
    assert tick()["status"] == "IDLE"
    recovered = client.get(url + "/engine/runs/" + retry.json()["run_id"], headers=headers).json()
    assert recovered["attempt_id"] == retry.json()["attempt_id"]
    assert recovered["status"] == "PAUSED"

    continuation = url + "/engine/runs/" + retry.json()["run_id"]
    with monkeypatch.context() as fault:
        fault.setattr("sprezzatura.worker._publish", interrupt)
        assert client.post(continuation, headers=recovery_headers, json={"action": "resume"}).status_code == 503
    with monkeypatch.context() as race:
        # Simulate the first read racing the commit that made the key visible.
        reads = []

        def miss_first(*args):
            reads.append(True)
            if len(reads) > 1:
                reconcile(*args)

        race.setattr("studio_api.services.engine.reconcile", miss_first)
        assert client.post(continuation, headers=recovery_headers, json={"action": "resume"}).status_code == 202
    assert tick()["status"] == "SUCCEEDED"
    assert tick()["status"] == "IDLE"

    cases = []

    def submit(operation, config, inputs=None, expected=0, **extra):
        from sprezzatura import workflow

        payload = {"operation": operation, "recipe": config, "inputs": inputs or {"ct.npy": revision}, **extra}
        start = client.post(
            url + "/engine/runs",
            headers=headers,
            json=payload,
        )
        assert start.status_code == 202, start.text
        endpoint = url + "/engine/runs/" + start.json()["run_id"]
        assert submissions[-1] == start.json()["attempt_id"]
        tick(expected)
        state = client.get(endpoint, headers=headers).json()
        assert state["status"] == ("PAUSED" if expected == 3 else "SUCCEEDED"), (operation, state)
        mcp = call(client, "start_engine_run", {"path": {"project_id": project_id}, "body": payload})
        assert not mcp["isError"], mcp
        other = mcp["structuredContent"]["body"]["run_id"]
        tick(expected)
        assert client.get(url + "/engine/runs/" + other, headers=headers).json()["status"] == state["status"]
        work = next(root.glob("*/" + state["run_id"] + "/work"))
        reference_work = tmp_path / ("reference-" + state["run_id"])
        reference_work.mkdir()
        for name in payload["inputs"]:
            stage = "field" if name == "field.npy" else "prepare"
            src = demo / name if name == "ct.npy" else demo / "run" / stage / "data" / name
            shutil.copyfile(src, reference_work / name)
        (reference_work / "recipe.json").write_text(json.dumps(config))
        if "source" in extra:
            (reference_work / "source.json").write_text(json.dumps(extra["source"]))
        args = [*operation.split(), "--config", str(reference_work / "recipe.json")]
        if operation == "prepared build":
            args.extend(["--engine", "native"])
        if "iterations" in extra:
            args.extend(
                [
                    "--sweeps" if operation in ("scroll run", "scroll solve") else "--iterations",
                    str(extra["iterations"]),
                ]
            )
        if "keep_sweeps" in extra:
            args.extend(["--keep-sweeps", str(extra["keep_sweeps"])])
            assert state["controls"]["keep_sweeps"] == extra["keep_sweeps"]
        direct = tmp_path / ("cli-" + state["run_id"])
        sdk = tmp_path / ("sdk-" + state["run_id"])
        # Workflow starts report a pause in JSON. Queue workers additionally exit 3.
        report = execute(*args, "--output", direct)
        result = workflow.run_words([*args, "--output", str(sdk)])
        assert result.code == 0, result
        if expected == 3:
            assert report["status"] == result.data["status"] == "PAUSED"

        def products(folder):
            return {
                str(p.relative_to(folder)): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in folder.rglob("*")
                if p.suffix in {".npy", ".obj", ".bin", ".tif", ".rows"} and p.is_file()
            }

        reference = products(direct)
        assert reference, (operation, list(direct.rglob("*"))[:20])
        for product_path in (sdk, work / "product", next(root.glob("*/" + other + "/work/product"))):
            assert products(product_path) == reference, operation
        # Every published byte comes from a committed stage or the final sweep.
        solver = direct / "solve" if operation == "scroll run" else direct
        seal = solver / "complete/receipt.json"
        final_field = None
        if operation in ("scroll run", "scroll solve") and seal.is_file():
            solution = json.loads(seal.read_bytes())
            assert solution["global_converged"]
            final_field = (solver / solution["field"]).relative_to(direct).as_posix()
            assert reference[final_field] == solution["field_sha256"]
        allowed = {
            name: digest
            for name, digest in reference.items()
            if not name.endswith((".bin", ".rows")) and (not re.search(r"(^|/)sweep-", name) or name == final_field)
        }
        for file in direct.rglob("tifxyz/*.json"):
            assert file.name in ("meta.json", "VERIFIED.json")
            allowed[file.relative_to(direct).as_posix()] = hashlib.sha256(file.read_bytes()).hexdigest()
        rows = {}
        cursor = None
        while True:
            params = {"limit": 7}
            if cursor:
                params["cursor"] = cursor
            listing = client.get(endpoint + "/products", headers=headers, params=params)
            assert listing.status_code == 200, listing.text
            page = listing.json()
            request_path = {"project_id": project_id, "run_id": state["run_id"]}
            mirror = call(client, "list_engine_products", {"path": request_path, "query": params})
            assert mirror["structuredContent"]["body"] == page
            assert page["attempt_id"] == state["attempt_id"]
            assert page["partial"] == bool(expected)
            for item in page["items"]:
                name = item["name"]
                assert name not in rows
                # Only the preparation mask owns the short name.
                relative = "prepare/data/observed.npy" if name == "observed.npy" else name.replace("~", "/")
                if "/" not in relative:
                    (relative,) = (p for p in allowed if re.fullmatch(r"[^/]+/data/" + re.escape(name), p))
                assert item["sha256"] == allowed[relative]
                assert item["bytes"] == (direct / relative).stat().st_size
                parts = relative.split("/")
                stage = "solve" if relative == final_field else "prepare"
                if "data" in parts:
                    stage = parts[parts.index("data") - 1]
                assert item["stage"] == stage
                rows[name] = item["sha256"]
                assert state["products"][name] == item["sha256"]
                data = client.get(endpoint + "/products/" + name, headers=headers)
                assert data.status_code == 200 and len(data.content) == item["bytes"]
                assert hashlib.sha256(data.content).hexdigest() == rows[name]
                for bounds in ({}, {"Range": "bytes=1-12"}):
                    reply = call(
                        client, "download_engine_product", {"path": {**request_path, "name": name}, "headers": bounds}
                    )
                    expected_data = data.content[1:13] if bounds else data.content
                    assert base64.b64decode(reply["structuredContent"]["body_base64"]) == expected_data
                    if bounds:
                        part = client.get(endpoint + "/products/" + name, headers={**headers, **bounds})
                        assert part.status_code == 206 and part.content == expected_data
            cursor = page["next_cursor"]
            if not cursor:
                break
        assert sorted(rows.values()) == sorted(allowed.values()), operation
        for hidden in ("records.bin", "prepare~data~problem.rows", "recipe.json", "RUN.json", "..~recipe.json"):
            assert client.get(endpoint + "/products/" + hidden, headers=headers).status_code == 404
        cases.append({**payload, "inputs": list(payload["inputs"]), "status": state["status"], "hashes": reference})
        return endpoint

    recipe["ct"] = "ct.npy"
    recipe["grid"]["origin_xyz"] = [0, 0, 0]
    submit("run", recipe)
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
    volume_job = submit("scroll run", volume, iterations=0, source=source, expected=3, keep_sweeps=1)
    before = client.get(volume_job, headers=headers).json()
    invalid_retention = {"action": "resume", "keep_sweeps": 0}
    assert client.post(volume_job, headers=headers, json=invalid_retention).status_code == 422
    request_path = {"project_id": project_id, "run_id": before["run_id"]}
    reply = call(client, "continue_engine_run", {"path": request_path, "body": invalid_retention})
    assert reply["isError"] and client.get(volume_job, headers=headers).json() == before
    assert tick()["status"] == "IDLE"
    published = {}
    for again in (False, True):
        assert client.post(volume_job, headers=headers, json={"action": "resume"}).status_code == 202
        assert tick()["status"] == "SUCCEEDED"
        state = client.get(volume_job, headers=headers).json()
        output = next(root.glob("*/" + state["run_id"])) / "work/product"
        solve = output / "solve"
        verified = execute("scroll", "verify", "--output", solve, "--config", output / "prepare/complete/solve.json")
        assert verified == json.loads((solve / "complete/receipt.json").read_bytes())
        assert verified["global_converged"]
        assert state["products"]["solve~" + verified["field"].replace("/", "~")] == verified["field_sha256"]
        if again:
            assert state["products"] == published
        else:
            published = state["products"]
            assert "products~mesh~data~mesh.obj" in published
            (output / "products/SHEETS.json").write_text("{}")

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

    def refuse(endpoint, request):
        before = client.get(endpoint, headers=headers).json()
        attempts = client.get(endpoint + "/attempts", headers=headers).json()
        folder = next(root.glob("*/" + before["run_id"]))
        files = set(folder.rglob("*"))
        assert client.post(endpoint, headers=headers, json=request).status_code == 422
        path = {"project_id": project_id, "run_id": before["run_id"]}
        reply = call(client, "continue_engine_run", {"path": path, "body": request})
        assert reply["structuredContent"]["status"] == 422
        assert client.get(endpoint, headers=headers).json() == before
        assert client.get(endpoint + "/attempts", headers=headers).json() == attempts
        assert set(folder.rglob("*")) == files
        assert tick()["status"] == "IDLE"

    for stage in ("mesh", "flatten", "render"):
        refuse(session, {"action": "resume", "until": stage})
    for step in ({"action": "resume", "iterations": 3}, {"action": "verify"}, {"action": "resume", "until": "prepare"}):
        assert client.post(session, headers=headers, json=step).status_code == 202
        assert tick(3)["status"] == "PAUSED"
        assert client.get(session, headers=headers).json()["session_cursor"]["iterations"] == 3
        refuse(session, {"action": "resume", "until": "field", "iterations": 1})
    assert client.post(session, headers=headers, json={"action": "resume", "until": "field"}).status_code == 202
    assert tick()["status"] == "SUCCEEDED"
    assert client.get(session, headers=headers).json()["result"]["last_stage"] == "field"
    for stage in ("mesh", "flatten", "render"):
        refuse(session, {"action": "resume", "until": stage})
    for action in ("resume", "verify"):
        assert client.post(session, headers=headers, json={"action": action}).status_code == 202
        assert tick()["status"] == "SUCCEEDED"
    sweep = submit(
        "scroll solve", {**prepared, "solver": {"method": "schwarz", "maxiter": 1000}}, bindings, keep_sweeps=2
    )
    assert client.post(sweep, headers=headers, json={"action": "resume", "keep_sweeps": 0}).status_code == 422
    assert client.post(sweep, headers=headers, json={"action": "resume", "keep_sweeps": 1}).status_code == 202
    assert tick()["status"] == "SUCCEEDED"
    assert client.post(sweep, headers=headers, json={"action": "verify", "chunk": 4}).status_code == 422
    assert client.post(sweep, headers=headers, json={"action": "verify"}).status_code == 202
    assert tick()["status"] == "SUCCEEDED"
    refuse(sweep, {"action": "resume", "iterations": 0})
    checked = client.get(sweep, headers=headers).json()
    sweep_receipt = next(root.glob("*/" + checked["run_id"])) / "work/product/receipt.json"
    saved = sweep_receipt.read_bytes()
    assert client.post(sweep, headers=headers, json={"action": "verify"}).status_code == 202
    sweep_receipt.write_bytes(saved + b" ")
    assert tick(1)["status"] == "FAILED"
    sweep_receipt.write_bytes(saved)
    failed = client.get(sweep, headers=headers).json()
    assert failed["verification_refused"] and "result" not in failed
    assert failed["sweep_cursor"] == checked["result"]["sweeps"] > 0
    refuse(sweep, {"action": "resume", "iterations": failed["sweep_cursor"] - 1})
    retry = {"action": "resume", "iterations": failed["sweep_cursor"]}
    assert client.post(sweep, headers=headers, json=retry).status_code == 202
    assert tick()["status"] == "SUCCEEDED"
    assert client.get(sweep, headers=headers).json()["products"] == checked["products"]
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
    field_input = {"field.npy": bind("field", "field")}
    endpoint = submit("scroll merge", merge, field_input)
    merged = client.get(endpoint, headers=headers).json()
    assert merged["result"]["last_stage"] == "field"
    assert client.post(endpoint, headers=headers, json={"action": "resume", "iterations": 1}).status_code == 422
    assert client.post(endpoint, headers=headers, json={"action": "resume", "until": "prepare"}).status_code == 422
    assert client.post(endpoint, headers=headers, json={"action": "verify", "chunk": 1}).status_code == 422
    assert client.get(endpoint, headers=headers).json() == merged
    alien = next(root.glob("*/" + merged["run_id"])) / "work/product/prepare"
    (alien / "data").mkdir(parents=True)
    (alien / "data/target.npy").write_bytes(b"foreign stage")
    (alien / "COMMITTED").touch()
    for action in ("verify", "resume"):
        assert client.post(endpoint, headers=headers, json={"action": action}).status_code == 202
        assert tick()["status"] == "SUCCEEDED"
        assert client.get(endpoint, headers=headers).json()["products"] == merged["products"]
        assert client.get(endpoint + "/products/target.npy", headers=headers).status_code == 404
    resident = {**recipe, "solver": {"mode": "resident"}}
    assert client.post(url + "/engine/runs", headers=headers, json={**body, "recipe": resident}).status_code == 422
    assert tick()["status"] == "IDLE"
    assert len({case["operation"] for case in cases}) == 8
    if os.environ.get("STUDIO_PILOT_CASES"):
        with Path(os.environ["STUDIO_PILOT_CASES"]).open("x") as stream:
            json.dump(cases, stream)

    alias = submit("run", merge, field_input)
    for size in (1, 65536):
        refuse(alias, {"action": "verify", "chunk": size})
    assert client.post(alias, headers=headers, json={"action": "verify"}).status_code == 202
    assert tick()["status"] == "SUCCEEDED"

    # Keep the stage digest valid so verification reaches the numerical check.
    start = url + "/engine/runs"
    from test_coverage import registered

    incoming = settings().import_root_paths[-1]
    rows = incoming / "sample.rows"
    rows.write_text("WFROWS1 1 1 2 1 1\n0 0\n1 1 2 0 -1 1 1\n")
    binding = {rows.name: registered(client, headers, project_id, rows, None)}
    solve_rows = {"schema": "wfrows-v1", "action": "solve", "input": rows.name, "iterations": 0}
    queued = client.post(start, headers=headers, json={"operation": "wfrows", "recipe": solve_rows, "inputs": binding})
    assert queued.status_code == 202, queued.text
    assert tick()["status"] == "SUCCEEDED"
    parent = queued.json()["run_id"]
    prior = client.get(start + "/" + parent, headers=headers).json()
    assert prior["session_sha256"] and not prior["products"]
    continuation = {
        "operation": "wfrows",
        "recipe": {**solve_rows, "action": "resume", "session": "prior", "iterations": 1},
        "inputs": {**binding, "prior": "wfrows:" + parent},
    }
    resumed = call(client, "start_engine_run", {"path": {"project_id": project_id}, "body": continuation})
    assert not resumed["isError"], resumed
    assert tick()["status"] == "SUCCEEDED"
    child = resumed["structuredContent"]["body"]["run_id"]
    assert client.get(start + "/" + child, headers=headers).json()["session_sha256"] != prior["session_sha256"]
    session = next(root.glob("*/" + parent + "/work/product/data/session"))
    (session / "extra").write_bytes(b"altered")
    assert client.post(start, headers=headers, json=continuation).status_code == 422
    assert tick()["status"] == "IDLE"
    zero = incoming / "zero.npy"
    np.save(zero, np.zeros_like(np.load(demo / "run/prepare/data/target.npy")))
    zero_inputs = {**bindings, "target.npy": registered(client, headers, project_id, zero, None)}
    zero_recipe = {**prepared, "solver": {"method": "schwarz", "maxiter": 1000}}
    zero_config = {
        **zero_recipe,
        "observations": {
            **{key: str(demo / "run/prepare/data" / name) for key, name in observations.items()},
            "target": str(zero),
        },
    }
    config_file = tmp_path / "zero.json"
    config_file.write_text(json.dumps(zero_config))
    direct = tmp_path / "zero-solve"
    execute("scroll", "solve", "--config", config_file, "--output", direct)
    seal = json.loads((direct / "complete/receipt.json").read_bytes())
    assert seal["sweeps"] == 0 and seal["global_converged"]
    zero_job = client.post(
        start, headers=headers, json={"operation": "scroll solve", "recipe": zero_recipe, "inputs": zero_inputs}
    )
    assert zero_job.status_code == 202 and tick()["status"] == "SUCCEEDED"
    listing = client.get(start + "/" + zero_job.json()["run_id"] + "/products", headers=headers).json()
    assert listing["items"] == [
        {
            "name": "sweep-0~field.npy",
            "format": "npy",
            "stage": "solve",
            "bytes": (direct / seal["field"]).stat().st_size,
            "sha256": seal["field_sha256"],
        }
    ]
    zarr = incoming / "ct.zarr"
    zarr.mkdir()
    scan = np.load(demo / "ct.npy")
    (zarr / ".zarray").write_text(
        json.dumps(
            {
                "zarr_format": 2,
                "shape": scan.shape,
                "chunks": scan.shape,
                "dtype": scan.dtype.str,
                "compressor": None,
                "filters": None,
                "order": "C",
                "fill_value": 0,
            }
        )
    )
    chunk = zarr / "0.0.0"
    chunk.write_bytes(scan.tobytes())
    bundle = registered(client, headers, project_id, zarr, None)
    tree_body = {"recipe": {**recipe, "ct": "ct.zarr"}, "inputs": {"ct.zarr": bundle}}
    created = client.post(start, headers=headers, json=tree_body)
    assert created.status_code == 202, created.text
    chunk.write_bytes(bytes(scan.nbytes))
    assert client.post(start, headers=headers, json=tree_body).status_code == 422
    chunk.unlink()
    chunk.symlink_to(demo / "ct.npy")
    assert client.post(start, headers=headers, json=tree_body).status_code == 422
    assert tick()["status"] == "SUCCEEDED"
    endpoint = start + "/" + created.json()["run_id"]
    field = client.get(endpoint + "/products/field.npy", headers=headers)
    assert field.content == (demo / "run/field/data/field.npy").read_bytes()
    chunk.unlink()
    chunk.write_bytes(scan.tobytes())
    tree = incoming / "one-member"
    tree.mkdir()
    content = b"x" * 67
    (tree / "x").write_bytes(content)
    ref = registered(client, headers, project_id, tree, None)
    shutil.rmtree(tree)
    tree.write_bytes(b"x\0" + hashlib.sha256(content).hexdigest().encode() + b"\n")
    changed = {"operation": "hash", "recipe": {"source": "input.bin"}, "inputs": {"input.bin": ref}}
    assert client.post(start, headers=headers, json=changed).status_code == 422
    assert client.post(f"{url}/revisions/{ref}/verify", headers=headers).json()["status"] == "MISMATCH"
    file_ref = registered(client, headers, project_id, tree, None)
    tree.unlink()
    tree.mkdir()
    (tree / "x").write_bytes(content)
    changed["inputs"]["input.bin"] = file_ref
    assert client.post(start, headers=headers, json=changed).status_code == 422
    assert client.post(f"{url}/revisions/{file_ref}/verify", headers=headers).json()["status"] == "MISMATCH"
    assert tick()["status"] == "IDLE"
    for reserved in ("product", "../ct.zarr", "recipe.json", "source.json", "STOP"):
        assert client.post(start, headers=headers, json={**tree_body, "inputs": {reserved: bundle}}).status_code == 422
    with monkeypatch.context() as patch:
        block = os.statvfs(root).f_frsize
        # The directory and its two files fit; the member inventory does not.
        patch.setattr("studio_api.services.engine.shutil.disk_usage", lambda _: SimpleNamespace(free=3 * block))
        assert client.post(start, headers=headers, json=tree_body).status_code == 409
        names = {f"x{i:0127d}": ref for i in range(64)}
        patch.setattr("studio_api.services.engine.shutil.disk_usage", lambda _: SimpleNamespace(free=192 * block))
        assert client.post(start, headers=headers, json={**tree_body, "inputs": names}).status_code == 409
        assert tick()["status"] == "IDLE"

    tifxyz = shutil.copytree(demo / "run/render/data/tifxyz", incoming / "tifxyz")
    tif_recipe = {k: v for k, v in recipe.items() if k not in ("solver", "surface")}
    tif_recipe.update(tifxyz="tifxyz", surface={"offsets_um": [0]})
    tif_revision = registered(client, headers, project_id, tifxyz, None)
    stop_tree = {"recipe": {**tif_recipe, "tifxyz": "STOP"}, "inputs": {"ct.npy": revision, "STOP": tif_revision}}
    assert client.post(start, headers=headers, json=stop_tree).status_code == 422
    rejected = call(client, "start_engine_run", {"path": {"project_id": project_id}, "body": stop_tree})
    assert rejected["structuredContent"]["status"] == 422 and tick()["status"] == "IDLE"
    inputs = {"ct.npy": revision, "tifxyz": tif_revision}
    scheduled = call(
        client,
        "start_engine_run",
        {
            "path": {"project_id": project_id},
            "body": {"recipe": tif_recipe, "inputs": inputs},
        },
    )
    assert not scheduled["isError"], scheduled
    assert tick()["status"] == "SUCCEEDED"
    endpoint = start + "/" + scheduled["structuredContent"]["body"]["run_id"]
    assert (
        client.get(endpoint + "/products/render~data~tifxyz~x.tif", headers=headers).content
        == (tifxyz / "x.tif").read_bytes()
    )
    assert tick()["status"] == "IDLE"

    z, angle = np.indices((5, 8))
    theta = angle * (np.pi / 4)
    np.save(incoming / "xyz.npy", np.stack((np.cos(theta), np.sin(theta), z), axis=-1))
    np.save(incoming / "mask.npy", np.ones(z.shape))
    quality = {
        "operation": "spiral-quality",
        "recipe": {
            "umbilicus": [[0, 0, -1], [0, 0, 10]],
            "z_step_um": 1,
            "turns": [{"turn": 0, "xyz": "xyz.npy", "mask": "mask.npy"}],
        },
        "inputs": {
            name: registered(client, headers, project_id, incoming / name, None) for name in ("xyz.npy", "mask.npy")
        },
    }
    created = client.post(start, headers=headers, json=quality)
    assert created.status_code == 202 and tick()["status"] == "SUCCEEDED"
    endpoint = start + "/" + created.json()["run_id"]
    state = client.get(endpoint, headers=headers).json()
    name = "data~SPIRAL-QUALITY.json"
    report = client.get(endpoint + "/products/" + name, headers=headers)
    assert report.status_code == 200 and report.json() == state["result"]
    assert state["products"] == {name: hashlib.sha256(report.content).hexdigest()}
    assert report.json()["sources"] == {
        key: hashlib.sha256((incoming / key).read_bytes()).hexdigest() for key in quality["inputs"]
    }

    spiral = incoming / "spiral"
    subprocess.run([binary.parent / "engine/tests/workflow_turn_test", "--fixture", spiral], check=True)
    stitched = json.loads((spiral / "sheets.json").read_bytes())
    stitched["stitch"] = {"tolerance_um": 0.2}
    config_file = spiral / "stitched.json"
    config_file.write_text(json.dumps(stitched))
    stitched_ref = tmp_path / "stitched-direct"
    execute("sheets", "--config", config_file, "--output", stitched_ref)
    files = {name: registered(client, headers, project_id, spiral / name, None) for name in ("field.npy", "ct.npy")}
    direct = json.loads((spiral / "sheets.json").read_bytes())
    direct["surface"]["slab_cells"] = 1
    created = client.post(start, headers=headers, json={"operation": "sheets", "recipe": direct, "inputs": files})
    assert created.status_code == 202 and tick()["status"] == "SUCCEEDED"
    endpoint = start + "/" + created.json()["run_id"]
    published = client.get(endpoint, headers=headers).json()["products"]
    output = next(root.glob("*/" + created.json()["run_id"])) / "work/product"
    shutil.copytree(output / "sheet-0000", output / "source", dirs_exist_ok=True)
    assert client.post(endpoint, headers=headers, json={"action": "resume"}).status_code == 202
    assert tick()["status"] == "SUCCEEDED"
    assert client.get(endpoint, headers=headers).json()["products"] == published
    assert client.get(endpoint + "/products/source~mesh~data~mesh.obj", headers=headers).status_code == 404
    payload = {"operation": "sheets", "recipe": stitched, "inputs": files}
    created = client.post(start, headers=headers, json=payload)
    assert created.status_code == 202
    joined_id = created.json()["run_id"]
    endpoint = f"{start}/{joined_id}"
    for resume_join in (False, True):
        if resume_join:
            assert client.post(endpoint, headers=headers, json={"action": "resume"}).status_code == 202
        assert tick()["status"] == "SUCCEEDED"
        joined = client.get(endpoint, headers=headers).json()
        assert joined["result"]["stitch"]["seam_faces"] == 8
        delivered = tmp_path / f"delivered-{resume_join}"
        for file in (stitched_ref / "complete/stitched").rglob("*"):
            if not file.is_file() or file.name == "stitch.json":
                continue
            name = file.relative_to(stitched_ref).as_posix().replace("/", "~")
            expected = file.read_bytes()
            assert joined["products"][name] == hashlib.sha256(expected).hexdigest()
            response = client.get(endpoint + "/products/" + name, headers=headers)
            assert response.status_code == 200 and response.content == expected
            target = delivered / file.relative_to(stitched_ref / "complete/stitched")
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(response.content)
            args = {"path": {"project_id": project_id, "run_id": joined_id, "name": name}}
            part = call(client, "download_engine_product", {**args, "headers": {"Range": "bytes=1-12"}})
            assert base64.b64decode(part["structuredContent"]["body_base64"]) == expected[1:13]
        execute("verify-tifxyz", "--source", delivered / "tifxyz")
    with monkeypatch.context() as patch:
        patch.setattr(settings(), "dev_admin", False)
        assert call(client, "download_engine_product", args, user="outsider")["structuredContent"]["status"] == 403
        assert client.get(endpoint + "/products/" + name, headers={"X-Studio-User": "outsider"}).status_code == 403
    mesh = next(root.glob("*/" + joined_id)) / "work/product/complete/stitched/mesh.obj"
    mesh.write_bytes(mesh.read_bytes()[:-1])
    assert client.get(endpoint + "/products", headers=headers).status_code == 409

    reduced = incoming / "reduced"
    generator = binary.parent / "engine/tests/workflow_winding_import_test"
    subprocess.run([generator, "--reduced-fixture", reduced], check=True)
    config = json.loads((reduced / "source.json").read_bytes())
    files = {
        name: registered(client, headers, project_id, reduced / name, None)
        for name in ("winding_tiles.json", "tiles", "pairs.bin")
    }
    request = {"operation": "scroll prepare", "recipe": config, "inputs": files}
    unused = {**request, "inputs": {**files, "unused.json": files["winding_tiles.json"]}}
    assert client.post(start, headers=headers, json=unused).status_code == 422
    rejected = call(client, "start_engine_run", {"path": {"project_id": project_id}, "body": unused})
    assert rejected["structuredContent"]["status"] == 422
    assert tick()["status"] == "IDLE"
    assert client.post(start, headers=headers, json=request).status_code == 202
    assert tick()["status"] == "SUCCEEDED"

    paged = incoming / "paged"
    subprocess.run([generator, "--paged-fixture", paged], check=True)
    direct = tmp_path / "paged-direct"
    execute("scroll", "prepare", "--config", paged / "source.json", "--output", direct)
    config = json.loads((paged / "source.json").read_bytes())
    config["winding_manifest"] = "paged/winding_tiles.json"
    config["fibres"]["fibre_pairs"] = "paged/pairs.bin"
    paged_revision = registered(client, headers, project_id, paged, None)
    payload = {"operation": "scroll prepare", "recipe": config, "inputs": {"paged": paged_revision}}
    other = client.post("/v1/projects", headers=headers, json={"name": "Other", "slug": "other-paged"}).json()
    denied = client.post(f"/v1/projects/{other['id']}/engine/runs", headers=headers, json=payload)
    assert denied.status_code == 403, denied.text
    with monkeypatch.context() as patch:
        patch.setattr(settings(), "max_import_bytes", 1)
        assert client.post(start, headers=headers, json=payload).status_code == 413
        patch.setattr(settings(), "max_import_bytes", sum(p.stat().st_size for p in paged.rglob("*") if p.is_file()))
        doubled = {**payload, "inputs": {"paged": paged_revision, "copy": paged_revision}}
        assert client.post(start, headers=headers, json=doubled).status_code == 422
    assert tick()["status"] == "IDLE"
    for via in ("HTTP", "MCP"):
        if via == "HTTP":
            created = client.post(start, headers=headers, json=payload)
            assert created.status_code == 202, created.text
            run_id = created.json()["run_id"]
        else:
            response = call(client, "start_engine_run", {"path": {"project_id": project_id}, "body": payload})
            assert not response["isError"], response
            run_id = response["structuredContent"]["body"]["run_id"]
        assert tick()["status"] == "SUCCEEDED"
        for name in ("target.npy", "weights.npy", "observed.npy"):
            data = client.get(f"{start}/{run_id}/products/complete~{name}", headers=headers)
            assert data.status_code == 200 and data.content == (direct / "complete" / name).read_bytes()
    page = paged / "signed-tiles-0.json"
    saved_page = page.read_bytes()
    page.unlink()
    assert client.post(start, headers=headers, json=payload).status_code == 422
    page.write_bytes(saved_page + b" ")
    assert client.post(start, headers=headers, json=payload).status_code == 413
    page.write_bytes(bytes([saved_page[0] ^ 1]) + saved_page[1:])
    assert client.post(start, headers=headers, json=payload).status_code == 422
    assert tick()["status"] == "IDLE"

    tile_case = next(case for case in cases if case["operation"] == "scroll tiles")
    unsupported = {
        "operation": "scroll tiles",
        "recipe": {**tile_case["recipe"], "refinement_solver": {"device": "cuda:0"}},
        "inputs": bindings,
    }
    before = submissions.copy()
    for pin in (None, "c" * 64):
        with monkeypatch.context() as patch:
            patch.setattr(settings(), "engine_cuda_sha256", pin)
            assert client.post(start, headers=headers, json=unsupported).status_code == 422
            args = {"path": {"project_id": project_id}, "body": unsupported}
            rejected = call(client, "start_engine_run", args)
            assert rejected["isError"] and rejected["structuredContent"]["status"] == 422
    assert submissions == before and tick()["status"] == "IDLE"
    for override, budget in (
        ({"merge": False}, {}),
        ({"solver": {"mode": "session"}}, {"iterations": 0}),
        ({"ct": "ct.npy"}, {}),
    ):
        config = {**tile_case["recipe"], **override}
        body_tiles = {"operation": "scroll tiles", "recipe": config, "inputs": bindings, **budget}
        if "ct" in config:
            del config["observations"]
            body_tiles["inputs"] = {"ct.npy": revision}
        created = client.post(start, headers=headers, json=body_tiles)
        assert created.status_code == 202, created.text
        endpoint = start + "/" + created.json()["run_id"]
        assert tick(3 if budget else 0)["status"] == ("PAUSED" if budget else "SUCCEEDED")
        prior = client.get(endpoint, headers=headers).json()
        assert client.post(endpoint, headers=headers, json={"action": "verify", "chunk": 3}).status_code == 422
        assert client.get(endpoint, headers=headers).json() == prior
        assert client.post(endpoint, headers=headers, json={"action": "resume"}).status_code == 202
        assert tick()["status"] == "SUCCEEDED"

    def import_array(name, data):
        buffer = io.BytesIO()
        if name.endswith(".npz"):
            np.savez(buffer, **data)
        else:
            np.save(buffer, data)
        upload = upload_bytes(client, headers, project_id, name, buffer.getvalue())
        job = client.post(
            url + "/imports",
            headers=headers,
            json={"name": name, "kind_hint": "ct", "mode": "upload", "upload_id": upload["id"]},
        )
        assert job.status_code == 202 and process_imports(settings()) == 1
        imported = client.get(url + "/imports/" + job.json()["id"], headers=headers).json()
        return imported["resource"]["latest_revision_id"]

    for i, shape in enumerate(((0,), (0, 2))):
        key = f"empty{i}.npy"
        inputs = {"ct.npy": revision, key: import_array(key, np.empty(shape, dtype=np.int64))}
        created = client.post(start, headers=headers, json={"recipe": {**resident, "pairs": key}, "inputs": inputs})
        assert created.status_code == 202, created.text
        endpoint = start + "/" + created.json()["run_id"]
        assert tick()["status"] == "SUCCEEDED"
        for args in ({}, {"chunk": 3}):
            assert client.post(endpoint, headers=headers, json={"action": "verify", **args}).status_code == 202
            assert tick()["status"] == "SUCCEEDED"
            assert client.get(endpoint + "/products/field.npy", headers=headers).status_code == 200

    # Compare a variable-width CSR archive with its fixed-width equivalent.
    expected_field = None
    for i, (columns, coefficients, extra) in enumerate(
        (
            ([[0, 0], [0, 1]], [[0.4, 0.6], [-1.0, 1.0]], {}),
            ([0, 0, 1], [1.0, -1.0, 1.0], {"indptr_v1": [0, 1, 3]}),
            ([0, 1, 0], [1.0, 1.0, -1.0], {"indptr_v1": [0, 1, 3]}),
            ([0, 0, 1], [1.0, -1.0, 1.0], {"indptr_v1": [0, 2, 3]}),
            ([0, 0, 1], [1.0, -1.0, 1.0], {"indptr_v1": [0, 1, 4]}),
            ([0, 0, 1], [1.0, -1.0, 1.0], {"indptr_v1": [1, 1, 3]}),
            ([0, 0, 1], [1.0, -1.0, 1.0], {"indptr_v1": [0, -1, 3]}),
            ([0, 0, 1], [1.0, -1.0, 1.0], {"indptr_v1": [0, 4, 3]}),
            ([0, 0, 1], [1.0, -1.0, 1.0], {"indptr_v1": [0, 1, 2]}),
            ([0, 0, 1], [1.0, -1.0, 1.0], {"indptr_v1": [0, 1.5, 3]}),
        )
    ):
        archive = {
            "nodes": columns,
            "coefficients": coefficients,
            "groups": [-1, -1],
            "weights": [1, 1],
            "targets": [0, 1],
            "shape_zyx": resident["grid"]["shape_zyx"],
            **extra,
        }
        key = f"rows{i}.npz"
        config = {**prepared, "constraints": key, "solver": {"profile": "native-v1"}}
        inputs = {**bindings, key: import_array(key, archive)}
        created = client.post(start, headers=headers, json={"recipe": config, "inputs": inputs})
        assert created.status_code == 202, created.text
        endpoint = start + "/" + created.json()["run_id"]
        if i >= 2:
            assert tick(1)["status"] == "FAILED"
            assert client.get(endpoint + "/products/field.npy", headers=headers).status_code == 404
            continue
        assert tick()["status"] == "SUCCEEDED"
        assert client.post(endpoint, headers=headers, json={"action": "verify", "chunk": 3}).status_code == 202
        assert tick()["status"] == "SUCCEEDED"
        published = client.get(endpoint + "/products/field.npy", headers=headers)
        assert published.status_code == 200
        if i == 0:
            expected_field = published.content
        assert published.content == expected_field

    for operation, config, inputs, arguments in (
        ("hash", {"source": "ct.npy"}, {"ct.npy": revision}, ["--source", demo / "ct.npy"]),
        ("inspect", {"source": "ct.npy"}, {"ct.npy": revision}, ["--source", demo / "ct.npy"]),
        ("verify-tifxyz", {"source": "tifxyz"}, {"tifxyz": tif_revision}, ["--source", tifxyz]),
        ("plan", recipe, {"ct.npy": revision}, ["--config", demo / "recipe.json"]),
        ("scroll plan", tile_case["recipe"], {}, []),
    ):
        if operation == "scroll plan":
            path = tmp_path / "layout.json"
            path.write_text(json.dumps(config))
            arguments = ["--config", path]
        reference = execute(*operation.split(), *arguments)
        payload = {"operation": operation, "recipe": config, "inputs": inputs}
        created = client.post(start, headers=headers, json=payload)
        assert created.status_code == 202, created.text
        endpoint = start + "/" + created.json()["run_id"]
        assert tick()["status"] == "SUCCEEDED"
        state = client.get(endpoint, headers=headers).json()
        if operation == "plan":
            # Plans bind the absolute input base.
            assert len(state["result"].pop("recipe_sha256")) == len(reference.pop("recipe_sha256")) == 64
        assert state["result"] == reference
        assert client.post(endpoint, headers=headers, json={"action": "resume"}).status_code == 422

    inline = {
        "schema": "sprezzatura-inline-v1",
        "source": "ct.npy",
        "voxel-um": 1,
        "sheet-step": 1,
        "frame": "test",
        "calibration": "synthetic",
        "mode": "session",
        "block-size": 128,
        "coarse-factor": 4,
        "workers": 2,
    }
    controls = {"operation": "run", "recipe": inline, "inputs": {"ct.npy": revision}, "until": "field", "iterations": 0}
    from sprezzatura.worker import encode

    large = {**controls, "recipe": {**recipe, "calibration": "Aña"}}
    large["recipe"]["calibration"] += "x" * ((1 << 20) - len(encode(large)))
    assert len(encode(large)) == 1 << 20
    recipe_file = incoming / "large.json"
    recipe_file.write_bytes(encode(large["recipe"]))
    recipe_id = registered(client, headers, project_id, recipe_file, None)
    reference = {"schema": "sprezzatura-revision-v1", "revision_id": recipe_id}
    indirect = {**controls, "recipe": reference}
    for submitted in (large, indirect):
        post = call(client, "start_engine_run", {"path": {"project_id": project_id}, "body": submitted})
        assert post["structuredContent"]["status"] == 202
        assert tick(3)["status"] == "PAUSED"
        run_id = post["structuredContent"]["body"]["run_id"]
        large_run = client.get(start + "/" + run_id, headers=headers).json()
        assert large_run["config_sha256"] == hashlib.sha256(recipe_file.read_bytes()).hexdigest()
        assert large_run["result"]["last_stage"] == "prepare"
    assert large_run["document_revisions"] == {"recipe": recipe_id}
    large["recipe"]["calibration"] += "x"
    assert client.post(start, headers=headers, json=large).status_code == 422
    second = f"/v1/projects/{other['id']}/engine/runs"
    assert client.post(second, headers=headers, json={**indirect, "inputs": {}}).status_code == 403
    recipe_file.write_bytes(recipe_file.read_bytes().replace(b"xxx", b"yyy"))
    assert client.post(start, headers=headers, json=indirect).status_code == 422
    assert tick()["status"] == "IDLE"
    for token in ("1e-999", "1." + "0" * 255):
        raw = json.dumps({**controls, "recipe": {**inline, "threshold": "TOKEN"}}).replace('"TOKEN"', token)
        request = {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": "start_engine_run", "arguments": {"path": {"project_id": project_id}, "body": "BODY"}},
        }
        for route_url, data in ((start, raw), ("/mcp", json.dumps(request).replace('"BODY"', raw))):
            response = client.post(
                route_url,
                headers={
                    **headers,
                    "Content-Type": "application/json",
                    "Accept": "application/json, text/event-stream",
                },
                content=data,
            )
            assert response.status_code == 422
    batch = incoming / "batch"
    batch.mkdir()
    shutil.copyfile(demo / "ct.npy", batch / "ct.npy")
    nested = {
        "recipe": {**inline, "source": "batch/ct.npy"},
        "inputs": {"batch": registered(client, headers, project_id, batch, None)},
    }
    for op in ("plan", "run"):
        created = client.post(start, headers=headers, json={**nested, "operation": op})
        assert created.status_code == 202
        assert tick()["status"] == "SUCCEEDED"
    # Equal products in two projects must still belong to their own assignments.
    rid = created.json()["run_id"]
    duplicate = {**nested, "inputs": {"batch": registered(client, headers, other["id"], batch, None)}}
    copied = client.post(second, headers=headers, json=duplicate)
    assert copied.status_code == 202 and tick()["status"] == "SUCCEEDED"
    copy_id = copied.json()["run_id"]
    original = next(root.glob("*/" + rid + "/current.json"))
    foreign = next(root.glob("*/" + copy_id + "/current.json"))
    saved = original.read_bytes()
    endpoint = start + "/" + rid
    assert (
        client.get(endpoint, headers=headers).json()["products"]
        == client.get(second + "/" + copy_id, headers=headers).json()["products"]
    )
    original.write_bytes(foreign.read_bytes())
    for tail, tool in (
        ("", "get_engine_run"),
        ("/products", "list_engine_products"),
        ("/products/field.npy", "download_engine_product"),
    ):
        assert client.get(endpoint + tail, headers=headers).status_code == 409
        params = {"project_id": project_id, "run_id": rid}
        if tail.endswith(".npy"):
            params["name"] = "field.npy"
        assert call(client, tool, {"path": params})["structuredContent"]["status"] == 409
    original.write_bytes(saved)
    assert client.get(endpoint + "/products/field.npy", headers=headers).status_code == 200
    bad_method = client.post(
        start, headers=headers, json={**body, "recipe": {**recipe, "solver": {"mode": "session", "method": "invalid"}}}
    )
    assert bad_method.status_code == 202 and tick(1)["status"] == "FAILED"
    failure = client.get(start + "/" + bad_method.json()["run_id"], headers=headers).json()
    assert failure["diagnostic"]["field"] == "solver"
    for extra in (
        {"source": "../ct.npy"},
        {"source": "ct.npy/../ct.npy"},
        {"source": "ct.npy//ct.npy"},
        {"voxel-um": "1"},
        {"level": True},
        {"halo": -1},
        {"pitch-um": 1},
        {"fibres-geometry": "ct.npy"},
        {"fibres": "unbound.afv"},
        {"output": "another"},
        {"mode": "resident"},
    ):
        assert client.post(start, headers=headers, json={**controls, "recipe": {**inline, **extra}}).status_code == 422
    assert tick()["status"] == "IDLE"
    flags = []
    for key, value in inline.items():
        if key != "schema":
            flags.extend(["--" + key, demo / value if key == "source" else str(value)])
    reference = execute("plan", *flags)
    plan_job = client.post(
        start, headers=headers, json={"operation": "plan", "recipe": inline, "inputs": controls["inputs"]}
    )
    assert plan_job.status_code == 202, plan_job.text
    assert tick()["status"] == "SUCCEEDED"
    plan = client.get(start + "/" + plan_job.json()["run_id"], headers=headers).json()["result"]
    assert len(plan.pop("recipe_sha256")) == len(reference.pop("recipe_sha256")) == 64
    assert plan == reference
    queued = call(client, "start_engine_run", {"path": {"project_id": project_id}, "body": controls})
    endpoint = start + "/" + queued["structuredContent"]["body"]["run_id"]
    assert tick(3)["status"] == "PAUSED"
    paused = client.get(endpoint, headers=headers).json()["result"]
    assert (paused["last_stage"], paused["reason"]) == ("prepare", "iteration_limit")
    assert client.get(endpoint + "/products/field.npy", headers=headers).status_code == 404
    assert client.post(endpoint, headers=headers, json={"action": "resume", "until": "field"}).status_code == 202
    assert tick()["status"] == "SUCCEEDED"
    direct = tmp_path / "direct-options"
    result = execute("field", *flags, "--output", direct)["result"]
    assert result["solver_converged"] and result["verification_converged"]
    assert (
        client.get(endpoint + "/products/field.npy", headers=headers).content
        == (direct / "field/data/field.npy").read_bytes()
    )

    def compare_geometry(operation, config, files, *, products=None, revision_recipe=False):
        from sprezzatura import commands
        from sprezzatura.worker import encode

        payload = {
            "operation": operation,
            "recipe": config,
            "inputs": {path.name: registered(client, headers, project_id, path, None) for path in files},
        }
        label = operation + ("-revision" if revision_recipe else "")
        spec = incoming / (label + ".json")
        if revision_recipe:
            spec.write_bytes(json.dumps(config, indent=2).encode() + b"\r\n")
            payload["recipe"] = {
                "schema": "sprezzatura-revision-v1",
                "revision_id": registered(client, headers, project_id, spec, None),
            }
        else:
            spec.write_bytes(encode(config))
        direct = tmp_path / (label + "-cli")
        result = execute(*operation.split(), "--config", spec, "--output", direct)
        sdk = tmp_path / (label + "-sdk")
        command = getattr(commands, operation.replace("-", "_").replace(" ", "_"))
        assert command(config=spec, output=sdk).data == result
        http = client.post(start, headers=headers, json=payload)
        assert http.status_code == 202, http.text
        mcp = call(client, "start_engine_run", {"path": {"project_id": project_id}, "body": payload})
        assert not mcp["isError"], mcp
        # The worker orders the inbox by attempt UUID, independently of submission order.
        runs = [http.json(), mcp["structuredContent"]["body"]]
        completed = [tick(), tick()]
        assert {item["attempt_id"] for item in completed} == {run["attempt_id"] for run in runs}
        assert all(item["status"] == "SUCCEEDED" for item in completed)
        for rid in (run["run_id"] for run in runs):
            endpoint = f"{start}/{rid}"
            state = client.get(endpoint, headers=headers).json()
            assert state["result"] == result
            listing = client.get(endpoint + "/products", headers=headers)
            assert listing.status_code == 200, listing.text
            assert {item["name"]: item["sha256"] for item in listing.json()["items"]} == state["products"]
            if products is not None:
                assert set(state["products"]) == {"data~" + name.replace("/", "~") for name in products}
                assert client.get(endpoint + "/products/EVALUATION.json", headers=headers).status_code == 404
                assert client.post(endpoint, headers=headers, json={"action": "resume"}).status_code == 422
            for path in direct.rglob("*"):
                if not path.is_file() or path.name in ("EVALUATION.json", "PYRAMID.json"):
                    continue
                relative = path.relative_to(direct)
                if products is not None and str(relative) not in products:
                    continue
                name = ("data~" if products is not None else "") + "~".join(relative.parts)
                response = client.get(endpoint + "/products/" + name, headers=headers)
                assert response.status_code == 200
                assert response.content == path.read_bytes() == (sdk / relative).read_bytes()
        return direct, result

    batch = np.zeros((3, 24))
    batch[:2, (6, 15)] = 1
    batch[1, (7, 10)] = 4
    np.save(incoming / "batch.npy", batch)
    config = {"schema": "predicates-v1", "mode": "coverage", "rows": "batch.npy"}
    direct, result = compare_geometry("classify-predicates", config, [incoming / "batch.npy"])
    np.testing.assert_array_equal(np.load(direct / "codes.npy"), [1, 0, -1])

    grid = np.arange(12, dtype="<i4").reshape(2, 3, 2)
    np.save(incoming / "grid.npy", grid)
    orientation = {
        "schema": "grid-orientation-v1",
        "grid": "grid.npy",
        "spiral_outward_sense": "CW",
        "z_direction_is_top_to_bottom": False,
        "left_handed_coordinates": True,
        "column_ranges": [[0, 1], [1, 3]],
    }
    direct, result = compare_geometry("orient-grid", orientation, [incoming / "grid.npy"])
    assert result["grid_orientation"]["sense_override"] and result["column_ranges"] == [[0, 2], [2, 3]]
    oriented = np.load(direct / "grid.npy")
    assert oriented.dtype == grid.dtype
    np.testing.assert_array_equal(oriented, grid[::-1, ::-1])

    charts = []
    for i in range(2):
        mesh = incoming / f"chart{i}.obj"
        mesh.write_text(
            "".join(f"v {x + i} {y} 0\nvt {x} {y}\n" for y in range(2) for x in range(2))
            + "f 1/1 2/2 3/3\nf 3/3 2/2 4/4\n"
        )
        charts.append({"mesh": mesh.name, "source_ids": [i, i + 1, i + 3, i + 4]})
    direct, result = compare_geometry(
        "assemble-patches",
        {"schema": "patch-assembly-v1", "charts": charts},
        [incoming / chart["mesh"] for chart in charts],
    )
    assert result["shared_edges"] == result["components"] == 1
    assert json.loads((direct / "assembly.json").read_bytes())["registrations"][0]["converged"]

    sheet = incoming / "sheet.obj"
    sheet.write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nv 1 1 0\nf 1 2 3\nf 3 2 4\n")
    cfg = {"schema": "sprezzatura-chart-v1", "mesh": sheet.name, "method": "cut"}
    compare_geometry("prepare-chart", cfg, [sheet], products={"mesh.obj", "parent.npy", "boundary.npy"})
    compare_geometry(
        "split-charts",
        {"schema": "sprezzatura-surface-charts-v1", "mesh": sheet.name, "max_faces": 2},
        [sheet],
        products={"0/mesh.obj", "0/faces.npy", "0/vertices.npy"},
    )
    compare_geometry(
        "split-geometry",
        {
            "schema": "sprezzatura-geometry-split-v1",
            "frame": "test",
            "buffer_voxels": 1,
            "collections": {"a": [[0, 0, 0]], "b": [[2, 0, 0]], "c": [[90, 0, 0]], "d": [[100, 0, 0]]},
            "surface_ids": {"b": ["line"], "c": ["line"]},
            "development_ids": ["a"],
        },
        [],
        products={"split.json"},
    )
    export = {
        "schema": "sprezzatura-export-afv-v1",
        "source": {"source": "scan", "level": 0, "origin_xyz": [0] * 3, "spacing_xyz": [1] * 3, "shape": [4] * 3},
        "curves": [{"id": 2**53 + 1, "family": "H", "xyz_um": [[0, 1, 1], [2, 1, 1]]}],
    }
    for revision_recipe in (False, True):
        compare_geometry("export-afv", export, [], products={"fibres.afv"}, revision_recipe=revision_recipe)
    for op, bad in (
        ("prepare-chart", {**cfg, "mesh": "../ct.npy"}),
        ("prepare-chart", {**cfg, "mesh": "ct.npy/../ct.npy"}),
        ("query-uvw", {"field": "ct.npy", "reference": {"mesh": {"path": "/other"}}}),
        ("recover-tiles", {"levels": ["ct.npy"]}),
        ("recover-field", {"source": "ct.npy", "restart_solver": {"device": "cuda:0"}}),
        ("demo", {"argv": ["--output", "elsewhere"]}),
        ("demo", {}),
    ):
        body = {"operation": op, "recipe": bad, "inputs": {"ct.npy": revision}}
        assert client.post(start, headers=headers, json=body).status_code == 422
        assert call(client, "start_engine_run", {"path": {"project_id": project_id}, "body": body})["isError"]
        assert tick()["status"] == "IDLE"

    created = client.post(start, headers=headers, json={"operation": "demo", "recipe": {}, "inputs": {}})
    assert created.status_code == 202 and tick()["status"] == "SUCCEEDED"
    endpoint = start + "/" + created.json()["run_id"]
    for name in ("meta.json", "VERIFIED.json"):
        response = client.get(endpoint + "/products/data~run~render~data~tifxyz~" + name, headers=headers)
        assert response.status_code == 200 and response.content == (demo / "run/render/data/tifxyz" / name).read_bytes()

    renders = incoming / "renders"
    component = renders / "0/sheet"
    (component / "png").mkdir(parents=True)
    (component.parent / "LEVEL.json").write_text(
        '{"status":"COMPLETE","components":[{"path":"sheet","grid":{"level":2}}]}'
    )
    (component / "RENDER.json").write_text('{"grid":{"shape_yx":[1,1],"tile_pixels":1}}')
    (component / "png/0-0.png").write_bytes(
        bytes.fromhex(
            "89504e470d0a1a0a0000000d4948445200000001000000010804000000b51c0c020000000b"
            "49444154789c6308f80f0001a20150f3a30bf20000000049454e44ae426082"
        )
    )
    config = {"schema": "scroll-site-v1", "renders": "renders", "title": "<test>"}
    direct, result = compare_geometry("scroll site", config, [renders])
    assert result["levels"] == 1 and "&lt;test&gt;" in (direct / "site/index.html").read_text()

    rows = dict(
        nodes=[0, 1],
        coefficients=[1, 1],
        indptr_v1=[0, 1, 2],
        weights=[2, 1],
        targets=[0, 0],
        groups=[2**54, 2**54],
        shape_zyx=[1, 1, 2],
    )
    shared = {
        "sample.npy": import_array("sample.npy", np.array([[[1.0, 4.0]]])),
        "sample.npz": import_array("sample.npz", rows),
    }
    for i, (label, center, expected) in enumerate(
        (
            (0, None, [-1, 2]),
            (2**54, None, [-1, 2]),
            (7, [1, 1], [-1.5, 1.5]),
            (7, [0, 0], [1, 4]),
            (7, [1], None),
            (7, [-1, 2], None),
            (2**54 + 1, None, None),
            (2**63, None, None),
        )
    ):
        config = {"schema": "consensus-v1", "field": "sample.npy", "constraints": "sample.npz"}
        inputs = shared.copy()
        if label != 2**54:
            inputs["sample.npz"] = import_array(f"sample{i}.npz", {**rows, "groups": [label, label]})
        if center is not None:
            key = f"center{i}.npy"
            config["center_weights"] = key
            inputs[key] = import_array(key, np.array(center))
        payload = {"operation": "consensus", "recipe": config, "inputs": inputs}
        queued = call(client, "start_engine_run", {"path": {"project_id": project_id}, "body": payload})
        assert not queued["isError"], queued
        endpoint = start + "/" + queued["structuredContent"]["body"]["run_id"]
        assert tick(0 if expected else 1)["status"] == ("SUCCEEDED" if expected else "FAILED")
        response = client.get(endpoint + "/products/residual.npy", headers=headers)
        if expected is None:
            assert response.status_code == 404
        else:
            state = client.get(endpoint, headers=headers).json()
            assert state["result"]["energy"] == 6
            assert response.status_code == 200
            np.testing.assert_array_equal(np.load(io.BytesIO(response.content)), expected)

    base = {"recipe": resident, "inputs": {"ct.npy": revision}}
    created = client.post(start, headers=headers, json=base)
    assert created.status_code == 202, created.text
    rid = created.json()["run_id"]
    endpoint = start + "/" + rid
    assert tick()["status"] == "SUCCEEDED"
    assert client.get(endpoint + "/products/field.npy", headers=headers).status_code == 200
    stage = next(root.glob(f"*/{rid}/work/product/field"))
    field = stage / "data/field.npy"
    x = np.load(field)
    x.flat[-1] += 1000
    np.save(field, x)
    stage_receipt = stage / "receipt.json"
    record = json.loads(stage_receipt.read_bytes())
    record["payload_sha256"] = execute("hash", "--source", stage / "data")["sha256"]
    stage_receipt.write_text(json.dumps(record))
    (stage / "COMMITTED").write_text(json.dumps(hashlib.sha256(stage_receipt.read_bytes()).hexdigest()))
    verify = {"action": "verify", "chunk": 3}
    attempt = client.post(endpoint, headers=headers, json=verify)
    assert attempt.status_code == 202
    assert tick(1)["status"] == "FAILED"
    result = root / "pending/results" / attempt.json()["attempt_id"] / "result.json"
    assert "streamed global residual exceeded tolerance" in json.loads(result.read_bytes())["error"]
    state = client.get(endpoint, headers=headers).json()
    assert state["exit_code"] == 1 and state["status"] == "FAILED"
    assert not {"verification_refused", "manifest_sha256", "products", "publication_attempt_id"}.intersection(state)
    assert client.get(endpoint + "/products/field.npy", headers=headers).status_code == 404

    # A supported resident NPZ member cannot be read by the streamed verifier.
    base["inputs"]["fixed.npz"] = import_array("fixed.npz", {"pins": np.full(x.shape, np.nan)})
    base["recipe"] = {**resident, "fixed": {"path": "fixed.npz", "key": "pins"}}
    created = client.post(start, headers=headers, json=base)
    assert created.status_code == 202
    endpoint = start + "/" + created.json()["run_id"]
    assert tick()["status"] == "SUCCEEDED"
    assert client.post(endpoint, headers=headers, json=verify).status_code == 202
    assert tick(1)["status"] == "FAILED"
    state = client.get(endpoint, headers=headers).json()
    assert state["verification_refused"] and state["publication_attempt_id"] == created.json()["attempt_id"]
    assert state["diagnostic"]["category"] == "verification_refused"
    assert state["diagnostic"]["field"] == "chunk"
    npz_path = {"project_id": project_id, "run_id": created.json()["run_id"]}
    assert call(client, "get_engine_run", {"path": npz_path})["structuredContent"]["body"] == state
    assert client.get(endpoint + "/products/field.npy", headers=headers).status_code == 200
    # Older attempts have no controls. Their original argument digest still binds the publication.
    folder = next(root.glob("*/" + created.json()["run_id"]))
    current = folder / "current.json"
    saved = current.read_bytes()
    historical = json.loads(saved)
    historical.pop("controls")
    current.write_text(json.dumps(historical))
    previous = root / "pending/results" / created.json()["attempt_id"] / "result.json"
    for proof in (previous, folder / "work/product/RUN.json"):
        assert client.get(endpoint + "/products/field.npy", headers=headers).status_code == 200
        intact = proof.read_bytes()
        proof.write_bytes(intact + b" ")
        assert client.get(endpoint, headers=headers).status_code == 409
        assert client.get(endpoint + "/products/field.npy", headers=headers).status_code == 409
        proof.write_bytes(intact)
    current.write_bytes(saved)
    assert client.post(endpoint, headers=headers, json={"action": "verify"}).status_code == 202
    assert tick()["status"] == "SUCCEEDED"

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
    assert client.post(start, headers=headers, json={**request, "until": "field"}).status_code == 422
    assert tick()["status"] == "IDLE"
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
    assert client.post(gpu_run, headers=headers, json={"action": "resume"}).status_code == 422
    assert client.get(gpu_run, headers=headers).json() == staged
    assert tick()["status"] == "IDLE"
    # Simulate a previous successful probe followed by a broken library at execution.
    runtime.write_text(json.dumps({**json.loads(runtime.read_bytes()), "cuda_probe_sha256": pin}))
    assert client.post(gpu_run, headers=headers, json={"action": "resume"}).status_code == 202
    assert tick(1)["status"] == "FAILED"
    assert client.get(gpu_run, headers=headers).json()["status"] == "FAILED"

    receipt.write_bytes(receipt.read_bytes() + b" ")
    assert client.get(route, headers=headers).status_code == 409
    runs = {}
    params = {"limit": 7}
    while True:
        page = client.get(url + "/engine/runs", headers=headers, params=params).json()
        for item in page["runs"]:
            assert item["run_id"] not in runs
            runs[item["run_id"]] = item["status"]
        if not page["next_cursor"]:
            break
        params["cursor"] = page["next_cursor"]
    assert runs[run] == "INVALID_RECEIPT"
