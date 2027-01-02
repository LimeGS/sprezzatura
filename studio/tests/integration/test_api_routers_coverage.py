"""High-signal HTTP integration tests covering studio_api routers and middleware."""

from __future__ import annotations

import fcntl
import hashlib
import io
import json
import os
import tarfile
from datetime import UTC, datetime, timedelta
from pathlib import Path

from PIL import Image
from sprezzatura.worker import QueueError
from studio_api import main as api_main
from studio_api.db import SessionLocal
from studio_api.models import Artifact, Resource, ResourceLocation, ResourceRevision, Run
from studio_api.services import artifacts as artifacts_service
from studio_api.services.paths import cache_root, managed_data_root, published_root, run_output_path
from studio_api.settings import settings
from test_run_lifecycle import claim, make_run, write_receipts


def _make_png(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (4, 4), color=(20, 40, 60)).save(path, format="PNG")
    return path


def _make_zarr2(path: Path) -> Path:
    level = path / "0"
    level.mkdir(parents=True, exist_ok=True)
    (path / ".zgroup").write_text(json.dumps({"zarr_format": 2}))
    (level / ".zarray").write_text(
        json.dumps(
            {
                "zarr_format": 2,
                "shape": [4, 4, 4],
                "chunks": [2, 2, 2],
                "dtype": "|u1",
                "compressor": None,
                "fill_value": 0,
                "order": "C",
                "filters": None,
            }
        )
    )
    return path


def _add_viewer(client, headers, project_id, subject="viewer-user") -> dict[str, str]:
    resp = client.post(
        f"/v1/projects/{project_id}/memberships",
        headers=headers,
        json={"subject": subject, "role": "viewer"},
    )
    assert resp.status_code == 201, resp.text
    return {"X-Studio-User": subject}


# ------------------------------------------------------------------ main.py middleware, healthz, readyz, openapi


def test_main_middleware_validation_readyz_and_openapi(client, headers, project_id, monkeypatch):
    # /healthz & /readyz
    assert client.get("/healthz").json() == {"status": "ok", "service": "studio-api"}
    ready = client.get("/readyz")
    assert ready.status_code == 200
    assert ready.json()["status"] == "ready"

    # Invalid X-Correlation-ID -> 422
    bad_corr = client.get("/v1/projects", headers={**headers, "X-Correlation-ID": "bad header!"})
    assert bad_corr.status_code == 422
    assert bad_corr.json()["error"]["code"] == "INVALID_REQUEST"

    # Valid X-Correlation-ID is echoed back
    ok_corr = client.get("/v1/projects", headers={**headers, "X-Correlation-ID": "trace-abc.123"})
    assert ok_corr.status_code == 200
    assert ok_corr.headers["X-Correlation-ID"] == "trace-abc.123"

    # Undeclared query parameter -> 422
    extra_q = client.get("/v1/projects?unexpected_param=1", headers=headers)
    assert extra_q.status_code == 422
    assert extra_q.json()["error"]["code"] == "INVALID_REQUEST"

    # Invalid UTF-8 / ambiguous JSON -> 422 with X-Correlation-ID
    bad_json = client.post(
        "/v1/projects",
        headers={**headers, "Content-Type": "application/json", "X-Correlation-ID": "cid-json"},
        content=b'{"a": 1, "a": 2}',
    )
    assert bad_json.status_code == 422
    assert bad_json.headers["X-Correlation-ID"] == "cid-json"

    # Oversized JSON payload > 4 MiB -> 413
    huge = client.post(
        "/v1/projects",
        headers={**headers, "Content-Type": "application/json"},
        content=b"{" + b" " * ((4 << 20) + 16) + b"}",
    )
    assert huge.status_code == 413
    assert huge.json()["error"]["code"] == "REQUEST_TOO_LARGE"

    # OpenAPI schema includes published result schemas
    doc = api_main.app.openapi()
    assert "x-studio-result-version" in doc["info"]

    # /readyz under native_only=True: OFFLINE -> 503, ONLINE + incompatible -> 503
    engine_dir = settings().data_root / "engine"
    engine_dir.mkdir(mode=0o700, exist_ok=True)
    engine_dir.chmod(0o700)
    pending = engine_dir / "pending"
    pending.mkdir(mode=0o700, exist_ok=True)
    monkeypatch.setenv("STUDIO_NATIVE_ONLY", "1")
    monkeypatch.setenv("STUDIO_ENGINE_SHA256", "a" * 64)
    settings.cache_clear()
    try:
        r_off = client.get("/readyz")
        assert r_off.status_code == 503
        assert r_off.json()["checks"]["worker"] == "OFFLINE"

        # Acquire exclusive lock on pending dir to simulate ONLINE worker, and fail check_runtime -> INCOMPATIBLE
        fd = os.open(pending, os.O_RDONLY | os.O_DIRECTORY)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            from studio_api.routers import engine as engine_routes

            class _BadQueue:
                root = pending.parent

                def check_runtime(self):
                    raise QueueError("ENGINE_ROOT", "bad runtime")

            monkeypatch.setattr(engine_routes, "queue", lambda: _BadQueue())
            r_incompat = client.get("/readyz")
            assert r_incompat.status_code == 503
            assert r_incompat.json()["checks"]["worker"] == "INCOMPATIBLE"

            # Capabilities & operations in native_only=True mode (with queue error fallback)
            from studio_api.services import engine as engine_service

            monkeypatch.setattr(engine_service, "queue", lambda: _BadQueue())
            cap = client.get("/v1/capabilities", headers=headers)
            assert cap.status_code == 200
            assert cap.json()["engine"]["worker_status"] == "UNKNOWN"

            ops = client.get("/v1/operations", headers=headers)
            assert ops.status_code == 200
            assert "instance_sha256" in ops.json()

            # Legacy plan/run creation blocked with 409 NATIVE_WORKFLOW_REQUIRED
            p_block = client.post(
                f"/v1/projects/{project_id}/plans",
                headers=headers,
                json={"recipe_id": "ct.demo.classical", "parameters": {}, "input_revisions": {}},
            )
            assert p_block.status_code == 409
            assert p_block.json()["error"]["code"] == "NATIVE_WORKFLOW_REQUIRED"

            r_block = client.post(
                f"/v1/projects/{project_id}/runs",
                headers=headers,
                json={"name": "blocked", "recipe_id": "ct.demo.classical", "parameters": {}, "input_revisions": {}},
            )
            assert r_block.status_code == 409
            assert r_block.json()["error"]["code"] == "NATIVE_WORKFLOW_REQUIRED"
        finally:
            os.close(fd)
    finally:
        monkeypatch.setenv("STUDIO_NATIVE_ONLY", "0")
        monkeypatch.delenv("STUDIO_ENGINE_SHA256", raising=False)
        settings.cache_clear()


# ------------------------------------------------------------------ routers/projects.py


def test_projects_recipes_and_memberships_crud(client, headers, project_id):
    assert client.get("/v1/capabilities", headers=headers).status_code == 200
    assert client.get("/v1/operations", headers=headers).status_code == 200
    recs = client.get("/v1/recipes", headers=headers)
    assert recs.status_code == 200 and len(recs.json()["recipes"]) > 0
    first_id = recs.json()["recipes"][0]["id"]
    assert client.get(f"/v1/recipes/{first_id}", headers=headers).status_code == 200
    assert client.get("/v1/recipes/does-not-exist", headers=headers).status_code == 404

    # Create project + duplicate slug 409 + get project
    created = client.post("/v1/projects", headers=headers, json={"name": "Alpha", "slug": "alpha", "description": "d"})
    assert created.status_code == 201
    alpha_id = created.json()["id"]
    dup = client.post("/v1/projects", headers=headers, json={"name": "Alpha2", "slug": "alpha"})
    assert dup.status_code == 409 and dup.json()["error"]["code"] == "PROJECT_SLUG_TAKEN"
    assert client.get(f"/v1/projects/{alpha_id}", headers=headers).json()["slug"] == "alpha"
    assert client.get("/v1/projects/unknown-id", headers=headers).status_code == 404

    # Memberships CRUD + LAST_ADMIN guard
    m_list = client.get(f"/v1/projects/{alpha_id}/memberships", headers=headers)
    assert m_list.status_code == 200 and len(m_list.json()["memberships"]) == 1
    owner_mid = m_list.json()["memberships"][0]["id"]

    # Cannot delete the sole admin creator
    last_admin = client.delete(f"/v1/projects/{alpha_id}/memberships/{owner_mid}", headers=headers)
    assert last_admin.status_code == 409 and last_admin.json()["error"]["code"] == "LAST_ADMIN"

    # Add member, duplicate -> 409, patch role, delete member, missing -> 404
    added = client.post(
        f"/v1/projects/{alpha_id}/memberships", headers=headers, json={"subject": "alice", "role": "viewer"}
    )
    assert added.status_code == 201
    mid = added.json()["id"]

    dup_m = client.post(
        f"/v1/projects/{alpha_id}/memberships", headers=headers, json={"subject": "alice", "role": "operator"}
    )
    assert dup_m.status_code == 409 and dup_m.json()["error"]["code"] == "MEMBERSHIP_EXISTS"

    patched = client.patch(f"/v1/projects/{alpha_id}/memberships/{mid}", headers=headers, json={"role": "operator"})
    assert patched.status_code == 200 and patched.json()["role"] == "operator"
    assert (
        client.patch(
            f"/v1/projects/{alpha_id}/memberships/missing", headers=headers, json={"role": "viewer"}
        ).status_code
        == 404
    )

    deleted = client.delete(f"/v1/projects/{alpha_id}/memberships/{mid}", headers=headers)
    assert deleted.status_code == 204
    assert client.delete(f"/v1/projects/{alpha_id}/memberships/{mid}", headers=headers).status_code == 404


# ------------------------------------------------------------------ routers/storage.py & services/storage_admin.py


def test_storage_roots_reservations_pins_and_retention_lifecycle(client, headers, project_id, worker):
    # Create an active run, a recent terminal run, a pinned old terminal run, and an expired unpinned terminal run
    active_run, _ = make_run(client, headers, project_id, name="active-ret")
    recent_run, _ = make_run(client, headers, project_id, name="recent-ret")
    pinned_run, _ = make_run(client, headers, project_id, name="pinned-ret")
    old_run, _ = make_run(client, headers, project_id, name="old-ret")
    empty_old_run, _ = make_run(client, headers, project_id, name="empty-old-ret")

    # Claim active_run so it stays DISPATCHED; complete pinned_run via worker to create a run_bundle!
    claim(client, worker)  # active_run
    a_recent = claim(client, worker)  # recent_run
    write_receipts(a_recent)
    client.post(
        f"/v1/workers/attempts/{a_recent['attempt_id']}/complete",
        headers={"X-Worker-Token": worker["X-Worker-Token"]},
        json={"exit_code": 0},
    )

    a_pinned = claim(client, worker)  # pinned_run
    write_receipts(a_pinned)
    client.post(
        f"/v1/workers/attempts/{a_pinned['attempt_id']}/complete",
        headers={"X-Worker-Token": worker["X-Worker-Token"]},
        json={"exit_code": 0},
    )

    a_old = claim(client, worker)  # old_run
    write_receipts(a_old)
    client.post(
        f"/v1/workers/attempts/{a_old['attempt_id']}/complete",
        headers={"X-Worker-Token": worker["X-Worker-Token"]},
        json={"exit_code": 0},
    )

    a_empty = claim(client, worker)  # empty_old_run
    client.post(
        f"/v1/workers/attempts/{a_empty['attempt_id']}/complete",
        headers={"X-Worker-Token": worker["X-Worker-Token"]},
        json={"exit_code": 1},
    )

    # Find pinned_run's published run_bundle revision and pin it
    bundles = client.get(f"/v1/projects/{project_id}/resources?kind=run_bundle", headers=headers).json()["resources"]
    pinned_bundle = next(r for r in bundles if r["name"].startswith("pinned-ret"))
    pinned_rev_id = pinned_bundle["latest_revision_id"]

    pin_resp = client.post(
        f"/v1/projects/{project_id}/storage/pins",
        headers=headers,
        json={"revision_id": pinned_rev_id, "reason": "keep forever"},
    )
    assert pin_resp.status_code == 201
    pin_id = pin_resp.json()["id"]
    assert len(client.get(f"/v1/projects/{project_id}/storage/pins", headers=headers).json()["pins"]) == 1

    # Reservations CRUD
    resv = client.post(
        f"/v1/projects/{project_id}/storage/reservations",
        headers=headers,
        json={"bytes": 4096, "run_id": active_run["id"], "ttl_seconds": 3600},
    )
    assert resv.status_code == 201
    resv_id = resv.json()["id"]
    assert (
        len(client.get(f"/v1/projects/{project_id}/storage/reservations", headers=headers).json()["reservations"]) == 1
    )

    # Write a published file and a cache file to exercise project_usage + cache retention
    pub = published_root(project_id)
    pub.mkdir(parents=True, exist_ok=True)
    (pub / "artifact.bin").write_bytes(b"123456")
    cache = cache_root()
    cache.mkdir(parents=True, exist_ok=True)
    (cache / "tmp.bin").write_bytes(b"cache-bytes")

    # Roots & usage endpoint
    roots_resp = client.get(f"/v1/projects/{project_id}/storage/roots", headers=headers)
    assert roots_resp.status_code == 200
    usage = roots_resp.json()["usage"]
    assert usage["reserved_bytes"] == 4096
    assert usage["published_bytes"] == 6
    assert usage["pin_count"] == 1
    assert usage["workspace_bytes"] > 0

    # Release reservation
    rel = client.delete(f"/v1/projects/{project_id}/storage/reservations/{resv_id}", headers=headers)
    assert rel.status_code == 200 and rel.json()["state"] == "RELEASED"

    # Age pinned_run, old_run, and empty_old_run beyond grace window (keep recent_run inside grace window)
    old_ts = datetime.now(UTC) - timedelta(days=45)
    with SessionLocal() as session:
        for rid in (pinned_run["id"], old_run["id"], empty_old_run["id"]):
            row = session.get(Run, rid)
            row.updated_at = old_ts
        session.commit()

    # Retention preview
    prev = client.post(
        f"/v1/projects/{project_id}/storage/retention/preview",
        headers=headers,
        json={"dry_run": True, "grace_days": 10, "include_cache": True},
    )
    assert prev.status_code == 200
    pdata = prev.json()
    protected_reasons = {item["run_id"]: item["reason"] for item in pdata["protected"]}
    assert protected_reasons[active_run["id"]] == "active run"
    assert protected_reasons[recent_run["id"]] == "inside the retention grace window"
    assert protected_reasons[pinned_run["id"]] == "a published revision is pinned"
    candidate_kinds = {(c["kind"], c.get("run_id")) for c in pdata["candidates"]}
    assert ("workspace", old_run["id"]) in candidate_kinds
    assert ("cache", None) in candidate_kinds
    assert ("workspace", empty_old_run["id"]) not in candidate_kinds  # 0-byte skipped

    # Retention apply frees old_run workspace and cache, preserves pinned_run workspace
    applied = client.post(
        f"/v1/projects/{project_id}/storage/retention/apply",
        headers=headers,
        json={"dry_run": False, "grace_days": 10, "include_cache": True},
    )
    assert applied.status_code == 200
    assert applied.json()["removed"] == 2
    assert applied.json()["freed_bytes"] > 0
    assert not run_output_path(old_run["id"]).exists()
    assert run_output_path(pinned_run["id"]).exists()

    # Delete pin
    assert client.delete(f"/v1/projects/{project_id}/storage/pins/{pin_id}", headers=headers).status_code == 204


# ------------------------------------------------------------------ routers/experiments.py & services/experiments.py


def test_experiments_sweep_launch_evaluations_comparison_and_runs(client, headers, project_id, monkeypatch):
    # Sweep too large -> 422
    too_big = client.post(
        f"/v1/projects/{project_id}/experiments",
        headers=headers,
        json={
            "name": "huge-sweep",
            "recipe_id": "ct.demo.classical",
            "sweep": {"device": ["cpu", "cuda", "mps"]},
            "max_trials": 2,
        },
    )
    assert too_big.status_code == 422 and too_big.json()["error"]["code"] == "SWEEP_TOO_LARGE"

    # Create valid sweep where one trial passes (cpu) and one is blocked (cuda unavailable)
    from studio_api.services import capabilities

    monkeypatch.setattr(capabilities, "_torch_state", lambda value=None: ("test", False, False))
    created = client.post(
        f"/v1/projects/{project_id}/experiments",
        headers=headers,
        json={
            "name": "device-sweep",
            "recipe_id": "ct.demo.classical",
            "sweep": {"device": ["cpu", "cuda"]},
            "max_trials": 4,
            "evaluation": {"metric": "residual"},
        },
    )
    assert created.status_code == 201
    exp_id = created.json()["id"]
    assert created.json()["plan"]["trials"] == 2

    # List & get experiment (+ 404)
    listed = client.get(f"/v1/projects/{project_id}/experiments", headers=headers)
    assert listed.status_code == 200 and len(listed.json()["experiments"]) == 1
    exp_resp = client.get(f"/v1/projects/{project_id}/experiments/{exp_id}", headers=headers)
    assert exp_resp.status_code == 200
    exp = exp_resp.json()
    assert len(exp["trials"]) == 2
    assert client.get(f"/v1/projects/{project_id}/experiments/missing", headers=headers).status_code == 404

    # Launch experiment -> 1 queued run, 1 blocked trial
    launched = client.post(f"/v1/projects/{project_id}/experiments/{exp_id}/launch", headers=headers)
    assert launched.status_code == 202
    assert launched.json()["count"] == 1

    # Re-launch non-frozen -> 409; launch missing -> 404
    relaunch = client.post(f"/v1/projects/{project_id}/experiments/{exp_id}/launch", headers=headers)
    assert relaunch.status_code == 409 and relaunch.json()["error"]["code"] == "EXPERIMENT_NOT_FROZEN"
    assert client.post(f"/v1/projects/{project_id}/experiments/missing/launch", headers=headers).status_code == 404

    # Add evaluation to first trial (+ 404 on wrong trial)
    trial_id = exp["trials"][0]["id"]
    ev = client.post(
        f"/v1/projects/{project_id}/experiments/{exp_id}/trials/{trial_id}/evaluations",
        headers=headers,
        json={"method": "manual", "result": {"score": 0.95}},
    )
    assert ev.status_code == 201 and ev.json()["method"] == "manual"
    assert (
        client.post(
            f"/v1/projects/{project_id}/experiments/{exp_id}/trials/missing/evaluations",
            headers=headers,
            json={"method": "manual", "result": {}},
        ).status_code
        == 404
    )

    # Comparison & runs endpoints (+ 404s)
    comp = client.get(f"/v1/projects/{project_id}/experiments/{exp_id}/comparison", headers=headers)
    assert comp.status_code == 200
    denom = comp.json()["denominators"]
    assert denom == {"planned": 2, "executed": 1, "blocked": 1, "with_evaluation": 1, "empty_diagnostic": 1}
    assert client.get(f"/v1/projects/{project_id}/experiments/missing/comparison", headers=headers).status_code == 404

    runs = client.get(f"/v1/projects/{project_id}/experiments/{exp_id}/runs", headers=headers)
    assert runs.status_code == 200 and len(runs.json()["runs"]) == 1
    assert client.get(f"/v1/projects/{project_id}/experiments/missing/runs", headers=headers).status_code == 404

    # Filter /v1/projects/{id}/runs?experiment_id=...
    filtered = client.get(f"/v1/projects/{project_id}/runs?experiment_id={exp_id}", headers=headers)
    assert filtered.status_code == 200 and filtered.json()["total"] == 1


# ------------------------------------------------------------------ routers/admin.py & services/admin.py


def test_admin_endpoints_permissions_native_worker_status_and_archives(
    client, headers, project_id, worker, tmp_path, monkeypatch
):
    # Non-admin user gets 403 on every /v1/admin/* route
    monkeypatch.setenv("STUDIO_DEV_ADMIN", "0")
    settings.cache_clear()
    try:
        assert client.get("/v1/admin/runtimes", headers=headers).status_code == 403
        assert client.post("/v1/admin/runtimes", headers=headers, json={"name": "r1"}).status_code == 403
        assert client.get("/v1/admin/workers", headers=headers).status_code == 403
        assert client.get("/v1/admin/model-tools", headers=headers).status_code == 403
        assert (
            client.post(
                "/v1/admin/model-tools", headers=headers, json={"name": "t", "kind": "tool", "version": "1"}
            ).status_code
            == 403
        )
        assert client.get("/v1/admin/audit", headers=headers).status_code == 403
    finally:
        monkeypatch.setenv("STUDIO_DEV_ADMIN", "1")
        settings.cache_clear()

    # Runtimes create & list
    rt = client.post("/v1/admin/runtimes", headers=headers, json={"name": "cpu-host", "kind": "cpu"})
    assert rt.status_code == 201 and rt.json()["name"] == "cpu-host"
    assert len(client.get("/v1/admin/runtimes", headers=headers).json()["runtimes"]) == 1

    # Workers list includes registered worker AND native worker (OFFLINE -> ONLINE -> DRAINING)
    engine_dir = settings().data_root / "engine"
    engine_dir.mkdir(mode=0o700, exist_ok=True)
    engine_dir.chmod(0o700)
    pending = engine_dir / "pending"
    pending.mkdir(mode=0o700, exist_ok=True)
    monkeypatch.setenv("STUDIO_ENGINE_SHA256", "b" * 64)
    settings.cache_clear()
    try:
        wlist = client.get("/v1/admin/workers", headers=headers).json()["workers"]
        native = next(w for w in wlist if w["id"] == "native")
        assert native["status"] == "OFFLINE"

        fd = os.open(pending, os.O_RDONLY | os.O_DIRECTORY)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            wlist2 = client.get("/v1/admin/workers", headers=headers).json()["workers"]
            assert next(w for w in wlist2 if w["id"] == "native")["status"] == "ONLINE"
            (pending / "STOP").write_text("")
            wlist3 = client.get("/v1/admin/workers", headers=headers).json()["workers"]
            assert next(w for w in wlist3 if w["id"] == "native")["status"] == "DRAINING"
            (pending / "STOP").unlink()
        finally:
            os.close(fd)
    finally:
        monkeypatch.delenv("STUDIO_ENGINE_SHA256", raising=False)
        settings.cache_clear()

    # Model tools create (with path+sha), duplicate 409, and list
    tfile = tmp_path / "model.onnx"
    tfile.write_bytes(b"onnx-data")
    tsha = hashlib.sha256(b"onnx-data").hexdigest()
    mt = client.post(
        "/v1/admin/model-tools",
        headers=headers,
        json={"name": "lasagna-v2", "kind": "model", "version": "2.0", "path": str(tfile), "sha256": tsha},
    )
    assert mt.status_code == 201 and mt.json()["name"] == "lasagna-v2"
    dup_mt = client.post(
        "/v1/admin/model-tools",
        headers=headers,
        json={"name": "lasagna-v2", "kind": "model", "version": "2.0"},
    )
    assert dup_mt.status_code == 409
    assert len(client.get("/v1/admin/model-tools", headers=headers).json()["model_tools"]) == 1

    # Audit events (global & project-scoped)
    ev_all = client.get("/v1/admin/audit?after_id=0&limit=50", headers=headers)
    assert ev_all.status_code == 200 and len(ev_all.json()["events"]) > 0
    ev_proj = client.get(f"/v1/admin/audit?project_id={project_id}", headers=headers)
    assert ev_proj.status_code == 200

    # Archives & restores
    pub = published_root(project_id)
    pub.mkdir(parents=True, exist_ok=True)
    arc_path = pub / "proj.tar.gz"
    with tarfile.open(arc_path, "w:gz") as tf:
        info = tarfile.TarInfo("hello.txt")
        info.size = 2
        tf.addfile(info, io.BytesIO(b"hi"))
    arc = client.post(f"/v1/projects/{project_id}/archives", headers=headers, json={"path": str(arc_path)})
    assert arc.status_code == 201
    arc_id = arc.json()["id"]
    assert len(client.get(f"/v1/projects/{project_id}/archives", headers=headers).json()["archives"]) == 1

    rest = client.post(
        f"/v1/projects/{project_id}/archives/{arc_id}/restore", headers=headers, json={"target_root": "scratch"}
    )
    assert rest.status_code == 202
    rest_id = rest.json()["id"]
    assert (
        client.post(
            f"/v1/projects/{project_id}/archives/missing/restore", headers=headers, json={"target_root": "scratch"}
        ).status_code
        == 404
    )
    assert len(client.get(f"/v1/projects/{project_id}/restores", headers=headers).json()["restores"]) == 1
    assert client.get(f"/v1/projects/{project_id}/restores/{rest_id}", headers=headers).status_code == 200
    assert client.get(f"/v1/projects/{project_id}/restores/missing", headers=headers).status_code == 404


# ------------------------------------------------------------------ routers/execution.py


def test_execution_recipes_runs_events_sse_logs_and_artifacts(client, headers, project_id, worker, monkeypatch):
    viewer_headers = _add_viewer(client, headers, project_id, "exec-viewer")

    # /recipes/validate (valid + 404)
    val = client.post(
        f"/v1/projects/{project_id}/recipes/validate",
        headers=headers,
        json={"recipe_id": "ct.demo.classical", "parameters": {"device": "cpu"}},
    )
    assert val.status_code == 200 and val.json()["recipe_id"] == "ct.demo.classical" and "ok" in val.json()
    assert (
        client.post(
            f"/v1/projects/{project_id}/recipes/validate", headers=headers, json={"recipe_id": "nope"}
        ).status_code
        == 404
    )

    # /input-coverage unknown parameter / input_revision key -> 422
    bad_cov_p = client.post(
        f"/v1/projects/{project_id}/input-coverage", headers=headers, json={"parameters": {"bogus": 1}}
    )
    assert bad_cov_p.status_code == 422 and bad_cov_p.json()["error"]["code"] == "COVERAGE_INPUT_INVALID"
    bad_cov_i = client.post(
        f"/v1/projects/{project_id}/input-coverage", headers=headers, json={"input_revisions": {"bogus": "r1"}}
    )
    assert bad_cov_i.status_code == 422

    # /plans/{plan_id} GET + 404
    run, plan = make_run(client, headers, project_id, name="exec-alpha", parameters={"device": "cpu"})
    assert client.get(f"/v1/projects/{project_id}/plans/{plan['id']}", headers=headers).status_code == 200
    assert client.get(f"/v1/projects/{project_id}/plans/missing", headers=headers).status_code == 404

    # Idempotent run creation replay
    idem_body = {
        "name": "idem-run",
        "recipe_id": "ct.demo.classical",
        "parameters": {"device": "cpu"},
        "input_revisions": {},
    }
    r1 = client.post(
        f"/v1/projects/{project_id}/runs", headers={**headers, "Idempotency-Key": "k-exec"}, json=idem_body
    )
    r2 = client.post(
        f"/v1/projects/{project_id}/runs", headers={**headers, "Idempotency-Key": "k-exec"}, json=idem_body
    )
    assert r1.status_code == 202 and r2.status_code == 202 and r1.json()["id"] == r2.json()["id"]

    # Complete first run so it is terminal and has artifacts
    assignment = claim(client, worker)
    write_receipts(assignment)
    client.post(
        f"/v1/workers/attempts/{assignment['attempt_id']}/complete",
        headers={"X-Worker-Token": worker["X-Worker-Token"]},
        json={"exit_code": 0},
    )

    # /runs filters (state, operation_id, q, pagination) & viewer redaction
    listed = client.get(
        f"/v1/projects/{project_id}/runs?state=COMPLETED&operation_id={run['operation_id']}&q=alpha&limit=1",
        headers=viewer_headers,
    )
    assert listed.status_code == 200 and listed.json()["total"] == 1
    assert listed.json()["runs"][0]["frozen_request"] is None
    assert listed.json()["runs"][0]["latest_attempt"]["compiled"] is None

    # /runs/{id} viewer redaction + 404s on get/monitoring/state/actions/events/logs
    detail = client.get(f"/v1/projects/{project_id}/runs/{run['id']}", headers=viewer_headers)
    assert detail.status_code == 200 and "compiled" not in detail.json()["attempts"][0]
    assert client.get(f"/v1/projects/{project_id}/runs/missing", headers=headers).status_code == 404
    assert client.get(f"/v1/projects/{project_id}/runs/missing/monitoring", headers=headers).status_code == 404
    assert client.get(f"/v1/projects/{project_id}/runs/missing/state", headers=headers).status_code == 404
    assert client.get(f"/v1/projects/{project_id}/runs/missing/actions", headers=headers).status_code == 404
    assert client.get(f"/v1/projects/{project_id}/runs/missing/events", headers=headers).status_code == 404
    assert client.get(f"/v1/projects/{project_id}/runs/missing/logs", headers=headers).status_code == 404
    assert (
        client.post(
            f"/v1/projects/{project_id}/runs/missing/actions",
            headers=headers,
            json={"action": "cancel", "expected_revision": 1},
        ).status_code
        == 404
    )

    # /state and /actions list
    assert (
        client.get(f"/v1/projects/{project_id}/runs/{run['id']}/state", headers=headers).json()["state"] == "COMPLETED"
    )
    assert client.get(f"/v1/projects/{project_id}/runs/{run['id']}/actions", headers=headers).status_code == 200

    # /events JSON (with bad Last-Event-ID fallback) & SSE stream on terminal run!
    ev_json = client.get(
        f"/v1/projects/{project_id}/runs/{run['id']}/events", headers={**headers, "Last-Event-ID": "not-an-int"}
    )
    assert ev_json.status_code == 200 and len(ev_json.json()["events"]) > 0

    ev_sse = client.get(
        f"/v1/projects/{project_id}/runs/{run['id']}/events",
        headers={**headers, "Accept": "text/event-stream"},
    )
    assert ev_sse.status_code == 200
    assert "retry: 2000" in ev_sse.text and "event: terminal" in ev_sse.text

    # Artifacts endpoints: list (filters + pagination), get, render, download, array, tiles (+ 404/409/422)
    out = Path(assignment["output_path"])
    _make_png(out / "preview.png")
    _make_zarr2(out / "cube.zarr")
    (out / "plain.txt").write_text("hello")
    with SessionLocal() as session:
        a_png = Artifact(
            project_id=project_id,
            run_id=run["id"],
            kind="render",
            relative_path="preview.png",
            sha256="1" * 64,
            bytes=10,
        )
        a_zarr = Artifact(
            project_id=project_id, run_id=run["id"], kind="volume", relative_path="cube.zarr", sha256="2" * 64, bytes=10
        )
        a_txt = Artifact(
            project_id=project_id, run_id=run["id"], kind="log", relative_path="plain.txt", sha256="3" * 64, bytes=5
        )
        a_orphan = Artifact(
            project_id=project_id, run_id=None, kind="orphan", relative_path="x.png", sha256="4" * 64, bytes=1
        )
        session.add_all([a_png, a_zarr, a_txt, a_orphan])
        session.commit()
        png_id, zarr_id, txt_id, orphan_id = a_png.id, a_zarr.id, a_txt.id, a_orphan.id

    art_list = client.get(
        f"/v1/projects/{project_id}/artifacts?run_id={run['id']}&kind=render&limit=1", headers=headers
    )
    assert art_list.status_code == 200 and len(art_list.json()["artifacts"]) == 1
    assert client.get(f"/v1/projects/{project_id}/artifacts/{png_id}", headers=headers).status_code == 200
    assert client.get(f"/v1/projects/{project_id}/artifacts/missing", headers=headers).status_code == 404

    # /render
    rend = client.get(f"/v1/projects/{project_id}/artifacts/{png_id}/render", headers=headers)
    assert rend.status_code == 200 and rend.content.startswith(b"\x89PNG")
    assert client.get(f"/v1/projects/{project_id}/artifacts/missing/render", headers=headers).status_code == 404
    assert client.get(f"/v1/projects/{project_id}/artifacts/{orphan_id}/render", headers=headers).status_code == 409

    # /download
    dl = client.get(f"/v1/projects/{project_id}/artifacts/{txt_id}/download", headers=headers)
    assert dl.status_code == 200 and dl.text == "hello"
    assert client.get(f"/v1/projects/{project_id}/artifacts/missing/download", headers=headers).status_code == 404
    assert client.get(f"/v1/projects/{project_id}/artifacts/{orphan_id}/download", headers=headers).status_code == 409

    # /array
    arr = client.get(f"/v1/projects/{project_id}/artifacts/{zarr_id}/array?level=0", headers=headers)
    assert arr.status_code == 200 and arr.json()["shape_zyx"] == [4, 4, 4]
    assert client.get(f"/v1/projects/{project_id}/artifacts/missing/array", headers=headers).status_code == 404
    assert client.get(f"/v1/projects/{project_id}/artifacts/{orphan_id}/array", headers=headers).status_code == 409

    # /tiles
    monkeypatch.setattr(artifacts_service, "preview_tile", lambda *a, **kw: b"\x89PNGTILE")
    tile = client.get(f"/v1/projects/{project_id}/artifacts/{zarr_id}/tiles?level=0&plane=xy", headers=headers)
    assert tile.status_code == 200 and tile.content == b"\x89PNGTILE"
    assert client.get(f"/v1/projects/{project_id}/artifacts/{txt_id}/tiles", headers=headers).status_code == 422
    assert client.get(f"/v1/projects/{project_id}/artifacts/missing/tiles", headers=headers).status_code == 404
    assert client.get(f"/v1/projects/{project_id}/artifacts/{orphan_id}/tiles", headers=headers).status_code == 409


# ------------------------------------------------------------------ routers/resources.py, library.py, viewer.py, workers.py


def test_resources_uploads_revisions_outputs_bookmarks_viewer_and_workers(
    client, headers, project_id, worker, monkeypatch
):
    viewer_headers = _add_viewer(client, headers, project_id, "res-viewer")

    # Second project for cross-project 403 checks
    other_id = client.post("/v1/projects", headers=headers, json={"name": "Second", "slug": "second"}).json()["id"]

    # Uploads: too large 413, get 404, chunk 404, chunk too large 413, complete 404, happy upload
    monkeypatch.setenv("STUDIO_MAX_UPLOAD_BYTES", "16")
    settings.cache_clear()
    try:
        assert (
            client.post(
                f"/v1/projects/{project_id}/uploads",
                headers=headers,
                json={"filename": "big.bin", "expected_bytes": 32},
            ).status_code
            == 413
        )
        up = client.post(
            f"/v1/projects/{project_id}/uploads", headers=headers, json={"filename": "small.bin", "expected_bytes": 4}
        ).json()
        assert client.get(f"/v1/projects/{project_id}/uploads/{up['id']}", headers=headers).status_code == 200
        assert client.get(f"/v1/projects/{project_id}/uploads/missing", headers=headers).status_code == 404
        assert (
            client.put(
                f"/v1/projects/{project_id}/uploads/missing/chunks",
                headers={**headers, "X-Upload-Offset": "0"},
                content=b"a",
            ).status_code
            == 404
        )
        assert (
            client.put(
                f"/v1/projects/{project_id}/uploads/{up['id']}/chunks",
                headers={**headers, "X-Upload-Offset": "0"},
                content=b"12345",
            ).status_code
            == 413
        )
        assert client.post(f"/v1/projects/{project_id}/uploads/missing/complete", headers=headers).status_code == 404
        assert (
            client.put(
                f"/v1/projects/{project_id}/uploads/{up['id']}/chunks",
                headers={**headers, "X-Upload-Offset": "0"},
                content=b"abcd",
            ).status_code
            == 200
        )
        assert client.post(f"/v1/projects/{project_id}/uploads/{up['id']}/complete", headers=headers).status_code == 200
    finally:
        monkeypatch.delenv("STUDIO_MAX_UPLOAD_BYTES", raising=False)
        settings.cache_clear()

    # Imports list & get (+ state filter & 404)
    imp = client.post(
        f"/v1/projects/{project_id}/imports",
        headers=headers,
        json={"name": "uploaded-file", "mode": "upload", "upload_id": up["id"], "tags": ["t1"]},
    )
    assert imp.status_code == 202
    imp_id = imp.json()["id"]
    assert (
        len(client.get(f"/v1/projects/{project_id}/imports?state=QUEUED&limit=1", headers=headers).json()["imports"])
        == 1
    )
    assert client.get(f"/v1/projects/{project_id}/imports/{imp_id}", headers=headers).status_code == 200
    assert client.get(f"/v1/projects/{project_id}/imports/missing", headers=headers).status_code == 404

    # Seed managed zarr revision, managed file revision, and unmanaged revision directly for array/tiles/verify/lineage/patch/delete
    with SessionLocal() as session:
        z_res = Resource(
            project_id=project_id, name="zarr-vol", kind="ct", status="AVAILABLE", tags=["ct-tag"], created_by="dev"
        )
        f_res = Resource(
            project_id=project_id, name="plain-file", kind="file", status="AVAILABLE", tags=["f-tag"], created_by="dev"
        )
        u_res = Resource(
            project_id=project_id, name="unmanaged", kind="ct", status="AVAILABLE", tags=[], created_by="dev"
        )
        session.add_all([z_res, f_res, u_res])
        session.flush()
        z_dir = _make_zarr2(managed_data_root(project_id) / z_res.id / "r1")
        f_path = managed_data_root(project_id) / f_res.id / "r1" / "f.txt"
        f_path.parent.mkdir(parents=True, exist_ok=True)
        f_path.write_text("hi")

        z_rev = ResourceRevision(
            resource_id=z_res.id,
            revision_no=1,
            content_sha256="a" * 64,
            bytes=10,
            scientific_meta={"verification_scope": "FULL_TREE_SHA256"},
            created_by="dev",
        )
        f_rev = ResourceRevision(
            resource_id=f_res.id,
            revision_no=1,
            content_sha256=hashlib.sha256(b"hi").hexdigest(),
            bytes=2,
            scientific_meta={"verification_scope": "FULL_FILE_SHA256"},
            created_by="dev",
        )
        u_rev = ResourceRevision(
            resource_id=u_res.id,
            revision_no=1,
            content_sha256="b" * 64,
            bytes=10,
            scientific_meta={"verification_scope": "FULL_TREE_SHA256"},
            created_by="dev",
        )
        session.add_all([z_rev, f_rev, u_rev])
        session.flush()
        session.add_all(
            [
                ResourceLocation(revision_id=z_rev.id, scheme="managed", path=str(z_dir), size=10, is_managed=True),
                ResourceLocation(revision_id=f_rev.id, scheme="managed", path=str(f_path), size=2, is_managed=True),
                ResourceLocation(revision_id=u_rev.id, scheme="local", path=str(z_dir), size=10, is_managed=False),
            ]
        )
        session.commit()
        z_res_id, f_res_id = z_res.id, f_res.id
        z_rev_id, f_rev_id, u_rev_id = z_rev.id, f_rev.id, u_rev.id

    # Resources list (filters: kind, state, q, tag, invalid cursor fallback -> offset 0)
    rlist = client.get(
        f"/v1/projects/{project_id}/resources?kind=ct&state=AVAILABLE&q=zarr&tag=ct-tag&cursor=not-base64",
        headers=headers,
    )
    assert rlist.status_code == 200 and len(rlist.json()["resources"]) == 1

    # Resource get (viewer hides location path), patch (name + tags), delete (archive) + 404s
    v_res = client.get(f"/v1/projects/{project_id}/resources/{z_res_id}", headers=viewer_headers)
    assert v_res.status_code == 200 and "path" not in v_res.json()["latest_revision"]["locations"][0]
    assert client.get(f"/v1/projects/{project_id}/resources/missing", headers=headers).status_code == 404

    patched = client.patch(
        f"/v1/projects/{project_id}/resources/{f_res_id}", headers=headers, json={"name": "renamed", "tags": ["new"]}
    )
    assert patched.status_code == 200 and patched.json()["name"] == "renamed"
    assert (
        client.patch(f"/v1/projects/{project_id}/resources/missing", headers=headers, json={"name": "x"}).status_code
        == 404
    )

    archived = client.delete(f"/v1/projects/{project_id}/resources/{f_res_id}", headers=headers)
    assert archived.status_code == 202 and archived.json()["status"] == "ARCHIVED"
    assert client.delete(f"/v1/projects/{project_id}/resources/missing", headers=headers).status_code == 404

    # Revision get, array, tiles, verify, lineage (+ 404, cross-project 403, unmanaged 409, non-dir 422)
    v_rev = client.get(f"/v1/projects/{project_id}/revisions/{z_rev_id}", headers=viewer_headers)
    assert v_rev.status_code == 200 and "path" not in v_rev.json()["locations"][0]
    assert client.get(f"/v1/projects/{project_id}/revisions/missing", headers=headers).status_code == 404
    assert client.get(f"/v1/projects/{other_id}/revisions/{z_rev_id}", headers=headers).status_code == 403

    assert client.get(f"/v1/projects/{project_id}/revisions/{z_rev_id}/array", headers=headers).json()["shape_zyx"] == [
        4,
        4,
        4,
    ]
    assert client.get(f"/v1/projects/{project_id}/revisions/{u_rev_id}/array", headers=headers).status_code == 409
    assert client.get(f"/v1/projects/{project_id}/revisions/missing/array", headers=headers).status_code == 404
    assert client.get(f"/v1/projects/{other_id}/revisions/{z_rev_id}/array", headers=headers).status_code == 403

    monkeypatch.setattr(artifacts_service, "preview_tile", lambda *a, **kw: b"\x89PNGREV")
    assert client.get(f"/v1/projects/{project_id}/revisions/{z_rev_id}/tiles", headers=headers).content == b"\x89PNGREV"
    assert client.get(f"/v1/projects/{project_id}/revisions/{f_rev_id}/tiles", headers=headers).status_code == 422
    assert client.get(f"/v1/projects/{project_id}/revisions/missing/tiles", headers=headers).status_code == 404
    assert client.get(f"/v1/projects/{other_id}/revisions/{z_rev_id}/tiles", headers=headers).status_code == 403

    assert (
        client.post(f"/v1/projects/{project_id}/revisions/{f_rev_id}/verify", headers=headers).json()["status"]
        == "VERIFIED"
    )
    assert client.post(f"/v1/projects/{project_id}/revisions/missing/verify", headers=headers).status_code == 404
    assert client.post(f"/v1/projects/{other_id}/revisions/{f_rev_id}/verify", headers=headers).status_code == 403

    assert client.get(f"/v1/projects/{project_id}/revisions/{f_rev_id}/lineage", headers=headers).status_code == 200
    assert client.get(f"/v1/projects/{project_id}/revisions/missing/lineage", headers=headers).status_code == 404
    assert client.get(f"/v1/projects/{other_id}/revisions/{f_rev_id}/lineage", headers=headers).status_code == 403

    # Run outputs & output file serving (+ viewer path masking, OBJ, PNG, 415, symlink/dir 404, missing run 404)
    run, _ = make_run(client, headers, project_id, name="outputs-run", parameters={"device": "cpu"})
    assignment = claim(client, worker)
    assert assignment is not None
    out_root = run_output_path(run["id"])
    _make_png(out_root / "top.png")
    (out_root / "meshes").mkdir(parents=True, exist_ok=True)
    (out_root / "meshes" / "sheet.obj").write_text("v 0 0 0\n")
    (out_root / "meshes" / "note.txt").write_text("nope")
    os.symlink(out_root / "top.png", out_root / "sym.png")

    outs = client.get(f"/v1/projects/{project_id}/runs/{run['id']}/outputs", headers=viewer_headers)
    assert outs.status_code == 200
    assert outs.json()["output_root"].startswith("workspaces/")
    assert len(outs.json()["sheets"]) == 1 and len(outs.json()["meshes"]) == 1
    assert client.get(f"/v1/projects/{project_id}/runs/missing/outputs", headers=headers).status_code == 404

    obj_resp = client.get(
        f"/v1/projects/{project_id}/runs/{run['id']}/outputs/file?path=meshes/sheet.obj", headers=headers
    )
    assert obj_resp.status_code == 200 and obj_resp.headers["content-type"].startswith("text/plain")
    png_resp = client.get(f"/v1/projects/{project_id}/runs/{run['id']}/outputs/file?path=top.png", headers=headers)
    assert png_resp.status_code == 200 and png_resp.headers["content-type"].startswith("image/png")
    assert (
        client.get(
            f"/v1/projects/{project_id}/runs/{run['id']}/outputs/file?path=meshes/note.txt", headers=headers
        ).status_code
        == 415
    )
    assert (
        client.get(f"/v1/projects/{project_id}/runs/{run['id']}/outputs/file?path=meshes", headers=headers).status_code
        == 404
    )
    assert (
        client.get(f"/v1/projects/{project_id}/runs/missing/outputs/file?path=top.png", headers=headers).status_code
        == 404
    )

    # Bookmarks (routers/library.py)
    bm = client.post(
        f"/v1/projects/{project_id}/bookmarks",
        headers=headers,
        json={"name": "saved-run", "target_type": "run", "target_id": run["id"], "view": {"tab": "logs"}},
    )
    assert bm.status_code == 201
    bm_id = bm.json()["id"]
    assert (
        client.post(
            f"/v1/projects/{project_id}/bookmarks",
            headers=headers,
            json={"name": "bad", "target_type": "run", "target_id": "missing", "view": {}},
        ).status_code
        == 404
    )
    assert len(client.get(f"/v1/projects/{project_id}/bookmarks", headers=headers).json()["bookmarks"]) == 1
    assert client.delete(f"/v1/projects/{project_id}/bookmarks/{bm_id}", headers=headers).status_code == 204
    assert client.delete(f"/v1/projects/{project_id}/bookmarks/{bm_id}", headers=headers).status_code == 404

    # Viewer router 404s & empty list (routers/viewer.py)
    assert client.get(f"/v1/projects/{project_id}/runs/missing/mesh-models", headers=headers).status_code == 404
    assert (
        client.get(f"/v1/projects/{project_id}/runs/{run['id']}/mesh-models/missing", headers=headers).status_code
        == 404
    )

    # Workers router error paths (routers/workers.py)
    wheaders = {"X-Worker-Token": worker["X-Worker-Token"]}
    assert client.get(f"/v1/workers/attempts/{assignment['attempt_id']}", headers=wheaders).status_code == 200
    assert (
        client.post(
            f"/v1/workers/attempts/{assignment['attempt_id']}/complete",
            headers=wheaders,
            json={"exit_code": "not-an-int"},
        ).status_code
        == 422
    )
    assert client.get(f"/v1/workers/attempts/{assignment['attempt_id']}").status_code == 401
    assert (
        client.get(f"/v1/workers/attempts/{assignment['attempt_id']}", headers={"X-Worker-Token": "wrong"}).status_code
        == 401
    )
