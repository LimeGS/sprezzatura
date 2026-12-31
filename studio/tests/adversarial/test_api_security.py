"""Adversarial requests must fail closed and stay attributable."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from studio_api.settings import settings
from studio_scheduler.main import process_imports

RECIPE = "ct.demo.classical"


def test_foreign_project_is_not_disclosed(client, headers):
    response = client.get("/v1/projects/not-a-project/runs", headers=headers)
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "PROJECT_NOT_FOUND"


def test_oversized_subject_is_rejected(client):
    response = client.get("/v1/projects", headers={"X-Studio-User": "x" * 201})
    assert response.status_code == 401
    assert response.json()["error"]["code"] == "UNAUTHENTICATED"


def test_client_supplied_output_paths_are_refused(client, headers, project_id):
    for parameter in ("output", "run", "field_run"):
        response = client.post(
            f"/v1/projects/{project_id}/plans",
            headers=headers,
            json={"recipe_id": RECIPE, "parameters": {parameter: "/tmp/escape"}, "input_revisions": {}},
        )
        assert response.status_code == 422, parameter
        assert response.json()["error"]["code"] == "SERVER_OWNED_PATH"


def test_traversal_and_absolute_import_paths_are_refused(client, headers, project_id):
    for source in ("../etc/passwd", "/etc/passwd", "a/../../b"):
        response = client.post(
            f"/v1/projects/{project_id}/imports",
            headers=headers,
            json={"name": "evil", "mode": "register", "source_path": source},
        )
        assert response.status_code in {403, 422}, source
        assert response.json()["error"]["code"] in {"UNSAFE_PATH", "IMPORT_OUTSIDE_ROOTS"}


def test_upload_filename_cannot_escape_its_directory(client, headers, project_id):
    for filename in ("../evil.npy", "dir/evil.npy", ".hidden"):
        response = client.post(
            f"/v1/projects/{project_id}/uploads",
            headers=headers,
            json={"filename": filename, "expected_bytes": 1},
        )
        assert response.status_code == 422, filename
        assert response.json()["error"]["code"] == "UNSAFE_FILENAME"


def test_worker_endpoints_require_a_real_worker_token(client):
    assert client.post("/v1/workers/claim").status_code == 401
    assert client.post("/v1/workers/claim", headers={"X-Worker-Token": "nope"}).status_code == 401
    denied = client.post(
        "/v1/workers/register",
        json={"name": "intruder", "token": "wrong-token-123", "capabilities": {}},
    )
    assert denied.status_code == 401
    assert denied.json()["error"]["code"] == "WORKER_BOOTSTRAP_DENIED"


def test_stale_attempt_is_not_reclaimed_silently(client, headers, project_id, worker):
    from studio_api.db import session_scope
    from studio_api.models import Run
    from studio_api.services import worker_service

    plan = client.post(
        f"/v1/projects/{project_id}/plans",
        headers=headers,
        json={"recipe_id": RECIPE, "parameters": {}, "input_revisions": {}},
    ).json()
    run = client.post(
        f"/v1/projects/{project_id}/runs",
        headers=headers,
        json={
            "name": "stale-attempt",
            "recipe_id": RECIPE,
            "parameters": {},
            "input_revisions": {},
            "plan_id": plan["id"],
        },
    ).json()
    first = client.post("/v1/workers/claim", headers={"X-Worker-Token": worker["X-Worker-Token"]}).json()["assignment"]
    assert first["run_id"] == run["id"]

    with session_scope() as session:
        updated = session.get(Run, run["id"])
        updated.state = "QUEUED"
    second = client.post("/v1/workers/claim", headers={"X-Worker-Token": worker["X-Worker-Token"]})
    with session_scope() as session:
        assert session.get(Run, run["id"]).state == "RECONCILIATION_REQUIRED"
    assert second.json()["assignment"] is None
    _ = worker_service


def test_corrupt_bundle_is_quarantined_not_published(client, headers, project_id):
    incoming = settings().import_root_paths[-1]
    payload = b"not the declared bytes"
    (incoming / "member.bin").write_bytes(payload)
    manifest = {
        "schema": "studio/run-bundle/v1",
        "files": [{"path": "member.bin", "sha256": "0" * 64, "bytes": len(payload)}],
    }
    bundle = incoming / "bundle.json"
    bundle.write_text(json.dumps(manifest))
    response = client.post(
        f"/v1/projects/{project_id}/imports",
        headers=headers,
        json={"name": "corrupt", "mode": "register", "source_path": str(bundle)},
    )
    assert response.status_code == 202, response.text
    process_imports(settings())
    resources = client.get(f"/v1/projects/{project_id}/resources", headers=headers).json()["resources"]
    corrupt = [resource for resource in resources if resource["name"] == "corrupt"]
    assert corrupt and corrupt[0]["status"] == "QUARANTINED"


def test_retention_requires_an_explicit_non_dry_run_and_admin(client, headers, project_id):
    from studio_api.services.paths import cache_root

    candidate = cache_root() / "temporary"
    candidate.write_bytes(b"test")
    base = f"/v1/projects/{project_id}"
    added = client.post(base + "/memberships", headers=headers, json={"subject": "staff", "role": "operator"})
    assert added.status_code == 201
    response = client.post(
        f"/v1/projects/{project_id}/storage/retention/preview",
        headers=headers,
        json={"dry_run": True, "include_cache": True},
    )
    assert response.status_code == 200, response.text
    assert response.json()["dry_run"] is True
    assert response.json()["candidate_bytes"] >= 4 and candidate.read_bytes() == b"test"
    url = base + "/storage/retention/apply"
    for body in ({}, {"dry_run": True}, {"dry_run": 0}):
        assert client.post(url, headers=headers, json=body).status_code == 422
    assert client.post(url, headers={"X-Studio-User": "staff"}, json={"dry_run": False}).status_code == 403
    assert candidate.read_bytes() == b"test"
    # Default include_cache=False leaves the global cache untouched.
    default_applied = client.post(url, headers=headers, json={"dry_run": False})
    assert default_applied.status_code == 200 and default_applied.json()["dry_run"] is False
    assert candidate.read_bytes() == b"test"
    # Global admin with explicit include_cache=True clears the global cache.
    applied = client.post(url, headers=headers, json={"dry_run": False, "include_cache": True})
    assert applied.status_code == 200 and applied.json()["dry_run"] is False
    assert not candidate.exists()


def test_non_global_admin_cannot_preview_or_clear_global_cache(client, monkeypatch):
    from studio_api.services.paths import cache_root

    monkeypatch.setenv("STUDIO_DEV_ADMIN", "false")
    settings.cache_clear()
    try:
        canary = cache_root() / "other-project" / "canary.txt"
        canary.parent.mkdir(parents=True, exist_ok=True)
        canary.write_bytes(b"canary-do-not-delete")

        user_headers = {"X-Studio-User": "unprivileged-user"}
        assert client.get("/v1/admin/runtimes", headers=user_headers).status_code == 403

        created = client.post(
            "/v1/projects",
            headers=user_headers,
            json={"slug": "user-own-proj", "name": "User Own Project"},
        )
        assert created.status_code == 201, created.text
        own_project_id = created.json()["id"]

        preview = client.post(
            f"/v1/projects/{own_project_id}/storage/retention/preview",
            headers=user_headers,
            json={"dry_run": True, "include_cache": True},
        )
        assert preview.status_code == 200, preview.text
        assert not any(c["kind"] == "cache" for c in preview.json()["candidates"])
        assert preview.json()["candidate_bytes"] == 0

        denied = client.post(
            f"/v1/projects/{own_project_id}/storage/retention/apply",
            headers=user_headers,
            json={"dry_run": False, "include_cache": True},
        )
        assert denied.status_code == 403, denied.text
        assert denied.json()["error"]["code"] == "FORBIDDEN"
        assert canary.read_bytes() == b"canary-do-not-delete"

        # Project-scoped retention without global cache still succeeds for the project admin.
        allowed = client.post(
            f"/v1/projects/{own_project_id}/storage/retention/apply",
            headers=user_headers,
            json={"dry_run": False},
        )
        assert allowed.status_code == 200, allowed.text
        assert canary.read_bytes() == b"canary-do-not-delete"
    finally:
        monkeypatch.undo()
        settings.cache_clear()


def test_zip_bomb_npz_is_rejected(client, headers, project_id):
    import zipfile

    incoming = settings().import_root_paths[-1]
    path = incoming / "bomb.npz"
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("a.npy", b"\0" * (1 << 20))
        archive.writestr("../b.npy", b"x")
    response = client.post(
        f"/v1/projects/{project_id}/imports",
        headers=headers,
        json={"name": "bomb", "mode": "register", "source_path": str(path)},
    )
    assert response.status_code == 202
    process_imports(settings())
    job = client.get(f"/v1/projects/{project_id}/imports", headers=headers).json()["imports"][0]
    assert job["state"] == "FAILED"
    assert "unsafe" in (job.get("error") or "").lower()


def test_failed_run_without_receipt_is_reported_honestly(client, headers, project_id, worker):
    plan = client.post(
        f"/v1/projects/{project_id}/plans",
        headers=headers,
        json={"recipe_id": RECIPE, "parameters": {}, "input_revisions": {}},
    ).json()
    run = client.post(
        f"/v1/projects/{project_id}/runs",
        headers=headers,
        json={
            "name": "no-receipt",
            "recipe_id": RECIPE,
            "parameters": {},
            "input_revisions": {},
            "plan_id": plan["id"],
        },
    ).json()
    assignment = client.post("/v1/workers/claim", headers={"X-Worker-Token": worker["X-Worker-Token"]}).json()[
        "assignment"
    ]
    client.post(
        f"/v1/workers/attempts/{assignment['attempt_id']}/complete",
        headers={"X-Worker-Token": worker["X-Worker-Token"]},
        json={"exit_code": 0, "killed": False, "process_identity": {"pid": 1}},
    )
    final = client.get(f"/v1/projects/{project_id}/runs/{run['id']}", headers=headers).json()
    assert final["state"] == "EXITED_NO_RECEIPT"
    assert final["publication_state"] != "PUBLISHED"
    assert final["numerical_state"] == "UNMEASURED"


def test_artifact_tile_rejects_bad_geometry(client, headers, project_id, worker, tmp_path):
    from studio_api import db
    from studio_api.models import Artifact, Run

    plan = client.post(
        f"/v1/projects/{project_id}/plans",
        headers=headers,
        json={"recipe_id": RECIPE, "parameters": {}, "input_revisions": {}},
    ).json()
    run = client.post(
        f"/v1/projects/{project_id}/runs",
        headers=headers,
        json={
            "name": "tiles",
            "recipe_id": RECIPE,
            "parameters": {},
            "input_revisions": {},
            "plan_id": plan["id"],
        },
    ).json()
    with db.session_scope() as session:
        artifact = Artifact(
            project_id=project_id,
            run_id=run["id"],
            kind="ct_zarr",
            relative_path="surfaces",
            bytes=0,
            sha256="0" * 64,
            verified=False,
        )
        session.add(artifact)
        session.flush()
        artifact_id = artifact.id
        (Path(settings().data_root) / "workspaces" / run["id"] / "cli-output" / "surfaces").mkdir(
            parents=True, exist_ok=True
        )
        _ = session.get(Run, run["id"])
    response = client.get(
        f"/v1/projects/{project_id}/artifacts/{artifact_id}/tiles",
        headers=headers,
        params={"y0": 0, "y1": 4, "x0": 0, "x1": 4},
    )
    assert response.status_code == 503
    assert response.json()["error"]["code"] == "PREVIEW_UNAVAILABLE"
    _ = np


def test_custom_validator_failure_is_a_structured_422(client, headers, project_id):
    response = client.post(
        f"/v1/projects/{project_id}/imports",
        headers=headers,
        json={"name": "tags", "mode": "register", "source_path": "/x", "tags": ["t"] * 51},
    )
    assert response.status_code == 422
    error = response.json()["error"]
    assert error["code"] == "INVALID_REQUEST"
    assert error["reason_details"]["errors"][0]["loc"] == ["body", "tags"]


def test_unexpected_errors_keep_the_error_shape(client, monkeypatch):
    from fastapi.testclient import TestClient
    from studio_api import main
    from studio_api.routers import projects

    def broken(*args, **kwargs):
        raise RuntimeError("internal detail /srv/secret")

    monkeypatch.setattr(projects, "upsert_user", broken)
    with TestClient(main.app, raise_server_exceptions=False) as raw:
        response = raw.get("/v1/projects", headers={"X-Studio-User": "dev", "X-Correlation-ID": "trace-1"})
    assert response.status_code == 500
    error = response.json()["error"]
    assert (error["code"], error["correlation_id"]) == ("INTERNAL_ERROR", "trace-1")
    assert "/srv/secret" not in response.text
