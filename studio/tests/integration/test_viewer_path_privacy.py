"""Non-admin roles must not receive raw server filesystem paths from viewer endpoints."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

import pytest
from jsonschema import Draft202012Validator
from studio_api.db import SessionLocal
from studio_api.models import Archive, ImportJob, Membership, Resource, ResourceLocation, ResourceRevision, Run
from studio_api.services.paths import cache_root, run_output_path
from studio_api.settings import settings


def _seed_path_bearing_records(project_id: str) -> dict[str, str]:
    config = settings()
    data_root = config.data_root
    import_root = config.import_root_paths[-1]
    local_source = import_root / "private-dataset.zarr"
    local_source.mkdir(parents=True, exist_ok=True)
    archive_path = data_root / "archives" / "project-backup.tar.gz"
    archive_path.parent.mkdir(parents=True, exist_ok=True)
    archive_path.write_bytes(b"archive-bytes")

    cache_file = cache_root() / "reclaimable.bin"
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    cache_file.write_bytes(b"cache-bytes")

    expired_at = datetime.now(timezone.utc) - timedelta(days=30)
    with SessionLocal() as session:
        run = Run(
            project_id=project_id,
            name="expired-run",
            operation_id="wf.run",
            workspace_rel="workspaces/expired-run",
            state="FAILED",
            execution_state="FAILED",
            created_by="dev",
            created_at=expired_at,
            updated_at=expired_at,
        )
        session.add(run)
        session.flush()
        workspace = run_output_path(run.id)
        workspace.mkdir(parents=True, exist_ok=True)
        (workspace / "output.bin").write_bytes(b"x" * 64)

        archive = Archive(
            project_id=project_id,
            path=str(archive_path),
            sha256="a" * 64,
            bytes=13,
            created_by="dev",
        )
        session.add(archive)

        resource = Resource(
            project_id=project_id,
            name="Local dataset",
            kind="ct",
            status="AVAILABLE",
            created_by="dev",
        )
        session.add(resource)
        session.flush()
        revision = ResourceRevision(
            resource_id=resource.id,
            revision_no=1,
            content_sha256="b" * 64,
            bytes=0,
            scientific_meta={},
            created_by="dev",
        )
        session.add(revision)
        session.flush()
        session.add(ResourceLocation(revision_id=revision.id, scheme="local", path=str(local_source)))

        local_import = ImportJob(
            project_id=project_id,
            state="COMPLETED",
            source_kind="register",
            source_path=str(local_source),
            request={"mode": "register", "name": "Local dataset", "source_path": str(local_source)},
            resource_id=resource.id,
            created_by="dev",
        )
        remote_url = "https://user:secret@example.org/ct.zarr?token=abc#frag"
        remote_import = ImportJob(
            project_id=project_id,
            state="COMPLETED",
            source_kind="remote",
            source_path=remote_url,
            request={"mode": "remote", "name": "Remote CT", "source_url": remote_url},
            created_by="dev",
        )
        session.add_all([local_import, remote_import])
        session.commit()
        return {
            "run_id": run.id,
            "workspace": str(workspace),
            "archive_id": archive.id,
            "archive_path": str(archive_path),
            "local_import_id": local_import.id,
            "remote_import_id": remote_import.id,
            "local_source": str(local_source),
            "data_root": str(data_root),
            "import_root": str(import_root),
        }


def _validate_openapi_response(document: dict, method: str, template_path: str, status_code: int, body: dict) -> None:
    schema = document["paths"][template_path][method.lower()]["responses"][str(status_code)]["content"][
        "application/json"
    ]["schema"]
    Draft202012Validator(document).evolve(schema=schema).validate(body)


@pytest.mark.parametrize("role", ["viewer", "operator", "admin"])
def test_viewer_endpoints_gate_server_paths_by_role(client, headers, project_id, monkeypatch, role):
    seeded = _seed_path_bearing_records(project_id)
    with SessionLocal() as session:
        session.add(Membership(project_id=project_id, subject=f"{role}-user", role=role))
        session.commit()

    openapi = client.get("/openapi.json").json()
    monkeypatch.setattr(settings(), "dev_admin", False)
    caller = {"X-Studio-User": f"{role}-user"}
    expect_paths = role == "admin"

    checks = [
        ("GET", "/v1/projects/{project_id}/storage/roots", f"/v1/projects/{project_id}/storage/roots", None),
        (
            "POST",
            "/v1/projects/{project_id}/storage/retention/preview",
            f"/v1/projects/{project_id}/storage/retention/preview",
            {"dry_run": True, "grace_days": 0, "include_cache": True},
        ),
        ("GET", "/v1/projects/{project_id}/archives", f"/v1/projects/{project_id}/archives", None),
        ("GET", "/v1/projects/{project_id}/imports", f"/v1/projects/{project_id}/imports", None),
        (
            "GET",
            "/v1/projects/{project_id}/imports/{import_id}",
            f"/v1/projects/{project_id}/imports/{seeded['local_import_id']}",
            None,
        ),
    ]

    responses: dict[str, dict] = {}
    for method, template, url, body in checks:
        resp = client.request(method, url, headers=caller, json=body)
        assert resp.status_code == 200, (role, method, url, resp.text)
        payload = resp.json()
        _validate_openapi_response(openapi, method, template, 200, payload)
        serialized = json.dumps(payload)
        if not expect_paths:
            assert seeded["data_root"] not in serialized, (role, method, url, serialized)
            assert seeded["import_root"] not in serialized, (role, method, url, serialized)
        responses[template] = payload

    # 1. Storage roots
    roots = responses["/v1/projects/{project_id}/storage/roots"]["roots"]
    assert roots
    for root in roots:
        if expect_paths:
            assert root["path"].startswith(seeded["data_root"])
        else:
            assert "path" not in root

    # 2. Retention preview
    candidates = responses["/v1/projects/{project_id}/storage/retention/preview"]["candidates"]
    ws_candidate = next(
        item for item in candidates if item["kind"] == "workspace" and item["run_id"] == seeded["run_id"]
    )
    if expect_paths:
        assert ws_candidate["path"] == seeded["workspace"]
    else:
        assert "path" not in ws_candidate

    # 3. Archives
    archives = responses["/v1/projects/{project_id}/archives"]["archives"]
    archive_row = next(item for item in archives if item["id"] == seeded["archive_id"])
    if expect_paths:
        assert archive_row["path"] == seeded["archive_path"]
    else:
        assert "path" not in archive_row

    # 4. Imports list (local + remote)
    imports = {item["id"]: item for item in responses["/v1/projects/{project_id}/imports"]["imports"]}
    local_item = imports[seeded["local_import_id"]]
    remote_item = imports[seeded["remote_import_id"]]
    assert remote_item["source"] == "https://example.org/ct.zarr"
    if expect_paths:
        assert local_item["source"] == seeded["local_source"]
        assert local_item["resource"]["source"] == {"kind": "local", "uri": seeded["local_source"]}
    else:
        assert local_item["source"] is None
        assert local_item["resource"]["source"] == {"kind": "local", "uri": None}

    # 5. Single import get
    single_local = responses["/v1/projects/{project_id}/imports/{import_id}"]
    if expect_paths:
        assert single_local["source"] == seeded["local_source"]
        assert single_local["resource"]["source"] == {"kind": "local", "uri": seeded["local_source"]}
    else:
        assert single_local["source"] is None
        assert single_local["resource"]["source"] == {"kind": "local", "uri": None}

    # Remote single import get preserves sanitized URL for all roles
    single_remote = client.get(f"/v1/projects/{project_id}/imports/{seeded['remote_import_id']}", headers=caller)
    assert single_remote.status_code == 200
    assert single_remote.json()["source"] == "https://example.org/ct.zarr"


def test_admin_retention_apply_still_deletes_eligible_workspace(client, headers, project_id, monkeypatch):
    seeded = _seed_path_bearing_records(project_id)
    with SessionLocal() as session:
        session.add(Membership(project_id=project_id, subject="project-admin", role="admin"))
        session.commit()
    monkeypatch.setattr(settings(), "dev_admin", False)
    admin_headers = {"X-Studio-User": "project-admin"}

    workspace = run_output_path(seeded["run_id"])
    assert workspace.exists()

    apply_resp = client.post(
        f"/v1/projects/{project_id}/storage/retention/apply",
        headers=admin_headers,
        json={"dry_run": False, "grace_days": 0, "include_cache": False},
    )
    assert apply_resp.status_code == 200, apply_resp.text
    payload = apply_resp.json()
    assert payload["removed"] == 1
    assert payload["freed_bytes"] >= 64
    assert payload["preview"]["candidates"][0]["path"] == seeded["workspace"]
    assert not workspace.exists()
