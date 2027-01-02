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


def test_client_supplied_path_parameters_are_refused_across_operations(client, headers, project_id, monkeypatch):
    from studio_science import probes

    lasagna_calls: list[object] = []

    def fail_lasagna(lasagna_python=None):
        lasagna_calls.append(lasagna_python)
        raise AssertionError("probe.lasagna must not be invoked when parameters include a path")

    monkeypatch.setattr(probes, "lasagna", fail_lasagna)

    cases = [
        (
            "ct.run.ct-only.classical.native",
            {
                "source": "/nonexistent/source-sentinel",
                "lasagna_python": "/nonexistent/probe-sentinel",
                "until": "field",
            },
        ),
        (
            "ct.run.ct-only.qual-v2.native",
            {
                "source": "/nonexistent/source-sentinel",
                "lasagna_python": "/nonexistent/probe-sentinel",
                "until": "field",
            },
        ),
        ("ct.run.ct-only.classical.native", {"fibres": "/etc/passwd"}),
        ("ct.run.ct-only.classical.native", {"lasagna_input": "/etc/passwd"}),
        ("ct.run.ct-only.classical.native", {"flattening_config": "/etc/passwd"}),
        ("export.sheets.native", {"source": "/etc/passwd"}),
        ("export.sheets.native", {"flattening_config": "/etc/passwd"}),
        ("export.sheets.native", {"field_path": "/etc/passwd"}),
        ("export.sheets.native", {"mesh_bundle": "/etc/passwd"}),
        ("prepared.mesh", {"config": "/etc/passwd"}),
        ("prepared.mesh", {"field_path": "/etc/passwd"}),
        ("prepared.mesh", {"mesh": "/etc/passwd"}),
        ("prepared.mesh", {"then_flatten": True, "flatten_cli_config": "/etc/passwd"}),
    ]
    for recipe_id, parameters in cases:
        response = client.post(
            f"/v1/projects/{project_id}/plans",
            headers=headers,
            json={"recipe_id": recipe_id, "parameters": parameters, "input_revisions": {}},
        )
        assert response.status_code == 422, (recipe_id, parameters, response.text)
        assert response.json()["error"]["code"] == "SERVER_OWNED_PATH", (recipe_id, parameters, response.text)
    assert lasagna_calls == []


def test_stage_parameter_names_excludes_all_path_parameters():
    from studio_adapters.registry import get_adapter
    from studio_api.services.stages import stage_parameter_names
    from studio_contracts.snapshot import load_contract

    for operation_id in load_contract().operations:
        adapter = get_adapter(operation_id)
        path_params = {
            name for name, spec in adapter.contract["parameters"].items() if spec.get("value_kind") == "path"
        }
        allowed = set(stage_parameter_names(operation_id))
        assert not (allowed & path_params), (operation_id, sorted(allowed & path_params))


def _write_zarr_level(level_dir: Path, *, shape: list[int], chunks: list[int], dtype: str) -> None:
    level_dir.mkdir(parents=True, exist_ok=True)
    (level_dir / ".zarray").write_text(
        json.dumps(
            {
                "zarr_format": 2,
                "shape": shape,
                "chunks": chunks,
                "dtype": dtype,
                "compressor": None,
                "filters": None,
                "fill_value": 0,
                "order": "C",
                "dimension_separator": ".",
            }
        )
    )


def test_array_endpoints_reject_zarr_level_traversal_and_symlinks(client, headers, tmp_path):
    import os
    import urllib.parse

    from studio_api import db
    from studio_api.models import Artifact, Resource, ResourceLocation, ResourceRevision

    attacker_project = client.post(
        "/v1/projects", headers=headers, json={"slug": "proj-attacker", "name": "proj-attacker"}
    ).json()["id"]
    victim_project = client.post(
        "/v1/projects", headers=headers, json={"slug": "proj-victim", "name": "proj-victim"}
    ).json()["id"]
    added = client.post(
        f"/v1/projects/{attacker_project}/memberships",
        headers=headers,
        json={"subject": "bob", "role": "viewer"},
    )
    assert added.status_code == 201
    bob_headers = {"X-Studio-User": "bob"}

    # Prepare attacker managed Zarr store, victim managed Zarr store, and outside host Zarr store.
    managed_root = Path(settings().data_root) / "managed-data"
    attacker_zarr = managed_root / "attacker.zarr"
    _write_zarr_level(attacker_zarr / "0", shape=[4, 4, 4], chunks=[2, 2, 2], dtype="<u2")
    _write_zarr_level(attacker_zarr / "a" / "b", shape=[2, 2, 2], chunks=[1, 1, 1], dtype="<u2")

    victim_zarr = managed_root / "victim.zarr"
    _write_zarr_level(victim_zarr / "0", shape=[13, 37, 42], chunks=[1, 1, 1], dtype="<u2")

    outside_zarr = tmp_path / "outside.zarr"
    _write_zarr_level(outside_zarr, shape=[99, 88, 77], chunks=[1, 1, 1], dtype="<f4")

    os.symlink(victim_zarr / "0", attacker_zarr / "symlink_outside")
    os.symlink(attacker_zarr / "0", attacker_zarr / "symlink_inside")

    plan = client.post(
        f"/v1/projects/{attacker_project}/plans",
        headers=headers,
        json={"recipe_id": RECIPE, "parameters": {}, "input_revisions": {}},
    ).json()
    run = client.post(
        f"/v1/projects/{attacker_project}/runs",
        headers=headers,
        json={
            "name": "attacker-run",
            "recipe_id": RECIPE,
            "parameters": {},
            "input_revisions": {},
            "plan_id": plan["id"],
        },
    ).json()

    artifact_zarr = Path(settings().data_root) / "workspaces" / run["id"] / "cli-output" / "surfaces.zarr"
    _write_zarr_level(artifact_zarr / "0", shape=[6, 6, 6], chunks=[2, 2, 2], dtype="<u2")
    _write_zarr_level(artifact_zarr / "a" / "b", shape=[2, 2, 2], chunks=[1, 1, 1], dtype="<u2")
    os.symlink(outside_zarr, artifact_zarr / "symlink_outside")
    os.symlink(artifact_zarr / "0", artifact_zarr / "symlink_inside")

    with db.session_scope() as session:
        att_res = Resource(project_id=attacker_project, name="att-ct", kind="ct", status="AVAILABLE", created_by="dev")
        vic_res = Resource(project_id=victim_project, name="vic-ct", kind="ct", status="AVAILABLE", created_by="dev")
        session.add_all([att_res, vic_res])
        session.flush()
        att_rev = ResourceRevision(
            resource_id=att_res.id,
            revision_no=1,
            content_sha256="a" * 64,
            bytes=10,
            media_type="application/x-zarr",
            schema="studio.ct/v1",
            scientific_meta={},
            created_by="dev",
        )
        vic_rev = ResourceRevision(
            resource_id=vic_res.id,
            revision_no=1,
            content_sha256="b" * 64,
            bytes=10,
            media_type="application/x-zarr",
            schema="studio.ct/v1",
            scientific_meta={},
            created_by="dev",
        )
        session.add_all([att_rev, vic_rev])
        session.flush()
        session.add_all(
            [
                ResourceLocation(
                    revision_id=att_rev.id, scheme="managed", path=str(attacker_zarr), size=10, is_managed=True
                ),
                ResourceLocation(
                    revision_id=vic_rev.id, scheme="managed", path=str(victim_zarr), size=10, is_managed=True
                ),
            ]
        )
        art = Artifact(
            project_id=attacker_project,
            run_id=run["id"],
            kind="ct_zarr",
            relative_path="surfaces.zarr",
            bytes=10,
            sha256="c" * 64,
            verified=True,
        )
        session.add(art)
        session.flush()
        att_rev_id = att_rev.id
        att_art_id = art.id

    rev_url = f"/v1/projects/{attacker_project}/revisions/{att_rev_id}/array"
    art_url = f"/v1/projects/{attacker_project}/artifacts/{att_art_id}/array"

    # Valid single-segment level succeeds on both endpoints.
    rev_ok = client.get(f"{rev_url}?level=0", headers=bob_headers)
    assert rev_ok.status_code == 200, rev_ok.text
    assert rev_ok.json()["shape_zyx"] == [4, 4, 4]
    assert rev_ok.json()["level"] == "0"

    art_ok = client.get(f"{art_url}?level=0", headers=bob_headers)
    assert art_ok.status_code == 200, art_ok.text
    assert art_ok.json()["shape_zyx"] == [6, 6, 6]
    assert art_ok.json()["level"] == "0"

    # Core proof checks: cross-project victim Zarr via absolute level & outside host Zarr via artifact_array.
    victim_level = urllib.parse.quote(str(victim_zarr / "0"), safe="")
    resp_victim = client.get(f"{rev_url}?level={victim_level}", headers=bob_headers)
    assert resp_victim.status_code == 422
    assert resp_victim.json()["error"]["code"] == "UNSAFE_PATH"

    outside_level = urllib.parse.quote(str(outside_zarr), safe="")
    resp_outside = client.get(f"{art_url}?level={outside_level}", headers=bob_headers)
    assert resp_outside.status_code == 422
    assert resp_outside.json()["error"]["code"] == "UNSAFE_PATH"

    # Traversal, nested, dot, empty, and backslash levels are rejected on both endpoints.
    unsafe_levels = [
        "",
        ".",
        "..",
        "../victim.zarr/0",
        "a/b",
        "a\\b",
        "..\\victim.zarr",
        str(tmp_path / "outside.zarr"),
    ]
    for endpoint in (rev_url, art_url):
        for bad_level in unsafe_levels:
            encoded = urllib.parse.quote(bad_level, safe="")
            resp = client.get(f"{endpoint}?level={encoded}", headers=bob_headers)
            assert resp.status_code == 422, (endpoint, bad_level, resp.text)
            assert resp.json()["error"]["code"] == "UNSAFE_PATH", (endpoint, bad_level, resp.text)

        # Symlinked level directories are rejected.
        resp_sym_out = client.get(f"{endpoint}?level=symlink_outside", headers=bob_headers)
        assert resp_sym_out.status_code == 422
        assert resp_sym_out.json()["error"]["code"] in {"UNSAFE_PATH", "SYMLINK_REJECTED"}

        resp_sym_in = client.get(f"{endpoint}?level=symlink_inside", headers=bob_headers)
        assert resp_sym_in.status_code == 422
        assert resp_sym_in.json()["error"]["code"] == "SYMLINK_REJECTED"

        # Missing valid level preserves 422 NOT_A_ZARR_STORE without leaking host paths.
        resp_missing = client.get(f"{endpoint}?level=9", headers=bob_headers)
        assert resp_missing.status_code == 422
        assert resp_missing.json()["error"]["code"] == "NOT_A_ZARR_STORE"
        assert str(settings().data_root) not in resp_missing.text


def _iter_v1_api_routes(app):
    from fastapi.routing import APIRoute

    for route in app.routes:
        if hasattr(route, "effective_route_contexts"):
            for ctx in route.effective_route_contexts():
                if isinstance(ctx.original_route, APIRoute) and ctx.path.startswith("/v1"):
                    yield ctx.path, ctx.methods, ctx.dependant
        elif isinstance(route, APIRoute) and route.path.startswith("/v1"):
            yield route.path, route.methods, route.dependant


def _collect_dependency_calls(dependant) -> set:
    calls = set()
    stack = [dependant]
    while stack:
        current = stack.pop()
        if current.call is not None:
            calls.add(current.call)
        stack.extend(current.dependencies)
    return calls


def test_v1_route_auth_parity(client, monkeypatch):
    from studio_api import main as api_main
    from studio_api.auth import current_principal
    from studio_api.routers.workers import current_worker

    principal_authenticated: set[tuple[str, str]] = set()
    worker_authenticated: set[tuple[str, str]] = set()
    unauthenticated: set[tuple[str, str]] = set()

    for path, methods, dependant in _iter_v1_api_routes(api_main.app):
        deps = _collect_dependency_calls(dependant)
        for method in methods:
            if method in {"HEAD", "OPTIONS"}:
                continue
            route_key = (method, path)
            if current_principal in deps:
                principal_authenticated.add(route_key)
            elif current_worker in deps or route_key == ("POST", "/v1/workers/register"):
                # POST /v1/workers/register authenticates via the deployment bootstrap token in its payload.
                worker_authenticated.add(route_key)
            else:
                unauthenticated.add(route_key)

    assert principal_authenticated, "expected registered /v1 routes requiring principal auth"
    assert ("GET", "/v1/capabilities") in principal_authenticated

    expected_unauthenticated = (
        {("GET", "/v1/operations")}
        if settings().native_only
        else {
            ("GET", "/v1/operations"),
            ("GET", "/v1/recipes"),
            ("GET", "/v1/recipes/{recipe_id}"),
        }
    )
    assert unauthenticated == expected_unauthenticated

    # Verify runtime enforcement: GET /v1/capabilities rejects anonymous requests with 401
    # while GET /v1/operations remains an unauthenticated read-only catalog endpoint.
    monkeypatch.setenv("STUDIO_AUTH_MODE", "oidc")
    settings.cache_clear()
    try:
        cap_resp = client.get("/v1/capabilities")
        assert cap_resp.status_code == 401, cap_resp.text
        assert cap_resp.json()["error"]["code"] == "UNAUTHENTICATED"

        ops_resp = client.get("/v1/operations")
        assert ops_resp.status_code == 200, ops_resp.text
        assert "operations" in ops_resp.json()
    finally:
        monkeypatch.undo()
        settings.cache_clear()
