"""MCP delegates to the same authenticated API, including byte transfers."""

import base64
import hashlib
import json

import pytest
from studio_api.main import app


@pytest.fixture
def bookmark_target(project_id):
    from studio_api.db import SessionLocal
    from studio_api.models import Resource

    with SessionLocal() as session:
        target = Resource(
            project_id=project_id, name="MCP target", kind="receipt", status="AVAILABLE", created_by="dev"
        )
        session.add(target)
        session.commit()
        return target.id


def rpc(client, method, params=None, *, headers=None):
    response = client.post(
        "/mcp",
        json={"jsonrpc": "2.0", "id": 1, "method": method, "params": params or {}},
        headers={
            "Accept": "application/json, text/event-stream",
            "MCP-Protocol-Version": "2025-11-25",
            **(headers or {}),
        },
    )
    assert response.status_code == 200, response.text
    return response.json()


def call(client, name, args=None, *, user="dev"):
    payload = rpc(client, "tools/call", {"name": name, "arguments": args or {}}, headers={"X-Studio-User": user})
    assert "error" not in payload, payload
    return payload["result"]


def test_mcp_initialize_and_catalog_match_every_user_api(client):
    response = rpc(
        client,
        "initialize",
        {"protocolVersion": "2025-11-25", "capabilities": {}, "clientInfo": {"name": "studio-test", "version": "1"}},
    )
    assert response["result"]["serverInfo"]["name"] == "Winding Field Studio"
    tools = rpc(client, "tools/list")["result"]["tools"]
    expected = {
        (verb.upper(), path)
        for path, methods in app.openapi()["paths"].items()
        if not path.startswith("/v1/workers")
        for verb in methods
        if verb in ("get", "post", "put", "patch", "delete")
    }
    assert {tuple(t["description"].split()[:2]) for t in tools} == expected
    assert all(len(t["name"]) <= 64 for t in tools)
    upload = next(t for t in tools if t["name"] == "append_chunk")
    assert "body_base64" in upload["inputSchema"]["properties"]
    assert next(t for t in tools if t["name"] == "get_project")["annotations"]["readOnlyHint"] is True


def test_mcp_reads_writes_and_preserves_api_errors(client, project_id, bookmark_target):
    result = call(client, "get_project", {"path": {"project_id": project_id}})
    assert not result["isError"]
    assert result["structuredContent"]["body"]["id"] == project_id
    created = call(
        client,
        "create_bookmark",
        {
            "path": {"project_id": project_id},
            "body": {
                "name": "MCP test",
                "target_type": "resource",
                "target_id": bookmark_target,
                "view": {"test": True},
            },
        },
    )
    assert created["structuredContent"]["status"] == 201, created
    bookmark = created["structuredContent"]["body"]["id"]
    removed = call(client, "delete_bookmark", {"path": {"project_id": project_id, "bookmark_id": bookmark}})
    assert not removed["isError"], removed
    missing = call(client, "get_project", {"path": {"project_id": "missing"}})
    assert missing["isError"] and missing["structuredContent"]["status"] == 404
    assert missing["structuredContent"]["body"]["error"]["code"] == "PROJECT_NOT_FOUND"


def test_mcp_cannot_override_identity_or_escape_route(client, project_id):
    for args in [
        {"path": {"project_id": "../projects"}},
        {"path": {"project_id": "a/b"}},
        {"path": {"project_id": "%2e%2e"}},
        {"path": {"project_id": project_id}, "headers": {"Authorization": "Bearer forged"}},
        {"path": {"project_id": project_id}, "headers": {"X-Studio-User": "dev"}},
    ]:
        assert call(client, "get_project", args)["isError"]
    assert call(client, "claim")["isError"]


def test_mcp_preserves_viewer_permissions_and_project_isolation(client, project_id, bookmark_target, monkeypatch):
    from studio_api.db import SessionLocal
    from studio_api.models import Membership
    from studio_api.settings import settings

    monkeypatch.setattr(settings(), "dev_admin", False)
    with SessionLocal() as session:
        session.add(Membership(project_id=project_id, subject="reader", role="viewer"))
        session.commit()
    assert not call(client, "get_project", {"path": {"project_id": project_id}}, user="reader")["isError"]
    result = call(
        client,
        "create_bookmark",
        {
            "path": {"project_id": project_id},
            "body": {"name": "Denied", "target_type": "resource", "target_id": bookmark_target},
        },
        user="reader",
    )
    assert result["isError"] and result["structuredContent"]["status"] == 403
    result = call(client, "get_project", {"path": {"project_id": project_id}}, user="outsider")
    assert result["structuredContent"]["status"] == 403


def test_mcp_binary_upload_has_real_checksum_and_offset_checks(client, project_id):
    data = b"hello\x00MCP\xff"
    started = call(
        client,
        "begin_upload",
        {
            "path": {"project_id": project_id},
            "body": {
                "filename": "mcp.bin",
                "expected_bytes": len(data),
                "expected_sha256": hashlib.sha256(data).hexdigest(),
            },
        },
    )
    upload = started["structuredContent"]["body"]["id"]
    path = {"project_id": project_id, "upload_id": upload}
    bad = call(
        client,
        "append_chunk",
        {"path": path, "headers": {"X-Upload-Offset": 1}, "body_base64": base64.b64encode(data).decode()},
    )
    assert bad["isError"] and bad["structuredContent"]["status"] == 409
    good = call(
        client,
        "append_chunk",
        {"path": path, "headers": {"X-Upload-Offset": 0}, "body_base64": base64.b64encode(data).decode()},
    )
    assert good["structuredContent"]["body"]["offset"] == len(data)
    assert not call(client, "complete_upload", {"path": path})["isError"]


def test_mcp_rejects_untrusted_origin_and_missing_oidc_auth(client, monkeypatch):
    response = client.post(
        "/mcp",
        json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
        headers={"Accept": "application/json, text/event-stream", "Origin": "https://attacker.invalid"},
    )
    assert response.status_code == 403
    from studio_api.settings import settings

    monkeypatch.setattr(settings(), "auth_mode", "oidc")
    response = client.post(
        "/mcp",
        json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
        headers={"Accept": "application/json, text/event-stream"},
    )
    assert response.status_code == 401


@pytest.fixture
def mcp_run(project_id):
    from studio_api.db import SessionLocal
    from studio_api.models import Run
    from studio_api.services.paths import run_output_path

    with SessionLocal() as session:
        run = Run(
            project_id=project_id,
            name="MCP outputs",
            operation_id="test",
            workspace_rel="test",
            state="COMPLETED",
            created_by="dev",
        )
        session.add(run)
        session.commit()
        output = run_output_path(run.id)
        output.mkdir(parents=True)
        return run.id, output


def test_mcp_download_ranges_roundtrip_binary_without_loading_whole_file(client, project_id, mcp_run):
    run_id, output = mcp_run
    data = b"\x89PNG\x00\xff" * 300_000
    (output / "test.png").write_bytes(data)
    args = {"path": {"project_id": project_id, "run_id": run_id}, "query": {"path": "test.png"}}
    result = call(client, "run_output_file", args)["structuredContent"]
    assert result["status"] == 206
    first = base64.b64decode(result["body_base64"])
    assert first == data[:1048576]
    assert result["headers"]["content-range"] == f"bytes 0-1048575/{len(data)}"
    rest = call(client, "run_output_file", {**args, "headers": {"Range": "bytes=1048576-"}})["structuredContent"]
    assert first + base64.b64decode(rest["body_base64"]) == data


def test_mcp_events_are_finite_json_and_query_validation_is_retained(client, project_id, mcp_run):
    run_id, _ = mcp_run
    result = call(
        client, "run_events", {"path": {"project_id": project_id, "run_id": run_id}, "query": {"after": 0, "limit": 1}}
    )
    assert result["structuredContent"]["body"] == {"events": [], "run_id": run_id}
    invalid = call(client, "list_runs", {"path": {"project_id": project_id}, "query": {"limit": 0}})
    assert invalid["isError"]


def test_mcp_does_not_buffer_oversized_responses(client, project_id, mcp_run):
    _, output = mcp_run
    (output / "large.png").write_bytes(b"x" * (5 << 20))
    result = call(
        client,
        "run_output_file",
        {
            "path": {"project_id": project_id, "run_id": mcp_run[0]},
            "query": {"path": "large.png"},
            "headers": {"Range": "bytes=0-5242879"},
        },
    )
    assert result["isError"]
    assert "4 MiB" in result["content"][0]["text"]


def test_mcp_rejects_bad_host_and_oversized_protocol_bodies(client):
    response = client.post(
        "/mcp",
        json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
        headers={"Host": "evil.invalid", "Accept": "application/json, text/event-stream"},
    )
    assert response.status_code == 421
    response = client.post(
        "/mcp",
        content=b" " * ((4 << 20) + 1),
        headers={"Content-Type": "application/json", "Accept": "application/json, text/event-stream"},
    )
    assert response.status_code == 413


def test_mcp_null_optional_headers_are_omitted_not_shared_idempotency_keys(client, project_id, mcp_run):
    path = {"project_id": project_id, "run_id": mcp_run[0]}
    for revision in (1, 2):
        result = call(
            client,
            "run_action",
            {
                "path": path,
                "headers": {"Idempotency-Key": None},
                "body": {"action": "clone", "expected_revision": revision},
            },
        )
        assert result["structuredContent"]["status"] == 202, result
        assert not result["isError"]
    # A supplied key still preserves replay semantics.
    args = {
        "path": path,
        "headers": {"Idempotency-Key": "mcp-replay"},
        "body": {"action": "clone", "expected_revision": 3},
    }
    first = call(client, "run_action", args)["structuredContent"]["body"]
    second = call(client, "run_action", args)["structuredContent"]["body"]
    assert second["id"] == first["id"] and second["replayed"] is True


def test_mcp_obj_byte_ranges_preserve_utf8_bytes_exactly(client, project_id, mcp_run):
    run_id, output = mcp_run
    data = b"# \xc3\xa9\nv 0 0 0\n"
    (output / "test.obj").write_bytes(data)
    args = {"path": {"project_id": project_id, "run_id": run_id}, "query": {"path": "test.obj"}}
    pieces = [
        call(client, "run_output_file", {**args, "headers": {"Range": byte_range}})["structuredContent"]
        for byte_range in ("bytes=0-2", "bytes=3-")
    ]
    assert b"".join(base64.b64decode(piece["body_base64"]) for piece in pieces) == data


def test_mcp_exposes_the_same_public_scan_catalog_as_frontend(client):
    resources = rpc(client, "resources/list")["result"]["resources"]
    assert any(r["uri"] == "studio://public-scans" for r in resources)
    result = rpc(client, "resources/read", {"uri": "studio://public-scans"})["result"]
    scans = json.loads(result["contents"][0]["text"])
    assert any(s["scroll"] == "PHerc0175A" and s["scan"] == "20250521115057" for s in scans)


def test_mcp_reports_unexpected_api_errors_without_internal_detail(client, monkeypatch):
    from studio_api.routers import projects

    def broken(*args, **kwargs):
        raise RuntimeError("internal detail /srv/secret")

    monkeypatch.setattr(projects, "upsert_user", broken)
    result = call(client, "list_projects")
    assert result["isError"] is True
    assert result["structuredContent"]["status"] == 500
    assert result["structuredContent"]["body"]["error"]["code"] == "INTERNAL_ERROR"
    assert "/srv/secret" not in json.dumps(result)
