"""MCP delegates to the same authenticated API, including byte transfers."""

import asyncio
import base64
import hashlib
import json
import re
from pathlib import Path
from typing import Annotated

import pytest
from jsonschema import Draft202012Validator
from studio_api.main import app


@pytest.mark.parametrize("failure", ["missing-end", "short", "read-error"])
def test_mcp_refuses_truncated_download(failure):
    from studio_api.mcp_server import _dispatch

    async def interrupted(scope, receive, send):
        await send({"type": "http.response.start", "status": 206, "headers": [(b"content-length", b"12")]})
        await send({"type": "http.response.body", "body": b"first", "more_body": failure != "short"})
        if failure == "read-error":
            raise OSError("interrupted")

    with pytest.raises(ValueError, match="Incomplete API response"):
        asyncio.run(_dispatch(interrupted, "GET", "/test", query={}, headers={}, body=b""))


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


@pytest.mark.parametrize(
    "invalid", ['"mode":"resident","mode":"session"', '"maxiter":-0', '"maxiter":1e3', '"maxiter":1000.0']
)
def test_native_json_rejected_before_admission(client, headers, project_id, invalid):
    body = '{"inputs":{"input.npy":"unused"},"recipe":{"solver":{' + invalid + "}}}"
    request = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {"name": "start_engine_run", "arguments": {"path": {"project_id": project_id}, "body": "BODY"}},
    }
    for route, data in (
        (f"/v1/projects/{project_id}/engine/runs", body),
        ("/mcp", json.dumps(request).replace('"BODY"', body)),
    ):
        response = client.post(
            route,
            headers={**headers, "Content-Type": "application/json", "Accept": "application/json, text/event-stream"},
            content=data,
        )
        if response.status_code == 200:
            assert response.json()["result"]["structuredContent"]["status"] == 422
        else:
            assert response.status_code == 422, response.text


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
    for tool in tools:
        method, path = tool["description"].split()[:2]
        operation = app.openapi()["paths"][path][method.lower()]
        schema = tool["outputSchema"]
        assert schema["x-studio-result-version"] == operation["x-studio-result-version"] == "1.0.0"
        assert schema["type"] == "object"
        assert "#/components/" not in json.dumps(schema)
        Draft202012Validator.check_schema(schema)
        validator = Draft202012Validator(schema)
        assert not validator.is_valid({"status": 200, "headers": {}, "body": {"unknown": 1}})
        assert not validator.is_valid({"status": 422, "headers": {}, "body": {"detail": []}})
    upload = next(t for t in tools if t["name"] == "append_chunk")
    assert "body_base64" in upload["inputSchema"]["properties"]
    assert next(t for t in tools if t["name"] == "get_project")["annotations"]["readOnlyHint"] is True


def test_http_and_mcp_result_contracts(client, headers, project_id, bookmark_target):
    document = client.get("/openapi.json").json()
    tools = {tool["name"]: tool for tool in rpc(client, "tools/list")["result"]["tools"]}
    for methods in document["paths"].values():
        for operation in methods.values():
            assert operation["x-studio-result-version"] == "1.0.0"
            responses = operation["responses"]
            assert {"4XX", "422", "5XX"} <= responses.keys()
            for code, response in responses.items():
                if code == "204":
                    assert "content" not in response
                else:
                    for media in response["content"].values():
                        Draft202012Validator.check_schema(media["schema"])

    def check(name, args, code, expected):
        tool = tools[name]
        method, path = tool["description"].split()[:2]
        operation = document["paths"][path][method.lower()]
        reply = operation["responses"].get(str(code)) or operation["responses"]["4XX"]
        http = client.request(method, path.format(**args.get("path", {})), headers=headers, params=args.get("query"))
        assert http.status_code == code
        schema = reply["content"]["application/json"]["schema"]
        validator = Draft202012Validator(document).evolve(schema=schema)
        validator.validate(http.json())
        result = call(client, name, args)
        assert result["isError"] == (code >= 400)
        content = result["structuredContent"]
        output = Draft202012Validator(tool["outputSchema"])
        output.validate(content)
        assert content["status"] == code
        assert json.loads(result["content"][0]["text"]) == content
        if expected is not None:
            assert content["body"] == http.json() == expected
        else:
            assert content["body"]["error"]["code"] == http.json()["error"]["code"]
        assert not validator.is_valid({"unexpected": True})
        assert not output.is_valid({**content, "body_base64": "YQ=="})
        assert not output.is_valid({**content, "status": 200 if code >= 400 else 404})

    check("healthz", {}, 200, {"status": "ok", "service": "studio-api"})
    check("get_project", {"path": {"project_id": "missing"}}, 404, None)
    rejected = call(client, "list_projects", {"query": {"extra": "no"}})
    assert rejected["isError"] and "structuredContent" not in rejected
    check("list_runs", {"path": {"project_id": project_id}, "query": {"extra": "no"}}, 422, None)
    check("list_runs", {"path": {"project_id": project_id}}, 200, {"runs": [], "next_cursor": None, "total": 0})
    project = {"project_id": project_id}
    projects = call(client, "list_projects")["structuredContent"]
    listing = Draft202012Validator(tools["list_projects"]["outputSchema"])
    listing.validate(projects)
    first = projects["body"]["projects"][0]
    assert first["id"] == project_id
    for invalid in ({**first, "id": 42}, {**first, "private": True}, {k: v for k, v in first.items() if k != "role"}):
        assert not listing.is_valid({**projects, "body": {"projects": [invalid]}})
    assert not listing.is_valid({**projects, "headers": {"authorization": "invalid"}})
    view = {"camera": {"center": [0, 2.25, None]}, "enabled": True}
    body = {"name": "view", "target_type": "resource", "target_id": bookmark_target, "view": view}
    posted = call(client, "create_bookmark", {"path": project, "body": body})["structuredContent"]
    Draft202012Validator(tools["create_bookmark"]["outputSchema"]).validate(posted)
    assert posted["status"] == 201 and posted["body"]["view"] == view
    path = {**project, "bookmark_id": posted["body"]["id"]}
    deleted = call(client, "delete_bookmark", {"path": path})["structuredContent"]
    empty = Draft202012Validator(tools["delete_bookmark"]["outputSchema"])
    empty.validate(deleted)
    assert deleted["status"] == 204 and deleted["body"] is None
    assert not empty.is_valid({**deleted, "body": {}})


def test_result_contract_ranges_and_text(client, headers, project_id, mcp_run):
    run_id, output = mcp_run
    (output / "model.obj").write_bytes(b"v 1 2 3\n")
    tools = {tool["name"]: tool for tool in rpc(client, "tools/list")["result"]["tools"]}
    tool = tools["run_output_file"]
    path = tool["description"].split()[1]
    replies = app.openapi()["paths"][path]["get"]["responses"]
    assert replies["200"]["content"]["text/plain"]["schema"]["format"] == "binary"
    assert "multipart/byteranges" in replies["206"]["content"]
    validator = Draft202012Validator(tool["outputSchema"])
    params = {"project_id": project_id, "run_id": run_id}
    query = {"path": "model.obj"}
    for span, status in (("bytes=0-2", 206), ("bytes=100-", 416)):
        extra = {"Range": span}
        response = client.get(path.format(**params), headers={**headers, **extra}, params=query)
        result = call(client, "run_output_file", {"path": params, "query": query, "headers": extra})
        envelope = result["structuredContent"]
        assert envelope["status"] == response.status_code == status
        validator.validate(envelope)
        if status == 206:
            assert base64.b64decode(envelope["body_base64"]) == response.content == b"v 1"
            assert not validator.is_valid({**envelope, "body_base64": "!"})
            assert not validator.is_valid({**envelope, "body": None})
        else:
            assert result["isError"] and envelope["body"] == (response.text or None)
            Draft202012Validator(replies["416"]["content"]["text/plain"]["schema"]).validate(response.text)
    events = tools["run_events"]["description"].split()[1]
    media = app.openapi()["paths"][events]["get"]["responses"]["200"]["content"]
    assert media["text/event-stream"]["schema"] == {"type": "string"}
    assert "application/json" in media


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
        {"path": {"project_id": project_id}, "body": {}},
        {"path": {"project_id": project_id, "other": "unused"}},
        {"path": {"project_id": project_id}, "headers": []},
    ]:
        assert call(client, "get_project", args)["isError"]
    assert call(client, "claim")["isError"]


@pytest.mark.parametrize("body", [{}, {"bytes": None}, {"bytes": True}, {"bytes": "1"}, {"bytes": 1, "extra": 2}])
def test_mcp_preserves_body_validation_details(client, headers, project_id, body):
    path = {"project_id": project_id}
    direct = client.post(f"/v1/projects/{project_id}/storage/reservations", headers=headers, json=body)
    result = call(client, "create_reservation", {"path": path, "body": body})["structuredContent"]
    assert result["status"] == direct.status_code == 422
    error = result["body"]["error"]
    assert error["code"] == direct.json()["error"]["code"] == "INVALID_REQUEST"
    assert error["reason_details"] == direct.json()["error"]["reason_details"]


@pytest.mark.parametrize("query", [{"limit": "1"}, {"limit": None}, {"q": True}, {"limit": ""}, {"extra": 1}])
def test_mcp_query_uses_http_wire_values(client, headers, project_id, mcp_run, query):
    params = {key: value for key, value in query.items() if value is not None}
    direct = client.get(f"/v1/projects/{project_id}/runs", headers=headers, params=params)
    result = call(client, "list_runs", {"path": {"project_id": project_id}, "query": query})["structuredContent"]
    assert result["status"] == direct.status_code
    if "extra" in query or query.get("limit") == "":
        assert direct.status_code == 422
        assert result["body"]["error"]["reason_details"] == direct.json()["error"]["reason_details"]
    else:
        assert direct.status_code == 200
        assert result["body"] == direct.json()


def test_declared_query_includes_nested_dependencies_with_aliases():
    from fastapi import Depends, FastAPI, Query
    from fastapi.testclient import TestClient
    from studio_api.main import declared_query
    from studio_api.mcp_server import _catalog

    sample = FastAPI(dependencies=[Depends(declared_query)])

    def page_size(size: Annotated[int, Query(alias="page-size", ge=1)]):
        return size

    def paging(size: Annotated[int, Depends(page_size)]):
        return size

    @sample.get("/items")
    def items(size: Annotated[int, Depends(paging)]):
        return {"size": size}

    tool, _, _ = _catalog(sample)["items"]
    assert "page-size" in tool.inputSchema["properties"]["query"]["properties"]
    with TestClient(sample) as client:
        assert client.get("/items?page-size=3").json() == {"size": 3}
        assert client.get("/items?page-size=0").status_code == 422
        rejected = client.get("/items?page-size=3&size=2")
        assert rejected.status_code == 422
        assert rejected.json()["detail"][0]["loc"] == ["query", "size"]


@pytest.mark.parametrize("kind,cuda", [("cpu", True), ("cuda", False)])
def test_runtime_conflict_identifies_cuda(client, headers, kind, cuda):
    body = {"name": "incompatible", "kind": kind, "cuda": cuda}
    direct = client.post("/v1/admin/runtimes", headers=headers, json=body)
    result = call(client, "create_runtime", {"body": body})["structuredContent"]
    assert direct.status_code == result["status"] == 422
    details = result["body"]["error"]["reason_details"]
    assert details == direct.json()["error"]["reason_details"]
    assert details["errors"][0]["loc"] == ["body", "cuda"]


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


def test_mcp_upload_limit_is_decoded_bytes(client, project_id):
    data = b"x" * (1 << 20)
    args = {"path": {"project_id": project_id}, "body": {"filename": "limit.bin", "expected_bytes": len(data)}}
    upload = call(client, "begin_upload", args)["structuredContent"]["body"]
    args = {"path": {**args["path"], "upload_id": upload["id"]}, "headers": {"X-Upload-Offset": "0"}}
    too_large = call(client, "append_chunk", {**args, "body_base64": base64.b64encode(data + b"x").decode()})
    assert too_large["isError"] and "1 MiB" in too_large["content"][0]["text"]
    accepted = call(client, "append_chunk", {**args, "body_base64": base64.b64encode(data).decode()})
    assert accepted["structuredContent"]["body"]["offset"] == len(data)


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
    suffix = call(
        client, "run_output_file", {**args, "headers": {"Range": "bytes=-7", "If-Range": result["headers"]["etag"]}}
    )
    assert base64.b64decode(suffix["structuredContent"]["body_base64"]) == data[-7:]
    multi = call(client, "run_output_file", {**args, "headers": {"Range": "bytes=0-1,5-6"}})["structuredContent"]
    assert multi["status"] == 206 and "multipart/byteranges" in multi["headers"]["content-type"]


def test_transport_identifiers_and_correlation(client, project_id):
    from studio_api.db import SessionLocal
    from studio_api.models import Project

    key = "test: café +"
    with SessionLocal() as session:
        session.add(Project(id=key, name="Example", slug="example-test", created_by="dev"))
        session.commit()
    result = rpc(
        client,
        "tools/call",
        {"name": "get_project", "arguments": {"path": {"project_id": key}}},
        headers={"X-Studio-User": "dev", "X-Correlation-ID": "request-123"},
    )["result"]["structuredContent"]
    assert result["body"]["id"] == key
    assert result["headers"]["x-correlation-id"] == "request-123"


def test_correlation_on_routes_without_explicit_header(client, project_id, monkeypatch, tmp_path):
    from studio_api.routers import engine

    class Queue:
        def status(self, folder):
            return {"run_id": folder.name}

    monkeypatch.setattr(engine, "queue", Queue)
    monkeypatch.setattr(engine, "project_dir", lambda project: tmp_path / project)
    for name, args in (
        ("healthz", {}),
        ("get_project", {"path": {"project_id": project_id}}),
        ("get_engine_run", {"path": {"project_id": project_id, "run_id": "1" * 32}}),
    ):
        trace = {"X-Correlation-ID": "paridad"}
        params = {"name": name, "arguments": args}
        outer = rpc(client, "tools/call", params, headers={"X-Studio-User": "dev", **trace})["result"]
        inner = call(client, name, {**args, "headers": trace})
        lower = call(client, name, {**args, "headers": {"x-correlation-id": "paridad"}})
        for result in (outer, inner, lower):
            assert result["structuredContent"]["status"] == 200
            assert result["structuredContent"]["headers"]["x-correlation-id"] == "paridad"


@pytest.mark.parametrize("trace", [None, "trace:" + "a" * 58])
def test_rpc_correlation_reaches_audit(client, project_id, trace, monkeypatch):
    from sqlalchemy import select
    from studio_api.db import SessionLocal
    from studio_api.models import AuditEvent
    from studio_api.services import storage_admin

    reserve = storage_admin.reserve

    def capture(session, **kwargs):
        assert kwargs["correlation_id"] == (trace or "")
        return reserve(session, **kwargs)

    monkeypatch.setattr(storage_admin, "reserve", capture)
    args = {"path": {"project_id": project_id}, "body": {"bytes": 1}}
    params = {"name": "create_reservation", "arguments": args}
    headers = {"X-Studio-User": "dev"}
    if trace:
        headers["X-Correlation-ID"] = trace
    result = rpc(client, "tools/call", params, headers=headers)["result"]["structuredContent"]
    correlation = result["headers"]["x-correlation-id"]
    assert correlation and (trace is None or trace == correlation)
    assert not {"authorization", "x-studio-user", "set-cookie"} & result["headers"].keys()
    with SessionLocal() as session:
        event = session.scalar(select(AuditEvent).filter_by(action="storage.reserve", object_id=result["body"]["id"]))
        assert event.correlation_id == correlation
    if trace:
        args["headers"] = {"x-correlation-id": "override"}
        assert rpc(client, "tools/call", params, headers=headers)["result"]["isError"]


@pytest.mark.parametrize("trace", [1, 1.0, 0, -1, True, False])
def test_mcp_correlation_uses_http_scalar_text(client, headers, trace):
    direct = client.get("/healthz", headers={**headers, "X-Correlation-ID": str(trace)})
    result = call(client, "healthz", {"headers": {"X-Correlation-ID": trace}})["structuredContent"]
    assert result["status"] == direct.status_code == 200
    assert result["headers"]["x-correlation-id"] == direct.headers["x-correlation-id"] == str(trace)


@pytest.mark.parametrize("trace", ["", "a" * 65, "bad trace", "bad/trace"])
def test_invalid_correlation_is_never_echoed(client, headers, trace):
    result = call(client, "healthz", {"headers": {"X-Correlation-ID": trace}})["structuredContent"]
    assert result["status"] == 422 and "x-correlation-id" not in result["headers"]
    for url in ("/v1/projects", "/mcp"):
        response = client.get(url, headers={**headers, "X-Correlation-ID": trace})
        assert response.status_code == 422
        assert "x-correlation-id" not in response.headers
        assert result["body"] == response.json()
        assert response.json()["error"]["reason_details"]["errors"][0]["loc"] == ["header", "x-correlation-id"]


def test_mcp_read_to_end_and_detect_replacement(client, project_id, mcp_run):
    from studio_api.mcp_server import iter_download

    run_id, output = mcp_run
    data = b"v 0 1 2\n".ljust(5_243_008, b" ")
    file = output / "large.obj"
    file.write_bytes(data)
    args = {"path": {"project_id": project_id, "run_id": run_id}, "query": {"path": file.name}}

    def read(headers):
        return call(client, "run_output_file", {**args, "headers": headers})["structuredContent"]

    pieces = list(iter_download(read, sha256=hashlib.sha256(data).hexdigest()))
    assert b"".join(pieces) == data
    assert len(pieces[-1]) == 128
    stream = iter_download(read)
    assert next(stream) == data[: 1 << 20]
    file.write_bytes(b"new version")
    with pytest.raises(ValueError, match="partial download"):
        next(stream)


@pytest.mark.parametrize("change", ["etag", "x-studio-mesh-binding", "content-range", "digest"])
def test_mcp_reader_refuses_mixed_downloads(change):
    from studio_api.mcp_server import iter_download

    def read(headers):
        start = int(headers["Range"].split("=")[1].split("-")[0])
        meta = {"etag": '"v1"', "x-studio-mesh-binding": "mesh", "content-range": f"bytes {start}-{start}/2"}
        if start:
            assert headers["If-Range"] == '"v1"'
            if change != "digest":
                meta[change] = "bytes 0-0/2" if change == "content-range" else '"v2"'
        return {"status": 206, "headers": meta, "body_base64": "YQ=="}

    with pytest.raises(ValueError, match="version|range|SHA-256"):
        list(iter_download(read, binding="mesh", sha256=hashlib.sha256(b"ab").hexdigest()))


def test_filtered_runs_and_effective_role(client, headers, project_id, mcp_run):
    from sqlalchemy import select
    from studio_api.db import SessionLocal
    from studio_api.models import Experiment, ExperimentTrial, Membership

    with SessionLocal() as session:
        member = session.scalar(select(Membership).filter_by(project_id=project_id, subject="dev"))
        member.role = "viewer"
        experiment = Experiment(project_id=project_id, name="test", created_by="dev")
        session.add(experiment)
        session.flush()
        eid = experiment.id
        session.add(ExperimentTrial(experiment_id=eid, index=0, run_id=mcp_run[0]))
        session.commit()
    for query, count in [({"experiment_id": eid}, 1), ({"experiment_id": "unknown"}, 0), ({"state": "FAILED"}, 0)]:
        args = {"path": {"project_id": project_id}, "query": query}
        result = call(client, "list_runs", args)["structuredContent"]["body"]
        assert result["total"] == len(result["runs"]) == count
    listing = client.get("/v1/projects", headers=headers).json()["projects"]
    assert next(p for p in listing if p["id"] == project_id)["role"] == "viewer"


def test_log_and_event_pages(client, headers, project_id, mcp_run):
    from studio_api.db import SessionLocal
    from studio_api.models import Event, Run
    from studio_api.services.runs import run_log_paths

    run_id, _ = mcp_run
    with SessionLocal() as session:
        for i in range(3):
            session.add(Event(project_id=project_id, run_id=run_id, type=f"sample-{i}"))
        paths = run_log_paths(session.get(Run, run_id))
        session.commit()
    url = f"/v1/projects/{project_id}/runs/{run_id}"
    for limit in range(1, 5):
        data = client.get(
            url + "/events", params={"limit": limit}, headers={**headers, "Accept": "text/event-stream"}
        ).text
        assert [s for s in data.splitlines() if s.startswith("event:")] == [
            "event: sample-0",
            "event: sample-1",
            "event: sample-2",
            "event: terminal",
        ]
    paths["stdout"].write_text("Aña")
    paths["stderr"].write_text("123456789")
    for limit in range(1, 5):
        offset = 0
        text = ""
        while offset < 4:
            page = client.get(url + "/logs", headers=headers, params={"limit": limit, "offset": offset}).json()
            assert page["next_offset"] > offset
            offset = page["next_offset"]
            text += page["data"]
        assert text == "Aña"
    query = {"stream": "both", "limit": 6}
    output = {name: "" for name in paths}
    for _ in range(12):
        page = client.get(url + "/logs", headers=headers, params=query).json()
        for name in output:
            output[name] += page["streams"][name]["data"]
        query["cursor"] = page["next_cursor"]
    assert output == {"stdout": "Aña", "stderr": "123456789"}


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
    args = {"path": {"project_id": project_id, "run_id": mcp_run[0]}, "query": {"path": "large.png"}}
    exact = call(client, "run_output_file", {**args, "headers": {"Range": "bytes=0-4194303"}})
    assert base64.b64decode(exact["structuredContent"]["body_base64"]) == b"x" * (4 << 20)
    for end in (4194304, 5242879):
        result = call(client, "run_output_file", {**args, "headers": {"Range": f"bytes=0-{end}"}})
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


def test_unknown_null_query_is_rejected(client, project_id):
    path = {"project_id": project_id}
    for key, expected in (("limit", 200), ("opcion_sintetica", 422)):
        result = call(client, "list_runs", {"path": path, "query": {key: None}})
        assert result["structuredContent"]["status"] == expected


@pytest.mark.parametrize("path", ["/v1/projects", "/v1/projects/demo/engine/runs/chunks"])
def test_http_json_stops_at_wire_limit(path):
    async def probe():
        parts = iter([b" " * (1 << 20)] * 4 + [b"{}"])
        statuses = []

        async def receive():
            return {"type": "http.request", "body": next(parts), "more_body": True}

        async def send(message):
            if message["type"] == "http.response.start":
                statuses.append(message["status"])

        scope = {
            "type": "http",
            "method": "POST",
            "path": path,
            "query_string": b"",
            "headers": [(b"content-type", b"application/json")],
        }
        await app(scope, receive, send)
        assert statuses == [413]

    asyncio.run(probe())


def test_mcp_null_optional_headers_are_omitted_not_shared_idempotency_keys(client, project_id, mcp_run):
    from studio_api.settings import settings

    path = {"project_id": project_id, "run_id": mcp_run[0]}
    if settings().native_only:
        result = call(client, "run_action", {"path": path, "body": {"action": "clone", "expected_revision": 1}})
        assert result["isError"] and "Unknown or worker-only operation" in result["content"][0]["text"]
        return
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


def test_mcp_and_architecture_docs_match_routes_and_catalog(client):
    from studio_api.routers import (
        admin,
        execution,
        experiments,
        library,
        mesh,
        projects,
        resources,
        storage,
        viewer,
        workers,
    )
    from studio_api.routers import engine as engine_routes
    from studio_api.settings import settings

    studio_root = Path(__file__).resolve().parents[2]
    readme = (studio_root / "README.md").read_text()
    mcp_doc = (studio_root / "docs" / "MCP.md").read_text()
    arch_doc = (studio_root / "docs" / "ARCHITECTURE.md").read_text()

    for route in engine_routes.router.routes:
        assert f"`{route.name}`" in readme, f"Missing engine route {route.name} in studio/README.md"

    assert "studio://public-scans" in readme
    assert "studio://public-scans" in mcp_doc

    match = re.search(
        r"\((\d+) operations: (\d+) worker-only and (\d+) non-worker in full mode, "
        r"or (\d+) in native-only mode; `/mcp` exposes all non-worker `/v1` operations "
        r"plus `/healthz` and `/readyz`, for (\d+) tools in full mode or (\d+) in native-only mode\)",
        arch_doc,
    )
    assert match is not None, "Expected route and MCP count summary in studio/docs/ARCHITECTURE.md"
    doc_v1_full, doc_worker, doc_non_worker_full, doc_v1_native, doc_mcp_full, doc_mcp_native = map(int, match.groups())

    verbs = {"get", "post", "put", "patch", "delete"}
    all_routers = (
        projects.router,
        resources.router,
        mesh.router,
        viewer.router,
        storage.router,
        execution.router,
        engine_routes.router,
        experiments.router,
        admin.router,
        library.router,
        workers.router,
    )
    archived = {
        projects.recipes,
        projects.recipe_detail,
        execution.validate,
        execution.create_plan,
        execution.create_run,
        execution.run_action,
        experiments.create_experiment,
        experiments.launch_experiment,
    }

    def count_router_ops(routers, *, exclude=()):
        return sum(
            1
            for router in routers
            for route in router.routes
            if getattr(route, "include_in_schema", True) and route.endpoint not in exclude
            for method in getattr(route, "methods", ())
            if method.lower() in verbs
        )

    openapi_paths = app.openapi()["paths"]
    v1_ops = [
        (verb, path)
        for path, methods in openapi_paths.items()
        if path.startswith("/v1/")
        for verb in methods
        if verb in verbs
    ]
    worker_ops = [(verb, path) for verb, path in v1_ops if path.startswith("/v1/workers")]
    non_v1_ops = [
        (verb, path)
        for path, methods in openapi_paths.items()
        if not path.startswith("/v1/")
        for verb in methods
        if verb in verbs
    ]
    tools = rpc(client, "tools/list")["result"]["tools"]

    full_v1_count = count_router_ops(all_routers)
    worker_count = count_router_ops((workers.router,))
    full_non_worker_v1_count = full_v1_count - worker_count
    native_v1_count = count_router_ops(
        tuple(router for router in all_routers if router is not workers.router), exclude=archived
    )
    non_v1_count = len(non_v1_ops)

    assert doc_v1_full == full_v1_count
    assert doc_worker == worker_count
    assert doc_non_worker_full == full_non_worker_v1_count
    assert doc_v1_native == native_v1_count
    assert doc_mcp_full == full_non_worker_v1_count + non_v1_count
    assert doc_mcp_native == native_v1_count + non_v1_count

    assert f"{doc_v1_native} `/v1` operations" in readme
    assert f"{doc_v1_native} `/v1` operations" in mcp_doc

    if settings().native_only:
        assert len(v1_ops) == doc_v1_native
        assert len(worker_ops) == 0
        assert len(tools) == doc_mcp_native
    else:
        assert len(v1_ops) == doc_v1_full
        assert len(worker_ops) == doc_worker
        assert len(v1_ops) - len(worker_ops) == doc_non_worker_full
        assert len(tools) == doc_mcp_full
