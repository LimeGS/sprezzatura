"""Verify runtime HTTPS enforcement, trusted proxy handling, loopback health exemptions, HSTS, and MCP dispatch."""

from __future__ import annotations

import asyncio

import pytest
from fastapi.testclient import TestClient
from studio_api import db, main
from studio_api.settings import settings

HSTS_EXPECTED = "max-age=31536000; includeSubDomains"
MCP_HEADERS = {
    "Accept": "application/json, text/event-stream",
    "MCP-Protocol-Version": "2025-11-25",
}
MCP_LIST_PROJECTS = {
    "jsonrpc": "2.0",
    "id": 1,
    "method": "tools/call",
    "params": {"name": "list_projects", "arguments": {}},
}


@pytest.fixture
def https_env(tmp_path, monkeypatch):
    monkeypatch.setenv("STUDIO_REQUIRE_HTTPS", "1")
    monkeypatch.setenv("STUDIO_DATA_ROOT", str(tmp_path))
    monkeypatch.setenv("STUDIO_DATABASE_URL", f"sqlite:///{tmp_path / 'studio.db'}")
    db.reset_engine()
    settings.cache_clear()
    try:
        yield tmp_path
    finally:
        db.reset_engine()
        settings.cache_clear()


async def _raw_asgi_request(
    *,
    method: str = "GET",
    path: str = "/v1/projects",
    scheme: str = "http",
    client: tuple[str, int] | None = ("127.0.0.1", 12345),
    headers: list[tuple[bytes, bytes]] | None = None,
    body: bytes = b"",
) -> tuple[int, dict[str, str], bytes]:
    status = 500
    response_headers: dict[str, str] = {}
    chunks: list[bytes] = []
    sent_body = False

    async def receive():
        nonlocal sent_body
        if not sent_body:
            sent_body = True
            return {"type": "http.request", "body": body, "more_body": False}
        return {"type": "http.disconnect"}

    async def send(message):
        nonlocal status, response_headers
        if message["type"] == "http.response.start":
            status = message["status"]
            response_headers = {k.decode("latin-1").lower(): v.decode("latin-1") for k, v in message["headers"]}
        elif message["type"] == "http.response.body":
            chunks.append(message.get("body", b""))

    scope = {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": "2.3"},
        "http_version": "1.1",
        "method": method,
        "scheme": scheme,
        "path": path,
        "raw_path": path.encode("ascii"),
        "root_path": "",
        "query_string": b"",
        "headers": [(b"host", b"testserver"), *(headers or [])],
        "server": ("testserver", 443 if scheme == "https" else 80),
        "client": client,
    }
    await main.app(scope, receive, send)
    return status, response_headers, b"".join(chunks)


def test_dev_default_allows_http_without_hsts(client, headers):
    assert settings().require_https is False
    response = client.get("/v1/projects", headers=headers)
    assert response.status_code == 200
    assert "strict-transport-security" not in response.headers


def test_direct_http_rejected_for_api_and_mcp_when_https_required(https_env):
    with TestClient(main.app, base_url="http://testserver") as client:
        api_resp = client.get("/v1/projects", headers={"Authorization": "Bearer secret-token"})
        assert api_resp.status_code == 426
        assert api_resp.json()["error"]["code"] == "HTTPS_REQUIRED"
        assert "strict-transport-security" not in api_resp.headers
        assert api_resp.headers["x-content-type-options"] == "nosniff"
        assert api_resp.headers["referrer-policy"] == "no-referrer"

        mcp_resp = client.post("/mcp", json=MCP_LIST_PROJECTS, headers=MCP_HEADERS)
        assert mcp_resp.status_code == 426
        assert mcp_resp.json()["error"]["code"] == "HTTPS_REQUIRED"
        assert "strict-transport-security" not in mcp_resp.headers


def test_untrusted_peer_cannot_spoof_x_forwarded_proto(https_env):
    with TestClient(main.app, base_url="http://testserver", client=("203.0.113.10", 54321)) as client:
        for path in ("/v1/projects", "/mcp", "/healthz", "/readyz"):
            response = client.get(path, headers={"X-Forwarded-Proto": "https"})
            assert response.status_code == 426, f"Expected 426 for untrusted peer on {path}"
            assert response.json()["error"]["code"] == "HTTPS_REQUIRED"
            assert "strict-transport-security" not in response.headers


def test_direct_https_succeeds_with_hsts_for_api_and_mcp(https_env):
    with TestClient(main.app, base_url="https://testserver") as client:
        api_resp = client.get("/v1/projects", headers={"X-Studio-User": "dev"})
        assert api_resp.status_code == 200
        assert api_resp.headers["strict-transport-security"] == HSTS_EXPECTED

        mcp_resp = client.post(
            "/mcp",
            json=MCP_LIST_PROJECTS,
            headers={**MCP_HEADERS, "X-Studio-User": "dev"},
        )
        assert mcp_resp.status_code == 200
        assert mcp_resp.headers["strict-transport-security"] == HSTS_EXPECTED
        result = mcp_resp.json()["result"]["structuredContent"]
        assert result["status"] == 200


def test_trusted_proxy_x_forwarded_proto_https_succeeds_for_api_and_mcp(https_env, monkeypatch):
    monkeypatch.setenv("STUDIO_TRUSTED_PROXY_IPS", "127.0.0.1,::1,10.20.0.0/16")
    settings.cache_clear()

    for proxy_ip in ("127.0.0.1", "::1", "::ffff:127.0.0.1", "10.20.30.40"):
        with TestClient(main.app, base_url="http://testserver", client=(proxy_ip, 44321)) as client:
            api_resp = client.get(
                "/v1/projects",
                headers={"X-Forwarded-Proto": "https", "X-Studio-User": "dev"},
            )
            assert api_resp.status_code == 200, f"Failed for trusted proxy {proxy_ip}"
            assert api_resp.headers["strict-transport-security"] == HSTS_EXPECTED

            mcp_resp = client.post(
                "/mcp",
                json=MCP_LIST_PROJECTS,
                headers={**MCP_HEADERS, "X-Forwarded-Proto": "https", "X-Studio-User": "dev"},
            )
            assert mcp_resp.status_code == 200, f"MCP failed for trusted proxy {proxy_ip}"
            assert mcp_resp.headers["strict-transport-security"] == HSTS_EXPECTED
            assert mcp_resp.json()["result"]["structuredContent"]["status"] == 200


@pytest.mark.parametrize(
    "proto_headers",
    [
        [],
        [(b"x-forwarded-proto", b"http")],
        [(b"x-forwarded-proto", b"https, http")],
        [(b"x-forwarded-proto", b"http, https")],
        [(b"x-forwarded-proto", b"https, https")],
        [(b"x-forwarded-proto", b"https"), (b"x-forwarded-proto", b"http")],
        [(b"x-forwarded-proto", b"https"), (b"x-forwarded-proto", b"https")],
    ],
)
def test_trusted_proxy_rejects_non_https_or_ambiguous_forwarded_proto(https_env, proto_headers):
    status, response_headers, body = asyncio.run(
        _raw_asgi_request(
            path="/v1/projects",
            scheme="http",
            client=("127.0.0.1", 50000),
            headers=[(b"x-studio-user", b"dev"), *proto_headers],
        )
    )
    assert status == 426
    assert b'"HTTPS_REQUIRED"' in body
    assert "strict-transport-security" not in response_headers


def test_loopback_health_and_ready_probes_exempted_over_http(https_env):
    for loopback_ip in ("127.0.0.1", "::1", "::ffff:127.0.0.1"):
        with TestClient(main.app, base_url="http://testserver", client=(loopback_ip, 50000)) as client:
            health = client.get("/healthz")
            assert health.status_code == 200
            assert health.json()["status"] == "ok"
            assert "strict-transport-security" not in health.headers

            ready = client.get("/readyz")
            assert ready.status_code in (200, 503)
            assert "strict-transport-security" not in ready.headers

            # Authenticated API routes still require HTTPS even from loopback.
            api_resp = client.get("/v1/projects", headers={"X-Studio-User": "dev"})
            assert api_resp.status_code == 426
            assert api_resp.json()["error"]["code"] == "HTTPS_REQUIRED"


def test_non_loopback_health_probes_require_https(https_env):
    with TestClient(main.app, base_url="http://testserver", client=("192.0.2.5", 50000)) as client:
        for path in ("/healthz", "/readyz"):
            resp = client.get(path)
            assert resp.status_code == 426
            assert resp.json()["error"]["code"] == "HTTPS_REQUIRED"
