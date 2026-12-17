"""Use production OIDC validation with a per-test issuer and a loopback JWKS endpoint."""

import json
import secrets
import time
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, HTTPServer
from threading import Event, Thread

import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric import ec
from fastapi.testclient import TestClient
from studio_api import auth, db, main
from studio_api.settings import settings


@pytest.fixture
def oidc(tmp_path, monkeypatch):
    key = ec.generate_private_key(ec.SECP256R1())
    public = jwt.algorithms.ECAlgorithm.to_jwk(key.public_key(), as_dict=True)
    jwks = json.dumps({"keys": [public | {"kid": "current", "use": "sig", "alg": "ES256"}]}).encode()
    fetching, release = Event(), Event()

    class Keys(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path != "/keys":
                self.send_error(404)
                return
            fetching.set()
            if not release.wait(timeout=5):
                self.send_error(503)
                return
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(jwks)))
            self.end_headers()
            self.wfile.write(jwks)

    with HTTPServer(("127.0.0.1", 0), Keys) as server:
        thread = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
        thread.start()
        issuer = f"https://127.0.0.1:{server.server_port}"
        monkeypatch.setenv("no_proxy", "127.0.0.1")
        monkeypatch.setenv("STUDIO_ENV", "production")
        monkeypatch.setenv("STUDIO_NATIVE_ONLY", "1")
        monkeypatch.setenv("STUDIO_REQUIRE_HTTPS", "1")
        monkeypatch.setenv("STUDIO_AUTH_MODE", "oidc")
        monkeypatch.setenv("STUDIO_OIDC_ISSUER", issuer)
        monkeypatch.setenv("STUDIO_OIDC_JWKS_URL", f"http://127.0.0.1:{server.server_port}/keys")
        monkeypatch.setenv("STUDIO_OIDC_AUDIENCE", "studio")
        monkeypatch.setenv("STUDIO_OIDC_ADMIN_GROUP", "studio-admin")
        monkeypatch.setenv("STUDIO_WORKER_TOKEN", secrets.token_hex(32))
        monkeypatch.setenv("STUDIO_PREVIEW_TOKEN", secrets.token_hex(32))
        monkeypatch.setenv("STUDIO_DATA_ROOT", str(tmp_path))
        monkeypatch.setenv("STUDIO_DATABASE_URL", f"sqlite:///{tmp_path / 'studio.db'}")
        db.reset_engine()
        settings.cache_clear()
        try:
            with TestClient(main.app, base_url="https://testserver") as client:
                yield client, issuer, key, fetching, release
        finally:
            release.set()
            db.reset_engine()
            settings.cache_clear()
            auth._jwks.cache_clear()
            server.shutdown()
            thread.join()


def test_mcp_and_rest_require_the_same_oidc_identity(oidc):
    client, issuer, key, fetching, release = oidc
    now = int(time.time())
    claims = {"iss": issuer, "sub": "owner", "aud": "studio", "iat": now, "exp": now + 120}

    def bearer(signing_key=key, kid="current", **overrides):
        token = jwt.encode(claims | overrides, signing_key, algorithm="ES256", headers={"kid": kid})
        return {"Authorization": "Bearer " + token}

    def call(headers, name="list_projects", **arguments):
        params = {"name": name, "arguments": arguments}
        return client.post(
            "/mcp",
            json={"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": params},
            headers={"Accept": "application/json, text/event-stream", "MCP-Protocol-Version": "2025-11-25", **headers},
        )

    # A cold JWKS lookup must not stall other requests on the API event loop.
    owner = bearer()
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(call, owner)
        try:
            assert fetching.wait(timeout=5)
            assert pool.submit(client.get, "/healthz").result(timeout=2).status_code == 200
        finally:
            release.set()
        projects = first.result()
    rest = client.get("/v1/projects", headers=owner)
    assert rest.status_code == projects.status_code == 200
    assert rest.json()["projects"] == []
    result = projects.json()["result"]["structuredContent"]
    assert result["status"] == 200 and result["body"] == rest.json()

    for headers in [
        {},
        bearer(aud="different"),
        bearer(iss="https://other.example.test"),
        bearer(exp=now - 1),
        bearer(kid="unlisted"),
        bearer(signing_key=ec.generate_private_key(ec.SECP256R1())),
    ]:
        headers["X-Studio-User"] = "dev"
        assert client.get("/v1/projects", headers=headers).status_code == 401
        assert call(headers).status_code == 401

    created = client.post("/v1/projects", headers=owner, json={"name": "Private", "slug": "private"})
    assert created.status_code == 201 and created.json()["created_by"] == "owner"
    project_id = created.json()["id"]
    url = f"/v1/projects/{project_id}"
    viewer = bearer(sub="viewer")
    added = client.post(url + "/memberships", headers=owner, json={"subject": "viewer", "role": "viewer"})
    assert added.status_code == 201
    for headers, role in [(owner, "admin"), (viewer, "viewer"), (bearer(sub="outsider"), None)]:
        status = 200 if role else 403
        rest = client.get(url, headers=headers)
        delegated = call(headers, "get_project", path={"project_id": project_id}).json()["result"]
        assert rest.status_code == delegated["structuredContent"]["status"] == status
        assert delegated["isError"] is (status == 403)
        if role:
            assert rest.json()["role"] == role
            assert delegated["structuredContent"]["body"] == rest.json()
        else:
            assert (
                delegated["structuredContent"]["body"]["error"]["code"] == rest.json()["error"]["code"] == "FORBIDDEN"
            )
