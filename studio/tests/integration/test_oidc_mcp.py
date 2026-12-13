"""Exercise the real bearer verifier and delegated MCP requests with an ephemeral signing key."""

import time
from types import SimpleNamespace

import jwt
from cryptography.hazmat.primitives.asymmetric import ec
from studio_api import auth
from studio_api.settings import settings


def test_mcp_and_rest_require_the_same_oidc_identity(client, monkeypatch):
    issuer = "https://login.example.test"
    config = settings()
    monkeypatch.setattr(config, "auth_mode", "oidc")
    monkeypatch.setattr(config, "oidc_issuer", issuer)
    monkeypatch.setattr(config, "oidc_audience", "studio")
    key = ec.generate_private_key(ec.SECP256R1())
    jwks = SimpleNamespace(get_signing_key_from_jwt=lambda token: SimpleNamespace(key=key.public_key()))
    monkeypatch.setattr(auth, "_jwks", lambda issuer: jwks)
    now = int(time.time())
    claims = {"iss": issuer, "sub": "viewer", "aud": "studio", "iat": now, "exp": now + 60}
    rpc = {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "list_projects", "arguments": {}}}
    headers = {
        "Accept": "application/json, text/event-stream",
        "MCP-Protocol-Version": "2025-11-25",
        "X-Studio-User": "dev",
    }
    for overrides in [None, {"aud": "different"}, {"iss": "https://other.example.test"}, {"exp": now - 1}]:
        if overrides:
            headers["Authorization"] = "Bearer " + jwt.encode(claims | overrides, key, algorithm="ES256")
        assert client.get("/v1/projects", headers=headers).status_code == 401
        assert client.post("/mcp", headers=headers, json=rpc).status_code == 401

    headers["Authorization"] = "Bearer " + jwt.encode(claims, key, algorithm="ES256")
    rest = client.get("/v1/projects", headers=headers)
    assert rest.status_code == 200
    assert rest.json()["projects"] == []
    delegated = client.post("/mcp", headers=headers, json=rpc)
    assert delegated.status_code == 200
    result = delegated.json()["result"]["structuredContent"]
    assert result["status"] == 200 and result["body"] == rest.json()
