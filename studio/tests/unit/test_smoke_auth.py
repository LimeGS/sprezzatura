"""The live check must use the intended identity on the configured origin."""

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import pytest

SPEC = spec_from_file_location("smoke", Path(__file__).resolve().parents[2] / "tools/smoke.py")
assert SPEC and SPEC.loader
smoke = module_from_spec(SPEC)
SPEC.loader.exec_module(smoke)
ORIGIN = "https://studio.test"


def test_dev_identity_and_bearer_are_exclusive(monkeypatch):
    monkeypatch.delenv("STUDIO_SMOKE_BEARER_TOKEN", raising=False)
    monkeypatch.setenv("STUDIO_AUTH_MODE", "dev")
    assert smoke.auth_headers("http://localhost:8000", None) == {"X-Studio-User": "dev"}
    monkeypatch.setenv("STUDIO_AUTH_MODE", "oidc")
    with pytest.raises(smoke.SmokeError):
        smoke.auth_headers("http://localhost:8000", None)
    monkeypatch.setenv("STUDIO_SMOKE_BEARER_TOKEN", "test-credential")
    assert smoke.auth_headers(ORIGIN, None) == {"Authorization": "Bearer test-credential"}
    for base in ("http://studio.test", "https://user@studio.test", "https://studio.test/?bad=1"):
        with pytest.raises(smoke.SmokeError):
            smoke.auth_headers(base, None)
    with pytest.raises(smoke.SmokeError):
        smoke.auth_headers(ORIGIN, "dev")
    for value in ("", "credential\n", "two values"):
        monkeypatch.setenv("STUDIO_SMOKE_BEARER_TOKEN", value)
        with pytest.raises(smoke.SmokeError):
            smoke.auth_headers(ORIGIN, None)


def test_smoke_requires_matching_mcp_contract(monkeypatch):
    result = {"isError": False, "structuredContent": {"status": 200, "body": {"contract_digest": "current"}}}
    payload = {"jsonrpc": "2.0", "id": 1, "result": result}

    def response(base, user, method, path, body):
        assert (base, user, method, path) == (ORIGIN, None, "POST", "/mcp")
        assert body["params"] == {"name": "capabilities", "arguments": {}}
        return payload

    monkeypatch.setattr(smoke, "request", response)
    smoke.check_mcp(ORIGIN, None, "current")
    with pytest.raises(smoke.SmokeError):
        smoke.check_mcp(ORIGIN, None, "old")
    payload["error"] = {"code": -32600}
    with pytest.raises(smoke.SmokeError):
        smoke.check_mcp(ORIGIN, None, "current")
    del payload["error"]
    result["isError"] = True
    with pytest.raises(smoke.SmokeError):
        smoke.check_mcp(ORIGIN, None, "current")
