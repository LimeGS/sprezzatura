"""Admission and project isolation apply to HTTP and MCP alike."""

import hashlib

from studio_api.settings import settings
from test_mcp import call


def test_engine_fails_closed(client, headers, project_id, monkeypatch, tmp_path):
    monkeypatch.setattr(settings(), "engine_sha256", None)
    path = {"project_id": project_id}
    body = {"recipe": {}, "inputs": {"ct.npy": "other"}}
    url = f"/v1/projects/{project_id}/engine/runs"
    assert client.post(url, headers=headers, json=body).status_code == 503
    assert call(client, "start_engine_run", {"path": path, "body": body})["isError"]
    for args in (
        {"argv": ["sh"]},
        {"operation": "worker"},
        {"iterations": -1},
        {"inputs": {}},
        {"operation": "scroll run"},
    ):
        assert client.post(url, headers=headers, json=body | args).status_code == 422
    monkeypatch.setattr(settings(), "data_root", tmp_path)
    monkeypatch.setattr(settings(), "engine_sha256", "a" * 64)
    (tmp_path / "engine").mkdir(mode=0o700)
    for name in ("../ct.npy", "/ct.npy", "x.json", "x:y.npy"):
        assert client.post(url, headers=headers, json=body | {"inputs": {name: "other"}}).status_code == 422
    assert client.post(url, headers=headers, json=body).status_code == 404
    recipe = {"winding_manifest": "tiles.json", "frame": "unused.json"}
    for name, status in (("tiles.json", 404), ("unused.json", 422)):
        request = {"recipe": recipe, "inputs": {name: "other"}}
        assert client.post(url, headers=headers, json=request).status_code == status
        result = call(client, "start_engine_run", {"path": path, "body": request})
        assert result["isError"] and result["structuredContent"]["status"] == status
    tile = {"mesh": "parts/a.obj", "keys": ["a", "b", "c"]}
    recipe = {"schema": "mesh-store-v1", "tiles": [tile]}
    geometry = {"operation": "mesh-store", "recipe": recipe, "inputs": {"parts": "other"}}
    for change, status in (
        ({}, 404),
        ({"inputs": {"unused": "other"}}, 422),
        ({"recipe": recipe | {"tiles": [tile | {"mesh": "parts/../other.obj"}]}}, 422),
        ({"recipe": recipe | {"tiles": [tile | {"argv": ["--output", "other"]}]}}, 422),
    ):
        request = geometry | change
        assert client.post(url, headers=headers, json=request).status_code == status
        result = call(client, "start_engine_run", {"path": path, "body": request})
        assert result["isError"] and result["structuredContent"]["status"] == status
    assert not list((tmp_path / "engine" / hashlib.sha256(project_id.encode()).hexdigest()).iterdir())
    monkeypatch.setattr(settings(), "dev_admin", False)
    assert (
        call(client, "start_engine_run", {"path": path, "body": body}, user="outsider")["structuredContent"]["status"]
        == 403
    )
