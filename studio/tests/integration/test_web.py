"""Installed UI serving must not weaken API or filesystem boundaries."""

import importlib

import pytest
from fastapi.testclient import TestClient
from studio_api import main
from studio_api.settings import settings


@pytest.fixture
def web(tmp_path, monkeypatch):
    root = tmp_path / "dist"
    root.mkdir()
    (root / "index.html").write_text("<html>Studio UI</html>")
    (root / "assets").mkdir()
    (root / "assets/app.js").write_text('console.log("studio")')
    with monkeypatch.context() as env:
        env.setenv("STUDIO_WEB_ROOT", str(root))
        settings.cache_clear()
        importlib.reload(main)
        yield TestClient(main.app), root
    settings.cache_clear()
    importlib.reload(main)


def test_web_root_and_deep_links(web):
    client, _ = web
    for path in ("/", "/runs", "/runs/example"):
        response = client.get(path)
        assert response.status_code == 200
        assert response.text == "<html>Studio UI</html>"
    assert client.get("/assets/app.js").text == 'console.log("studio")'


def test_unknown_api_is_not_html(web):
    client, _ = web
    response = client.get("/v1/does-not-exist")
    assert response.status_code == 404
    assert response.headers["content-type"].startswith("application/json")
    assert client.get("/healthz").json()["status"] == "ok"


def test_backend_method_errors_are_not_spa_success(web):
    client, _ = web
    for path in ("/healthz", "/readyz"):
        assert client.head(path).status_code == 405
    assert client.delete("/v1/projects").status_code == 405


def test_missing_asset_is_404(web):
    client, _ = web
    for path in ("/assets/missing.js", "/missing.css", "/.env"):
        assert client.get(path).status_code == 404


def test_web_rejects_traversal_and_external_symlinks(web):
    client, root = web
    outside = root.parent / "secret.txt"
    outside.write_text("not-public")
    (root / "leak.txt").symlink_to(outside)
    (root / ".env").write_text("not-public")
    for path in ("/leak.txt", "/%2e%2e/secret.txt", "/assets/%2e%2e/%2e%2e/secret.txt", "/.env"):
        response = client.get(path)
        assert response.status_code == 404
        assert "not-public" not in response.text


def test_missing_configured_web_root_fails(tmp_path, monkeypatch):
    with monkeypatch.context() as env:
        env.setenv("STUDIO_WEB_ROOT", str(tmp_path / "absent"))
        settings.cache_clear()
        try:
            with pytest.raises(ValueError, match="frontend|index.html"):
                importlib.reload(main)
        finally:
            env.delenv("STUDIO_WEB_ROOT")
            settings.cache_clear()
            importlib.reload(main)


def test_unset_web_root_preserves_api_only():
    assert TestClient(main.app).get("/").status_code == 404
