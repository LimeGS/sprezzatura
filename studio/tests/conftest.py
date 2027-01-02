"""Shared test fixtures.

The API reads configuration once through ``lru_cache``; the environment is
therefore prepared before any Studio module is imported.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import sys
import tempfile
from pathlib import Path

import pytest

# Historical control-plane tests need the archived endpoints. The native
# acceptance target runs separately with the production router set.
os.environ.setdefault("STUDIO_NATIVE_ONLY", "0")
os.environ.setdefault("STUDIO_CONTRACT_PATH", str(Path(__file__).resolve().parents[1] / "cli-contract.snapshot.json"))
if executable := os.environ.get("STUDIO_TEST_ENGINE"):
    os.environ["STUDIO_ENGINE_SHA256"] = hashlib.sha256(Path(executable).read_bytes()).hexdigest()
    solver = "libwf_solver.dylib" if sys.platform == "darwin" else "libwf_solver.so"
    os.environ["WF_SOLVER_LIBRARY"] = str(Path(executable).with_name(solver))
TEST_ROOT = Path(tempfile.mkdtemp(prefix="studio-tests-"))
os.environ["STUDIO_DATA_ROOT"] = str(TEST_ROOT)
os.environ["STUDIO_MANAGED_ROOTS"] = ""
os.environ["STUDIO_IMPORT_ROOTS"] = ""
os.environ["STUDIO_DATABASE_URL"] = f"sqlite:///{TEST_ROOT / 'studio.db'}"
os.environ["STUDIO_WORKER_TOKEN"] = "test-worker-token"
os.environ["STUDIO_PREVIEW_TOKEN"] = "test-preview-token"
os.environ["STUDIO_LOG_LEVEL"] = "WARNING"
os.environ["STUDIO_MCP_ALLOWED_HOSTS"] = "testserver,localhost:*,127.0.0.1:*"
os.environ["WINDING_FIELD_CLI_BIN"] = str(Path(__file__).resolve().parents[1] / ".venv" / "bin" / "python")

from fastapi.testclient import TestClient  # noqa: E402
from studio_api import db  # noqa: E402
from studio_api import main as api_main  # noqa: E402
from studio_api.services import science  # noqa: E402
from studio_api.settings import settings  # noqa: E402
from studio_preview import main as science_service  # noqa: E402

# Exercise the same preview service in-process.
science.use_client(TestClient(science_service.app))


def _reset() -> None:
    db.reset_engine()
    (TEST_ROOT / "studio.db").unlink(missing_ok=True)
    shutil.rmtree(TEST_ROOT / "engine", ignore_errors=True)
    for root in settings().managed_root_paths + settings().import_root_paths:
        if TEST_ROOT.resolve() not in root.resolve().parents:
            raise RuntimeError("Refusing to reset storage outside the test directory")
        shutil.rmtree(root, ignore_errors=True)
    settings().ensure_directories()


@pytest.fixture()
def client():
    _reset()
    with TestClient(api_main.app) as test_client:
        yield test_client


@pytest.fixture()
def headers() -> dict[str, str]:
    return {"X-Studio-User": "dev"}


@pytest.fixture()
def project_id(client, headers) -> str:
    return client.get("/v1/projects", headers=headers).json()["projects"][0]["id"]


@pytest.fixture()
def worker(client) -> dict:
    response = client.post(
        "/v1/workers/register",
        json={"name": "test-worker", "token": "test-worker-token", "capabilities": {}},
    )
    assert response.status_code == 201, response.text
    return {"X-Worker-Token": response.json()["token"], "worker_id": response.json()["worker_id"]}


@pytest.fixture()
def cuda_slim_science(monkeypatch):
    """Simulate a qualified science response only for control-plane tests that reach native surfaces."""
    from studio_api.services import capabilities

    monkeypatch.setattr(capabilities, "cuda_slim_sha256", lambda: "e" * 64)
