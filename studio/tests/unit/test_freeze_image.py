"""The CLI contract is introspected inside the pinned image, never by importing the CLI on the host."""

from pathlib import Path

import pytest
from studio_contracts import freeze

IMAGE = "limegs/winding-field-cli@sha256:" + "b" * 64


def test_capture_requires_the_image():
    with pytest.raises(SystemExit, match="pinned CLI image"):
        freeze.capture_contract(Path("/cli"), Path("/core"), "")


def test_capture_runs_introspection_offline_in_the_image(monkeypatch):
    calls = []

    class Failed:
        returncode, stdout, stderr = 1, "", "boom"

    def fake_run(argv, **kwargs):
        calls.append(argv)
        return Failed()

    monkeypatch.setattr(freeze, "_run", fake_run)
    with pytest.raises(SystemExit, match="introspection failed"):
        freeze.capture_contract(Path("/cli"), Path("/core"), IMAGE)
    argv = calls[0]
    assert argv[:6] == ["docker", "run", "--rm", "--network", "none", "--entrypoint"]
    assert argv[6] == freeze.IMAGE_PYTHON and IMAGE in argv
    assert argv[-2:] == ["-c", freeze.introspection_program(freeze.IMAGE_CONTRACTS)]
    assert any(item.endswith(f":{freeze.IMAGE_CONTRACTS}:ro") for item in argv)


def test_installed_contract_rejects_a_stale_or_duplicate_operation(tmp_path):
    operations = [{"operation_id": "wf.run"}, {"operation_id": "wf.plan"}]
    path = tmp_path / "operations.csv"
    header = "operation_id,host_digest\nwf.plan,active\n"
    path.write_text(header + "wf.run,active\n")
    freeze.check_host_matrix(path, operations, "active")
    for row in ("wf.run,stale", "wf.plan,active", "wf.other,active", ""):
        path.write_text(header + row + "\n")
        with pytest.raises(ValueError, match="host operation matrix"):
            freeze.check_host_matrix(path, operations, "active")
