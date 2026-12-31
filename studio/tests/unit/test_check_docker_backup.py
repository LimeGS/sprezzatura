"""Guard the Linux backup rehearsal's isolation and cleanup on failure."""

import hashlib
import importlib.util
import json
import subprocess
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location(
    "check_docker_backup", Path(__file__).resolve().parents[2] / "tools/check_docker_backup.py"
)
check = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(check)


@pytest.mark.parametrize("fail", [False, True])
def test_compose_rehearsal_isolation(monkeypatch, fail):
    calls = []
    monkeypatch.setenv("COMPOSE_PROJECT_NAME", "unrelated")
    monkeypatch.setenv("COMPOSE_FILE", "existing.yaml")
    monkeypatch.setenv("DOCKER_HOST", "unrelated")
    monkeypatch.setenv("POSTGRES_PASSWORD", "private-marker")

    def run(args, *, input, cwd, env, check):
        assert check and env["HOME"] == str(cwd)
        assert env["COMPOSE_PROJECT_NAME"].startswith("studio-check-")
        assert "DOCKER_HOST" not in env and "POSTGRES_PASSWORD" not in env
        compose = Path(env["COMPOSE_FILE"])
        assert compose == cwd / "compose.json"
        assert "private-marker" not in compose.read_text()
        services = json.loads(compose.read_text())["services"]
        assert all(s["network_mode"] == "none" and "ports" not in s for s in services.values())
        assert "volumes" not in services["db"]
        for name in ("api", "worker", "scheduler", "preview"):
            (mount,) = services[name]["volumes"]
            assert mount["source"] == mount["target"] == str(cwd / "managed")
            assert mount["read_only"] == (name == "preview")
        if args[0] == "docker":
            assert args[1] == "compose"
            if args[2] == "exec":
                assert b"probe_project" in input
                if fail:
                    raise subprocess.CalledProcessError(1, args)
            calls.append(args[2])
            return
        action, output = args[-2:]
        if action == "create":
            sentinel = cwd / "managed/example receipt.json"
            output.mkdir()
            manifest = {"files": {sentinel.name: hashlib.sha256(sentinel.read_bytes()).hexdigest()}, "images": {}}
            (output / "manifest.json").write_text(json.dumps(manifest))
            (output / "database.sql").write_text("probe_project")
        else:
            assert action == "restore-test"
            assert calls[-1] == "down" and not (cwd / "managed").exists()
        calls.append(action)

    monkeypatch.setattr(subprocess, "run", run)
    if fail:
        with pytest.raises(subprocess.CalledProcessError):
            check.main()
        assert calls[-1] == "down"
    else:
        check.main()
        assert calls[-3:] == ["create", "down", "restore-test"]


@pytest.mark.parametrize(
    "change", ["schema", "dropped-tables", "migration", "ledger", "row-count", "artifact", "digest"]
)
def test_upgrade_rejects_mixed_restores(monkeypatch, tmp_path, change):
    sentinel = tmp_path / "receipt.json"
    sentinel.write_bytes(check.PAYLOAD)
    digest = hashlib.sha256(check.PAYLOAD).hexdigest()
    record = (
        f"{check.HEAD}|t|f|f|f|probe_project|workspaces/run|COMPLETED|PUBLISHED|RECORDED|UNVALIDATED|"
        f"receipt.json|t|{digest}|{len(check.PAYLOAD)}\n"
    )

    def query(args, **kwargs):
        assert args == check.PSQL and "ON_ERROR_STOP=1" in args
        assert b"import_roots" in kwargs["input"] and b"JOIN artifacts" in kwargs["input"]
        assert (
            b"bundle_members" in kwargs["input"]
            and b"annotations" in kwargs["input"]
            and b"credential_refs" in kwargs["input"]
        )
        return record.encode()

    monkeypatch.setattr(subprocess, "check_output", query)
    check._check_ledger(tmp_path, {}, check.HEAD, sentinel)
    if change == "schema":
        record = record.replace("|t|f|f|f|probe_project", "|f|f|f|f|probe_project")
    elif change == "dropped-tables":
        record = record.replace("|t|f|f|f|probe_project", "|t|t|f|f|probe_project")
    elif change == "migration":
        record = record.replace(check.HEAD, check.BASE)
    elif change == "ledger":
        record = record.replace("UNVALIDATED", "APPROVED")
    elif change == "row-count":
        record += record
    elif change == "artifact":
        sentinel.write_bytes(b"post_upgrade")
    elif change == "digest":
        record = record.replace(digest, "0" * 64)
    with pytest.raises(ValueError, match="restored artifact differs"):
        check._check_ledger(tmp_path, {}, check.HEAD, sentinel)
