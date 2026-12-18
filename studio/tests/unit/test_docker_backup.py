"""Use real tar and hashes, replacing the Docker daemon and database boundary."""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import tarfile
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location(
    "docker_backup", Path(__file__).resolve().parents[2] / "tools/docker_backup.py"
)
backup = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(backup)

POSTGRES = "sha256:" + "a" * 64
DATABASE = b"\\restrict abc\nCOPY projects FROM stdin;\nexample\n\\.\n\\unrestrict abc\n"


@pytest.fixture
def stack(tmp_path, monkeypatch):
    root = tmp_path / "managed files"
    root.mkdir()
    receipt = root / "one\nreceipt.json"
    receipt.write_text("{}")
    services = {
        name: {
            "Id": name + "-container",
            "Config": {
                "Env": [f"STUDIO_DATA_ROOT={root}", "STUDIO_WORKER_NAME=test", "POSTGRES_PASSWORD=private-marker"],
                "Labels": {"com.docker.compose.service": name},
            },
            "Mounts": [{"Type": "bind", "Source": str(root), "Destination": str(root)}],
            "State": {"Status": "running" if name == "db" else "exited"},
            "Image": POSTGRES if name == "db" else "control",
        }
        for name in (*backup.WRITERS, "db")
    }
    services["api"]["Config"]["Env"].append(
        "STUDIO_DATABASE_URL=postgresql+psycopg://studio:private-marker@db:5432/studio"
    )
    services["db"]["Config"]["Env"].extend(["POSTGRES_USER=studio", "POSTGRES_DB=studio"])
    runtime = {"services": services, "root": root, "receipt": receipt, "job": b"", "dump": DATABASE, "restores": 0}
    run = subprocess.run

    def docker(command, **kwargs):
        assert command[0] == "docker"
        assert "private-marker" not in str(command)
        if command[1] == "compose":
            result = b"api scheduler worker preview db"
        elif command[1] == "inspect":
            result = json.dumps(list(services.values())).encode()
        elif command[1] == "ps":
            assert command[-1] == "label=studio.worker=test"
            result = runtime["job"]
        elif command[1] == "exec":
            assert command[2] == "db-container"
            kwargs["stdout"].write(runtime["dump"])
            result = None
        elif "--volumes-from" in command:
            assert "api-container:ro" in command
            assert command[-1] in (".", str(root))
            return run(command[command.index("control") + 1 :], **kwargs)
        else:
            assert command[1] == "run" and command[-3] == POSTGRES
            assert "--mount" not in command and "-v" not in command
            assert command[command.index("--network") + 1] == "none"
            assert "ON_ERROR_STOP=1" in command[-1]
            runtime["restores"] += 1
            restored = kwargs["stdin"].read().replace(b"abc", b"def")
            kwargs["stdout"].write(runtime.get("replay", restored))
            result = None
        return subprocess.CompletedProcess(command, 0, stdout=result)

    monkeypatch.setattr(subprocess, "run", docker)
    return runtime


@pytest.mark.skipif(sys.platform != "linux", reason="Compose host uses the Linux control image")
def test_backup_rehearses_managed_bind_and_detects_drift(tmp_path, stack):
    directory = tmp_path / "backup"
    backup.create(directory)
    manifest = (directory / "manifest.json").read_text()
    assert "private-marker" not in manifest
    assert json.loads(manifest)["containers"]["db"] == "db-container"
    assert json.loads(manifest)["files"] == {stack["receipt"].name: backup._digest(stack["receipt"])}
    assert os.stat(directory).st_mode & 0o077 == 0
    with pytest.raises(FileExistsError):
        backup.create(directory)
    stack["receipt"].unlink()
    backup.restore_test(directory)
    stack["replay"] = b"lost row"
    with pytest.raises(ValueError, match="database dump differs"):
        backup.restore_test(directory)
    (directory / "data.tar.gz").write_bytes(b"tampered")
    with pytest.raises(ValueError, match="corrupt data"):
        backup.restore_test(directory)
    assert stack["restores"] == 2


@pytest.mark.parametrize("change", ["bind", "writer", "sibling", "data", "double-slash", "socket", "database"])
def test_require_stopped_stack_and_verified_data(tmp_path, stack, change):
    api = stack["services"]["api"]
    if change == "bind":
        api["Mounts"][0]["Destination"] = "/data"
    elif change == "writer":
        stack["services"]["scheduler"]["State"]["Status"] = "running"
    elif change == "sibling":
        stack["job"] = b"unmanaged-writer"
    elif change == "data":
        api["Config"]["Env"][0] = "STUDIO_DATA_ROOT=/"
    elif change == "double-slash":
        api["Config"]["Env"][0] = "STUDIO_DATA_ROOT=//"
    elif change == "database":
        api["Config"]["Env"][-1] = "STUDIO_DATABASE_URL=postgresql+psycopg://studio@other:5432/studio"
    elif change == "socket":
        api["Mounts"].append({"Source": "/var/run/docker.sock", "Destination": "/var/run/docker.sock"})
    with pytest.raises(ValueError):
        backup.create(tmp_path / "backup")
    assert not (tmp_path / "backup").exists()


@pytest.mark.skipif(sys.platform != "linux", reason="Linux control image")
def test_no_empty_backup_or_recursive_archive(tmp_path, stack):
    with pytest.raises(ValueError, match="outside"):
        backup.create(stack["root"] / "backups")
    stack["dump"] = b""
    with pytest.raises(ValueError, match="empty database"):
        backup.create(tmp_path / "no-dump")
    stack["receipt"].unlink()
    with pytest.raises(ValueError, match="empty managed"):
        backup.create(tmp_path / "no-data")
    stack["receipt"].symlink_to("missing")
    with pytest.raises(subprocess.CalledProcessError):
        backup.create(tmp_path / "link")


@pytest.mark.parametrize("case", ["empty", "link", "wrong-content"])
def test_valid_tar_is_insufficient(tmp_path, case):
    archive = tmp_path / "payload.tar.gz"
    receipt = tmp_path / "receipt.json"
    receipt.write_text("{}")
    expected = {"receipt.json": backup._digest(receipt)}
    with tarfile.open(archive, "w:gz") as tar:
        if case == "link":
            member = tarfile.TarInfo("receipt.json")
            member.type = tarfile.SYMTYPE
            member.linkname = str(receipt)
            tar.addfile(member)
        if case == "wrong-content":
            receipt.write_text("wrong")
            tar.add(receipt, arcname=receipt.name)
    with pytest.raises(ValueError):
        backup._restore_payload(archive, tmp_path / "restored", expected)
