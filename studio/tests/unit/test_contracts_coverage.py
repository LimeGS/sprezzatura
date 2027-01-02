"""Comprehensive deterministic unit tests for studio_contracts."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import os
import runpy
import subprocess
import sys
import sysconfig
import tarfile
import types
import zipfile
from pathlib import Path
from types import SimpleNamespace

import numcodecs
import numpy as np
import pytest
from studio_contracts import backup, candidate, digests, freeze, introspect, preview_identity, profiles, snapshot, zarr2

STUDIO_ROOT = Path(__file__).resolve().parents[2]


# ---------------------------------------------------------------------------
# digests.py
# ---------------------------------------------------------------------------


def test_digests_canonical_file_sha_limit_and_namespace(tmp_path):
    assert digests.canonical_json({"b": 1, "a": Path("/tmp/x")}) == b'{"a":"/tmp/x","b":1}'
    assert digests.digest({"k": 1}) == hashlib.sha256(b'{"k":1}').hexdigest()
    assert digests.stable_namespace("a", "b") == digests.digest(["a", "b"])
    assert digests.stable_namespace("a", "b") != digests.stable_namespace("ab")

    sample = tmp_path / "data.bin"
    sample.write_bytes(b"0123456789abcdef")
    assert digests.file_sha256(sample) == hashlib.sha256(b"0123456789abcdef").hexdigest()
    assert digests.file_sha256(sample, limit=6) == hashlib.sha256(b"012345").hexdigest()
    assert digests.file_sha256(sample, limit=0) == hashlib.sha256(b"").hexdigest()
    assert digests.file_sha256(sample, limit=100) == hashlib.sha256(b"0123456789abcdef").hexdigest()


# ---------------------------------------------------------------------------
# backup.py
# ---------------------------------------------------------------------------


def _build_backup_bytes(
    *,
    db_bytes: bytes = b"sqlite-data",
    db_kind: str = "sqlite",
    db_file: str = "studio.db",
    payload_files: dict[str, bytes] | None = None,
    manifest_override: dict | None = None,
    extra_entries: list[tuple[str, bytes]] | None = None,
    tar_format: int = tarfile.PAX_FORMAT,
    pax_headers: dict[str, str] | None = None,
    add_dir_member: bool = False,
    trailing_gzip_bytes: bytes = b"",
    manifest_declared_size: int | None = None,
) -> bytes:
    payload_files = {"items/a.txt": b"hello"} if payload_files is None else payload_files
    manifest = {
        "format": "winding-field-studio-backup/1",
        "database": {
            "kind": db_kind,
            "file": db_file,
            "bytes": len(db_bytes),
            "sha256": hashlib.sha256(db_bytes).hexdigest(),
        },
        "files": [
            {
                "path": rel,
                "bytes": len(raw),
                "sha256": hashlib.sha256(raw).hexdigest(),
            }
            for rel, raw in payload_files.items()
        ],
    }
    if manifest_override is not None:
        manifest = manifest_override

    tar_buf = io.BytesIO()
    if manifest_declared_size is not None:
        info = tarfile.TarInfo("manifest.json")
        info.size = manifest_declared_size
        tar_buf.write(info.tobuf(tarfile.USTAR_FORMAT))
    else:
        with tarfile.open(fileobj=tar_buf, mode="w:", format=tar_format) as tf:
            if add_dir_member:
                d = tarfile.TarInfo("payload")
                d.type = tarfile.DIRTYPE
                tf.addfile(d)

            def _add(name: str, data: bytes, headers: dict[str, str] | None = None) -> None:
                info = tarfile.TarInfo(name)
                info.size = len(data)
                if headers:
                    info.pax_headers = headers
                tf.addfile(info, io.BytesIO(data))

            _add("manifest.json", json.dumps(manifest).encode(), pax_headers)
            _add(f"database/{db_file}", db_bytes)
            for rel, raw in payload_files.items():
                _add(f"payload/{rel}", raw)
            for name, raw in extra_entries or []:
                _add(name, raw)

    gz_buf = io.BytesIO()
    with gzip.GzipFile(fileobj=gz_buf, mode="wb") as gz:
        gz.write(tar_buf.getvalue())
        if trailing_gzip_bytes:
            gz.write(trailing_gzip_bytes)
    return gz_buf.getvalue()


def test_backup_verify_pax_extract_and_progress(tmp_path):
    raw = _build_backup_bytes(
        pax_headers={"comment": "pax-header-exercise"},
        payload_files={"sub/" + "x" * 110 + ".txt": b"long-name-payload"},
    )
    seen: list[int] = []
    target = tmp_path / "out"
    target.mkdir()
    manifest, total = backup.verify_backup(io.BytesIO(raw), target, max_bytes=1 << 20, progress=seen.append)
    assert manifest["format"] == "winding-field-studio-backup/1"
    assert total > 0
    assert seen == [1, 2, 3]
    assert (target / "manifest.json").is_file()
    assert (target / "database/studio.db").read_bytes() == b"sqlite-data"


def test_backup_verify_error_branches(tmp_path, monkeypatch):
    # Direct unit checks on _BackupMember.frombuf (REGTYPE, XHDTYPE bounded, oversized/unsupported)
    reg = tarfile.TarInfo("manifest.json")
    reg.size = 10
    assert (
        backup._BackupMember.frombuf(reg.tobuf(tarfile.USTAR_FORMAT), "utf-8", "surrogateescape").name
        == "manifest.json"
    )

    xhd = tarfile.TarInfo("pax")
    xhd.type = tarfile.XHDTYPE
    xhd.size = 64
    assert (
        backup._BackupMember.frombuf(xhd.tobuf(tarfile.USTAR_FORMAT), "utf-8", "surrogateescape").type
        == tarfile.XHDTYPE
    )

    xhd_big = tarfile.TarInfo("pax")
    xhd_big.type = tarfile.XHDTYPE
    xhd_big.size = 20000
    with pytest.raises(ValueError, match="unsupported or oversized tar header"):
        backup._BackupMember.frombuf(xhd_big.tobuf(tarfile.USTAR_FORMAT), "utf-8", "surrogateescape")

    d_info = tarfile.TarInfo("payload")
    d_info.type = tarfile.DIRTYPE
    with pytest.raises(ValueError, match="unsupported or oversized tar header"):
        backup._BackupMember.frombuf(d_info.tobuf(tarfile.USTAR_FORMAT), "utf-8", "surrogateescape")

    # Directory member rejected by verify_backup
    with pytest.raises(ValueError, match="invalid or duplicate archive member"):
        backup.verify_backup(io.BytesIO(_build_backup_bytes(add_dir_member=True)))

    # Oversized manifest (> 64 MiB) rejected before extraction.
    with pytest.raises(ValueError, match="exceeds 64 MiB"):
        backup.verify_backup(io.BytesIO(_build_backup_bytes(manifest_declared_size=(64 << 20) + 1)))

    # Unexpected non-zero trailing data inside gzip after tar EOF.
    with pytest.raises(ValueError, match="unexpected data after backup"):
        backup.verify_backup(io.BytesIO(_build_backup_bytes(trailing_gzip_bytes=b"\0" * 1024 + b"extra")))

    # Invalid database kind, slash in db file, and non-list files inventory.
    with pytest.raises(ValueError, match="invalid database or file inventory"):
        backup.verify_backup(io.BytesIO(_build_backup_bytes(db_kind="mysql")))
    with pytest.raises(ValueError, match="invalid database or file inventory"):
        bad_manifest = {
            "format": "winding-field-studio-backup/1",
            "database": {"kind": "sqlite", "file": "a/b.db", "bytes": 0, "sha256": ""},
            "files": [],
        }
        backup.verify_backup(io.BytesIO(_build_backup_bytes(manifest_override=bad_manifest)))

    # Unexpected extra file in backup archive.
    with pytest.raises(ValueError, match="unexpected files in backup"):
        backup.verify_backup(io.BytesIO(_build_backup_bytes(extra_entries=[("payload/unlisted.txt", b"x")])))

    # Budget exceeded.
    with pytest.raises(ValueError, match="exceeds available storage or import budget"):
        backup.verify_backup(io.BytesIO(_build_backup_bytes()), max_bytes=1)

    # Duplicate or invalid archive path.
    with pytest.raises(ValueError, match="invalid or duplicate archive member"):
        backup.verify_backup(io.BytesIO(_build_backup_bytes(extra_entries=[("payload/../escape.txt", b"x")])))

    # Invalid manifest format.
    with pytest.raises(ValueError, match="missing or invalid backup manifest"):
        backup.verify_backup(io.BytesIO(_build_backup_bytes(manifest_override={"format": "wrong"})))

    # Non-int bytes or corrupted sha in manifest entry.
    corrupt = {
        "format": "winding-field-studio-backup/1",
        "database": {"kind": "sqlite", "file": "studio.db", "bytes": True, "sha256": "0" * 64},
        "files": [],
    }
    with pytest.raises(ValueError, match="missing, duplicate or corrupted"):
        backup.verify_backup(io.BytesIO(_build_backup_bytes(manifest_override=corrupt)))

    # Negative member size (member.size < 0).
    class _FakeTar:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def __iter__(self):
            info = tarfile.TarInfo("manifest.json")
            info.size = -1
            yield info

    monkeypatch.setattr(tarfile, "open", lambda *a, **k: _FakeTar())
    gz_empty = io.BytesIO()
    with gzip.GzipFile(fileobj=gz_empty, mode="wb") as gz:
        gz.write(b"")
    with pytest.raises(ValueError, match="invalid archive size or member count"):
        backup.verify_backup(io.BytesIO(gz_empty.getvalue()))


# ---------------------------------------------------------------------------
# preview_identity.py
# ---------------------------------------------------------------------------


def _make_preview_fixture(tmp_path: Path, *, variant: str = "cpu", native: bool = True, split: bool = True):
    root = tmp_path / f"preview-{variant}-{native}-{split}"
    root.mkdir()
    sdk_files = {"sprezzatura/prepared.py": "a" * 64}
    sdk_wheel = "sprezzatura-0.0.1.dev0-py3-none-any.whl"
    sdk_sha = "b" * 64
    rev = "1" * 40
    sdk = {
        "distribution": "sprezzatura",
        "source_tree": "2" * 40,
        "wheel": sdk_wheel,
        "sha256": sdk_sha,
        "version": "0.0.1.dev0",
        "files": sdk_files,
    }
    cli = {
        "distribution": "winding-field",
        "source_tree": "3" * 40,
        "wheel": "winding_field-2.0.0-py3-none-any.whl",
        "sha256": "c" * 64,
        "version": "2.0.0",
    }
    core = {
        "distribution": "winding-field-core",
        "source_tree": "4" * 40,
        "wheel": "winding_field_core-2.0.0-py3-none-any.whl",
        "sha256": "d" * 64,
        "version": "2.0.0",
    }
    native_sources = {"CMakeLists.txt": "5" * 40}
    native_receipt = {
        "status": "PASS",
        "revision": rev,
        "native_sources": native_sources,
        "sdk_sha256": sdk_sha,
        "binary_sha256": "e" * 64,
    }
    science: dict = {"variant": variant, "revision": rev}
    lock: dict = {"variant": variant, "revision": rev}
    if variant == "cuda":
        science["cli"] = dict(cli)
        science["core"] = dict(core)
        lock["cli"] = dict(cli)
        lock["core"] = dict(core)
    if native:
        science["sdk"] = dict(sdk)
        science["native_sources"] = dict(native_sources)
        lock["sdk"] = {k: v for k, v in sdk.items() if k != "files"}
        lock["native"] = dict(native_receipt)
        lock["sdk_inventory_sha256"] = preview_identity.sdk_inventory(sdk)
        if split:
            shell = root / preview_identity.SHELL
            adapter = root / preview_identity.ADAPTER
            shell.write_text("#!/bin/sh\nexit 0\n")
            adapter.write_text(f"import json; print(json.dumps({native_receipt!r}))\n")
            shell_sha = hashlib.sha256(shell.read_bytes()).hexdigest()
            adapter_sha = hashlib.sha256(adapter.read_bytes()).hexdigest()
            lock["native_verifier_sha256"] = shell_sha
            lock["sdk_verifier_sha256"] = adapter_sha
            science["verifiers"] = {preview_identity.SHELL: shell_sha, preview_identity.ADAPTER: adapter_sha}
        else:
            legacy = root / preview_identity.LEGACY
            legacy.write_text(f"import json; print(json.dumps({native_receipt!r}))\n")
            legacy_sha = hashlib.sha256(legacy.read_bytes()).hexdigest()
            lock["native_verifier_sha256"] = legacy_sha
        if variant == "cpu":
            (root / "science.txt").write_text(f"./sdk/{sdk_wheel} --hash=sha256:{sdk_sha}\n")
    science_path = root / "science.json"
    science_path.write_text(json.dumps(science))
    return root, lock, science, science_path


def test_preview_identity_full_matrix_and_cli_entry(tmp_path, monkeypatch):
    # verifier_pins error for non-cuda without sdk_verifier_sha256
    with pytest.raises(ValueError, match="missing SDK verifier pin"):
        preview_identity.verifier_pins({"variant": "cpu", "native_verifier_sha256": "0" * 64})

    # sdk_inventory validation
    with pytest.raises(ValueError, match="preview SDK inventory incomplete"):
        preview_identity.sdk_inventory({"files": {}})

    # CPU SDK-only happy path
    root, lock, science, science_path = _make_preview_fixture(tmp_path, variant="cpu", native=True, split=True)
    preview_identity.verify(lock, science_path)

    # CLI __main__ entry point executes verify cleanly
    lock_path = root / "lock.json"
    lock_path.write_text(json.dumps(lock))
    monkeypatch.setattr(sys, "argv", ["preview_identity", str(lock_path), str(science_path)])
    runpy.run_module("studio_contracts.preview_identity", run_name="__main__")

    # CPU SDK pin mismatch in science.txt
    (root / "science.txt").write_text("wrong-pin\n")
    with pytest.raises(ValueError, match="preview SDK pin mismatch"):
        preview_identity.verify(lock, science_path)

    # Verifier file hash mismatch / symlink
    (root / "science.txt").write_text(f"./sdk/{science['sdk']['wheel']} --hash=sha256:{science['sdk']['sha256']}\n")
    (root / preview_identity.SHELL).write_text("tampered")
    with pytest.raises(ValueError, match="preview native identity mismatch"):
        preview_identity.verify(lock, science_path)

    # SDK inventory mismatch
    bad_inv = dict(lock, sdk_inventory_sha256="f" * 64)
    with pytest.raises(ValueError, match="preview SDK inventory differs"):
        preview_identity.verify(bad_inv, science_path)

    # Component field mismatch
    bad_sdk = dict(lock, sdk={**lock["sdk"], "version": "9.9.9"})
    with pytest.raises(ValueError, match="preview sdk identity mismatch"):
        preview_identity.verify(bad_sdk, science_path)

    # CUDA non-native early return
    _, cuda_lock, _, cuda_science = _make_preview_fixture(tmp_path, variant="cuda", native=False, split=False)
    preview_identity.verify(cuda_lock, cuda_science)

    # CUDA legacy verifier path + verifier pins mismatch + receipt mismatch
    lroot, llock, lsci, lpath = _make_preview_fixture(tmp_path, variant="cuda", native=True, split=False)
    preview_identity.verify(llock, lpath)
    (lroot / preview_identity.LEGACY).write_text('import json; print(json.dumps({"status": "FAIL"}))\n')
    llock["native_verifier_sha256"] = hashlib.sha256((lroot / preview_identity.LEGACY).read_bytes()).hexdigest()
    with pytest.raises(ValueError, match="preview installed native receipt mismatch"):
        preview_identity.verify(llock, lpath)


# ---------------------------------------------------------------------------
# snapshot.py
# ---------------------------------------------------------------------------


def test_snapshot_validation_and_cache_branches(tmp_path, monkeypatch):
    source = json.loads((STUDIO_ROOT / "cli-contract.snapshot.json").read_bytes())

    # Unexpected schema
    bad_schema = tmp_path / "bad_schema.json"
    bad_schema.write_text(json.dumps({**source, "schema": "wrong/v0"}))
    with pytest.raises(ValueError, match="unexpected CLI contract schema"):
        snapshot._Contract(bad_schema)

    # Duplicate operation
    dup_ops = tmp_path / "dup.json"
    dup_ops.write_text(json.dumps({**source, "operations": [source["operations"][0], source["operations"][0]]}))
    with pytest.raises(ValueError, match="duplicate operation"):
        snapshot._Contract(dup_ops)

    # Missing runtime lock in candidate/ or production
    cand_dir = tmp_path / "candidate"
    cand_dir.mkdir()
    cand_contract = cand_dir / "cli-contract.snapshot.json"
    no_id = {k: v for k, v in source.items() if k != "runtime_identity"}
    cand_contract.write_text(json.dumps(no_id))
    with pytest.raises(ValueError, match="candidate runtime lock is required"):
        snapshot._Contract(cand_contract)

    # Unknown operation KeyError
    valid_path = tmp_path / "valid.json"
    valid_path.write_text(json.dumps(no_id))
    c = snapshot._Contract(valid_path)
    with pytest.raises(KeyError, match="unknown frozen operation: wf.does_not_exist"):
        c.operation("wf.does_not_exist")

    # Save & restore snapshot module cache around load_contract tests
    monkeypatch.setattr(snapshot, "_cache", None)
    monkeypatch.setattr(snapshot, "_cache_mtime", None)

    # Missing file raises FileNotFoundError
    missing = tmp_path / "missing.json"
    monkeypatch.setenv("STUDIO_CONTRACT_PATH", str(missing))
    with pytest.raises(FileNotFoundError, match="missing frozen CLI contract"):
        snapshot.load_contract()

    # Load valid contract, check operations(), then mutate runtime_identity on disk -> ValueError
    monkeypatch.setenv("STUDIO_CONTRACT_PATH", str(valid_path))
    ops = snapshot.operations()
    assert len(ops) == len(source["operations"])
    assert snapshot.contract_version() == source["contract_digest"]

    # Attach valid matching runtime_identity & runtime.lock.json, bump mtime -> detects identity change
    lock_obj = {
        "contract_digest": source["contract_digest"],
        "cli": {"version": source["capture"]["cli_module_version"]},
        "variant": "cuda",
        "image_id": source["capture"]["image"],
        "image": source["cli"]["image"],
    }
    (tmp_path / "runtime.lock.json").write_text(json.dumps(lock_obj))
    with_id = {**no_id, "runtime_identity": lock_obj}
    valid_path.write_text(json.dumps(with_id))
    st = valid_path.stat()
    os.utime(valid_path, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000))
    with pytest.raises(ValueError, match="runtime identity changed on disk"):
        snapshot.load_contract()


# ---------------------------------------------------------------------------
# introspect.py
# ---------------------------------------------------------------------------


def test_introspect_helpers_harness_and_main(monkeypatch, capsys):
    # _jsonable & _type_name
    class _Weird:
        def __repr__(self) -> str:
            return "<weird>"

    assert introspect._jsonable(None) is None
    assert introspect._jsonable((True, 1, 2.5, "x")) == [True, 1, 2.5, "x"]
    assert introspect._jsonable({1: _Weird()}) == {"1": {"python": "_Weird", "repr": "<weird>"}}
    assert introspect._type_name(None) is None
    assert introspect._type_name(int) == "int"
    assert introspect._type_name(_Weird()) == "<weird>"

    # parser_dict with positionals, options, choices, mutex groups, and aliased subparsers
    parser = argparse.ArgumentParser(prog="demo", description="desc")
    parser.add_argument("input", type=Path, help="input path")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--alpha", choices=["a", "b"], default="a")
    group.add_argument("--beta", action="store_true")
    subs = parser.add_subparsers(dest="cmd")
    sub = subs.add_parser("run", aliases=["r"], help="run sub")
    sub.add_argument("--flag", type=int, default=3)

    d = introspect.parser_dict(parser)
    assert d["prog"] == "demo"
    assert [p["dest"] for p in d["positionals"]] == ["input"]
    assert {o["dest"] for o in d["options"]} == {"alpha", "beta"}
    assert d["mutually_exclusive_groups"] == [["alpha", "beta"]]
    assert d["subcommands"]["run"]["aliases"] == ["r"]
    assert d["subcommands"]["r"]["aliases"] == ["run"]

    # Harness.capture handling SystemExit and normal capture
    h = introspect.Harness()
    h.capture("exit_early", lambda: (_ for _ in ()).throw(SystemExit(2)))
    assert h.errors["exit_early"] == "parser exited before capture"
    h.capture("ok", lambda: parser.parse_args([]))
    assert "ok" in h.captures

    # Fake winding_field module tree so introspect.main() runs end-to-end without importing scientific code
    def _make_entry(name: str):
        def _entry(argv=None):
            p = argparse.ArgumentParser(prog=name)
            p.add_argument("--flag", action="store_true")
            return p.parse_args(argv)

        return _entry

    wf = types.ModuleType("winding_field")
    wf.__file__ = "/fake/winding_field/__init__.py"
    wf.__version__ = "2.0.99"

    wf_cli = types.ModuleType("winding_field.cli")
    wf_cli.__file__ = "/fake/winding_field/cli.py"
    wf_cli.main = _make_entry("winding-field")

    wf_field = types.ModuleType("winding_field.field_workflow")
    wf_field.__file__ = "/fake/winding_field/field_workflow.py"
    wf_field.main = _make_entry("winding-field prepared")

    wf_surface = types.ModuleType("winding_field.surface_workflow")
    wf_surface.__file__ = "/fake/winding_field/surface_workflow.py"
    wf_surface.main = _make_entry("winding-field prepared surface")

    wf_flat = types.ModuleType("winding_field.flattening")
    wf_flat.__file__ = "/fake/winding_field/flattening/__init__.py"

    wf_patch = types.ModuleType("winding_field.flattening.patch_continue")
    wf_patch.__file__ = "/fake/winding_field/flattening/patch_continue.py"
    wf_patch.main = _make_entry("patch_continue")

    wf_tifxyz = types.ModuleType("winding_field.tifxyz_build")
    wf_tifxyz.__file__ = "/fake/winding_field/tifxyz_build.py"
    wf_tifxyz.main = _make_entry("tifxyz_build")

    wf.cli = wf_cli
    wf.field_workflow = wf_field
    wf.surface_workflow = wf_surface

    for mod_name, mod in {
        "winding_field": wf,
        "winding_field.cli": wf_cli,
        "winding_field.field_workflow": wf_field,
        "winding_field.surface_workflow": wf_surface,
        "winding_field.flattening": wf_flat,
        "winding_field.flattening.patch_continue": wf_patch,
        "winding_field.tifxyz_build": wf_tifxyz,
    }.items():
        monkeypatch.setitem(sys.modules, mod_name, mod)

    h.module("cli")
    assert h.modules["cli"] == "/fake/winding_field/cli.py"

    assert introspect.main() == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["schema"] == "winding-field-studio/cli-introspection/v1"
    assert payload["version"] == "2.0.99"
    assert payload["errors"] == {}
    assert {"root", "prepared", "prepared.surface", "scroll", "patch_continue", "tifxyz_build"} <= set(
        payload["captures"]
    )

    # Also exercise `if __name__ == "__main__"`
    with pytest.raises(SystemExit) as exc:
        runpy.run_module("studio_contracts.introspect", run_name="__main__")
    assert exc.value.code == 0
    capsys.readouterr()


# ---------------------------------------------------------------------------
# profiles.py
# ---------------------------------------------------------------------------


def _make_synthetic_studio(tmp_path: Path, *, extra_dep: str | None = None) -> Path:
    root = tmp_path / "studio"
    deps = sorted(profiles.ROOTS["control"] | {"zarr", "sprezzatura"})
    if extra_dep:
        deps.append(extra_dep)
    dep_lines = ",\n".join(f'  "{d}>=1.0"' for d in deps)
    (root / "deploy").mkdir(parents=True)
    (root / "migrations").mkdir(parents=True)
    (root / "pyproject.toml").write_text(
        f"""[project]
name = "winding-field-studio"
version = "2.0.0"
dependencies = [
{dep_lines}
]

[tool.setuptools]
package-dir = {{ studio_api = "services/api/studio_api", studio_contracts = "packages/contracts/studio_contracts", studio_adapters = "packages/adapters/studio_adapters", studio_scheduler = "services/scheduler/studio_scheduler", studio_worker = "services/worker/studio_worker", studio_preview = "services/preview/studio_preview", studio_science = "packages/science/studio_science" }}

[project.scripts]
studio-api = "studio_api.main:run"
studio-scheduler = "studio_scheduler.main:run"
studio-worker = "studio_worker.main:run"
studio-preview = "studio_preview.main:run"
"""
    )
    for rel in ("uv.lock", "deploy/Dockerfile", "deploy/engine-entrypoint.sh", "alembic.ini", "docker-compose.yml"):
        (root / rel).write_text(f"# {rel}\n")
    (root / "migrations/env.py").write_text("# migration\n")

    contract_files = (
        "__init__",
        "coverage",
        "digests",
        "files",
        "freeze",
        "snapshot",
        "preview_identity",
        "zarr2",
        "backup",
    )
    contracts_dir = root / "packages/contracts/studio_contracts"
    contracts_dir.mkdir(parents=True)
    for name in contract_files:
        (contracts_dir / f"{name}.py").write_text(f"# {name}\n")

    adapters_dir = root / "packages/adapters/studio_adapters"
    adapters_dir.mkdir(parents=True)
    for name in ("__init__.py", "zarr_field.py"):
        (adapters_dir / name).write_text(f"# {name}\n")

    for mod_path in (
        "services/api/studio_api",
        "services/scheduler/studio_scheduler",
        "services/worker/studio_worker",
        "services/preview/studio_preview",
        "packages/science/studio_science",
    ):
        d = root / mod_path
        d.mkdir(parents=True)
        (d / "__init__.py").write_text("")
        (d / "main.py").write_text("def run(): return 0\n")
    (root / "services/api/studio_api/public_scans.json").write_text("{}\n")
    return root


def test_profiles_export_check_install_and_errors(tmp_path, monkeypatch):
    root = _make_synthetic_studio(tmp_path)
    out = tmp_path / "exported"
    out.mkdir()

    # Wrong uv version rejected
    monkeypatch.setattr(subprocess, "check_output", lambda argv, **kw: "uv 0.0.1\n")
    with pytest.raises(ValueError, match=f"requires uv {profiles.UV_VERSION}"):
        profiles.export(root, out)

    # Mocked uv with exact version
    calls: list[list[str]] = []

    def fake_uv(argv, **kw):
        calls.append(list(argv))
        if argv[:2] == ["uv", "--version"]:
            return f"uv {profiles.UV_VERSION}\n"
        assert argv[:2] == ["uv", "export"]
        pruned = [argv[i + 1] for i, a in enumerate(argv) if a == "--prune"]
        return f"# pruned={','.join(pruned)}\nhttpx==0.27.0 --hash=sha256:{'a' * 64}\n".encode()

    monkeypatch.setattr(subprocess, "check_output", fake_uv)

    # Direct dependencies drift rejected
    bad_root = _make_synthetic_studio(tmp_path / "bad", extra_dep="unexpected-pkg")
    with pytest.raises(ValueError, match="Review Studio profiles"):
        profiles.export(bad_root, out)

    # Successful export
    exported = profiles.export(root, out)
    assert exported["uv"] == profiles.UV_VERSION
    assert exported["version"] == "2.0.0"
    assert set(exported["requirements"]) == {"control", "worker", "preview"}

    # check() error branches and happy path
    identity = {"variant": "cuda", "studio": exported}
    (out / "runtime.lock.json").write_text(json.dumps(identity))
    (out / "cli-contract.snapshot.json").write_text(json.dumps({"runtime_identity": {"different": True}}))
    with pytest.raises(ValueError, match="disagree"):
        profiles.check(root, out, "control")

    (out / "cli-contract.snapshot.json").write_text(json.dumps({"runtime_identity": identity}))
    profiles.check(root, out, "control")

    # Requirements drift
    (out / "worker.txt").write_bytes(b"tampered")
    with pytest.raises(ValueError, match="Studio worker requirements drift"):
        profiles.check(root, out, "worker")

    # Non-cuda variant rejected
    non_cuda = {"variant": "cpu", "studio": exported}
    (out / "runtime.lock.json").write_text(json.dumps(non_cuda))
    (out / "cli-contract.snapshot.json").write_text(json.dumps({"runtime_identity": non_cuda}))
    with pytest.raises(ValueError, match="inputs changed"):
        profiles.check(root, out, "control")

    # install() for all three roles
    for role, expected_scripts in (
        ("control", {"studio-api", "studio-scheduler"}),
        ("worker", {"studio-worker"}),
        ("preview", {"studio-preview"}),
    ):
        pkgs = tmp_path / f"pkgs-{role}"
        bins = tmp_path / f"bins-{role}"
        pkgs.mkdir()
        bins.mkdir()
        profiles.install(root, role, pkgs, bins)
        assert {p.name for p in bins.iterdir()} == expected_scripts
        assert (pkgs / "studio_contracts/backup.py").is_file() == (role == "control")
        assert (pkgs / "studio_contracts/coverage.py").is_file() == (role != "worker")
        assert (pkgs / "studio_contracts/files.py").is_file() == (role != "worker")
        assert (pkgs / "studio_contracts/zarr2.py").is_file() == (role != "worker")
        assert (pkgs / "studio_contracts/preview_identity.py").is_file() == (role in ("worker", "preview"))
        assert (pkgs / "studio_adapters/zarr_field.py").is_file() == (role in ("control", "preview"))
        assert (pkgs / "studio_api/public_scans.json").is_file() == (role == "control")


def test_profiles_main_actions(tmp_path, monkeypatch):
    app_dir = tmp_path / "app"
    app_dir.mkdir()
    purelib = tmp_path / "purelib"
    scripts = tmp_path / "scripts"
    purelib.mkdir()
    scripts.mkdir()
    workdir = tmp_path / "work"
    workdir.mkdir()

    def fake_uv(argv, **kw):
        if argv[:2] == ["uv", "--version"]:
            return f"uv {profiles.UV_VERSION}\n"
        return b"httpx==0.27.0 --hash=sha256:aaa\n"

    real_path_cls = Path

    class _AppRedirectPath(type(Path())):
        def __new__(cls, *args, **kwargs):
            if args == ("/app",):
                return real_path_cls(app_dir)
            return real_path_cls(*args, **kwargs)

    monkeypatch.chdir(workdir)
    monkeypatch.setattr(subprocess, "check_output", fake_uv)
    monkeypatch.setattr(sysconfig, "get_path", lambda name: str(purelib if name == "purelib" else scripts))
    import pathlib

    monkeypatch.setattr(pathlib, "Path", _AppRedirectPath)

    # 1. export action
    monkeypatch.setattr(sys, "argv", ["profiles.py", "export", "worker"])
    with pytest.raises(SystemExit) as exc:
        runpy.run_path(profiles.__file__, run_name="__main__")
    assert exc.value.code == 0
    manifest = json.loads((workdir / "studio-build.json").read_text())
    assert manifest["uv"] == profiles.UV_VERSION

    # 2. deploy action: mismatch raises ValueError, matching installs
    (workdir / "worker.txt").write_bytes(b"wrong")
    monkeypatch.setattr(sys, "argv", ["profiles.py", "deploy", "worker"])
    with pytest.raises(ValueError, match="Studio build inputs changed"):
        runpy.run_path(profiles.__file__, run_name="__main__")

    (workdir / "worker.txt").write_bytes((app_dir / "worker.txt").read_bytes())
    runpy.run_path(profiles.__file__, run_name="__main__")
    assert (scripts / "studio-worker").is_file()

    # 3. check, install, and unknown actions (using /app redirected to app_dir)
    identity = {"variant": "cuda", "studio": manifest}
    (app_dir / "runtime.lock.json").write_text(json.dumps(identity))
    (app_dir / "cli-contract.snapshot.json").write_text(json.dumps({"runtime_identity": identity}))

    monkeypatch.setattr(sys, "argv", ["profiles.py", "check", "worker"])
    runpy.run_path(profiles.__file__, run_name="__main__")

    monkeypatch.setattr(sys, "argv", ["profiles.py", "install", "preview"])
    runpy.run_path(profiles.__file__, run_name="__main__")
    assert (scripts / "studio-preview").is_file()

    monkeypatch.setattr(sys, "argv", ["profiles.py", "bogus", "worker"])
    with pytest.raises(SystemExit, match="unknown service installation action"):
        runpy.run_path(profiles.__file__, run_name="__main__")


# ---------------------------------------------------------------------------
# candidate.py
# ---------------------------------------------------------------------------


def _make_wheel(
    path: Path, version: str = "0.0.1.dev0", *, include_prepared: bool = True
) -> tuple[str, dict[str, str]]:
    files: dict[str, str] = {}
    with zipfile.ZipFile(path, "w") as zf:
        if include_prepared:
            content = b"# prepared\n"
            zf.writestr("sprezzatura/prepared.py", content)
            files["sprezzatura/prepared.py"] = hashlib.sha256(content).hexdigest()
        init_bytes = b"__version__ = '0.0.1.dev0'\n"
        zf.writestr("sprezzatura/__init__.py", init_bytes)
        files["sprezzatura/__init__.py"] = hashlib.sha256(init_bytes).hexdigest()
        zf.writestr(f"sprezzatura-{version}.dist-info/RECORD", b"record\n")
    return freeze._file_sha(path), files


def test_candidate_build_snapshot_check_inputs_and_native_identity(tmp_path, monkeypatch):
    rev = "a" * 40
    saved = json.loads((STUDIO_ROOT / "cli-contract.snapshot.json").read_bytes())
    capture = dict(saved["capture"])
    cli_ver = capture["cli_module_version"]
    science = {
        "variant": "cuda",
        "revision": rev,
        "cli": {
            "distribution": "winding-field",
            "source_tree": "1" * 40,
            "wheel": "winding_field-2.0.whl",
            "sha256": "2" * 64,
            "version": cli_ver,
        },
        "core": {
            "distribution": "winding-field-core",
            "source_tree": "3" * 40,
            "wheel": "winding_field_core-2.0.whl",
            "sha256": "4" * 64,
            "version": "2.0.0",
        },
    }

    # Entrypoint errors / version mismatch
    with pytest.raises(ValueError, match="incomplete parser capture"):
        candidate.build_snapshot({**capture, "entrypoint_errors": {"x": "boom"}}, science, "img", "id")

    # Happy path when build_operations covers every key in freeze.CLASSIFICATION
    full_ops = [
        {"operation_id": f"wf.{k.replace('-', '_').replace('.', '_')}", "key": k} for k in sorted(freeze.CLASSIFICATION)
    ]
    monkeypatch.setattr(freeze, "build_operations", lambda cap: full_ops)
    snap = candidate.build_snapshot(capture, science, "sprezzatura-cli:cuda-" + rev, "sha256:" + "9" * 64)
    assert snap["counts"]["public_operations"] == len(freeze.CLASSIFICATION)
    assert snap["runtime_identity"]["cli"]["version"] == cli_ver

    # _checked_source: dirty status raises, clean returns tree
    repo = tmp_path / "repo"
    (repo / "python/sprezzatura").mkdir(parents=True)
    (repo / "deploy/native").mkdir(parents=True)
    (repo / "python/sprezzatura/pyproject.toml").write_text('[project]\nversion = "0.0.1.dev0"\n')
    (repo / "deploy/native" / candidate.SHELL).write_text("#!/bin/sh\n")
    (repo / "python/sprezzatura" / candidate.ADAPTER).write_text("# adapter\n")
    (repo / "deploy/native" / candidate.LEGACY).write_text("# legacy\n")

    monkeypatch.setattr(
        subprocess,
        "check_output",
        lambda argv, **kw: b" M file\n" if argv[1] == "status" else "tree123\n",
    )
    with pytest.raises(ValueError, match="uncommitted cli changes"):
        candidate._checked_source(repo, rev, "components/cli", "cli")

    # check_inputs: non-cuda, invalid revision, wheel mismatch, happy path
    with pytest.raises(ValueError, match="CUDA"):
        candidate.check_inputs({"variant": "cpu"}, tmp_path, repo)
    with pytest.raises(ValueError, match="invalid monorepo revision"):
        candidate.check_inputs({"variant": "cuda", "revision": "short"}, tmp_path, repo)

    dist = tmp_path / "dist"
    (dist / "cli").mkdir(parents=True)
    (dist / "core").mkdir(parents=True)
    cli_whl = dist / "cli/winding_field-2.0.whl"
    core_whl = dist / "core/winding_field_core-2.0.whl"
    cli_whl.write_bytes(b"cli-whl")
    core_whl.write_bytes(b"core-whl")
    cli_sha = freeze._file_sha(cli_whl)
    core_sha = freeze._file_sha(core_whl)
    science["cli"]["sha256"] = cli_sha
    science["core"]["sha256"] = core_sha
    (dist / "packages.json").write_text(
        json.dumps(
            {
                "cli": {"source_tree": "1" * 40, "artifacts": {cli_whl.name: {"sha256": cli_sha}}},
                "core": {"source_tree": "3" * 40, "artifacts": {core_whl.name: {"sha256": core_sha}}},
            }
        )
    )

    trees = {
        "components/cli": "1" * 40,
        "components/core": "3" * 40,
        "python/sprezzatura": "5" * 40,
        "CMakeLists.txt": "6" * 40,
        "engine": "7" * 40,
        "apps/native": "8" * 40,
        "studio/deploy/Dockerfile": "9" * 40,
        "deploy/native": "a" * 40,
        f"deploy/native/{candidate.SHELL}": "b" * 40,
        f"python/sprezzatura/{candidate.ADAPTER}": "c" * 40,
        f"deploy/native/{candidate.LEGACY}": "d" * 40,
    }

    def fake_git(argv, **kw):
        if argv[:2] == ["git", "status"]:
            return b""
        if argv[:2] == ["git", "rev-parse"]:
            prefix = argv[2].split(":", 1)[1]
            return trees[prefix] + "\n"
        raise AssertionError(f"unexpected argv: {argv}")

    monkeypatch.setattr(subprocess, "check_output", fake_git)
    candidate.check_inputs(science, dist, repo)

    # Wheel mismatch branch
    bad_sci = {**science, "cli": {**science["cli"], "sha256": "0" * 64}}
    with pytest.raises(ValueError, match="cli wheel mismatch"):
        candidate.check_inputs(bad_sci, dist, repo)

    # _native_identity: missing SDK verifier pins on cpu, verifiers mismatch, and split happy path
    profile = tmp_path / "profile"
    (profile / "dist").mkdir(parents=True)
    sdk_whl = profile / "dist/sprezzatura-0.0.1.dev0-py3-none-any.whl"
    sdk_sha, sdk_files = _make_wheel(sdk_whl)
    (profile / "summary.json").write_text(
        json.dumps(
            {
                "status": "PASS",
                "profile": "sdk-cpu",
                "candidate": rev,
                "source_tree": trees["python/sprezzatura"],
                "version": "0.0.1.dev0",
                "artifacts": {sdk_whl.name: {"sha256": sdk_sha}},
            }
        )
    )
    sdk_science_base = {
        "variant": "cpu",
        "revision": rev,
        "sdk": {
            "distribution": "sprezzatura",
            "source_tree": trees["python/sprezzatura"],
            "version": "0.0.1.dev0",
            "wheel": sdk_whl.name,
            "sha256": sdk_sha,
            "files": sdk_files,
        },
        "native_sources": {p: trees[p] for p in candidate.NATIVE_INPUTS},
    }
    with pytest.raises(ValueError, match="missing SDK verifier pins"):
        candidate._native_identity(sdk_science_base, "sha256:" + "1" * 64, profile, repo)

    with pytest.raises(ValueError, match="native verifier pins mismatch"):
        candidate._native_identity({**sdk_science_base, "verifiers": {"wrong": "0" * 64}}, "id", profile, repo)

    # Complete split native identity check
    shell_sha = freeze._file_sha(repo / "deploy/native" / candidate.SHELL)
    adapter_sha = freeze._file_sha(repo / "python/sprezzatura" / candidate.ADAPTER)
    bin_sha = "f" * 64
    native_sci = {
        **sdk_science_base,
        "verifiers": {candidate.SHELL: shell_sha, candidate.ADAPTER: adapter_sha},
    }
    expected_native = {
        "status": "PASS",
        "revision": rev,
        "native_sources": native_sci["native_sources"],
        "sdk_sha256": sdk_sha,
        "binary_sha256": bin_sha,
    }

    def fake_native_exec(argv, **kw):
        if argv[0] == "git":
            return fake_git(argv, **kw)
        if "/usr/bin/sha256sum" in argv:
            return (
                f"{shell_sha}  {candidate.RUNTIME}/{candidate.SHELL}\n"
                f"{adapter_sha}  {candidate.RUNTIME}/{candidate.ADAPTER}\n"
                f"{bin_sha}  {candidate.NATIVE_BINARY}\n"
            )
        if freeze.IMAGE_PYTHON in argv:
            return json.dumps(expected_native).encode()
        raise AssertionError(f"unexpected argv: {argv}")

    monkeypatch.setattr(subprocess, "check_output", fake_native_exec)
    nat_id = candidate._native_identity(native_sci, "sha256:" + "1" * 64, profile, repo)
    assert nat_id["native"]["binary_sha256"] == bin_sha
    assert nat_id["sdk_verifier_sha256"] == adapter_sha


def test_candidate_inspect_capture_sdk_generate_compose_and_main(tmp_path, monkeypatch, capsys):
    digest_id = "sha256:" + "1" * 64
    other_digest = "sha256:" + "2" * 64

    # _inspect digest not found in RepoDigests
    monkeypatch.setattr(
        subprocess,
        "check_output",
        lambda argv, **kw: json.dumps([{"Id": digest_id, "RepoDigests": [f"repo@{other_digest}"]}]).encode(),
    )
    with pytest.raises(ValueError, match="not found in registry provenance"):
        candidate._inspect(f"repo@{digest_id}")

    # capture_sdk_image validation branches
    with pytest.raises(ValueError, match="immutable SDK image ID"):
        candidate.capture_sdk_image("bad:latest", tmp_path)

    # Platform / ID mismatch
    monkeypatch.setattr(candidate, "_inspect", lambda img: {"Id": other_digest, "Os": "linux", "Architecture": "arm64"})
    with pytest.raises(ValueError, match="SDK image ID or platform mismatch"):
        candidate.capture_sdk_image(digest_id, tmp_path)

    # Staging context mismatch vs happy path
    staged_science = {"variant": "cpu", "revision": "a" * 40}
    monkeypatch.setattr(
        candidate,
        "_inspect",
        lambda img: {"Id": digest_id, "Os": "linux", "Architecture": "amd64", "RepoDigests": [f"repo@{digest_id}"]},
    )

    def fake_run_stage(argv, **kw):
        ctx = Path(argv[-1])
        (ctx / "candidate").mkdir(parents=True)
        (ctx / "candidate/science.json").write_text(json.dumps(staged_science))
        (ctx / "candidate/science.txt").write_text("pin-ok\n")
        return subprocess.CompletedProcess(argv, 0)

    monkeypatch.setattr(subprocess, "run", fake_run_stage)
    monkeypatch.setattr(
        subprocess,
        "check_output",
        lambda argv, **kw: b"wrong-pin" if "science.txt" in argv[-1] else json.dumps(staged_science).encode(),
    )
    with pytest.raises(ValueError, match="differs from the verified staging context"):
        candidate.capture_sdk_image(digest_id, tmp_path)

    monkeypatch.setattr(
        subprocess,
        "check_output",
        lambda argv, **kw: b"pin-ok\n" if "science.txt" in argv[-1] else json.dumps(staged_science).encode(),
    )
    monkeypatch.setattr(candidate, "_native_identity", lambda *a, **k: {"native": {"status": "PASS"}})
    sdk_result = candidate.capture_sdk_image(digest_id, tmp_path)
    assert sdk_result["image_id"] == digest_id
    assert sdk_result["platform"] == "linux/amd64"

    # generate(): incomplete coverage fails, complete coverage succeeds
    dest = tmp_path / "gen"
    dest.mkdir()
    snap = {
        "schema": freeze.SCHEMA,
        "contract_digest": "d" * 64,
        "runtime_identity": {"contract_digest": "d" * 64},
        "runtime": {"cli": {}},
        "operations": [{"operation_id": "wf.demo", "invocation": ["demo"], "classification": "research"}],
    }
    monkeypatch.setattr(profiles, "export", lambda cwd, d: {"inputs": "abc", "requirements": {}})
    monkeypatch.setenv("STUDIO_CONTRACT_PATH", str(STUDIO_ROOT / "cli-contract.snapshot.json"))
    import studio_adapters.registry as reg_mod

    fake_reg_bad = SimpleNamespace(
        contract=SimpleNamespace(digest="d" * 64),
        coverage_rows=lambda: [{"implementation_status": "PENDING"}],
        adapters=lambda: [],
    )
    monkeypatch.setattr(reg_mod, "registry", lambda: fake_reg_bad)
    with pytest.raises(ValueError, match="incomplete Studio route coverage"):
        candidate.generate(snap, dest)

    fake_reg_ok = SimpleNamespace(
        contract=SimpleNamespace(digest="d" * 64),
        coverage_rows=lambda: [{"implementation_status": "IMPLEMENTED"}],
        adapters=lambda: [],
    )
    monkeypatch.setattr(reg_mod, "registry", lambda: fake_reg_ok)
    candidate.generate(snap, dest)
    assert (dest / "coverage-matrix.csv").is_file()
    assert (dest / "runtime-capabilities.json").is_file()
    assert (dest / "workflow-inventory.json").is_file()

    # check_compose: bad data root and worker network_mode/read_only
    base_compose = {
        "services": {
            "api": {
                "image": "ctrl:1",
                "build": {"target": "control"},
                "environment": {"STUDIO_DATA_ROOT": "relative/path", "STUDIO_ENV": "production"},
                "volumes": [],
            },
            "scheduler": {
                "image": "ctrl:1",
                "build": {"target": "control"},
                "environment": {"STUDIO_DATA_ROOT": "relative/path", "STUDIO_ENV": "production"},
                "volumes": [],
            },
            "worker": {
                "image": "worker:1",
                "build": {"target": "worker"},
                "network_mode": "bridge",
                "read_only": False,
                "environment": {"STUDIO_DATA_ROOT": "/srv/data", "STUDIO_ENV": "production"},
                "volumes": [],
            },
            "preview": {
                "image": "preview:1",
                "build": {"target": "preview"},
                "environment": {"STUDIO_DATA_ROOT": "/srv/data", "STUDIO_ENV": "production"},
                "volumes": [],
            },
        }
    }
    with pytest.raises(ValueError, match="absolute managed data root"):
        candidate.check_compose(base_compose, {})

    base_compose["services"]["api"]["environment"]["STUDIO_DATA_ROOT"] = "/srv/data"
    with pytest.raises(ValueError, match="private filesystem and no network"):
        candidate.check_compose(base_compose, {})

    # candidate.main(): --sdk-only conflicts, --sdk-only happy path, --check drift, --check match, create, exists
    monkeypatch.setattr(sys, "argv", ["candidate", "--packages", str(tmp_path), "--sdk-only", "--check"])
    with pytest.raises(SystemExit) as exc:
        candidate.main()
    assert exc.value.code == 2

    monkeypatch.setattr(candidate, "capture_sdk_image", lambda img, pkg, prof: {"ok": True})
    monkeypatch.setattr(sys, "argv", ["candidate", "--image", digest_id, "--packages", str(tmp_path), "--sdk-only"])
    candidate.main()
    assert json.loads(capsys.readouterr().out) == {"ok": True}

    cand_target = tmp_path / "deploy/candidate"
    cand_target.parent.mkdir(parents=True)
    monkeypatch.setattr(candidate, "CANDIDATE", cand_target)
    monkeypatch.setattr(candidate, "capture_image", lambda img, pkg, prof: {"runtime_identity": {"v": 1}})
    monkeypatch.setattr(candidate, "generate", lambda s, d: (d / "file.json").write_text('{"a": 1}'))
    monkeypatch.setattr(candidate, "check_compose", lambda cfg, ident: None)
    monkeypatch.setattr(subprocess, "check_output", lambda argv, **kw: b'{"services": {}}')

    # Fresh create + compose check
    monkeypatch.setattr(sys, "argv", ["candidate", "--image", digest_id, "--packages", str(tmp_path), "--compose"])
    candidate.main()
    assert cand_target.is_dir()
    assert json.loads(capsys.readouterr().out) == {"v": 1}

    # Creating again without --check fails with FileExistsError
    monkeypatch.setattr(sys, "argv", ["candidate", "--image", digest_id, "--packages", str(tmp_path)])
    with pytest.raises(FileExistsError, match="archive the previous"):
        candidate.main()

    # --check matching succeeds
    monkeypatch.setattr(sys, "argv", ["candidate", "--image", digest_id, "--packages", str(tmp_path), "--check"])
    candidate.main()
    capsys.readouterr()

    # --check with drift raises ValueError
    (cand_target / "file.json").write_text('{"a": 2}')
    with pytest.raises(ValueError, match="candidate drift in file.json"):
        candidate.main()


def test_candidate_capture_image_branches(tmp_path, monkeypatch):
    digest_id = "sha256:" + "1" * 64
    rev = "a" * 40
    tag_plain = f"sprezzatura-cli:cuda-{rev}"
    tag_native = f"sprezzatura-cli:cuda-{rev}-native"
    monkeypatch.setattr(candidate, "check_inputs", lambda *a, **k: None)
    monkeypatch.setattr(
        candidate,
        "_inspect",
        lambda img: {"Id": digest_id, "Os": "linux", "Architecture": "arm64", "RepoDigests": []},
    )
    monkeypatch.setattr(
        subprocess,
        "check_output",
        lambda argv, **kw: json.dumps({"variant": "cuda", "revision": rev, "sdk": {}}).encode(),
    )
    with pytest.raises(ValueError, match="incomplete native image provenance"):
        candidate.capture_image(tag_plain, tmp_path)

    monkeypatch.setattr(
        subprocess,
        "check_output",
        lambda argv, **kw: json.dumps({"variant": "cuda", "revision": rev, "sdk": {}, "native_sources": {}}).encode(),
    )
    with pytest.raises(ValueError, match="CLI image tag differs"):
        candidate.capture_image(tag_plain, tmp_path)

    with pytest.raises(ValueError, match="native image must target linux/amd64"):
        candidate.capture_image(tag_native, tmp_path)

    monkeypatch.setattr(
        candidate,
        "_inspect",
        lambda img: {"Id": digest_id, "Os": "linux", "Architecture": "amd64", "RepoDigests": [f"repo@{digest_id}"]},
    )
    monkeypatch.setattr(candidate, "_native_identity", lambda *a, **k: {"native": {"status": "PASS"}})
    monkeypatch.setattr(freeze, "capture_contract", lambda *a, **k: ({}, {"parsers": {"root": {"subcommands": {}}}}))
    monkeypatch.setattr(
        candidate,
        "build_snapshot",
        lambda cap, sci, img, img_id: {
            "operations": [],
            "contract_digest": "d" * 64,
            "runtime_identity": {"image": img, "image_id": img_id},
        },
    )
    monkeypatch.setattr(freeze, "check_host_matrix", lambda *a, **k: None)
    captured = candidate.capture_image(tag_native, tmp_path)
    assert captured["runtime_identity"]["platform"] == "linux/amd64"
    assert captured["runtime_identity"]["native"] == {"status": "PASS"}


# ---------------------------------------------------------------------------
# freeze.py
# ---------------------------------------------------------------------------


def test_freeze_locate_git_provenance_normalize_and_capture(tmp_path, monkeypatch):
    # locate_cli & locate_core: explicit valid and missing error
    cli_root = tmp_path / "cli"
    (cli_root / "src/winding_field").mkdir(parents=True)
    (cli_root / "src/winding_field/cli.py").write_text("# cli\n")
    assert freeze.locate_cli(str(cli_root)) == cli_root.resolve()

    core_root = tmp_path / "core"
    (core_root / "src").mkdir(parents=True)
    (core_root / "src/field_runtime.py").write_text("# core\n")
    (core_root / "pyproject.toml").write_text("[project]\nname='core'\n")
    assert freeze.locate_core(str(core_root)) == core_root.resolve()

    monkeypatch.setattr(freeze, "STUDIO_ROOT", tmp_path / "empty/a/b/c")
    monkeypatch.delenv("WINDING_FIELD_CLI_ROOT", raising=False)
    monkeypatch.delenv("WINDING_FIELD_CORE_ROOT", raising=False)
    with pytest.raises(SystemExit, match="cannot locate winding-field-cli"):
        freeze.locate_cli()
    with pytest.raises(SystemExit, match="cannot locate winding-field-experiments core"):
        freeze.locate_core()

    # git_state with untracked file and untracked directory
    (cli_root / "loose.txt").write_text("loose")
    (cli_root / "untracked_dir").mkdir()
    (cli_root / "untracked_dir/nested.txt").write_text("nested")

    def fake_run(argv, **kw):
        if argv == ["git", "rev-parse", "HEAD"]:
            return subprocess.CompletedProcess(argv, 0, stdout="deadbeef\n", stderr="")
        if argv == ["git", "rev-parse", "--abbrev-ref", "HEAD"]:
            return subprocess.CompletedProcess(argv, 0, stdout="main\n", stderr="")
        if argv == ["git", "status", "--porcelain=v1"]:
            return subprocess.CompletedProcess(
                argv, 0, stdout=" M tracked.py\n?? loose.txt\n?? untracked_dir\n", stderr=""
            )
        if argv[:2] == ["git", "diff"]:
            return subprocess.CompletedProcess(argv, 0, stdout="diff-body", stderr="")
        raise AssertionError(argv)

    monkeypatch.setattr(freeze, "_run", fake_run)
    gs = freeze.git_state(cli_root)
    assert gs["commit"] == "deadbeef"
    assert gs["dirty"] is True
    assert [u["path"] for u in gs["untracked"]] == ["loose.txt", "untracked_dir/nested.txt"]

    # provenance()
    (cli_root / "provenance").mkdir()
    (cli_root / "provenance/core.json").write_text(json.dumps({"revision": "1" * 40}))
    (cli_root / "pyproject.toml").write_text("[project]\nversion='2.0'\n")
    (cli_root / "README.md").write_text("# readme\n")
    prov = freeze.provenance(cli_root)
    assert prov["core.json"]["revision"] == "1" * 40
    assert "pyproject.toml" in prov and "README.md" in prov

    # normalize_host_defaults
    captures = {
        "scroll": {
            "subcommands": {"merge": {"parser": {"options": [{"dest": "workers", "default": 8}], "positionals": []}}}
        }
    }
    norm = freeze.normalize_host_defaults(captures)
    assert len(norm) == 1 and norm[0]["dest"] == "workers"
    assert captures["scroll"]["subcommands"]["merge"]["parser"]["options"][0]["default"] is None

    # capture_contract error branches and success
    with pytest.raises(SystemExit, match="set --image"):
        freeze.capture_contract(cli_root, core_root, "")

    monkeypatch.setattr(
        freeze, "_run", lambda argv, **kw: subprocess.CompletedProcess(argv, 1, stdout="", stderr="boom")
    )
    with pytest.raises(SystemExit, match="introspection failed"):
        freeze.capture_contract(cli_root, core_root, "img@sha256:" + "0" * 64)

    monkeypatch.setattr(
        freeze,
        "_run",
        lambda argv, **kw: subprocess.CompletedProcess(
            argv, 0, stdout=json.dumps({"captures": {"root": {}}, "errors": {}}), stderr=""
        ),
    )
    with pytest.raises(SystemExit, match="introspection did not capture"):
        freeze.capture_contract(cli_root, core_root, "img@sha256:" + "0" * 64)

    ok_intro = {
        "python": "3.12",
        "executable": freeze.IMAGE_PYTHON,
        "version": "2.0.0",
        "modules": {},
        "errors": {},
        "captures": {
            "root": {"subcommands": {}},
            "prepared": {},
            "prepared.surface": {},
            "constant-sheet": {},
            "sheet-atlas": {},
        },
    }
    monkeypatch.setattr(
        freeze, "_run", lambda argv, **kw: subprocess.CompletedProcess(argv, 0, stdout=json.dumps(ok_intro), stderr="")
    )
    intro_out, cap_out = freeze.capture_contract(cli_root, core_root, "img@sha256:" + "0" * 64)
    assert cap_out["cli_module_version"] == "2.0.0"
    assert intro_out["version"] == "2.0.0"


def test_freeze_overrides_ops_capabilities_coverage_freeze_check_and_main(tmp_path, monkeypatch, capsys):
    # parameters_from_parser + _merge_override (command skip, bool_flags default fill, storeconst+store, other_flags)
    parser = {
        "positionals": [{"dest": "command", "option_strings": []}],
        "options": [
            {"dest": "offline", "option_strings": ["--offline"], "action": "storetrue", "default": None},
            {"dest": "offline", "option_strings": ["--no-offline"], "action": "storefalse", "default": False},
            {"dest": "cpus", "option_strings": ["--auto-cpus"], "action": "storeconst", "const": None},
            {"dest": "cpus", "option_strings": ["--cpus"], "action": "store", "type": "int"},
            {"dest": "extra", "option_strings": ["--extra-a"], "action": "store", "type": "str"},
            {"dest": "extra", "option_strings": ["--extra-b"], "action": "store", "type": "str"},
            {"dest": "limit", "option_strings": ["--limit"], "action": "store", "type": "int"},
            {"dest": "limit", "option_strings": ["--no-limit"], "action": "storeconst", "const": None},
            {"dest": "range", "option_strings": ["--range"], "action": "store"},
            {"dest": "turns", "option_strings": ["--turns"], "action": "store", "nargs": 2, "type": "int"},
            {"dest": "fibre_long_lags_um", "option_strings": ["--fibre-long-lags-um"], "action": "store"},
        ],
    }
    params = freeze.parameters_from_parser(parser)
    assert "command" not in params
    assert params["offline"]["bool_flags"] == {"true": "--offline", "false": "--no-offline"}
    assert params["offline"]["default"] is False
    assert params["cpus"]["flag"] == "--cpus"
    assert params["cpus"]["const_flag"] == {"flag": "--auto-cpus", "const": None}
    assert params["limit"]["const_flag"] == {"flag": "--no-limit", "const": None}
    assert params["extra"]["other_flags"] == [{"flag": "--extra-b", "action": "store"}]

    # _op special wire types for calibrate-spiral and scroll.surface
    op_cal = freeze._op("calibrate-spiral", ["calibrate-spiral"], parser, source="winding_field.cli")
    assert op_cal["parameters"]["range"]["value_kind"] == "path"
    assert op_cal["parameters"]["turns"]["value_kind"] == "int_list"
    assert op_cal["parameters"]["fibre_long_lags_um"]["value_kind"] == "float_list"

    scroll_surf_parser = {"positionals": [{"dest": "plan", "option_strings": []}], "options": []}
    op_ss = freeze._op("scroll.surface", ["scroll", "surface"], scroll_surf_parser, source="winding_field.scroll")
    assert op_ss["parameters"]["plan"]["value_kind"] == "path"

    # runtime_capabilities with model .pt file and tools/*.py
    cli_root = tmp_path / "cli"
    (cli_root / "models").mkdir(parents=True)
    (cli_root / "models/weights.pt").write_bytes(b"pt-bytes")
    (cli_root / "tools").mkdir()
    (cli_root / "tools/demo.py").write_text("# tool\n")
    (cli_root / "provenance").mkdir()
    (cli_root / "provenance/core.json").write_text(json.dumps({"revision": "c" * 40}))
    (cli_root / "pyproject.toml").write_text("[project]\nversion='2.0'\n")
    (cli_root / "src/winding_field").mkdir(parents=True)
    (cli_root / "src/winding_field/cli.py").write_text("# cli\n")

    monkeypatch.setattr(
        freeze, "_run", lambda argv, **kw: subprocess.CompletedProcess(argv, 0, stdout="doctor ok", stderr="")
    )
    caps = freeze.runtime_capabilities(cli_root, "img@sha256:" + "1" * 64)
    assert caps["cli"]["doctor"]["returncode"] == 0
    assert len(caps["models"]) == 1
    assert len(caps["external_tools"]) == 1
    assert caps["declared_but_absent"][0]["path"] == "tools/bench_solver.py"

    # write_coverage fallback when registry import/call raises
    import studio_adapters.registry as reg_mod

    monkeypatch.setattr(reg_mod, "registry", lambda: (_ for _ in ()).throw(RuntimeError("no registry")))
    cov_csv = tmp_path / "cov.csv"
    freeze.write_coverage([op_cal], cov_csv)
    assert "adapter registry unavailable: RuntimeError" in cov_csv.read_text()

    # check_host_matrix pass & fail
    matrix = tmp_path / "compat.csv"
    matrix.write_text(f"operation_id,host_digest\n{op_cal['operation_id']},abc\n")
    freeze.check_host_matrix(matrix, [op_cal], "abc")
    with pytest.raises(ValueError, match="does not match"):
        freeze.check_host_matrix(matrix, [op_cal], "wrong")

    # Full freeze() + check() + main() redirected to tmp studio dir
    studio_tmp = tmp_path / "studio_out"
    studio_tmp.mkdir()
    monkeypatch.setattr(freeze, "STUDIO_ROOT", studio_tmp)
    core_root = tmp_path / "core"
    (core_root / "src").mkdir(parents=True)
    (core_root / "src/field_runtime.py").write_text("")
    (core_root / "pyproject.toml").write_text("")

    minimal_capture = {
        "captured_with_python": "3.12",
        "captured_with_executable": freeze.IMAGE_PYTHON,
        "cli_module_version": "2.0.0",
        "modules": {},
        "entrypoint_errors": {},
        "host_dependent_defaults": [],
        "parsers": {
            "root": {
                "subcommands": {
                    "demo": {"parser": {"positionals": [], "options": []}},
                    "constant-sheet": {
                        "parser": {"subcommands": {"status": {"parser": {"positionals": [], "options": []}}}}
                    },
                    "sheet-atlas": {
                        "parser": {"subcommands": {"verify": {"parser": {"positionals": [], "options": []}}}}
                    },
                    "surface-export": {"parser": {"positionals": [], "options": []}},
                    "surface-atlas": {"parser": {"positionals": [], "options": []}},
                    "surface-probe": {"parser": {"positionals": [], "options": []}},
                    "surface-geometry-check": {"parser": {"positionals": [], "options": []}},
                    "ct-visuals": {"parser": {"positionals": [], "options": []}},
                    "patch-visuals": {"parser": {"positionals": [], "options": []}},
                    "run-watch": {"parser": {"positionals": [], "options": []}},
                    "scroll": {"parser": {"subcommands": {"plan": {"parser": {"positionals": [], "options": []}}}}},
                    "field-advice": {"parser": {"positionals": [], "options": []}},
                    "field-converge": {"parser": {"positionals": [], "options": []}},
                }
            },
            "prepared": {"positionals": [], "options": []},
            "prepared.surface": {"positionals": [], "options": []},
            "patch_continue": {"positionals": [], "options": []},
            "tifxyz_build": {"positionals": [], "options": []},
        },
        "pythonpath": [freeze.IMAGE_CONTRACTS],
        "image": "img:1",
    }
    monkeypatch.setattr(freeze, "locate_core", lambda explicit=None: core_root)
    cli_git = {"commit": "1" * 40, "identity_sha256": "2" * 64, "dirty": False}
    core_git = {"commit": "c" * 40, "identity_sha256": "3" * 64, "dirty": False}
    monkeypatch.setattr(freeze, "git_state", lambda r: cli_git if r == cli_root else core_git)
    monkeypatch.setattr(freeze, "capture_contract", lambda r, c, img: ({}, minimal_capture))

    # check() when snapshot missing returns 2
    assert freeze.check(cli_root, "img:1") == 2

    # main() freezes snapshot into studio_tmp
    assert freeze.main(["--cli-root", str(cli_root), "--image", "img:1"]) == 0
    out_summary = json.loads(capsys.readouterr().out)
    assert out_summary["counts"]["public_operations"] > 0

    # main --check succeeds (0)
    assert freeze.main(["--cli-root", str(cli_root), "--image", "img:1", "--check"]) == 0
    assert "contract is current" in capsys.readouterr().out

    # Drift detection across all 6 drift checks (image, digest, cli commit/worktree, core commit/worktree)
    cli_git["commit"] = "9" * 40
    cli_git["identity_sha256"] = "8" * 64
    core_git["commit"] = "7" * 40
    core_git["identity_sha256"] = "6" * 64
    minimal_capture["cli_module_version"] = "2.9.9"
    assert freeze.check(cli_root, "img:2") == 2
    err = capsys.readouterr().err
    for phrase in (
        "CLI image changed",
        "contract digest changed",
        "commit changed",
        "dirty worktree identity changed",
        "core checkout commit changed",
        "core checkout worktree identity changed",
    ):
        assert phrase in err


# ---------------------------------------------------------------------------
# zarr2.py
# ---------------------------------------------------------------------------


def _v3_meta(**overrides) -> dict:
    base = {
        "zarr_format": 3,
        "node_type": "array",
        "shape": [4, 4],
        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [2, 2]}},
        "data_type": "float32",
        "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
        "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
        "fill_value": "NaN",
    }
    base.update(overrides)
    return base


def test_zarr2_v3_meta_validation_and_transpose(tmp_path):
    # Valid v3 with transpose C, transpose F, and special float fill_value strings
    m_c = zarr2._read_v3_meta(
        _v3_meta(
            codecs=[
                {"name": "transpose", "configuration": {"order": [0, 1]}},
                {"name": "bytes", "configuration": {"endian": "big"}},
            ],
            fill_value="Infinity",
        )
    )
    assert m_c.order == "C" and m_c.dtype == ">f4" and m_c.fill_value == float("inf")

    m_f = zarr2._read_v3_meta(
        _v3_meta(
            codecs=[
                {"name": "transpose", "configuration": {"order": [1, 0]}},
                {"name": "bytes", "configuration": {"endian": "little"}},
            ],
            fill_value="-Infinity",
        )
    )
    assert m_f.order == "F" and m_f.fill_value == float("-inf")

    bad_cases = [
        ({"zarr_format": 2}, "expected Zarr v3 array metadata"),
        ({"node_type": "group"}, "expected Zarr v3 array node"),
        ({"chunk_grid": {"name": "rectilinear"}}, "invalid Zarr v3 shape or chunk_grid"),
        ({"shape": [4], "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [2]}}}, "2D or 3D"),
        ({"shape": [0, 4]}, "invalid Zarr v3 dimension"),
        ({"data_type": "float16"}, "unsupported Zarr v3 data_type"),
        ({"chunk_key_encoding": {"name": "bad"}}, "unsupported Zarr v3 chunk_key_encoding"),
        ({"chunk_key_encoding": {"name": "default", "configuration": [1]}}, "invalid Zarr v3 chunk_key_encoding"),
        (
            {"chunk_key_encoding": {"name": "default", "configuration": {"separator": "-"}}},
            "unsupported Zarr v3 separator",
        ),
        ({"codecs": []}, "invalid Zarr v3 codecs"),
        ({"codecs": [{"name": "sharding_indexed", "configuration": {}}]}, "invalid Zarr v3 sharding_indexed"),
        (
            {"codecs": [{"name": "sharding_indexed", "configuration": {"chunk_shape": [0, 2]}}]},
            "invalid Zarr v3 inner chunk_shape",
        ),
        (
            {
                "shape": [6, 6],
                "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [3, 3]}},
                "codecs": [{"name": "sharding_indexed", "configuration": {"chunk_shape": [2, 2]}}],
            },
            "multiple of inner chunk_shape",
        ),
        (
            {
                "shape": [512, 512],
                "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [512, 512]}},
                "codecs": [{"name": "sharding_indexed", "configuration": {"chunk_shape": [1, 1]}}],
            },
            "too many inner chunks",
        ),
        (
            {
                "codecs": [
                    {
                        "name": "sharding_indexed",
                        "configuration": {
                            "chunk_shape": [2, 2],
                            "index_location": "middle",
                            "index_codecs": [{"name": "bytes"}],
                            "codecs": [{"name": "bytes"}],
                        },
                    }
                ]
            },
            "unsupported Zarr v3 index_location",
        ),
        (
            {
                "codecs": [
                    {
                        "name": "sharding_indexed",
                        "configuration": {
                            "chunk_shape": [2, 2],
                            "index_codecs": [{"name": "bytes", "configuration": {"endian": "big"}}],
                            "codecs": [{"name": "bytes"}],
                        },
                    }
                ]
            },
            "unsupported Zarr v3 sharding_indexed index_codecs",
        ),
        (
            {
                "codecs": [
                    {
                        "name": "sharding_indexed",
                        "configuration": {
                            "chunk_shape": [2, 2],
                            "index_codecs": [{"name": "bytes"}, {"name": "gzip"}],
                            "codecs": [{"name": "bytes"}],
                        },
                    }
                ]
            },
            "unsupported Zarr v3 sharding_indexed index checksum",
        ),
        (
            {
                "codecs": [
                    {
                        "name": "sharding_indexed",
                        "configuration": {
                            "chunk_shape": [2, 2],
                            "index_codecs": [{"name": "bytes"}],
                            "codecs": [],
                        },
                    }
                ]
            },
            "invalid Zarr v3 inner codecs",
        ),
        ({"codecs": [{"name": "bytes", "configuration": {"endian": "middle"}}]}, "endianness"),
        (
            {
                "shape": [4, 4, 4],
                "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [2, 2, 2]}},
                "codecs": [{"name": "transpose", "configuration": {"order": [0, 2, 1]}}],
            },
            "transpose order",
        ),
        ({"codecs": [{"name": "lz4"}]}, "unsupported Zarr v3 codec"),
    ]
    for overrides, pattern in bad_cases:
        with pytest.raises(zarr2.ZarrError, match=pattern):
            zarr2._read_v3_meta(_v3_meta(**overrides))


def test_zarr2_read_meta_v2_and_decoders_errors(tmp_path):
    # Symlink .zarray rejected
    d_sym = tmp_path / "sym"
    d_sym.mkdir()
    target = tmp_path / "real.json"
    target.write_text("{}")
    (d_sym / ".zarray").symlink_to(target)
    with pytest.raises(zarr2.ZarrError, match="single local Zarr array metadata file"):
        zarr2.read_meta(d_sym)

    # Oversized metadata (> 1 MiB)
    d_big = tmp_path / "big"
    d_big.mkdir()
    (d_big / ".zarray").write_bytes(b" " * ((1 << 20) + 10))
    with pytest.raises(zarr2.ZarrError, match="exceeds 1 MiB"):
        zarr2.read_meta(d_big)

    # Non-dict JSON root
    d_list = tmp_path / "list"
    d_list.mkdir()
    (d_list / ".zarray").write_text("[1, 2, 3]")
    with pytest.raises(zarr2.ZarrError, match="JSON object"):
        zarr2.read_meta(d_list)

    # v2 metadata error variants
    base_v2 = {
        "zarr_format": 2,
        "shape": [4, 4],
        "chunks": [2, 2],
        "dtype": "<f4",
        "compressor": None,
        "filters": None,
        "order": "C",
    }
    for idx, (patch, pattern) in enumerate(
        [
            ({"zarr_format": 3}, "only portable Zarr v2"),
            ({"shape": [4], "chunks": [2]}, "2D or 3D"),
            ({"shape": [0, 4]}, "invalid Zarr dimension"),
            ({"dtype": "<c8"}, "unsupported Zarr dtype"),
            ({"order": "A"}, "unsupported Zarr layout"),
        ]
    ):
        d = tmp_path / f"v2bad-{idx}"
        d.mkdir()
        (d / ".zarray").write_text(json.dumps({**base_v2, **patch}))
        with pytest.raises(zarr2.ZarrError, match=pattern):
            zarr2.read_meta(d)

    # _decoders errors: invalid filters, unsupported compressor, invalid codec config
    m = zarr2.ArrayMeta((4, 4), (2, 2), "<u2", None, "not-a-list", 0, "C", ".")
    with pytest.raises(zarr2.ZarrError, match="invalid Zarr filters"):
        zarr2._decoders(m, np.dtype("<u2"), 8)

    m2 = zarr2.ArrayMeta((4, 4), (2, 2), "<u2", {"id": "bz2"}, None, 0, "C", ".")
    with pytest.raises(zarr2.ZarrError, match="unsupported Zarr compressor"):
        zarr2._decoders(m2, np.dtype("<u2"), 8)

    m3 = zarr2.ArrayMeta((4, 4), (2, 2), "<u2", {"id": "gzip", "bogus": 1}, None, 0, "C", ".")
    with pytest.raises(zarr2.ZarrError, match="invalid Zarr codec configuration"):
        zarr2._decoders(m3, np.dtype("<u2"), 8)


def test_zarr2_decode_v3_codecs_and_errors():
    raw = np.arange(4, dtype="<f4").tobytes()
    size = len(raw)

    # crc32c valid, truncated, mismatch
    crc_bytes = zarr2._crc32c(raw).to_bytes(4, "little")
    assert zarr2._decode_v3(({"name": "bytes"}, {"name": "crc32c"}), raw + crc_bytes, size) == raw
    with pytest.raises(zarr2.ZarrError, match="truncated Zarr v3 crc32c"):
        zarr2._decode_v3(({"name": "crc32c"},), b"12", size)
    with pytest.raises(zarr2.ZarrError, match="crc32c checksum mismatch"):
        zarr2._decode_v3(({"name": "crc32c"},), raw + b"\x00\x00\x00\x00", size)

    # gzip trailing garbage / incomplete
    gz = gzip.compress(raw)
    assert zarr2._decode_v3(({"name": "gzip"},), gz, size) == raw
    with pytest.raises(zarr2.ZarrError, match="invalid Zarr v3 gzip stream"):
        zarr2._decode_v3(({"name": "gzip"},), gz + b"extra", size)

    # zstd valid, invalid frame size, wrong decoded payload size
    zstd_codec = numcodecs.get_codec({"id": "zstd", "level": 1})
    zstd_ok = bytes(zstd_codec.encode(raw))
    assert bytes(zarr2._decode_v3(({"name": "zstd"},), zstd_ok, size)) == raw
    with pytest.raises(zarr2.ZarrError, match="invalid Zarr v3 zstd frame"):
        zarr2._decode_v3(({"name": "zstd"},), zstd_ok + b"\x00", size)
    with pytest.raises(zarr2.ZarrError, match="invalid Zarr v3 zstd payload"):
        zarr2._decode_v3(({"name": "zstd"},), zstd_ok, size + 4)

    # blosc valid, invalid frame, wrong extent
    blosc_codec = numcodecs.get_codec({"id": "blosc"})
    blosc_ok = bytes(blosc_codec.encode(raw))
    assert bytes(zarr2._decode_v3(({"name": "blosc"},), blosc_ok, size)) == raw
    with pytest.raises(zarr2.ZarrError, match="invalid Zarr v3 blosc frame"):
        zarr2._decode_v3(({"name": "blosc"},), b"short", size)
    with pytest.raises(zarr2.ZarrError, match="wrong Zarr v3 blosc chunk extent"):
        zarr2._decode_v3(({"name": "blosc"},), blosc_ok, size + 4)

    # unsupported codec in _decode_v3
    with pytest.raises(zarr2.ZarrError, match="unsupported Zarr v3 codec"):
        zarr2._decode_v3(({"name": "unknown"},), raw, size)


def test_zarr2_sharded_region_version_read_region_and_plane_edges(tmp_path):
    # Sharded v3 array with crc32c index: exercise region_version deduplication and _read_sharded_chunk errors
    root = tmp_path / "sharded"
    lvl = root / "0"
    (lvl / "c/0").mkdir(parents=True)
    meta_dict = _v3_meta(
        shape=[4, 4],
        chunk_grid={"name": "regular", "configuration": {"chunk_shape": [4, 4]}},
        data_type="uint8",
        codecs=[
            {
                "name": "sharding_indexed",
                "configuration": {
                    "chunk_shape": [2, 2],
                    "index_location": "end",
                    "index_codecs": [{"name": "bytes", "configuration": {"endian": "little"}}, {"name": "crc32c"}],
                    "codecs": [{"name": "bytes"}],
                },
            }
        ],
    )
    (lvl / "zarr.json").write_text(json.dumps(meta_dict))
    meta = zarr2.read_meta(lvl)
    assert meta.shard_shape == (4, 4) and meta.shard_index_crc32c is True

    # Build a valid shard with chunk (0,0) present and others sentinel
    chunk_data = bytes([1, 2, 3, 4])
    sentinel = (1 << 64) - 1
    idx = bytearray()
    idx += (0).to_bytes(8, "little") + len(chunk_data).to_bytes(8, "little")
    for _ in range(3):
        idx += sentinel.to_bytes(8, "little") + sentinel.to_bytes(8, "little")
    crc = zarr2._crc32c(bytes(idx)).to_bytes(4, "little")
    shard_file = lvl / "c/0/0"
    shard_file.write_bytes(chunk_data + bytes(idx) + crc)

    # region_version deduplicates 4 inner chunks in 1 shard into 1 entry
    v1 = zarr2.region_version(lvl, meta, (0, 0), (4, 4))
    assert len(v1) == 1 and v1[0] is not None

    # Corrupt shard crc32c
    shard_file.write_bytes(chunk_data + bytes(idx) + b"\x00\x00\x00\x00")
    with pytest.raises(zarr2.ZarrError, match="shard index crc32c mismatch"):
        zarr2._read_sharded_chunk(lvl, meta, (0, 0))

    # Out-of-bounds entry offset/nbytes
    bad_idx = bytearray((999).to_bytes(8, "little") + (50).to_bytes(8, "little"))
    for _ in range(3):
        bad_idx += sentinel.to_bytes(8, "little") + sentinel.to_bytes(8, "little")
    shard_file.write_bytes(chunk_data + bytes(bad_idx) + zarr2._crc32c(bytes(bad_idx)).to_bytes(4, "little"))
    with pytest.raises(zarr2.ZarrError, match="invalid Zarr shard entry bounds"):
        zarr2._read_sharded_chunk(lvl, meta, (0, 0))

    # Too-small shard file
    shard_file.write_bytes(b"tiny")
    with pytest.raises(zarr2.ZarrError, match="invalid Zarr shard"):
        zarr2._read_sharded_chunk(lvl, meta, (0, 0))

    # Symlink shard rejected in both _read_sharded_chunk and region_version
    shard_file.unlink()
    other = tmp_path / "other.bin"
    other.write_bytes(b"x")
    shard_file.symlink_to(other)
    with pytest.raises(zarr2.ZarrError, match="invalid Zarr shard path"):
        zarr2._read_sharded_chunk(lvl, meta, (0, 0))
    with pytest.raises(zarr2.ZarrError, match="invalid Zarr chunk path"):
        zarr2.region_version(lvl, meta, (0, 0), (2, 2))

    # OSError (ENOTDIR) in _read_sharded_chunk and region_version when parent component is a regular file
    shard_file.unlink()
    (lvl / "c/0").rmdir()
    (lvl / "c/0").write_bytes(b"not-a-dir")
    with pytest.raises(zarr2.ZarrError, match="invalid Zarr shard path"):
        zarr2._read_sharded_chunk(lvl, meta, (0, 0))
    with pytest.raises(zarr2.ZarrError, match="invalid Zarr chunk path"):
        zarr2.region_version(lvl, meta, (0, 0), (2, 2))

    # read_region error branches
    # 1. rank mismatch
    v2_root = tmp_path / "v2"
    v2_lvl = v2_root / "0"
    v2_lvl.mkdir(parents=True)
    (v2_lvl / ".zarray").write_text(
        json.dumps(
            {
                "zarr_format": 2,
                "shape": [4, 4],
                "chunks": [2, 2],
                "dtype": "<i8",
                "compressor": None,
                "filters": None,
                "order": "C",
            }
        )
    )
    with pytest.raises(zarr2.ZarrError, match="region rank differs"):
        zarr2.read_region(v2_root, (0, 0, 0), (1, 1, 1))

    # 2. int64 precision loss in binary64
    arr = np.array([[2**53 + 1, 0], [0, 0]], dtype="<i8")
    (v2_lvl / "0.0").write_bytes(arr.tobytes())
    with pytest.raises(zarr2.ZarrError, match="loses precision in binary64"):
        zarr2.read_region(v2_root, (0, 0), (2, 2))

    # 3. chunk path is a directory -> invalid Zarr chunk
    (v2_lvl / "0.0").unlink()
    (v2_lvl / "0.0").mkdir()
    with pytest.raises(zarr2.ZarrError, match="invalid Zarr chunk"):
        zarr2.read_region(v2_root, (0, 0), (2, 2))

    # 4. chunk path is a symlink -> invalid Zarr chunk path
    (v2_lvl / "0.0").rmdir()
    (v2_lvl / "0.0").symlink_to(other)
    with pytest.raises(zarr2.ZarrError, match="invalid Zarr chunk path"):
        zarr2.read_region(v2_root, (0, 0), (2, 2))

    # 5. chunk > 256 MiB
    big_root = tmp_path / "bigchunk"
    (big_root / "0").mkdir(parents=True)
    (big_root / "0/.zarray").write_text(
        json.dumps(
            {
                "zarr_format": 2,
                "shape": [1000, 1000, 1000],
                "chunks": [1000, 1000, 1000],
                "dtype": "<f4",
                "compressor": None,
                "filters": None,
                "order": "C",
            }
        )
    )
    with pytest.raises(zarr2.ZarrError, match="exceeds 256 MiB"):
        zarr2.read_region(big_root, (0, 0, 0), (1, 1, 1))

    # 6. v3 gzip chunk raising non-ZarrError (zlib.error) wrapped in ZarrError
    v3_gz = tmp_path / "v3gz"
    (v3_gz / "0/c/0").mkdir(parents=True)
    (v3_gz / "0/zarr.json").write_text(json.dumps(_v3_meta(codecs=[{"name": "bytes"}, {"name": "gzip"}])))
    (v3_gz / "0/c/0/0").write_bytes(b"not-valid-gzip-at-all")
    with pytest.raises(zarr2.ZarrError, match="invalid encoded Zarr v3 chunk"):
        zarr2.read_region(v3_gz, (0, 0), (2, 2))

    # plane_region errors and plane_to_png constant plane
    with pytest.raises(zarr2.ZarrError, match="plane must be xy, xz or yz"):
        zarr2.plane_region((4, 4, 4), "zz", 0, (0, 2, 0, 2))
    with pytest.raises(zarr2.ZarrError, match="3D ZYX array"):
        zarr2.plane_region((4, 4), "xy", 0, (0, 2, 0, 2))

    png_bytes, info = zarr2.plane_to_png(np.full((4, 4), 5.0), np.ones((4, 4), dtype=bool))
    assert png_bytes.startswith(b"\x89PNG")
    assert info == {"vmin": 5.0, "vmax": 5.0, "missing": False}
