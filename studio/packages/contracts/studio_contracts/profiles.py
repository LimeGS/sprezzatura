"""Derive hashed service requirements from Studio's lock and stage only the role's source."""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
import sys
import sysconfig
import tomllib
from pathlib import Path

UV_VERSION = "0.13.13"
# Keep header/codec readers in the control plane until they have a separate protocol.
ROOTS = {
    "control": {
        "alembic",
        "fastapi",
        "httpx",
        "mcp",
        "numcodecs",
        "numpy",
        "pillow",
        "psycopg",
        "pydantic",
        "pydantic-settings",
        "pyjwt",
        "python-multipart",
        "sqlalchemy",
        "uvicorn",
    },
    "worker": {"httpx"},
    "preview": {"fastapi", "httpx", "numcodecs", "numpy", "pillow", "pydantic", "uvicorn"},
}
MODULES = {
    "control": ("studio_api", "studio_scheduler", "studio_adapters"),
    "worker": ("studio_worker",),
    "preview": ("studio_preview", "studio_science"),
}


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inputs(root: Path) -> str:
    paths = [
        root / name
        for name in (
            "pyproject.toml",
            "uv.lock",
            "deploy/Dockerfile",
            "deploy/engine-entrypoint.sh",
            "alembic.ini",
            "docker-compose.yml",
        )
    ]
    for directory in ("services", "packages", "migrations"):
        paths.extend((root / directory).rglob("*.py"))
    paths.append(root / "services/api/studio_api/public_scans.json")
    files = {path.relative_to(root).as_posix(): digest(path) for path in paths}
    return hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()


def export(root: Path, destination: Path) -> dict:
    """Keep uv responsible for resolving markers, transitives and hashes across Python versions."""
    if subprocess.check_output(["uv", "--version"], text=True).split()[1] != UV_VERSION:
        raise ValueError(f"Studio service export requires uv {UV_VERSION}")
    manifest = tomllib.loads((root / "pyproject.toml").read_text())["project"]
    direct = {re.match(r"[\w.-]+", req).group().lower() for req in manifest["dependencies"]}
    if direct != ROOTS["control"] | {"zarr", "sprezzatura"}:
        raise ValueError("Review Studio profiles after changing direct dependencies")
    hashes = {}
    for role, keep in ROOTS.items():
        options = [arg for name in sorted(direct - keep) for arg in ("--prune", name)]
        command = [
            "uv",
            "export",
            "--locked",
            "--offline",
            "--no-emit-project",
            "--no-dev",
            "--no-header",
            "--no-annotate",
        ]
        data = subprocess.check_output([*command, *options], cwd=root)
        path = destination / f"{role}.txt"
        path.write_bytes(data)
        hashes[role] = digest(path)
    return {"version": manifest["version"], "uv": UV_VERSION, "inputs": inputs(root), "requirements": hashes}


def check(root: Path, candidate: Path, role: str) -> None:
    lock = json.loads((candidate / "runtime.lock.json").read_bytes())
    if lock != json.loads((candidate / "cli-contract.snapshot.json").read_bytes()).get("runtime_identity"):
        raise ValueError("Studio deployment contract and runtime lock disagree")
    if lock["variant"] != "cuda" or lock["studio"]["inputs"] != inputs(root):
        raise ValueError("Studio deployment inputs changed since contract freeze")
    if lock["studio"]["requirements"][role] != digest(candidate / f"{role}.txt"):
        raise ValueError(f"Studio {role} requirements drift")


def install(root: Path, role: str, packages: Path, scripts: Path) -> None:
    """Copy reviewed source directly from the read-only build mount, including console entry points."""
    manifest = tomllib.loads((root / "pyproject.toml").read_text())
    mapping = manifest["tool"]["setuptools"]["package-dir"]
    contracts = Path(mapping["studio_contracts"])
    files = [contracts / f"{name}.py" for name in ("__init__", "digests", "freeze", "snapshot")]
    if role in ("worker", "preview"):
        files.append(contracts / "preview_identity.py")
    if role != "worker":
        files.extend((contracts / "coverage.py", contracts / "files.py", contracts / "zarr2.py"))
    if role == "control":
        files.append(contracts / "backup.py")
    if role == "preview":
        files.extend(Path(mapping["studio_adapters"]) / name for name in ("__init__.py", "zarr_field.py"))
    for rel in files:
        target = packages / rel.parent.name / rel.name
        target.parent.mkdir(exist_ok=True)
        shutil.copyfile(root / rel, target)
    for module in MODULES[role]:
        source = root / mapping[module]
        for path in source.rglob("*.py"):
            target = packages / module / path.relative_to(source)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, target)
    if role == "control":
        shutil.copyfile(root / mapping["studio_api"] / "public_scans.json", packages / "studio_api/public_scans.json")
    for name, entry in manifest["project"]["scripts"].items():
        module, function = entry.split(":")
        if module.split(".")[0] in MODULES[role]:
            path = scripts / name
            path.write_text(f"#!{scripts}/python -I\nfrom {module} import {function}\nraise SystemExit({function}())\n")
            path.chmod(0o755)


if __name__ == "__main__":
    action, profile = sys.argv[1:]
    source = Path(__file__).resolve().parents[3]
    if action == "export":
        Path("studio-build.json").write_text(json.dumps(export(source, Path("/app"))))
        raise SystemExit(0)
    if action == "deploy":
        manifest = json.loads(Path("studio-build.json").read_bytes())
        if manifest["inputs"] != inputs(source) or manifest["requirements"][profile] != digest(Path(profile + ".txt")):
            raise ValueError("Studio build inputs changed")
    else:
        check(source, Path("/app"), profile)
    if action in ("install", "deploy"):
        install(source, profile, Path(sysconfig.get_path("purelib")), Path(sysconfig.get_path("scripts")))
    elif action != "check":
        raise SystemExit("unknown service installation action")
