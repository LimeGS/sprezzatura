"""Probe Python distribution metadata and import resolution without importing products."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import sys
from importlib import metadata
from importlib.machinery import PathFinder
from pathlib import Path


def check(project: dict, expected: dict[str, Path]) -> dict:
    # An installation can change a directory within one filesystem clock tick.
    PathFinder.invalidate_caches()
    name = project["name"]
    dist = metadata.distribution(name)
    if dist.version != project["version"]:
        raise ValueError(f"{name}: version mismatch")
    installed = sorted(str(item) for item in dist.files or [] if item.suffix == ".py")
    if not expected or installed != sorted(f for f in expected if f.endswith(".py")):
        raise ValueError(f"{name}: Python module inventory mismatch")
    digest = hashlib.sha256()
    for rel, src in sorted(expected.items()):
        target = Path(dist.locate_file(rel))
        source_hash = hashlib.sha256(src.read_bytes()).digest()
        if (
            target.is_symlink()
            or not target.resolve().is_relative_to(Path(dist.locate_file("")).resolve())
            or not target.is_file()
            or hashlib.sha256(target.read_bytes()).digest() != source_hash
        ):
            raise ValueError(f"{name}: payload mismatch for {rel}")
        if rel.endswith(".py"):
            parts = Path(rel).with_suffix("").parts
            if parts[-1] == "__init__":
                parts = parts[:-1]
            # Resolve one level at a time, without executing package code.
            module = ".".join(parts)
            spec = importlib.util.find_spec(parts[0])
            for i in range(1, len(parts)):
                if spec is None or not spec.submodule_search_locations:
                    raise ValueError(f"{name}: shadowed parent of {module}")
                # Use the local name with an explicit parent search path. A
                # dotted namespace spec requires an imported parent in sys.modules.
                spec = PathFinder.find_spec(parts[i], spec.submodule_search_locations)
            if (
                spec is None
                or not spec.origin
                or Path(spec.origin).resolve() != target.resolve()
            ):
                raise ValueError(f"{name}: shadowed module {module}")
        digest.update(rel.encode() + b"\0" + source_hash)
    return {
        "name": name,
        "version": dist.version,
        "files": len(expected),
        "payload_sha256": digest.hexdigest(),
    }


def installed_bytes(dist: metadata.Distribution, prefix: Path) -> int:
    """Count the installed RECORD, including launchers but excluding bootstrap files."""
    files = dist.files
    if not files:
        raise ValueError("missing installed file inventory")
    paths = set()
    for item in files:
        path = Path(dist.locate_file(item))
        resolved = path.resolve(strict=True)
        if (
            path.is_symlink()
            or not resolved.is_relative_to(prefix)
            or not resolved.is_file()
            or resolved in paths
        ):
            raise ValueError(f"unexpected installed path {item}")
        paths.add(resolved)
    return sum(path.stat().st_size for path in paths)


def probe(project: dict, expected: dict[str, Path], version: str) -> dict:
    """An isolated wheel must be the only distribution in its own fresh prefix."""
    prefix = Path(sys.prefix)
    if prefix != Path.cwd() / "env" or sys.prefix == sys.base_prefix:
        raise ValueError("expected a fresh virtual environment")
    (dist,) = metadata.distributions()
    if dist.name != project["name"] or not Path(
        dist.locate_file("")
    ).resolve().is_relative_to(prefix):
        raise ValueError("unexpected installed distribution")
    if version != project["version"]:
        raise ValueError("startup metadata version mismatch")
    scripts = [ep for ep in dist.entry_points if ep.group == "console_scripts"]
    if sorted((ep.name, ep.value) for ep in scripts) != sorted(
        project.get("scripts", {}).items()
    ):
        raise ValueError(f"{dist.name}: console script mismatch")
    for ep in scripts:
        executable = prefix / "bin" / ep.name
        if (
            executable.is_symlink()
            or not executable.is_file()
            or not os.access(executable, os.X_OK)
        ):
            raise ValueError(f"missing launcher {ep.name}")
    return {
        **check(project, expected),
        "scripts": sorted(ep.name for ep in scripts),
        "installed_bytes": installed_bytes(dist, prefix),
        "dependencies": {
            "mode": "no-deps",
            "declared_requires_dist": sorted(dist.requires or []),
            "installed_direct": [],
            "installed_transitive": [],
        },
    }


def manifest(path: Path) -> dict:
    """Read the setuptools package and data mappings from the candidate project."""
    import tomllib

    with path.open("rb") as stream:
        config = tomllib.load(stream)
    project = config["project"]
    settings = config["tool"]["setuptools"]
    return {
        "name": project["name"],
        "version": project["version"],
        "scripts": project.get("scripts", {}),
        "directories": settings.get("package-dir", {}),
        "data": {
            f"{dest}/{Path(src).name}": src
            for dest, paths in settings.get("data-files", {}).items()
            for src in paths
        },
    }


def installed(isolated_version: str | None = None) -> dict:
    project, files = json.load(sys.stdin)
    expected = {rel: Path(src) for rel, src in files.items()}
    if isolated_version is not None:
        return probe(project, expected, isolated_version)
    return check(project, expected)


if __name__ == "__main__":
    if sys.argv[1:] == ["--host"]:
        import platform

        result = {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "pip": metadata.version("pip"),
        }
    elif sys.argv[1:] == ["--installed"]:
        result = installed()
    elif sys.argv[1:2] == ["--manifest"]:
        result = manifest(Path(sys.argv[2]))
    else:
        raise SystemExit("expected --manifest PYPROJECT, --installed or --host")
    print(json.dumps(result))
