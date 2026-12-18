"""Check the import roots and installed science payload against the candidate."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import runpy
import subprocess
import tempfile
import tomllib
from importlib import metadata
from importlib.machinery import PathFinder
from pathlib import Path

PROJECTS = ("components/core", "python/sprezzatura")


def payload(root: Path, project: str, scratch: Path) -> dict[str, Path]:
    files = (
        subprocess.check_output(["git", "-C", root, "ls-files", "-z", "--", project])
        .decode()
        .split("\0")
    )
    result = {}
    if project == "components/core":
        sources = Path(__file__).resolve().parents[1] / "repo/sources.py"
        runpy.run_path(str(sources))["export_core_reference"](scratch, root)
        result.update({p.name: p for p in (scratch / "src").glob("*.py")})
        for path in (scratch / "lean-verification").rglob("*.py"):
            rel = path.relative_to(scratch / "lean-verification")
            result[f"winding_field_verification/{rel}"] = path
    for item in files:
        if not item:
            continue
        path = Path(item).relative_to(project)
        if path.parts[0] == "src":
            result[path.relative_to("src").as_posix()] = root / item
        elif path.parts[0] == "lean-verification" and (
            path.suffix in (".lean", ".py")
            or path.name in ("lean-toolchain", "lake-manifest.json")
        ):
            result[
                "winding_field_verification/"
                + path.relative_to("lean-verification").as_posix()
            ] = root / item
    if not result:
        raise ValueError(f"empty source manifest for {project}")
    return result


def check(project: dict, expected: dict[str, Path]) -> dict:
    # An installation can change a directory within one filesystem clock tick.
    PathFinder.invalidate_caches()
    name = project["name"]
    dist = metadata.distribution(name)
    if dist.version != project["version"]:
        raise ValueError(f"{name}: version mismatch")
    installed = {str(item) for item in dist.files or [] if item.suffix == ".py"}
    if installed != {f for f in expected if f.endswith(".py")}:
        raise ValueError(f"{name}: Python module inventory mismatch")
    digest = hashlib.sha256()
    for rel, src in sorted(expected.items()):
        target = Path(dist.locate_file(rel))
        source_hash = hashlib.sha256(src.read_bytes()).digest()
        if (
            target.is_symlink()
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


def main(root: Path):
    checks = []
    for project in PROJECTS:
        manifest = tomllib.loads((root / project / "pyproject.toml").read_text())
        with tempfile.TemporaryDirectory() as tmp:
            checks.append(check(manifest["project"], payload(root, project, Path(tmp))))
    print(json.dumps({"status": "PASS", "components": checks}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    main(parser.parse_args().root.resolve(strict=True))
