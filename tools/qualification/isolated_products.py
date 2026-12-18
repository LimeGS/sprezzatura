"""Install and verify each local product wheel in its own empty environment."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import runpy
import subprocess
import sys
import tempfile
import time
import tomllib
import venv
import zipfile
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
IDENTITY = ROOT / "tools/qualification/installed_identity.py"


def git(*args: str) -> str:
    return subprocess.check_output(["git", "-C", ROOT, *args]).decode().strip()


def inventory(name: str, prefix: str, config: dict, scratch: Path) -> dict[str, Path]:
    """Cover tracked package resources as well as the science module inventory."""
    base = ROOT / prefix
    if name != "studio":
        files = runpy.run_path(str(IDENTITY))["payload"](ROOT, prefix, scratch)
        if name == "core":
            for item in git(
                "ls-files", "-z", "--", prefix + "/lean-verification"
            ).split("\0"):
                if item.endswith(".md"):
                    rel = Path(item).relative_to(Path(prefix) / "lean-verification")
                    files[f"winding_field_verification/{rel}"] = ROOT / item
        return files

    files = {}
    for package, directory in config["package-dir"].items():
        folder = base / directory
        for item in git("ls-files", "-z", "--", f"{prefix}/{directory}").split("\0"):
            if item:
                path = ROOT / item
                files[f"{package}/{path.relative_to(folder)}"] = path
    if not files:
        raise ValueError("empty Studio package inventory")
    return files


# Sample at the first metadata lookup, before loading the verifier or walking
# installed files. The monotonic clock has a common origin across processes.
PROBE = """
import resource, sys, time
from importlib import metadata
version = metadata.version(sys.argv[2])
ready = time.monotonic_ns()
rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
import runpy
runpy.run_path(sys.argv[1])["probe"](version, ready, rss)
"""


def installed_bytes(dist: metadata.Distribution, prefix: Path) -> int:
    """Count files in the installed RECORD, including generated launchers."""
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


def probe(version: str, ready: int, rss: int) -> None:
    """Run via the new interpreter, without executing any product module."""
    project, files = json.load(sys.stdin)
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
    scripts = {
        ep.name: ep.value for ep in dist.entry_points if ep.group == "console_scripts"
    }
    if scripts != project.get("scripts", {}):
        raise ValueError(f"{dist.name}: console script mismatch")
    for script in scripts:
        executable = prefix / "bin" / script
        if not executable.is_file() or not os.access(executable, os.X_OK):
            raise ValueError(f"missing launcher {script}")
    check = runpy.run_path(str(IDENTITY))["check"]
    result = check(project, {rel: Path(src) for rel, src in files.items()})
    # The singleton distribution check above excludes all third-party installs.
    print(
        json.dumps(
            {
                **result,
                "scripts": sorted(scripts),
                "metadata_ready_ns": ready,
                "metadata_peak_rss_bytes": rss
                if sys.platform == "darwin"
                else rss * 1024,
                "installed_bytes": installed_bytes(dist, prefix),
                "dependencies": {
                    "mode": "no-deps",
                    "declared_requires_dist": sorted(dist.requires or []),
                    "installed_direct": [],
                    "installed_transitive": [],
                },
            }
        )
    )


def verify(
    folder: Path, name: str, source: dict, tree: str, record: dict, scratch: Path
) -> dict:
    prefix = source["prefix"]
    actual_tree = (
        runpy.run_path(str(ROOT / "tools/repo/sources.py"))["core_tree"]()
        if name == "core"
        else git("rev-parse", "HEAD:" + prefix)
    )
    if (
        record["source_tree"] != tree
        or actual_tree != tree
        or git("status", "--porcelain", "--", prefix)
    ):
        raise ValueError(f"{name}: unreviewed source tree")
    (wheel,) = (folder / name).glob("*.whl")
    digest = hashlib.sha256(wheel.read_bytes()).hexdigest()
    if record["artifacts"][wheel.name] != {
        "sha256": digest,
        "bytes": wheel.stat().st_size,
    }:
        raise ValueError(f"{name}: wheel receipt mismatch")

    base = ROOT / prefix
    manifest = tomllib.loads((base / "pyproject.toml").read_text())
    project, config = manifest["project"], manifest["tool"]["setuptools"]
    if (
        project["name"] != source["repository"].split("/")[-1]
        or project["version"] != source["version"]
    ):
        raise ValueError(f"{name}: source metadata mismatch")
    files = inventory(name, prefix, config, scratch)
    data = {
        f"{dest}/{Path(src).name}": base / src
        for dest, paths in config.get("data-files", {}).items()
        for src in paths
    }
    # Reject additional installable paths (including .pth) before starting Python.
    stem = project["name"].replace("-", "_") + "-" + project["version"]
    expected = set(files) | {f"{stem}.data/data/{rel}" for rel in data}
    with zipfile.ZipFile(wheel) as archive:
        paths = archive.namelist()
        actual = {p for p in paths if not p.startswith(f"{stem}.dist-info/")}
        if (
            actual != expected
            or len(set(paths)) != len(paths)
            or any(".." in Path(p).parts for p in paths)
        ):
            raise ValueError(f"{name}: wheel inventory mismatch {actual ^ expected}")

    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp).resolve()
        if work.is_relative_to(ROOT):
            raise ValueError("select a temporary directory outside the checkout")
        target = work / "env"
        venv.EnvBuilder(with_pip=False, symlinks=True).create(target)
        python = target / "bin/python"
        env = {"PATH": os.defpath, "HOME": tmp, "PIP_CONFIG_FILE": os.devnull}
        if "LD_LIBRARY_PATH" in os.environ:
            env["LD_LIBRARY_PATH"] = os.environ["LD_LIBRARY_PATH"]
        started = time.monotonic()
        subprocess.run(
            [
                sys.executable,
                "-I",
                "-m",
                "pip",
                "--isolated",
                "--python",
                python,
                "install",
                "--disable-pip-version-check",
                "--no-cache-dir",
                "--no-index",
                "--no-deps",
                "--no-compile",
                wheel,
            ],
            cwd=work,
            env=env,
            check=True,
            stdout=sys.stderr,
        )
        install_s = time.monotonic() - started
        for rel, src in data.items():
            path = target / rel
            if path.is_symlink() or path.read_bytes() != src.read_bytes():
                raise ValueError(f"{name}: data mismatch for {rel}")
        request = json.dumps([project, files], default=str)
        launch = time.monotonic_ns()
        result = subprocess.run(
            [
                python,
                "-I",
                "-B",
                "-c",
                PROBE,
                Path(__file__).resolve(),
                project["name"],
            ],
            cwd=work,
            env=env,
            check=True,
            input=request,
            text=True,
            stdout=subprocess.PIPE,
        )
        receipt = json.loads(result.stdout)
        metadata_startup_s = (receipt.pop("metadata_ready_ns") - launch) / 1e9
        return {
            **receipt,
            "wheel_bytes": wheel.stat().st_size,
            "install_s": install_s,
            "metadata_startup_s": metadata_startup_s,
            "source_tree": tree,
            "wheel_sha256": digest,
            "data_files": len(data),
        }


def main(folder: Path, *, with_reference: bool = False) -> None:
    sources = json.loads((ROOT / "provenance/active.lock.json").read_bytes())["sources"]
    sources["sdk"] = {
        "prefix": "python/sprezzatura",
        "version": "0.0.1.dev0",
        "repository": "LimeGS/sprezzatura",
    }
    active = json.loads((ROOT / "provenance/import.json").read_bytes())["active_trees"]
    active["studio"] = json.loads((ROOT / "provenance/studio.json").read_bytes())[
        "tree"
    ]
    active["sdk"] = git("rev-parse", "HEAD:" + sources["sdk"]["prefix"])
    index = json.loads((folder / "packages.json").read_text())
    names = ("core", "sdk", "studio") if with_reference else ("sdk", "studio")
    if set(index) != set(names):
        raise ValueError("unexpected distribution set; check --with-reference")
    with tempfile.TemporaryDirectory() as tmp:
        checks = [
            verify(
                folder,
                name,
                sources[name],
                active[name],
                index[name],
                Path(tmp),
            )
            for name in names
        ]
    print(
        json.dumps(
            {
                "status": "PASS",
                "scope": "isolated-wheel-no-deps",
                "candidate": git("rev-parse", "HEAD"),
                "platform": platform.platform(),
                "python": platform.python_version(),
                "pip": metadata.version("pip"),
                "components": checks,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "packages", type=Path, help="complete output of make test-packages"
    )
    parser.add_argument("--with-reference", action="store_true")
    args = parser.parse_args()
    main(args.packages.resolve(strict=True), with_reference=args.with_reference)
