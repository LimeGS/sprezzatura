"""Build SDK and Studio distributions, optionally with the archived reference."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import runpy
import subprocess
import sys
import tarfile
import tempfile
import zipfile
from email.parser import BytesParser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SOURCES = json.loads((ROOT / "provenance/active.lock.json").read_text())["sources"]
ACTIVE = json.loads((ROOT / "provenance/import.json").read_text())["active_trees"]
ACTIVE["studio"] = json.loads((ROOT / "provenance/studio.json").read_text())["tree"]
SDK = "python/sprezzatura"
SOURCES["sdk"] = {
    "prefix": SDK,
    "version": "0.0.1.dev0",
    "repository": "LimeGS/sprezzatura",
}


def build(name, dest):
    src = SOURCES[name]
    prefix = src["prefix"]

    def git(*args):
        return subprocess.check_output(["git", "-C", ROOT, *args])

    revision = "HEAD"
    if name == "core":
        sources = runpy.run_path(str(ROOT / "tools/repo/sources.py"))
        tree = sources["core_tree"]()
        revision = sources["CORE_ARCHIVE"]
    else:
        tree = git("rev-parse", "HEAD:" + prefix).decode().strip()
    if (name != "sdk" and tree != ACTIVE[name]) or git(
        "status", "--porcelain", "--", prefix
    ):
        raise ValueError(f"unreviewed tree {name}")
    with tempfile.TemporaryDirectory() as td:
        project = Path(td)
        with subprocess.Popen(
            ["git", "-C", ROOT, "archive", tree], stdout=subprocess.PIPE
        ) as proc:
            with tarfile.open(fileobj=proc.stdout, mode="r|") as archive:
                archive.extractall(project, filter="data")
            if proc.wait():
                raise RuntimeError("archive failed")
        env = dict(
            os.environ,
            SOURCE_DATE_EPOCH=git("log", "-1", "--format=%ct", revision, "--", prefix)
            .decode()
            .strip(),
        )
        out = dest / name
        out.mkdir()
        cmd = [sys.executable, "-m", "build", "--no-isolation", "--outdir", str(out)]
        subprocess.run(cmd, cwd=project, check=True, env=env, stdout=sys.stderr)
        (wheel,) = out.glob("*.whl")
        (sdist,) = out.glob("*.tar.gz")
        with zipfile.ZipFile(wheel) as z:
            (meta,) = [n for n in z.namelist() if n.endswith(".dist-info/METADATA")]
            package = BytesParser().parsebytes(z.read(meta))
            if (
                package["Version"] != src["version"]
                or package["Name"] != src["repository"].split("/")[1]
            ):
                raise ValueError(f"package mismatch {name}")
            for dep in package.get_all("Requires-Dist", []):
                if re.match(
                    r"\s*winding[-_.]+field(?:[-_.]+cli)?(?![\w.-])", dep, re.IGNORECASE
                ):
                    raise ValueError("retired Core or CLI dependency in distribution")
            if name == "core" and not any(
                n.endswith("/WindingPilot/Energy.lean") for n in z.namelist()
            ):
                raise ValueError("missing Lean resources")
        return {
            "source_tree": tree,
            "artifacts": {
                f.name: {
                    "sha256": hashlib.sha256(f.read_bytes()).hexdigest(),
                    "bytes": f.stat().st_size,
                }
                for f in (wheel, sdist)
            },
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new build directory")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--component", choices=["core", "studio", "sdk"])
    selection.add_argument(
        "--with-reference",
        action="store_true",
        help="include the pinned Core wheel and sdist for comparison",
    )
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    names = ["sdk", "studio"]
    if args.with_reference:
        names.insert(0, "core")
    result = {n: build(n, out) for n in ([args.component] if args.component else names)}
    receipt = json.dumps(result, indent=2) + "\n"
    (out / "packages.json").write_text(receipt)
    if not args.component:
        subprocess.run(
            [
                "bash",
                str(ROOT / "tools/packaging/package-cpp.sh"),
                "--output",
                str(out / "native"),
            ],
            check=True,
        )
        subprocess.run(
            [
                sys.executable,
                str(ROOT / "tools/qualification/release_inputs.py"),
                str(out),
            ],
            check=True,
            stdout=sys.stderr,
        )
    print(receipt, end="")


if __name__ == "__main__":
    main()
