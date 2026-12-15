"""Build local core, CLI and Studio distributions from clean tracked trees."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tarfile
import tempfile
import tomllib
import zipfile
from email.parser import BytesParser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SOURCES = json.loads((ROOT / "provenance/active.lock.json").read_text())["sources"]
ACTIVE = json.loads((ROOT / "provenance/import.json").read_text())["active_trees"]
CLI_NOTEBOOK = "notebooks/scroll_winding_surface_to_spiral.ipynb"
CLI_CUDA = "winding_field/flattening/slim_cuda.cu"


def prepare_cli(project):
    path = project / "pyproject.toml"
    text = path.read_text()
    old = f"winding-field @ git+https://github.com/LimeGS/winding-field@{SOURCES['cli_core']['commit']}"
    pin = f"winding-field=={SOURCES['core']['version']}"
    if (
        text.count(old) != 1
        or old not in tomllib.loads(text)["project"]["dependencies"]
    ):
        raise ValueError("unrecognized CLI dependency")
    path.write_text(text.replace(old, pin))
    manifest = project / "MANIFEST.in"
    for line in manifest.read_text().splitlines():
        tokens = line.partition("#")[0].split()
        if tokens[:1] == ["include"] and CLI_NOTEBOOK in tokens[1:]:
            return
    with manifest.open("a") as f:
        f.write(f"\ninclude {CLI_NOTEBOOK}\n")


def check_cli_payload(
    wheel: zipfile.ZipFile, sdist: tarfile.TarFile, cuda: bytes
) -> None:
    """Keep historical provenance and Python adapters, but no native Flatboi runtime."""
    source_path = f"{Path(sdist.name).name.removesuffix('.tar.gz')}/src/{CLI_CUDA}"
    for kind, names, resource in (
        ("wheel", wheel.namelist(), CLI_CUDA),
        ("sdist", sdist.getnames(), source_path),
    ):
        for name in names:
            filename = Path(name).name.casefold()
            if filename.removesuffix(".exe") in {
                "flatboi",
                "apprun",
                "appimage",
            } or filename.endswith(".appimage"):
                raise ValueError(f"forbidden CLI {kind} executable: {name}")
        if names.count(resource) != 1:
            raise ValueError(f"expected one CUDA SLIM source in CLI {kind}")
    if not cuda or wheel.read(CLI_CUDA) != cuda:
        raise ValueError("CUDA SLIM source mismatch in CLI wheel")
    member = sdist.getmember(source_path)
    if not member.isfile() or sdist.extractfile(member).read() != cuda:
        raise ValueError("CUDA SLIM source mismatch in CLI sdist")


def build(name, dest):
    src = SOURCES[name]
    prefix = src["prefix"]

    def git(*args):
        return subprocess.check_output(["git", "-C", ROOT, *args])

    if git("rev-parse", "HEAD:" + prefix).decode().strip() != ACTIVE[name] or git(
        "status", "--porcelain", "--", prefix
    ):
        raise ValueError(f"unreviewed tree {name}")
    with tempfile.TemporaryDirectory() as td:
        project = Path(td)
        with subprocess.Popen(
            ["git", "-C", ROOT, "archive", "HEAD:" + prefix], stdout=subprocess.PIPE
        ) as proc:
            with tarfile.open(fileobj=proc.stdout, mode="r|") as archive:
                archive.extractall(project, filter="data")
            if proc.wait():
                raise RuntimeError("archive failed")
        if name == "cli":
            prepare_cli(project)
        env = dict(
            os.environ,
            SOURCE_DATE_EPOCH=git("log", "-1", "--format=%ct", "--", prefix)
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
            if name == "cli":
                deps = package.get_all("Requires-Dist")
                if "winding-field==" + SOURCES["core"]["version"] not in deps or any(
                    "github.com/LimeGS/winding-field@" in d for d in deps
                ):
                    raise ValueError("CLI must resolve local core")
                with tarfile.open(sdist) as tar:
                    check_cli_payload(
                        z, tar, (ROOT / prefix / "src" / CLI_CUDA).read_bytes()
                    )
                    if not any(n.endswith("/" + CLI_NOTEBOOK) for n in tar.getnames()):
                        raise ValueError("missing CLI notebook")
                if (
                    hashlib.sha256(z.read("winding_field/surface_render.py")).digest()
                    != hashlib.sha256(
                        (
                            ROOT / prefix / "src/winding_field/surface_render.py"
                        ).read_bytes()
                    ).digest()
                ):
                    raise ValueError("pinned surface renderer changed")
            if name == "core" and not any(
                n.endswith("/WindingPilot/Energy.lean") for n in z.namelist()
            ):
                raise ValueError("missing Lean resources")
        return {
            "source_tree": ACTIVE[name],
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
    parser.add_argument("--component", choices=["core", "cli", "studio"])
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    result = {
        n: build(n, out)
        for n in ([args.component] if args.component else ["core", "cli", "studio"])
    }
    receipt = json.dumps(result, indent=2) + "\n"
    (out / "packages.json").write_text(receipt)
    if not args.component:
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
