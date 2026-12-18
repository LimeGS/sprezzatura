"""Build and verify a network-isolated Studio C++ worker from tracked files."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
import runpy
import subprocess
import sys
import tarfile
import tempfile
import tomllib
import zipfile
from email.parser import BytesParser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def git(*args):
    return subprocess.check_output(["git", "-C", ROOT, *args])


def verify_payload(name, tree, files):
    """Reconcile packaged source and native assets with tracked Git bytes."""
    paths = ["src"]
    if name == "core":
        paths.append("lean-verification")
    archive = git("archive", tree, *paths)
    with tarfile.open(fileobj=io.BytesIO(archive)) as stream:
        tracked = {}
        for member in stream:
            if not member.isfile():
                continue
            package = member.name.replace(
                "lean-verification/", "winding_field_verification/", 1
            )
            tracked[package.removeprefix("src/")] = hashlib.sha256(
                stream.extractfile(member).read()
            ).hexdigest()
    for path, digest in files.items():
        if path.split("/")[0].endswith((".dist-info", ".data")):
            continue
        if tracked.get(path) != digest:
            raise ValueError(f"{name} wheel differs from tracked file: {path}")
    for path in tracked:
        if not path.startswith("winding_field_verification/") and path not in files:
            raise ValueError(f"missing {name} source: {path}")


def wheel_record(packages, context, index, name, tree, version, *, folder=None):
    """Copy one hash-bound wheel and record its immutable installation payload."""
    record = index[name]
    if record["source_tree"] != tree:
        raise ValueError(f"stale {name} source tree")
    (wheel,) = (folder if folder is not None else packages / name).glob("*.whl")
    distribution = {
        "core": "winding-field",
        "sdk": "sprezzatura",
    }[name]
    prefix = distribution.replace("-", "_") + "-" + version
    if wheel.name != prefix + "-py3-none-any.whl":
        raise ValueError(f"unexpected {name} wheel name")
    payload = wheel.read_bytes()
    digest = hashlib.sha256(payload).hexdigest()
    if record["artifacts"][wheel.name]["sha256"] != digest:
        raise ValueError(f"{name} wheel hash mismatch")
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        meta = BytesParser().parsebytes(archive.read(prefix + ".dist-info/METADATA"))
        if meta["Name"] != distribution or meta["Version"] != version:
            raise ValueError(f"invalid {name} metadata")
        files = {}
        for member in archive.namelist():
            if member.endswith("/") or member == prefix + ".dist-info/RECORD":
                continue
            if member in files or member.startswith("/") or ".." in Path(member).parts:
                raise ValueError(f"invalid wheel member: {member}")
            files[member] = hashlib.sha256(archive.read(member)).hexdigest()
    verify_payload(name, tree, files)
    context[name] = {
        "distribution": distribution,
        "version": version,
        "source_tree": tree,
        "wheel": wheel.name,
        "sha256": digest,
        "files": files,
    }
    return payload


def stage(packages: Path, dest: Path, variant: str):
    if variant != "cpu":
        raise ValueError("the Studio worker image currently supports CPU only")
    revision = git("rev-parse", "HEAD").decode().strip()
    index = json.loads((packages / "packages.json").read_bytes())
    context = {"revision": revision, "variant": variant}
    candidate = dest / "candidate"
    candidate.mkdir()
    requirements = []
    if "cli" in index:
        raise ValueError("retired CLI in package index")
    if "sdk" not in index:
        raise ValueError("incomplete science package index")
    for name in ("core", "sdk") if "core" in index else ("sdk",):
        if name == "core":
            sources = json.loads(
                git("show", f"{revision}:provenance/active.lock.json")
            )["sources"]
            active = json.loads(git("show", f"{revision}:provenance/import.json"))[
                "active_trees"
            ]
            tree = runpy.run_path(str(ROOT / "tools/repo/sources.py"))["core_tree"](
                ROOT, revision
            )
            if tree != active[name]:
                raise ValueError(f"unreviewed {name} tree")
        else:
            tree = git("rev-parse", f"{revision}:python/sprezzatura").decode().strip()
        project = tomllib.loads(git("show", tree + ":pyproject.toml").decode())[
            "project"
        ]
        if name == "core" and project["version"] != sources[name]["version"]:
            raise ValueError(f"{name} version differs from active lock")
        payload = wheel_record(packages, context, index, name, tree, project["version"])
        wheel = context[name]["wheel"]
        if name == "sdk":
            folder = candidate / name
            folder.mkdir()
            (folder / wheel).write_bytes(payload)
        requirements.append(
            f"./{name}/{wheel} --hash=sha256:{context[name]['sha256']}\n"
        )
    if "core" in index:
        if (packages / "reference.txt").read_text() != "".join(requirements):
            raise ValueError("unexpected reference wheel pins")
        del context["core"]
    elif (packages / "reference.txt").exists() or (packages / "core").exists():
        raise ValueError("unindexed reference artifacts")
    pins = requirements[-1]
    if (packages / "science.txt").read_text() != pins:
        raise ValueError("unexpected science wheel pins")
    (candidate / "science.txt").write_text(pins)
    # Stage a self-contained build context. Neither a working checkout nor the
    # Core reference wheel is sent to BuildKit.
    parts = ("CMakeLists.txt", "apps/native", "engine", "studio/deploy/Dockerfile")
    context["native_sources"] = {
        name: git("rev-parse", f"{revision}:{name}").decode().strip() for name in parts
    }
    with tarfile.open(fileobj=io.BytesIO(git("archive", revision, *parts))) as stream:
        stream.extractall(dest / "src", filter="data")
    # Keep SDK verification outside the wheel and the C++ worker build context.
    context["verifiers"] = {}
    for source in (
        "deploy/native/verify_native.sh",
        "python/sprezzatura/verify_runtime.py",
    ):
        data = git("show", f"{revision}:{source}")
        name = Path(source).name
        (candidate / name).write_bytes(data)
        context["verifiers"][name] = hashlib.sha256(data).hexdigest()
    (candidate / "science.json").write_text(json.dumps(context, sort_keys=True) + "\n")
    return context


def build(dest, variant, context):
    checker = (dest / "candidate/verify_native.sh").read_bytes()
    if hashlib.sha256(checker).hexdigest() != context["verifiers"]["verify_native.sh"]:
        raise ValueError("staged native verifier differs from Git")
    tag = f"sprezzatura-worker:{variant}-{context['revision']}"
    subprocess.run(
        [
            "docker",
            "buildx",
            "build",
            "--load",
            "--tag",
            tag,
            "--target",
            "worker",
            "--build-context",
            "engine_src=.",
            "--file",
            "studio/deploy/Dockerfile",
            ".",
        ],
        cwd=dest / "src",
        check=True,
        stdout=sys.stderr,
    )
    image = subprocess.check_output(
        ["docker", "image", "inspect", "--format", "{{.Id}}", tag], text=True
    ).strip()
    if not re.fullmatch("sha256:[0-9a-f]{64}", image):
        raise ValueError("expected a local Docker image ID")
    cmd = ["docker", "run", "--rm", "--network", "none", "--read-only", "--entrypoint"]
    expected = subprocess.check_output(
        [*cmd, "cat", image, "/usr/share/doc/sprezzatura/engine.sha256"], text=True
    ).strip()
    actual = subprocess.check_output(
        [
            *cmd,
            "/bin/sh",
            image,
            "-c",
            checker.decode(),
            "verify_native.sh",
            "worker",
            "/usr/local",
            "/usr/share/doc/sprezzatura",
        ],
        text=True,
    ).strip()
    if (
        not re.fullmatch("[0-9a-f]{64}", expected)
        or actual != expected + "  /usr/local/bin/sprezzatura"
    ):
        raise ValueError("native runtime identity mismatch")
    subprocess.run(
        [*cmd, "/usr/local/bin/sprezzatura", image, "--help"],
        check=True,
        stdout=sys.stderr,
    )
    return {"local_image_id": image, "tag": tag, "binary_sha256": expected}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("packages", type=Path)
    parser.add_argument("--variant", choices=("cpu",), default="cpu")
    parser.add_argument("--stage-only", type=Path)
    args = parser.parse_args()
    if args.stage_only:
        args.stage_only.mkdir()
        context = stage(args.packages, args.stage_only, args.variant)
        image = {"build": "NOT_RUN"}
    else:
        with tempfile.TemporaryDirectory() as directory:
            dest = Path(directory)
            context = stage(args.packages, dest, args.variant)
            image = build(dest, args.variant, context)
    print(json.dumps({"image": image, "context": context}, sort_keys=True))


if __name__ == "__main__":
    main()
