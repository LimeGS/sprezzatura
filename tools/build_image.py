"""Build a private CLI image from one verified pair of monorepo distributions."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
import subprocess
import sys
import tarfile
import tempfile
import tomllib
import zipfile
from email.parser import BytesParser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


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
        "cli": "winding-field-cli",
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
        if name == "cli":
            deps = meta.get_all("Requires-Dist", [])
            if "winding-field==" + context["core"]["version"] not in deps or any(
                "github.com/LimeGS/winding-field@" in dep for dep in deps
            ):
                raise ValueError("CLI must use integrated core")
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


def stage_native(profile, context, candidate, dest):
    head = context["revision"]
    receipt = json.loads((profile / "summary.json").read_bytes())
    if (
        receipt.get("status") != "PASS"
        or receipt.get("profile") != "sdk-cpu"
        or receipt.get("candidate") != head
    ):
        raise ValueError("SDK profile must pass on the image revision")
    tree = git("rev-parse", head + ":python/sprezzatura").decode().strip()
    version = tomllib.loads(git("show", tree + ":pyproject.toml").decode())["project"][
        "version"
    ]
    if receipt.get("version") != version:
        raise ValueError("SDK profile version differs from source")
    payload = wheel_record(
        profile,
        context,
        {"sdk": receipt},
        "sdk",
        tree,
        version,
        folder=profile / "dist",
    )
    name = context["sdk"]["wheel"]
    (candidate / "sdk").mkdir()
    (candidate / "sdk" / name).write_bytes(payload)
    with (candidate / "science.txt").open("a") as pins:
        pins.write(f"./sdk/{name} --hash=sha256:{context['sdk']['sha256']}\n")
    parts = ("CMakeLists.txt", "engine", "apps/native", "deploy/native")
    context["native_sources"] = {
        item: git("rev-parse", head + ":" + item).decode().strip() for item in parts
    }
    native = candidate / "native"
    with tarfile.open(fileobj=io.BytesIO(git("archive", head, *parts))) as stream:
        stream.extractall(native, filter="data")
    dockerfile = dest / "Dockerfile"
    body = dockerfile.read_text()
    anchor = "COPY candidate/ ./\n"
    if body.count(anchor) != 1:
        raise ValueError("unsupported native build stage")
    fragment = (native / "deploy/native/build.Dockerfile").read_text()
    runtime = "ENV WF_SOLVER_LIBRARY=/opt/winding-field/lib/libwf_solver.so\n"
    if context["variant"] == "cuda":
        runtime += "ENV WF_CUDA_LIBRARY=/opt/winding-field/lib/libwf_cuda.so\n"
    dockerfile.write_text(body.replace(anchor, anchor + fragment) + "\n" + runtime)
    with (dest / "tools/ubuntu-packages.txt").open("a") as apt:
        apt.write("\nlibssl-dev\n")


def stage(packages: Path, dest: Path, variant: str, *, native_profile=None):
    revision = git("rev-parse", "HEAD").decode().strip()
    sources = json.loads(git("show", f"{revision}:provenance/active.lock.json"))[
        "sources"
    ]
    active = json.loads(git("show", f"{revision}:provenance/import.json"))[
        "active_trees"
    ]
    index = json.loads((packages / "packages.json").read_bytes())
    context = {"revision": revision, "variant": variant}
    candidate = dest / "candidate"
    candidate.mkdir()
    requirements = []
    for name in ("core", "cli"):
        source = sources[name]
        tree = git("rev-parse", f"{revision}:{source['prefix']}").decode().strip()
        if tree != active[name]:
            raise ValueError(f"unreviewed {name} tree")
        project = tomllib.loads(git("show", tree + ":pyproject.toml").decode())[
            "project"
        ]
        if project["version"] != source["version"]:
            raise ValueError(f"{name} version differs from active lock")
        payload = wheel_record(packages, context, index, name, tree, source["version"])
        folder = candidate / name
        folder.mkdir()
        wheel = context[name]["wheel"]
        (folder / wheel).write_bytes(payload)
        requirements.append(
            f"./{name}/{wheel} --hash=sha256:{context[name]['sha256']}\n"
        )
    pins = "".join(requirements)
    if (packages / "science.txt").read_text() != pins:
        raise ValueError("unexpected science wheel pins")
    (candidate / "science.txt").write_text(pins)
    # Never forward untracked files, credentials or data to the builder.
    archive = git(
        "archive",
        context["cli"]["source_tree"],
        "Dockerfile",
        ".dockerignore",
        "docker-bake.hcl",
        "docker",
        "tools/install-runtime.sh",
        "tools/verify-core.py",
        "tools/ubuntu-packages.txt",
        "provenance",
    )
    with tarfile.open(fileobj=io.BytesIO(archive)) as stream:
        stream.extractall(dest, filter="data")
    if native_profile is not None:
        stage_native(native_profile, context, candidate, dest)
    (candidate / "science.json").write_text(json.dumps(context, sort_keys=True) + "\n")
    return context


def build(dest, variant, context):
    tag = f"sprezzatura-cli:{variant}-{context['revision']}"
    if "sdk" in context:
        tag += "-native"
    subprocess.run(
        [
            "docker",
            "buildx",
            "bake",
            "--load",
            "--set",
            f"{variant}.tags={tag}",
            "--set",
            f"{variant}.args.SP_REVISION={context['revision']}",
            variant,
        ],
        cwd=dest,
        check=True,
        stdout=sys.stderr,
    )
    image = subprocess.check_output(
        ["docker", "image", "inspect", "--format", "{{.Id}}", tag], text=True
    ).strip()
    if not re.fullmatch("sha256:[0-9a-f]{64}", image):
        raise ValueError("expected a local Docker image ID")
    result = subprocess.check_output(
        [
            "docker",
            "run",
            "--rm",
            "--network",
            "none",
            "--entrypoint",
            "python",
            image,
            "-I",
            "/opt/runtime-provenance/docker/verify-science.py",
            "/opt/runtime-provenance/science.json",
        ]
    )
    if json.loads(result) != context:
        raise ValueError("image and staged science receipts differ")
    report = {"local_image_id": image, "tag": tag}
    if "sdk" in context:
        runtime = json.loads(
            subprocess.check_output(
                [
                    "docker",
                    "run",
                    "--rm",
                    "--network",
                    "none",
                    "--entrypoint",
                    "python",
                    image,
                    "-I",
                    "/opt/runtime-provenance/verify_native.py",
                    "/opt/runtime-provenance",
                ]
            )
        )
        if (
            runtime.get("status") != "PASS"
            or runtime.get("revision") != context["revision"]
            or runtime.get("sdk_sha256") != context["sdk"]["sha256"]
            or runtime.get("native_sources") != context["native_sources"]
            or not re.fullmatch(r"[0-9a-f]{64}", runtime.get("binary_sha256", ""))
        ):
            raise ValueError("native runtime identity mismatch")
        report["native"] = runtime
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("packages", type=Path)
    parser.add_argument("--variant", choices=("cpu", "cuda"), required=True)
    parser.add_argument(
        "--stage-only", type=Path, help="write a fresh context without invoking Docker"
    )
    parser.add_argument(
        "--native-profile",
        type=Path,
        help="include the tested SDK wheel and compile its engine from this revision",
    )
    args = parser.parse_args()
    if args.stage_only:
        args.stage_only.mkdir()
        context = stage(
            args.packages,
            args.stage_only,
            args.variant,
            native_profile=args.native_profile,
        )
        image = {"build": "NOT_RUN"}
    else:
        with tempfile.TemporaryDirectory() as directory:
            dest = Path(directory)
            context = stage(
                args.packages, dest, args.variant, native_profile=args.native_profile
            )
            image = build(dest, args.variant, context)
    print(
        json.dumps({"variant": args.variant, "revision": context["revision"], **image})
    )


if __name__ == "__main__":
    main()
