"""Capture the integrated CLI without replacing the historical Studio fixtures."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import tempfile
import tomllib
import zipfile
from pathlib import Path

from . import freeze, profiles
from .preview_identity import ADAPTER, LEGACY, SHELL, sdk_inventory

CANDIDATE = Path("deploy/candidate")
RUNTIME = "/opt/runtime-provenance"
PROVENANCE = f"{RUNTIME}/science.json"
NATIVE_INPUTS = ("CMakeLists.txt", "engine", "apps/native", "studio/deploy/Dockerfile")
HISTORICAL_INPUTS = ("CMakeLists.txt", "engine", "apps/native", "deploy/native")
NATIVE_BINARY = "/opt/winding-field/bin/sprezzatura-native"


def build_snapshot(capture: dict, science: dict, image: str, image_id: str) -> dict:
    if science.get("variant") != "cuda":
        raise ValueError("Studio requires the integrated CUDA image")
    if capture["entrypoint_errors"] or capture["cli_module_version"] != science["cli"]["version"]:
        raise ValueError("incomplete parser capture or incompatible CLI version")
    ops = freeze.build_operations(capture)
    names = {o["operation_id"] for o in ops}
    if len(ops) != len(names) or {op["key"] for op in ops} != set(freeze.CLASSIFICATION):
        raise ValueError("duplicate or missing integrated CLI operations")
    normalized = freeze.normalized_contract(ops, capture)
    identity = {
        "revision": science["revision"],
        "variant": science["variant"],
        "image": image,
        "image_id": image_id,
        "contract_digest": freeze.contract_digest(normalized),
        **{
            name: {k: science[name][k] for k in ("distribution", "source_tree", "wheel", "sha256", "version")}
            for name in ("cli", "core")
        },
    }
    return {
        "schema": freeze.SCHEMA,
        "capture": capture,
        "contract_digest": identity["contract_digest"],
        "runtime_identity": identity,
        "cli": {
            "image": image,
            "git": {"commit": science["revision"], "tree": science["cli"]["source_tree"], "dirty": False},
        },
        "core": {
            "git": {"commit": science["revision"], "tree": science["core"]["source_tree"], "dirty": False},
            "root": "components/core",
            "dirty": False,
            "pinned_revision": science["revision"],
            "matches_pinned_revision": True,
        },
        "runtime": {
            "cli": {
                "image": image,
                "python_candidates": [freeze.IMAGE_PYTHON],
                "console_candidates": [freeze.IMAGE_CONSOLE],
            }
        },
        "operations": ops,
        "counts": {"public_operations": len(ops), "root_commands": len(capture["parsers"]["root"]["subcommands"])},
    }


def _checked_source(repo: Path, revision: str, prefix: str, name: str) -> str:
    tree = subprocess.check_output(["git", "rev-parse", "HEAD:" + prefix], cwd=repo, text=True).strip()
    if subprocess.check_output(["git", "status", "--porcelain", "--", prefix], cwd=repo):
        raise ValueError(f"uncommitted {name} changes")
    pinned = subprocess.check_output(["git", "rev-parse", f"{revision}:{prefix}"], cwd=repo, text=True).strip()
    if tree != pinned:
        raise ValueError(f"{name} source tree mismatch")
    return tree


def check_inputs(science: dict, dist: Path, repo: Path) -> None:
    if science.get("variant") != "cuda":
        raise ValueError("Studio requires the integrated CUDA image")
    revision = science["revision"]
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("invalid monorepo revision")
    manifest = json.loads((dist / "packages.json").read_bytes())
    for name in ("cli", "core"):
        record = science[name]
        tree = _checked_source(repo, revision, f"components/{name}", name)
        if not tree == record["source_tree"] == manifest[name]["source_tree"]:
            raise ValueError(f"{name} source tree mismatch")
        (wheel,) = (dist / name).glob("*.whl")
        if (
            record["wheel"] != wheel.name
            or record["sha256"] != manifest[name]["artifacts"][wheel.name]["sha256"]
            or record["sha256"] != freeze._file_sha(wheel)
        ):
            raise ValueError(f"{name} wheel mismatch")


def _native_identity(science: dict, image_id: str, profile: Path, repo: Path) -> dict:
    """Capture the installed SDK and CPU engine for explicit prepared launches."""
    revision = science["revision"]
    sdk = science["sdk"]
    receipt = json.loads((profile / "summary.json").read_bytes())
    tree = _checked_source(repo, revision, "python/sprezzatura", "SDK")
    version = tomllib.loads((repo / "python/sprezzatura/pyproject.toml").read_text())["project"]["version"]
    if (
        receipt.get("status") != "PASS"
        or receipt.get("profile") != "sdk-cpu"
        or receipt.get("candidate") != revision
        or receipt.get("source_tree") != tree
        or receipt.get("version") != version
    ):
        raise ValueError("SDK profile differs from the image revision")
    (wheel,) = (profile / "dist").glob("*.whl")
    digest = freeze._file_sha(wheel)
    expected = {
        "distribution": "sprezzatura",
        "source_tree": tree,
        "version": version,
        "wheel": wheel.name,
        "sha256": digest,
    }
    if (
        wheel.name != f"sprezzatura-{version}-py3-none-any.whl"
        or receipt["artifacts"][wheel.name]["sha256"] != digest
        or any(sdk.get(k) != v for k, v in expected.items())
    ):
        raise ValueError("SDK wheel mismatch")
    with zipfile.ZipFile(wheel) as archive:
        files = {
            item.filename: hashlib.sha256(archive.read(item)).hexdigest()
            for item in archive.infolist()
            if not item.is_dir() and item.filename != f"sprezzatura-{version}.dist-info/RECORD"
        }
    if sdk.get("files") != files or "sprezzatura/prepared.py" not in files:
        raise ValueError("SDK payload mismatch")
    split = "verifiers" in science
    if not split and science.get("variant") != "cuda":
        raise ValueError("missing SDK verifier pins")
    inputs = NATIVE_INPUTS if split else HISTORICAL_INPUTS
    sources = {p: _checked_source(repo, revision, p, p) for p in inputs}
    if sources != science["native_sources"]:
        raise ValueError("native source identity mismatch")

    # Check the verifier before running it and measure the actual image binary.
    # A CPU profile built on the host can use a different compiler.
    paths = [f"deploy/native/{SHELL}", f"python/sprezzatura/{ADAPTER}"] if split else [f"deploy/native/{LEGACY}"]
    pins = {}
    for path in paths:
        _checked_source(repo, revision, path, path)
        pins[Path(path).name] = freeze._file_sha(repo / path)
    if split and science["verifiers"] != pins:
        raise ValueError("native verifier pins mismatch")
    checks = [f"{RUNTIME}/{name}" for name in pins]
    command = freeze.image_argv(image_id, "/usr/bin/sha256sum", *checks, NATIVE_BINARY)
    hashes = subprocess.check_output(command, text=True, timeout=180).splitlines()
    if (
        len(hashes) != len(pins) + 1
        or hashes[:-1] != [f"{digest}  {RUNTIME}/{name}" for name, digest in pins.items()]
        or not re.fullmatch(r"[a-f0-9]{64}  " + re.escape(NATIVE_BINARY), hashes[-1])
    ):
        raise ValueError("native image verifier or binary mismatch")
    check = ADAPTER if split else LEGACY
    command = freeze.image_argv(image_id, freeze.IMAGE_PYTHON, "-IB", f"{RUNTIME}/{check}", RUNTIME)
    observed = json.loads(subprocess.check_output(command, timeout=180))
    native = {
        "status": "PASS",
        "revision": revision,
        "native_sources": sources,
        "sdk_sha256": digest,
        "binary_sha256": hashes[-1][:64],
    }
    if observed != native:
        raise ValueError("native runtime identity mismatch")
    return {
        "sdk": expected,
        "native": native,
        "native_verifier_sha256": pins[SHELL if split else LEGACY],
        **({"sdk_verifier_sha256": pins[ADAPTER]} if split else {}),
        "sdk_inventory_sha256": sdk_inventory(sdk),
    }


def _inspect(image: str) -> dict:
    (info,) = json.loads(subprocess.check_output(["docker", "image", "inspect", image]))
    if not re.fullmatch(r"sha256:[a-f0-9]{64}", info["Id"]):
        raise ValueError("invalid CLI image ID")
    if "@" in image and image.split("@")[1] not in {d.split("@")[-1] for d in info.get("RepoDigests") or []}:
        raise ValueError("CLI image digest not found in registry provenance")
    return info


def capture_sdk_image(image: str, dist: Path, sdk_profile: Path | None = None) -> dict:
    """Check the separate CPU SDK image. It supplies no historical CLI parser."""
    if not image or image.startswith("-") or not re.fullmatch(r"(?:[a-zA-Z0-9:._/-]+@)?sha256:[a-f0-9]{64}", image):
        raise ValueError("expected an immutable SDK image ID or digest")
    info = _inspect(image)
    image_id = info["Id"]
    if ("@" not in image and image_id != image) or (info["Os"], info["Architecture"]) != ("linux", "amd64"):
        raise ValueError("SDK image ID or platform mismatch")
    repo = Path.cwd().parent
    with tempfile.TemporaryDirectory() as directory:
        context = Path(directory) / "context"
        subprocess.run(
            ["bash", "tools/packaging/build_image.sh", dist.resolve(), "--stage-only", context],
            cwd=repo,
            check=True,
            stdout=subprocess.DEVNULL,
        )
        science = json.loads((context / "candidate/science.json").read_bytes())
        pin = (context / "candidate/science.txt").read_bytes()
    manifest = subprocess.check_output(freeze.image_argv(image_id, "/bin/cat", PROVENANCE), timeout=180)
    actual_pin = subprocess.check_output(freeze.image_argv(image_id, "/bin/cat", f"{RUNTIME}/science.txt"), timeout=180)
    if science != json.loads(manifest) or actual_pin != pin:
        raise ValueError("SDK image differs from the verified staging context")
    return {
        "image": image,
        "image_id": image_id,
        "platform": "linux/amd64",
        "registry_digests": sorted(info.get("RepoDigests") or []),
        "variant": science["variant"],
        "revision": science["revision"],
        **_native_identity(science, image_id, sdk_profile or dist.parent / "profiles", repo),
    }


def capture_image(image: str, dist: Path, sdk_profile: Path | None = None) -> dict:
    if (
        not image
        or image.startswith("-")
        or not re.fullmatch(
            r"sprezzatura-cli:cuda-[0-9a-f]{40}(?:-native)?|[a-zA-Z0-9:._/-]+@sha256:[a-f0-9]{64}", image
        )
    ):
        raise ValueError("set WINDING_FIELD_CLI_IMAGE to the build output or a verified digest")
    info = _inspect(image)
    image_id = info["Id"]
    receipt = freeze.image_argv(
        image_id, freeze.IMAGE_PYTHON, "-I", "/opt/runtime-provenance/docker/verify-science.py", PROVENANCE
    )
    science = json.loads(subprocess.check_output(receipt, timeout=180))
    repo = Path.cwd().parent
    check_inputs(science, dist, repo)
    native = "sdk" in science
    if native != ("native_sources" in science) or ("verifiers" in science and not native):
        raise ValueError("incomplete native image provenance")
    if "@" not in image:
        expected = f"sprezzatura-cli:cuda-{science['revision']}" + ("-native" if native else "")
        if image != expected:
            raise ValueError("CLI image tag differs from the verified revision or profile")
    if native and (info["Os"], info["Architecture"]) != ("linux", "amd64"):
        raise ValueError("native image must target linux/amd64")
    extra = _native_identity(science, image_id, sdk_profile or dist.parent / "profiles", repo) if native else {}

    # Execute the parser through the immutable ID, even if the local tag moves.
    _, capture = freeze.capture_contract(
        Path.cwd().parent / "components/cli", Path.cwd().parent / "components/core", image_id
    )
    snapshot = build_snapshot(capture, science, image, image_id)
    freeze.check_host_matrix(repo / "records/compatibility.csv", snapshot["operations"], snapshot["contract_digest"])
    identity = snapshot["runtime_identity"]
    identity.update(extra)
    identity["platform"] = info["Os"] + "/" + info["Architecture"]
    identity["registry_digests"] = sorted(info.get("RepoDigests") or [])
    return snapshot


def generate(snapshot: dict, destination: Path) -> None:
    # Run in a fresh process, so the recipe registry binds to this new capture.
    snapshot["runtime_identity"]["studio"] = profiles.export(Path.cwd(), destination)
    contract = destination / "cli-contract.snapshot.json"
    freeze.write_json(contract, snapshot)
    os.environ["STUDIO_CONTRACT_PATH"] = str(contract.resolve())
    freeze.write_json(destination / "runtime.lock.json", snapshot["runtime_identity"])
    from studio_adapters.registry import registry

    rows = registry().coverage_rows()
    if (
        registry().contract.digest != snapshot["contract_digest"]
        or len(rows) != len(snapshot["operations"])
        or any(r["implementation_status"] != "IMPLEMENTED" for r in rows)
    ):
        raise ValueError("incomplete Studio route coverage")
    freeze.write_coverage(snapshot["operations"], destination / "coverage-matrix.csv")
    freeze.write_json(destination / "runtime-capabilities.json", snapshot["runtime"])
    freeze.write_json(
        destination / "workflow-inventory.json",
        {"operations": snapshot["operations"], "contract_digest": snapshot["contract_digest"]},
    )


def check_compose(config: dict, identity: dict) -> None:
    # Only inspect selected fields. Never emit the resolved environment or its credentials.
    services = config["services"]
    names = {"api": "control", "scheduler": "control", "worker": "worker", "preview": "preview"}
    if (
        services["api"]["image"] != services["scheduler"]["image"]
        or len({services[name]["image"] for name in names}) != 3
    ):
        raise ValueError("Studio service images must be separated by role")
    root = services["api"].get("environment", {}).get("STUDIO_DATA_ROOT")
    if not root or not Path(root).is_absolute() or not Path(root).name or ".." in Path(root).parts:
        raise ValueError("Studio requires an absolute managed data root")
    socket = "/var/run/docker.sock"
    for name, service in services.items():
        mounts = [v for v in service.get("volumes", []) if socket in (v.get("source"), v.get("target"))]
        if mounts:
            raise ValueError("Studio services must not mount the Docker socket")
        if name == "worker" and (service.get("network_mode") != "none" or not service.get("read_only")):
            raise ValueError("The native worker needs a private filesystem and no network")
    for name, role in names.items():
        service = services[name]
        if service["build"]["target"] != role:
            raise ValueError(f"Studio {name} build target differs")
        env = service.get("environment", {})
        if not env.get("STUDIO_ENV") or env["STUDIO_ENV"] != services["api"]["environment"]["STUDIO_ENV"]:
            raise ValueError(f"Studio {name} deployment mode differs from the API")
        if env.get("STUDIO_CONTRACT_PATH", "/app/cli-contract.snapshot.json") != "/app/cli-contract.snapshot.json":
            raise ValueError(f"Studio {name} contract path is overridden")
        if env.get("WINDING_SLIM_BACKEND", "cuda") != "cuda":
            raise ValueError(f"Studio {name} CUDA SLIM backend is overridden")
        if "STUDIO_CLI_IMAGE" in env or "STUDIO_WORKER_CONTAINER_IMAGE" in env:
            raise ValueError("Legacy CLI runtime is disabled")
        data = [v for v in service.get("volumes", []) if v.get("target") == root]
        if (
            env.get("STUDIO_DATA_ROOT") != root
            or len(data) != 1
            or data[0].get("type") != "bind"
            or data[0].get("source") != root
            or bool(data[0].get("read_only")) != (role == "preview")
        ):
            raise ValueError(f"Studio {name} managed data bind or access mode differs")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", default=os.environ.get("WINDING_FIELD_CLI_IMAGE"))
    parser.add_argument("--packages", type=Path, required=True)
    parser.add_argument("--sdk-profile", type=Path, default=os.environ.get("SDK_PROFILE") or None)
    parser.add_argument("--sdk-only", action="store_true", help="print a separate CPU SDK identity without CLI capture")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--compose", action="store_true")
    args = parser.parse_args()
    if args.sdk_only:
        if args.check or args.compose:
            parser.error("--sdk-only cannot check the CLI contract or Compose")
        print(json.dumps(capture_sdk_image(args.image, args.packages, args.sdk_profile), sort_keys=True))
        return
    snapshot = capture_image(args.image, args.packages, args.sdk_profile)
    with tempfile.TemporaryDirectory(dir=CANDIDATE.parent) as directory:
        temp = Path(directory)
        generate(snapshot, temp)
        if args.compose:
            config = json.loads(subprocess.check_output(["docker", "compose", "config", "--format", "json"]))
            check_compose(config, snapshot["runtime_identity"])
        if args.check:
            for entry in temp.iterdir():
                if entry.read_bytes() != (CANDIDATE / entry.name).read_bytes():
                    raise ValueError(f"candidate drift in {entry.name}")
        else:
            if CANDIDATE.exists():
                raise FileExistsError(f"archive the previous {CANDIDATE} before generating another capture")
            temp.rename(CANDIDATE)
    print(json.dumps(snapshot["runtime_identity"], sort_keys=True))


if __name__ == "__main__":
    main()
