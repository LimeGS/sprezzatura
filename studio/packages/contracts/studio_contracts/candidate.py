"""Capture the integrated CLI without replacing the historical Studio fixtures."""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import tempfile
from pathlib import Path

from . import freeze

CANDIDATE = Path("deploy/candidate")
PROVENANCE = "/opt/runtime-provenance/science.json"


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


def check_inputs(science: dict, dist: Path, repo: Path) -> None:
    if science.get("variant") != "cuda":
        raise ValueError("Studio requires the integrated CUDA image")
    revision = science["revision"]
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("invalid monorepo revision")
    manifest = json.loads((dist / "packages.json").read_bytes())
    for name in ("cli", "core"):
        record = science[name]
        prefix = f"components/{name}"
        tree = subprocess.check_output(["git", "rev-parse", "HEAD:" + prefix], cwd=repo, text=True).strip()
        if subprocess.check_output(["git", "status", "--porcelain", "--", prefix], cwd=repo):
            raise ValueError(f"uncommitted {name} changes")
        pinned_tree = subprocess.check_output(["git", "rev-parse", f"{revision}:{prefix}"], cwd=repo, text=True).strip()
        if not (tree == pinned_tree == record["source_tree"] == manifest[name]["source_tree"]):
            raise ValueError(f"{name} source tree mismatch")
        (wheel,) = (dist / name).glob("*.whl")
        if (
            record["wheel"] != wheel.name
            or record["sha256"] != manifest[name]["artifacts"][wheel.name]["sha256"]
            or record["sha256"] != freeze._file_sha(wheel)
        ):
            raise ValueError(f"{name} wheel mismatch")


def capture_image(image: str, dist: Path) -> dict:
    if (
        not image
        or image.startswith("-")
        or not re.fullmatch(r"sprezzatura-cli:cuda-[0-9a-f]{40}|[a-zA-Z0-9:._/-]+@sha256:[a-f0-9]{64}", image)
    ):
        raise ValueError("set WINDING_FIELD_CLI_IMAGE to the build output or a verified digest")
    (info,) = json.loads(subprocess.check_output(["docker", "image", "inspect", image]))
    image_id = info["Id"]
    if not re.fullmatch(r"sha256:[a-f0-9]{64}", image_id):
        raise ValueError("invalid CLI image ID")
    receipt = freeze.image_argv(
        image_id, freeze.IMAGE_PYTHON, "-I", "/opt/runtime-provenance/docker/verify-science.py", PROVENANCE
    )
    science = json.loads(subprocess.check_output(receipt, timeout=180))
    check_inputs(science, dist, Path.cwd().parent)
    # Execute the parser through the immutable ID, even if the local tag moves.
    _, capture = freeze.capture_contract(
        Path.cwd().parent / "components/cli", Path.cwd().parent / "components/core", image_id
    )
    snapshot = build_snapshot(capture, science, image, image_id)
    identity = snapshot["runtime_identity"]
    identity["platform"] = info["Os"] + "/" + info["Architecture"]
    identity["registry_digests"] = sorted(info.get("RepoDigests") or [])
    return snapshot


def generate(snapshot: dict, destination: Path) -> None:
    # Run in a fresh process, so the recipe registry binds to this new capture.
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", default=os.environ.get("WINDING_FIELD_CLI_IMAGE"))
    parser.add_argument("--packages", type=Path, required=True)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    snapshot = capture_image(args.image, args.packages)
    with tempfile.TemporaryDirectory(dir=CANDIDATE.parent) as directory:
        temp = Path(directory)
        generate(snapshot, temp)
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
