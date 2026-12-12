"""Reconcile the actual preview base with the immutable candidate captured by Studio."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path


def sdk_inventory(sdk: dict) -> str:
    files = sdk.get("files")
    if not isinstance(files, dict) or "sprezzatura/prepared.py" not in files:
        raise ValueError("preview SDK inventory incomplete")
    encoded = json.dumps(files, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()


def verify(lock: dict, science_path: Path) -> None:
    science = json.loads(science_path.read_bytes())
    if lock["variant"] != "cuda" or science["variant"] != "cuda" or lock["revision"] != science["revision"]:
        raise ValueError("preview revision or variant mismatch")
    native = "native" in lock
    if any(
        present != native
        for present in (
            "sdk" in lock,
            "native_verifier_sha256" in lock,
            "sdk_inventory_sha256" in lock,
            "sdk" in science,
            "native_sources" in science,
        )
    ):
        raise ValueError("preview native profile mismatch")
    for component in ["cli", "core"] + (["sdk"] if native else []):
        for key in ("distribution", "source_tree", "wheel", "sha256", "version"):
            if lock[component][key] != science[component][key]:
                raise ValueError(f"preview {component} identity mismatch")
    if not native:
        return
    if sdk_inventory(science["sdk"]) != lock["sdk_inventory_sha256"]:
        raise ValueError("preview SDK inventory differs from capture")
    expected = lock["native"]
    verifier = science_path.parent / "verify_native.py"
    if (
        hashlib.sha256(verifier.read_bytes()).hexdigest() != lock["native_verifier_sha256"]
        or expected["native_sources"] != science["native_sources"]
        or expected["status"] != "PASS"
        or expected["sdk_sha256"] != science["sdk"]["sha256"]
        or expected["revision"] != science["revision"]
    ):
        raise ValueError("preview native identity mismatch")
    receipt = subprocess.check_output([sys.executable, "-I", str(verifier), str(science_path.parent)], timeout=180)
    if json.loads(receipt) != expected:
        raise ValueError("preview installed native receipt mismatch")


if __name__ == "__main__":
    verify(json.loads(Path(sys.argv[1]).read_bytes()), Path(sys.argv[2]))
