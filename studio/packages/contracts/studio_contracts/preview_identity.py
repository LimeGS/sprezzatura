"""Reconcile the actual preview base with the immutable candidate captured by Studio."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

SHELL = "verify_native.sh"
ADAPTER = "verify_runtime.py"
LEGACY = "verify_native.py"  # Only for previously locked integrated CUDA images.


def verifier_pins(lock: dict) -> dict[str, str]:
    if "sdk_verifier_sha256" in lock:
        return {SHELL: lock["native_verifier_sha256"], ADAPTER: lock["sdk_verifier_sha256"]}
    if lock["variant"] != "cuda":
        raise ValueError("missing SDK verifier pin")
    return {LEGACY: lock["native_verifier_sha256"]}


def sdk_inventory(sdk: dict) -> str:
    files = sdk.get("files")
    if not isinstance(files, dict) or "sprezzatura/prepared.py" not in files:
        raise ValueError("preview SDK inventory incomplete")
    encoded = json.dumps(files, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()


def verify(lock: dict, science_path: Path) -> None:
    science = json.loads(science_path.read_bytes())
    sdk_only = lock["variant"] == "cpu"
    if (
        lock["variant"] not in ("cpu", "cuda")
        or lock["variant"] != science["variant"]
        or lock["revision"] != science["revision"]
    ):
        raise ValueError("preview revision or variant mismatch")
    native = "native" in lock
    split = "sdk_verifier_sha256" in lock
    if (
        (sdk_only and not split)
        or (split and not native)
        or split != ("verifiers" in science)
        or any(
            present != native
            for present in (
                "sdk" in lock,
                "native_verifier_sha256" in lock,
                "sdk_inventory_sha256" in lock,
                "sdk" in science,
                "native_sources" in science,
            )
        )
    ):
        raise ValueError("preview native profile mismatch")
    if any((key in record) == sdk_only for record in (lock, science) for key in ("cli", "core")):
        raise ValueError("preview CLI profile mismatch")
    for component in ([] if sdk_only else ["cli", "core"]) + (["sdk"] if native else []):
        for key in ("distribution", "source_tree", "wheel", "sha256", "version"):
            if lock[component][key] != science[component][key]:
                raise ValueError(f"preview {component} identity mismatch")
    if not native:
        return
    if sdk_inventory(science["sdk"]) != lock["sdk_inventory_sha256"]:
        raise ValueError("preview SDK inventory differs from capture")
    expected = lock["native"]
    root = science_path.parent
    pins = verifier_pins(lock)
    if split and science["verifiers"] != pins:
        raise ValueError("preview verifier pins differ from capture")
    for name, digest in pins.items():
        path = root / name
        if path.is_symlink() or not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError("preview native identity mismatch")
    if sdk_only:
        sdk = science["sdk"]
        pin = f"./sdk/{sdk['wheel']} --hash=sha256:{sdk['sha256']}\n"
        if (root / "science.txt").read_bytes() != pin.encode():
            raise ValueError("preview SDK pin mismatch")
    if (
        expected["native_sources"] != science["native_sources"]
        or expected["status"] != "PASS"
        or expected["sdk_sha256"] != science["sdk"]["sha256"]
        or expected["revision"] != science["revision"]
    ):
        raise ValueError("preview native identity mismatch")
    verifier = root / (ADAPTER if split else LEGACY)
    receipt = subprocess.check_output([sys.executable, "-IB", str(verifier), str(root)], timeout=180)
    if json.loads(receipt) != expected:
        raise ValueError("preview installed native receipt mismatch")


if __name__ == "__main__":
    verify(json.loads(Path(sys.argv[1]).read_bytes()), Path(sys.argv[2]))
