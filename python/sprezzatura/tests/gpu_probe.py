"""Host GPU probes used by CI and the scientific SDK test setup."""

from __future__ import annotations

import hashlib
import subprocess
import sys
from pathlib import Path
from uuid import UUID


def gpu_inventory(torch):
    """Bind the first two visible CUDA ordinals to distinct physical boards."""
    if not torch.version.cuda or torch.cuda.device_count() < 2:
        raise RuntimeError("two visible CUDA GPUs required")
    physical = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=uuid", "--format=csv,noheader"], text=True
    )
    boards = {
        UUID(line.strip().removeprefix("GPU-")) for line in physical.splitlines()
    }
    devices = {}
    for index in (0, 1):
        props = torch.cuda.get_device_properties(index)
        identity = UUID(str(props.uuid).removeprefix("GPU-"))
        if not identity.int or identity not in boards:
            raise RuntimeError("cannot confirm physical CUDA GPU")
        devices[f"cuda:{index}"] = {
            "model": props.name,
            "uuid_sha256": hashlib.sha256(identity.bytes).hexdigest(),
        }
    if devices["cuda:0"]["uuid_sha256"] == devices["cuda:1"]["uuid_sha256"]:
        raise RuntimeError("two distinct CUDA GPUs required")
    return devices


def session(count: int) -> None:
    import torch
    import triton

    if torch.version.cuda != "12.8" or torch.cuda.device_count() != count:
        raise SystemExit("CUDA version or device count mismatch")
    for index in range(torch.cuda.device_count()):
        print(
            index,
            torch.cuda.get_device_name(index),
            torch.cuda.get_device_capability(index),
        )
        torch.ones(1, device=f"cuda:{index}").cpu()
    print("Triton", triton.__version__)


def main(argv: list[str]) -> None:
    if argv == ["inventory"]:
        import torch

        gpu_inventory(torch)
    elif len(argv) == 2 and argv[0] == "session":
        session(int(argv[1]))
    else:
        raise SystemExit(
            "usage: gpu_probe.py inventory | session COUNT"
        )


if __name__ == "__main__":
    main(sys.argv[1:])
