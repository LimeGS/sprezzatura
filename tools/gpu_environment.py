"""Check the installed GPU profile without installing or repairing packages."""

import argparse
import os
import re
import shutil
import subprocess
import sys
import tomllib
from importlib import metadata
from pathlib import Path

CLI = Path(__file__).resolve().parents[1] / "components/cli"


# Keep the required inventory independent of the version sources. Otherwise
# a missing requirement could silently remove a check from the preflight.
SLIM = {
    "cupy-cuda12x",
    "nvidia-cudss-cu12",
    "nvidia-cublas-cu12",
    "nvidia-cuda-nvrtc-cu12",
    "nvidia-cuda-runtime-cu12",
    "nvidia-cuda-nvcc-cu12",
}
CU128 = SLIM | {
    "torch",
    "torchvision",
    "triton",
    "fastrlock",
    "cuda-bindings",
    "cuda-pathfinder",
    "cuda-toolkit",
    "nvidia-cuda-cupti-cu12",
    "nvidia-cudnn-cu12",
    "nvidia-cufft-cu12",
    "nvidia-cufile-cu12",
    "nvidia-curand-cu12",
    "nvidia-cusolver-cu12",
    "nvidia-cusparse-cu12",
    "nvidia-cusparselt-cu12",
    "nvidia-nccl-cu12",
    "nvidia-nvjitlink-cu12",
    "nvidia-nvshmem-cu12",
    "nvidia-nvtx-cu12",
}


def gpu_pins(cuda: str | None) -> dict[str, str]:
    if cuda == "12.9":
        project = tomllib.loads((CLI / "pyproject.toml").read_text())["project"]
        lines = project["optional-dependencies"]["cuda-slim"]
        required = SLIM
    elif cuda == "12.8":
        # Match install-runtime.sh cu128. Never fill holes from the 12.9 extra.
        required = CU128
        lines = [
            line.removesuffix(" \\")
            for filename in ("cli-cu128.txt", "slim-cu128.txt")
            for line in (CLI / "docker" / filename).read_text().splitlines()
            if line.startswith(
                ("torch", "triton", "cuda-", "nvidia-", "cupy-", "fastrlock")
            )
        ]
    else:
        raise ValueError(f"Unsupported PyTorch CUDA runtime: {cuda}")
    pins = {}
    for line in lines:
        match = re.fullmatch(r"([a-z0-9-]+)==([0-9][\w.+-]*)", line)
        if not match or match[1] in pins:
            raise ValueError(f"Invalid CUDA {cuda} pin: {line}")
        pins[match[1]] = match[2]
    if missing := required - pins.keys():
        raise ValueError(f"Incomplete CUDA {cuda} profile: {sorted(missing)}")
    return pins


def verify(cuda: str | None) -> None:
    for name, expected in gpu_pins(cuda).items():
        if metadata.version(name) != expected:
            raise ValueError(f"Installed CUDA package differs from {name}=={expected}")


def architectures(torch, count: int) -> str:
    """Select the compute capabilities used by this run without remapping devices."""
    if (
        count not in (1, 2)
        or not torch.cuda.is_available()
        or torch.cuda.device_count() < count
    ):
        raise ValueError(f"Require {count} usable CUDA device(s)")
    if count == 2:
        if __package__:
            from .qualification import gpu_inventory
        else:
            sys.path.insert(0, str(Path(__file__).resolve().parent))
            from qualification import gpu_inventory
        gpu_inventory(torch)
    targets = {torch.cuda.get_device_capability(i) for i in range(count)}
    return ";".join(f"{major}{minor}" for major, minor in sorted(targets))


def main(output: Path, devices: int | None = None) -> None:
    if sys.version_info[:2] != (3, 12) or sys.prefix == sys.base_prefix:
        raise SystemExit("Require an isolated Python 3.12 environment")
    if any(Path(p).resolve().is_relative_to(Path.cwd()) for p in (sys.prefix, output)):
        raise SystemExit("Keep SCIENCE_PYTHON and OUT outside the checkout")

    import torch

    try:
        verify(torch.version.cuda)
    except (metadata.PackageNotFoundError, ValueError) as error:
        raise SystemExit(str(error)) from error
    print(
        f"Verified GPU package versions for PyTorch CUDA {torch.version.cuda}",
        file=sys.stderr,
    )
    if devices is not None:
        from winding_field.tifxyz_runtime import memory_report

        memory = memory_report()
        if not memory["known"] or not memory["effective_headroom_bytes"]:
            raise SystemExit(
                f"Require a readable memory cgroup with headroom: {memory['errors']}"
            )
        for program in (
            "cmake",
            "make",
            os.environ.get("CXX", "c++"),
            os.environ.get("CUDACXX", "nvcc"),
        ):
            if not shutil.which(program):
                raise SystemExit(f"Missing {program}")
        if devices == 2 and not shutil.which("nvidia-smi"):
            raise SystemExit("Missing nvidia-smi for the two-device comparison")
        try:
            print(architectures(torch, devices))
        except (
            RuntimeError,
            ValueError,
            OSError,
            subprocess.CalledProcessError,
        ) as exc:
            raise SystemExit(f"GPU preflight failed: {exc}") from exc


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--devices", type=int, choices=(1, 2))
    args = parser.parse_args()
    main(args.output, args.devices)
