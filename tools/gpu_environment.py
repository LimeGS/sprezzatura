"""Check the installed GPU profile without installing or repairing packages."""

import re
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


def main(output: Path) -> None:
    if sys.version_info[:2] != (3, 12) or sys.prefix == sys.base_prefix:
        raise SystemExit("Require an isolated Python 3.12 environment")
    if any(Path(p).resolve().is_relative_to(Path.cwd()) for p in (sys.prefix, output)):
        raise SystemExit("Keep SCIENCE_PYTHON and OUT outside the checkout")

    import torch

    try:
        verify(torch.version.cuda)
    except (metadata.PackageNotFoundError, ValueError) as error:
        raise SystemExit(str(error)) from error
    print(f"Verified GPU package versions for PyTorch CUDA {torch.version.cuda}")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
