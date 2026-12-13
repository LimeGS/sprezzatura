"""Runtime probes of the CLI installed in this image.

The science service runs inside the CLI image, so these subprocesses use the
image's CLI interpreter; nothing here touches the API host.
"""

from __future__ import annotations

import json
import os
import platform
import shutil
import signal
import subprocess
import time
from pathlib import Path

LASAGNA_PROBE_TIMEOUT = 20
RUNTIME_TTL = 300
_CACHE: dict = {}


def _resolve(path: str | None) -> str | None:
    if not path:
        return None
    return path if os.path.exists(path) or shutil.which(path) else None


def cli_paths() -> tuple[str | None, str | None]:
    """The CLI interpreter and console script inside this image."""
    try:
        from studio_contracts.snapshot import load_contract

        cli = (load_contract().data.get("runtime") or {}).get("cli") or {}
    except (FileNotFoundError, OSError, ValueError):
        cli = {}
    python = os.environ.get("WINDING_FIELD_CLI_PYTHON") or next(iter(cli.get("python_candidates") or []), None)
    console = os.environ.get("WINDING_FIELD_CLI_BIN") or next(iter(cli.get("console_candidates") or []), None)
    return _resolve(python), _resolve(console)


def _gpu_names() -> list[str]:
    smi = shutil.which("nvidia-smi")
    if not smi:
        return []
    try:
        proc = subprocess.run(
            [smi, "--query-gpu=name", "--format=csv,noheader"], capture_output=True, text=True, timeout=5, check=False
        )
    except (OSError, subprocess.SubprocessError):
        return []
    if proc.returncode != 0:
        return []
    return [line.strip() for line in proc.stdout.splitlines() if line.strip()]


TORCH_SCRIPT = """
import json, torch
def usable(device, available):
    if not available:
        return False
    try:
        # The field solver requires float64 norm accumulation, not just allocation.
        return torch.linalg.vector_norm(torch.ones(4, device=device) * 2, dtype=torch.float64).item() == 4
    except Exception:
        return False
print(json.dumps([torch.__version__, usable('cuda', torch.cuda.is_available()),
                  usable('mps', hasattr(torch.backends, 'mps') and torch.backends.mps.is_available())]))
"""


def _torch_state(python: str | None) -> list | None:
    """The CLI runtime's torch build, so a CPU-only wheel never reads as usable CUDA."""
    if not python:
        return None
    try:
        proc = subprocess.run([python, "-c", TORCH_SCRIPT], capture_output=True, text=True, timeout=60, check=False)
        version, cuda, mps = json.loads(proc.stdout) if proc.returncode == 0 else (None, None, None)
    except (OSError, subprocess.SubprocessError, ValueError, TypeError):
        return None
    return None if version is None else [str(version), cuda is True, mps is True]


VC_READER_SCRIPT = (
    "from vc_reader import _reader; from vc_reader.reader.disk_cache import disk_budget; "
    "from winding_field.lasagna_input import LasagnaInput; raise SystemExit(0 if callable(disk_budget) "
    "and getattr(LasagnaInput, 'stream_contract_version', 0) >= 2 else 1)"
)


def _vc_reader_ready(python: str | None) -> bool:
    if not python:
        return False
    try:
        return (
            subprocess.run([python, "-c", VC_READER_SCRIPT], capture_output=True, timeout=20, check=False).returncode
            == 0
        )
    except (OSError, subprocess.SubprocessError):
        return False


CUDA_SLIM_PROBE = """
import json
import os
import numpy as np
from winding_field.flattening import slim_cuda

identity = slim_cuda.identity()
if not (
    os.environ.get("WINDING_SLIM_BACKEND", "cuda") == "cuda"
    and identity["recipe"] == slim_cuda.RECIPE == "cuda-resident-fp64-v1"
    and identity["backend"] == "cuda-resident"
    and identity["precision"] == "float64"
):
    raise SystemExit(1)
vertices = np.array([[0., 0., 0.], [1., 0., .1], [0., 1., .2], [1., 1., 0.]])
faces = np.array([[0, 1, 2], [1, 3, 2]])
solved = slim_cuda.solve(vertices, faces, vertices[:, :2].copy(), iterations=2)
if solved["uv"].dtype != np.float64 or solved["uv"].shape != (len(vertices), 2):
    raise SystemExit(1)
if not np.isfinite(solved['uv']).all() or not np.isfinite(solved['energies']).all():
    raise SystemExit(1)
print(json.dumps(identity))
"""


def _cuda_slim(python: str | None) -> dict | None:
    """A cached, real tiny solve in the CLI environment exercises kernels and cuDSS."""
    if not python:
        return None
    try:
        result = subprocess.run([python, "-I", "-c", CUDA_SLIM_PROBE], capture_output=True, text=True, timeout=60)
        value = json.loads(result.stdout) if result.returncode == 0 else None
    except (OSError, ValueError, subprocess.SubprocessError):
        return None
    return value if isinstance(value, dict) else None


def runtime(refresh: bool = False) -> dict:
    """Interpreter, console, torch/CUDA, vc_reader and GPU inventory of the CLI image (cached)."""
    now = time.monotonic()
    python, console = cli_paths()
    cached = _CACHE.get((python, console))
    if not refresh and cached and now - cached[0] < RUNTIME_TTL:
        return cached[1]
    from studio_contracts.snapshot import load_contract

    value = {
        "runtime_identity": load_contract().data.get("runtime_identity"),
        "python_executable": python,
        "cli_executable": console,
        "torch": _torch_state(python),
        "vc_reader": _vc_reader_ready(python),
        "gpus": _gpu_names(),
        "native_tools": {name: shutil.which(name) for name in ("c++", "cc", "nvcc", "nvidia-smi")},
        "system": platform.system(),
        "machine": platform.machine(),
        "image": os.environ.get("STUDIO_CLI_IMAGE") or None,
        "cuda_slim": _cuda_slim(python),
    }
    _CACHE[(python, console)] = (now, value)
    return value


def flatten_settings(path: str) -> dict:
    """Resolve route flags with the same JSON/YAML reader as the chained CLI export."""
    python, _ = cli_paths()
    if not python:
        raise ValueError("No CLI interpreter to read flattening settings")
    script = """
import json, sys
from winding_field.cli_settings import read_settings
settings = read_settings(sys.argv[1])
print(json.dumps({k: settings[k] for k in ("flattening_method", "flattening_solver", "scope", "stages") if k in settings}))
"""
    result = subprocess.run([python, "-I", "-c", script, path], capture_output=True, text=True, timeout=10)
    if result.returncode:
        raise ValueError("The CLI could not read the chained export settings")
    return json.loads(result.stdout)


LASAGNA_SCRIPT = """
import sys
from winding_field.lasagna import runtime_identity
try:
    runtime_identity(sys.argv[1] or None)
except Exception as error:
    print(str(error)[:2000])
    raise SystemExit(1)
"""


def lasagna(lasagna_python: str | None = None) -> str | None:
    """None when the Lasagna inference runtime is usable, else the reason."""
    python, _ = cli_paths()
    if not python:
        return "No configured CLI Python is available to check Lasagna."
    # Probe identity only: never download checkpoints, open CT, or start inference.
    try:
        with subprocess.Popen(
            [python, "-c", LASAGNA_SCRIPT, lasagna_python or ""],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            start_new_session=os.name == "posix",
        ) as process:
            try:
                output, _ = process.communicate(timeout=LASAGNA_PROBE_TIMEOUT)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                process.communicate()
                return "Lasagna runtime check timed out."
            if process.returncode:
                return output.strip()[:2000] or f"Lasagna runtime check exited with code {process.returncode}."
    except (OSError, subprocess.SubprocessError) as error:
        return f"Cannot check Lasagna runtime: {error}"
    return None


def field_continuation(run: str) -> dict:
    """Effective sweep budget of a bounded field run, checked by the installed CLI."""
    python, _ = cli_paths()
    if not python:
        raise ValueError("The configured CUDA Python runtime is unavailable; no CPU fallback.")
    script = Path(__file__).with_name("continuation_check.py")
    result = subprocess.run(
        [python, str(script), "--run", run], capture_output=True, text=True, timeout=30, check=False
    )
    if result.returncode:
        raise ValueError(result.stderr.strip()[:500] or "Field continuation runtime unavailable.")
    return json.loads(result.stdout)
