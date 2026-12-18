"""Execute isolated component checks or print the exact campaign plan."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import os
import platform
import re
import runpy
import shutil
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CORE = ROOT / "components/core"
STUDIO = ROOT / "studio"
# Shared by installed-science CI and local campaigns. Missing suites must fail
# the candidate, so keep the expected files explicit even in partial checkouts.
FIELD_SUITES = {
    "sdk-rollback": "python/sprezzatura/tests/sdk_rollback.py",
    "field-reference": "python/sprezzatura/tests/native_field.py",
    "field-preconditioners": "python/sprezzatura/tests/native_preconditioners.py",
    "field-schwarz": "python/sprezzatura/tests/native_schwarz.py",
    "field-plan": "python/sprezzatura/tests/native_plan.py",
    "field-relations": "python/sprezzatura/tests/native_relations.py",
    "field-buffers": "python/sprezzatura/tests/native_buffers.py",
    "field-coarse": "python/sprezzatura/tests/native_coarse.py",
    "field-energy": "python/sprezzatura/tests/native_energy.py",
    "field-exact": "python/sprezzatura/tests/native_exact.py",
    "field-blocks": "python/sprezzatura/tests/native_blocks.py",
    "slim-host": "tests/integration/cudss_direct.py",
}
ACTIONS = (
    "test-cpu",
    "test-ct",
    "test-cuda",
    "test-multigpu",
    "test-resume",
    "verify-lean",
    "runtime-check",
    "contract-check",
    "test-studio",
    "e2e",
    "verify",
    "qualify",
)


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


@dataclass(frozen=True)
class Check:
    name: str
    argv: tuple[str, ...]
    cwd: str = "."
    requires: tuple[str, ...] = ()
    backend: str = "cpu"
    missing: tuple[str, ...] = ()


def python_for(name):
    value = os.environ.get(name) or sys.executable
    # Keep the venv symlink instead of resolving to the interpreter base.
    return str(Path(value).absolute()) if "/" in value else shutil.which(value) or value


def plan(action: str, out: Path) -> list[Check]:
    release = action == "qualify"
    verify = release or action == "verify"
    cpu = verify or action == "test-cpu"
    resume = action == "test-resume"
    lean = verify or action == "verify-lean"
    cuda = release or action == "test-cuda"
    studio = verify or action in (
        "test-studio",
        "e2e",
        "runtime-check",
        "contract-check",
    )
    py = sys.executable
    science = python_for("SCIENCE_PYTHON")
    core = python_for("CORE_PYTHON")
    binary = out / "native/sprezzatura-native"
    dist = out / "distributions"
    jobs = []

    def add(name, *argv, cwd=ROOT, requires=(), backend="cpu", inputs=()):
        jobs.append(
            Check(
                name,
                tuple(map(str, argv)),
                str(cwd.relative_to(ROOT)),
                requires,
                backend,
                tuple(i for i in inputs if not os.environ.get(i)),
            )
        )

    def tests(name, interpreter, folder, *args, installed=False, backend="cpu"):
        add(
            name,
            interpreter,
            *(["-I"] if installed else []),
            "-m",
            "pytest",
            "-q",
            *(["-o", "pythonpath="] if installed else []),
            *args,
            "--junitxml",
            out / f"{name}.xml",
            cwd=folder,
            requires=("installed-identity",) if installed else (),
            backend=backend,
        )

    if verify:
        add("fast", py, "tools/repo/check.py", "check-fast")
        add("catalog", py, "tools/repo/catalog.py", "--check")
    if cpu or resume or lean:
        add("native", "bash", "tests/scripts/native.sh", out / "native")
    if cpu:
        reference = ["--core", os.environ["CORE"]] if os.environ.get("CORE") else []
        add(
            "pcg",
            *(
                [core, "tools/oracles/oracle.py"]
                if reference
                else ["bash", "tools/oracles/run.sh", "oracle"]
            ),
            "--native",
            binary,
            *reference,
            requires=("native",),
            inputs=("CORE",) if verify else (),
        )
        add(
            "schwarz",
            *(
                [core, "tools/oracles/schwarz_oracle.py"]
                if reference
                else ["bash", "tools/oracles/run.sh", "schwarz_oracle"]
            ),
            binary,
            *reference,
            requires=("native",),
            inputs=("CORE",) if verify else (),
        )
    ct = cpu or studio or resume or action == "test-ct"
    build_dir = out / "ct"
    if ct:
        add(
            "ct-configure",
            "cmake",
            "-S",
            ".",
            "-B",
            build_dir,
            "-DWF_CT=ON",
            "-DWF_WORKFLOW=ON",
            "-DWF_NN=ON",
            "-DWF_QUAL=ON",
            "-DWF_GEOMETRY=ON",
            "-DWF_WERROR=ON",
            "-DWF_STRICT_CONVERSIONS=ON",
            "-DWF_FUZZ=ON",
            "-DCMAKE_BUILD_TYPE=Release",
            "-DBUILD_TESTING=ON",
        )
        add(
            "ct-build",
            "cmake",
            "--build",
            build_dir,
            "--parallel",
            "3",
            requires=("ct-configure",),
        )
        add(
            "ct-native",
            "ctest",
            "--test-dir",
            build_dir,
            "--output-on-failure",
            "--no-tests=error",
            "--output-junit",
            out / "ct-native.xml",
            requires=("ct-build",),
        )
    if cpu or action == "test-ct":
        add(
            "ridge-contact",
            build_dir / "native_inference_chain",
            build_dir / "sprezzatura-nn",
            "--qualify-ridge",
            requires=("ct-build",),
        )
        add(
            "installed-identity",
            "env",
            f"PYTHON={science}",
            "bash",
            "tools/qualification/installed_identity.sh",
            "--root",
            ROOT,
        )
        suffix = "dylib" if sys.platform == "darwin" else "so"
        add(
            "ct-sampling",
            "env",
            "SPREZZATURA_LIBRARY=" + str(build_dir / f"libsprezzatura.{suffix}"),
            science,
            "-I",
            "python/sprezzatura/tests/native_ct.py",
            build_dir / f"libwf_ct.{suffix}",
            requires=("ct-native", "installed-identity"),
        )
        for name, script, target in (
            (
                "fibre-adapter",
                "tests/integration/pinned_fibre_oracle.py",
                "sprezzatura-nn",
            ),
            (
                "ct-zarr",
                "tests/integration/native_zarr.py",
                "engine/tests/workflow_arrays_test",
            ),
            ("grid-reference", "python/sprezzatura/tests/native_grid.py", "grid_test"),
        ):
            add(
                name,
                science,
                "-I",
                script,
                build_dir / target,
                requires=("ct-native", "installed-identity"),
            )
    if cpu:
        for job, script in FIELD_SUITES.items():
            add(
                job, science, "-I", script, requires=("ct-native", "installed-identity")
            )
        add(
            "amg-native",
            "bash",
            "tools/oracles/run.sh",
            "amg_oracle",
            binary,
            requires=("native",),
        )
        add(
            "amg",
            science,
            "-I",
            "tools/oracles/amg_oracle.py",
            binary,
            requires=("native", "installed-identity"),
        )
        tests("core-cpu", core, CORE, "--cov=src", "--cov-report=term-missing")
        add(
            "profiles",
            py,
            "python/sprezzatura/tests/sdk_profile.py",
            "--output",
            out / "profiles",
            *(["--bare-runtime"] if release else []),
            requires=("native", "ct-build"),
        )
    if resume:
        tests(
            "core-resume",
            core,
            CORE,
            "tests/test_schwarz_restart_contract.py",
            "tests/test_block_coarse.py",
            "tests/test_field_store.py",
        )
    if cpu or lean:
        add(
            "precision",
            core,
            "benchmarks/winding/schwarz_precision.py",
            "--device",
            "cpu",
            "--warmups",
            "1",
            "--repeats",
            "1",
            "--threads",
            "1",
            cwd=CORE,
        )
    if lean or studio:
        reference_args = ["--with-reference"] if lean else []
        add(
            "packages",
            "env",
            f"PYTHON={py}",
            "bash",
            "tools/packaging/packages.sh",
            *reference_args,
            dist,
        )
    if lean:
        add(
            "native-certificate",
            "make",
            "-f",
            "tools/qualification/native_certificate.mk",
            f"BUILD={binary.parent}",
            f"BINARY={binary}",
            "all",
            "test",
            requires=("native",),
        )
        add("proofs", "lake", "--wfail", "build", cwd=CORE / "lean-verification")
        add(
            "axioms",
            core,
            "lean-verification/scripts/check_axioms.py",
            cwd=CORE,
            requires=("proofs",),
        )
        bridges = ["lean-verification/bridge"]
        if not cpu:
            bridges += [
                "tests/test_fibre_selection.py",
                "tests/test_block_exterior_residual.py",
                "tests/test_schwarz_restart_contract.py",
                "benchmarks/winding/test_schwarz_precision.py",
                "benchmarks/winding/test_compare_schwarz_tiles.py",
            ]
        tests("bridges", core, CORE, *bridges)
        for kind in ("wheel", "sdist"):
            add(
                "lean-" + kind,
                core,
                "-I",
                __file__,
                "installed-proof",
                kind,
                dist,
                binary,
                requires=("proofs", "packages", "native", "native-certificate"),
            )
    if studio:
        web = STUDIO / "apps/web"
        add(
            "isolated-products",
            "env",
            f"PYTHON={py}",
            "bash",
            "tools/qualification/isolated_products.sh",
            dist,
            *reference_args,
            requires=("packages",),
        )
        add(
            "worker-image",
            "docker",
            "compose",
            "-f",
            "studio/docker-compose.yml",
            "config",
            "-q",
        )
        add(
            "studio-install",
            "uv",
            "sync",
            "--frozen",
            "--extra",
            "test",
            "--extra",
            "dev",
            cwd=STUDIO,
        )
        add(
            "studio",
            "env",
            "STUDIO_TEST_ENGINE=" + str(build_dir / "sprezzatura"),
            "PYTHONPATH=",
            STUDIO / ".venv/bin/python",
            "-m",
            "pytest",
            "-q",
            "--tb=short",
            "--junitxml",
            out / "studio.xml",
            cwd=STUDIO,
            requires=("studio-install", "ct-build"),
        )
        add("web-install", "npm", "ci", "--no-audit", "--no-fund", cwd=web)
        add("web-build", "npm", "run", "build", cwd=web, requires=("web-install",))
        browser = action == "e2e" or verify
        if browser:
            add(
                "chromium",
                "npx",
                "--no-install",
                "playwright",
                "install",
                "chromium",
                cwd=web,
                requires=("web-install",),
            )
        add(
            "browser" if browser else "mcp",
            "bash",
            "tools/ci/native_studio.sh",
            build_dir / "sprezzatura",
            *([] if browser else ["--api-only"]),
            requires=("studio-install", "ct-build")
            + (("web-build", "chromium") if browser else ()),
        )
    for multi, enabled in ((False, cuda), (True, action == "test-multigpu" or release)):
        if enabled:
            name = "gpu-multi" if multi else "gpu-single"
            add(
                name,
                "env",
                "GPU_PROFILE=extended",
                "OUT=" + str(out / name),
                "RUNNER_TEMP=" + str(out),
                "bash",
                "tools/ci/ci_gpu.sh",
                git("rev-parse", "HEAD"),
                str(multi).lower(),
                backend="cuda",
            )
    if release:
        evidence = Path(os.environ.get("QUALIFICATION_EVIDENCE") or ROOT / "records")
        add(
            "matrix",
            py,
            "-I",
            __file__,
            "check-matrix",
            evidence.resolve(),
            backend="release",
        )
    return jobs


def installed_proof(kind, dist, binary):
    """Build clean verifier environments, requiring installation of each artifact."""
    pattern = {"wheel": "*.whl", "sdist": "*.tar.gz"}[kind]
    (artifact,) = (Path(dist) / "core").glob(pattern)
    index = json.loads((Path(dist) / "packages.json").read_bytes())
    if digest(artifact) != index["core"]["artifacts"][artifact.name]["sha256"]:
        raise ValueError("distribution checksum mismatch")
    with tempfile.TemporaryDirectory() as temp:
        env = Path(temp) / "env"
        interpreter = env / "bin/python"
        subprocess.run([sys.executable, "-m", "venv", env], check=True)
        subprocess.run(
            [interpreter, "-I", "-m", "pip", "install", "--no-cache-dir", artifact],
            cwd=temp,
            check=True,
        )
        subprocess.run(
            [interpreter, "-I", CORE / "tools/smoke_installed_certification.py"],
            cwd=temp,
            check=True,
        )
        checker = Path(binary).with_name("native_certificate")
        subprocess.run(
            [checker, binary, "--historical-core", env], cwd=temp, check=True
        )


# (CUDA workers, starting sweep, ending sweep). The last two share a journal.
_GPU_TRIALS = ((1, 0, 3), (2, 0, 3), (1, 0, 1), (2, 1, 3))
_GPU_SHAPE = (20, 16, 16)
_GPU_CHUNK = 8


def gpu_inventory(torch):
    """Match visible CUDA ordinals to separate physical boards, excluding MIG slices."""
    from uuid import UUID

    if not torch.version.cuda or torch.cuda.device_count() < 2:
        raise RuntimeError("two visible CUDA GPUs required")
    physical = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=uuid", "--format=csv,noheader"], text=True
    )
    boards = {UUID(line.strip().removeprefix("GPU-")) for line in physical.splitlines()}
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


def valid_multigpu(report, head):
    """Reject exit-only checks and incomplete or contradictory hardware receipts."""

    def sha(value):
        return (
            isinstance(value, str)
            and len(value) == 64
            and all(c in "0123456789abcdef" for c in value)
        )

    try:
        devices = report["devices"]
        trials = report["trials"]
        if not (
            report["candidate"] == head
            and isinstance(report["cuda"], str)
            and report["cuda"].strip()
            and isinstance(report["torch"], str)
            and report["torch"].strip()
            and set(devices) == {"cuda:0", "cuda:1"}
            and all(
                isinstance(item["model"], str) and item["model"].strip()
                for item in devices.values()
            )
            and all(sha(item["uuid_sha256"]) for item in devices.values())
            and len({item["uuid_sha256"] for item in devices.values()}) == 2
            and isinstance(trials, list)
            and len(trials) == len(_GPU_TRIALS)
            and sha(report["field_sha256"])
            and sha(trials[2]["end_checkpoint"])
            and trials[2]["end_checkpoint"] == trials[3]["start_checkpoint"]
        ):
            return False
        blocks = math.prod(math.ceil(n / _GPU_CHUNK) for n in _GPU_SHAPE)
        for row, (width, first, last) in zip(trials, _GPU_TRIALS, strict=True):
            used = {f"cuda:{i}" for i in range(width)}
            solves, peaks = row["solves"], row["peak_allocated_bytes"]
            if not (
                sha(row["start_checkpoint"])
                and sha(row["end_checkpoint"])
                and row["start_checkpoint"] != row["end_checkpoint"]
                and all(type(s) is int for s in row["sweeps"])
                and row["sweeps"] == list(range(first, last + 1))
                and row["status"]
                == ("CHECKPOINTED_STOP" if last == 1 else "SWEEP_BUDGET_REACHED")
                and row["local_solves_converged"] is True
                and set(solves) == set(peaks) == used
                and all(
                    type(n) is int and n > 0
                    for n in (*solves.values(), *peaks.values())
                )
                and sum(solves.values()) == (last - first) * blocks
                and sha(row["field_sha256"])
                and (last < 3 or row["field_sha256"] == report["field_sha256"])
                and type(row["elapsed"]) in (float, int)
                and math.isfinite(row["elapsed"])
                and row["elapsed"] > 0
            ):
                return False
        return True
    except (KeyError, TypeError, AttributeError, ValueError, OverflowError):
        return False


def compare_gpus():
    """Compare the same Core colour batches on one, two and resumed CUDA devices."""
    from itertools import count
    from threading import Barrier
    from unittest.mock import patch

    sources = runpy.run_path(str(ROOT / "tools/repo/sources.py"))
    sources["export_core_reference"](CORE)
    sys.pycache_prefix = None
    sys.dont_write_bytecode = True
    sys.path[:0] = [str(CORE / "src"), str(CORE / "tests")]
    import block_solver
    import numpy as np
    import test_block_coarse as fixture
    import torch

    head = git("rev-parse", "HEAD")
    if git("status", "--porcelain"):
        raise RuntimeError("multi-GPU evidence requires a clean checkout")
    devices = gpu_inventory(torch)
    trials = []
    solve_field = block_solver.solve_field
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        base = fixture.problem(root, shape=_GPU_SHAPE, pairs=False)
        for width, first, last in _GPU_TRIALS:
            selected = list(devices)[:width]
            seen = []
            events = []
            starts = count()
            ready = Barrier(width, timeout=30) if width == 2 else None

            def recorded(*args, seen=seen, starts=starts, ready=ready, **kwargs):
                # The first two-block colour includes a serial warm-up. Start
                # the next colour together so one thread cannot drain the pool.
                if ready is not None and next(starts) in (2, 3):
                    ready.wait()
                field, report = solve_field(*args, **kwargs)
                if (
                    str(field.device) != kwargs["device"]
                    or field.dtype != torch.float64
                ):
                    raise RuntimeError("wrong device or precision in local solve")
                seen.append(str(field.device))
                return field, report

            def boundary(event, events=events, last=last):
                events.append((event.sweep, event.snapshot.checkpoint_sha256))
                return last == 1 and event.sweep == 1

            for dev in selected:
                torch.cuda.synchronize(dev)
                torch.cuda.reset_peak_memory_stats(dev)
            start = time.monotonic()
            folder = root / ("split" if first or last < 3 else str(width))
            with patch.object(block_solver, "solve_field", recorded):
                result = fixture.run(
                    folder,
                    base,
                    _GPU_CHUNK,
                    sweeps=3,
                    resume=bool(first),
                    on_sweep=boundary,
                    device=selected[0],
                    local_workers=width,
                    local_devices=selected,
                    **fixture.COLOURED,
                )
            for dev in selected:
                torch.cuda.synchronize(dev)
            elapsed = time.monotonic() - start
            field, meta = fixture.field(folder)
            if (
                len(result["completed_sweeps"]) != last
                or len(meta["progress"]["completed_sweeps"]) != last
                or not events
                or events[-1][1] != digest(folder / "CHECKPOINT.json")
                or field.shape != _GPU_SHAPE
                or field.dtype != np.float64
                or not np.isfinite(field).all()
            ):
                raise RuntimeError("invalid published sweep or decoded GPU field")
            trials.append(
                {
                    "elapsed": elapsed,
                    "status": result["status"],
                    "local_solves_converged": result["local_solves_converged"],
                    "sweeps": [event[0] for event in events],
                    "start_checkpoint": events[0][1],
                    "end_checkpoint": events[-1][1],
                    "field_sha256": hashlib.sha256(field.tobytes()).hexdigest(),
                    "solves": Counter(seen),
                    "peak_allocated_bytes": {
                        dev: torch.cuda.max_memory_allocated(dev) for dev in selected
                    },
                }
            )
    if not sources["verify_core_reference"](CORE):
        raise ValueError("missing Core reference after GPU comparison")
    if head != git("rev-parse", "HEAD") or git("status", "--porcelain"):
        raise RuntimeError("checkout changed during GPU comparison")
    report = {
        "candidate": head,
        "devices": devices,
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "trials": trials,
        "field_sha256": trials[0]["field_sha256"],
    }
    if not valid_multigpu(report, head):
        raise ValueError(f"multi-GPU execution or field mismatch: {report}")
    print(json.dumps(report))


def _unique_fields(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate evidence field")
    return result


def _valid_multigpu_job(receipt, path, folder, artifacts, head):
    """Require the successful campaign job and the exact log it measured."""
    log = path.with_name("multigpu.log")
    if not (
        receipt.get("name") == "multigpu"
        and receipt.get("backend") == "multi-gpu"
        and type(receipt.get("exit")) is int
        and receipt["exit"] == 0
        and receipt.get("log") == log.name
        and log.is_file()
        and log.resolve() == log
        and valid_multigpu(receipt.get("measurement"), head)
    ):
        return False
    try:
        raw = log.read_bytes()
        if not (
            hashlib.sha256(raw).hexdigest()
            == receipt.get("sha256")
            == artifacts.get(str(log.relative_to(folder)))
        ):
            return False
        measured = json.loads(raw, object_pairs_hook=_unique_fields)
        # JSON serialization distinguishes true from 1 and false from 0.
        return json.dumps(measured, sort_keys=True, allow_nan=False) == json.dumps(
            receipt["measurement"], sort_keys=True, allow_nan=False
        )
    except (OSError, ValueError):
        return False


def valid_artifacts(folder: Path, artifacts, *, check: str, head: str) -> bool:
    if not isinstance(artifacts, dict) or not artifacts:
        return False
    matched = False
    for name, expected in artifacts.items():
        path = folder / name
        if (
            Path(name).is_absolute()
            or ".." in Path(name).parts
            or not path.is_file()
            or path.resolve() != path
            or not path.stat().st_size
        ):
            return False
        if path.suffix.lower() != ".json":
            if digest(path) != expected:
                return False
            continue
        # Parse the same bytes whose hash was checked. Other results and
        # logs may accompany the receipt without establishing a verdict.
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != expected:
            return False
        try:
            receipt = json.loads(raw, object_pairs_hook=_unique_fields)
        except ValueError:
            return False
        if isinstance(receipt, dict) and receipt.get("check") == check:
            if receipt.get("candidate") != head or receipt.get("status") != "PASS":
                return False
            if check == "multigpu" and not _valid_multigpu_job(
                receipt, path, folder, artifacts, head
            ):
                return False
            matched = True
    return matched


def current_runtime(contract: dict, lock: Path, head: str, trees: dict) -> bool:
    """Bind the deployed Studio inventory to the release being assessed."""
    try:
        runtime = json.loads(lock.read_bytes(), object_pairs_hook=_unique_fields)
        return (
            isinstance(runtime, dict)
            and contract["runtime_identity"] == runtime
            and runtime["revision"] == head
            and runtime["variant"] == "cuda"
            and runtime["contract_digest"] == contract["contract_digest"]
            and all(runtime[name]["source_tree"] == trees[name] for name in trees)
        )
    except (OSError, ValueError, KeyError, TypeError):
        return False


def _product_path(folder: Path, name: str) -> Path:
    path = folder / name
    if (
        Path(name).is_absolute()
        or ".." in Path(name).parts
        or Path(name).as_posix() != name
        or path.resolve(strict=True) != path
        or not path.is_file()
        or not path.stat().st_size
    ):
        raise ValueError("invalid operation evidence path")
    return path


def _operation_document(folder, reference):
    name = reference["path"]
    path = _product_path(folder, name)
    if path.suffix != ".json" or path.stat().st_size > 16 << 20:
        raise ValueError("invalid operation evidence document")
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != reference["sha256"]:
        raise ValueError("operation evidence digest mismatch")
    document = json.loads(raw, object_pairs_hook=_unique_fields)
    if not isinstance(document, dict):
        raise TypeError("operation evidence must be an object")
    return document


_OPERATION_CHECKS = ROOT / "records/operation-checks.json"
_CONTROL_FILES = {
    "state.json",
    "compatibility.csv",
    "compatibility-59.csv",
    "operation-checks.json",
    "cli-contract.snapshot.json",
    "runtime.lock.json",
    "coverage-matrix.csv",
    "workflow-inventory.json",
    "runtime-capabilities.json",
    "host-routes-60.json",
}


def _incomplete_operation(document, *, keyed=False):
    """Reject host observations even when extracted from a report and renamed."""
    if isinstance(document, list):
        return any(map(_incomplete_operation, document))
    if not isinstance(document, dict):
        return False
    if (
        "profile_checks_passed" in document
        or {"cli", "dispatch", "endpoint"} <= document.keys()
        or {"group", "rows", "inventory"} <= document.keys()
        or {"operation_id", "host_path", "status"} <= document.keys()
        or {"record_sha256", "workspace_sha256"} <= document.keys()
    ):
        return True
    status = str(document.get("status", "")).strip().upper()
    if (
        str(document.get("kind", "")).strip().upper()
        in ("CHECKPOINT", "FILE_CHANGE", "RESPONSE", "ROUTE", "CLASSIFICATION")
        or status.endswith("_DIAGNOSTIC")
        or status
        in (
            "HOST_CHECKS_PASSED",
            "ROUTE_ONLY",
            "CLASSIFICATION_ONLY",
            "INCONCLUSIVE",
            "PENDING",
            "UNVERIFIED",
            "PAUSED",
            "RUNNING",
            "SWEEP_BUDGET_REACHED",
            "CHECKPOINTED_STOP",
            "PARTIAL",
            "INCOMPLETE",
            "RESOURCE_UNAVAILABLE",
            "NATIVE_FINISHED_PENDING_QUALITY_VALIDATION",
            "NOT_EVALUATED",
            "UNMEASURED",
            "ERROR",
            "NOT_RUN",
            "BLOCKED",
            "FAIL",
            "FAILED",
            "SKIP",
            "SKIPPED",
            "CANCELLED",
        )
        or document.get("skipped", False) is not False
        or document.get("fallback", False) is not False
        or document.get("delivery_verified", True) is not True
        or (
            "requested_backend" in document
            and "backend" in document
            and document["requested_backend"] != document["backend"]
        )
    ):
        return True
    checks = document.get("checks")
    if isinstance(checks, (dict, list)):
        for check in checks.values() if isinstance(checks, dict) else checks:
            if isinstance(check, str):
                if check.strip().upper() != "PASS":
                    return True
            elif check is False or check is None or _incomplete_operation(check):
                return True
    # Follow the current assessment only. A successful restart may contain
    # a history of earlier pauses. Collections can also use operation IDs.
    if keyed:
        return any(map(_incomplete_operation, document.values()))
    for key in ("observed", "product", "result", "response", "assessment"):
        if key in document and _incomplete_operation(document[key]):
            return True
    return any(
        _incomplete_operation(document[key], keyed=True)
        for key in ("operations", "rows", "extensions", "results")
        if key in document
    )


def _operation_products(folder, products, reserved, metadata, used):
    """Control files and another attempt's outputs cannot serve as the scientific result."""
    identities = set()
    for name, expected in products.items():
        path = _product_path(folder, name)
        stat = path.stat()
        identity = stat.st_dev, stat.st_ino
        if (
            name in reserved
            or path.name in _CONTROL_FILES
            or expected in metadata
            or identity in used
            or identity in identities
        ):
            raise ValueError("reused or invalid operation product")
        raw = path.read_bytes() if stat.st_size <= 16 << 20 else None
        if (
            hashlib.sha256(raw).hexdigest() if raw is not None else digest(path)
        ) != expected:
            raise ValueError("operation product changed")
        # Also reject renamed host reports and unregistered control documents.
        if raw is not None:
            try:
                data = json.loads(raw, object_pairs_hook=_unique_fields)
            except (json.JSONDecodeError, UnicodeDecodeError):
                data = None
            if _incomplete_operation(data):
                raise ValueError("incomplete operation or host observation")
            if isinstance(data, dict) and (
                str(data.get("schema", "")).startswith(
                    (
                        "sprezzatura-operation-",
                        "sprezzatura-host-operation-",
                        "winding-field-studio/cli-contract",
                    )
                )
                or {"campaign", "checks", "integrated_candidate"} <= data.keys()
                or {"image_id", "contract_digest", "revision"} <= data.keys()
            ):
                raise ValueError("campaign metadata cannot be an operation product")
        identities.add(identity)
    return identities


def _operation_evidence(folder, state, contract, rows, head, raw_matrix, raw_contract):
    """A PASS cell needs an execution, its bytes and a separate check of those bytes."""
    claims = {
        row["operation_id"]
        for row in rows
        if "PASS" in (row["C_execution"], row["C_science"])
    }
    if not claims:
        return []
    invalid = (OSError, RuntimeError, ValueError, KeyError, TypeError, RecursionError)
    try:
        with (ROOT / "records/compatibility.csv").open(newline="") as stream:
            reviewed = list(csv.DictReader(stream))
        commands = {row["operation_id"]: row["host_path"] for row in reviewed}
        required = json.loads(
            _OPERATION_CHECKS.read_bytes(), object_pairs_hook=_unique_fields
        )
        deployed = {
            op["operation_id"]: " ".join(op["invocation"]) or op["module"]
            for op in contract["operations"]
        }
        runtime = contract["runtime_identity"]
        index = state["operation_evidence"]
        receipts = index["receipts"]
        campaign = state["campaign"]
        lock = (STUDIO / "deploy/candidate/runtime.lock.json").read_bytes()
        if not (
            isinstance(campaign, str)
            and campaign.strip()
            and isinstance(receipts, dict)
            and set(receipts) == claims
            and {row["operation_id"] for row in rows} == set(commands)
            and commands == deployed
            and isinstance(required, dict)
            and set(required) == set(commands)
            and len(set(required.values())) == len(commands)
            and {row["host_digest"] for row in reviewed}
            == {contract["contract_digest"]}
            and index["matrix_sha256"] == hashlib.sha256(raw_matrix).hexdigest()
            and index["contract_sha256"] == hashlib.sha256(raw_contract).hexdigest()
            and index["runtime_sha256"] == hashlib.sha256(lock).hexdigest()
            and json.loads(lock, object_pairs_hook=_unique_fields) == runtime
            and re.fullmatch("sha256:[0-9a-f]{64}", runtime["image_id"])
        ):
            raise ValueError("invalid operation evidence inventory")
    except invalid:
        return ["missing or inconsistent operation evidence inventory"]

    gaps = []
    attempts = set()
    used = set()
    reserved = set()
    metadata = {
        index["runtime_sha256"],
        index["matrix_sha256"],
        index["contract_sha256"],
        digest(folder / "state.json"),
        digest(_OPERATION_CHECKS),
        digest(ROOT / "records/compatibility.csv"),
        digest(ROOT / "records/compatibility-59.csv"),
        digest(ROOT / "records/evidence/host-routes-60.json"),
    }
    for check in state["checks"].values():
        artifacts = check.get("artifacts") if isinstance(check, dict) else None
        if isinstance(artifacts, dict):
            reserved.update(artifacts)
            metadata.update(
                value for value in artifacts.values() if isinstance(value, str)
            )
    # Reserve all receipts before processing the first product. File order
    # cannot determine whether another operation's receipt is admissible.
    jobs = {}
    for operation in sorted(claims):
        try:
            reference = receipts[operation]
            job = _operation_document(folder, reference)
            for document in (reference, job["assessment"]):
                reserved.add(document["path"])
                metadata.add(document["sha256"])
            jobs[operation] = job
        except invalid:
            gaps.append(f"{operation}:invalid operation evidence")
    for operation, job in jobs.items():
        try:
            products = job["products"]
            attempt = job["attempt"]
            binding = {
                "operation_id": operation,
                "candidate": head,
                "campaign": campaign,
                "attempt": attempt,
                "image_id": runtime["image_id"],
                "contract_digest": contract["contract_digest"],
                "runtime_sha256": index["runtime_sha256"],
                "command": commands[operation],
                "backend": job["backend"],
                "status": "PASS",
                "products": products,
            }
            if not (
                isinstance(attempt, str)
                and attempt.strip()
                and attempt not in attempts
                and job["schema"] == "sprezzatura-operation-execution-v1"
                and not _incomplete_operation(job)
                and all(job[key] == value for key, value in binding.items())
                and type(job["exit"]) is int
                and job["exit"] == 0
                and job["skipped"] is False
                and job["fallback"] is False
                and isinstance(job["backend"], str)
                and job["backend"].strip()
                and job["backend"] == job["requested_backend"]
                and isinstance(products, dict)
                and products
            ):
                raise ValueError("unverified operation execution")
            identities = _operation_products(folder, products, reserved, metadata, used)
            verdict = _operation_document(folder, job["assessment"])
            checks = verdict["checks"]
            if not (
                verdict["schema"] == "sprezzatura-operation-assessment-v1"
                and not _incomplete_operation(verdict)
                and all(verdict[key] == value for key, value in binding.items())
                and verdict["reopened"] is True
                and verdict["skipped"] is False
                and isinstance(checks, dict)
                and checks.get(required[operation]) == "PASS"
                and all(
                    name.strip() and result == "PASS" for name, result in checks.items()
                )
            ):
                raise ValueError("missing scientific assessment")
            attempts.add(attempt)
            used.update(identities)
        except invalid:
            gaps.append(f"{operation}:invalid operation evidence")
    return gaps


def candidate_trees(head: str) -> dict[str, str]:
    paths = {
        "engine": "engine",
        "application": "apps/native",
        "studio": "studio",
    }
    core = runpy.run_path(str(ROOT / "tools/repo/sources.py"))["core_tree"](ROOT, head)
    return {"core": core} | dict(
        zip(
            paths,
            git(
                "rev-parse", *(f"{head}:{path}" for path in paths.values())
            ).splitlines(),
            strict=True,
        )
    )


def matrix_gaps(folder: Path) -> list[str]:
    """The maintained release inventory must cover the current candidate."""
    folder = folder.resolve()
    try:
        state = json.loads(
            (folder / "state.json").read_bytes(), object_pairs_hook=_unique_fields
        )
    except ValueError:
        return ["invalid campaign state"]
    columns = ("C_contract", "C_UI_API_MCP", "C_execution", "C_science")
    raw_matrix = (folder / "compatibility.csv").read_bytes()
    with io.StringIO(raw_matrix.decode("utf-8"), newline="") as stream:
        reader = csv.DictReader(stream)
        headers = reader.fieldnames or []
        if len(headers) != len(set(headers)) or not {"operation_id", *columns} <= set(
            headers
        ):
            return ["invalid Studio matrix headers"]
        rows = list(reader)
    if any(None in row or None in row.values() for row in rows):
        return ["invalid Studio matrix row width"]
    gaps = [
        f"{row['operation_id']}:{key}"
        for row in rows
        for key in columns
        if row[key] != "PASS"
    ]
    identity = STUDIO / "deploy/candidate/cli-contract.snapshot.json"
    try:
        raw_contract = identity.read_bytes() if identity.is_file() else b"{}"
        installed = json.loads(raw_contract, object_pairs_hook=_unique_fields)
    except ValueError:
        return ["invalid Studio contract"]
    if not isinstance(installed, dict):
        return ["invalid Studio contract"]
    operations = installed.get("operations", [])
    if not isinstance(operations, list) or any(
        not isinstance(row, dict) or not isinstance(row.get("operation_id"), str)
        for row in operations
    ):
        return ["invalid Studio contract"]
    ids = {r["operation_id"] for r in rows}
    if (
        not ids
        or not all(name and name.strip() for name in ids)
        or len(ids) != len(rows)
        or len(ids) != len(operations)
        or ids != {r["operation_id"] for r in operations}
    ):
        gaps.append("incomplete Studio inventory")
    candidate = state["integrated_candidate"]
    head = git("rev-parse", "HEAD")
    if candidate.get("monorepo") != head:
        gaps.append("monorepo revision changed")
    current = candidate_trees(head)
    if candidate["component_trees"] != current:
        gaps.append("component trees changed")
    if identity.is_file() and not current_runtime(
        installed, identity.with_name("runtime.lock.json"), head, current
    ):
        gaps.append("Studio runtime does not match candidate")
    gaps.extend(
        _operation_evidence(
            folder, state, installed, rows, head, raw_matrix, raw_contract
        )
    )
    for name in (
        "real-scroll-qualification",
        "macos-arm64",
        "playwright-oidc-stack",
        "gpu-slim-hardware",
        "multigpu",
    ):
        item = state["checks"].get(name, {})
        if (
            item.get("status") != "PASS"
            or item.get("revision") != head
            or not valid_artifacts(folder, item.get("artifacts"), check=name, head=head)
        ):
            gaps.append(name)
    if state["phase"] != "P12":
        gaps.append("first open phase " + state["phase"])
    return gaps


def junit_status(path, skipped=None):
    """Accept the flat test suites written by pytest, with complete counters."""
    root = ET.parse(path).getroot()
    if root.tag == "testsuite":
        suites = [root]
    elif root.tag == "testsuites" and len(root):
        suites = list(root)
    else:
        return "FAIL"
    totals = Counter()
    for suite in suites:
        if suite.tag != "testsuite" or any(
            item.tag not in {"testcase", "properties", "system-out", "system-err"}
            for item in suite
        ):
            return "FAIL"
        cases = suite.findall("testcase")
        counts = {
            "tests": len(cases),
            "errors": len(suite.findall("testcase/error")),
            "failures": len(suite.findall("testcase/failure")),
            "skipped": len(suite.findall("testcase/skipped")),
        }
        if (
            not cases
            or any(
                child.tag
                not in {
                    "error",
                    "failure",
                    "skipped",
                    "properties",
                    "system-out",
                    "system-err",
                }
                for case in cases
                for child in case
            )
            or counts["errors"]
            or counts["failures"]
            or any(suite.get(key) != str(count) for key, count in counts.items())
        ):
            return "FAIL"
        totals.update(counts)
        if skipped is not None:
            for case in cases:
                reason = case.find("skipped")
                if reason is not None:
                    skipped.append(
                        {
                            "classname": case.get("classname"),
                            "name": case.get("name"),
                            "reason": reason.get("message"),
                        }
                    )
    if any(
        key in root.attrib and root.get(key) != str(value)
        for key, value in totals.items()
    ):
        return "FAIL"
    return "INCONCLUSIVE" if totals["skipped"] else "PASS"


def reference_status(assessment, backend, exit_code):
    if backend == "cpu":
        passed = exit_code == 0 and assessment["status"] == assessment["cpu"] == "PASS"
    else:
        # The verifier reports exit 2 when just the optional historical control
        # remains open. Keep that verdict distinct from CPU + CUDA acceptance.
        historical_only = (
            exit_code == 2
            and assessment.get("status")
            == assessment.get("full_comparison")
            == "INCONCLUSIVE"
            and assessment.get("historical_slim") == "NOT_RUN"
            and assessment.get("outstanding") == ["historical native SLIM golden"]
        )
        passed = assessment.get("candidate_comparison") == assessment.get(
            "cpu"
        ) == assessment.get("cuda") == "PASS" and (
            historical_only
            or (
                exit_code == 0
                and assessment["status"] == "PASS"
                and not assessment.get("outstanding")
            )
        )
    return "PASS" if passed else "INCONCLUSIVE"


def execute(check: Check, out: Path, prior: dict, candidate: str):
    record = asdict(check)
    record["fingerprint"] = hashlib.sha256(
        json.dumps([candidate, record], sort_keys=True).encode()
    ).hexdigest()
    unmet = [name for name in check.requires if prior[name]["status"] != "PASS"]
    if check.name in ("gpu-single", "gpu-multi"):
        allowed = {f"{candidate}:0,1"}
        if check.name == "gpu-single":
            allowed.add(f"{candidate}:0")
        if os.environ.get("SPREZZATURA_GPU_AUTHORIZATION") not in allowed:
            unmet.append("SPREZZATURA_GPU_AUTHORIZATION")
    if check.missing or unmet:
        return record | {"status": "BLOCKED", "unmet": unmet}
    log = out / f"{check.name}.log"
    env = os.environ.copy()
    env.update(
        PYTHONDONTWRITEBYTECODE="1",
        WINDING_FLATBOI_OFFLINE="1",
        COVERAGE_FILE=str(out / ".coverage"),
    )
    for variable in (
        "PYTHONPYCACHEPREFIX",
        "WF_CUDA_LIBRARY",
        "WF_GEOMETRY_LIBRARY",
        "WF_QUAL_LIBRARY",
        "PYTEST_ADDOPTS",
        "PYTEST_PLUGINS",
        "PYTEST_DISABLE_PLUGIN_AUTOLOAD",
        "WINDING_SLIM_BACKEND",
        "WINDING_FLATBOI_APP_RUN",
        "WINDING_REQUIRE_FLATBOI",
        "MATRIX_NATIVE_APP",
        "MATRIX_NATIVE_RECIPE",
    ):
        env.pop(variable, None)
    env["WINDING_FLATBOI_CACHE"] = str(out / "empty-historical-cache")
    if check.name == "native-crops":
        suffix = "dylib" if sys.platform == "darwin" else "so"
        for kernel in ("geometry", "qual"):
            env[f"WF_{kernel.upper()}_LIBRARY"] = str(
                out / "ct" / f"libwf_{kernel}.{suffix}"
            )
    if check.name in ("profiles", "studio") or check.name in FIELD_SUITES:
        lib = "libwf_solver.dylib" if sys.platform == "darwin" else "libwf_solver.so"
        env["WF_SOLVER_LIBRARY"] = str(out / "ct" / lib)
    elif check.name in ("cuda-field", "cuda-field-multi", "cuda-notebook"):
        env["WF_SOLVER_LIBRARY"] = str(out / "field-cuda/libwf_solver.so")
        env["WF_CUDA_LIBRARY"] = str(out / "field-cuda/libwf_cuda.so")
    if check.name == "cli-cpu":
        env.pop("WINDING_REQUIRE_CUDA", None)
        if Path("/opt/vc3d/AppRun").is_file():
            return record | {
                "status": "BLOCKED",
                "reason": "use a CPU runner without an embedded historical launcher",
            }
    if "/" in check.argv[0] and check.name in (
        "installed-identity",
        "sdk-cli",
        "cli-cpu",
        "cli-frozen-core",
        "cli-resume",
        "cli-reference",
        "cuda-slim",
        "cuda-cudss-direct",
        "cuda-notebook",
        "cuda-cli",
    ):
        env["PATH"] = os.pathsep.join(
            [str(Path(check.argv[0]).absolute().parent), env["PATH"]]
        )
    env["PATH"] = os.pathsep.join([str(out / "native"), env["PATH"]])
    if check.backend == "cpu":
        env["CUDA_VISIBLE_DEVICES"] = ""
    if check.name in ("cuda-cli", "cuda-notebook"):
        env["WINDING_REQUIRE_CUDA"] = "1"
    start = time.monotonic()
    try:
        with log.open("xb") as output:
            proc = subprocess.run(
                check.argv,
                cwd=ROOT / check.cwd,
                env=env,
                check=False,
                stdout=output,
                stderr=subprocess.STDOUT,
            )
        record["exit"] = proc.returncode
        if check.name == "cli-reference" and proc.returncode in (0, 2):
            assessment = out / "cli-reference/assessment.json"
            record["assessment_sha256"] = digest(assessment)
            data = json.loads(assessment.read_bytes())
            record["assessment"] = data
            record["status"] = reference_status(data, check.backend, proc.returncode)
        elif proc.returncode != 0:
            record["status"] = (
                "INCONCLUSIVE"
                if proc.returncode == 2 and check.name == "matrix"
                else "FAIL"
            )
        elif "--junitxml" in check.argv or "--output-junit" in check.argv:
            path = out / f"{check.name}.xml"
            record["skipped_tests"] = []
            record["status"] = junit_status(path, record["skipped_tests"])
            record["junit_sha256"] = digest(path)
        elif check.name == "multigpu":
            report = json.loads(log.read_bytes(), object_pairs_hook=_unique_fields)
            record.update(
                check=check.name,
                candidate=candidate,
                measurement=report,
                status="PASS" if valid_multigpu(report, candidate) else "FAIL",
            )
        elif check.name in ("precision", "cuda-eager", "cuda-fused"):
            report = json.loads(log.read_bytes())
            record["device"] = report["hardware"]["device"]
            expected = "cuda:0" if check.backend == "cuda" else "cpu"
            kernel = "fused" if check.name == "cuda-fused" else "eager"
            record["status"] = (
                "PASS"
                if (
                    report["passed"] is True
                    and report["kernel"] == kernel
                    and record["device"] == expected
                    and len(report["cases"]) == 2
                    and {r["dtype"] for r in report["cases"]} == {"float32", "float64"}
                    and all(row["passed"] is True for row in report["cases"])
                )
                else "FAIL"
            )
        else:
            record["status"] = "PASS"
    except (OSError, ET.ParseError, ValueError, KeyError, TypeError) as exc:
        record.update(
            status="BLOCKED" if "exit" not in record else "FAIL", reason=str(exc)
        )
    record["elapsed_s"] = time.monotonic() - start
    if log.is_file():
        record.update(log=log.name, sha256=digest(log))
    return record


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def campaign(action, out, dry=False):
    checks = plan(action, out)
    if not checks or len({c.name for c in checks}) != len(checks):
        raise ValueError("empty or duplicate campaign jobs")
    head = git("rev-parse", "HEAD")
    dirty = bool(git("status", "--porcelain"))
    summary = {
        "action": action,
        "candidate": head,
        "dirty": dirty,
        "host": platform.platform(),
        "verifier_sha256": digest(Path(__file__)),
        "reference_lock_sha256": digest(ROOT / "provenance/sources.lock.json"),
        "active_lock_sha256": digest(ROOT / "provenance/active.lock.json"),
        "output": str(out),
    }
    if dry:
        return summary | {"status": "NOT_RUN", "plan": [asdict(c) for c in checks]}
    if out.is_relative_to(ROOT):
        raise ValueError("choose a new OUT directory outside the checkout")
    sources = None
    needs_core = any(c.cwd.startswith("components/core") for c in checks)
    if needs_core or any(c.name == "studio" for c in checks):
        sources = runpy.run_path(str(ROOT / "tools/repo/sources.py"))
        if needs_core:
            sources["export_core_reference"](CORE)
        had_core = sources["verify_core_reference"](CORE)
    out.mkdir(exist_ok=False)
    results = {}
    for check in checks:
        record = execute(check, out, results, head)
        results[check.name] = record
        (out / f"{check.name}.json").write_text(
            json.dumps(record, sort_keys=True) + "\n"
        )
    counts = Counter(r["status"] for r in results.values())
    status = next(
        (key for key in ("FAIL", "BLOCKED", "INCONCLUSIVE") if counts[key]), "PASS"
    )
    try:
        intact = sources is None or sources["verify_core_reference"](CORE) == had_core
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        summary["core_error"] = str(exc)
        intact = False
    if (
        not intact
        or dirty
        or git("rev-parse", "HEAD") != head
        or git("status", "--porcelain")
    ):
        summary["unverified_tree"] = True
        if status == "PASS":
            status = "INCONCLUSIVE"
    summary.update(status=status, results=results, counts=counts)
    binary = out / "native/sprezzatura-native"
    if binary.is_file():
        summary["native_sha256"] = digest(binary)
    receipt = out / "result.json"
    receipt.write_text(json.dumps(summary, sort_keys=True) + "\n")
    (out / "SHA256").write_text(digest(receipt) + "  result.json\n")
    return summary


def main():
    if sys.argv[1:] == ["field-sdk"]:
        # Preserve the results of independent suites after a failure in CI.
        failed = False
        for script in FIELD_SUITES.values():
            print(script, flush=True)
            child = subprocess.run(
                [sys.executable, "-I", script], cwd=ROOT, check=False
            )
            if child.returncode:
                failed = True
        return int(failed)
    if sys.argv[1:2] == ["installed-proof"]:
        installed_proof(*sys.argv[2:])
        return 0
    if sys.argv[1:] == ["compare-gpus"]:
        compare_gpus()
        return 0
    if sys.argv[1:2] == ["check-matrix"] and len(sys.argv) in (2, 3):
        gaps = matrix_gaps(
            Path(sys.argv[2]) if len(sys.argv) == 3 else ROOT / "records"
        )
        print(json.dumps({"outstanding": gaps}))
        return 2 if gaps else 0
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=ACTIONS)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--plan", action="store_true")
    args = parser.parse_args()
    output = args.output or Path(tempfile.gettempdir()) / (
        "sprezzatura-" + str(time.time_ns())
    )
    try:
        result = campaign(args.action, output.resolve(), args.plan)
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        print(json.dumps({"status": "FAIL", "reason": str(exc)}))
        return 1
    print(json.dumps(result, sort_keys=True))
    return int(not args.plan and result["status"] != "PASS")


if __name__ == "__main__":
    raise SystemExit(main())
