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
import shutil
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from collections import Counter
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CORE = ROOT / "components/core"
CLI = ROOT / "components/cli"
STUDIO = ROOT / "studio"
# Full collection of the pinned CLI, including parameterized fixtures.
CLI_TOTAL = 4147
CLI_CASES = json.loads((ROOT / "tests/data/cli-profiles.json").read_bytes())
CUDA_CLI_CASES = (
    "tests/test_native_cli.py::test_actual_cli_cancellation_preserves_checkpoints_and_resumes[sigint]",
    "tests/test_native_cli.py::test_actual_cli_cancellation_preserves_checkpoints_and_resumes[stop-file]",
    "tests/test_native_cli.py::test_completed_cli_resume_revalidates_native_ct_snapshots",
    "tests/test_native_cli.py::test_installed_cli_native_renders_and_resumes_from_other_directory",
    "tests/test_resume_device.py::test_split_cpu_host_then_field_host_through_the_cli",
    "tests/test_run_sheet_export.py::test_saved_run_defaults_to_the_render_ct_sheet_route",
    *CLI_CASES["cuda-cli"],
)
CLI_PROFILES = {
    "cli-historical": ("MATRIX_NATIVE_APP",),
    "cli-image": (),
    "cli-lasagna": ("WINDING_LASAGNA_PYTHON",),
    "cli-macos": (),
    "cli-ownership": (),
    "cli-paris4": (
        "WF_REMOTE_ZARR_LIVE",
        "WF_REMOTE_ZARR_MESH",
        "WF_PARIS4_ORIGINAL_NPY",
    ),
    "cli-systemd": ("FLATTENING_SYSTEMD_TESTS",),
    "cli-vc3d": ("VC3D_APPRUN", "TIFXYZ_VC3D_CONTROL"),
    "cli-w50": (
        "WF_GLOBAL_CONTROL",
        "WINDING_NATIVE_PIECES_PROOF",
        "WINDING_NATIVE_COUPLED_PROOF",
    ),
}
FIELD_NATIVE = {
    "field_test": "field-solver",
    "blocks_test": "block-engine",
    "checkpoint_test": "field-checkpoint",
    "restrict_test": "stencil-restrictions",
    "coarse_test": "field-coarse",
    "energy_test": "field-energy",
    "field_cells_test": "field-cell-rows",
    "workflow_field_inputs_test": "workflow-field_inputs",
}
# Shared by installed-science CI and local campaigns. Missing suites must fail
# the candidate, so keep the expected files explicit even in partial checkouts.
FIELD_SUITES = {
    "field-reference": "tests/integration/native_field.py",
    "field-fibres": "tests/integration/native_fibres.py",
    "field-preconditioners": "tests/integration/native_preconditioners.py",
    "field-schwarz": "tests/integration/native_schwarz.py",
    "field-plan": "tests/integration/native_plan.py",
    "field-restrict": "tests/integration/native_restrict.py",
    "field-relations": "tests/integration/native_relations.py",
    "field-buffers": "tests/integration/native_buffers.py",
    "field-coarse": "tests/integration/native_coarse.py",
    "field-energy": "tests/integration/native_energy.py",
    "field-exact": "tests/integration/native_exact.py",
    "field-global": "tests/integration/native_global.py",
    "field-checkpoint": "tests/integration/native_checkpoint.py",
    "field-blocks": "tests/integration/native_blocks.py",
    "field-pipeline": "tests/integration/native_field_pipeline.py",
    "scientific-sdk": "tests/integration/scientific_sdk.py",
    "sdk-notebook": "tests/integration/sdk_notebook.py",
    "cudss-reference": "tests/integration/cudss_direct.py",
}
ACTIONS = (
    *CLI_PROFILES,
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
    "verify-release-cpu",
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
    release_cpu = release or action == "verify-release-cpu"
    verify = release_cpu or action == "verify"
    cpu = verify or action == "test-cpu"
    resume = action == "test-resume"
    lean = verify or action == "verify-lean"
    cuda = release or action == "test-cuda"
    studio = release or action in (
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

    def tests(
        name, interpreter, folder, *args, installed=False, backend="cpu", inputs=()
    ):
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
            inputs=inputs,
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
            core,
            "tools/oracles/oracle.py",
            "--native",
            binary,
            *reference,
            requires=("native",),
            inputs=("CORE",) if verify else (),
        )
        add(
            "schwarz",
            core,
            "tools/oracles/schwarz_oracle.py",
            binary,
            *reference,
            requires=("native",),
            inputs=("CORE",) if verify else (),
        )
    ct = cpu or action == "test-ct"
    if ct or resume or cuda or action == "test-multigpu" or action in CLI_PROFILES:
        add(
            "installed-identity",
            science,
            "-I",
            "tools/qualification/installed_identity.py",
            "--root",
            ROOT,
        )
    if action in CLI_PROFILES:
        tests(
            action,
            science,
            CLI,
            *CLI_CASES[action],
            installed=True,
            backend="cuda" if action == "cli-image" else "cpu",
            inputs=CLI_PROFILES[action],
        )
    if ct:
        build_dir = out / "ct"
        library = build_dir / (
            "libwf_ct.dylib" if sys.platform == "darwin" else "libwf_ct.so"
        )
        add(
            "ct-configure",
            "cmake",
            "-S",
            ".",
            "-B",
            build_dir,
            "-DWF_CT=ON",
            "-DWF_WORKFLOW=ON",
            *(["-DWF_QUAL=ON", "-DWF_GEOMETRY=ON"] if cpu else []),
            "-DCMAKE_BUILD_TYPE=Release",
            *(["-DWF_FUZZ=ON"] if release_cpu else []),
            "-DBUILD_TESTING=ON",
        )
        add(
            "ct-build",
            "cmake",
            "--build",
            build_dir,
            "--target",
            "ct_test",
            "workflow_arrays_test",
            *(
                ["grid_test", *FIELD_NATIVE, "wf_solver", "wf_qual", "wf_geometry"]
                if cpu
                else []
            ),
            *(["sprezzatura", "workflow_surface_app"] if release_cpu else []),
            requires=("ct-configure",),
        )
        add(
            "ct-native",
            "ctest",
            "--test-dir",
            build_dir,
            "--output-on-failure",
            "--no-tests=error",
            "-R",
            "^surface-grid$",
            requires=("ct-build",),
        )
        add(
            "ct-reference",
            science,
            "-I",
            "tests/integration/native_ct.py",
            library,
            requires=("ct-native", "installed-identity"),
        )
        add(
            "ct-zarr",
            science,
            "-I",
            "tests/integration/native_zarr.py",
            build_dir / "engine/tests/workflow_arrays_test",
            requires=("ct-build", "installed-identity"),
        )
        if release_cpu:
            # Build every enabled test binary, including the fault and capacity fixtures.
            add("engine-build", "cmake", "--build", build_dir, requires=("ct-build",))
            add(
                "engine-ctest",
                "ctest",
                "--test-dir",
                build_dir,
                "--output-on-failure",
                "--no-tests=error",
                requires=("engine-build",),
            )
            for script in (
                "native-capacity",
                "native-qual-capacity",
                "native-recovery-faults",
            ):
                add(
                    script,
                    "bash",
                    f"tests/scripts/{script}.sh",
                    build_dir,
                    requires=("engine-build",),
                )
            for job, script in (
                ("notebook-workflow", "colab_workflow"),
                ("session-capacity", "session_capacity"),
            ):
                add(
                    job,
                    science,
                    "-I",
                    f"tests/integration/{script}.py",
                    build_dir / "sprezzatura",
                    requires=("ct-build", "installed-identity"),
                )
            add(
                "tile-product",
                science,
                "-I",
                "tests/integration/scroll_tile_product.py",
                requires=("installed-identity",),
            )
            add(
                "tile-readers",
                science,
                "-m",
                "unittest",
                "discover",
                "-s",
                "tests/integration",
                "-p",
                "tiles_readers.py",
                requires=("installed-identity",),
            )
            add(
                "quant-tools",
                science,
                "-I",
                "-m",
                "unittest",
                "discover",
                "-s",
                "tools/repo",
                "-p",
                "test_quant*.py",
                requires=("installed-identity",),
            )
    if cpu:
        add(
            "portable-cpu",
            science,
            "-I",
            "tools/qualification/golden_cpu.py",
            "--portable",
            "--output",
            out / "portable-cpu",
            requires=("installed-identity",),
        )
        if release_cpu:
            for name in ("geometry", "correction", "chart"):
                add(
                    f"{name}-reference",
                    science,
                    "-I",
                    f"tests/integration/{name}_reference.py",
                    build_dir / "sprezzatura",
                    requires=("ct-build", "installed-identity"),
                )
            add(
                "operation-science",
                science,
                "-I",
                "-B",
                "tools/qualification/operation_science.py",
                "--profile",
                "cpu",
                "--output",
                out / "operation-science-report.json",
                requires=("ct-build", "installed-identity"),
            )
            for name, mode in (("exact-cpu", "--ci"), ("recorded-cpu", "--recorded")):
                add(
                    name,
                    science,
                    "-I",
                    "tools/qualification/golden_cpu.py",
                    mode,
                    "--output",
                    out / name,
                    requires=("installed-identity",),
                )
            tests(
                "cli-replay",
                science,
                CLI,
                "--tb=short",
                "@../../tests/data/cli-regressions.txt",
                "tests/test_native_cli.py::test_new_cli_defaults_native_and_records_requested_controls",
                "tests/test_native_cli.py::test_run_and_plan_resolve_flattening_only_at_new_cli_boundary",
                "tests/test_field_cpu.py::test_pool_admission_reserves_parent_threads_and_memory",
                installed=True,
            )
            add(
                "host-routes",
                STUDIO / ".venv/bin/python",
                "-I",
                "-B",
                "tools/qualification/operation_replay.py",
                "--cli-python",
                science,
                "--output",
                out / "host-routes-report.json",
                requires=("installed-identity",),
            )
        add(
            "grid-native",
            "ctest",
            "--test-dir",
            build_dir,
            "--output-on-failure",
            "--no-tests=error",
            "-R",
            "^grid-operators$",
            requires=("ct-build",),
        )
        add(
            "grid-reference",
            science,
            "-I",
            "tests/integration/native_grid.py",
            build_dir / "grid_test",
            requires=("grid-native", "installed-identity"),
        )
        add(
            "field-native",
            "ctest",
            "--test-dir",
            build_dir,
            "--output-on-failure",
            "--no-tests=error",
            "-R",
            f"^({'|'.join(FIELD_NATIVE.values())})$",
            requires=("ct-build",),
        )
        add(
            "native-crops",
            science,
            "-I",
            "-m",
            "pytest",
            "-q",
            "-o",
            "pythonpath=",
            "tests/test_qual_native.py",
            "tests/test_geometry_native.py",
            "--junitxml",
            out / "native-crops.xml",
            cwd=CLI,
            requires=("ct-build", "installed-identity"),
        )
        for job, script in FIELD_SUITES.items():
            add(
                job,
                science,
                "-I",
                script,
                *(("--sheets",) if job == "scientific-sdk" else ()),
                requires=("field-native", "installed-identity")
                + (("native",) if job == "field-pipeline" else ()),
            )
        if not verify:
            add(
                "profiles",
                py,
                "tools/qualification/test_profiles.py",
                "--output",
                out / "profiles",
                requires=("native", "ct-build"),
            )
    if cpu or resume:
        add(
            "sdk-cli",
            science,
            "-I",
            "tests/integration/native_prepared.py",
            requires=("native", "installed-identity"),
        )
        if cpu:
            add(
                "amg",
                science,
                "-I",
                "tools/oracles/amg_oracle.py",
                binary,
                requires=("native", "installed-identity"),
            )
            tests("core-cpu", core, CORE, "--cov=src", "--cov-report=term-missing")
            # The current CLI checks A1 package metadata and original Core bytes.
            # It is mandatory in its own environment. The candidate payload is
            # bound to the active Git tree by installed-identity above.
            tests(
                "cli-frozen-core",
                python_for("ACTIVE_REFERENCE_PYTHON"),
                CLI,
                *CLI_CASES["cli-frozen-core"],
                installed=True,
            )
            # The CPU runtime pins packaging 24.1. Build tools need packaging >=24.2.
            tests("cli-sdist", py, CLI, *CLI_CASES["cli-sdist"])
            tests(
                "cli-cpu",
                science,
                CLI,
                *(
                    arg
                    for cases in CLI_CASES.values()
                    for case in cases
                    for arg in ("--deselect", case)
                ),
                installed=True,
            )
        else:
            tests(
                "core-resume",
                core,
                CORE,
                "tests/test_schwarz_restart_contract.py",
                "tests/test_block_coarse.py",
                "tests/test_field_store.py",
            )
            tests(
                "cli-resume",
                science,
                CLI,
                "tests/test_run_compat.py",
                "tests/test_perf_equivalence.py",
                "tests/test_field_convergence.py",
                "tests/test_stage_reuse.py",
                installed=True,
            )
    if verify:
        add(
            "tiles",
            science,
            "-I",
            "tools/oracles/tiles_oracle.py",
            "--reference-python",
            python_for("REFERENCE_PYTHON"),
            "--reference-cli",
            os.environ.get("CLI", ""),
            requires=("installed-identity",),
            inputs=("CLI",),
        )
        add(
            "cli-reference",
            python_for("REFERENCE_PYTHON"),
            "tools/qualification/verify_cli_import.py",
            "--reference",
            os.environ.get("CLI", ""),
            "--output",
            out / "cli-reference",
            *(
                []
                if release
                else ["--steps", "review,flags,golden,e2e-demo,cross-version"]
            ),
            inputs=("CLI",),
            backend="cuda" if release else "cpu",
        )
        add(
            "profiles",
            py,
            "tools/qualification/test_profiles.py",
            "--output",
            out / "profiles",
            *(["--bare-runtime"] if release else []),
            requires=("native", "ct-build"),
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
    if lean or (studio and not os.environ.get("PACKAGES")):
        add("packages", py, "tools/packaging/packages.py", dist)
    if release_cpu:
        add(
            "isolated-products",
            py,
            "-I",
            "tools/qualification/isolated_products.py",
            dist,
            requires=("packages",),
        )
    if lean:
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
                requires=("proofs", "packages", "native"),
            )
    if cuda or action == "test-multigpu":
        cuda_dir = out / "field-cuda"
        add(
            "cuda-field-configure",
            "cmake",
            "-S",
            ".",
            "-B",
            cuda_dir,
            "-DWF_CUDA=ON",
            "-DCMAKE_BUILD_TYPE=Release",
            "-DBUILD_TESTING=OFF",
            backend="cuda",
        )
        add(
            "cuda-field-build",
            "cmake",
            "--build",
            cuda_dir,
            "--target",
            "wf_cuda",
            "wf_solver",
            requires=("cuda-field-configure",),
            backend="cuda",
        )
        add(
            "cuda-field",
            science,
            "-I",
            "tests/integration/cuda_field.py",
            cuda_dir / "libwf_cuda.so",
            "--device",
            "0",
            requires=("cuda-field-build", "installed-identity"),
            backend="cuda",
        )
        if action == "test-multigpu" or release:
            add(
                "cuda-field-multi",
                science,
                "-I",
                "tests/integration/cuda_multi_field.py",
                cuda_dir / "libwf_cuda.so",
                requires=("cuda-field",),
                backend="multi-gpu",
            )
    if cuda:
        for kernel in ("eager", "fused"):
            add(
                "cuda-" + kernel,
                core,
                "benchmarks/winding/schwarz_precision.py",
                "--device",
                "cuda:0",
                "--kernel",
                kernel,
                cwd=CORE,
                backend="cuda",
            )
        add(
            "cuda-slim",
            science,
            "-I",
            "tools/ci/check_slim_cuda.py",
            backend="cuda",
            requires=("installed-identity",),
        )
        add(
            "cuda-cudss-direct",
            science,
            "-I",
            "tools/ci/check_cudss_direct.py",
            backend="cuda",
            requires=("installed-identity",),
        )
        add(
            "cuda-notebook",
            science,
            "-I",
            "tests/integration/sdk_notebook.py",
            "--cuda-export",
            backend="cuda",
            requires=("cuda-field", "installed-identity"),
        )
        tests(
            "cuda-cli",
            science,
            CLI,
            *CUDA_CLI_CASES,
            installed=True,
            backend="cuda",
        )
    if action == "test-multigpu" or release:
        add("multigpu", core, "-I", __file__, "compare-gpus", backend="multi-gpu")
    if studio:
        build = release or not os.environ.get("PACKAGES")
        packages = dist if build else Path(os.environ["PACKAGES"]).resolve()

        def service(name, *targets, requires=()):
            add(
                name,
                "make",
                "--no-print-directory",
                *targets,
                f"PACKAGES={packages}",
                f"CLI_PYTHON={science}",
                cwd=STUDIO,
                requires=requires,
                backend="studio",
                inputs=("WINDING_FIELD_CLI_IMAGE",),
            )

        # One invocation lets Make deduplicate contract and client prerequisites.
        targets = {
            "runtime-check": ("runtime-check",),
            "contract-check": ("contract-check", "client-check"),
            "e2e": ("runtime-check", "contract-check"),
        }.get(action, ("runtime-check", "verify", "test-candidate-api"))
        service("studio", *targets, requires=("packages",) if build else ())
        if release or action == "e2e":
            service("browser", "e2e", "smoke", requires=("studio",))
    if release:
        for name in CLI_PROFILES:
            add(
                "check-" + name,
                py,
                "-I",
                __file__,
                "check-cli-profile",
                name,
                backend="release",
                inputs=("CLI_PROFILE_RESULTS",),
            )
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
        for script, args in [
            (CORE / "tools/smoke_installed_certification.py", []),
            (ROOT / "tools/qualification/native_certificate.py", [binary]),
        ]:
            subprocess.run([interpreter, "-I", script, *args], cwd=temp, check=True)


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
    from unittest.mock import patch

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

            def recorded(*args, seen=seen, **kwargs):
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
            and all(
                runtime[name]["source_tree"] == trees[name] for name in ("core", "cli")
            )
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


RELEASE_CHECKS = (
    "real-scroll-qualification",
    "macos-arm64",
    "playwright-oidc-stack",
    "gpu-slim-hardware",
    "multigpu",
)


def init_evidence(folder: Path) -> None:
    """Start a private inventory without transferring any previous approvals."""
    folder = folder.resolve()
    if folder.is_relative_to(ROOT) or git("status", "--porcelain"):
        raise ValueError("use a clean checkout and a new directory outside it")
    head = git("rev-parse", "HEAD")
    trees = candidate_trees(head)
    if (
        trees
        != json.loads((ROOT / "provenance/import.json").read_bytes())["active_trees"]
    ):
        raise ValueError("component trees changed")
    source = ROOT / "records"
    matrix = (source / "compatibility.csv").read_bytes()
    rows = list(csv.DictReader(io.StringIO(matrix.decode("utf-8"))))
    ids = {r["operation_id"] for r in rows}
    if (
        not ids
        or len(ids) != len(rows)
        or ids != set(json.loads(_OPERATION_CHECKS.read_bytes()))
        or any(row[key] != "NOT_RUN" for row in rows for key in RELEASE_COLUMNS)
    ):
        raise ValueError("expected a complete unassessed operation matrix")
    state = {
        "campaign": f"{head[:12]}-{time.time_ns()}",
        "qualified": False,
        "phase": json.loads((source / "state.json").read_bytes())["phase"],
        "integrated_candidate": {"monorepo": head, "component_trees": trees},
        "checks": {key: {"status": "NOT_RUN"} for key in RELEASE_CHECKS},
    }
    if git("rev-parse", "HEAD") != head or git("status", "--porcelain"):
        raise ValueError("checkout changed during initialization")
    folder.mkdir(mode=0o700)
    (folder / "compatibility.csv").write_bytes(matrix)
    (folder / "state.json").write_text(json.dumps(state, indent=2) + "\n")


def candidate_trees(head: str) -> dict[str, str]:
    trees = git(
        "rev-parse",
        f"{head}:components/core",
        f"{head}:components/cli",
        f"{head}:studio",
    ).splitlines()
    return dict(zip(("core", "cli", "studio"), trees, strict=True))


RELEASE_COLUMNS = ("C_contract", "C_UI_API_MCP", "C_execution", "C_science")


def matrix_gaps(folder: Path) -> list[str]:
    """The maintained release inventory must cover the current candidate."""
    folder = folder.resolve()
    try:
        state = json.loads(
            (folder / "state.json").read_bytes(), object_pairs_hook=_unique_fields
        )
    except ValueError:
        return ["invalid campaign state"]
    columns = RELEASE_COLUMNS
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
    locked = json.loads((ROOT / "provenance/import.json").read_bytes())["active_trees"]
    current = candidate_trees(head)
    if candidate["component_trees"] != locked or locked != current:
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
    for name in RELEASE_CHECKS:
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


def junit_status(path, skipped=None, *, expected_tests=None):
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
    if expected_tests is not None and totals["tests"] != expected_tests:
        return "FAIL"
    return "INCONCLUSIVE" if totals["skipped"] else "PASS"


def cli_junit_status(name, path, skipped):
    """Guard against missing selections, extra prefix matches and renamed fixtures."""
    if name == "cli-cpu":
        count = CLI_TOTAL - sum(map(len, CLI_CASES.values()))
    elif name == "cuda-cli":
        count = len(CUDA_CLI_CASES)
    elif name in CLI_CASES:
        count = len(CLI_CASES[name])
    else:
        count = 242 if name == "cli-replay" else None
    status = junit_status(path, skipped, expected_tests=count)
    if status != "PASS" or (name != "cli-cpu" and name not in CLI_CASES):
        return status
    actual = Counter(
        (case.get("classname"), case.get("name"))
        for case in ET.parse(path).iter("testcase")
    )
    expected = Counter()
    for group, cases in CLI_CASES.items():
        if name in ("cli-cpu", group):
            for node in CUDA_CLI_CASES if name == "cuda-cli" else cases:
                source, function = node.split("::", 1)
                expected[(source.removesuffix(".py").replace("/", "."), function)] += 1
    if name == "cli-cpu":
        valid = (
            len(actual) == count
            and not (actual & expected)
            and all(module and test for module, test in actual)
        )
    else:
        valid = expected == actual
    return "PASS" if valid else "FAIL"


def valid_cli_profile(folder: Path, name: str, head: str) -> bool:
    """Replay integrity checks on a trusted runner's private, portable directory."""
    report = folder / "result.json"
    if (folder / "SHA256").read_text() != digest(report) + "  result.json\n":
        return False
    data = json.loads(report.read_bytes(), object_pairs_hook=_unique_fields)
    if (
        name not in CLI_PROFILES
        or data["action"] != name
        or data["candidate"] != head
        or data["dirty"] is not False
        or "unverified_tree" in data
        or data["verifier_sha256"] != digest(Path(__file__))
        or data["status"] != "PASS"
        or set(data["results"]) != {"installed-identity", name}
    ):
        return False
    for job in plan(name, folder):
        record = data["results"][job.name]
        # The Python executable and the final absolute output/root path vary by host.
        if (
            record["status"] != "PASS"
            or record["exit"] != 0
            or tuple(record["argv"][1:-1]) != job.argv[1:-1]
            or record["sha256"] != digest(folder / (job.name + ".log"))
        ):
            return False
    xml = folder / (name + ".xml")
    return (
        data["results"][name]["junit_sha256"] == digest(xml)
        and cli_junit_status(name, xml, []) == "PASS"
    )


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
    if check.name == "cli-macos" and sys.platform != "darwin":
        return record | {"status": "BLOCKED", "reason": "requires macOS"}
    if check.name == "cli-historical":
        app = os.environ["MATRIX_NATIVE_APP"]
        env.update(
            MATRIX_NATIVE_APP=app,
            MATRIX_NATIVE_RECIPE="historical",
            WINDING_FLATBOI_APP_RUN=app,
            WINDING_REQUIRE_FLATBOI="1",
        )
    if check.name == "operation-science":
        env["SPREZZATURA_SURFACE_APP"] = str(
            out / "ct/engine/tests/workflow_surface_app"
        )
    if check.name == "native-crops":
        suffix = "dylib" if sys.platform == "darwin" else "so"
        for kernel in ("geometry", "qual"):
            env[f"WF_{kernel.upper()}_LIBRARY"] = str(
                out / "ct" / f"libwf_{kernel}.{suffix}"
            )
    if check.name == "profiles" or check.name in FIELD_SUITES:
        lib = "libwf_solver.dylib" if sys.platform == "darwin" else "libwf_solver.so"
        env["WF_SOLVER_LIBRARY"] = str(out / "ct" / lib)
    elif check.name in ("cuda-field", "cuda-field-multi", "cuda-notebook"):
        env["WF_SOLVER_LIBRARY"] = str(out / "field-cuda/libwf_solver.so")
        env["WF_CUDA_LIBRARY"] = str(out / "field-cuda/libwf_cuda.so")
    if check.name in ("cli-cpu", "cli-replay"):
        env.pop("WINDING_REQUIRE_CUDA", None)
        if Path("/opt/vc3d/AppRun").is_file():
            return record | {
                "status": "BLOCKED",
                "reason": "use a CPU runner without an embedded historical launcher",
            }
    if "/" in check.argv[0] and check.name in (
        *CLI_PROFILES,
        "installed-identity",
        "sdk-cli",
        "cli-cpu",
        "cli-replay",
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
        # Volume defaults to ~/.cache/winding-field/ct even for local input.
        # Keep installed CPU fixtures independent of the operator's cache.
        isolate = check.backend == "cpu" and "installed-identity" in check.requires
        with (
            log.open("xb") as output,
            tempfile.TemporaryDirectory(dir=out) if isolate else nullcontext() as home,
        ):
            if home is not None:
                env.update(HOME=home, XDG_CACHE_HOME=str(Path(home) / ".cache"))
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
        elif "--junitxml" in check.argv:
            path = out / f"{check.name}.xml"
            record["skipped_tests"] = []
            record["status"] = cli_junit_status(
                check.name, path, record["skipped_tests"]
            )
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
    if dirty or git("rev-parse", "HEAD") != head or git("status", "--porcelain"):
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
    if sys.argv[1:2] == ["check-cli-profile"] and len(sys.argv) == 3:
        name = sys.argv[2]
        if name not in CLI_PROFILES:
            return 1
        try:
            folder = Path(os.environ["CLI_PROFILE_RESULTS"]) / name
            valid = valid_cli_profile(folder, name, git("rev-parse", "HEAD"))
            print(
                json.dumps(
                    {
                        "profile": name,
                        "sha256": digest(folder / "result.json"),
                        "valid": valid,
                    }
                )
            )
            return int(not valid)
        except (OSError, ValueError, KeyError, TypeError, ET.ParseError) as exc:
            print(json.dumps({"profile": name, "error": str(exc)}))
            return 1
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
    if sys.argv[1:2] == ["init-evidence"] and len(sys.argv) == 3:
        try:
            init_evidence(Path(sys.argv[2]))
        except (OSError, ValueError, subprocess.CalledProcessError) as exc:
            print(json.dumps({"status": "FAIL", "reason": str(exc)}))
            return 1
        print(json.dumps({"status": "NOT_RUN", "qualified": False}))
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
