"""Time the native field workflow and controlled grid-only SDK solves.

Run from a matching SDK installation. A private source recipe supplies the
CT. Only scalar measurements and input digests leave the temporary workspace.
"""

import argparse
import hashlib
import json
import os
import platform
import statistics
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np


def measure(repeats, fn):
    result = None
    samples = []
    for _ in range(repeats + 1):
        start = time.perf_counter()
        result = fn()
        samples.append(time.perf_counter() - start)
    return result, {"median_s": statistics.median(samples[1:]), "runs_s": samples[1:]}


def workflow(exe, source, repeats):
    samples = []
    reference = None
    for _ in range(repeats + 1):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            prepared = root / "grid" / "complete"
            config = prepared / "solve.json"
            times = {}
            for stage, recipe, output in (
                ("prepare", source, root / "grid"),
                ("solve", config, root / "run"),
                ("verify", config, root / "run"),
            ):
                start = time.perf_counter()
                result = subprocess.run(
                    [exe, "scroll", stage, "--config", recipe, "--output", output],
                    stdout=subprocess.PIPE,
                    check=True,
                )
                times[stage] = time.perf_counter() - start
            receipt = json.loads(result.stdout)
            if not receipt["global_converged"] or receipt["max_anchor_error"]:
                raise RuntimeError("unverified field")
            times["total"] = sum(times.values())
            samples.append(times)
            specification = json.loads(config.read_text())
            observations = specification["observations"]
            hashes = {k: v["sha256"] for k, v in observations.items()}
            if reference is not None and reference != hashes:
                raise RuntimeError("observation digest changed between repetitions")
            reference = hashes
            if len(samples) == repeats + 1:
                arrays = [
                    np.load(prepared / observations[k]["path"], allow_pickle=False)
                    for k in ("target", "weights")
                ]
                spacing = specification["grid"]["spacing_xyz"]
    return (*arrays, spacing), {
        "observation_sha256": reference,
        "relative_residual": receipt["relative"],
        "sweeps": receipt["sweeps"],
        "median_s": {
            k: statistics.median(row[k] for row in samples[1:]) for k in samples[0]
        },
        "runs_s": samples[1:],
    }


def run(args):
    from sprezzatura.field import library_digest, solve_field
    from sprezzatura.schwarz import solve_schwarz

    exe = args.build / "sprezzatura"
    (target, weights, spacing), stages = workflow(exe, args.source, args.repeats)
    report = {
        "workflow": stages,
        "executable_sha256": hashlib.sha256(exe.read_bytes()).hexdigest(),
        "recipe_sha256": hashlib.sha256(args.source.read_bytes()).hexdigest(),
        "sdk_solver_sha256": library_digest(args.device),
        "host": platform.platform(),
        "cpu_threads": os.environ.get("WF_FIELD_THREADS", "automatic"),
        "cuda_graph": os.environ.get("WF_CUDA_PCG_GRAPH", "0"),
        "sdk_device": args.device,
        "rtol": args.rtol,
        "grid_only": {},
    }
    fine = None
    for factor, name in ((2, "coarse_subsample"), (1, "fine")):
        index = (slice(None, None, factor),) * 3
        grid = (
            np.ascontiguousarray(target[index]),
            np.ascontiguousarray(weights[index]),
            tuple(x * factor for x in spacing),
        )

        def solve(grid=grid):
            return solve_field(
                *grid,
                preconditioner=args.policy,
                rtol=args.rtol,
                device=args.device,
            )

        (field, info), row = measure(args.repeats, solve)
        if not info["converged"]:
            raise RuntimeError(f"{name} did not converge")
        _, check = solve_field(*grid, initial=field, maxiter=0, rtol=args.rtol)
        if not check["converged"] or field.flat[0] != 0:
            raise RuntimeError(f"{name} failed CPU residual or anchor check")
        row.update(
            iterations=info["iterations"],
            shape_zyx=field.shape,
            cpu_relative_residual=check["relative_residual"],
            policy=args.policy,
        )
        report["grid_only"][name] = row
        fine = field
    if args.chunk:

        def schwarz():
            return solve_schwarz(
                target,
                weights,
                spacing,
                chunk=args.chunk,
                halo=2,
                coarse_factor=4,
                coarse_kind="trilinear",
                local_preconditioner=args.local,
                rtol=args.rtol,
                maxiter=256,
            )

        (field, info), row = measure(args.repeats, schwarz)
        _, check = solve_field(
            target, weights, spacing, initial=field, maxiter=0, rtol=args.rtol
        )
        if not info["converged"] or not check["converged"] or field.flat[0] != 0:
            raise RuntimeError("Schwarz failed convergence or CPU validation")
        row.update(
            chunk=args.chunk,
            local=args.local,
            sweeps=info["sweeps"],
            cpu_relative_residual=check["relative_residual"],
            max_difference_from_fine=float(np.max(np.abs(fine - field))),
            last_coarse=info["coarse"],
            last_local=info["local"],
        )
        report["grid_only"]["cpu_schwarz"] = row
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--rtol", type=float, default=1e-10)
    parser.add_argument("--device", default="cpu", help="resident SDK device")
    parser.add_argument("--chunk", type=int, default=0, help="enable CPU Schwarz")
    parser.add_argument("--policy", default="jacobi")
    parser.add_argument("--local", default="jacobi")
    options = parser.parse_args()
    if options.repeats < 1 or options.chunk < 0 or not 0 < options.rtol < 1:
        parser.error("invalid repetitions, chunk or tolerance")
    options.build = options.build.resolve(strict=True)
    os.environ["WF_SOLVER_LIBRARY"] = str(options.build / "libwf_solver.so")
    if options.device.startswith("cuda:"):
        os.environ["WF_CUDA_LIBRARY"] = str(options.build / "libwf_cuda.so")
    print(json.dumps(run(options), indent=2, allow_nan=False))
