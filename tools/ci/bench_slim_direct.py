"""Measure warm FP64 SLIM solves, checking exact replay before reporting times."""

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
from itertools import pairwise
from pathlib import Path
from statistics import median

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.ci import check_cudss_direct as oracle
from tools.ci import direct_slim as native


def bounds(rows):
    """Amdahl bounds for one intervention at a time, paired within each run."""
    if not rows:
        raise ValueError("empty timing series")
    for row in rows:
        total, setup, loop = (row[k] for k in ("seconds", "setup_s", "iteration_s"))
        if not all(math.isfinite(row[k]) and row[k] >= 0 for k in native.TIMINGS):
            raise ValueError("invalid timing")
        if not (
            setup > 0
            and loop > 0
            and setup + loop <= total
            and row["host_setup_s"] + row["compile_s"] <= setup
            and row["assembly_s"] + row["factor_s"] + row["search_s"] <= loop
        ):
            raise ValueError("overlapping or inconsistent SLIM timers")
    elapsed = median(r["seconds"] for r in rows)
    return {
        "median_s": elapsed,
        "target_s": elapsed / 10,
        "ceiling_if_only_this_phase_changes": {
            key: elapsed / median(r["seconds"] - r[key] for r in rows)
            for key in native.TIMINGS
            if key != "seconds"
        },
    }


def measure(case, solvers):
    name, mesh, steps, tolerance = case
    inputs = tuple(map(oracle.digest, mesh))
    first, samples = {}, {key: [] for key in solvers}
    reference = None
    # Exclude the first call per library. The CUDA context can be shared, so
    # these calls are observations, not comparable cold-start measurements.
    for repetition in range(13):
        order = list(solvers)
        if repetition % 2:
            order.reverse()
        for label in order:
            result = native.direct(
                solvers[label], *mesh, iterations=steps, tolerance=tolerance
            )
            if inputs != tuple(map(oracle.digest, mesh)):
                raise ValueError("input mutation")
            oracle.counters(len(mesh[0]), len(mesh[1]), result)
            if (
                result["analyses"] != 1
                or result["factorizations"] != result["iterations"]
            ):
                raise ValueError("missing symbolic or numerical factorization")
            if reference is None:
                reference = result
                quality = oracle.quality(mesh, result, steps, tolerance)
                if quality["min_signed_area"] <= 0:
                    raise ValueError("inverted face")
                history = quality["energies"]
                accepted = sum(u > v for u, v in pairwise(history))
                if (
                    result["accepted"] != accepted
                    or result["clipped"] > result["iterations"]
                    or (name == "flip-bound" and not result["clipped"])
                    or (name == "backtrack" and not result["backtracks"])
                    or (
                        name in ("two-triangles-converged", "cylinder")
                        and not result["converged"]
                    )
                ):
                    raise ValueError("invalid stopping or search counters")
                quality["accepted"] = accepted
                quality["clipped"] = result["clipped"]
            oracle.same_result(reference, result)
            times = {k: result[k] for k in native.TIMINGS}
            if repetition:
                samples[label].append(times)
            else:
                first[label] = times
    stats = {key: bounds(rows) for key, rows in samples.items()}
    report = {
        "name": name,
        "input_sha256": inputs,
        "faces": len(mesh[1]),
        "limit": steps,
        "rtol": tolerance,
        "quality": quality,
        "first_call": first,
        "samples": samples,
        "stats": stats,
    }
    if "baseline" in stats:
        report["ratio_of_medians"] = (
            stats["baseline"]["median_s"] / stats["candidate"]["median_s"]
        )
        report["paired_ratios"] = [
            a["seconds"] / b["seconds"]
            for a, b in zip(samples["baseline"], samples["candidate"], strict=True)
        ]
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--candidate-sha256", required=True)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--baseline-sha256")
    parser.add_argument("--seed", type=Path)
    parser.add_argument("--seed-sha256")
    args = parser.parse_args()
    for key in ("seed", "baseline"):
        if bool(getattr(args, key)) != bool(getattr(args, key + "_sha256")):
            parser.error(f"provide both --{key} and --{key}-sha256")
    if args.baseline_sha256 == args.candidate_sha256:
        parser.error("identical builds cannot establish an improvement")
    plugins = {"candidate": (args.candidate, args.candidate_sha256)}
    if args.baseline:
        plugins["baseline"] = (args.baseline, args.baseline_sha256)

    def verify():
        for path, expected in plugins.values():
            if not path.is_absolute() or path.is_symlink() or not path.is_file():
                raise ValueError("expected absolute path to trusted regular library")
            if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
                raise ValueError("plugin identity mismatch")

    verify()
    hardware = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,uuid,driver_version", "--format=csv,noheader"],
        text=True,
    ).splitlines()
    solvers = {key: native.bind(path) for key, (path, _) in plugins.items()}
    cases = [measure(case, solvers) for case in oracle.fixtures()]
    if args.seed:
        mesh = oracle.frozen(args.seed, args.seed_sha256)
        cases.append(measure(("frozen-obj", mesh, 200, 1e-6), solvers))
    verify()
    report = {
        "scope": "direct SLIM ABI, warm library, FP64",
        "gpu_inventory": hardware,
        "visible_devices": os.getenv("CUDA_VISIBLE_DEVICES"),
        "plugin_sha256": {key: sha for key, (_, sha) in plugins.items()},
        "seed_sha256": args.seed_sha256,
        "cases": cases,
    }
    print(json.dumps(report, allow_nan=False, sort_keys=True))


if __name__ == "__main__":
    main()
