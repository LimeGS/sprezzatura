"""Alternate two native BF16 builds on identical raw CT cubes and verify all maps."""

import argparse
import hashlib
import json
import math
import os
import platform
import re
import subprocess
import tempfile
from pathlib import Path

import numpy as np

if __package__:
    from . import quant_geometry
    from .quant_pipeline import check, digest
else:
    import quant_geometry
    from quant_pipeline import check, digest


def forward(args, binary: Path, env: dict, inputs: Path, outputs: Path) -> dict:
    command = [
        binary.resolve(),
        args.device,
        args.model,
        args.checkpoint,
        str(args.side),
        "bf16",
    ]
    with inputs.open("rb") as src, outputs.open("wb") as dst:
        proc = subprocess.run(
            command,
            stdin=src,
            stdout=dst,
            env=env,
            stderr=subprocess.PIPE,
            text=True,
            check=False,
        )
    if proc.returncode:
        raise RuntimeError(proc.stderr[-4000:])
    count = args.warmup + len(args.cubes)
    channels = 2 if args.model == "qual" else 5
    check(
        outputs.stat().st_size == 4 * count * channels * args.side**3,
        "invalid native map length",
    )
    times = [
        float(v) for v in re.findall(r"^forward_ms (\S+)$", proc.stderr, re.MULTILINE)
    ]
    check(
        len(times) == count and all(0 < t < math.inf for t in times),
        "invalid native forward timings",
    )
    backend = next(
        (s for s in proc.stderr.splitlines() if s.startswith(args.model + " bf16 ")), ""
    )
    check(" bf16 channel-first" in backend, "expected native BF16 channel-first")
    if args.model == "winding":
        # Earlier binaries hard-coded scaled input and emitted no scale marker.
        markers = [
            line
            for line in proc.stderr.splitlines()
            if line.startswith("surface_input")
        ]
        check(
            markers == [f"surface_input {args.surface_input}"]
            or (not markers and args.surface_input == "scaled"),
            "native Winding surface input mismatch",
        )
    return {
        "backend": backend,
        "warmup_ms": times[: args.warmup],
        "forward_ms": times[args.warmup :],
        "maps_sha256": digest(outputs),
    }


def compare(args, baseline: Path, candidate: Path) -> list[dict]:
    channels = 2 if args.model == "qual" else 5
    shape = (args.warmup + len(args.cubes), channels, args.side, args.side, args.side)
    ref, test = (
        np.memmap(f, mode="r", dtype="=f4", shape=shape) for f in (baseline, candidate)
    )
    rows = []
    for i, (x, y) in enumerate(zip(ref, test, strict=True)):
        # Include the rim, every output channel, signed zero and the warmup maps.
        n = int(np.count_nonzero(x.view("u4") != y.view("u4")))
        finite = bool(np.isfinite(x).all() and np.isfinite(y).all())
        error = None
        if finite:
            error = (
                max(
                    float(np.max(np.abs(a.astype(float) - b)))
                    for a, b in zip(x, y, strict=True)
                )
                if n
                else 0.0
            )
        row = {
            "warmup": i < args.warmup,
            "finite": finite,
            "different_values": n,
            "max_abs": error,
            "passed": finite and n == 0,
        }
        if finite and i >= args.warmup:
            try:
                geometry = quant_geometry.evaluate(
                    args.model, x, y, args.border, args.worker, args.device
                )
            except ValueError as exc:
                # Keep the byte and numerical diagnostics even for invalid probabilities.
                geometry = {"passed": False, "error": str(exc)}
            row["geometry"] = geometry
            row["passed"] &= geometry["passed"]
        rows.append(row)
    return rows


def benchmark(args) -> dict:
    check(args.rounds >= 1 and args.warmup >= 1, "positive rounds and warmup required")
    check(
        32 <= args.side <= 512
        and args.side % (64 if args.model == "qual" else 16) == 0,
        "invalid side",
    )
    check(0 <= 2 * args.border < args.side, "invalid border")
    env = dict(os.environ)
    if args.model == "qual":
        check(args.surface_input == "scaled", "raw surface input requires Winding")
        check(args.border >= 8 and args.border % 2 == 0, "Qual needs even border >= 8")
        args.worker = args.worker or args.candidate.with_name("sprezzatura-nn")
    else:
        env["SPREZZATURA_NN_SURFACE_INPUT"] = args.surface_input
    candidate_env = env.copy()
    for pair in args.candidate_setting:
        name, sep, value = pair.partition("=")
        check(
            sep and re.fullmatch("SPREZZATURA_NN_[A-Z0-9_]+", name),
            "invalid candidate setting",
        )
        check(
            name != "SPREZZATURA_NN_SURFACE_INPUT",
            "set the same surface input for both builds with --surface-input",
        )
        candidate_env[name] = value
    arms = {
        "baseline": (args.baseline, env),
        "candidate": (args.candidate, candidate_env),
    }
    report = {
        "model": args.model,
        "side": args.side,
        "border": args.border,
        "device": args.device,
        "platform": platform.platform(),
        "checkpoint_sha256": digest(args.checkpoint),
        "worker_sha256": digest(args.worker) if args.worker else None,
        "cubes_sha256": [],
        "rounds": [],
        "passed": True,
    }
    if args.model == "winding":
        report["surface_input"] = args.surface_input
    for name, (binary, settings) in arms.items():
        check(
            settings.get("SPREZZATURA_NN_PROFILE") != "1",
            "disable instrumentation to measure forward times",
        )
        report[name] = {
            "binary_sha256": digest(binary),
            "settings": {
                k: v for k, v in settings.items() if k.startswith("SPREZZATURA_NN_")
            },
        }
    with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
        inputs = Path(tmp) / "input.raw"
        with inputs.open("wb") as dst:
            for i, cube in enumerate(args.cubes):
                data = cube.read_bytes()
                check(len(data) == args.side**3, f"wrong CT length for {cube}")
                report["cubes_sha256"].append(hashlib.sha256(data).hexdigest())
                for _ in range(1 + (args.warmup if i == 0 else 0)):
                    dst.write(data)
        maps = {name: Path(tmp) / f"{name}.bin" for name in arms}
        for index in range(args.rounds):
            order = list(reversed(arms)) if index % 2 else list(arms)
            run = {"order": order}
            for name in order:
                binary, settings = arms[name]
                run[name] = forward(args, binary, settings, inputs, maps[name])
            run["windows"] = compare(args, **maps)
            report["passed"] &= all(w["passed"] for w in run["windows"])
            report["rounds"].append(run)
    for name in arms:
        samples = [t for run in report["rounds"] for t in run[name]["forward_ms"]]
        stable = len({run[name]["maps_sha256"] for run in report["rounds"]}) == 1
        report["passed"] &= stable
        report[name].update(
            samples=len(samples),
            median_ms=float(np.median(samples)),
            p95_ms=float(np.quantile(samples, 0.95)),
            repeatable=stable,
        )
    report["speedup"] = (
        report["baseline"]["median_ms"] / report["candidate"]["median_ms"]
    )
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("baseline", "candidate", "checkpoint", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument(
        "--worker", type=Path, help="Qual ridge worker next to candidate by default"
    )
    parser.add_argument("--model", choices=("winding", "qual"), required=True)
    parser.add_argument(
        "--surface-input",
        choices=("scaled", "raw"),
        default="scaled",
        help="Winding v2 input normalization for both builds (default: scaled)",
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--side", type=int, required=True)
    parser.add_argument("--border", type=int, default=8)
    parser.add_argument(
        "--rounds", type=int, default=2, help="pairs of runs, alternating AB and BA"
    )
    parser.add_argument(
        "--warmup", type=int, default=1, help="extra copies of first cube before timing"
    )
    parser.add_argument(
        "--candidate-setting",
        action="append",
        default=[],
        metavar="SPREZZATURA_NN_KEY=VALUE",
    )
    parser.add_argument("cubes", type=Path, nargs="+")
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error("choose a new output file")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    report = benchmark(args)
    data = json.dumps(report, allow_nan=False, indent=2)
    with args.output.open("x") as f:
        f.write(data + "\n")
    print(
        json.dumps(
            {k: report[k] for k in ("baseline", "candidate", "passed", "speedup")}
        )
    )
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
