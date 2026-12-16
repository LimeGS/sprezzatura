"""Command line: ``python -m benchmarks.fibre_quality {score,demo}``. See docs/guides/models/fibre-quality.md."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

from . import reference, report, sheet, synth
from .curves import load_any


def _trace_arg(text):
    name, sep, path = text.partition("=")
    if not sep:
        raise argparse.ArgumentTypeError("use NAME=PATH")
    return name, Path(path)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m benchmarks.fibre_quality")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sc = sub.add_parser("score", help="score tracer outputs")
    sc.add_argument(
        "--trace",
        action="append",
        type=_trace_arg,
        required=True,
        metavar="NAME=PATH",
        help="AFV, trace JSON or NPZ; repeat for each tracer",
    )
    sc.add_argument("--trace-scale", type=float, default=1.0)
    sc.add_argument("--trace-offset", type=float, nargs=3, default=(0.0, 0.0, 0.0))
    sc.add_argument(
        "--reference",
        type=Path,
        help="eval_fibers folder, fiber-continuity JSON or traces",
    )
    sc.add_argument("--reference-scale", type=float, default=1.0)
    sc.add_argument("--reference-offset", type=float, nargs=3, default=(0.0, 0.0, 0.0))
    sc.add_argument(
        "--voxel-um",
        type=float,
        required=True,
        help="size of one voxel of the common frame",
    )
    sc.add_argument(
        "--crop", type=float, nargs=6, metavar=("X0", "Y0", "Z0", "X1", "Y1", "Z1")
    )
    sc.add_argument(
        "--field", type=Path, help="winding field W as .npy (ZYX) or zarr array"
    )
    sc.add_argument("--sheet-step", type=float, default=1.0, help="W units per wrap")
    sc.add_argument("--field-scale", type=float, default=1.0)
    sc.add_argument("--field-offset", type=float, nargs=3, default=(0.0, 0.0, 0.0))
    sc.add_argument(
        "--spiral-fit",
        type=Path,
        help="spiralfiteval-readable fit (needs spiralfiteval)",
    )
    sc.add_argument(
        "--sheet-spacing", type=float, help="voxels between sheets; enables consensus"
    )
    sc.add_argument("--radius", type=float, default=2.0)
    sc.add_argument(
        "--workers", type=int, default=1, help="processes for the consensus measurement"
    )
    sc.add_argument("--out", type=Path, required=True)

    dm = sub.add_parser("demo", help="score the planted synthetic tracers")
    dm.add_argument("--out", type=Path, required=True)
    dm.add_argument("--seed", type=int, default=0)

    a = ap.parse_args(argv)
    if a.cmd == "demo":
        scene = synth.Scene(seed=a.seed)
        tracers, planted = synth.tracers(scene)
        result = report.evaluate(
            tracers,
            voxel_um=8.64,
            refs=scene.reference(),
            label=scene.winding,
            label_name="synthetic truth",
            sheet_spacing=scene.spacing,
        )
        result["planted"] = planted
        report.write(result, a.out)
        sys.stdout.write(report.summary(result))
        return 0

    tracers = {n: load_any(p, a.trace_scale, a.trace_offset) for n, p in a.trace}
    refs = (
        load_any(a.reference, a.reference_scale, a.reference_offset)
        if a.reference
        else None
    )
    if a.crop:
        lo, hi = a.crop[:3], a.crop[3:]
        tracers = {n: report.clip(c, lo, hi) for n, c in tracers.items()}
        refs = report.clip(refs, lo, hi) if refs else None
    label, label_name = None, None
    if a.field:
        if a.field.suffix == ".npy":
            vol = np.load(a.field, mmap_mode="r")
        else:
            import zarr  # optional

            vol = zarr.open(str(a.field), mode="r")
        label = sheet.field_label(vol, a.sheet_step, a.field_scale, a.field_offset)
        label_name = f"field {a.field.name}"
    elif a.spiral_fit:
        label, label_name = (
            sheet.spiral_label(a.spiral_fit),
            f"spiral {a.spiral_fit.name}",
        )
    result = report.evaluate(
        tracers,
        a.voxel_um,
        refs,
        label,
        label_name,
        a.sheet_spacing,
        reference.RefParams(radius=a.radius),
        workers=a.workers,
    )
    report.write(result, a.out)
    sys.stdout.write(report.summary(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
