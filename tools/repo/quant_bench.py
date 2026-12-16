"""Compare native BF16 with weight-only and weight + input emulation on raw CT cubes."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np


def check_surface_input(log: str, expected: str) -> None:
    """Old native benchmarks always used scaled CT and omitted the marker."""
    markers = [line for line in log.splitlines() if line.startswith("surface_input")]
    if not markers and expected == "scaled":
        return
    if expected not in ("scaled", "raw") or markers != [f"surface_input {expected}"]:
        raise ValueError("native benchmark surface input mismatch")


def dice(a, b):
    size = int(a.sum() + b.sum())
    return 2 * int((a & b).sum()) / size if size else None


def metrics(model, ref, test, border):
    core = slice(border, -border or None)
    a, b = (x[:, core, core, core].astype(np.float64) for x in (ref, test))
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError("nonfinite maps")
    if model == "qual":
        return {
            "probability_mae": float(np.abs(a - b).mean()),
            "byte_delta_gt_one_fraction": float(
                (
                    np.abs(np.rint(255 * a.astype("f")) - np.rint(255 * b.astype("f")))
                    > 1
                ).mean()
            ),
            "dice_by_family": [
                dice(x >= 0.5, y >= 0.5) for x, y in zip(a, b, strict=True)
            ],
        }
    mask = a[0] >= 0
    out = {"band_dice": dice(mask, b[0] >= 0), "reference_voxels": int(mask.sum())}
    if not mask.any():
        return out
    u, v = a[1][mask], b[1][mask]
    n, m = a[2:, mask], b[2:, mask]
    norm = np.linalg.norm(n, axis=0) * np.linalg.norm(m, axis=0)
    valid = norm > 0
    cosine = np.abs((n * m).sum(axis=0)[valid]) / norm[valid]
    angle = np.degrees(np.arccos(np.clip(cosine, 0, 1)))
    return {
        **out,
        "wrapped_mae_turns": float(np.abs(u - v - np.rint(u - v)).mean()),
        "median_integer_offset": int(np.rint(np.median(v - u))),
        "phase_mae_turns": float(np.abs(u - v).mean()),
        "phase_p95_turns": float(np.quantile(np.abs(u - v), 0.95)),
        "level_change_fraction": float((np.rint(u) != np.rint(v)).mean()),
        "undefined_normals": int((~valid).sum()),
        "axis_median_deg": float(np.median(angle)) if angle.size else None,
    }


def ridge_counts(worker, device, maps, border):
    cmd = [worker.resolve(), "ridge", device, str(maps.shape[-1]), str(border)]
    data = subprocess.check_output(cmd, input=maps.tobytes())
    counts = []
    offset = 0
    for _ in range(2):
        count = int(np.frombuffer(data, "=u4", 1, offset)[0])
        offset += 4 + 40 * count  # Ten float32 fields per RidgeNode.
        counts.append(count)
    if offset != len(data):
        raise ValueError("invalid ridge output")
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("model", choices=["qual", "winding"])
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("side", type=int)
    parser.add_argument("cubes", nargs="+", type=Path)
    parser.add_argument("--border", type=int, default=8)
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--surface-input",
        choices=("scaled", "raw"),
        default="scaled",
        help="CT scale shared by all Winding arms (default: scaled)",
    )
    parser.add_argument(
        "--ridge-worker", type=Path, help="native sprezzatura-nn for Qual node counts"
    )
    args = parser.parse_args()
    side = args.side
    if not 0 <= 2 * args.border < side:
        parser.error("invalid border")
    if args.ridge_worker and (args.model != "qual" or args.border < 8):
        parser.error("ridge counts require Qual and a border of at least 8")
    shape = (len(args.cubes), 2 if args.model == "qual" else 5, side, side, side)
    report = {
        "model": args.model,
        "side": side,
        "border": args.border,
        "device": args.device,
        "windows": [],
    }
    env = os.environ.copy()
    if args.model == "winding":
        report["surface_input"] = args.surface_input
        env["SPREZZATURA_NN_SURFACE_INPUT"] = args.surface_input
    elif args.surface_input != "scaled":
        parser.error("raw surface input requires Winding")
    for key, file in (("checkpoint", args.checkpoint), ("binary", args.binary)):
        with file.open("rb") as stream:
            report[key + "_sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        with open(Path(tmp) / "ct", "wb") as stream:
            for path in args.cubes:
                ct = path.read_bytes()
                if len(ct) != side**3:
                    parser.error(f"{path} needs {side**3} bytes")
                stream.write(ct)
                report["windows"].append(
                    {"name": path.name, "sha256": hashlib.sha256(ct).hexdigest()}
                )
        for mode in ("bf16", "weights", "both"):
            path = directory / f"{mode}.bin"
            cmd = [
                args.binary.resolve(),
                args.device,
                args.model,
                args.checkpoint,
                str(side),
                mode,
            ]
            with open(Path(tmp) / "ct", "rb") as src, path.open("wb") as dst:
                process = subprocess.run(
                    cmd,
                    env=env,
                    stdin=src,
                    stdout=dst,
                    stderr=subprocess.PIPE,
                    text=True,
                    check=False,
                )
                sys.stderr.write(process.stderr)
                process.check_returncode()
                if args.model == "winding":
                    check_surface_input(process.stderr, args.surface_input)
            if path.stat().st_size != np.prod(shape) * 4:
                raise ValueError(f"wrong map size for {mode}")
            maps = np.memmap(path, dtype="=f4", mode="r", shape=shape)
            if mode == "bf16":
                ref = maps
            else:
                for i, row in enumerate(report["windows"]):
                    row[mode] = metrics(args.model, ref[i], maps[i], args.border)
            if args.ridge_worker:
                for i, row in enumerate(report["windows"]):
                    row.setdefault("ridge_counts", {})[mode] = ridge_counts(
                        args.ridge_worker, args.device, maps[i], args.border
                    )
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
