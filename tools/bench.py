"""Short throughput benchmark of the three heavy stages on one machine.

The harness runs each stage on a small crop for about a minute, reads the
timings that the stage writes into its own receipt and scales them to a
whole scroll. It writes one ``bench.json`` that compares across machines.
See docs/benchmark.md.
"""

import argparse
import json
import math
import os
import platform
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

SCHEMA = "sprezzatura-bench-v1"


def stage_seconds(events):
    """Seconds of each stage from the run's own event log."""
    start, out = {}, {}
    for line in events.read_text().splitlines():
        e = json.loads(line)
        if e.get("event") == "stage.start":
            start[e["stage"]] = e["elapsed_s"]
        elif e.get("event") == "stage.end" and e["stage"] in start:
            out[e["stage"]] = e["elapsed_s"] - start[e["stage"]]
    return out


def run(cmd, log, ok=(0,)):
    """Run one command, keep its output in a log and return (wall s, stdout JSON or None)."""
    start = time.perf_counter()
    with log.open("wb") as err:
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=err, check=False)
    wall = time.perf_counter() - start
    try:
        out = json.loads(proc.stdout.decode().strip().splitlines()[-1])
    except (ValueError, IndexError):
        out = None
    if proc.returncode not in ok:
        tail = log.read_text(errors="replace")[-2000:]
        raise RuntimeError(f"{cmd[0]} {cmd[1]} exited {proc.returncode}: {tail}")
    return wall, out


def text(cmd):
    try:
        return subprocess.run(
            cmd, capture_output=True, text=True, check=False, timeout=20
        ).stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        return ""


def host():
    """Describe the machine so results from different setups can be compared."""
    info = {
        "hostname": platform.node(),
        "kernel": platform.release(),
        "threads": os.cpu_count(),
    }
    cpu = [
        line for line in text(["lscpu"]).splitlines() if line.startswith("Model name")
    ]
    info["cpu"] = cpu[0].split(":", 1)[1].strip() if cpu else platform.processor()
    try:
        mem = Path("/proc/meminfo").read_text().splitlines()[0].split()[1]
        info["ram_gib"] = round(int(mem) / 2**20, 1)
    except (OSError, IndexError, ValueError):
        pass
    gpus = text(
        [
            "nvidia-smi",
            "--query-gpu=name,memory.total,driver_version,pcie.link.gen.current,pcie.link.width.current",
            "--format=csv,noheader",
        ]
    )
    info["gpus"] = [g.strip() for g in gpus.splitlines() if g.strip()]
    return info


def zarr_shape(ct):
    """Shape of a local Zarr v2 array or uint8 NPY file."""
    ct = Path(ct)
    if (ct / ".zarray").is_file():
        return tuple(json.loads((ct / ".zarray").read_text())["shape"])
    return tuple(np.load(ct, mmap_mode="r").shape)


def occupied(level, air, step, full):
    """Fraction of level-0 boxes of ``step`` samples with any sample above ``air``, read
    from a coarse pyramid level. Returns None when the level cannot be read."""
    try:
        if Path(level).suffix == ".npy":
            low = np.load(level, mmap_mode="r")
        else:
            import zarr

            low = zarr.open(str(level), mode="r")
    except Exception as exc:  # noqa: BLE001 - an optional estimate
        print(
            f"bench: cannot read the air level ({exc}); assuming no air",
            file=sys.stderr,
        )
        return None
    data = np.asarray(low[:])
    scale = full[0] / data.shape[0]
    box = max(1, round(step / scale))
    pad = [(0, (-n) % box) for n in data.shape]
    data = np.pad(data > air, pad)
    z, y, x = (n // box for n in data.shape)
    blocks = data.reshape(z, box, y, box, x, box).any(axis=(1, 3, 5))
    return float(blocks.mean())


def crop(shape, size, where):
    """Half-open ZYX crop of ``size`` samples per axis at ``where`` (default the centre)."""
    if where:
        lo = [int(v) for v in where.split(",")]
    else:
        lo = [max(0, n // 2 - size // 2) for n in shape]
    hi = [min(n, a + size) for n, a in zip(shape, lo)]
    if any(h - a < min(size, n) for h, a, n in zip(hi, lo, shape)):
        raise SystemExit(f"crop {lo}+{size} leaves the scan {list(shape)}")
    return lo, hi


def windows(shape, core):
    return math.prod(math.ceil(n / core) for n in shape)


def fibres(a, out, shape, fraction):
    work = out / "fibres"
    work.mkdir()
    lo, hi = crop(shape, a.fibres_crop, a.at)
    config = {
        "schema": "sprezzatura-fibres-v1",
        "ct": {"path": str(Path(a.ct).resolve()), "lo": lo, "hi": hi},
        "spacing_xyz": [a.spacing_um] * 3,
        "precision": a.precision,
        "batch": a.batch,
        "air": a.air,
    }
    (work / "config.json").write_text(json.dumps(config, indent=1) + "\n")
    cmd = [
        a.exe,
        "fibres",
        "--config",
        str(work / "config.json"),
        "--provider",
        a.provider,
    ]
    cmd += [
        "--checkpoint",
        a.fibres_checkpoint,
        "--device",
        a.device,
        "--output",
        str(work / "run"),
    ]
    wall, _ = run(cmd, work / "log.txt")
    r = json.loads((work / "run" / "fibres.json").read_text())
    t, w = r["timing"], r["windows"]
    steady = float(t["wall_seconds"])
    core = 128 - 2 * 16
    scroll = windows(shape, core) * (fraction if fraction is not None else 1.0)
    crop_windows = max(1, int(w["total"]))
    # Air windows cost almost nothing, so scale by the windows that the scroll predicts.
    rate = int(w["predicted"]) / steady if steady > 0 else 0.0
    stream = scroll / rate if rate else None
    tracers = int(r["tracers"])
    trace_per_block = float(t["trace_thread_seconds"]) / max(1, int(r["trace_blocks"]))
    block = int(r["trace_block"]) * 2
    blocks = math.prod(math.ceil(n / block) for n in shape) * (
        fraction if fraction is not None else 1.0
    )
    return {
        "crop_lo_zyx": lo,
        "crop_hi_zyx": hi,
        "process_wall_seconds": round(wall, 2),
        "model_load_seconds": float(r["model_load_seconds"]),
        "measured_seconds": steady,
        "windows_crop": crop_windows,
        "windows_predicted": int(w["predicted"]),
        "windows_per_second": round(rate, 3),
        "read_seconds": float(t["read_seconds"]),
        "worker_seconds": float(t["worker_seconds"]),
        "trace_thread_seconds": float(t["trace_thread_seconds"]),
        "trace_blocks": int(r["trace_blocks"]),
        "tracers": tracers,
        "trace_seconds_per_block_thread": round(trace_per_block, 3),
        "peak_resident_bytes": int(r["peak_resident_bytes"]),
        "scroll_windows": round(scroll),
        "scroll_seconds_stream": round(stream, 1) if stream else None,
        "scroll_seconds_trace_floor": round(blocks * trace_per_block / tracers, 1),
        "receipt": str(work / "run" / "fibres.json"),
    }


def winding(a, out, shape, fraction):
    work = out / "winding"
    (work / "plan" / "winding-surface").mkdir(parents=True)
    n = a.winding_windows
    size, stride = 192, 128
    lo, hi = crop(shape, size + stride * (n - 1), a.at)
    items = []
    for k in range(n):
        for j in range(n):
            for i in range(n):
                z, y, x = (lo[0] + k * stride, lo[1] + j * stride, lo[2] + i * stride)
                items.append(
                    {
                        "id": f"w{k:04d}_{j:04d}_{i:04d}",
                        "lo_zyx": [z, y, x],
                        "shape_zyx": [size] * 3,
                    }
                )
    plan = {
        "schema": "winding-surface-scroll-v1",
        "recipe": "atlas-winding-scroll-reduced-v1",
        "ratio": a.winding_ratio,
        "voxel_spacing_um": a.spacing_um,
        "origin_xyz": [0.0, 0.0, 0.0],
        "frame": "bench",
        "invalid_value": None,
        "air_max": a.air if a.air else None,
        "batch": a.batch,
        "compile": False,
        "windows": items,
    }
    (work / "plan" / "winding-surface" / "PLAN.json").write_text(
        json.dumps(plan) + "\n"
    )
    config = {
        "schema": "sprezzatura-winding-v1",
        "ct": str(Path(a.ct).resolve()),
        "batch": a.batch,
    }
    (work / "config.json").write_text(json.dumps(config, indent=1) + "\n")
    cmd = [
        a.exe,
        "winding",
        "--config",
        str(work / "config.json"),
        "--provider",
        a.provider,
    ]
    cmd += [
        "--checkpoint",
        a.winding_checkpoint,
        "--device",
        a.device,
        "--output",
        str(work / "plan"),
    ]
    wall, r = run(cmd, work / "log.txt")
    if not r or "timing" not in r:
        raise RuntimeError(f"winding returned no timing: {r}")
    t = r["timing"]
    load = float(t["model_load_seconds"])
    steady = float(t["inference_seconds"]) - load
    done = int(r["windows_inferred"]) - int(r["air_windows"])
    rate = done / steady if steady > 0 else 0.0
    scroll = math.prod(max(1, math.ceil((n - size) / stride) + 1) for n in shape)
    scroll *= fraction if fraction is not None else 1.0
    archive = sum(f.stat().st_size for f in (work / "plan").rglob("*.npz"))
    result = {
        "crop_lo_zyx": lo,
        "crop_hi_zyx": hi,
        "process_wall_seconds": round(wall, 2),
        "model_load_seconds": load,
        "measured_seconds": round(steady, 3),
        "windows_inferred": int(r["windows_inferred"]),
        "air_windows": int(r["air_windows"]),
        "windows_per_second": round(rate, 3),
        "read_seconds": float(t["read_seconds"]),
        "write_seconds": float(t["write_seconds"]),
        "sync_seconds": float(t["sync_seconds"]),
        "archive_bytes_per_window": archive // max(1, int(r["windows_inferred"])),
        "scroll_windows": round(scroll),
        "scroll_seconds": round(scroll / rate, 1) if rate else None,
    }
    if not a.keep:
        shutil.rmtree(work / "plan" / "winding-surface" / "tiles", ignore_errors=True)
    return result


def coarse(a, out):
    """Prepare and solve a synthetic resident grid for a fixed iteration budget."""
    work = out / "coarse"
    work.mkdir()
    n = a.coarse_nodes
    shape = [n, n, n]
    z = np.arange(n, dtype=np.uint8)[:, None, None]
    ct = np.broadcast_to(np.where(z % 4 < 2, 255, 0).astype(np.uint8), shape)
    np.save(work / "ct.npy", np.ascontiguousarray(ct))
    recipe = {
        "schema": "sprezzatura-native-v1",
        "frame": "synthetic/planar",
        "calibration": "Two bright and two dark samples per period",
        "sheet_step": 1,
        "grid": {"shape_zyx": shape, "spacing_xyz": [1.0, 1.0, 1.0]},
        "ct": "ct.npy",
        "solver": {
            "mode": "resident",
            "device": a.coarse_device,
            "dtype": a.coarse_dtype,
            "rtol": 1e-30,
            "maxiter": a.coarse_iterations,
        },
    }
    (work / "recipe.json").write_text(json.dumps(recipe, indent=1) + "\n")
    cmd = [
        a.exe,
        "field",
        "--config",
        str(work / "recipe.json"),
        "--output",
        str(work / "f"),
    ]
    wall, result = run(cmd, work / "field.log", ok=(0, 1))
    stages = stage_seconds(work / "f.events.jsonl")
    log = (work / "field.log").read_text(errors="replace")
    found = re.findall(r'\\?"iterations\\?":(\d+)', log + json.dumps(result or {}))
    iterations = int(found[-1]) if found else None
    if "field" not in stages or not iterations:
        raise RuntimeError(f"field stage did not run: {log[-2000:]}")
    nodes = n**3
    prep, solve = stages.get("prepare", 0.0), stages["field"]
    per = solve / iterations
    sx = [s * a.spacing_um / a.coarse_um for s in zarr_shape(a.ct)] if a.ct else None
    scroll_nodes = math.prod(sx) if sx else None
    result = {
        "nodes": nodes,
        "device": a.coarse_device,
        "dtype": a.coarse_dtype,
        "process_wall_seconds": round(wall, 2),
        "prepare_seconds": round(prep, 3),
        "solve_seconds": round(solve, 3),
        "iterations": iterations,
        "seconds_per_iteration": round(per, 5) if per else None,
        "node_iterations_per_second": round(nodes / per) if per else None,
        "prepare_nodes_per_second": round(nodes / prep) if prep else None,
        "note": "synthetic planar grid without fibre rows, fixed iteration budget (not converged by design)",
    }
    if scroll_nodes and per:
        result["scroll_nodes"] = round(scroll_nodes)
        result["scroll_seconds_prepare"] = round(scroll_nodes / (nodes / prep), 1)
        result["scroll_seconds_solve"] = round(
            scroll_nodes * a.scroll_iterations * per / nodes, 1
        )
        result["scroll_iterations_assumed"] = a.scroll_iterations
    if not a.keep:
        for name in ("f", "ct.npy"):
            path = work / name
            shutil.rmtree(path, ignore_errors=True) if path.is_dir() else path.unlink(
                missing_ok=True
            )
    return result


def find(node, key):
    """First integer value of ``key`` anywhere in a JSON tree."""
    if isinstance(node, dict):
        if isinstance(node.get(key), int):
            return node[key]
        node = list(node.values())
    if isinstance(node, list):
        for item in node:
            value = find(item, key)
            if value is not None:
                return value
    return None


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument(
        "--exe", default=shutil.which("sprezzatura") or "build/cpp/sprezzatura"
    )
    p.add_argument(
        "--output", required=True, type=Path, help="new directory for the results"
    )
    p.add_argument("--stages", default="fibres,winding,coarse")
    p.add_argument(
        "--ct", help="local Zarr v2 array or uint8 NPY of the scan at full resolution"
    )
    p.add_argument(
        "--air-level",
        help="coarse pyramid level (Zarr or NPY) to estimate the air share of the scroll",
    )
    p.add_argument("--spacing-um", type=float, default=7.91, help="CT sample pitch")
    p.add_argument("--at", help="ZYX start of the crop, default the scan centre")
    p.add_argument(
        "--air", type=int, default=0, help="samples at or below this value are air"
    )
    p.add_argument(
        "--provider", help="absolute path of providers/pytorch/sprezzatura-ai"
    )
    p.add_argument(
        "--device", default="cuda:0", help="device list, for example cuda:0,cuda:1"
    )
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--precision", default="bf16", choices=["bf16", "fp32"])
    p.add_argument("--fibres-checkpoint")
    p.add_argument(
        "--fibres-crop",
        type=int,
        default=1024,
        help="samples per crop axis (default 8 trace blocks)",
    )
    p.add_argument("--winding-checkpoint")
    p.add_argument(
        "--winding-windows",
        type=int,
        default=4,
        help="windows per crop axis (default 64 windows)",
    )
    p.add_argument(
        "--winding-ratio",
        type=int,
        default=4,
        help="CT samples per field node of the winding grid",
    )
    p.add_argument(
        "--coarse-nodes",
        type=int,
        default=256,
        help="nodes per axis of the synthetic grid",
    )
    p.add_argument("--coarse-iterations", type=int, default=500)
    p.add_argument("--coarse-device", default="cuda:0")
    p.add_argument("--coarse-dtype", default="float32", choices=["float32", "float64"])
    p.add_argument(
        "--coarse-um",
        type=float,
        default=138.24,
        help="coarse field pitch for the scroll estimate",
    )
    p.add_argument(
        "--scroll-iterations",
        type=int,
        default=5000,
        help="PCG iterations assumed for a scroll",
    )
    p.add_argument("--keep", action="store_true", help="keep the stage outputs")
    a = p.parse_args(argv)
    a.exe = str(Path(a.exe).resolve())
    stages = [s for s in a.stages.split(",") if s]
    for s in stages:
        if s not in ("fibres", "winding", "coarse"):
            p.error(f"unknown stage {s}")
    if {"fibres", "winding"} & set(stages) and not (a.ct and a.provider):
        p.error("fibres and winding need --ct and --provider")
    if "fibres" in stages and not a.fibres_checkpoint:
        p.error("fibres needs --fibres-checkpoint")
    if "winding" in stages and not a.winding_checkpoint:
        p.error("winding needs --winding-checkpoint")
    a.output.mkdir(parents=True)
    shape = zarr_shape(a.ct) if a.ct else None
    fraction = (
        occupied(a.air_level, a.air, 96, shape) if a.air_level and shape else None
    )
    report = {
        "schema": SCHEMA,
        "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "host": host(),
        "binary": a.exe,
        "binary_revision": text([a.exe, "doctor"])[:400],
        "scan": {
            "ct": a.ct,
            "shape_zyx": shape,
            "spacing_um": a.spacing_um,
            "occupied_fraction": fraction,
        },
        "options": {
            k: v
            for k, v in vars(a).items()
            if k not in ("output",) and not isinstance(v, Path)
        },
        "stages": {},
    }
    begin = time.perf_counter()
    for stage in stages:
        print(f"bench: {stage}", file=sys.stderr, flush=True)
        try:
            if stage == "fibres":
                report["stages"][stage] = fibres(a, a.output, shape, fraction)
            elif stage == "winding":
                report["stages"][stage] = winding(a, a.output, shape, fraction)
            else:
                report["stages"][stage] = coarse(a, a.output)
        except Exception as exc:  # noqa: BLE001 - one stage must not hide the others
            report["stages"][stage] = {"error": str(exc)}
        (a.output / "bench.json").write_text(json.dumps(report, indent=1) + "\n")
    report["total_seconds"] = round(time.perf_counter() - begin, 1)
    (a.output / "bench.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(summary(report), indent=1))
    return 1 if any("error" in s for s in report["stages"].values()) else 0


def summary(report):
    keys = {
        "fibres": (
            "windows_per_second",
            "scroll_seconds_stream",
            "scroll_seconds_trace_floor",
        ),
        "winding": ("windows_per_second", "scroll_seconds"),
        "coarse": (
            "node_iterations_per_second",
            "scroll_seconds_prepare",
            "scroll_seconds_solve",
        ),
    }
    out = {
        "host": report["host"].get("gpus") or report["host"].get("cpu"),
        "total_seconds": report["total_seconds"],
    }
    for name, stage in report["stages"].items():
        out[name] = stage if "error" in stage else {k: stage.get(k) for k in keys[name]}
    return out


if __name__ == "__main__":
    sys.exit(main())
