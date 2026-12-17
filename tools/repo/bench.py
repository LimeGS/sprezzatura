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
    import numpy as np

    return tuple(np.load(ct, mmap_mode="r").shape)


def occupied(level, air, step, full):
    """Fraction of level-0 boxes of ``step`` samples with any sample above ``air``, read
    from a coarse pyramid level. Returns None when the level cannot be read."""
    import numpy as np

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


# Share of 96-sample boxes of the scan box that hold a sample above 0, measured on
# level 5 of the 39 public masked scans of the open-data bucket on 2026-12-15 (see
# docs/guides/operations/benchmark.md). "min" is MANBp, the scan with the most air; "max" is 1667,
# the scan with the least. Used when a real run has no --air-level.
OCCUPIED = {"min": 0.029, "p10": 0.130, "mean": 0.243, "p90": 0.330, "max": 0.574}
KEYS = tuple(OCCUPIED)


def band(a, shape):
    """Occupied share of the scan: measured on --air-level, given with --occupied,
    or the band of measured scrolls."""
    if a.occupied is not None:
        return {"source": "--occupied"} | dict.fromkeys(KEYS, a.occupied)
    if a.air_level and shape:
        f = occupied(a.air_level, a.air, 96, shape)
        if f is not None:
            return {"source": "--air-level"} | dict.fromkeys(KEYS, f)
    return {"source": "measured scrolls"} | OCCUPIED


def banded(value, fraction):
    """Scale a whole-box value by each occupied share of the band."""
    if value is None:
        return None
    return {k: round(value * fraction[k], 1) for k in KEYS}


def spiral(path, side):
    """A synthetic scroll: a bright Archimedean spiral sheet of 40-sample pitch and
    8 samples thickness around the centre axis, with noise, in a uint8 NPY file."""
    import numpy as np

    out = np.lib.format.open_memmap(path, mode="w+", dtype=np.uint8, shape=(side,) * 3)
    c = (side - 1) / 2
    y, x = np.mgrid[0:side, 0:side].astype(np.float32) - c
    r = np.hypot(y, x)
    phase = (r - 40 * (np.arctan2(y, x) / (2 * np.pi))) % 40
    sheet = np.where(phase < 8, 180, 25).astype(np.uint8)
    rng = np.random.default_rng(20261215)
    for z in range(side):
        noise = rng.integers(0, 30, size=sheet.shape, dtype=np.uint8)
        out[z] = sheet + noise
    out.flush()
    return path


def windows(shape, core):
    return math.prod(math.ceil(n / core) for n in shape)


def fibres(a, out, shape, scroll_shape, fraction):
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
    scroll = windows(scroll_shape, core)
    crop_windows = max(1, int(w["total"]))
    # Air windows cost almost nothing, so scale by the windows that the scroll predicts.
    rate = int(w["predicted"]) / steady if steady > 0 else 0.0
    stream = scroll / rate if rate else None
    tracers = int(r["tracers"])
    trace_per_block = float(t["trace_thread_seconds"]) / max(1, int(r["trace_blocks"]))
    block = int(r["trace_block"]) * 2
    blocks = math.prod(math.ceil(n / block) for n in scroll_shape)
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
        "scroll_windows": banded(scroll, fraction),
        "scroll_seconds_stream": banded(stream, fraction),
        "scroll_seconds_trace_floor": banded(
            blocks * trace_per_block / tracers, fraction
        ),
        "receipt": str(work / "run" / "fibres.json"),
    }


def winding(a, out, shape, scroll_shape, fraction):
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
    scroll = math.prod(max(1, math.ceil((n - size) / stride) + 1) for n in scroll_shape)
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
        "scroll_windows": banded(scroll, fraction),
        "scroll_seconds": banded(scroll / rate if rate else None, fraction),
    }
    if not a.keep:
        shutil.rmtree(work / "plan" / "winding-surface" / "tiles", ignore_errors=True)
    return result


def real_recipe(a, work):
    """Copy the real recipe with a fixed iteration budget. The copy sits in a directory
    of links to the recipe's own directory, so its relative input paths still resolve."""
    source = Path(a.coarse_recipe).resolve()
    home = work / "recipe"
    home.mkdir()
    for item in source.parent.iterdir():
        if item.name != source.name:
            (home / item.name).symlink_to(item)
    recipe = json.loads(source.read_text())
    solver = recipe.setdefault("solver", {})
    solver["maxiter"] = a.coarse_iterations
    if solver.get("mode") != "session":
        solver["rtol"] = 1e-30  # a session keeps its fixed tolerance
    if a.coarse_device_set:
        solver["device"] = a.coarse_device
    (home / source.name).write_text(json.dumps(recipe, indent=1) + "\n")
    shape = recipe["grid"]["shape_zyx"]
    return home / source.name, math.prod(shape), solver


def coarse(a, out, scroll_shape):
    """Prepare and solve the coarse field for a fixed iteration budget: a synthetic grid,
    or the real recipe of a whole scroll with all its inputs."""
    work = out / "coarse"
    work.mkdir()
    if a.mode == "real":
        config, nodes, solver = real_recipe(a, work)
        return solve(a, work, config, nodes, solver, None)
    import numpy as np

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
    sx = (
        [s * a.spacing_um / a.coarse_um for s in scroll_shape] if scroll_shape else None
    )
    return solve(
        a,
        work,
        work / "recipe.json",
        n**3,
        recipe["solver"],
        math.prod(sx) if sx else None,
    )


def solve(a, work, config, nodes, solver, scroll_nodes):
    cmd = [
        a.exe,
        "field",
        "--config",
        str(config),
        "--output",
        str(work / "f"),
    ]
    wall, result = run(cmd, work / "field.log", ok=(0, 1))
    events = work / "f.events.jsonl"
    stages = stage_seconds(events)
    log = (work / "field.log").read_text(errors="replace")
    found = re.findall(r'\\?"iterations\\?":(\d+)', log + json.dumps(result or {}))
    iterations = int(found[-1]) if found else None
    if not iterations and '"stage":"field","status":"paused"' in events.read_text():
        iterations = solver.get("maxiter")  # a session pauses at its budget
    if "field" not in stages or not iterations:
        raise RuntimeError(f"field stage did not run: {log[-2000:]}")
    prep, field = stages.get("prepare", 0.0), stages["field"]
    per = field / iterations
    real = scroll_nodes is None
    result = {
        "input": "real recipe" if real else "synthetic planar grid without fibre rows",
        "nodes": nodes,
        "device": solver.get("device", "cpu"),
        "dtype": solver.get("dtype", "float64"),
        "process_wall_seconds": round(wall, 2),
        "prepare_seconds": round(prep, 3),
        "solve_seconds": round(field, 3),
        "iterations": iterations,
        "seconds_per_iteration": round(per, 5) if per else None,
        "node_iterations_per_second": round(nodes / per) if per else None,
        "prepare_nodes_per_second": round(nodes / prep) if prep else None,
        "note": "fixed iteration budget, not converged by design",
    }
    if real:
        # The real recipe is the whole scroll: its prepare time is the scroll's.
        scroll_nodes = nodes
    if scroll_nodes and per:
        result["scroll_nodes"] = round(scroll_nodes)
        result["scroll_seconds_prepare"] = round(prep * scroll_nodes / nodes, 1)
        result["scroll_seconds_solve"] = round(
            scroll_nodes * a.scroll_iterations * per / nodes, 1
        )
        result["scroll_iterations_assumed"] = a.scroll_iterations
    if not a.keep:
        for name in ("f", "ct.npy", "recipe"):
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
    p.add_argument(
        "--mode",
        choices=["synthetic", "real"],
        default="synthetic",
        help="synthetic scan and grid, or the real scan and coarse recipe of a scroll",
    )
    p.add_argument("--stages", default="fibres,winding,coarse")
    p.add_argument(
        "--scroll-shape",
        default="12750,9376,9376",
        help="ZYX samples of the scroll that synthetic results scale to (default 175A)",
    )
    p.add_argument(
        "--coarse-recipe",
        help="real mode: the coarse recipe of the whole scroll, with its inputs",
    )
    p.add_argument(
        "--ct", help="local Zarr v2 array or uint8 NPY of the scan at full resolution"
    )
    p.add_argument(
        "--air-level",
        help="coarse pyramid level (Zarr or NPY) to estimate the air share of the scroll",
    )
    p.add_argument(
        "--occupied",
        type=float,
        help="share of the scan box that holds papyrus, instead of the measured band",
    )
    p.add_argument("--spacing-um", type=float, default=7.91, help="CT sample pitch")
    p.add_argument("--at", help="ZYX start of the crop, default the scan centre")
    p.add_argument(
        "--air", type=int, default=0, help="samples at or below this value are air"
    )
    p.add_argument(
        "--provider", help="absolute path of the trusted sprezzatura-nn worker"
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
    p.add_argument(
        "--coarse-device", help="default cuda:0, or the real recipe's device"
    )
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
    a.coarse_device_set = a.coarse_device is not None
    a.coarse_device = a.coarse_device or "cuda:0"
    a.exe = str(Path(a.exe).resolve())
    stages = [s for s in a.stages.split(",") if s]
    for s in stages:
        if s not in ("fibres", "winding", "coarse"):
            p.error(f"unknown stage {s}")
    real = a.mode == "real"
    if {"fibres", "winding"} & set(stages) and not a.provider:
        p.error("fibres and winding need --provider")
    if real and {"fibres", "winding"} & set(stages) and not a.ct:
        p.error("real fibres and winding need --ct")
    if real and "coarse" in stages and not a.coarse_recipe:
        p.error("real coarse needs --coarse-recipe")
    if not real and (a.ct or a.coarse_recipe or a.air_level):
        p.error("--ct, --coarse-recipe and --air-level need --mode real")
    if "fibres" in stages and not a.fibres_checkpoint:
        p.error("fibres needs --fibres-checkpoint")
    if "winding" in stages and not a.winding_checkpoint:
        p.error("winding needs --winding-checkpoint")
    a.output.mkdir(parents=True)
    if real:
        scroll_shape = zarr_shape(a.ct) if a.ct else None
    else:
        scroll_shape = tuple(int(v) for v in a.scroll_shape.split(","))
        if {"fibres", "winding"} & set(stages):
            side = max(a.fibres_crop, 192 + 128 * (a.winding_windows - 1))
            a.ct = str(spiral(a.output / "synthetic-ct.npy", side))
    shape = zarr_shape(a.ct) if a.ct else None
    fraction = band(a, scroll_shape)
    report = {
        "schema": SCHEMA,
        "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "host": host(),
        "binary": a.exe,
        "binary_revision": text([a.exe, "doctor"])[:400],
        "mode": a.mode,
        "scan": {
            "ct": a.ct,
            "shape_zyx": shape,
            "scroll_shape_zyx": scroll_shape,
            "spacing_um": a.spacing_um,
            "occupied": fraction,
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
                report["stages"][stage] = fibres(
                    a, a.output, shape, scroll_shape, fraction
                )
            elif stage == "winding":
                report["stages"][stage] = winding(
                    a, a.output, shape, scroll_shape, fraction
                )
            else:
                report["stages"][stage] = coarse(a, a.output, scroll_shape)
        except Exception as exc:  # noqa: BLE001 - one stage must not hide the others
            report["stages"][stage] = {"error": str(exc)}
        (a.output / "bench.json").write_text(json.dumps(report, indent=1) + "\n")
    report["total_seconds"] = round(time.perf_counter() - begin, 1)
    if not real and not a.keep and a.ct:
        Path(a.ct).unlink(missing_ok=True)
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
