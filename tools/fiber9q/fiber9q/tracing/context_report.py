"""Compare trace quality, latency and GPU memory on matched whole cubes."""

import csv
import math
from pathlib import Path

import numpy as np
from fiber9.prepare import atomic, save_json

from .trace_report import _harmonic

_GIB = 1 << 30
_SECONDS = ("network_s", "predict_ridge_s", "link_s", "save_score_s", "warmup_s")


def _number(x):
    return type(x) in (int, float) and math.isfinite(x) and x >= 0


def performance(
    records: list[dict], shapes: list[list[int]], side: int, *, halo: int = 16
) -> dict:
    """Pool latency samples by window and throughput by unique physical input volume.

    Native and process peaks and sample counts accumulate per worker. The
    worker can be different after resuming a partially completed model.
    """
    if not records or side not in (96, 128, 160, 192, 224, 256, 264, 288, 320, 384):
        raise ValueError("Expected records from a supported context")
    if type(halo) is not int or halo not in (8, 12, 16, 24, 32) or side <= 2 * halo:
        raise ValueError("Unsupported halo")
    sessions = {}
    process_peaks = {}
    pools = []
    times = []
    voxels = 0
    for row, shape in zip(records, shapes, strict=True):
        if len(shape) != 3 or any(type(n) is not int or n <= 0 for n in shape):
            raise ValueError("Invalid cube dimensions")
        expected = math.prod(math.ceil(n / (side - 2 * halo)) for n in shape)
        if (
            row["side"] != side
            or row.get("halo", 16) != halo
            or row["windows"] != expected
            or len(row["window_ms"]) != expected
            or any(not _number(row[field]) for field in _SECONDS)
            or row["predict_ridge_s"] <= 0
            or any(not _number(x) or x == 0 for x in row["window_ms"])
        ):
            raise ValueError("Inconsistent timings or tiling")
        voxels += math.prod(shape)
        times.extend(row["window_ms"])
        worker = row.get("worker_session", "")
        pool, proc, samples = (
            row["pool_peak_bytes"],
            row["process_peak_bytes"],
            row["memory_samples"],
        )
        if (
            any(x is not None and (type(x) is not int or x <= 0) for x in (pool, proc))
            or type(samples) is not int
            or samples < 0
            or (samples == 0) != (proc is None)
        ):
            raise ValueError("Invalid worker memory telemetry")
        sessions[worker] = max(sessions.get(worker, 0), samples)
        if proc is not None:
            process_peaks[worker] = max(process_peaks.get(worker, 0), proc)
        if pool is not None:
            pools.append(pool)
    sums = {field: math.fsum(row[field] for row in records) for field in _SECONDS}
    # network_s is part of predict_ridge_s. The native scorer runs after tracing.
    elapsed = sums["predict_ridge_s"] + sums["link_s"]
    median, p95 = np.percentile(times, [50, 95])
    return {
        **sums,
        "trace_s": elapsed,
        "windows": len(times),
        "volume_voxels": voxels,
        "effective_mvox_s": voxels / 1e6 / elapsed,
        "window_p50_ms": float(median),
        "window_p95_ms": float(p95),
        "pool_peak_bytes": max(pools) if len(pools) == len(records) else None,
        "process_peak_bytes": max(process_peaks.values())
        if len(process_peaks) == len(sessions)
        else None,
        "memory_source": ",".join(sorted({r["memory_source"] for r in records})),
        "memory_samples": sum(sessions.values()),
        "worker_sessions": len(sessions),
        "sampled_sessions": len(process_peaks),
    }


def _gib(x):
    return x / _GIB if x is not None else None


def _row(name, result, cube, quality, perf):
    return {
        "model": name,
        "side": result["side"],
        "cube": cube,
        "balanced_continuity": _harmonic(
            quality["v"]["longest_fraction"], quality["h"]["longest_fraction"]
        ),
        "v_continuity": quality["v"]["longest_fraction"],
        "h_continuity": quality["h"]["longest_fraction"],
        **quality["all"],
        **perf,
        "process_peak_gib": _gib(perf["process_peak_bytes"]),
        "pool_peak_gib": _gib(perf["pool_peak_bytes"]),
        "checkpoint_sha256": result["identity"]["checkpoint"],
    }


def _paired(row, reference):
    """Compare identical weights and cube support at the 128³ operating point."""

    def delta(field, scale=1):
        left, right = row[field], reference.get(field)
        return None if left is None or right is None else (left - right) * scale

    return {
        "balanced_delta_pp": delta("balanced_continuity", 100),
        "continuity_delta_pp": delta("longest_fraction", 100),
        "recall_delta_pp": delta("skeleton_recall", 100),
        "speedup_vs_128": reference["trace_s"] / row["trace_s"] if reference else None,
        "process_delta_gib": delta("process_peak_gib"),
        "pool_delta_gib": delta("pool_peak_gib"),
    }


def _table(rows):
    def fmt(x, scale=1):
        return "—" if x is None else f"{x * scale:.2f}"

    table = [
        (
            "Modelo@lado",
            "Bal.%",
            "Recall%",
            "Δ pp",
            "Ángulo°",
            "Traza s",
            "MVox/s",
            "×128",
            "CUDA GiB",
            "PID GiB",
        )
    ]
    for r in rows:
        table.append(
            (
                r["model"],
                fmt(r["balanced_continuity"], 100),
                fmt(r["skeleton_recall"], 100),
                fmt(r["balanced_delta_pp"]),
                fmt(r["axial_deg"]),
                fmt(r["trace_s"]),
                fmt(r["effective_mvox_s"]),
                fmt(r["speedup_vs_128"]),
                fmt(r["pool_peak_gib"]),
                fmt(r["process_peak_gib"]),
            )
        )
    widths = [max(map(len, col)) for col in zip(*table)]
    for row in table:
        print(
            "  ".join(
                x.rjust(width) if i else x.ljust(width)
                for i, (x, width) in enumerate(zip(row, widths, strict=True))
            )
        )
    print("Bal. combina la continuidad vertical y horizontal con la media armónica.")
    print("Δ pp y ×128 comparan continuidad y velocidad con los mismos pesos a 128³.")
    print(
        "Traza incluye red, crestas y enlaces. MVox/s cuenta cada vóxel del cubo una vez."
    )
    print(
        "CUDA mide el pico del asignador nativo. PID muestra el pico muestreado del proceso. — indica falta de datos."
    )


def _write(path, rows):
    with atomic(path) as tmp, tmp.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def publish(folder: Path, spec: dict, selection: dict, results: dict) -> Path:
    """Publish one row per completed model and size, and one per input cube."""
    if not results:
        raise ValueError("No complete configurations")
    models = {}
    cubes = {}
    baseline = {}
    for name, result in results.items():
        side = result["side"]
        ids = [r["id"] for r in result["cubes"]]
        if ids != spec["validation"] or len(ids) != len(set(ids)):
            raise ValueError("Inconsistent validation cubes")
        models[name] = _row(
            name, result, "S1A", result["summary"], result["performance"]
        )
        cubes[name] = [
            _row(
                name, result, r["id"], r["metrics"], performance([r], [r["zyx"]], side)
            )
            for r in result["cubes"]
        ]
        if side == 128:
            identity = result["identity"]
            baseline[(identity["label"], identity["checkpoint"])] = name

    def rank(name):
        def descending(x):
            return math.inf if x is None else -x

        return (
            descending(models[name]["balanced_continuity"]),
            descending(models[name]["skeleton_recall"]),
            name,
        )

    order = sorted(results, key=rank)
    best = next(
        (
            name
            for name in order
            if name.startswith("V2-")
            and models[name]["balanced_continuity"] is not None
        ),
        None,
    )
    deltas = {}
    for name in order:
        identity = results[name]["identity"]
        ref = baseline.get((identity["label"], identity["checkpoint"]))
        deltas[name] = _paired(models[name], models[ref] if ref else {})
        models[name].update(deltas[name])
        for i, row in enumerate(cubes[name]):
            row.update(_paired(row, cubes[ref][i] if ref else {}))
    # Both memory counters are cumulative since process launch. They are
    # comparable across complete configurations, never individual cubes.
    for name, group in cubes.items():
        for row, record in zip(group, results[name]["cubes"], strict=True):
            row["worker_session"] = record["worker_session"]
            for key in (
                "pool_peak_bytes",
                "pool_peak_gib",
                "process_peak_bytes",
                "process_peak_gib",
                "memory_samples",
            ):
                row["worker_" + key + "_so_far"] = row.pop(key)
            for key in (
                "process_delta_gib",
                "pool_delta_gib",
                "sampled_sessions",
                "worker_sessions",
            ):
                del row[key]
    leaderboard = [models[k] for k in order]
    _write(folder / "leaderboard.csv", leaderboard)
    _write(folder / "cubes.csv", [cube for k in order for cube in cubes[k]])
    save_json(
        folder / "results.json",
        {
            "protocol": spec,
            "selection": selection,
            "order": order,
            "best_v2": best,
            "models": results,
            "vs_128": deltas,
        },
    )
    if selection.get("failures"):
        print(
            f"Comparación parcial. Configuraciones fallidas {len(selection['failures'])}."
        )
    _table(leaderboard)
    if best:
        print("Mejor V2 por continuidad entre las configuraciones completas", best)
    for filename in ("leaderboard.csv", "cubes.csv", "results.json"):
        print(folder / filename)
    return folder
