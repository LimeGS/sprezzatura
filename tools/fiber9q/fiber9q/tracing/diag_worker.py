"""Bound local tile lifetime and verify native pre-B4 outputs before publication."""

import math
import shutil
import time
from pathlib import Path

import torch
from fiber9.prepare import save_json

from . import context_worker, run
from . import diag_plan as p
from .diag_blend import Mixer


def check_space(row, stage):
    # At most four original caches plus one group of three blended caches.
    maps = len(p.ALL) if row["split"] == "validation" else 6
    need = 8 * (maps * math.prod(row["shape"]) + 7 * p.windows(row) * p.SIDE**3) + (
        2 << 30
    )
    if shutil.disk_usage(stage).free < need:
        raise OSError(
            f"Se necesitan {math.ceil(need / (1 << 30))} GiB locales libres para {row['id']}"
        )


def _check_common(row, rec, device):
    peak = rec["pool_peak_bytes"]
    if (
        rec["zyx"] != row["shape"]
        or rec["side"] != p.SIDE
        or rec["halo"] != p.HALO
        or rec["windows"] != p.windows(row)
        or (device == "cuda" and (type(peak) is not int or peak <= 0))
        or (device == "cpu" and peak is not None)
    ):
        raise ValueError("Incorrect native geometry or pool peak")


def check_trace(row, rec, key, pair, device):
    _check_common(row, rec, device)
    counts = row["counts"]
    v, h = counts["vertical"], counts["horizontal"]
    m = rec["metrics"]
    if (
        rec["id"] != p.trial(key, pair)
        or (rec["temperature_milli"], rec["threshold_milli"]) != tuple(pair)
        or any(
            not 0 <= rec[f] < math.inf for f in ("link_s", "ridge_s", "save_score_s")
        )
        or any(
            type(rec[f]) is not int or rec[f] < 0
            for f in ("nodes_v", "nodes_h", "kinks")
        )
        or m["pitch_um"] != 9
        or m["tolerance_voxels"] != 2
        or m["quadrature_max_voxels"] != 0.5
        or m["distance_cap_um"] != 36
        or [m[f]["truth_runs"] for f in ("v", "h", "all")] != [v, h, v + h]
        or m["excluded_ambiguous_runs"] != counts["instances"] - v - h
    ):
        raise ValueError(f"Invalid native result for {row['id']} / {key} / {pair}")
    run.summarize([m])


def _network(exe, device, stage, row, bindings, keys):
    task = stage / "jobs.json"
    save_json(task, [{"id": row["id"], "zyx": row["shape"], "folder": str(stage)}])
    net = {}
    for key in keys:
        b = bindings[key]
        cmd = [
            exe,
            device,
            b["kind"],
            b["path"],
            b["pin"],
            b["checkpoint"],
            task,
            str(p.SIDE),
            "cache",
            str(p.HALO),
        ]
        records = []
        context_worker.profile_stream(
            cmd, [row], lambda _, rec, records=records: records.append(rec)
        )
        (rec,) = records
        _check_common(row, rec, device)
        if (
            rec["id"] != row["id"]
            or rec["values"] != 2 * math.prod(row["shape"])
            or not 0 < rec["network_s"] < math.inf
            or (stage / "tiles.f32").stat().st_size != 8 * p.SIDE**3 * rec["windows"]
            or (stage / "presence.f32").stat().st_size != 4 * rec["values"]
        ):
            raise ValueError(f"Cache mismatch for {key}")
        (stage / "tiles.f32").replace(stage / f"{key}.tiles")
        (stage / "presence.f32").replace(stage / f"{key}.f32")
        net[key] = rec
    return net


def execute(exe, device, stage, row, bindings, schedule, accept):
    """Stream one network pass per member followed by grouped full-volume replays."""
    stage = Path(stage).resolve()
    check_space(row, stage)
    internal = row["split"] == "calibration"
    members = p.INDIVIDUAL if internal else p.CHECKPOINTS
    if any(k not in (*members, *p.ENSEMBLES) for k, _ in schedule):
        raise ValueError("Unexpected checkpoint for this partition")
    net = _network(exe, device, stage, row, bindings, members)
    mixer = Mixer(stage, row["shape"], device, p.SIDE, p.HALO)
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    # Batch the three methods of each blend to cap live disk usage on 450³.
    groups = [
        members,
        *[list(p.ENSEMBLES)[i : i + 3] for i in range(0, len(p.ENSEMBLES), 3)],
    ]
    times = {}
    for group in groups:
        items = [(k, pair) for k, pair in schedule if k in group]
        if not items:
            continue
        names = list(dict.fromkeys(k for k, _ in items))
        for key in names:
            if key in p.ENSEMBLES:
                start = time.perf_counter()
                mixer.write(
                    *p.ENSEMBLES[key], stage / f"{key}.tiles", stage / f"{key}.f32"
                )
                times[key] = time.perf_counter() - start
        task = stage / "jobs.json"
        jobs = [
            {
                "id": p.trial(k, pair),
                "folder": str(stage),
                "zyx": row["shape"],
                "tiles": str(stage / f"{k}.tiles"),
                "output": str(stage / (p.trial(k, pair) + ".bin")),
                "temperature_milli": pair[0],
                "threshold_milli": pair[1],
            }
            for k, pair in items
        ]
        save_json(task, jobs)
        pairs = iter(items)

        def consume(r, rec, pairs=pairs):
            key, pair = next(pairs)
            check_trace(r, rec, key, pair, device)
            output = stage / (rec["id"] + ".bin")
            run.verify_traces(output, rec["metrics"])
            if internal:
                output.unlink()
            accept(key, rec, net, times.get(key, 0.0))

        context_worker.profile_stream(
            [exe, device, "replay", task, str(p.SIDE), str(p.HALO)],
            [row] * len(jobs),
            consume,
        )
        for key in names:
            if key in p.ENSEMBLES:
                (stage / f"{key}.tiles").unlink()
                if internal:
                    (stage / f"{key}.f32").unlink()
        print(f"  {', '.join(names)} · {len(jobs)} trazados verificados", flush=True)
    peak = torch.cuda.max_memory_allocated() if device == "cuda" else None
    del mixer
    if device == "cuda":
        torch.cuda.empty_cache()
    return {"net": net, "blend_s": times, "torch_peak_bytes": peak}
