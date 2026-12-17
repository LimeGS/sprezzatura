"""Compare four checkpoints and five tracing temperatures on eight matched S1A cubes."""

import argparse
import json
import math
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import torch
from fiber9.prepare import atomic, save_json, sha256

from . import (
    context_worker,
    map_images,
    map_inputs,
    map_lattice,
    map_profiles,
    map_report,
    map_stats,
    run,
)
from .map_models import LABELS, MODELS, validate

MILLI = tuple(round(1000 * t) for t in map_stats.TEMPERATURES)
IMAGES = ("maps.png", "temperatures.png")
SIDE, HALO = 256, 12


def _windows(row):
    return math.prod(math.ceil(d / (SIDE - 2 * HALO)) for d in row["shape"])


def protocol(cohort, device, bindings):
    rows = cohort.splits["validation"]
    if (
        sorted(r["shape"] for r in rows) != [[225] * 3] * 6 + [[450] * 3] * 2
        or len({r["id"] for r in rows}) != 8
        or any(
            (r["split"], r["scroll"], r["voxel_size_um"]) != ("validation", "s1a", 9)
            for r in rows
        )
    ):
        raise ValueError("Expected the eight 9 µm S1A validation cubes")
    validate(bindings)
    windows = sum(map(_windows, rows))
    return {
        **run.protocol(cohort, device),
        "schema": "fiber9q-map-study-2",
        "window": SIDE,
        "border": HALO,
        "models": list(MODELS),
        "windows_per_model": windows,
        "network_windows": windows * len(MODELS),
        "traces": len(rows) * len(MODELS) * len(MILLI),
        "weights": {
            k: {f: v for f, v in b.items() if f != "path"} for k, b in bindings.items()
        },
        "temperatures": list(map_stats.TEMPERATURES),
        "transform": "sigmoid(logit(V+H)/T), unchanged conditional V:H, before ridge detection",
        "min_strength": 0.25,
        "density": [0.05, 0.1, 0.2],
        "threshold": [0.25, 0.5, 0.75],
        "map_support": "Unique annotated V/H cells. Top-k per cube in raw FP32 order with ZYX ties. Equal V/H abstain.",
        "neighbourhood": "Exact and within 1 voxel (9 µm), distinct from trace scoring at 18 µm.",
        "lattice": "Top 10% with correct family vs rasterized same-family traces, paired on human cells",
        "entropy": "Binary entropy in bits. Intermediate mass uses 0.1 < p < 0.9.",
        "profiles": "Mean of available cube summaries. Width is median apparent FWHM within a cube. Tube and Gaussian shapes are hypothetical, not human diameters.",
        "timing": "Network including FP32 download shared across T. Per-T ridge includes transform. GPU peaks cover a worker, including warm-up.",
        "scope": "Exploratory S1A validation. B3 selection uses S1A. No S3 evaluation or checkpoint updates.",
    }


def check_record(row, rec, device):
    c = row["counts"]
    v, h = c["vertical"], c["horizontal"]
    peak = rec["pool_peak_bytes"]
    if (
        rec["id"] != row["id"]
        or rec["zyx"] != row["shape"]
        or rec["side"] != SIDE
        or rec["halo"] != HALO
        or rec["windows"] != _windows(row)
        or rec["values"] != 2 * math.prod(row["shape"])
        or not 0 < rec["network_s"] < math.inf
        or not 0 <= rec["warmup_s"] < math.inf
        or (device == "cuda" and (type(peak) is not int or peak <= 0))
        or (device == "cpu" and peak is not None)
        or tuple(r["temperature_milli"] for r in rec["traces"]) != MILLI
    ):
        raise ValueError("Unexpected native sweep or memory measurement")
    for tr in rec["traces"]:
        m = tr["metrics"]
        if (
            m["pitch_um"] != 9
            or m["tolerance_voxels"] != 2
            or [m[f]["truth_runs"] for f in ("v", "h", "all")] != [v, h, v + h]
            or m["excluded_ambiguous_runs"] != c["instances"] - v - h
            or any(
                not 0 <= tr[k] < math.inf for k in ("ridge_s", "link_s", "save_score_s")
            )
            or any(
                type(tr[k]) is not int or tr[k] < 0
                for k in ("nodes_v", "nodes_h", "kinks")
            )
        ):
            raise ValueError("Invalid native timings, geometry or family counts")


def groups(rows, tmp):
    """Limit scratch use. One worker per model and group amortizes full warm-ups."""
    limit = shutil.disk_usage(tmp).free - (1 << 30)
    batch = []
    used = 0
    for r in rows:
        # Each model has two FP32 maps. Reserve extra room for the CT and traces.
        size = (8 * len(MODELS) + 8) * math.prod(r["shape"])
        if size > limit:
            raise OSError(
                "Falta espacio local para los mapas de un cubo. Liberá al menos 5 GiB."
            )
        if used + size > limit or len(batch) == 4:
            yield batch
            used = 0
            batch = []
        batch.append(r)
        used += size
    if batch:
        yield batch


def analyze(row, stage, key):
    truth = stage / "truth.bin"
    maps = np.memmap(
        stage / f"{key}.f32", mode="r", dtype="<f4", shape=(2, *row["shape"])
    )
    stats = map_stats.measure(row, truth, maps)
    stats["lattice"] = map_lattice.lattice(
        row, truth, maps, [stage / f"fibres-{t}.bin" for t in MILLI]
    )
    return stats, map_profiles.profiles(row, truth, maps)


def _files():
    return [*IMAGES, *(f"{m}-{t}.bin" for m in MODELS for t in MILLI)]


def _cached(dest, row, pin, device):
    try:
        doc = json.loads((dest / "receipt.json").read_text())
        checksum = doc.pop("digest")
        if (
            doc["id"] != row["id"]
            or doc["protocol_sha"] != pin
            or run.digest(doc) != checksum
            or set(doc["models"]) != set(MODELS)
            or any(sha256(dest / f) != doc["sha256"][f] for f in _files())
        ):
            return None
        for m in MODELS:
            check_record(row, doc["models"][m]["native"], device)
        return doc
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return None


def _batch(rows, cohort, exe, bindings, device, work, folder, pin, accept):
    stages = {r["id"]: work / r["id"] for r in rows}
    records = {r["id"]: {} for r in rows}
    jobs = []
    for r in rows:
        stage = stages[r["id"]]
        run.prepare_cube(cohort, r, stage)
        jobs.append({"id": r["id"], "zyx": r["shape"], "folder": str(stage)})
    task = work / "jobs.json"
    save_json(task, jobs)

    def consume(row, rec):
        check_record(row, rec, device)
        name = row["id"]
        stage = stages[name]
        dest = folder / "cubes" / name
        raw = stage / "presence.f32"
        if raw.stat().st_size != 4 * rec["values"]:
            raise ValueError("Truncated V/H maps")
        raw.replace(stage / f"{key}.f32")
        for t, tr in zip(MILLI, rec["traces"], strict=True):
            src = stage / f"fibres-{t}.bin"
            run.verify_traces(src, tr["metrics"])
            with atomic(dest / f"{key}-{t}.bin") as out:
                shutil.copyfile(src, out)
        print(
            f"  {name} · {rec['windows']} ventanas · red y mapas {rec['network_s']:.2f} s · 5 trazados",
            flush=True,
        )
        stats, profiles = analyze(row, stage, key)
        records[name][key] = {"native": rec, "maps": stats, "profiles": profiles}

        # Publish as soon as the final model finishes this cube. A later
        # interrupted worker need not invalidate already verified outputs.
        if key != MODELS[-1]:
            return
        meta = map_images.render(row, stage, dest)
        doc = {
            "protocol_sha": pin,
            "id": name,
            "models": records[name],
            "images": meta,
            "sha256": {f: sha256(dest / f) for f in _files()},
        }
        save_json(dest / "receipt.json", {**doc, "digest": run.digest(doc)})
        accept(doc)

    for key in MODELS:
        b = bindings[key]
        print(f"{LABELS[key]} · {len(rows)} cubos · BF16", flush=True)
        context_worker.profile_stream(
            [
                exe,
                device,
                b["kind"],
                b["path"],
                b["pin"],
                b["checkpoint"],
                task,
                str(SIDE),
                "sweep",
                str(HALO),
            ],
            rows,
            consume,
        )


def compare(args):
    cache = args.base / "fiber9q_trace_cache"
    if any(
        p.resolve().is_relative_to(t.resolve())
        for t in (args.b3, args.v2)
        for p in (args.out, cache, args.base)
    ):
        raise ValueError(
            "Keep benchmark outputs and scratch outside training directories"
        )
    torch.set_num_threads(1)
    os.environ.pop("SPREZZATURA_NN_POINTWISE", None)
    os.environ["SPREZZATURA_NN_ALGORITHMS"] = "heuristic"
    cohort = run.data(args.base)
    rows = cohort.splits["validation"]
    cache.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=cache) as temp:
        tmp = Path(temp)
        bindings = map_inputs.inputs(cohort, args.b3, args.v2, cache, tmp)
        spec = protocol(cohort, args.device, bindings)
        hw = spec["hardware"]
        if args.colab and args.device == "cuda":
            hw["nvcc"] = run.colab_toolkit(cache, hw["sm"], hw["cuda"])
        pin = run.digest(spec)
        folder = args.out / pin[:16]
        print(
            f"{spec['network_windows']} ventanas + calentamiento · {spec['traces']} trazados previstos"
        )
        for key in MODELS:
            print(f"{LABELS[key]} · SHA-256 {bindings[key]['checkpoint']}")
        print(run.NOTICE)
        print("Destino", folder, flush=True)
        save_json(folder / "protocol.json", spec)
        done = {}
        for r in rows:
            name = r["id"]
            doc = _cached(folder / "cubes" / name, r, pin, args.device)
            if doc:
                done[name] = doc
        missing = [r for r in rows if r["id"] not in done]

        def progress():
            save_json(
                folder / "state.json",
                {"planned": len(rows), "completed": list(done), "protocol_sha": pin},
            )
            print(f"Cubos verificados {len(done)}/{len(rows)}", flush=True)

        def accept(doc):
            done[doc["id"]] = doc
            progress()

        progress()
        if missing:
            (folder / "results.json").unlink(missing_ok=True)
            exe = run.build(
                cache / "map-bin-four", args.device == "cuda", hw.get("sm", 120)
            )
            subprocess.run([exe, "selftest"], check=True)
            for batch in groups(missing, tmp):
                with tempfile.TemporaryDirectory(dir=tmp) as stage:
                    _batch(
                        batch,
                        cohort,
                        exe,
                        bindings,
                        args.device,
                        Path(stage),
                        folder,
                        pin,
                        accept,
                    )
        map_report.publish(folder, spec, [done[r["id"]] for r in rows])
        return folder


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("b3", "v2", "out"):
        parser.add_argument("--" + k, type=Path, required=True)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--colab", action="store_true")
    parser.add_argument("--base", type=Path, default=Path("/content"))
    folder = compare(parser.parse_args())
    print("FIBER9Q_RESULT", folder, flush=True)


if __name__ == "__main__":
    main()
