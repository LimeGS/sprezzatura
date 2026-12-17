"""Calibrate 21 Fiber9Q candidates on S5 and compare paired 9 µm S1A traces."""

import argparse
import json
import os
import shutil
import subprocess
import tempfile
import time
from functools import lru_cache
from pathlib import Path

import torch
from fiber9.prepare import atomic, save_json, sha256

from . import (
    diag_geometry,
    diag_images,
    diag_maps,
    diag_report,
    diag_worker,
    map_inputs,
    run,
)
from . import diag_plan as p
from .context_report import _write
from .map_models import LABELS


def build(cache, hw):
    exe = run.build(cache / "preb4-bin", hw["device"] == "cuda", hw.get("sm", 120))
    subprocess.run([exe, "selftest"], check=True)
    return exe


def _receipt(path, identity, doc):
    data = {**identity, **doc}
    save_json(path, {**data, "digest": run.digest(data)})
    return data


def _load(path, identity, row, device, schedule, files=()):
    try:
        data = json.loads(path.read_text())
        digest = data.pop("digest")
        if (
            any(data[f] != v for f, v in identity.items())
            or run.digest(data) != digest
            or set(data["native"]) != {p.trial(k, pair) for k, pair in schedule}
            or any(sha256(path.parent / f) != data["sha256"][f] for f in files)
        ):
            return None
        for k, pair in schedule:
            diag_worker.check_trace(
                row, data["native"][p.trial(k, pair)], k, pair, device
            )
        return data
    except (OSError, ValueError, KeyError, TypeError, AttributeError, IndexError):
        return None


def _calibration(cohort, worker, bindings, device, tmp, folder, pin):
    docs = []
    for i, row in enumerate(cohort.splits["calibration"], 1):
        dest = folder / "calibration" / row["id"]
        identity = {"id": row["id"], "protocol_sha": pin}
        ready = {}
        missing = []
        for key in p.INTERNAL:
            jobs = [(key, pair) for pair in p.GRID]
            data = _load(
                dest / f"{key}.json", {**identity, "model": key}, row, device, jobs
            )
            if data:
                ready[key] = data
            else:
                missing.extend(jobs)
        print(
            f"S5 {i}/3 · {row['id']} · {len(ready)}/21 candidatos recuperados",
            flush=True,
        )
        if missing:
            with tempfile.TemporaryDirectory(dir=tmp) as td:
                stage = Path(td)
                run.prepare_calibration(cohort, row, stage)
                partial = {}

                def accept(
                    key,
                    rec,
                    net,
                    blend_s,
                    partial=partial,
                    ready=ready,
                    dest=dest,
                    identity=identity,
                ):
                    records = partial.setdefault(key, {})
                    records[rec["id"]] = rec
                    if len(records) == len(p.GRID):
                        ready[key] = _receipt(
                            dest / f"{key}.json",
                            {**identity, "model": key},
                            {"native": records, "net": net, "blend_s": blend_s},
                        )

                diag_worker.execute(
                    worker(), device, stage, row, bindings, missing, accept
                )
        docs.append(ready)
    cal = [
        p.pool(k, pair, "grid", [d[k]["native"][p.trial(k, pair)] for d in docs])
        for k in p.INTERNAL
        for pair in p.GRID
    ]
    selection = p.select(cal)
    _write(folder / "calibration.csv", cal)
    save_json(folder / "selection.json", {"protocol_sha": pin, **selection})
    print(
        f"Selección S5 cerrada · {len(cal)} configuraciones · {len(p.schedule(selection)) * 8} trazados únicos en S1A",
        flush=True,
    )
    for method, key in selection["finalists"].items():
        t, h = selection["parameters"][key]
        print(f"  {method} · {key} · T={t / 1000:g} · umbral={h / 1000:g}")
    return cal, selection


def _analyze(row, stage, selection):
    truth = stage / "truth.bin"
    maps = {k: stage / f"{k}.f32" for k in p.ALL}
    finalists = selection["finalists"]
    subset = {k: maps[k] for k in [*p.CHECKPOINTS, *(finalists[m] for m in p.METHODS)]}
    settings = {
        k: {"temperature": t / 1000, "threshold": h / 1000}
        for k, (t, h) in selection["parameters"].items()
    }
    traces = {
        k: stage / (p.trial(k, v) + ".bin") for k, v in selection["parameters"].items()
    }
    print("  Midiendo presencia, huecos, perfiles y separación de fibras", flush=True)
    return {
        "maps": diag_maps.measure(row, truth, maps),
        "geometry": diag_geometry.measure(row, truth, subset),
        "images": diag_images.render(
            row, stage, stage, maps, finalists, traces, settings
        ),
    }


def _validation(cohort, worker, bindings, device, tmp, folder, pin, selection):
    schedule = p.schedule(selection)
    files = [*diag_images.FIGURES, *(p.trial(k, pair) + ".bin" for k, pair in schedule)]
    docs = []
    for i, row in enumerate(cohort.splits["validation"], 1):
        dest = folder / "cubes" / row["id"]
        identity = {
            "id": row["id"],
            "protocol_sha": pin,
            "selection_sha": run.digest(selection),
        }
        doc = _load(dest / "receipt.json", identity, row, device, schedule, files)
        print(
            f"S1A {i}/8 · {row['id']} · {'recuperado' if doc else 'en proceso'}",
            flush=True,
        )
        if not doc:
            with tempfile.TemporaryDirectory(dir=tmp) as td:
                stage = Path(td)
                run.prepare_cube(cohort, row, stage)
                native = {}

                def accept(key, rec, net, blend_s, native=native):
                    native[rec["id"]] = rec

                perf = diag_worker.execute(
                    worker(), device, stage, row, bindings, schedule, accept
                )
                extra = _analyze(row, stage, selection)
                hashes = {}
                for f in files:
                    hashes[f] = sha256(stage / f)
                    with atomic(dest / f) as out:
                        shutil.copyfile(stage / f, out)
                doc = _receipt(
                    dest / "receipt.json",
                    identity,
                    {"native": native, "sha256": hashes, **perf, **extra},
                )
        docs.append(doc)
        save_json(
            folder / "state.json",
            {
                "protocol_sha": pin,
                "selection_sha": identity["selection_sha"],
                "completed": [d["id"] for d in docs],
            },
        )
    return docs


def compare(args):
    cache = args.base / "fiber9q_trace_cache"
    if any(
        p.resolve().is_relative_to(t.resolve())
        for p in (args.out, cache, args.base)
        for t in (args.b3, args.v2)
    ):
        raise ValueError("Keep diagnostic outputs outside training runs")
    torch.set_num_threads(1)
    os.environ.pop("SPREZZATURA_NN_POINTWISE", None)
    os.environ["SPREZZATURA_NN_ALGORITHMS"] = "heuristic"
    cohort = run.data(args.base)
    cache.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=cache.resolve()) as td:
        tmp = Path(td)
        bindings = map_inputs.inputs(cohort, args.b3, args.v2, cache, tmp)
        spec = p.protocol(cohort, args.device, bindings)
        hw = spec["hardware"]
        if args.colab and args.device == "cuda":
            hw["nvcc"] = run.colab_toolkit(cache, hw["sm"], hw["cuda"])
        pin = run.digest(spec)
        folder = args.out / pin[:16]
        print(run.NOTICE)
        print(
            f"{hw.get('gpu', 'CPU')} · 256³ · halo 12 · BF16 · {spec['network_windows']} ventanas de red"
        )
        for k in p.CHECKPOINTS:
            print(f"{LABELS[k]} · SHA-256 {bindings[k]['checkpoint']}")
        print("Destino", folder, flush=True)
        save_json(folder / "protocol.json", spec)

        @lru_cache(maxsize=1)
        def worker():
            return build(cache, hw)

        start = time.monotonic()
        context = (cohort, worker, bindings, args.device, tmp, folder, pin)
        cal, selection = _calibration(*context)
        mid = time.monotonic()
        print(f"Etapa S5 en esta sesión · {(mid - start) / 60:.2f} min", flush=True)
        docs = _validation(*context, selection)
        print(
            f"Etapa S1A en esta sesión · {(time.monotonic() - mid) / 60:.2f} min",
            flush=True,
        )
        diag_report.publish(folder, spec, cal, selection, docs)
        return folder


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("b3", "v2", "out"):
        parser.add_argument("--" + k, type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--colab", action="store_true")
    parser.add_argument("--base", type=Path, default=Path("/content"))
    folder = compare(parser.parse_args())
    print("FIBER9Q_RESULT", folder, flush=True)


if __name__ == "__main__":
    main()
