"""Compare complete S1A traces at several inference sizes on one device."""

import argparse
import math
import os
import subprocess
import tempfile
from pathlib import Path

import torch
from fiber9.prepare import save_json

from . import run
from .context_report import publish
from .context_selection import select_context
from .context_worker import CudaMemoryError
from .trace_ckpts import Candidate
from .trace_inputs import QUAL_SHA, qual_checkpoint

SIDES = (96, 128, 160, 192)
QUAL_SIDES = (128, 192)


def plan(models: list[Candidate], qual: Candidate) -> list[tuple[Candidate, int]]:
    """Measure shared sizes first. Every V2 step sees every V2 size."""
    return [
        (model, side)
        for side in (*QUAL_SIDES, 96, 160)
        for model in (models + [qual] if side in QUAL_SIDES else models)
    ]


def window_count(rows: list[dict], side: int) -> int:
    return sum(math.prod(math.ceil(n / (side - 32)) for n in r["shape"]) for r in rows)


def protocol(cohort, device: str) -> dict:
    spec = run.protocol(cohort, device)
    del spec["window"]
    spec.update(
        schema="fiber9q-context-1",
        windows={"fiber9q": list(SIDES), "qual": list(QUAL_SIDES)},
        batch=1,
        warmup_windows_per_worker=1,
        trace_time="local CT, tiles, synchronized inference, ridges and linking",
        memory="native allocator high water and optional worker PID samples every 25 ms",
    )
    hw = spec["hardware"]
    hw["threads"] = os.environ.get("SPREZZATURA_NN_THREADS")
    if device == "cuda":
        hw["total_bytes"] = torch.cuda.get_device_properties(0).total_memory
        try:
            hw["driver"] = (
                subprocess.check_output(
                    [
                        "nvidia-smi",
                        "--query-gpu=driver_version",
                        "--format=csv,noheader",
                    ],
                    text=True,
                    stderr=subprocess.DEVNULL,
                    timeout=5,
                )
                .splitlines()[0]
                .strip()
            )
        except (OSError, subprocess.SubprocessError, IndexError):
            hw["driver"] = None
    return spec


def _progress(result: dict):
    p = result["performance"]

    def gib(key):
        return "—" if p[key] is None else f"{p[key] / 2**30:.2f}"

    print(
        f"  Continuidad V/H {result['summary']['balanced_continuity']:.2%} · "
        f"red {p['network_s']:.1f} s · trazado {p['trace_s']:.1f} s · "
        f"{p['effective_mvox_s']:.2f} MVox/s · "
        f"VRAM en GiB · CUDA {gib('pool_peak_bytes')} · PID {gib('process_peak_bytes')}",
        flush=True,
    )


def compare(args) -> Path:
    if not (args.v2 / "last.json").is_file():
        raise FileNotFoundError(f"Falta {args.v2 / 'last.json'}")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Activá la GPU en Colab.")
    torch.set_num_threads(1)
    print(run.NOTICE, flush=True)
    cache = args.base / "fiber9q_trace_cache"
    cohort = run.data(args.base)
    spec = protocol(cohort, args.device)
    rows = cohort.splits["validation"]
    print("Verificando la selección y los pesos V2…", flush=True)
    models, selection = select_context(
        cohort, args.v2, args.previous, args.selection, args.top
    )
    if selection["fallback"]:
        print(selection["fallback"], flush=True)
    source = {
        "traces": "trazado completo a 128³",
        "windows": "validación por ventanas",
        "manual": "selección manual",
    }[selection["source"]]
    print(f"V2 por {source} · pasos {selection['steps']}", flush=True)
    print("Origen", selection["path"], flush=True)
    hw = spec["hardware"]
    if args.colab and args.device == "cuda":
        hw["nvcc"] = run.colab_toolkit(cache, hw["sm"], hw["cuda"])
    print("Hardware", hw, flush=True)
    print("Verificando Qual V2…", flush=True)
    qual = Candidate("Qual-V2", qual_checkpoint(cache, args.qual), QUAL_SHA, 0, None)
    jobs = plan(models, qual)
    root = args.out / run.digest(spec)[:16]
    save_json(root / "protocol.json", spec)
    matrix = [
        {
            "name": f"{m.label}@{side}",
            "sha256": m.sha256,
            "windows": window_count(rows, side),
        }
        for m, side in jobs
    ]
    report = root / ("comparison-" + run.digest([selection, matrix])[:16])
    save_json(report / "plan.json", {"selection": selection, "jobs": matrix})
    print(
        f"{len(jobs)} configuraciones · {len(rows)} cubos por configuración · "
        f"{sum(j['windows'] for j in matrix)} ventanas medidas en una corrida completa",
        flush=True,
    )
    print("Resultados", report, flush=True)
    print("Compilando y verificando el trazador C++20…", flush=True)
    exe = run.build(cache / "context-bin", args.device == "cuda", hw.get("sm", 120))
    subprocess.run([exe, "selftest"], check=True)
    results, failures = {}, {}
    with tempfile.TemporaryDirectory(dir=cache) as tmp:
        for idx, ((candidate, side), entry) in enumerate(
            zip(jobs, matrix, strict=True), 1
        ):
            key = entry["name"]
            print(
                f"\n[{idx}/{len(jobs)}] {key} · {entry['windows']} ventanas", flush=True
            )
            try:
                result = run.evaluate(
                    exe, spec, cohort, Path(tmp), root, candidate, profile_side=side
                )
            except CudaMemoryError as exc:
                failures[key] = str(exc)
                print(f"{key} sin memoria CUDA. Queda fuera de la tabla.", flush=True)
            else:
                results[key] = result
                _progress(result)
            save_json(
                report / "state.json",
                {"completed": list(results), "failures": failures},
            )
    if not results:
        raise RuntimeError(
            f"Ninguna configuración terminó. Revisá {report / 'state.json'}"
        )
    publish(report, spec, {**selection, "failures": failures}, results)
    if args.plot:
        from .context_plot import plot

        plot(report, results)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v2", type=Path, required=True)
    parser.add_argument(
        "--previous", type=Path, required=True, help="Prior 22-model report or root"
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--selection",
        default="auto",
        help="auto, traces, windows or comma-separated steps",
    )
    parser.add_argument("--top", type=int, default=3)
    parser.add_argument("--base", type=Path, default=Path("/content"))
    parser.add_argument("--qual", type=Path)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--colab", action="store_true")
    parser.add_argument("--plot", action="store_true")
    print("FIBER9Q_RESULT", compare(parser.parse_args()), flush=True)


if __name__ == "__main__":
    main()
