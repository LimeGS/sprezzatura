"""Use only V2 step 6000 and published Qual V2 on the paired S1A validation set."""

import argparse
import math
import os
import subprocess
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from fiber9.prepare import save_json

from . import contexts, refine_batch, refine_report, run
from .context_selection import select_context
from .context_worker import CudaMemoryError
from .refine_presence import PASSES, compare_presence
from .trace_ckpts import Candidate
from .trace_inputs import QUAL_SHA, qual_checkpoint

DESCRIPTIONS = {
    "A": "Presencia V/H",
    "C": "Desplazamiento previo 50 %",
    "D": "Dirección fija",
    "E": "Afinidades · voraz",
    "F": "Centro + dirección + afinidades + desplazamiento",
    "G": "Qual V2",
    "H": "Centro",
    "I": "Centro + dirección + afinidades",
    "J": "Desplazamiento previo 5 %",
    "K": "Desplazamiento previo 10 %",
    "L": "Desplazamiento previo 25 %",
    "M": "Desplazamiento 50 % tras enlazar",
    "N": "Desplazamiento 50 % con centro ≥ 0,5",
    "O": "Dirección adaptativa",
    "P": "Enlace global + afinidades",
    "Q": "Supresión a 2,4 vóxeles",
    "R": "TTA · cuatro giros en XY",
    "S": "Control hacia el centro del vóxel",
    "T": "Sin supresión de cadenas",
    "U": "Enlace global sin afinidades",
}


@dataclass(frozen=True)
class Trial:
    variant: str
    side: int = 264
    halo: int = 16
    role = "validation"
    milli = 250

    def __post_init__(self):
        if (
            self.variant not in DESCRIPTIONS
            or type(self.halo) is not int
            or type(self.side) is not int
        ):
            raise ValueError("Invalid refinement trial")
        if self.side == 256:
            if self.halo != 12 or self.variant not in ("A", "G"):
                raise ValueError("256 is reserved for paired controls")
        elif (
            self.side != 264
            or self.variant == "G"
            or self.halo not in (8, 16, 24, 32)
            or (self.halo != 16 and self.variant != "A")
        ):
            raise ValueError("Invalid V2 context")

    @property
    def description(self):
        suffix = f" · halo {self.halo}" if self.variant in ("A", "G") else ""
        return DESCRIPTIONS[self.variant] + suffix

    @property
    def label(self):
        suffix = f"-h{self.halo}" if self.side == 264 and self.halo != 16 else ""
        return f"{self.variant}@{self.side}{suffix}"

    def plan(self, rows):
        core = self.side - 2 * self.halo
        count = sum(math.prod(math.ceil(d / core) for d in r["shape"]) for r in rows)
        return {
            **asdict(self),
            "label": self.label,
            "description": self.description,
            "windows": count,
            "views": 4 if self.variant == "R" else 1,
        }


def matrix():
    return [
        Trial("A"),
        Trial("A", 256, 12),
        Trial("G", 256, 12),
        *(Trial(c) for c in "IFCJKLMNSDOHEUPTQ"),
        *(Trial("A", 264, h) for h in (8, 24, 32)),
        Trial("R"),
    ]


def _protocol(cohort, device, plan):
    spec = contexts.protocol(cohort, device)
    rows = cohort.splits["validation"]
    if (
        len(set(spec["validation"])) != 8
        or sorted(r["shape"] for r in rows) != [[225] * 3] * 6 + [[450] * 3] * 2
        or any(
            (r["scroll"], r["split"], r["voxel_size_um"]) != ("s1a", "validation", 9)
            for r in rows
        )
    ):
        raise ValueError("Expected eight 9 µm S1A validation cubes")
    jobs = [t.plan(rows) for t in plan]
    if (
        len(jobs) != 24
        or len({j["label"] for j in jobs}) != 24
        or {t.variant for t in plan} != set(DESCRIPTIONS)
    ):
        raise ValueError("Incomplete experiment matrix")
    del spec["border"], spec["windows"]
    spec.update(
        schema="fiber9q-refinement-1",
        jobs=jobs,
        tracer="ridge, greedy or sparse global assignment, straight bridges",
        heads=["V", "H", "centre", "direction_xyz", "offset_xyz", "affinity_zyx_1_4"],
        algorithm_selection="cuDNN heuristic and cuBLAS pointwise",
        step=6000,
        min_strength=0.25,
        slab_radius=12,
        offset_gate=0.5,
        default_dedup=1.8,
        stronger_dedup=2.4,
        rotation_degrees=[0, 90, 180, 270],
        rotation_axis="Z",
        probability_passes={k: list(v) for k, v in PASSES.items()},
        map_core=232,
        map_thresholds=[0.25, 0.5, 0.75],
        map_foreground_budgets=[0.05, 0.10, 0.20],
        batch_only_pytorch=[1, 2, 4, 8],
    )
    return spec


def compare(args):
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Activá la GPU en Colab.")
    torch.set_num_threads(1)
    os.environ.pop("SPREZZATURA_NN_POINTWISE", None)
    os.environ["SPREZZATURA_NN_ALGORITHMS"] = "heuristic"
    print(run.NOTICE, flush=True)
    cohort = run.data(args.base)
    plan = matrix()
    spec = _protocol(cohort, args.device, plan)
    cache = args.base / "fiber9q_trace_cache"
    hw = spec["hardware"]
    if args.colab and args.device == "cuda":
        hw["nvcc"] = run.colab_toolkit(cache, hw["sm"], hw["cuda"])
    print("Hardware", hw, flush=True)
    print("Verificando el respaldo final, V2-006000 y Qual V2…", flush=True)
    selected, _ = select_context(cohort, args.v2, args.v2, "6000", 1)
    v2 = selected[0]
    qual = Candidate("Qual-V2", qual_checkpoint(cache, args.qual), QUAL_SHA, 0, None)
    spec["weights"] = {c.label: c.sha256 for c in (v2, qual)}
    folder = args.out / run.digest(spec)[:16]
    save_json(folder / "protocol.json", spec)
    print("Destino", folder, flush=True)
    jobs = spec["jobs"]
    print(
        f"S1A · {len(jobs)} configuraciones · {len(jobs) * 8} evaluaciones · "
        f"{sum(j['windows'] for j in jobs)} ventanas de trazado · "
        f"{sum(j['windows'] * j['views'] for j in jobs)} vistas antes del calentamiento adicional",
        flush=True,
    )
    print("Compilando y verificando el motor nativo…", flush=True)
    exe = run.build(cache / "refine-bin", args.device == "cuda", hw.get("sm", 120))
    subprocess.run([exe, "selftest"], check=True)
    results, failures = {}, {}
    state = {
        "planned": len(plan),
        "completed": [],
        "failures": failures,
        "maps": "pending",
        "batch": "pending",
    }
    with tempfile.TemporaryDirectory(dir=cache) as temp:
        tmp = Path(temp)
        for idx, (trial, job) in enumerate(zip(plan, jobs, strict=True), 1):
            print(
                f"\n[{idx}/{len(plan)}] {trial.label} · {trial.description} · {job['windows']} ventanas",
                flush=True,
            )
            try:
                result = run.evaluate(
                    exe,
                    spec,
                    cohort,
                    tmp,
                    folder,
                    qual if trial.variant == "G" else v2,
                    profile_side=trial.side,
                    trial=trial,
                )
            except CudaMemoryError as exc:
                failures[trial.label] = str(exc)
                print(
                    f"{trial.label} sin memoria CUDA · se reintentará al reanudar",
                    flush=True,
                )
            else:
                results[trial.label] = result
                contexts._progress(result)
            state["completed"] = list(results)
            save_json(folder / "state.json", state)

        traces = refine_report.publish(folder, spec, results, failures, plot=args.plot)
        print("\nComparación de mapas completos antes del trazado", flush=True)
        maps = compare_presence(
            exe, spec, cohort, tmp, folder, v2, qual, traces=results, plot=args.plot
        )
        state["maps"] = "ok"
        save_json(folder / "state.json", state)
    batch = None
    if args.device == "cuda":
        print("\nRendimiento de red independiente · sin enlazado", flush=True)
        batch = refine_batch.benchmark(v2, cohort, folder)
        state["batch"] = {str(row["batch"]): row["status"] for row in batch["rows"]}
    else:
        state["batch"] = "requires_cuda"
    save_json(folder / "state.json", state)
    save_json(folder / "results.json", {**traces, "presence": maps, "batch": batch})
    return folder


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, default=Path("/content"))
    p.add_argument("--v2", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    p.add_argument("--colab", action="store_true")
    p.add_argument("--qual", type=Path)
    p.add_argument("--plot", action="store_true")
    print("FIBER9Q_RESULT", compare(p.parse_args()), flush=True)


if __name__ == "__main__":
    main()
