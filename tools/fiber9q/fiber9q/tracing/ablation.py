"""Trace V2-6000 with individual auxiliary predictions and larger BF16 windows."""

import argparse
import os
import re
import subprocess
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from fiber9.prepare import save_json

from . import contexts, run
from .ablation_export import SIDES
from .ablation_report import publish
from .context_selection import select_context
from .context_worker import CudaMemoryError
from .trace_ckpts import Candidate
from .trace_inputs import QUAL_SHA, qual_checkpoint

THRESHOLDS = (150, 200, 250, 300, 350)
QUAL_SIDES = (192, 256, 320)
VARIANTS = {
    "A": "Base V/H",
    "B": "Umbral calibrado en S5",
    "C": "Desplazamiento transversal",
    "D": "Dirección axial",
    "E": "Afinidad de enlaces",
    "F": "Centro, dirección, desplazamiento y afinidades",
    "G": "Qual V2",
    "H": "Confianza de centro",
}


@dataclass(frozen=True)
class Trial:
    variant: str
    side: int
    milli: int = 250
    role: str = "validation"

    def __post_init__(self):
        sides = QUAL_SIDES if self.variant == "G" else SIDES
        if (
            self.variant not in VARIANTS
            or self.side not in sides
            or self.milli not in THRESHOLDS
            or (self.milli != 250 and self.variant != "B")
            or self.role not in ("calibration", "validation")
            or (
                self.role == "calibration" and (self.variant != "B" or self.side != 192)
            )
        ):
            raise ValueError("Invalid trial")

    @property
    def key(self) -> str:
        if self.role == "calibration":
            return f"S5-{self.milli}"
        return f"{self.variant}@{self.side}"


def matrix(threshold: int) -> list[Trial]:
    # Finish the two most informative blocks first. Leave experimental
    # memory-intensive shapes at the end and isolate them by process.
    return [
        Trial(code, side, threshold if code == "B" else 250)
        for side, variants in (
            (192, "AGBCDEHF"),
            (264, "ABCDEHF"),
            (224, "AF"),
            (256, "AGF"),
            (288, "AF"),
            (320, "AGF"),
            (384, "AF"),
        )
        for code in variants
    ]


def select_threshold(results: dict[int, dict]) -> tuple[int, list[dict]]:
    """Rank only the predeclared S5 grid. Prefer the default on an exact tie."""
    if set(results) != set(THRESHOLDS):
        raise ValueError("Incomplete S5 calibration")
    scores = []
    for milli, r in results.items():
        if (
            r["role"] != "calibration"
            or r["variant"] != "B"
            or r["side"] != 192
            or r["min_strength"] != milli / 1000
        ):
            raise ValueError("Mixed calibration roles or thresholds")
        s = r["summary"]
        scores.append(
            {
                "milli": milli,
                "balanced_continuity": s["balanced_continuity"],
                "recall": s["all"]["skeleton_recall"],
                "paths": s["all"]["predicted_paths"],
            }
        )
    scores.sort(
        key=lambda x: (
            -x["balanced_continuity"],
            -x["recall"],
            abs(x["milli"] - 250),
            x["milli"],
        )
    )
    return scores[0]["milli"], scores


def _unavailable(trial: Trial, exc: RuntimeError) -> bool:
    if isinstance(exc, CudaMemoryError):
        return True
    # Limit exceptions to known shape refusals. Never suppress integrity
    # failures, NaNs, missing kernels or illegal device access.
    lines = str(exc).splitlines()
    return bool(
        trial.side > 192
        and lines
        and re.match(
            r"^trace: (a tensor is too large for cuDNN|cuDNN has no bfloat16 convolution|cuDNN .*CUDNN_STATUS_NOT_SUPPORTED)",
            lines[-1],
        )
    )


def compare(args) -> Path:
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Activá la GPU en Colab.")
    torch.set_num_threads(1)
    # The 384^3 full-resolution 1x1 layers use native cuBLAS GEMM.
    os.environ.pop("SPREZZATURA_NN_POINTWISE", None)
    os.environ["SPREZZATURA_NN_ALGORITHMS"] = "heuristic"
    print(run.NOTICE, flush=True)
    cache = args.base / "fiber9q_trace_cache"
    cohort = run.data(args.base)
    spec = contexts.protocol(cohort, args.device)
    cal = cohort.splits["calibration"]
    validation = cohort.splits["validation"]
    if (len(cal), len(validation)) != (3, 8) or {r["id"] for r in cal} & set(
        spec["validation"]
    ):
        raise ValueError("Invalid calibration or validation partition")
    spec.update(
        schema="fiber9q-ablation-1",
        calibration=[row["id"] for row in cal],
        windows={"fiber9q": list(SIDES), "qual": list(QUAL_SIDES)},
        calibration_grid_milli=list(THRESHOLDS),
        variants=VARIANTS,
        heads=["V", "H", "centre", "direction_xyz", "offset_xyz", "affinity_zyx_1_4"],
        decode={
            "offset_fraction": 0.5,
            "direction_fraction": 0.5,
            "max_angle_deg": 60,
            "affinity_penalty": 1.5,
            "centre_strength": "0.5 + centre probability",
        },
        algorithm_selection="cuDNN heuristic",
        pointwise="cuBLAS with protected cuDNN fallback",
    )
    hw = spec["hardware"]
    if args.colab and args.device == "cuda":
        hw["nvcc"] = run.colab_toolkit(cache, hw["sm"], hw["cuda"])
    print("Hardware", hw, flush=True)
    print("Verificando V2-006000 y Qual V2…", flush=True)
    candidates, selection = select_context(cohort, args.v2, args.v2, "6000", 1)
    v2 = candidates[0]
    qual = Candidate("Qual-V2", qual_checkpoint(cache, args.qual), QUAL_SHA, 0, None)
    spec["weights"] = {m.label: m.sha256 for m in (v2, qual)}
    folder = args.out / run.digest(spec)[:16]
    save_json(folder / "protocol.json", spec)
    print("Destino", folder, flush=True)
    print("Compilando C++ y verificando el trazador…", flush=True)
    exe = run.build(cache / "ablation-bin", args.device == "cuda", hw.get("sm", 120))
    subprocess.run([exe, "selftest"], check=True)
    failures, results = {}, {}
    with tempfile.TemporaryDirectory(dir=cache) as tmp:

        def evaluate(t):
            candidate = qual if t.variant == "G" else v2
            result = run.evaluate(
                exe,
                spec,
                cohort,
                Path(tmp),
                folder,
                candidate,
                profile_side=t.side,
                trial=t,
            )
            contexts._progress(result)
            return result

        print("Calibrando el umbral en los tres cubos S5…", flush=True)
        calibration = {
            m: evaluate(Trial("B", 192, m, "calibration")) for m in THRESHOLDS
        }
        threshold, ranking = select_threshold(calibration)
        selection.update(
            calibration=ranking, selected_milli=threshold, failures=failures
        )
        print(f"Umbral fijado para B · {threshold / 1000:.3f}", flush=True)
        if threshold == 250:
            print("S5 eligió el umbral original. B repite A como control.", flush=True)
        plan = matrix(threshold)
        items = [
            {
                **asdict(t),
                "key": t.key,
                "windows": contexts.window_count(validation, t.side),
            }
            for t in plan
        ]
        save_json(folder / "plan.json", {"selection": selection, "jobs": items})
        print(
            f"S1A · {len(plan)} configuraciones · {len(plan) * len(validation)} cubos · {sum(i['windows'] for i in items)} ventanas medidas",
            flush=True,
        )
        print(
            "S1A incluye 6 cubos de 225³ y 2 de 450³. Las ventanas grandes "
            "usan relleno por reflexión. El informe separa los dos cubos de 450³.",
            flush=True,
        )
        for idx, t in enumerate(plan, 1):
            print(
                f"\n[{idx}/{len(plan)}] {t.key} · {VARIANTS[t.variant]} · {items[idx - 1]['windows']} ventanas",
                flush=True,
            )
            try:
                results[t.key] = evaluate(t)
            except RuntimeError as exc:
                if args.device != "cuda" or not _unavailable(t, exc):
                    raise
                failures[t.key] = str(exc)
                print(
                    f"{t.key} fuera de la tabla · {str(exc).splitlines()[-1]}",
                    flush=True,
                )
            save_json(
                folder / "state.json",
                {
                    "completed": list(results),
                    "failures": failures,
                    "planned": len(plan),
                },
            )
        if not results:
            raise RuntimeError(
                f"Ninguna configuración terminó. Revisá {folder / 'state.json'}"
            )
    return publish(folder, spec, selection, results, plot=args.plot)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--v2", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--base", type=Path, default=Path("/content"))
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--colab", action="store_true")
    p.add_argument("--plot", action="store_true")
    p.add_argument("--qual", type=Path)
    print("FIBER9Q_RESULT", compare(p.parse_args()), flush=True)


if __name__ == "__main__":
    main()
