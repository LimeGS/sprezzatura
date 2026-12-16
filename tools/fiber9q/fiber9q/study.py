"""Preflight, matched experiments and sealed evaluation for the 9 µm model."""

import argparse
import json
import math
import os
import platform
import time
from pathlib import Path

import torch
from quant_geometry import RidgeStream

from .bench import Bench, compare, discrete_score, fidelity, ground_truth, simulate
from .data import Cohort, collate
from .export import load, sha, write_json
from .model import TINY, Fiber9Q, low
from .quant import schedule
from .report import write
from .train import configure, fit


def preflight(cohort, out, bench, *, configured=False):
    cfg = {
        **bench.cfg,
        "model": bench.cfg["model"] if configured else TINY,
        "side": bench.cfg["side"] if configured else 24,
        "steps": 2,
        "workers": 0,
        "accumulate": 1,
        "warm": 0.0,
        "ramp": 0.0,
        "checkpoint_interval": 0,
    }
    runner = Bench(bench.worker.parent, bench.device, cfg)
    configure(cfg["seed"])
    initial = Fiber9Q(cfg["model"])
    plan = {name: low(formats[-1]) for name, formats in initial.eligible().items()}
    a = fit(cohort, cfg, out, bench.device, layers=plan)[2]
    m, state = load(a.path, a.pin, bench.device)
    if (
        torch.equal(m.head.weight.cpu(), initial.head.weight)
        or not state["optimizer"]["state"]
    ):
        raise RuntimeError("preflight did not update weights")
    rows = [collate([cohort.train(1, cfg["side"], start=2, augment=False)[0]])]
    results = {}
    for label, layers in (("bf16", {}), ("mixed", plan)):
        pred, meta, _ = runner.run(out / label, m, a, layers, rows, short=True)
        result = fidelity(simulate(m, layers, rows), pred)
        del pred
        results[label] = {"timings": meta, **result}
    write_json(out / "check.json", results)
    if not all(row["passed"] for row in results.values()):
        raise RuntimeError(f"preflight parity failed, see {out}/check.json")
    print("Preflight passed", flush=True)
    return results


def checkpoints(artifacts, device, validation):
    """Rank once, after profile search. The fixed-horizon study always uses the last step."""
    rows = []
    for step, artifact in artifacts.items():
        m, state = load(artifact.path, artifact.pin, device)
        scores = ground_truth(simulate(m, state["layers"], validation), validation)
        row = {
            "step": step,
            "sha256": artifact.pin,
            "score": discrete_score(scores),
            "macro": scores["macro"],
        }
        rows.append(row)
    ranked = [row for row in rows if row["score"] is not None]
    return {
        "rows": rows,
        "shortlist": max(ranked, key=lambda r: r["score"]) if ranked else None,
    }


def experiments(cohort, out, bench):
    cfg = bench.cfg
    device = bench.device
    steps = cfg["steps"]
    side = cfg["side"]

    def windows(split):
        return list(cohort.windows(split, side, cfg["windows"]))

    schedules = [(cfg["warm"], cfg["ramp"]), *cfg["ablations"]]
    for w, r in schedules:
        schedule(steps, steps, w, r)
    cuts = [math.floor(w * steps) for w, _ in schedules]
    if min(cuts) < 1 or max(cuts) >= steps:
        raise ValueError(
            "the comparison needs a shared BF16 prefix and at least one QAT update"
        )
    series = {"A": fit(cohort, cfg, out / "train-A", device, milestones=cuts)}
    control = series["A"][steps]
    # All schedules see exactly the same profile, chosen before any fork.
    profiles = bench.select(
        out / "search",
        series["A"][min(cuts)],
        windows("calibration"),
        windows("search"),
    )
    profiles["A"] = {}
    profiles["B"] = {name: low("fp8") for name in Fiber9Q(cfg["model"]).eligible()}
    profiles["D"] = profiles["F"] = profiles["C"]
    variants = [(k, 0) for k in "DEFG"] + [(f"D{i}", i) for i in range(1, len(cuts))]
    for label, i in variants:
        teacher = control if label == "F" else None
        if i:
            profiles[label] = profiles["D"]
        warm, ramp = schedules[i]
        series[label] = fit(
            cohort,
            cfg,
            out / f"train-{label}",
            device,
            layers=profiles[label],
            parent=series["A"][cuts[i]],
            branch=True,
            teacher=teacher,
            warm=warm,
            ramp=ramp,
            loss={"distill_weight": cfg["distill_weight"] if teacher else 0.0},
            milestones=[max(cuts[i] + 1, round(steps * 0.9))],
        )
    validation = windows("validation")
    if not cfg["loss"].get("pu_weight", 1.0) and not any(
        (b["semantic"] == 0).any() for b in validation
    ):
        raise ValueError("reviewed-only mode needs validation windows with negatives")
    write_json(out / "validation.json", [b["window"] for b in validation])
    results = {}
    base = None
    for label in ["A", "B", "C", *(k for k, _ in variants)]:
        print("Validating", label, flush=True)
        source = series.get(label, series["A"])
        art = source[steps]
        folder = out / label
        pred, report = bench.measure(
            folder,
            art,
            profiles[label],
            validation,
            (base, results["A"]["native"]) if label in ("B", "C") else None,
        )
        if label == "A":
            base = pred
        report["training_overhead"] = art.seconds / control.seconds - 1
        report["teacher_training_s"] = control.seconds if label == "F" else 0
        report["against_A"] = (
            report["geometry"]
            if label in ("A", "B", "C")
            else compare(base, pred, validation, bench.ridge, device)
        )
        if label in series:
            write_json(
                folder / "selection.json", checkpoints(source, device, validation)
            )
        report["search_status"] = (
            "control"
            if label in ("A", "B")
            else json.loads(
                (
                    out / "search" / f"{label if label in ('E', 'G') else 'C'}.json"
                ).read_text()
            )["status"]
        )
        report["ckpt"] = str(art.path.relative_to(out))
        report["profile_sha256"] = sha(folder / "profile.json")
        report["qualified"] = False
        write_json(folder / "report.json", report)
        del pred
        results[label] = {
            k: v
            for k, v in report.items()
            if k
            not in (
                "metrics",
                "geometry",
                "against_A",
                "parity_geometry",
                "reference_metrics",
                "parity",
            )
        }
        results[label].update(
            ground_truth=report["metrics"]["macro"],
            geometry=report["geometry"]["summary"],
            parity_geometry=report["parity_geometry"]["summary"],
            against_A=report["against_A"]["summary"],
            parity=report["parity"]["worst"],
            drift_max_family_mae=max(
                w["metrics"]["full"][f]["probability_mae"]
                for w in report["geometry"]["windows"]
                for f in ("v", "h")
            ),
        )
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "configs/smoke.json",
    )
    parser.add_argument("--bin", type=Path, default=Path("build/cpp"))
    parser.add_argument("--device", choices=("cpu", "cuda:0"), default="cpu")
    parser.add_argument("--preflight-only", action="store_true")
    a = parser.parse_args()
    cfg = json.loads(a.config.read_text())
    if a.device != "cpu" and torch.cuda.get_device_capability(0) < (10, 0):
        raise ValueError(
            "the native G arm requires Blackwell NVFP4. Use the trainer separately for emulated QAT"
        )
    if not 16 < cfg["side"] <= 192 or cfg["side"] % 2 ** (
        len(cfg["model"]["widths"]) - 1
    ):
        raise ValueError(
            "side must align to strides and leave an interior after an 8 voxel border"
        )
    a.out.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    cohort = Cohort(a.manifest)
    bench = Bench(a.bin, a.device, cfg)
    protocol = {
        "schema": "fiber9q-study-v1",
        "cohort": cohort.fingerprint,
        "config": cfg,
        "device": a.device,
        "cpu_threads": os.environ.get("SPREZZATURA_NN_THREADS"),
        "torch_threads": torch.get_num_threads(),
        "hardware": torch.cuda.get_device_name(0) if bench.cuda else platform.machine(),
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "worker": sha(bench.worker),
        "ridge": sha(bench.ridge),
        "device_timing": "native CUDA" if bench.cuda else "CPU reference emulation",
        "test_opened": False,
        "reconstruction": {"status": "not_run", "passed": False},
        "production": "bf16",
        "qualified": False,
    }
    write_json(a.out / "protocol.json", protocol)
    write_json(a.out / "cohort.json", cohort.describe())
    preflight(cohort, a.out / "preflight", bench)
    if cfg["model"] != TINY or cfg["side"] != 24:
        preflight(cohort, a.out / "configured-probe", bench, configured=True)
    if not a.preflight_only:
        with RidgeStream(bench.ridge, a.device, cfg["side"], 8) as stream:
            bench.ridge = stream
            results = experiments(cohort, a.out, bench)
            protocol["ridge_measurements"] = stream.requests
        write_json(
            a.out / "summary.json",
            {**protocol, "results": results, "elapsed_s": time.perf_counter() - start},
        )
        write(a.out)
        print("Study SHA256", sha(a.out / "summary.json"))


if __name__ == "__main__":
    main()
