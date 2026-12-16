"""Separate numerical fidelity, geometry, supervision and native inference cost."""

import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from scipy.special import softmax

from . import geometry, search
from .export import bundle, load, native, write_json


@torch.inference_mode()
def simulate(model, layers, batches):
    device = next(model.parameters()).device
    side = batches[0]["ct"].shape[-1]
    out = np.empty((len(batches), 1, 16, side, side, side), dtype=np.float32)
    for i, b in enumerate(batches):
        out[i] = model(b["ct"].to(device), layers).cpu().numpy()
    return out


def fidelity(expected, actual):
    """Transport sanity only. Geometry has independent, stricter discrete gates."""
    errors = []
    for a, b in zip(expected, actual, strict=True):
        if a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
            raise ValueError("invalid parity operands")
        delta = np.abs(a - b)
        mae = float(
            np.abs(softmax(a[:, :3], axis=1) - softmax(b[:, :3], axis=1))[:, 1:]
            .mean(axis=(0, 2, 3, 4))
            .max()
        )
        errors.append(
            {
                "logit_mae": float(delta.mean()),
                "logit_max": float(delta.max()),
                "family_mae": mae,
            }
        )
    worst = {k: max(row[k] for row in errors) for k in errors[0]}
    return {
        "windows": errors,
        "worst": worst,
        "passed": worst["family_mae"] <= 0.001 and worst["logit_mae"] <= 0.01,
    }


def compare(ref, pred, batches, ridge, device):
    windows = []
    pairs = []
    for i, (a, b, batch) in enumerate(zip(ref, pred, batches, strict=True)):
        windows.append(geometry.compare(a, b, batch, worker=ridge, device=device))
        if batch["window"]["kind"] == "overlap":
            pairs.append(
                geometry.overlap(ref[i - 1], pred[i - 1], batches[i - 1], a, b, batch)
            )
    return {
        "summary": geometry.summarize(windows, pairs),
        "windows": windows,
        "overlaps": pairs,
    }


def ground_truth(pred, batches):
    windows = [geometry.truth(p, b) for p, b in zip(pred, batches, strict=True)]
    macro = {}
    for key in windows[0]:
        vals = [w[key] for w in windows if w[key] is not None]
        macro[key] = float(np.mean(vals)) if vals else None
    return {"macro": macro, "windows": windows}


def discrete_score(truth):
    """Validation-only selection. Keep the fixed-step comparison independent."""
    m = truth["macro"]
    parts = [
        m[k] for k in ("v_qual_recall", "h_qual_recall", "continuity", "centre_recall")
    ]
    if any(x is None for x in parts):
        return None
    if m["reviewed_fpr"] is not None:
        parts.append(1 - m["reviewed_fpr"])
    if m["false_bridge_rate"] is not None:
        parts.append(1 - m["false_bridge_rate"])
    return float(np.mean(parts))


def summarize_time(logs, wall):
    lat = np.array([t for row in logs for t in row["latency_ms"]])
    return {
        "p50_ms": float(np.median(lat)),
        "p95_ms": float(np.quantile(lat, 0.95)),
        "forward_ms": float(np.median([t for row in logs for t in row["forward_ms"]])),
        "windows_per_s": float(1000 / lat.mean()),
        "process_s": wall,
        "samples": len(lat),
        "peak_bytes": max(r["peak_bytes"] or 0 for r in logs) or None,
        "steady_bytes": logs[-1]["steady_bytes"],
        "accelerated": logs[0]["accelerated"],
        "backend": logs[0]["backend"],
        "quantized": logs[0]["quantized"],
    }


class Bench:
    def __init__(self, bin_dir, device, cfg):
        self.worker = Path(bin_dir) / "sprezzatura-nn-fiber9"
        self.ridge = Path(bin_dir) / "sprezzatura-nn"
        self.device = device
        self.cfg = cfg
        self.cuda = device.startswith("cuda")

    def run(self, root, m, artifact, layers, batches, *, profile=False, short=False):
        binding = bundle(root, m, artifact.pin, layers, self.cfg["side"])
        if self.cuda:
            torch.cuda.empty_cache()
        pred, logs, wall = native(
            self.worker,
            binding,
            artifact.pin,
            batches,
            device=self.device,
            warmup=0 if short else self.cfg["warmup"],
            repeat=1 if short else self.cfg["repeat"],
            profile=profile,
        )
        meta = summarize_time(logs, wall)
        meta.update(
            manifest_sha256=binding[1],
            export_bytes=sum(p.stat().st_size for p in root.iterdir()),
        )
        return pred, meta, logs

    def select(self, out, artifact, calibration, batches):
        """Cost attribution on calibration. Optimize only on the search role."""
        if any(b["window"]["split"] != "search" for b in batches):
            raise ValueError("expected search windows")
        m, _ = load(artifact.path, artifact.pin, self.device)
        m.eval()
        out.mkdir()
        started = time.perf_counter()
        _, _, logs = self.run(
            out / "bf16",
            m,
            artifact,
            {},
            calibration,
            profile=True,
            short=not self.cuda,
        )
        layer_ms = {
            name: [row["layers_ms"][name] for row in logs] for name in m.affines
        }
        inventory = search.calibrate(m, calibration, native_ms=layer_ms)
        inventory.update(backend=logs[0]["backend"], cohort_checkpoint=artifact.pin)
        write_json(out / "calibration.json", inventory)
        write_json(out / "layer_times.json", logs)
        if self.cuda:
            with tempfile.TemporaryDirectory(dir=out) as temp:
                ref, base, _ = self.run(Path(temp) / "ref", m, artifact, {}, batches)
            reference_ms = base["p50_ms"]
        else:
            ref = simulate(m, {}, batches)
            reference_ms = summarize_time(logs, 0)["p50_ms"]

        def evaluate(layers):
            measured = None
            if self.cuda:
                with tempfile.TemporaryDirectory(dir=out) as temp:
                    pred, stats, _ = self.run(
                        Path(temp) / "probe", m, artifact, layers, batches
                    )
                measured = stats["p50_ms"]
            else:
                pred = simulate(m, layers, batches)
            result = compare(ref, pred, batches, self.ridge, self.device)["summary"]
            trial = len(trials)
            trials.append({"layers": layers, "result": result, "latency_ms": measured})
            write_json(probes / f"{trial:05}.json", trials[-1])
            return {**result, "latency_ms": measured}

        profiles = {}
        for label in ("C", "E", "G"):
            probes = out / f"probes-{label}"
            probes.mkdir()
            trials = []
            result = search.optimize(
                inventory,
                evaluate,
                budget=self.cfg["budget"],
                formats=("fp8", "nvfp4") if label == "G" else ("fp8",),
                smooth=label == "E",
                require_smooth=label == "E",
                require_all=label == "G",
                reference_ms=reference_ms,
                timing_source="native" if self.cuda else "emulated",
            )
            profiles[label] = result["layers"] or result["diagnostic_layers"]
            if not profiles[label]:
                raise RuntimeError(
                    f"no supported probe for {label}, check shapes and budget"
                )
            write_json(out / f"{label}.json", result)
            print(
                f"{label} search {len(result['history'])} probes, {result['status']}, experiment uses {len(profiles[label])} layers",
                flush=True,
            )
        write_json(
            out / "protocol.json",
            {
                "calibration": [b["window"] for b in calibration],
                "search": [b["window"] for b in batches],
                "seconds": time.perf_counter() - started,
                "backend": logs[0]["backend"],
                "native_speed": self.cuda,
            },
        )
        return profiles

    def measure(self, folder, artifact, layers, batches, control=None):
        m, _ = load(artifact.path, artifact.pin, self.device)
        m.eval()
        folder.mkdir()
        write_json(folder / "profile.json", layers)
        pred, stats, logs = self.run(folder / "candidate", m, artifact, layers, batches)
        write_json(folder / "timings.json", logs)
        simulation = simulate(m, layers, batches)
        parity = fidelity(simulation, pred)
        paired = compare(simulation, pred, batches, self.ridge, self.device)
        del simulation
        if layers:
            if control is None:
                ref, baseline, ref_logs = self.run(
                    folder / "reference", m, artifact, {}, batches
                )
                write_json(folder / "reference_timings.json", ref_logs)
            else:
                ref, baseline = control
        else:
            ref, baseline = pred, stats
        drift = compare(ref, pred, batches, self.ridge, self.device)
        truth = ground_truth(pred, batches)
        same_truth = truth if ref is pred else ground_truth(ref, batches)
        speed = baseline["p50_ms"] / stats["p50_ms"]
        report = {
            "checkpoint_sha256": artifact.pin,
            "checkpoint_bytes": artifact.path.stat().st_size,
            "training_s": artifact.seconds,
            "updates": artifact.step,
            "metrics": truth,
            "reference_metrics": same_truth,
            "native": stats,
            "reference": baseline,
            "parity": parity,
            "parity_geometry": paired,
            "geometry": drift,
            "inference_ratio": speed,
            "gpu_speedup": speed if self.cuda else None,
            "passed_geometry": drift["summary"]["passed"]
            and parity["passed"]
            and paired["summary"]["passed"],
        }
        return pred, report
