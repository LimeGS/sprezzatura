"""Re-evaluate fixed study exports on another native build or GPU. No retraining."""

import argparse
import json
from pathlib import Path

import torch
from quant_geometry import RidgeStream

from .bench import compare, ground_truth, summarize_time
from .data import Cohort
from .export import native, sha, write_json


def bindings(root, study):
    records = study["results"]
    for name, row in records.items():
        if not name.isalnum():
            raise ValueError("invalid arm name")
        candidate = root / name / "candidate" / "manifest.json"
        reference = (
            root / name / "reference" / "manifest.json"
            if name not in ("A", "B", "C")
            else root / "A" / "candidate" / "manifest.json"
        )
        for path, key in ((candidate, "native"), (reference, "reference")):
            if sha(path) != row[key]["manifest_sha256"]:
                raise ValueError("export manifest mismatch")
            info = json.loads(path.read_text())
            if (
                info["checkpoint_sha256"] != row["checkpoint_sha256"]
                or info["config"] != study["config"]["model"]
                or info["side"] != study["config"]["side"]
                or (key == "reference" and info["profile"])
            ):
                raise ValueError("checkpoint, architecture or reference mismatch")
        yield name, candidate, reference, row


def replay(cohort, root, pin, out, bin_dir, device):
    if sha(root / "summary.json") != pin:
        raise ValueError("expected the original study SHA256")
    study = json.loads((root / "summary.json").read_text())
    if study["schema"] != "fiber9q-study-v1" or study["cohort"] != cohort.fingerprint:
        raise ValueError("wrong study format or cohort")
    tasks = list(bindings(root, study))
    worker = bin_dir / "sprezzatura-nn-fiber9"
    ridge = bin_dir / "sprezzatura-nn"
    cfg = study["config"]
    batches = list(cohort.windows("validation", cfg["side"], cfg["windows"]))
    if [b["window"] for b in batches] != json.loads(
        (root / "validation.json").read_text()
    ):
        raise ValueError("validation window identity changed")
    out.mkdir(parents=True, exist_ok=False)
    results = {}

    def run(row, path, key):
        pred, logs, wall = native(
            worker,
            (path, row[key]["manifest_sha256"]),
            row["checkpoint_sha256"],
            batches,
            device=device,
            warmup=cfg["warmup"],
            repeat=cfg["repeat"],
        )
        return pred, summarize_time(logs, wall), logs

    with RidgeStream(ridge, device, cfg["side"], 8) as stream:
        for label, candidate, reference, row in tasks:
            print("Replaying", label, flush=True)
            pred, stats, logs = run(row, candidate, "native")
            if reference == candidate:
                base, refstats, reflogs = pred, stats, logs
            else:
                base, refstats, reflogs = run(row, reference, "reference")
            quality = ground_truth(pred, batches)
            geometry = compare(base, pred, batches, stream, device)
            ratio = refstats["p50_ms"] / stats["p50_ms"]
            results[label] = {
                "manifest_sha256": row["native"]["manifest_sha256"],
                "native": stats,
                "reference": refstats,
                "ratio": ratio,
                "gpu_speedup": ratio if device.startswith("cuda") else None,
                "geometry": geometry["summary"],
                "ground_truth": quality["macro"],
                "same_geometry_summary": geometry["summary"] == row["geometry"],
                "same_truth_summary": quality["macro"] == row["ground_truth"],
            }
            write_json(
                out / f"{label}.json",
                {
                    "geometry": geometry,
                    "metrics": quality,
                    "timings": logs,
                    "reference_timings": reflogs,
                },
            )
            del pred, base
    result = {
        "source_study_sha256": pin,
        "worker": sha(worker),
        "ridge": sha(ridge),
        "device": device,
        "hardware": torch.cuda.get_device_name(0)
        if device.startswith("cuda")
        else "CPU reference",
        "results": results,
        "qualified": False,
    }
    write_json(out / "replay.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("study", type=Path)
    parser.add_argument("sha256")
    parser.add_argument("out", type=Path)
    parser.add_argument("--bin", type=Path, default=Path("build/cpp"))
    parser.add_argument("--device", choices=("cpu", "cuda:0"), default="cpu")
    args = parser.parse_args()
    replay(
        Cohort(args.manifest), args.study, args.sha256, args.out, args.bin, args.device
    )
