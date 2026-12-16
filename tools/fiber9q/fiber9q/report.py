"""Write a compact report from saved measurements without exporting any CT."""

import argparse
import csv
import json
from pathlib import Path

from .export import sha, write_json


def summarize(root):
    summary = json.loads((root / "summary.json").read_text())
    rows = []
    for name, record in summary["results"].items():
        data = json.loads((root / name / "report.json").read_text())
        if (
            data["checkpoint_sha256"] != record["checkpoint_sha256"]
            or data["native"] != record["native"]
        ):
            raise ValueError("different study or stale report")
        windows = data["geometry"]["windows"]
        row = {"variant": name, "updates": record["updates"], "windows": len(windows)}
        metrics = record["ground_truth"]
        for k in (
            "recall_exact",
            "predicted_share",
            "reviewed_fpr",
            "axis_balanced_accuracy",
            "axial_deg",
            "offset_median_samples",
            "continuity",
            "false_bridge_rate",
            "v_qual_recall",
            "h_qual_recall",
        ):
            row[k] = metrics[k]
        row["max_family_mae"] = record["drift_max_family_mae"]
        for index, family in enumerate(("v", "h")):
            families = [w["metrics"]["full"][family] for w in windows]
            dice = [r["dice"] for r in families if r["dice"] is not None]
            row[f"min_{family}_dice"] = min(dice, default=None)
            ridges = [w["metrics"]["ridge"][index] for w in windows]
            for key in ("reference_nodes", "matched_nodes", "candidate_nodes"):
                row[f"{family}_{key}"] = sum(r[key] for r in ridges)
            for key in ("count_change", "unmatched_fraction", "median_samples"):
                row[f"worst_{family}_{key}"] = max(
                    (r[key] for r in ridges if r.get(key) is not None), default=None
                )
        row.update(
            failed_windows=sum(not r["passed"] for r in windows),
            failed_seams=sum(not r["passed"] for r in data["geometry"]["overlaps"]),
            passed_geometry=data["passed_geometry"],
            baseline_A_passed=data["against_A"]["summary"]["passed"],
            worst_parity_mae=data["parity"]["worst"]["family_mae"],
            backend=data["native"]["backend"],
        )
        for k in (
            "quantized",
            "accelerated",
            "samples",
            "p50_ms",
            "p95_ms",
            "forward_ms",
            "windows_per_s",
            "peak_bytes",
            "steady_bytes",
            "export_bytes",
        ):
            row[k] = data["native"][k]
        row["bf16_p50_ms"] = data["reference"]["p50_ms"]
        for k in (
            "inference_ratio",
            "gpu_speedup",
            "checkpoint_bytes",
            "training_s",
            "training_overhead",
            "teacher_training_s",
        ):
            row[k] = data[k]
        rows.append(row)
    return {
        "study_sha256": sha(root / "summary.json"),
        "protocol": summary["config"],
        "cohort": summary["cohort"],
        "timing": summary["device_timing"],
        "hardware": summary["hardware"],
        "torch": summary["torch"],
        "worker": summary["worker"],
        "ridge": summary["ridge"],
        "elapsed_s": summary["elapsed_s"],
        "qualified": False,
        "rows": rows,
    }


def write(root):
    result = summarize(root)
    write_json(root / "comparison.json", result)
    with (root / "comparison.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=result["rows"][0])
        writer.writeheader()
        writer.writerows(result["rows"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    write(parser.parse_args().root)
