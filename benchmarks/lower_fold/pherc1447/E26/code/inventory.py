"""Inventory every completed attempt. Always separate trials from accepted pairs."""

import csv
import json
import sys
from pathlib import Path

from campaign import digest, read, require, save


def collect(lab):
    rows = []
    approved = read(lab / "merged/selection.json")
    for source in ("real100", "more", "retry", "diag"):
        for path in sorted((lab / source / "pilot").glob("b_*/*/b_*/done.json")):
            out = path.parents[1]
            d = read(path)
            require(d["signature"] == digest(out / "settings.json"), "settings")
            for key, value in d["output_sha256"].items():
                require(digest(path.parent / key) == value, key)
            name = path.parent.name
            group = out.name
            require(name == out.parent.name and group in ("AB", "CD"), path)
            timings = [
                json.loads(x) for x in (out / "timing.jsonl").read_text().splitlines()
            ]
            runs = [x["wall_s"] for x in timings if x["action"] == "run"]
            for k, item in d["levels"].items():
                turn = path.parent / f"turn_{int(k):04d}"
                rec = turn / "sheet/SHEET-EXTRACT.json"
                solver = read(rec)["fibre_align"] if rec.exists() else {}
                data = {
                    "source": source,
                    "block": name,
                    "group": group,
                    "level": int(k),
                    "paired_for_analysis": approved.get(name, {}).get("source")
                    == "../" + source,
                    "status": item["status"],
                    "iteration_limit": 1200 if source == "retry" else 300,
                    "converged": item.get("converged"),
                    "iterations": solver.get("iterations"),
                    "stop": solver.get("stop_reason"),
                    "flips": solver.get("flipped_faces"),
                    "triangles": item.get("audit", {}).get("triangles", 0),
                    "group_wall_seconds_do_not_sum_levels": runs[0] if runs else None,
                    "receipt_sha256": digest(path),
                }
                rows.append(data)
    with (lab / "attempts.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    stats = {}
    for limit in (300, 1200):
        subset = [r for r in rows if r["iteration_limit"] == limit]
        times = [
            r["group_wall_seconds_do_not_sum_levels"]
            for r in subset
            if r["level"] == -90
        ]
        stats[str(limit)] = {
            "completed_groups": len(times),
            "level_records": len(subset),
            "converged": sum(r["converged"] is True for r in subset),
            "failed": [
                [r["block"], r["group"], r["level"]]
                for r in subset
                if r["converged"] is False
            ],
            "empty": sum(r["status"] == "empty_surface" for r in subset),
            "halo": sum(r["status"] == "halo_only" for r in subset),
            "wall_group_s": sorted(times),
        }
    save(lab / "attempts.json", stats)


if __name__ == "__main__":
    collect(Path(sys.argv[1]))
