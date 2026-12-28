"""Tabulate pilot diagnostics. Maintain per-level denominators."""

import csv
import math
import sys
from pathlib import Path

from campaign import read, save


def summarize(root):
    blocks = read(root / "metrics.json")
    edges = read(root / "edges.json")
    data = []
    for key, records in sorted(blocks.items()):
        for n in ("90", "91"):
            edge = edges[f"{key}/-{n}"]
            for side, g in enumerate(("AB", "CD")):
                r = records[g + n]
                receipt = read(root / "pilot" / key / g / key / "done.json")
                record = receipt["levels"]["-" + n]
                base = {
                    "block_zyx": key,
                    "level": -int(n),
                    "status": r["status"],
                    "converged": record.get("converged"),
                }
                if r["status"] != "atlas":
                    data.append({**base, "arm": g})
                    continue
                q = records[n][side]
                path = root / "pilot" / key / g / key / f"turn_-0{n}"
                solver = read(path / "sheet/SHEET-EXTRACT.json")["fibre_align"]
                for arm, stage in zip(g, ("before", "after")):
                    m = r["arms"][arm]
                    data.append(
                        {
                            **base,
                            "arm": arm,
                            "iterations": solver["iterations"],
                            "limit": read(path / "config.json")
                            .get("fibre_align", {})
                            .get("iterations", 300),
                            "triangles": record["audit"]["triangles"],
                            "area_mm2": q["area_um2"] / 1e6,
                            "rms_area_pct": 100 * m["area_rms_error"],
                            "p95_area_pct": 100 * r["stretch"][stage]["area"][1],
                            "max_pct": 100 * m["max_error"],
                            "over1": m["over_limit"],
                            "charts": r["charts"] if stage == "after" else None,
                            "cuts_mm": r["cuts_um"] / 1000
                            if stage == "after"
                            else None,
                            "within2_fraction": q["within_2vox"],
                            "unmatched_mm2": q["lost_um2"] / 1e6,
                            "dihedral95_deg": r["p95_dihedral_deg"],
                            "grid_texture_deg": r["texture_grid_only"]["median_deg"]
                            if stage == "before"
                            else None,
                            "crossings": records.get(g + "_crossings"),
                            "self": r["self_crossings"],
                            "orphan": r["orphans"],
                            "normal_disagreements": r["normal_disagreements"],
                            "ct_checked": r["ct_check"]["checked"],
                            "ct_max_abs": r["ct_check"]["max_abs_err_0_255"],
                            "edge_valid": edge.get("valid"),
                            "edge_total": edge.get("total"),
                            "edge_mae_vox": edge.get("mae_vox", [None, None])[side],
                            "edge_p95_vox": edge.get("p95_vox", [None, None])[side],
                        }
                    )
    with (root / "measurements.csv").open("w", newline="") as file:
        writer = csv.DictWriter(
            file, fieldnames=list(dict.fromkeys(k for r in data for k in r))
        )
        writer.writeheader()
        writer.writerows(data)
    rows = []
    for n in (-90, -91):
        for arm in "ABCD":
            sub = [
                r
                for r in data
                if r["level"] == n
                and r["arm"] == arm
                and r["block_zyx"].startswith("b_016")
            ]
            if not sub:
                continue
            area = sum(x["area_mm2"] for x in sub)
            rows.append(
                {
                    "arm": arm,
                    "level": n,
                    "blocks_with_atlas": len(sub),
                    "area_mm2": area,
                    "rms_area_pct": math.sqrt(
                        sum(x["area_mm2"] * x["rms_area_pct"] ** 2 for x in sub) / area
                    ),
                    "max_pct": max(x["max_pct"] for x in sub),
                    "triangles": sum(x["triangles"] for x in sub),
                    "charts": sum(x["charts"] or 0 for x in sub),
                    "cuts_mm": sum(x["cuts_mm"] or 0 for x in sub),
                    "self": sum(x["self"] for x in sub),
                    "crossings": sum(x["crossings"] or 0 for x in sub),
                    "blocks_with_both_turns": sum(
                        x["crossings"] is not None for x in sub
                    ),
                }
            )
    save(root / "fold.json", rows)


if __name__ == "__main__":
    summarize(Path(sys.argv[1]))
