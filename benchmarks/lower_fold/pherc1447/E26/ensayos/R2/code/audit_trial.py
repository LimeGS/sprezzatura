"""Check complete attempt inventory, including excluded solves. Independent of eligibility."""

import csv
import json
from pathlib import Path

from campaign import PILOT, block, digest, read, require, save

root = Path(__file__).resolve().parents[1]
rows = []
for coord in sorted(PILOT):
    b = block(coord)
    for g in ("AB", "CD"):
        path = root / "run/pilot" / b / g
        d = read(path / b / "done.json")
        require(
            d["signature"] == digest(path / "settings.json")
            and all(digest(path / b / k) == v for k, v in d["output_sha256"].items()),
            path,
        )
        wall = next(
            r["wall_s"]
            for r in map(json.loads, (path / "timing.jsonl").read_text().splitlines())
            if r["action"] == "run"
        )
        for n in (90, 91):
            l = d["levels"][str(-n)]
            sub = path / b / f"turn_-0{n}"
            info = sub / "sheet/SHEET-EXTRACT.json"
            fa = read(info)["fibre_align"] if info.exists() else {}
            if fa:
                require(
                    read(sub / "config.json")["fibre_align"] == {"iterations": 3600}
                    and l["converged"] == fa["converged"],
                    "solver",
                )
            rows.append(
                {
                    "block": b,
                    "group": g,
                    "level": -n,
                    "state": l["status"],
                    "converged": fa.get("converged"),
                    "iterations": fa.get("iterations"),
                    "stop": fa.get("stop_reason"),
                    "wall_group_seconds": wall,
                    "receipt_sha256": digest(path / b / "done.json"),
                }
            )
with (root / "attempts.csv").open("w", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
expected = {block(c) for c in PILOT}
require(len(rows) == 36, "incomplete inventory")
failed = [(x["block"], x["group"], x["level"]) for x in rows if x["converged"] is False]
eligible = set(read(root / "merged/selection.json"))
require(eligible == expected - {x[0] for x in failed}, "wrong subset")
require(
    set(read(root / "merged/metrics.json")) == eligible
    and set(read(root / "merged/edges.json"))
    == {b + "/-" + n for b in eligible for n in ("90", "91")},
    "comparison scope",
)
stats = {
    "records": len(rows),
    "groups": len(rows) // 2,
    "successful_levels": sum(r["converged"] is True for r in rows),
    "failed": failed,
    "empty": sum(r["state"] == "empty_surface" for r in rows),
    "halo": sum(r["state"] == "halo_only" for r in rows),
    "paired_blocks": len(eligible),
    "all_converged": not failed,
}
print(stats)
save(root / "inventory.json", stats)
