"""Join historical checks to current native dispatch without claiming equivalence."""

import csv
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RETIRED = {
    "wf.sheet_atlas_build",
    "wf.sheet_atlas_query",
    "wf.sheet_atlas_verify",
    "wf.surface_atlas",
}


def audit(root=ROOT):
    records = root / "records"
    catalogue = json.loads((root / "apps/native/catalogue.json").read_bytes())
    native = {" ".join(item["command"]) for item in catalogue["commands"]}
    queue = catalogue["queue"]
    checks = json.loads((records / "operation-checks.json").read_bytes())
    with (records / "compatibility.csv").open() as stream:
        original = {r["operation_id"]: r["host_path"] for r in csv.DictReader(stream)}
    if set(checks) != set(original) or not RETIRED <= original.keys():
        raise ValueError("inconsistent historical operation checks")
    with (records / "native-operations.csv").open() as stream:
        review = list(csv.DictReader(stream))
    rows = {}
    for row in review:
        key = row["historical_id"]
        path = row["historical_path"]
        target = row["native_path_to_review"]
        if (
            key in rows
            or original.get(key) != path
            or (target and target not in native)
        ):
            raise ValueError(f"inconsistent operation: {key}")
        if key in RETIRED:
            if target or path in native:
                raise ValueError(f"retired operation is routable: {key}")
            disposition = "retired"
        elif not target:
            disposition = "unmapped"
        else:
            disposition = "same_path" if path == target else "alternative"
        rows[key] = {
            "historical_path": path,
            "disposition": disposition,
            "candidate": target or None,
            "queue_start": target in queue,
            "continuations": [
                [start, action]
                for start, actions in queue.items()
                for action, command in actions.items()
                if command == target
            ],
            "historical_check": checks[key],
            "review_note": row["review_note"],
        }
    if rows.keys() != original.keys():
        raise ValueError("incomplete operation review")
    return {
        "scope": "route comparison only",
        "counts": Counter(row["disposition"] for row in rows.values()),
        "operations": rows,
    }


if __name__ == "__main__":
    print(json.dumps(audit(), sort_keys=True, indent=2))
