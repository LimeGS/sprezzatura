"""Measure frozen orientations over identical source chords and equal masks."""

import json
import sys
from pathlib import Path

import numpy as np

import flat as f
from refine import retest


def summary(base, out, n, joint=None):
    p = np.load(out / f"base{n}.npz")
    g = np.load(out / f"guided{n}.npz")
    test = p["test"]
    x, y = test[:, :2].astype(int).T
    ids = g["ids"]
    uv = np.load(out / f"native{n}.npy", "r")
    _, mask, _ = f.source(base, n)
    same = np.ones(len(test), bool)
    own = ids[y // f.S, x // f.S]
    same &= ids[y // f.S - 1, x // f.S - 1] == own
    for q in range(-24, 25):
        same &= (ids[(y + q) // f.S, x // f.S] == own) & (
            ids[y // f.S, (x + q) // f.S] == own
        )
        same &= (mask[y + q, x] > 0) & (mask[y, x + q] > 0)
    base_d = np.zeros_like(g["d"])
    metric = f.fit(p["U"], p["z"], p["ok"], 0, 0.9)
    c = np.load(out / f"ref{n}.npz")
    if not np.array_equal(ids, c["ids"]):
        raise ValueError("Cut mismatch")
    results = {}
    groups = [
        ("all_centres", np.ones_like(same)),
        ("uncut_chords", same),
        ("lower_lobes", same & (own != 0)),
    ]
    if joint is not None:
        with np.load(joint / f"{n}.npz") as refs:
            rows = refs["row"] - f.Y0
            cols = refs["col"]
        hit = np.zeros_like(mask, dtype=bool)
        hit[rows, cols] = True
        groups.append(("ct_crop_centres", same & hit[y, x]))
    for key, cond in groups:
        t = test[cond]
        results[key] = {
            "original": f.score(t, base_d, ids, c["rot"] * 0),
            "cut_only": f.score(t, base_d, ids, c["rot"]),
            "coarse_metric_only": f.score(t, metric, ids, c["rot"] * 0),
            "coarse_with_HV": f.score(t, g["d"], ids, c["rot"] * 0),
            "coarse_with_HV_cuts": f.score(t, g["d"], ids, g["rot"]),
            "HV_refined": retest(t, uv, ids, g["rot"] * 0),
            "HV_refined_cuts": retest(t, uv, ids, g["rot"]),
        }
    for version in ("ref", "guided"):
        name = out / f"{version}{n}.json"
        d = json.loads(name.read_text())
        d["torsion"] = results["all_centres"][
            "cut_only" if version == "ref" else "coarse_with_HV_cuts"
        ]
        d["uncut"] = results["all_centres"][
            "original" if version == "ref" else "coarse_with_HV"
        ]
        name.write_text(json.dumps(d, indent=2))
    return results


if __name__ == "__main__":
    base, out = map(Path, sys.argv[1:3])
    joint = Path(sys.argv[3]) if len(sys.argv) > 3 else None
    angular = {n: summary(base, out, n, joint) for n in (90, 91)}
    (out / "angles.json").write_text(json.dumps(angular, indent=2))
    for n, scopes in angular.items():
        for group, arms in scopes.items():
            print(
                n,
                group,
                arms["original"]["windows"],
                [(k, round(s["rms_deg"], 3)) for k, s in arms.items()],
            )
