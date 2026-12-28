"""Check pinned solver pair and reproduce observed contrasts from saved axial angles."""

import sys
from pathlib import Path

import numpy as np

from hold import check, comparison, read, sha


def audit(out: Path, pair: Path) -> None:
    report = read(out / "holdout.json")
    evidence = read(pair / "input.json")
    check(report["CT"] == evidence["ct"], "CT input")
    check(
        report["reference"] == evidence["mesh"]
        and report["trace"] == evidence["detection"],
        "provenance",
    )
    inputs = {evidence["field"], evidence["ct"], sha(pair / "fit.spz")}
    config = []
    for arm, w in [("zero", 0.0), ("low", 0.025)]:
        src = pair / arm
        s = read(src / "sheet/SHEET-EXTRACT.json")
        check(s["config_sha256"] == sha(src / "config.json"), "config")
        check(set(s["inputs"].values()) == inputs, "unmatched solver input")
        check(sha(src / "sheet/mesh.obj") == report[arm]["mesh"], "mesh changed")
        c = read(src / "config.json")
        check(c["fibre_align"].pop("align_weight") == w, arm)
        config.append(c)
        check(s["fibre_align"]["used_curves"] == 1, arm)
        check((s["fibre_align"]["alignment_weight_sum"] > 0) == (w > 0), "weight")
    check(config[0] == config[1], "control")
    saved = np.load(out / "angles.npz")
    for d, groups in report["evidence"].items():
        a = saved["angles_" + d]
        b = saved["baseline_" + d]
        comp = saved["component_" + d]
        xy = saved["xy_" + d]
        for key, item in groups.items():
            sel = comp == int(key)
            pair_result = comparison(a[sel], xy[sel])
            pair_result["plain_vs_low"] = comparison(
                np.column_stack([b[sel], a[sel, 1]]), xy[sel]
            )
            check(item == pair_result, key + " at " + d)
        print(d, groups.get(str(report["trace_component"]), {}))
    print("Pinned pair and angular statistics verified.")


if __name__ == "__main__":
    audit(Path(sys.argv[1]), Path(sys.argv[2]))
