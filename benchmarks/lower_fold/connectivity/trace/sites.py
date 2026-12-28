"""Dense E23 checks in separate CT and UV windows around three proposed jumps."""

import argparse
import json
from pathlib import Path

import numpy as np
from fibre import dot, run, tensor
from validate import validate

SITES = {
    90: [(24301, 3058, [3355, 4898, 21422]), (23586, 2812, [3268, 5402, 21584])],
    91: [(24414, 3375, [3151, 4644, 21304])],
}


def membership(d, cy, cx, xyz):
    uv = (d["row"] - cy) ** 2 + (d["col"] - cx) ** 2 <= 400
    ct = np.sum((d["xyz"] - np.array(xyz, "f4")) ** 2, axis=1) <= 400
    return {"uv_disc": uv, "ct_ball": ct, "both": uv & ct}


def exact_ct(volumes, xyz):
    ct = np.load(volumes / "ct.npy", mmap_mode="r")
    origin = np.array(
        json.loads((volumes / "frame.json").read_text())["ct_origin_xyz"], "f4"
    )
    q = np.asarray(xyz, "f4")[None, :] - origin
    v, b = tensor(ct, q)
    line = b[:, :, 0]
    good = bool(
        (v[0, 1] >= 9) and (v[0, 1] >= 2 * v[0, 0]) and (v[0, 1] >= 0.1 * v[0, 2])
    )
    pts = np.concatenate([q - 4 * line, q + 4 * line])
    e, a = tensor(ct, pts)
    fit = (e[:, 1] >= 9) & (e[:, 1] >= 1.5 * e[:, 0]) & (e[:, 1] >= 0.075 * e[:, 2])
    corr = np.abs(dot(a[:, :, 0], line))
    return {
        "identifiable": good,
        "persistent": good and bool((fit & (corr >= np.cos(np.deg2rad(25)))).all()),
        "xyz_direction": line[0].tolist(),
        "values": v[0].tolist(),
        "endpoint_agreement_deg": np.rad2deg(np.arccos(corr.clip(0, 1))).tolist(),
    }


def site(args, k):
    run(args, k, SITES[k])
    validate(args.volumes, args.out, k)
    raw = dict(np.load(args.out / f"scan{k}.npz"))
    d = dict(np.load(args.out / f"persist{k}.npz"))
    reports = []
    for y, x, q in SITES[k]:
        rawgroups = membership(raw, y, x, q)
        r = {
            "turn": -k,
            "row_col": [y, x],
            "xyz": q,
            "exact_ct": exact_ct(args.volumes, q),
        }
        anchor = (raw["row"] == y) & (raw["col"] == x)
        r["exact_uv_xyz"] = raw["xyz"][anchor].tolist()
        r["exact_uv_identifiable"] = bool(raw["good"][anchor].any())
        r["exact_uv_persistent"] = bool(
            (d["line"] & (d["row"] == y) & (d["col"] == x)).any()
        )
        for scope, m in membership(d, y, x, q).items():
            persistent = m & d["line"]
            flags = persistent & (d["angle_mesh3"] >= 30) & (d["angle_mesh6"] >= 30)
            r[scope] = {
                "complete": int(rawgroups[scope].sum()),
                "identifiable": int(m.sum()),
                "persistent": int(persistent.sum()),
                "perpendicular_control": int((m & d["across"]).sum()),
                "mesh_flags": int(flags.sum()),
                "mesh_flags_W_le15": int((flags & (d["angle_W"] <= 15)).sum()),
                "mesh_flags_W_ge30": int((flags & (d["angle_W"] >= 30)).sum()),
                "persistent_median_angles": [
                    float(np.median(d["angle_" + key][persistent]))
                    for key in ["mesh3", "mesh6", "W"]
                ]
                if persistent.any()
                else None,
            }
        print(
            k,
            y,
            x,
            "exact CT",
            r["exact_ct"]["persistent"],
            "exact UV",
            r["exact_uv_xyz"],
            r["exact_uv_persistent"],
            r["uv_disc"],
            r["ct_ball"],
            flush=True,
        )
        reports.append(r)
    return reports


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("joint", "accepted", "volumes", "out"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    output = args.out / "sites.json"
    args.out = args.out / "dense"
    args.out.mkdir(exist_ok=True)
    report = {
        "method": "Every eligible accepted-grid point within radius 20 source pixels (uv_disc) or 20 CT voxels (ct_ball). Both is the intersection. Identical thresholds to fibre.json. Median angle order mesh3, mesh6, W. Exact CT probes use supplied integer XYZ. Exact UV points use actual accepted XYZ. Dense windows overlap, counts are descriptive."
    }
    report["sites"] = [r for k in SITES for r in site(args, k)]
    output.write_text(json.dumps(report, indent=2, allow_nan=False))
