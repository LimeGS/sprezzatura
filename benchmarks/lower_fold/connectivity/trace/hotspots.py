"""Report out-of-plane CT line tangents, peer proximity and repeat locations."""

import argparse
import json
import resource
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree


def peer_dist(joint, accepted, k, q):
    a = np.load(joint / f"{k}.npz")
    b = np.load(accepted / f"accepted{k}.npz")
    ids = np.searchsorted(
        a["row"].astype("i8") * 100000 + a["col"],
        b["row"].astype("i8") * 100000 + b["col"],
    )
    pts = a["old_xyz"]
    if not np.array_equal(pts[ids], b["old_xyz"]):
        raise ValueError("Patch mismatch")
    pts[ids] = b["new_xyz"]
    return cKDTree(pts).query(q)[0]


def summarize(args, k):
    d = dict(np.load(args.out / f"persist{k}.npz"))
    xyz = d["xyz"]
    dist = peer_dist(args.joint, args.accepted, 181 - k, xyz)
    uv = np.stack([d["row"], d["col"]], 1)
    sel = d["line"]
    flagged = sel & (d["angle_mesh3"] >= 30) & (d["angle_mesh6"] >= 30)
    control = sel & (d["angle_mesh3"] <= 15) & (d["angle_mesh6"] <= 15)
    geom = cKDTree(uv)

    def stats(m):
        return {
            "n": len(dist[m]),
            "peer_lt7_vox": int((dist[m] < 7).sum()),
            "median_peer_vox": float(np.median(dist[m])),
            "median_mesh_3_6_W_degrees": [
                float(np.median(d["angle_" + key][m]))
                for key in ["mesh3", "mesh6", "W"]
            ],
        }

    def hotspot(m):
        if not m.any():
            return None
        tree = cKDTree(uv[m])
        counts = tree.query_ball_point(uv[m], 36, return_length=True)
        i = np.flatnonzero(m)[counts.argmax()]
        nearby = geom.query_ball_point(uv[i], 36)
        j = np.asarray(nearby)[m[nearby]]
        h = d["basis"][j, :, 0]
        return {
            "center_row_col": uv[i].tolist(),
            "center_xyz": xyz[i].tolist(),
            "n_flags": len(j),
            "n_persistent": int(sel[nearby].sum()),
            "n_identifiable": len(nearby),
            "stats": stats(j),
            "xyz_min": xyz[j].min(0).tolist(),
            "xyz_max": xyz[j].max(0).tolist(),
            "orientation_consensus": float(np.linalg.eigvalsh(h.T @ h / len(h))[-1]),
            "witnesses": [
                [
                    int(uv[r, 0]),
                    int(uv[r, 1]),
                    *xyz[r].tolist(),
                    *d["basis"][r, :, 0].tolist(),
                    float(d["angle_mesh3"][r]),
                    float(d["angle_mesh6"][r]),
                    float(d["angle_W"][r]),
                    float(dist[r]),
                ]
                for r in j
            ],
        }

    result = {
        "scanned": len(np.load(args.out / f"scan{k}.npz")["good"]),
        "anisotropic": len(uv),
        "persistent": int(sel.sum()),
        "perpendicular_control_persistent": int(d["across"].sum()),
        "low_angle_controls": stats(control),
    }
    for label, flags in [
        ("any", flagged),
        ("mesh_only", flagged & (d["angle_W"] <= 15)),
        ("mesh_and_W", flagged & (d["angle_W"] >= 30)),
    ]:
        result[label] = {"summary": stats(flags), "peak_36px": hotspot(flags)}
        a = result[label]["peak_36px"]
        if a is None:
            continue
        print(
            k,
            label,
            result[label]["summary"],
            a["center_row_col"],
            np.round(a["center_xyz"], 1),
            a["n_flags"],
            a["n_persistent"],
            a["orientation_consensus"],
            flush=True,
        )
    print(k, result["low_angle_controls"], flush=True)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ["joint", "accepted", "out"]:
        p.add_argument(name, type=Path)
    args = p.parse_args()
    report = {
        "witness_columns": "row col x y z tx ty tz angle_mesh3_deg angle_mesh6_deg angle_W_deg nearest_peer_vox",
        "method": "Six-pixel UV grid. CT Gaussian derivative sigma 0.78, 7^3 weighted tensor sigma 1.8. Smallest-eigenvalue eigenvector. Require lambda2 >= 9, >= 2*lambda1 and >= 0.1*lambda3 ascending. At +/-4 voxels on line both tangents within 25 degrees with thresholds 9, 1.5 and 0.075. Across tests second eigenvector instead. Flag >=30 degrees out of both mesh planes, from complete +/-3 and +/-6 pixel chords. W is the archived original W-gradient direction. Hotspot maximizes count within a 36 source pixel disc centered at a flagged sample. Shared CT signal and overlapping spatial neighborhoods. Evidence of disagreement, not anatomical labels or definitive layer switches.",
    }
    for k in [90, 91]:
        report[k] = summarize(args, k)
    report["rss_kib"] = resource.getrusage(0).ru_maxrss
    (args.out / "fibre.json").write_text(json.dumps(report, indent=2, allow_nan=False))
