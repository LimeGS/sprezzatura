"""Track CT ridges in 3D, independent of the field. Compare matched local planes."""

import json
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree

from assemble import key
from audit_crossings import load

sys.path.insert(0, str(Path(__file__).parent / "trace"))
from fibre import angle, dot, tensor, unit


def trace(ct, p, stride=2):
    if stride not in (1, 2):
        raise ValueError("Use 1 or 2 voxels per step")
    radius = 12 // stride

    def probe(x, is_start):
        v, b = tensor(ct, x)
        valid = (
            (v[:, 1] >= 9)
            & (v[:, 1] >= (2 if is_start else 1.5) * v[:, 0])
            & (v[:, 1] >= (0.1 if is_start else 0.075) * v[:, 2])
        )
        intensity = map_coordinates(ct, x[:, ::-1].T, order=1, output=float)
        return b[:, :, 0], valid & (intensity >= 80)

    tangent, init = probe(p, True)
    paths = np.broadcast_to(p[:, None], (len(p), 2 * radius + 1, 3)).copy()
    alive = np.zeros((len(p), 2 * radius + 1), bool)
    alive[:, radius] = init
    for sign in [-1, 1]:
        prev = tangent * sign
        for step in range(1, radius + 1):
            i = radius + sign * step
            k = np.flatnonzero(alive[:, i - sign])
            if not len(k):
                break
            nextp = paths[k, i - sign] + prev[k] * stride
            d, v = probe(nextp, False)
            cos = dot(prev[k], d)
            alive[k, i] = v & (abs(cos) >= np.cos(np.deg2rad(25)))
            prev[k] = d * np.sign(cos)[:, None]
            paths[k, i] = nextp
    return tangent, paths, alive


def measure(src, z, meshes):
    ct = np.load(src / "ct.npy", "r")
    origin = np.array(
        json.loads((src / "frame.json").read_text())["ct_origin_xyz"], "f4"
    )
    y, x = np.nonzero(z["changed"])
    good = np.ones(len(x), bool)
    vals = {}
    for label in ["old_xyz", "new_xyz"]:
        grid = z[label]
        p = grid[y, x] - origin
        good &= (np.minimum(p, np.array(ct.shape[::-1]) - 1 - p) >= 18).all(1)
        for s in range(-6, 7):
            good &= z["mask"][y + s, x] & z["mask"][y, x + s]
        normals = []
        for s in [3, 6]:
            cross = np.cross(
                grid[y, x + s] - grid[y, x - s], grid[y + s, x] - grid[y - s, x]
            )
            normals.append(unit(cross))
            good &= np.linalg.norm(cross, axis=1) > 0.2 * s * s
        vals[label] = (p, normals)
    output = {"moved": len(x), "eligible": int(good.sum())}
    evidence = {}
    for stage, (p, normals) in vals.items():
        d, curves, ok = trace(ct, p[good])
        curves += origin
        ang = np.array([angle(d, n[good]) for n in normals])
        consistent = ok[:, 4:9].all(1)
        long = ok.all(1)
        conflict = (ang >= 30).all(0)
        output[stage] = {
            "bright_tangent": int(ok[:, 6].sum()),
            "span8": int(consistent.sum()),
            "span24": int(long.sum()),
            "flags": int((conflict & consistent).sum()),
        }
        evidence[stage] = (consistent, conflict, curves, ok)
    a, b = evidence.values()
    both = a[0] & b[0]
    output.update(
        common=int(both.sum()),
        same_ids_flags=[int((both & t[1]).sum()) for t in [a, b]],
    )
    # Replay the exact same CT paths from the original geometry on both surfaces.
    keep = a[3].all(1)
    paths = a[2][keep]
    for name, trees in meshes.items():
        dist = [t.query(paths.reshape(-1, 3))[0].reshape(-1, 13) for t in trees]
        output[name] = {
            "endpoints_closer_to_peer_by_2": int(
                (dist[1][:, [0, -1]] + 2 < dist[0][:, [0, -1]]).sum()
            ),
            "median_nearest_vox": float(np.median(dist[0])) if len(paths) else None,
        }
    return output, {
        "row": y[good][keep] + z["origin_rc"][0],
        "col": x[good][keep] + z["origin_rc"][1],
        "paths": paths,
    }


def matched(before, after, n):
    u, v = [np.load(d / f"persist{n}.npz") for d in (before, after)]
    _, i, j = np.intersect1d(
        *[key(a["row"], a["col"]) for a in [u, v]], return_indices=True
    )
    both = u["line"][i] & v["line"][j]

    def flags(a):
        return a["line"] & (a["angle_mesh3"] >= 30) & (a["angle_mesh6"] >= 30)

    return {
        "common": int(both.sum()),
        "flags": [int((both & flags(a)[k]).sum()) for a, k in [(u, i), (v, j)]],
        "persistent": [int(a["line"].sum()) for a in [u, v]],
        "all_flags": [int(flags(a).sum()) for a in [u, v]],
    }


def run(work, vol, extra, baseline):
    folder = work / "aligned/union"
    mesh = {}
    result = {}
    for n in [90, 91]:
        result[str(n)] = matched(baseline, work / "screen/trace", n)
        for stage, patches in [("frozen_before", []), ("frozen_after", [folder])]:
            mesh[n, stage] = cKDTree(load(folder / "refs", patches, n)["p"])
    for site, n in [("contact", 90), ("edge", 90), ("pair", 90), ("pair", 91)]:
        name = f"{site}{n}"
        z = dict(np.load(work / "delivery" / f"{name}.npz"))
        pair = {
            s: [mesh[n, s], mesh[181 - n, s]] for s in ["frozen_before", "frozen_after"]
        }
        result[name], data = measure(extra if site == "edge" else vol, z, pair)
        print(name, result[name], flush=True)
        np.savez_compressed(work / "delivery" / f"paths_{name}.npz", **data)
    (work / "delivery/paths.json").write_text(
        json.dumps(result, indent=2, allow_nan=False)
    )


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:5]))
