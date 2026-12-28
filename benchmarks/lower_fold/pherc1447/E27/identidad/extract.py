"""Independent identity diagnostics on the same bright E23 positions."""

import os
from pathlib import Path

import numpy as np
from edge import npy_hash, sample
from local27 import BASE, R, digest, inputs, parent, read, require, save
from metrics import closest, roi
from scipy.spatial import cKDTree
from topology import load_obj

OUT = Path(os.environ.get("ID_OUT", "."))
COORD = (169, 9, 5)
LEVELS = (90, 91)
NAMES = ("raw", "smooth", "joint", "E23")


def membership(d, level, radius=2.0):
    """0 same, 1 other, 2 both, 3 neither. d is distance to -90, -91."""
    same, other = (d[:, k] <= radius for k in ((0, 1) if level == 90 else (1, 0)))
    return np.select([same & ~other, ~same & other, same & other], [0, 1, 2], 3).astype(
        "i1"
    )


def seam_close(p, ends, radius=4.0):
    """Exact segment test for every midpoint in an enlarged candidate ball."""
    a, b = ends[:, 0], ends[:, 1]
    d = b - a
    mid = (a + b) * 0.5
    norm = (d * d).sum(1)
    require((norm > 0).all(), "zero-length seam")
    near = cKDTree(mid).query_ball_point(p, radius + np.sqrt(norm.max()) / 2 + 1e-9)
    nq = np.array([len(arr) for arr in near])
    good = np.zeros(len(p), bool)
    if nq.sum():
        i = np.repeat(np.arange(len(p)), nq)
        j = np.concatenate([arr for arr in near if len(arr)])
        w = p[i] - a[j]
        t = np.clip((w * d[j]).sum(1) / norm[j], 0.0, 1.0)
        good[i[np.linalg.norm(w - d[j] * t[:, None], axis=1) <= radius]] = True
    return good


def original(p, meta, config):
    src = parent(COORD, "AB")
    for name in ("config.json", "sheet/mesh.obj"):
        require(
            digest(src / "turn_-090" / name)
            == meta["output_sha256"]["turn_-090/" + name],
            name,
        )
    field = inputs(meta, False)
    ct = inputs(meta)
    require(
        npy_hash(field) == meta["field_sha256"] and npy_hash(ct) == meta["ct_sha256"],
        "source",
    )
    fo = (np.array(meta["input_lo_zyx"]) * 2 + [0, 480, 0])[::-1]
    co = np.array(meta["ct_lo_zyx"])[::-1]
    require(
        np.allclose(fo * 8.64, config["grid"]["origin_xyz"])
        and np.allclose(co * 8.64, config["ct_grid"]["origin_xyz"]),
        "registration",
    )
    turn = config["turn"]
    require(
        turn["h"] == -1 and turn["phase"] == 0 and config["sheet_step"] == 1.016,
        "frame",
    )
    axis = np.array(turn["umbilicus"]) / 8.64
    x, y = (np.interp(p[:, 2], axis[:, 2], axis[:, j]) for j in (0, 1))
    theta = (np.arctan2(p[:, 1] - y, p[:, 0] - x) / (2 * np.pi)) % 1
    out = {
        "level": sample(field, (p - fo) / 2) / 1.016 + theta,
        "theta": theta,
        "live_ct": sample(ct, p - co),
    }
    require(all(np.isfinite(a).all() for a in out.values()), "outside")
    return out


def gather():
    prior = read(BASE / "references.json")
    ref = {}
    for n in LEVELS:
        for tag in NAMES:
            file = R / "code/refs" / f"{tag}{n}.npz"
            require(digest(file) == prior["A"][tag][str(n)]["source"], "anchor sha")
            ref[tag, n] = dict(np.load(file))
    idx = {}
    for n in LEVELS:
        r = ref["E23", n]
        p = r["p"]
        idx[n] = np.flatnonzero(roi(p) & (p[:, 2] > 21634) & (r["ct"] >= 80))
    p = np.concatenate([ref["E23", n]["p"][idx[n]] for n in LEVELS])
    d = {
        k: np.concatenate([ref["E23", n][k][idx[n]] for n in LEVELS])
        for k in ("row", "col", "ct")
    }
    d.update(
        xyz=p,
        index=np.concatenate([idx[n] for n in LEVELS]),
        origin=np.repeat(LEVELS, [len(idx[n]) for n in LEVELS]),
    )
    inp = parent(COORD, "AB")
    meta = read(inp / "done.json")
    d.update(original(p, meta, read(inp / "turn_-090/config.json")))
    for tag in NAMES:
        d[tag] = np.column_stack(
            [closest(ref[tag, n]["p"], ref[tag, n]["t"], p)[0] for n in LEVELS]
        )
    for arm, g in (("A", "AB"), ("C", "CD")):
        src = parent(COORD, g)
        rec = read(src / "done.json")
        seams = np.zeros(len(p), bool)
        old = []
        now = []
        nearest = []
        for n in LEVELS:
            source = f"turn_-0{n}/sheet/mesh.obj"
            require(digest(src / source) == rec["output_sha256"][source], "OBJ SHA")
            xyz, t = load_obj(src / source)[:2]
            old.append(closest(xyz / 8.64, t, p)[0])
            root = BASE / "ensemble" / f"{g}{n}"
            require(
                digest(root / "mesh.npz")
                == read(root / "report.json")["outputs"]["mesh.npz"],
                "mesh SHA",
            )
            with np.load(root / "mesh.npz") as z:
                v, t = z["xyz_vox"], z["tri"]
                dist, ids = closest(v, t, p)
                nearest.append(z["source_tile"][ids])
                now.append(dist)
                seams |= seam_close(p, v[z["twin_vertices"][:, 0]])
        d[arm] = np.column_stack(now)
        d[arm + "_before"] = np.column_stack(old)
        d[arm + "_tile"] = np.column_stack(nearest)
        d[arm + "_seam4"] = seams
        for n in LEVELS:
            valid = d["origin"] == n
            category = membership(d[arm][valid], n)
            target = prior[arm]["E23"][str(n)]
            require(
                np.array_equal(
                    np.bincount(category, minlength=4),
                    [target[k] for k in ("same_only", "other_only", "both", "none")],
                ),
                "class counts",
            )
            require(
                np.isclose(
                    np.percentile(d[arm][valid, n - 90], 95),
                    target["p95_vox"],
                    atol=1e-10,
                    rtol=0,
                ),
                "p95",
            )
            print(arm, n, len(category), np.bincount(category, minlength=4), flush=True)
    np.savez_compressed(OUT / "anchors.npz", **d)
    save(
        OUT / "sources.json",
        {
            "field": meta["field_sha256"],
            "ct": meta["ct_sha256"],
            "E26_AB": digest(inp / "done.json"),
            "E27": digest(BASE / "references.json"),
            "anchors": digest(OUT / "anchors.npz"),
        },
    )


if __name__ == "__main__":
    gather()
