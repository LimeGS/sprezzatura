"""Common odd-X ray comparison across all available variants on the same A centroids."""

import sys
from pathlib import Path

import numpy as np

from campaign import block, read, require, save
from edge import CT, FIELD, CTStore, Field, T, detect, hits, mesh, npy_hash, sample

root = Path(__file__).resolve().parents[1]


def common(w, v, fo, co, paths, n):
    meshes = [mesh(path / f"turn_-0{n}") for path in paths]
    xyz, t = meshes[0]
    p = np.ascontiguousarray(xyz[t].mean(1))
    g = np.ascontiguousarray(
        np.stack(
            [
                sample(w, (p - fo + a) / 2) - sample(w, (p - fo - a) / 2)
                for a in np.eye(3)
            ],
            1,
        )
    )
    norm = np.linalg.norm(g, axis=1)
    ok = np.isfinite(norm) & (norm > 0.001)
    g[ok] /= norm[ok, None]
    g[~ok] = [1, 0, 0]
    delta = []
    for i, m in enumerate(meshes):
        r = hits(p, g, *m)
        ok &= np.isfinite(r).all(1) & (r[:, 1] - r[:, 0] <= 0.0001)
        ok &= (np.abs(r[:, 0]) < 0.0001) if i == 0 else (np.abs(r[:, 0]) <= 2)
        delta.append(r[:, 0] if i else np.zeros(len(p)))
    pos, axis = p[ok], g[ok]
    changes = np.stack(delta, 1)[ok]
    errors = []
    for i in range(0, len(pos), 1200):
        s = slice(i, i + 1200)
        q = pos[s, None] + T[None, :, None] * axis[s, None]
        e, code = detect(sample(v[:, :, 1::2], (q - co - [1, 0, 0]) / [2, 1, 1]))
        errors.append((changes[s] - e[:, None])[code == 0])
    err = np.abs(np.vstack(errors))
    return {
        "total": len(p),
        "matched": len(pos),
        "valid": len(err),
        "mae": err.mean(0).tolist(),
        "p95": np.percentile(err, 95, axis=0).tolist(),
    }


def run(c, extras):
    name = block(c)
    src = root.parent / "merged/pilot" / name
    tags = ["AB", "smooth", "CD"] + extras
    paths = [src / g / name if g in ("AB", "CD") else root / g / name for g in tags]
    data = [read(path / "done.json") for path in paths]
    d = data[0]
    require(
        all(
            all(x["converged"] for x in r["levels"].values())
            and all(
                d[k] == r[k]
                for k in (
                    "field_sources",
                    "ct_sources",
                    "ct_sha256",
                    "core_start_zyx",
                    "core_stop_zyx",
                )
            )
            for r in data
        ),
        "mismatch",
    )
    require(
        all(
            data[i]["field_sha256"] == data[2]["field_sha256"]
            for i in range(3, len(data))
        ),
        "field",
    )
    field = Field(FIELD, root / "run/cache")
    ct = CTStore(CT, root / "run/cache", sparse=True)
    lo = np.array(d["input_lo_zyx"])
    low = np.array(d["ct_lo_zyx"])
    w = field.read(lo, d["input_hi_zyx"])
    v = ct.read(low, d["ct_hi_zyx"])
    require(
        npy_hash(w) == d["field_sha256"]
        and npy_hash(v) == d["ct_sha256"]
        and low[2] % 2 == 0,
        "input",
    )
    result = {"order": tags}
    for n in (90, 91):
        result[str(n)] = common(
            w, v, np.rint(field.origin / 8.64) + lo[::-1] * 2, low[::-1], paths, n
        )
    print(name, result, flush=True)
    save(root / ("common-" + name + "-" + str(len(tags)) + ".json"), result)


if __name__ == "__main__":
    run(tuple(map(int, sys.argv[1:4])), sys.argv[4:])
