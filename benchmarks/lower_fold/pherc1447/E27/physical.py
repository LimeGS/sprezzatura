"""Compare unmodified A and C supports in the half-open cores using frozen E25 rays."""

import tempfile
import time
from pathlib import Path

import numpy as np
from edge import T, detect, hits, npy_hash, sample
from metrics import closest, compile_kernel, geom, intersect

from local27 import BASE, PILOT, block, digest, inputs, parent, read, require, save
from topology import load_obj


def profiles(w, vol, fo, co, a, c, q):
    p = np.ascontiguousarray(q)
    g = np.column_stack(
        [sample(w, (p - fo + u) / 2) - sample(w, (p - fo - u) / 2) for u in np.eye(3)]
    )
    norm = np.linalg.norm(g, axis=1)
    good = np.isfinite(norm) & (norm > 1e-3)
    g[good] /= norm[good, None]
    g[~good] = [1, 0, 0]
    old, new = [hits(p, g, v, t.astype("i8")) for v, t in (a, c)]

    def unique(h):
        return np.isfinite(h).all(1) & (h[:, 1] - h[:, 0] <= 1e-4)

    keep = (
        good
        & unique(old)
        & (abs(old[:, 0]) < 1e-4)
        & unique(new)
        & (abs(new[:, 0]) <= 2)
    )
    pos, axes, shift = p[keep], g[keep], new[keep, 0]
    require(co[0] % 2 == 0, "odd-X parity")
    why = np.zeros(5, int)
    errors = []
    for i in range(0, len(pos), 1200):
        sl = slice(i, i + 1200)
        line = pos[sl, None] + T[None, :, None] * axes[sl, None]
        est, reason = detect(
            sample(vol[:, :, 1::2], (line - co - [1, 0, 0]) / [2, 1, 1])
        )
        why += np.bincount(reason, minlength=5)
        errors.append(np.column_stack((-est, shift[sl] - est))[reason == 0])
    report = {
        "total": len(q),
        "matched": len(pos),
        "valid": int(why[0]),
        "classifications": why.tolist(),
    }
    if why[0]:
        obs = abs(np.vstack(errors))
        report.update(
            p95=np.percentile(obs, 95, axis=0).tolist(), mae=obs.mean(0).tolist()
        )
    return report


def run(coord, lib):
    src = parent(coord, "AB")
    meta = read(src / "done.json")
    low, high = [
        (np.array(meta[f"core_{k}_zyx"]) * 2 + [0, 480, 0])[::-1]
        for k in ("start", "stop")
    ]

    def inside(x):
        return ((x >= low) & (x < high)).all(1)

    w, vol = inputs(meta, False), inputs(meta)
    require(
        npy_hash(w) == meta["field_sha256"] and npy_hash(vol) == meta["ct_sha256"],
        "field or CT",
    )
    fo = (np.array(meta["input_lo_zyx"]) * 2 + [0, 480, 0])[::-1]
    co = np.array(meta["ct_lo_zyx"])[::-1]
    meshes = {}
    rows = {}
    for n in (90, 91):
        name = f"turn_-0{n}/sheet/mesh.obj"
        row = rows[str(n)] = {}
        if meta["levels"][str(-n)]["status"] == "empty_surface":
            row["status"] = "empty_surface"
            continue
        for g in ("AB", "CD"):
            source = parent(coord, g)
            expected = read(source / "done.json")
            require(digest(source / name) == expected["output_sha256"][name], "OBJ")
            p, t = load_obj(source / name)[:2]
            p = p / 8.64
            meshes[g, n] = p, t
            ids, x = intersect(lib, p, t, p, t)
            a, b = ids.T
            use = (a < b) & ~(t[a, :, None] == t[b, None, :]).any((1, 2))
            row[g] = {
                "self_all": int(use.sum()),
                "self_core": int((use & inside(x)).sum()),
            }
        for g, h in [("AB", "CD"), ("CD", "AB")]:
            center, area, _ = geom(*meshes[g, n])
            keep = inside(center)
            center, area = center[keep], area[keep]
            row[g].update(core_faces=len(area), core_um2=float(area.sum() * 8.64**2))
            if len(area):
                dist, _ = closest(*meshes[h, n], center)
                row[g].update(
                    within2=float(area[dist <= 2].sum() / area.sum()),
                    lost_um2=float(area[dist > 2].sum() * 8.64**2),
                    p95_vox=float(np.percentile(dist, 95)),
                )
                if g == "AB":
                    row["edge"] = profiles(
                        w, vol, fo, co, meshes[g, n], meshes[h, n], center
                    )
    for g in ("AB", "CD"):
        if (g, 91) in meshes:
            _, x = intersect(lib, *meshes[g, 90], *meshes[g, 91])
            rows[g] = {"between_all": len(x), "between_core": int(inside(x).sum())}
    return rows


if __name__ == "__main__":
    import os

    os.chdir(BASE)
    out = BASE / "physical"
    out.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        lib = compile_kernel(Path(tmp))
        for coord in sorted(PILOT):
            file = out / (block(coord) + ".json")
            started = time.monotonic()
            from checkpoint import atomic_task, code, signature
            from local27 import R

            files = [
                *code("physical.py", "topology.py"),
                BASE / "rays.so",
                R / "code/metrics.py",
                R / "code/edge.py",
                *[
                    R / "code/kit-nativo/tools" / k
                    for k in (
                        "full.py",
                        "edge_check.py",
                        "audit_crossings.py",
                        "crosses.cpp",
                        "distance.py",
                        "distance.cpp",
                        "recto_rays.cpp",
                    )
                ],
            ]
            for g in ("AB", "CD"):
                ref = parent(coord, g)
                files.append(ref / "done.json")
                files.extend(sorted(ref.glob("turn_*/sheet/mesh.obj")))

            def calculate(coord=coord, file=file, started=started):
                row = run(coord, lib)
                row["wall_s"] = time.monotonic() - started
                save(file, row)

            atomic_task(file, signature(files), calculate)
            print(file.name, read(file)["wall_s"], flush=True)
