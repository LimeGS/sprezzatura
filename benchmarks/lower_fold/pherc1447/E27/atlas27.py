"""Process a frozen OBJ, including all faces in its halo. Audit the saved texture and mesh."""

import os
import resource
import sys
import time
from pathlib import Path

import numpy as np
from edge import npy_hash
from metrics import bending

from local27 import BASE, R, digest, inputs, parent, read, require, save, tag, tasks
from render27 import determinant, render
from topology import PITCH, collisions, export, load_obj, pack, split, texcoords


def stretch(p, t, tri, after):
    xyz = p[t]
    x = xyz[:, 1] - xyz[:, 0]
    y = xyz[:, 2] - xyz[:, 0]
    d = np.linalg.norm(x, axis=1)
    area = np.linalg.norm(np.cross(x, y), axis=1) / 2
    require(area.min() > 0, "3D degeneracy")
    inv = np.zeros((len(t), 2, 2))
    inv[:, 0, 0] = 1 / d
    inv[:, 0, 1] = -(x * y).sum(1) / (d * 2 * area)
    inv[:, 1, 1] = d / (2 * area)

    def errors(u):
        sides = (u[:, 1:] - u[:, :1]) * PITCH
        J = sides.transpose(0, 2, 1) @ inv
        singular = np.linalg.svd(J, compute_uv=False)
        return np.abs(singular - 1).max(1), determinant(sides[:, 0], sides[:, 1])

    e, sign = errors(tri)
    b, check = errors(after)
    require((sign * check > 0).all(), "orientation")
    change = float(np.max(abs(e - b)))
    require(change < 1e-6, "stretch change")
    return {
        "area_mm2": float(area.sum() / 1e6),
        "nonpositive": int((sign <= 0).sum()),
        "rms": float(np.sqrt(np.average(e * e, weights=area))),
        "rms_after": float(np.sqrt(np.average(b * b, weights=area))),
        "p95_face": float(np.percentile(e, 95)),
        "max_stretch_change": change,
        "over_one_percent_area": float(area[e > 0.01].sum() / area.sum()),
        "p95_bending_deg": bending(p, t),
    }


def process(key, source, ref, n, destination):
    started = time.monotonic()
    obj = source / "sheet/mesh.obj"
    receipt = ref / "done.json"
    d = read(receipt)
    out = destination / key
    out.mkdir(exist_ok=False, parents=True)
    level = f"turn_-0{n}"
    if not key.startswith("fibre"):
        for k in ["sheet/mesh.obj", "sheet/SHEET-EXTRACT.json", "sheet/mask.npy"]:
            require(digest(source / k) == d["output_sha256"][level + "/" + k], (key, k))
    meta = read(source / "sheet/SHEET-EXTRACT.json")
    require(
        meta["pitch_um"] == PITCH
        and meta["fibre_align"]["converged"]
        and not meta["partial_mesh"]
        and meta["status"] == "COMPLETE",
        "solver",
    )
    p, t, v, raw, uv_idx = load_obj(obj)
    require(
        np.array_equal(t, uv_idx)
        and len(t) == meta["faces"]
        and len(raw) == len(p) == meta["vertices"],
        "source OBJ",
    )
    uv = (raw - raw.min(0)) / PITCH
    tri = uv[t]
    original_size = np.array(np.load(source / "sheet/mask.npy").shape[::-1])
    require(np.array_equal(np.ceil(uv.max(0)) + 1, original_size), "raster extent")
    pairs = collisions(tri)
    label, links, stats = split(t, p, tri, pairs)
    offset, size = pack(tri, label)
    vt, ft = texcoords(t, uv, label, offset, size)
    packed = export(out, p, t, v, vt, ft)
    after = packed * size - 0.5
    back = after - offset[label, None, :]
    error = float(np.max(np.abs(back - tri)))
    require(error < 1e-9, "inverse chart")
    mesh = stretch(p, t, tri, after)
    np.savez_compressed(
        out / "map.npz",
        labels=label,
        shift_xy=offset,
        atlas_wh=size,
        source_wh=original_size,
        uv_origin_um=raw.min(0),
        pitch_um=PITCH,
        cut_vertices_faces=links,
        source_conflicts=pairs,
    )
    vol = inputs(d)
    require(npy_hash(vol) == d["ct_sha256"], "CT checksum")
    result = render(
        out,
        tri,
        p,
        t,
        label,
        offset,
        size,
        packed,
        original_size,
        vol,
        np.array(d["ct_lo_zyx"][::-1]),
    )
    del vol
    record = dict(
        key=key,
        source_sha256=digest(obj),
        receipt_sha256=digest(receipt),
        ct_sha256=d["ct_sha256"],
        vertices=len(p),
        faces=len(t),
        pairs=len(pairs),
        pairs_after=0,
        roundtrip_error_px=error,
        shape_wh=size.tolist(),
        before_wh=original_size.tolist(),
        **stats,
        **result,
        **mesh,
    )
    record.update(
        outputs={f.name: digest(f) for f in out.iterdir() if f.is_file()},
        wall_s=time.monotonic() - started,
        rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    save(out / "report.json", record)
    print(
        key,
        len(t),
        len(pairs),
        stats["charts"],
        new_count(record),
        round(record["wall_s"], 2),
        flush=True,
    )
    return record


def new_count(r):
    return r["after"]["occupied"] - r["before"]["occupied"]


def cases():
    for c, g, n in tasks():
        ref = parent(c, g)
        if read(ref / "done.json")["levels"][str(-n)]["status"] != "empty_surface":
            yield tag(c, g, n), ref / f"turn_-0{n}", ref, n
    for g in ("AB", "CD"):
        ref = R / ("joint" + g) / "b_0168_0008_0005"
        for n in (90, 91):
            yield f"joint-{g}-{n}", ref / f"turn_-0{n}", ref, n
    for mode in ("plain", "zero", "low"):
        ref = R / "jointAB" / "b_0168_0008_0005"
        yield (
            "fibre-" + mode,
            Path(os.environ.get("FIB27", BASE / "fib27")) / mode,
            ref,
            91,
        )


def batch():
    import subprocess
    from concurrent.futures import ThreadPoolExecutor

    def one(key):
        return subprocess.run([sys.executable, __file__, key], check=False).returncode

    with ThreadPoolExecutor(max_workers=int(os.getenv("WORKERS", "2"))) as pool:
        failures = list(pool.map(one, [a[0] for a in cases()]))
    require(not any(failures), failures)


if __name__ == "__main__":
    dest = BASE / os.getenv("ATLAS", "results")
    if len(sys.argv) == 1:
        batch()
    else:
        (job,) = [j for j in cases() if j[0] == sys.argv[1]]
        from checkpoint import atomic_task, code, signature

        key, source, ref, n = job
        recipe = signature(
            [
                *code(
                    "atlas27.py",
                    "topology.py",
                    "render27.py",
                    "charts27.cpp",
                    "charts27.so",
                ),
                R / "code/metrics.py",
                ref / "done.json",
                *[
                    source / "sheet" / k
                    for k in ("mesh.obj", "mask.npy", "SHEET-EXTRACT.json")
                ],
            ]
        )
        atomic_task(dest / key, recipe, lambda: process(*job, dest))
