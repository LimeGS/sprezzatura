"""Re-render the 2x2x2 seam derivative, preserving face sources and paired half-edges."""

import os
import resource
import sys
import time
from pathlib import Path

import numpy as np
from edge import npy_hash
from PIL import Image
from scipy.ndimage import map_coordinates

from local27 import BASE, digest, inputs, parent, read, require, save
from render27 import address, grid, independent
from topology import PITCH, collisions, load_obj, pack

SEAMS = Path(os.getenv("SEAMS", BASE / "costuras"))
RESULTS = BASE / "results"


def batch_data(key, m, z, fix):
    parts = []
    points = np.zeros((len(z["twin_edges"]), 2, 2, 2))
    plots = np.full(points.shape[:2], -1, "i4")
    nc = 0
    changed = np.concatenate([z["indices"], fix["indices"]])
    moved_xyz = np.vstack([z["xyz_vox"], fix["xyz_vox"]])
    require(len(np.unique(changed)) == len(changed), "conflicting update")
    for i, name in enumerate(m["blocks"]):
        group = key[:2]
        n = int(key[2:])
        source = parent(tuple(map(int, name.split("_")[1:])), group)
        folder = source / f"turn_-0{n}"
        view = RESULTS / f"{name}-{group}-{n}"
        masks = z["keep"][slice(*z["face_starts"][i : i + 2])]
        start, end = z["starts"][i : i + 2]
        if not masks.size:
            require(start == end and not (folder / "sheet/mesh.obj").exists(), "empty")
            continue
        report = read(view / "report.json")
        require(
            m["inputs"][i]
            == digest(folder / "sheet/mesh.obj")
            == report["source_sha256"],
            "seam input",
        )
        require(digest(view / "map.npz") == report["outputs"]["map.npz"], "labels")
        mapping = np.load(view / "map.npz")
        p, t, _, vt, q = load_obj(folder / "sheet/mesh.obj")
        require(np.array_equal(t, q) and len(p) == end - start, "indices")
        p = p / PITCH
        use = (changed >= start) & (changed < end)
        fixed = (fix["indices"] >= start) & (fix["indices"] < end)
        if fixed.any():
            require(
                np.array_equal(
                    p[fix["indices"][fixed] - start], fix["original_vox"][fixed]
                ),
                "patch original",
            )
        p[changed[use] - start] = moved_xyz[use]
        sides = z["twin_tiles"] == i
        edges = z["twin_edges"][sides] - start
        fi = z["twin_faces"][sides]
        require(
            masks[fi].all() and (t[fi, :, None] == edges[:, None, :]).any(1).all(),
            "incidence",
        )
        tex = (vt - mapping["uv_origin_um"]) / PITCH
        points[sides] = tex[edges]
        labels = mapping["labels"]
        plots[sides] = nc + labels[fi]
        parts.append(
            (
                i,
                source,
                p,
                t[masks],
                tex[t[masks]],
                labels[masks] + nc,
                np.flatnonzero(masks),
            )
        )
        nc += report["charts"]
    require((plots >= 0).all(), "chart transfer")
    p = np.vstack([row[2] for row in parts])
    e = z["twin_edges"]
    require(np.array_equal(p[e[:, 0]], p[e[:, 1, ::-1]]), "twin gap")
    t = np.vstack([r[3] + z["starts"][r[0]] for r in parts]).astype("i4")
    labels = np.concatenate([r[5] for r in parts])
    tri = np.vstack([r[4] for r in parts])
    used, index = np.unique(labels, return_inverse=True)
    require(np.isin(plots, used).all(), "seam chart")
    shift, size = pack(tri, index)
    points += shift[np.searchsorted(used, plots)][:, :, None]
    length = np.linalg.norm(points[:, :, 1] - points[:, :, 0], axis=2)
    mismatch = abs(length[:, 0] - length[:, 1])
    packed = tri + shift[index, None, :]
    require(not len(collisions(packed)), "assembled overlap")
    return parts, p, t, packed, points, shift, index, size, mismatch


def render(parts, packed, size):
    out = np.zeros((int(size.prod()), 2), "u1")
    cover = missed = 0
    a = 0
    best = 0.0
    for _, src, p, t, _, _, _ in parts:
        if not len(t):
            continue
        b = a + len(t)
        xy, face, w = grid(packed[a:b])
        a = b
        dest = address(xy, size)
        require((out[dest, 1] == 0).all(), "chart collision")
        first = np.full(len(out), len(dest), int)
        np.minimum.at(first, dest, np.arange(len(dest)))
        samples = (w[:, :, None] * p[t[face]]).sum(1)
        if len(dest):
            require(
                np.linalg.norm(samples - samples[first[dest]], axis=1).max() < 1e-6,
                "ambiguous CT",
            )
            d = read(src / "done.json")
            vol = inputs(d)
            require(npy_hash(vol) == d["ct_sha256"], "CT input")
            local = samples - np.array(d["ct_lo_zyx"][::-1])
            ct = map_coordinates(
                vol, local[:, ::-1].T, order=1, output="d", cval=np.nan
            )
            require(np.isfinite(ct).all(), "CT support")
            best = max(best, independent(vol, local, ct))
            out[dest, 0] = np.rint(ct).clip(0, 255)
            out[dest, 1] = 255
            cover += len(dest)
            del vol
        missed += len(t) - len(np.unique(face))
    require(a == len(packed), "triangle accounting")
    return out.reshape(size[1], size[0], 2), cover, missed, best


def run(key, fix_path=None):
    started = time.monotonic()
    zpath = SEAMS / f"stitch-{key}.npz"
    z = dict(np.load(zpath))
    m = read(zpath.with_suffix(".json"))
    require(m["unmatched_guard"] == m["ambiguous"] == 0, "seam pairs")
    fix = (
        {"indices": np.array([], int), "xyz_vox": np.empty((0, 3))}
        if not fix_path
        else dict(np.load(fix_path))
    )
    out = BASE / "ensemble" / (key if not fix_path else key + "-repair")
    out.mkdir(exist_ok=False, parents=True)
    parts, p, t, packed, points, shift, labels, size, mis = batch_data(key, m, z, fix)
    img, hits, missed, delta = render(parts, packed, size)
    Image.fromarray(img).save(out / "CT0.png")
    require(np.array_equal(np.asarray(Image.open(out / "CT0.png")), img), "CT0")
    require(len(t) == m["triangles"], "faces")
    # Keep the offsets into the unmodified local face arrays, including tile IDs.
    owner = np.concatenate([np.full(len(r[-1]), r[0], "u1") for r in parts])
    face = np.concatenate([r[-1] for r in parts]).astype("i4")
    np.savez_compressed(
        out / "mesh.npz",
        xyz_vox=p,
        tri=t,
        uv_px=packed,
        labels=labels.astype("i4"),
        pitch_um=PITCH,
        source_tile=owner,
        source_face=face,
        twin_uv_px=points,
        twin_vertices=z["twin_edges"],
        twin_tiles=z["twin_tiles"],
        twin_faces=z["twin_faces"],
        tile_vertex_offsets=z["starts"],
        shift_xy=shift,
    )
    row = {
        "key": key,
        "faces": len(t),
        "pairs": len(points),
        "uv_collisions": 0,
        "max_gap_xyz_vox": 0.0,
        "p95_edge_length_diff_px": float(np.percentile(mis, 95)),
        "max_edge_length_diff_px": float(mis.max()),
        "size_wh": size.tolist(),
        "charts": len(shift),
        "samples": hits,
        "occupied": int((img[:, :, 1] > 0).sum()),
        "missed": missed,
        "ct_error": delta,
        "stitch_sha256": digest(zpath),
        "repair_sha256": digest(Path(fix_path)) if fix_path else None,
        "outputs": {f.name: digest(f) for f in out.iterdir()},
        "wall_s": time.monotonic() - started,
        "rss": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    }
    save(out / "report.json", row)
    print(key, row, flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
