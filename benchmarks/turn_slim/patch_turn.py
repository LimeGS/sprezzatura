"""Build and validate a full E21 atlas on a frozen E20 turn.

The default tries a joint uncut UV map first. The split mode enumerates a
binary tree of rectangular cell partitions and selects a feasible cover.
All output faces retain the original ID, order and corner orientation.
"""

import argparse
import ctypes as c
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import patch_audit
import patch_ct
from patch_cut_bound import edge_bound
from patch_raster import supplement
from patch_select import solve
from recto_embedding import verify


def write(path, data):
    with path.open("x") as fp:
        json.dump(data, fp, indent=2, allow_nan=False)
        fp.write("\n")


def native(path):
    fn = c.CDLL(str(path.resolve())).patch
    fn.argtypes = [
        c.c_int,
        c.c_int,
        c.c_void_p,
        c.c_void_p,
        c.c_int,
        c.c_int,
        c.c_void_p,
        c.c_void_p,
        c.c_void_p,
    ]
    fn.restype = c.c_int
    return fn


def strip_native(path):
    fn = c.CDLL(str(path.resolve())).strips
    fn.argtypes = [c.c_int] * 4 + [c.c_void_p] * 8
    fn.restype = c.c_int
    return fn


def strips(grid, fn, mode=2):
    n = len(grid.faces) // 2
    index = np.empty(4 * n, "i4")
    uv = np.empty((4 * n, 2), "f8")
    tri = np.empty((2 * n, 3), "i4")
    chart = np.empty(2 * n, "i4")
    stats = np.empty(7, "f8")
    count = fn(
        grid.w,
        grid.h,
        n,
        mode,
        *(
            x.ctypes.data
            for x in [grid.quad, grid.ids, grid.points, index, uv, tri, chart, stats]
        ),
    )
    if count <= 0 or not np.isfinite(stats).all():
        raise ValueError(f"Strip generation failed ({count})")
    return index[:count], uv[:count], tri, chart, stats


class Lattice:
    """Recover cell IDs from the unmodified, rotated extraction grid."""

    def __init__(self, xyz, faces, seed):
        if (
            not len(faces)
            or len(faces) % 2
            or faces.ndim != 2
            or faces.shape[1] != 3
            or faces.min() < 0
            or faces.max() >= len(xyz)
            or seed.shape != (len(xyz), 2)
            or xyz.shape[1:] != (3,)
            or not np.isfinite(seed).all()
            or not np.isfinite(xyz).all()
        ):
            raise ValueError("Invalid turn geometry")
        a, b, d = faces[0]
        basis = np.array([seed[d] - seed[b], seed[a] - seed[b]]) / 4
        if not np.allclose(basis @ basis.T, np.eye(2), atol=1e-6):
            raise ValueError("Expected a four-voxel turn grid")
        v = (seed - seed[b]) @ basis.T / 4
        v -= v.min(0)
        if (
            not np.isfinite(v).all()
            or v.max() > 1e8
            or abs(v - np.rint(v)).max() > 1e-3
        ):
            raise ValueError("Off-grid extraction vertex")
        ij = v.round().astype("i4")
        self.w, self.h = map(int, ij.max(0) + 1)
        w, h = self.w, self.h
        if w * h > min(100_000_000, 16 * len(xyz)):
            raise ValueError("Turn lattice too sparse")
        self.ids = np.full((h, w), -1, "i4")
        grid = ij[:, 1] * w + ij[:, 0]
        self.ids.ravel()[grid] = np.arange(len(grid))
        if (self.ids >= 0).sum() != len(grid):
            raise ValueError("Repeated grid site")
        k = grid[faces[::2, 1]]
        if (
            (k % w == w - 1).any()
            or (k // w == h - 1).any()
            or not np.array_equal(grid[faces[::2]], k[:, None] + [w, 0, 1])
            or not np.array_equal(grid[faces[1::2]], k[:, None] + [w, 1, w + 1])
        ):
            raise ValueError("Invalid cell triangulation")
        self.quad = np.full((h, w), -1, "i4")
        self.quad.ravel()[k] = np.arange(len(k))
        self.mask = (self.quad >= 0).astype("u1")
        if self.mask.sum() != len(k):
            raise ValueError("Duplicate quad")
        self.points = np.zeros((h, w, 3), dtype="f8")
        self.points.reshape(-1, 3)[grid] = xyz
        self.faces = faces
        self.root = (0, 0, h - 1, w - 1)

    def fit(self, fn, box, full, save):
        i, j, u, v = box
        if not (0 <= i < u < self.h and 0 <= j < v < self.w):
            raise ValueError("Invalid cell bounds")
        r = np.empty(9)
        width, height = v - j + 1, u - i + 1
        uv = labels = None
        if save:
            uv = np.empty((height, width, 2))
            labels = np.empty(int(self.mask[i:u, j:v].sum()), "i4")
        ok = fn(
            width,
            height,
            self.points[i, j].ctypes.data,
            self.mask[i : i + 1, j : j + 1].ctypes.data,
            self.w,
            int(full),
            r.ctypes.data,
            uv.ctypes.data if save else None,
            labels.ctypes.data if save else None,
        )
        if ok < 0 or not np.isfinite(r).all():
            raise ValueError("Native fit failed")
        stats = {
            "box": box,
            "parts": int(r[1]),
            "n": int(r[0]),
            "area": r[2],
            "bad": r[3:6].astype(int).tolist(),
            "area_bad": r[6:].tolist(),
            "seams": 0,
            "length": 0.0,
            "valid": bool(ok),
        }
        return stats, uv, labels

    def branch(self, fn, idx, box, depth):
        i, j, u, v = box
        y, x = np.nonzero(self.mask[i:u, j:v])
        i, u = i + int(y.min()), i + int(y.max()) + 1
        j, v = j + int(x.min()), j + int(x.max()) + 1
        del x, y
        node = self.fit(fn, (i, j, u, v), False, False)[0] | {"id": idx}
        if idx >= 2**depth or max(v - j, u - i) == 1:
            return node, {}
        m, p = self.mask, self.points
        if v - j >= u - i:
            mid = j + round((v - j) / 2)
            e = m[i:u, mid - 1] & m[i:u, mid]
            vec = p[i + 1 : u + 1, mid] - p[i:u, mid]
            children = ((i, j, u, mid), (i, mid, u, v))
        else:
            mid = i + round((u - i) / 2)
            e = m[mid - 1, j:v] & m[mid, j:v]
            vec = p[mid, j + 1 : v + 1] - p[mid, j:v]
            children = ((i, j, mid, v), (mid, j, u, v))
        node.update(
            split=int(e.sum()),
            split_length=np.linalg.norm(vec[e.astype(bool)], axis=1).sum(),
        )
        return node, {2 * idx + k: b for k, b in enumerate(children)}

    def catalog(self, fn, depth, workers):
        if not 0 <= depth <= 16 or workers < 1:
            raise ValueError("Invalid depth or worker count")
        live = {1: self.root}
        nodes = []
        with ThreadPoolExecutor(workers) as pool:
            while live:
                tasks = [
                    pool.submit(self.branch, fn, i, b, depth) for i, b in live.items()
                ]
                live = {}
                for task in tasks:
                    node, children = task.result()
                    nodes.append(node)
                    live.update(children)
        return nodes

    def assemble(self, fn, boxes, full=False):
        tri = np.empty_like(self.faces)
        charts = np.full(len(tri) // 2, -1, "i4")
        offset = count = 0
        index, coords = [], []
        for box in boxes:
            i, j, u, v = box
            st, uv, labels = self.fit(fn, box, full, True)
            if not st["valid"]:
                raise ValueError("Unresolved triangle or boundary failure")
            y, x = np.nonzero(self.mask[i:u, j:v])
            q = self.quad[i + y, j + x]
            if (charts[q] >= 0).any():
                raise ValueError("Repeated source cell")
            charts[q] = labels + offset
            offset += st["parts"]
            if tuple(box) == self.root and len(boxes) == 1:
                out = np.empty((np.count_nonzero(self.ids >= 0), 2))
                out[self.ids[self.ids >= 0]] = uv[self.ids >= 0]
                return (
                    np.arange(len(out), dtype="i4"),
                    out,
                    self.faces,
                    np.repeat(charts, 2),
                )
            used = np.zeros(uv.shape[:2], bool)
            for dy, dx in ((0, 0), (0, 1), (1, 0), (1, 1)):
                used[y + dy, x + dx] = True
            local = np.full(used.shape, -1, "i4")
            src = self.ids[i : u + 1, j : v + 1][used]
            local[used] = np.arange(len(src)) + count
            count += len(src)
            index.append(src)
            coords.append(uv[used])
            down, right = local[y + 1, x], local[y, x + 1]
            tri[2 * q] = np.column_stack((down, local[y, x], right))
            tri[2 * q + 1] = np.column_stack((down, right, local[y + 1, x + 1]))
        if (charts < 0).any():
            raise ValueError("Uncovered source cell")
        return np.concatenate(index), np.vstack(coords), tri, np.repeat(charts, 2)


def bridge(faces, chart):
    a, b, _ = patch_audit.edge_pairs(faces)
    cut = chart[a // 3] != chart[b // 3]
    return np.column_stack((a[cut], b[cut]))


def publish(out, arrays, xyz, faces, proof, selection, strip_stats=None):
    index, uv, tri, chart = arrays
    result = patch_audit.charts(xyz, faces, index, uv, tri, chart)
    if not result["pass"]:
        raise ValueError("Failed UV quantiles")
    if result["seams"]["edges"] == 0 and strip_stats is None and selection is None:
        result["global"] = verify(uv, tri)
        pairs = np.empty((0, 2), "i4")
    else:
        pairs = bridge(faces, chart)
    if len(pairs) != result["seams"]["edges"] or (
        selection
        and (
            len(pairs) != selection["seams"]
            or result["charts"] != selection["parts"]
            or not np.isclose(result["seams"]["length_vox"], selection["length"])
            or result["distortion"]["faces_above_limits"] != selection["bad"]
            or not np.allclose(
                result["distortion"]["area_above_limits_vox2"],
                selection["area_bad"],
                rtol=1e-8,
                atol=1e-9,
            )
            or any(selection["variants"].values())
            or selection["catalog_sha256"] != patch_ct.digest(out / "catalog.json")
        )
    ):
        raise ValueError("Catalog does not match reconstructed atlas")
    if strip_stats is not None:
        parts, lower, peak, edges, length, error, area = strip_stats
        if (
            not result["distortion"]["within_one_percent"]
            or result["charts"] != parts
            or edges != len(pairs)
            or not np.isclose(length, result["seams"]["length_vox"])
            or not np.isclose(area * 0.00864**2, result["area_mm2"])
        ):
            raise ValueError("Strict strip cross-check failed")
        result["strips"] = {
            "minimum_before_collision_splits": int(lower),
            "longest_cells": int(peak),
            "additional_splits": int(parts - lower),
            "generation_max_error": float(error),
        }
    files = {"index": index, "uv": uv, "tri": tri, "chart": chart, "seams": pairs}
    for name, arr in files.items():
        np.save(out / (name + ".npy"), arr)
    result["sha256"] = {k: patch_ct.digest(out / (k + ".npy")) for k in files}
    if selection:
        result["sha256"]["selection"] = patch_ct.digest(out / "selection.json")
    result["physical"] = proof
    write(out / "audit.json", result)


def generate(args):
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    xyz, faces, proof = patch_audit.physical(args.prefix, args.safe, args.reference)
    if (
        patch_ct.digest(args.seed)
        != json.loads((args.reference / "recheck.json").read_text())["sha256"]["uv"]
    ):
        raise ValueError("Wrong original UV grid")
    seed = np.memmap(args.seed, mode="r", dtype="<f8").reshape(-1, 2)
    grid = Lattice(xyz, faces, seed)
    if args.mode == "strict":
        *arrays, stats = strips(grid, strip_native(args.library))
        del grid
        publish(out, arrays, xyz, faces, proof, None, stats)
        return
    fn = native(args.library)
    if args.mode != "split":
        try:
            arrays = grid.assemble(
                fn,
                [grid.root],
                full={"off": 1, "direct": 2, "conservative": 3}[args.tail],
            )
            publish(out, arrays, xyz, faces, proof, None)
            return
        except ValueError as err:
            if args.mode == "uncut" or (out / "audit.json").exists():
                raise
            write(out / "rejected.json", {"uncut": str(err)})
    nodes = grid.catalog(fn, args.depth, args.workers)
    write(out / "catalog.json", nodes)
    result = solve(nodes)
    if not result["selected"]:
        raise ValueError("No feasible cover found in catalog")
    result["edge_proof"] = edge_bound(nodes, result["parts"], result["seams"])
    result["catalog_sha256"] = patch_ct.digest(out / "catalog.json")
    write(out / "selection.json", result)
    rows = {n["id"]: n for n in nodes}
    arrays = grid.assemble(fn, [rows[i]["box"] for i in result["selected"]])
    del grid
    publish(out, arrays, xyz, faces, proof, result)


def run(args):
    start = time.monotonic()
    generate(args)
    elapsed = time.monotonic() - start
    out = args.output
    inputs = (args.prefix, args.ct, args.reference / "shift.npy", out)
    ct = patch_ct.audit(
        *inputs, ct_zarr=args.ct_zarr, reference=args.reference / "recheck.json"
    )
    write(out / "ct.json", ct)
    if not ct["pass"]:
        raise ValueError("CT transfer failed")
    write(out / "raster.json", supplement(*inputs, out / "anchors.npz"))
    write(
        out / "time.json",
        {"build_and_audit_s": elapsed, "total_s": time.monotonic() - start},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("prefix", "safe", "reference", "seed", "ct", "library", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--ct-zarr", type=Path)
    p.add_argument(
        "--mode", choices=("auto", "uncut", "split", "strict"), default="auto"
    )
    p.add_argument(
        "--tail", choices=("off", "direct", "conservative"), default="conservative"
    )
    p.add_argument("--depth", type=int, default=6)
    p.add_argument("--workers", type=int, default=2)
    run(p.parse_args())
