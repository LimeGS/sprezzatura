"""Count proper intersections of PHerc1447 -90 and -91 in the native lower-fold crop.

Coordinates use absolute CT voxels. uv90/uv91 list (column,row) in the archived
domain. Each row is a pair of triangles, with one strict intersection witness.
The number of pairs is neither a contact area nor a number of distinct folds.
A zero count cannot exclude tangency, coplanar contact or edge-only contact.
"""

import argparse
import ctypes
import json
import mmap
import resource
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from scipy.ndimage import map_coordinates


def load(refs, patches, k):
    with np.load(refs / f"{k}.npz") as z:
        y, x = z["row"], z["col"]
        # Float32 archives are exactly representable after promotion. Preserve
        # additional precision supplied by optional float64 correction patches.
        p = np.ascontiguousarray(z["old_xyz"], float)
    if p.shape != (len(y), 3) or not np.isfinite(p).all():
        raise ValueError("Expected finite XYZ anchors")
    key = y.astype("int64") << 32 | x
    if not (np.diff(key) > 0).all():
        raise ValueError("Expected unique row-major reference coordinates")
    for patch in patches:
        with np.load(patch / f"accepted{k}.npz") as data:
            v, u, xyz = (data[name] for name in ("row", "col", "new_xyz"))
        if (
            v.ndim != 1
            or u.shape != v.shape
            or u.dtype.kind not in "iu"
            or v.dtype.kind not in "iu"
            or xyz.shape != (len(v), 3)
            or not np.isfinite(xyz).all()
        ):
            raise ValueError("Invalid patch")
        keys = v.astype("int64") << 32 | u.astype("int64")
        idx = np.searchsorted(key, keys)
        if (
            np.any(idx >= len(key))
            or not np.array_equal(y[idx], v)
            or not np.array_equal(x[idx], u)
            or len(np.unique(idx)) != len(idx)
        ):
            raise ValueError("Duplicate or unknown patch coordinates")
        p[idx] = xyz
    return {"y": y, "x": x, "p": p}


def topo(a):
    """Two triangles per valid four-corner cell, NE-SW diagonal."""
    y = a["y"] - a["y"].min()
    x = a["x"] - a["x"].min()
    grid = np.full((int(y.max()) + 2, int(x.max()) + 2), -1, "i4")
    grid[y, x] = np.arange(len(x))
    parts = []
    for s in range(0, len(x), 100000):
        u, v = x[s : s + 100000], y[s : s + 100000]
        i = grid[v + 1, u]
        j = grid[v, u + 1]
        d = grid[v + 1, u + 1]
        ok = (i >= 0) & (j >= 0) & (d >= 0)
        t = np.empty((int(ok.sum()) * 2, 3), "i4")
        t[::2, 0] = s + np.flatnonzero(ok)
        t[::2, 1] = j[ok]
        t[::2, 2] = i[ok]
        t[1::2, 0] = d[ok]
        t[1::2, 1] = i[ok]
        t[1::2, 2] = j[ok]
        parts.append(t)
    return np.concatenate(parts)


def compile_kernel(folder):
    target = Path(folder) / "crossings.so"
    src = Path(__file__).with_name("crosses.cpp")
    subprocess.run(
        ["g++", "-O3", "-std=c++20", "-shared", "-fPIC", str(src), "-o", str(target)],
        check=True,
    )
    fn = ctypes.CDLL(str(target.resolve())).intersections
    i = ctypes.c_int
    fn.argtypes = [
        i,
        ctypes.c_void_p,
        ctypes.c_void_p,
        i,
        ctypes.c_void_p,
        ctypes.c_void_p,
        i,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    fn.restype = i
    return fn


def intersect(lib, p, t, q, f):
    for x, faces in [(p, t), (q, f)]:
        if (
            x.dtype != np.float64
            or faces.dtype != np.int32
            or not x.flags.c_contiguous
            or not faces.flags.c_contiguous
            or faces.ndim != 2
            or faces.shape[1] != 3
            or x.ndim != 2
            or x.shape[1] != 3
        ):
            raise ValueError("Expected contiguous float64 points and int32 faces")
        if (
            len(faces) == 0
            or faces.min() < 0
            or faces.max() >= len(x)
            or not np.isfinite(x).all()
        ):
            raise ValueError("Invalid mesh")
    cap = 500000
    pairs = np.empty((cap, 2), "i4")
    pts = np.empty((cap, 3), "f8")
    n = lib(
        len(t),
        p.ctypes.data,
        t.ctypes.data,
        len(f),
        q.ctypes.data,
        f.ctypes.data,
        cap,
        pairs.ctypes.data,
        pts.ctypes.data,
    )
    if n < 0 or n > cap:
        raise ValueError(f"Intersection buffer exceeded: {n}")
    return pairs[:n], pts[:n]


def annotate(data, folder, axis):
    frame = json.loads((folder / "frame.json").read_text())
    path = np.array(json.loads(axis.read_text())) / frame["voxel_um"]
    for name in ["ct", "field"]:
        arr = np.load(folder / f"{name}.npy", mmap_mode="r")
        origin = np.array(frame[name + "_origin_xyz"])
        step = np.array(frame[name + "_spacing_xyz"])
        for suffix in ("", "90", "91"):
            xyz = data["xyz" + suffix]
            values = np.empty(xyz.shape[:-1], dtype=float)
            for i in range(0, len(xyz), 128):
                sl = slice(i, i + 128)
                q = xyz[sl]
                u = (q - origin) / step
                val = map_coordinates(
                    arr,
                    np.moveaxis(u[..., ::-1], -1, 0),
                    order=1,
                    output=float,
                    prefilter=False,
                    cval=np.nan,
                )
                arr._mmap.madvise(mmap.MADV_DONTNEED)
                if name == "field":
                    x, y = (
                        np.interp(q[..., 2], path[:, 2], path[:, k]) for k in (0, 1)
                    )
                    val = (
                        val / 1.016
                        + (np.arctan2(q[..., 1] - y, q[..., 0] - x) / (2 * np.pi)) % 1
                    )
                values[sl] = val
            if not np.isfinite(values).all():
                raise ValueError("Missing crop support at crossing")
            data[("level" if name == "field" else "ct") + suffix] = values


def audit(refs, patches, folder, axis, output):
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        lib = compile_kernel(tmp)
        a, b = (load(refs, patches, k) for k in (90, 91))
        t, f = topo(a), topo(b)
        pairs, xyz = intersect(lib, a["p"], t, b["p"], f)
    report = {
        "patches": [str(p) for p in patches],
        "pairs": len(pairs),
        "triangles90": len(t),
        "triangles91": len(f),
        "face_counts": {},
        "units": "global CT voxels",
        "uv_order": ["col", "row"],
        "level_formula": "W / 1.016 + wrapped_angle_turns",
    }
    data = {"xyz": xyz}
    for s, item, faces, column in [("90", a, t, 0), ("91", b, f, 1)]:
        ids = pairs[:, column]
        report["face_counts"][s] = len(np.unique(ids))
        tri = faces[ids]
        data["uv" + s] = np.stack((item["x"][tri], item["y"][tri]), axis=-1)
        data["xyz" + s] = item["p"][tri]
    del a, b, t, f
    annotate(data, folder, axis)
    bright = data["ct"] >= 80
    seven = bright & (data["ct90"] >= 80).all(1) & (data["ct91"] >= 80).all(1)
    levels, counts = np.unique(np.rint(data["level"]).astype(int), return_counts=True)
    report.update(
        ct80=int(bright.sum()),
        all_seven_ct80=int(seven.sum()),
        nearest_field_level=dict(zip(map(str, levels), map(int, counts))),
        peak_mib=resource.getrusage(0).ru_maxrss / 1024,
    )
    np.savez(str(output) + ".npz", **data)
    Path(str(output) + ".json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--refs", type=Path, required=True)
    ap.add_argument(
        "--patch",
        type=Path,
        action="append",
        default=[],
        help="Directory of accepted90/91.npz. Later patches overwrite earlier coordinates.",
    )
    ap.add_argument("--volumes", type=Path, required=True)
    ap.add_argument(
        "--axis",
        type=Path,
        required=True,
    )
    ap.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Output prefix, produces .json and .npz",
    )
    args = ap.parse_args()
    audit(args.refs, args.patch, args.volumes, args.axis, args.output)
