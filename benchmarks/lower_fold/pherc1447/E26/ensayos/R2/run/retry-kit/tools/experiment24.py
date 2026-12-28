"""Native E24 reconstruction of D in PHerc1447. Locations use global XYZ voxels."""

import json
import mmap
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter
from solve import sample

from surface24 import contour, topology

CENTER = np.array([2955, 5146, 21639])
HALF = np.array([64, 40, 40])
ORIGIN = (CENTER - HALF - 16) // 2 * 2
END = (CENTER + HALF + 17) // 2 * 2


def roi(points):
    return (np.abs(points - CENTER) < HALF).all(-1)


class Scan:
    def __init__(self, folder, axis):
        frame = json.loads((folder / "frame.json").read_text())
        if (
            frame["ct_spacing_xyz"] != [1, 1, 1]
            or frame["axis_order"] != "zyx"
            or frame["voxel_um"] != 8.64
            or frame["field_spacing_xyz"] != [2, 2, 2]
        ):
            raise ValueError("Unsupported scale")
        self.co = np.array(frame["ct_origin_xyz"])
        self.fo = np.array(frame["field_origin_xyz"])
        self.ct = np.load(folder / "ct.npy", "r")
        self.w = np.load(folder / "field.npy", "r")
        self.axis = np.array(json.loads(axis.read_text())) / 8.64
        if (self.co[0] % 2) or (self.fo % 2).any():
            raise ValueError("Unexpected lattice")

    def release(self):
        # Release file-backed pages between turns on memory-limited hosts.
        for array in (self.ct, self.w):
            mapping = getattr(array, "_mmap", None)
            if hasattr(mapping, "madvise") and hasattr(mmap, "MADV_DONTNEED"):
                mapping.madvise(mmap.MADV_DONTNEED)

    def level(self, p):
        x, y = (np.interp(p[..., 2], self.axis[:, 2], self.axis[:, i]) for i in [0, 1])
        theta = (np.arctan2(p[..., 1] - y, p[..., 0] - x) / (2 * np.pi)) % 1
        return sample(self.w, (p - self.fo) * 0.5) / 1.016 + theta + 90

    def intensity(self, p, parity=None):
        if parity is None:
            return sample(self.ct, p - self.co)
        return sample(
            self.ct[:, :, parity::2], (p - self.co - [parity, 0, 0]) / [2, 1, 1]
        )

    def lattice(self):
        axes = [np.arange(a, b + 1, 2) for a, b in zip(ORIGIN, END)]
        p = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1)
        v = self.level(p)
        if not np.isfinite(v).all():
            raise ValueError("Missing field")
        return p, v


def ct_update(scan, coords, v, weight=1.0):
    # Match both levels using the even X planes. Keep the signed side
    # of each tetrahedral corner so connectivity and contour order persist.
    gradient = np.stack(np.gradient(v, 2.0), axis=-1)
    g = np.linalg.norm(gradient, axis=-1)
    target = np.where(v > -0.5, 0.0, -1.0)
    idx = (g > 0.008) & (np.abs(v - target) < np.minimum(0.49, 4 * g))
    length = g[idx]
    normal = gradient[idx] / length[:, None]
    p = coords[idx] - normal * ((v[idx] - target[idx]) / length)[:, None]
    offsets = np.arange(-3, 3.01, 0.5)
    prof = scan.intensity(p[:, None] + normal[:, None] * offsets[None, :, None], 0)
    if not np.isfinite(prof).all():
        raise ValueError("Missing training CT")
    # Estimate a local material centre, favoring the nearest bright ridge.
    strength = np.maximum(prof - 75, 0) ** 2 * np.exp(-0.5 * (offsets / 1.65) ** 2)
    dv = -(strength @ offsets / np.maximum(strength.sum(1), 1.0e-6)) * length
    field = np.zeros_like(v)
    trust = np.zeros_like(v)
    trust[idx] = np.minimum(strength.sum(1) / 3200, 1.0)
    field[idx] = dv * trust[idx]
    change = gaussian_filter(field, 0.65) / np.maximum(
        gaussian_filter(trust, 0.65), 0.4
    )
    cap = np.minimum(0.14, 0.80 * np.abs(v - target))
    trial = v + np.clip(weight * change, -cap, cap)
    for lev in (0, -1):
        if not np.array_equal(trial > lev, v > lev):
            raise ValueError("Contour sign change")
    return trial


def reference(root, n):
    # Stream each archived turn separately. Use only faces near D, keeping
    # a wide halo. Check the full set of bounding boxes to certify completeness.
    src = root / "aligned/union"
    with np.load(src / "refs" / f"{n}.npz") as data:
        r, c, p = data["row"], data["col"], data["old_xyz"]
    patch = dict(np.load(src / f"accepted{n}.npz"))
    keys = (r.astype("i8") << 32) | c
    if (np.diff(keys) <= 0).any():
        raise ValueError("Missing index ordering")
    pos = np.searchsorted(keys, (patch["row"].astype("i8") << 32) | patch["col"])
    if (
        (pos >= len(keys)).any()
        or not np.array_equal(r[pos], patch["row"])
        or not np.array_equal(c[pos], patch["col"])
        or not np.array_equal(p[pos], patch["old_xyz"])
    ):
        raise ValueError("Wrong E23 grid")
    if not np.can_cast(patch["new_xyz"].dtype, p.dtype):
        raise ValueError("Archive precision mismatch")
    p[pos] = patch["new_xyz"]
    # Visit all original complete cells in strips, including disjoint regions
    # reaching into the test volume. Avoid materializing the full face array.
    step = 32768
    keep = []
    for start in range(0, len(p), step):
        a = np.arange(start, min(len(p), start + step), dtype="i4")
        need = keys[a, None] + np.array([1, 2**32, 2**32 + 1])
        ind = np.minimum(np.searchsorted(keys, need), len(keys) - 1)
        good = (keys[ind] == need).all(1)
        a = a[good]
        b, c1, d = ind[good].T
        f = np.vstack(
            (np.column_stack((a, b, c1)), np.column_stack((d, c1, b)))
        ).astype("i4")
        tri = p[f]
        good = (tri.max(1) >= ORIGIN - 8).all(1) & (tri.min(1) <= END + 8).all(1)
        keep.append(f[good])
    k, t = np.unique(np.concatenate(keep).ravel(), return_inverse=True)
    return p[k].astype(float), t.reshape(-1, 3).astype("i4"), r[k], c[k]


def stats(scan, p, t, n):
    q = p[t]
    v = q.mean(1)
    mask = roi(v)
    q = q[mask]
    v = v[mask]
    norm = np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0])
    area = np.linalg.norm(norm, axis=1) * 0.5
    if (area <= 0).any():
        raise ValueError("Degenerate surface")

    def avg(a):
        return float(np.average(a, weights=area))

    rec = {
        "faces": len(area),
        "area": float(area.sum()),
        "off_phase": avg(abs(scan.level(v) + n - 90) > 0.46),
    }
    for label, parity in [("all", None), ("even", 0), ("odd", 1)]:
        ct = scan.intensity(v, parity)
        rec[label] = {"CT80": avg(ct >= 80), "mean": avg(ct)}
    return rec


def go(scan, folder, root):
    from tempfile import TemporaryDirectory

    from audit_crossings import compile_kernel, intersect

    folder.mkdir(exist_ok=False)
    with TemporaryDirectory() as td:
        lib = compile_kernel(td)
    xyz, v = scan.lattice()
    smooth = gaussian_filter(v, 1.0)
    fitted = ct_update(scan, xyz, smooth)
    del xyz
    scan.release()
    out = {}
    for label, field in [
        ("E23", None),
        ("raw", v),
        ("smooth", smooth),
        ("joint", fitted),
    ]:
        row = {}
        pair = []
        for n in [90, 91]:
            if field is None:
                p, t, y, x = reference(root, n)
                extra = {"row": y, "col": x}
            else:
                p, t = contour(field, ORIGIN, 2, 90 - n)
                extra = {}
            rec = stats(scan, p, t, n)
            if field is not None:
                labs, rec["mesh"] = topology(p, t)
                extra["component"] = labs
                if label == "joint" and any(
                    rec["mesh"][k]
                    for k in ("nonmanifold", "bad_boundary", "repeated_directed")
                ):
                    raise ValueError("Invalid mesh")
            hits, points = intersect(lib, p, t, p, t)
            use = (hits[:, 0] < hits[:, 1]) & roi(points)
            a, b = hits[use].T
            separate = ~(t[a, :, None] == t[b, None, :]).any((1, 2))
            rec["self_pairs"] = int(separate.sum())
            row[str(n)] = rec
            pair.append((p, t))
            np.savez_compressed(
                folder / f"{label}{n}.npz", p=p, t=t, ct=scan.intensity(p), **extra
            )
            scan.release()
            print(
                label,
                n,
                rec["self_pairs"],
                round(rec["area"]),
                rec["all"],
                rec["odd"],
                rec["off_phase"],
                flush=True,
            )
        (a, f), (b, g) = pair
        _, points = intersect(lib, a, f, b, g)
        row["crossings"] = int(roi(points).sum())
        print("cross", row["crossings"], flush=True)
        out[label] = row
        del pair, a, f, b, g, p, t
    (folder / "metrics.json").write_text(json.dumps(out, indent=2, allow_nan=False))


if __name__ == "__main__":
    import sys

    go(Scan(Path(sys.argv[1]), Path(sys.argv[2])), Path(sys.argv[4]), Path(sys.argv[3]))
