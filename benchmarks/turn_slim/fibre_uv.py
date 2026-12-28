"""E13. Fit material UV from a dense XYZ grid and traced H/V fibres.

Use the existing single-turn receipt and its JSON recipe. The input grid is
the fixed material surface, in micrometres. The forward map
stores (column, row) in pixel units at each source vertex. Keep its mask.
The correspondence to locked 3D samples is by source vertex index.
"""

import argparse
import hashlib
import json
import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree

D = np.array([[-1.0, 1, 0], [-1.0, 0, 1]])


def read_curves(path, origin, spacing):
    """SPZFIBR1 stores 0=V and 1=H and float32 voxel XYZ."""
    with path.open("rb") as f:
        if f.read(8) != b"SPZFIBR1":
            raise ValueError("Invalid fibre file")
        while record := f.read(5):
            if len(record) != 5:
                raise ValueError("Truncated record")
            family, count = struct.unpack("<BI", record)
            if family not in (0, 1) or not 2 <= count <= 16_000_000:
                raise ValueError("Invalid family or point count")
            a = np.fromfile(f, dtype="<f4", count=3 * count)
            if a.size != count * 3 or not np.isfinite(a).all():
                raise ValueError("Truncated or nonfinite curve")
            yield family, a.reshape(-1, 3) * spacing + origin


def det(g):
    return g[:, 0, 0] * g[:, 1, 1] - g[:, 0, 1] * g[:, 1, 0]


def sparse_rows(nodes, values, n):
    return sp.coo_matrix(
        (
            values.ravel(),
            (np.repeat(np.arange(len(nodes)), nodes.shape[1]), nodes.ravel()),
        ),
        shape=(len(nodes), n),
    ).tocsr()


class Geometry:
    """Use the same complete four-pixel cells and diagonal as turn_metric."""

    def __init__(self, xyz, mask, pitch):
        h, w = mask.shape
        self.shape = h, w
        self.pitch = pitch
        self.base = np.indices((h, w), dtype=float)[::-1].reshape(2, -1).T
        i = np.arange(w * h).reshape(h, w)[:-1, :-1].ravel()
        self.tri = np.vstack((np.c_[i, i + 1, i + w], np.c_[i + w + 1, i + w, i + 1]))
        valid = mask.ravel()[self.tri].all(axis=1)
        self.keep = np.tile(np.logical_and(*np.split(valid, 2)), 2)
        self.source = self.tri[self.keep]
        if not len(self.source):
            raise ValueError("No complete material cells")
        self.physical = xyz.reshape(-1, 3)[self.source]
        e = (self.physical[:, 1:] - self.physical[:, :1]) / pitch
        vals, q = np.linalg.eigh(e @ e.transpose(0, 2, 1))
        if not np.isfinite(vals).all() or vals.min() <= 0:
            raise ValueError("Nonfinite or collapsed source triangle")
        sv = np.sqrt(vals)
        self.inverse = (q / sv[:, None, :]) @ q.transpose(0, 2, 1)
        b = np.tile(np.eye(2), (len(self.tri), 1, 1))
        b[self.keep] = self.inverse
        b[len(i) :] *= -1
        # Exterior scaffold ties components together. The outer rectangle stays fixed.
        mass = np.where(self.keep, 1.0, 0.005)
        mass[self.keep] = np.clip(sv.prod(axis=1), 0.25, 4.0)
        self.amplitude = np.sqrt(mass)
        self.gradient = sparse_rows(
            np.repeat(self.tri, 2, axis=0),
            ((b @ D) * self.amplitude[:, None, None]).reshape(-1, 3),
            w * h,
        )
        self.free = np.arange(w * h).reshape(h, w)[1:-1, 1:-1].ravel()

    def delta(self, uv):
        p = uv[self.tri]
        return p[:, 1:] - p[:, :1]

    def statistics(self, uv):
        p = self.delta(uv)
        jac = self.inverse @ p[self.keep]
        sv = np.linalg.svd(jac, compute_uv=False)
        err = np.max(np.abs(sv - 1.0), axis=1)
        return {
            "triangles": len(err),
            "flips": int((det(p) <= 0).sum()),
            "min_signed_area2": float(det(p).min()),
            "over_1pct": int((err > 0.01).sum()),
            "maximum": float(err.max()),
            "p95": float(np.percentile(err, 95)),
            "rms": float(np.mean(err**2) ** 0.5),
        }


@dataclass
class Tracks:
    operator: sp.csr_matrix
    family: np.ndarray
    curve: np.ndarray
    weight: np.ndarray

    def angles(self, uv):
        direction = self.operator @ uv
        theta = np.abs(direction)
        axis = np.arange(len(theta))
        # The residual coordinate is u on V (0), v on H (1).
        return np.degrees(
            np.arctan2(theta[axis, self.family], theta[axis, 1 - self.family])
        )

    def summary(self, uv, rows):
        if not rows.any():
            return None
        angles = self.angles(uv)
        ids = np.unique(self.curve[rows])
        scores = [float(np.median(angles[self.curve == i])) for i in ids]
        return {
            "segments": int(rows.sum()),
            "curves": len(ids),
            "median_curve_angle_deg": float(np.median(scores)),
            "mean_curve_angle_deg": float(np.mean(scores)),
            "per_curve": dict(zip(map(str, ids), scores, strict=True)),
        }

    def subset(self, rows):
        return Tracks(
            self.operator[rows], self.family[rows], self.curve[rows], self.weight[rows]
        )


def match(geom, curves, radius_um):
    """Chords of eight samples with both ends near the same material chart."""
    p = geom.physical
    tree = cKDTree(p.mean(axis=1))
    # Each trace sample has a sparse interpolation on one of the nearby faces.
    # Clamp barycentric weights to the triangle before measuring 3D residual.
    proj = np.linalg.pinv(p[:, 1:] - p[:, :1])
    all_obs = []
    k = min(8, len(p))
    for cid, (family, points) in enumerate(curves):
        _, idx = tree.query(points, k=k, distance_upper_bound=radius_um + geom.pitch)
        idx = idx.reshape(len(points), k)
        select = np.nonzero(idx[:, 0] < len(p))[0]
        if len(select) < 6:
            continue
        cand = np.minimum(idx[select], len(p) - 1)
        delta = points[select, None, :] - p[cand, 0]
        bc = np.einsum("nki,nkij->nkj", delta, proj[cand])
        a = np.maximum(np.concatenate((1 - bc.sum(2, keepdims=True), bc), axis=2), 0)
        a /= a.sum(axis=2, keepdims=True)
        d = np.linalg.norm(
            (a[..., None] * p[cand]).sum(axis=2) - points[select, None, :], axis=2
        )
        d[idx[select] == len(p)] = np.inf
        row = np.arange(len(select))
        j = d.argmin(1)
        d = d[row, j]
        vertices = geom.source[cand[row, j]]
        bary = a[row, j]
        xy = (geom.base[vertices] * bary[..., None]).sum(1)
        pos = np.flatnonzero(d <= radius_um)
        groups = np.split(pos, np.flatnonzero(np.diff(select[pos]) != 1) + 1)
        chords = []
        for run in groups:
            length = min(8, len(run) - 1)
            if length < 5:
                continue
            for i in range(0, len(run) - length, 2):
                s, t = run[i], run[i + length]
                size = (
                    np.linalg.norm(points[select[t]] - points[select[s]]) / geom.pitch
                )
                span = np.linalg.norm(xy[t] - xy[s])
                if size < 3 or not 0.5 * size <= span <= 2 * size:
                    continue
                gap = max(d[s], d[t]) / radius_um
                chords.append(
                    (
                        np.r_[vertices[s], vertices[t]],
                        np.r_[-bary[s], bary[t]] / size,
                        family,
                        cid,
                        np.exp(-2 * gap * gap),
                    )
                )
        if len(chords) >= 2:
            all_obs.extend(chords)
    if not all_obs:
        raise ValueError("No eligible fibre chords")
    nodes, coeff, families, ids, weights = map(np.asarray, zip(*all_obs, strict=True))
    return Tracks(sparse_rows(nodes, coeff, len(geom.base)), families, ids, weights)


def solve(g, tracks, strength, iterations):
    """Local/global ARAP with a robust, sparse transverse derivative penalty."""
    W = g.gradient
    free = g.free
    A = W[:, free].tocsc()
    H = A.T @ A + sp.eye(len(free), format="csc") * 1.0e-8
    uv = g.base.copy()
    systems = []
    for k in range(2 if strength else 1):
        rows = tracks.family == k
        C = tracks.operator[rows]
        # Fixed Cauchy weights on the input direction suppress inconsistent tracks.
        w = strength * tracks.weight[rows] / (1.0 + ((C @ uv[:, k]) / 0.35) ** 2)
        B = C[:, free].T.multiply(w).tocsr()
        lu = splu((H + B @ C[:, free]).tocsc(), permc_spec="MMD_AT_PLUS_A")
        systems.append((lu, C, B))
    for _ in range(iterations):
        J = (W @ uv).reshape(-1, 2, 2)
        c = J[:, 0, 0] + J[:, 1, 1]
        s = J[:, 1, 0] - J[:, 0, 1]
        rotation = (
            np.stack([c, -s, s, c], axis=1) * (g.amplitude / np.hypot(c, s))[:, None]
        )
        residual = A.T @ (rotation.reshape(-1, 2) - J.reshape(-1, 2))
        shift = np.zeros_like(uv)
        for k in range(2):
            lu, C, B = systems[k if strength else 0]
            shift[free, k] = lu.solve(residual[:, k] - B @ (C @ uv[:, k]))
        # The full scaffold must keep positive area and a fixed rectangular boundary.
        u = g.delta(uv)
        v = g.delta(shift)
        for _backtrack in range(96):
            rejected = det(u + v) <= 0.01
            if not rejected.any():
                uv += shift
                break
            shift[np.unique(g.tri[rejected])] *= 0.5
            v = g.delta(shift)
        else:
            raise RuntimeError("Cannot obtain an orientation-preserving step")
    return uv


def twofold(tracks):
    """Every chord of a trace enters the same fold. Balance within family."""
    split = np.zeros(len(tracks.curve), dtype=bool)
    for axis in (0, 1):
        ids = np.unique(tracks.curve[tracks.family == axis])
        split |= np.isin(tracks.curve, ids[axis::2])
    return split


def assess(g, obs, strength, iterations):
    unweighted = solve(g, obs, 0, iterations)
    weighted = solve(g, obs, strength, iterations)
    all_rows = np.ones(len(obs.family), dtype=bool)
    receipt = {}
    for name, uv in [
        ("input", g.base),
        ("unweighted", unweighted),
        ("weighted", weighted),
    ]:
        receipt[name] = g.statistics(uv)
        receipt[name]["angles"] = obs.summary(uv, all_rows)
    receipt["preserved_peak_p95_rms"] = all(
        receipt["weighted"][k] <= receipt["unweighted"][k] + 1.0e-10
        for k in ("maximum", "p95", "rms")
    )
    receipt["direct_vertices"] = len(np.unique(obs.operator.nonzero()[1]))
    receipt["families"] = {}
    for axis, fam in enumerate(["V", "H"]):
        rows = obs.family == axis
        receipt["families"][fam] = {
            "tracks": len(np.unique(obs.curve[rows])),
            "chords": int(rows.sum()),
            "direct_vertices": len(np.unique(obs.operator[rows].nonzero()[1])),
        }
    # Compare a trace against the same geometry-only solver. The input material
    # must itself have been extracted without fibres for a pipeline holdout.
    split = twofold(obs)
    folds = []
    for test_rows in (split, ~split):
        if not test_rows.any() or test_rows.all():
            continue
        train = obs.subset(~test_rows)
        uv = solve(g, train, strength, iterations)
        folds.append(
            {
                "train_curves": np.unique(train.curve).tolist(),
                "unweighted": obs.summary(unweighted, test_rows),
                "weighted": obs.summary(uv, test_rows),
                "geometry": g.statistics(uv),
            }
        )
    receipt["holdout"] = folds
    return unweighted, weighted, receipt


def run(
    recipe, root, target, strength=1.0, iterations=16, radius_voxels=4.0, recto=None
):
    if not (
        np.isfinite(strength)
        and strength > 0
        and iterations > 0
        and np.isfinite(radius_voxels)
        and radius_voxels > 0
    ):
        raise ValueError("Invalid fit options")
    cfg = json.loads(recipe.read_text())
    pitch = float(cfg["pitch_um"])
    if not np.isfinite(pitch) or pitch <= 0:
        raise ValueError("Expected a positive, finite pitch")
    value = cfg["fibres"]
    traces = recipe.parent / (value["path"] if isinstance(value, dict) else value)
    origin = np.array(cfg["ct_grid"]["origin_xyz"])
    spacing = np.array(cfg["ct_grid"]["spacing_xyz"])
    if (
        origin.shape != (3,)
        or spacing.shape != (3,)
        or not np.isfinite(origin).all()
        or not np.isfinite(spacing).all()
        or spacing.min() <= 0
    ):
        raise ValueError("Expected finite CT origin and positive XYZ spacing")
    mask = np.load(root / "mask.npy").astype(bool)
    xyz = np.load(root / "xyz.npy")
    if mask.ndim != 2 or min(mask.shape) < 3 or xyz.shape != (*mask.shape, 3):
        raise ValueError("Incompatible mask or XYZ dimensions")
    g = Geometry(xyz, mask, pitch)
    # The recto is linked by vertex index. Use its XYZ to locate traces even
    # when a different material XYZ defines the intrinsic length objective.
    observed = g
    if recto is not None:
        if not np.array_equal(mask, np.load(recto / "mask.npy").astype(bool)):
            raise ValueError("Material and recto masks differ")
        surface = np.load(recto / "xyz.npy")
        if surface.shape != xyz.shape:
            raise ValueError("Material and recto dimensions differ")
        observed = Geometry(surface, mask, pitch)
    curves = read_curves(traces, origin, spacing)
    obs = match(observed, curves, radius_voxels * float(spacing.min()))
    unweighted, weighted, receipt = assess(g, obs, strength, iterations)
    if recto is not None:
        receipt["recto"] = {
            label: observed.statistics(uv)
            for label, uv in (
                ("input", g.base),
                ("weighted", weighted),
                ("unweighted", unweighted),
            )
        }
    receipt["settings"] = {
        "strength": strength,
        "iterations": iterations,
        "radius_voxels": radius_voxels,
        "pitch_um": pitch,
    }
    receipt["pixels"] = int(mask.sum())
    receipt["hashes"] = {}
    for file in (recipe, traces, root / "xyz.npy", root / "mask.npy"):
        with file.open("rb") as f:
            receipt["hashes"][file.name] = hashlib.file_digest(f, "sha256").hexdigest()
    if recto is not None:
        for file in (recto / "xyz.npy", recto / "mask.npy"):
            with file.open("rb") as f:
                receipt["hashes"][f"recto/{file.name}"] = hashlib.file_digest(
                    f, "sha256"
                ).hexdigest()
    record = (recto or root) / "SHEET-EXTRACT.json"
    if record.is_file():
        source = json.loads(record.read_text())
        receipt["source_used_curves"] = source["fibre_align"].get("used_curves")
        if source["pitch_um"] != pitch:
            raise ValueError("Recipe pitch differs from source grid")
    blob = json.dumps(receipt, indent=2, allow_nan=False)
    target.mkdir(exist_ok=False, parents=True)
    np.save(target / "uv.npy", weighted.reshape((*mask.shape, 2)))
    np.save(target / "baseline_uv.npy", unweighted.reshape((*mask.shape, 2)))
    (target / "metrics.json").write_text(blob + "\n")
    return receipt


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "recipe", type=Path, help="Recipe with fibre path, CT geometry and pitch"
    )
    p.add_argument("source", type=Path, help="Material XYZ and mask NPY directory")
    p.add_argument("output", type=Path, help="New directory")
    p.add_argument(
        "--recto",
        type=Path,
        help="Optional recto grid, indexed like the material grid, for matching and separate scoring",
    )
    p.add_argument("--strength", type=float, default=1.0)
    p.add_argument("--iterations", type=int, default=16)
    p.add_argument("--radius-voxels", type=float, default=4.0)
    args = p.parse_args()
    run(
        args.recipe,
        args.source,
        args.output,
        args.strength,
        args.iterations,
        args.radius_voxels,
        args.recto,
    )


if __name__ == "__main__":
    main()
