"""Audit E21 atlases of the fixed E20 recto. All lengths use CT voxels.

Each row of tri.npy indexes uv.npy in the original triangle order. Each UV
vertex has one original vertex index in index.npy. chart.npy assigns one
independent UV domain to each face. No cross-chart packing is assumed.
A chart seam is an internal source edge split by chart ID or UV vertex IDs.
Original boundary edges never count as cuts. ID changes count even when
the two UV locations coincide.

This check keeps the E20 CT surface and CT ray directions by construction.
It reuses trusted E20 physical receipts after checking input hashes. It
does not evaluate ink, anatomical recto identity or a resampled raster.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from recto_embedding import positive, sweep
from recto_preservation import digest
from recto_recheck import norms, svd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components


def physical(prefix, safe, reference):
    files = {k: Path(str(prefix) + "." + k) for k in ("pos", "rays", "tri")}
    files.update(
        vertex=safe / "vertex.json",
        centroid=safe / "centroid.json",
        shift=safe / "shift.npy",
        candidate=reference / "shift.npy",
        recheck=reference / "recheck.json",
    )
    sha = {k: digest(p) for k, p in files.items()}
    receipt = json.loads(files["recheck"].read_text())
    if (
        not receipt["physical_and_embedding_checks"]
        or not receipt["signed_depth_identical"]
        or any(sha[k] != receipt["sha256"][k] for k in sha if k != "recheck")
    ):
        raise ValueError("Invalid E20 reference")
    rays = {}
    for kind, field in (("vertex", "hashes"), ("centroid", "sha256")):
        r = json.loads(files[kind].read_text())
        if not r["pass"] or any(
            r[field][k] != sha[k] for k in ("pos", "rays", "tri", "shift")
        ):
            raise ValueError("Invalid CT audit")
        rays[kind] = (
            r["coverage"]
            if kind == "vertex"
            else {k: r[k] for k in ("paired", "lost", "original", "candidate")}
        )
        if (
            rays[kind]["lost"]
            or rays[kind]["paired"] != rays[kind]["original"]["unique"]
        ):
            raise ValueError("Source coverage loss")
    x = np.memmap(files["pos"], dtype="<f8", mode="r").reshape(-1, 3)
    n = np.memmap(files["rays"], dtype="<f8", mode="r").reshape(-1, 6)
    f = np.memmap(files["tri"], dtype="<i4", mode="r").reshape(-1, 3)
    safe_shift = np.load(files["shift"], mmap_mode="r")
    update = np.load(files["candidate"], mmap_mode="r")
    if (
        safe_shift.shape != x.shape
        or update.shape != x.shape
        or n.shape != (len(x), 6)
        or safe_shift.dtype != np.dtype("<f8")
        or update.dtype != safe_shift.dtype
    ):
        raise ValueError("Invalid E20 input shape or dtype")
    h = update[:, 0]
    sha["signed_depth"] = hashlib.sha256(h.tobytes()).hexdigest()
    if (
        sha["signed_depth"] != receipt["sha256"]["signed_depth"]
        or h.tobytes() != safe_shift[:, 0].tobytes()
    ):
        raise ValueError("Signed CT depth mismatch")
    good = np.isfinite(n[:, 3])
    a = n[good, 3]
    error = abs(a - h[good])
    proxy = json.loads(files["vertex"].read_text())["half_height"]["vertex"]
    worse = int((error > abs(a) + 1e-9).sum())
    if (
        not len(error)
        or len(error) != proxy["n"]
        or worse
        or proxy["worse"]
        or abs(float(error.mean()) - proxy["candidate"]["mae_vox"]) > 1e-9
    ):
        raise ValueError("Invalid half-height evidence")
    xyz = x + n[:, :3] * h[:, None]
    sha["xyz_raw_f64le"] = hashlib.sha256(xyz.astype("<f8", copy=False)).hexdigest()
    return (
        xyz,
        f,
        {
            "sha256": sha,
            "coverage": rays,
            "half_height": proxy,
            "signed_depth_identical": True,
        },
    )


def distribution(error, area):
    if (
        not np.isfinite(error).all()
        or not np.isfinite(area).all()
        or not (area > 0).all()
    ):
        raise ValueError("Invalid SVD error or area")
    q = np.array([0.5, 0.95, 0.99])
    lim = np.array([0.03, 0.1, 0.2])
    keys = ("median", "p95", "p99")
    order = np.argsort(error)
    cumulative = np.cumsum(area[order])
    p = error[order[np.searchsorted(cumulative, q * cumulative[-1])]]
    f = np.quantile(error, q)
    return {
        "face": dict(zip(keys, f)),
        "area": dict(zip(keys, p)),
        "limits": dict(zip(keys, lim)),
        "maximum": float(error.max()),
        "within_one_percent": bool(error.max() <= 0.01),
        "faces_over_one_percent": int((error > 0.01).sum()),
        "faces_over_unit_error": int((error > 1).sum()),
        "area_over_unit_error": float(area[error > 1].sum() / area.sum()),
        "area_above_limits_vox2": [float(area[error > x].sum()) for x in lim],
        "faces_above_limits": [int((error > x).sum()) for x in lim],
        "area_fraction_above_limits": [
            float(area[error > x].sum() / area.sum()) for x in lim
        ],
        "face_pass": bool((f <= lim).all()),
        "area_pass": bool((p <= lim).all()),
        "pass": bool((f <= lim).all() and (p <= lim).all()),
    }


def components(left, right, count, labels=False):
    adj = csr_matrix(
        (np.ones(len(left), np.uint8), (left, right)), shape=(count, count)
    )
    return connected_components(adj, directed=False, return_labels=labels)


def next_corner(i):
    return i + 1 - 3 * (i % 3 == 2).astype(i.dtype)


def edge_pairs(faces):
    # Each key packs an ordered pair of original vertex IDs. Keep the
    # original corner offsets so the two UV half-edges can be compared.
    keys = np.empty(3 * len(faces), dtype=np.uint64)
    for d in range(3):
        a, b = faces[:, d], faces[:, (d + 1) % 3]
        keys[d::3] = (np.minimum(a, b).astype(np.uint64) << 32) | np.maximum(
            a, b
        ).astype(np.uint64)
    order = np.argsort(keys).astype(np.int32)
    keys = keys[order]
    paired = keys[1:] == keys[:-1]
    if (paired[1:] & paired[:-1]).any():
        raise ValueError("Non-manifold source edge")
    boundary = order[~(np.r_[paired, False] | np.r_[False, paired])]
    return order[:-1][paired], order[1:][paired], boundary


def topology(xyz, faces, tri, chart):
    a, b, boundary = edge_pairs(faces)
    old = faces.ravel()
    new = tri.ravel()
    split = np.empty(len(a), bool)
    total = 0.0
    for start in range(0, len(a), 65536):
        s = slice(start, start + 65536)
        i, j = a[s], b[s]
        u, v = next_corner(i), next_corner(j)
        if not np.array_equal(old[i], old[v]) or not np.array_equal(old[j], old[u]):
            raise ValueError("Inconsistent source orientation")
        split[s] = (
            (chart[i // 3] != chart[j // 3]) | (new[i] != new[v]) | (new[j] != new[u])
        )
        total += float(norms(xyz[old[i]] - xyz[old[j]]).sum())
    outer = len(boundary)
    side = np.concatenate([boundary, a[split], b[split]])
    p, q = old[a[split]], old[b[split]]
    length = float(norms(xyz[p] - xyz[q]).sum())
    if len(p):
        vertices, inv = np.unique(np.stack((p, q)), return_inverse=True)
        u, v = inv.reshape(2, -1)
        n, labels = components(u, v, len(vertices), True)
        degree = np.bincount(inv.ravel())
        odd = np.bincount(labels[degree % 2 == 1], minlength=n)
        # Minimum edge-disjoint trails of this seam graph, allowing a
        # trail to revisit junctions. This is conditional on these edges.
        trails = int(np.maximum(1, odd // 2).sum())
    else:
        n = trails = 0
    a //= 3
    b //= 3
    before = components(a, b, len(faces))
    after = components(a[~split], b[~split], len(faces)) if len(p) else before
    return side, {
        "edges": len(p),
        "length_vox": length,
        "internal_length_vox": total,
        "length_fraction": length / total if total else 0.0,
        "source_boundary_edges": outer,
        "source_components": int(before),
        "atlas_components": int(after),
        "extra_pieces": int(after - before),
        "seam_components": int(n),
        "minimum_trails_on_these_edges": trails,
    }


def domains(uv, tri, chart, side):
    # All uncut edges have opposite UV half-edges. Internal cancellation
    # leaves just the directed boundary in each independent chart.
    labels = chart[side // 3]
    order = np.argsort(labels)
    ids, starts = np.unique(labels[order], return_index=True)
    if not np.array_equal(ids, np.unique(chart)):
        raise ValueError("Missing chart boundary")
    t = tri.ravel()
    edges = np.column_stack([t[side], t[next_corner(side)]])[order]
    slabs = 0
    for label, group in zip(ids, np.split(edges, starts[1:]), strict=True):
        try:
            slabs += sweep(uv, group)
        except ValueError as err:
            raise ValueError(f"Domain {label} failed the UV sweep ({err})") from err
    return {
        "domains": len(ids),
        "boundary_edges": len(edges),
        "slabs": slabs,
        "positive_area_overlap": False,
    }


def charts(xyz, faces, index, uv, tri, chart, pitch_um=8.64, allow_disconnected=False):
    if (
        xyz.ndim != 2
        or xyz.shape[1] != 3
        or not np.isfinite(xyz).all()
        or not np.isfinite(pitch_um)
        or pitch_um <= 0
    ):
        raise ValueError("Invalid CT positions or pitch")
    if (
        faces.ndim != 2
        or faces.shape[1] != 3
        or not len(faces)
        or 3 * len(faces) >= 2**31
        or len(xyz) >= 2**31
    ):
        raise ValueError("Invalid face count or shape")
    if any(a.dtype.kind not in "iu" or a.min() < 0 for a in (faces, tri, chart, index)):
        raise ValueError("Expected nonnegative integer labels and indices")
    if (
        index.ndim != 1
        or uv.shape != (len(index), 2)
        or uv.dtype != np.dtype("<f8")
        or index.max() >= len(xyz)
        or tri.shape != faces.shape
        or chart.shape != (len(faces),)
        or tri.max() >= len(index)
        or not np.isfinite(uv).all()
    ):
        raise ValueError("Invalid atlas arrays")
    used = np.zeros(len(index), bool)
    for i in range(0, len(faces), 65536):
        s = slice(i, i + 65536)
        used[tri[s]] = True
        if not np.array_equal(index[tri[s]], faces[s]):
            raise ValueError("Missing or reordered source face")
    if not used.all():
        raise ValueError("Unused chart vertices")
    side, seams = topology(xyz, faces, tri, chart)
    seams["length_mm"] = seams["length_vox"] * pitch_um / 1000
    labels = len(np.unique(chart))
    if not allow_disconnected and seams["atlas_components"] != labels:
        raise ValueError("Disconnected chart label")
    exact = positive(uv, tri)
    embedding = domains(uv, tri, chart, side)
    embedding.update(positive_faces=len(faces), exact_orientation_fallbacks=exact)
    error, area = np.empty((2, len(faces)))
    for i in range(0, len(faces), 32768):
        s = slice(i, i + 32768)
        sig, normal = svd(xyz[faces[s]], uv[tri[s]])
        if not np.isfinite(sig).all() or not (sig > 0).all():
            raise ValueError("Invalid triangle differential")
        error[s] = abs(sig - 1).max(1)
        area[s] = norms(normal) * 0.5
    metric = distribution(error, area)
    return {
        "faces": len(faces),
        "source_vertices": len(xyz),
        "uv_vertices": len(uv),
        "charts": labels,
        "area_mm2": float(area.sum()) * (pitch_um / 1000) ** 2,
        "coverage_fraction": 1.0,
        "seams": seams,
        "embedding": embedding,
        "distortion": metric,
        "pass": metric["pass"],
    }


def audit(prefix, safe, reference, atlas, pitch_um=8.64, allow_disconnected=False):
    xyz, faces, physical_audit = physical(prefix, safe, reference)
    paths = {k: atlas / (k + ".npy") for k in ("index", "uv", "tri", "chart")}
    arrays = {
        k: np.load(p, mmap_mode="r", allow_pickle=False) for k, p in paths.items()
    }
    event = charts(
        xyz, faces, **arrays, pitch_um=pitch_um, allow_disconnected=allow_disconnected
    )
    return event | {
        "physical": physical_audit,
        "sha256": {k: digest(p) for k, p in paths.items()},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("prefix", "safe", "reference", "atlas", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--pitch-um", type=float, default=8.64)
    parser.add_argument("--allow-disconnected", action="store_true")
    parser.add_argument("--require-pass", action="store_true")
    parser.add_argument("--require-one-percent", action="store_true")
    p = parser.parse_args()
    result = audit(
        p.prefix, p.safe, p.reference, p.atlas, p.pitch_um, p.allow_disconnected
    )
    with p.output.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
    if (p.require_pass and not result["pass"]) or (
        p.require_one_percent and not result["distortion"]["within_one_percent"]
    ):
        raise SystemExit(1)
