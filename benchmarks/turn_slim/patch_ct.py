"""Verify CT transfer from the frozen E20 sampler into separate UV charts.

Supply PREFIX (raw .pos/.rays/.tri), the E20 .ct file (31 little-endian
float32 samples per vertex), E20 shift.npy, the chart directory and a new
JSON path. The chart directory holds index.npy (UV to original vertex),
uv.npy, tri.npy in original face order, and one chart ID per face.

The sparse renderer receives the chart and face IDs as well as local UV.
It interpolates frozen vertex profiles on each face after a depth shift.
Use --ct-zarr with the staged level-zero PHerc1447 array to additionally
probe the CT directly. Use --reference E20/recheck.json to bind the test
to an audited sampler. This transfer test does not evaluate ink detection.
"""

import argparse
import hashlib
import json
import mmap
from functools import lru_cache
from pathlib import Path

import numpy as np


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def blocks(n, size=65536):
    for start in range(0, n, size):
        yield slice(start, min(n, start + size))


def edges(faces, tri, charts, budget):
    """Find interior edges split across charts or duplicated within one chart."""
    # The flat corner ID encodes the directed edge starting at that corner.
    flat = np.empty(len(faces) * 3, dtype=np.uint64)
    for s in blocks(len(faces)):
        a = faces[s].astype(np.uint64)
        b = np.roll(a, -1, axis=1)
        flat[3 * s.start : 3 * s.stop] = (
            (np.minimum(a, b) << 32) | np.maximum(a, b)
        ).ravel()
    order = np.argsort(flat)
    pairs = np.empty((0, 2), dtype=np.int64)
    keys = np.empty(0)
    n = 0
    rng = np.random.default_rng(21)
    for s in blocks(len(flat) - 1):
        j = order[s]
        k = order[s.start + 1 : s.stop + 1]
        shared = flat[j] == flat[k]
        j, k = j[shared], k[shared]
        f, g = j // 3, k // 3
        a, b = j % 3, k % 3
        if not (
            np.array_equal(faces[f, a], faces[g, (b + 1) % 3])
            and np.array_equal(faces[f, (a + 1) % 3], faces[g, b])
        ):
            raise ValueError("Expected an oriented manifold")
        split = (
            (charts[f] != charts[g])
            | (tri[f, a] != tri[g, (b + 1) % 3])
            | (tri[f, (a + 1) % 3] != tri[g, b])
        )
        hits = np.column_stack((j[split], k[split]))
        n += len(hits)
        if len(hits):
            pairs = np.vstack((pairs, hits))
            keys = np.r_[keys, rng.random(len(hits))]
            if len(pairs) > budget:
                keep = np.argpartition(keys, budget)[:budget]
                keys, pairs = keys[keep], pairs[keep]
    return pairs, n


def barycentric(q, p):
    """Invert a known positively oriented UV triangle at subpixel locations."""
    a, b, c = q.transpose(1, 0, 2)

    def cross(x, y):
        return x[:, 0] * y[:, 1] - x[:, 1] * y[:, 0]

    det = cross(b - a, c - a)
    if not (det > 0).all():
        raise ValueError("Singular or inverted UV triangle")
    r = cross(p - a, c - a) / det
    s = cross(b - a, p - a) / det
    w = np.column_stack((1 - r - s, r, s))
    if not np.isfinite(w).all() or w.min() < -1e-7:
        raise ValueError("Sample outside face")
    return w


def profile(ct, shift):
    """Sample 27 layers from -13 to 13 around each new vertex on the old ray."""
    if not np.isfinite(shift).all() or np.any(abs(shift) >= 2):
        raise ValueError("Invalid E20 depth")
    i = np.floor(shift).astype(int)[:, None]
    f = shift[:, None] - i
    j = i + np.arange(2, 29)
    rows = np.arange(len(ct))[:, None]
    return ct[rows, j] * (1 - f) + ct[rows, j + 1] * f


def trilinear(points, chunk, size=64):
    p = points.reshape(-1, 3)
    if not np.isfinite(p).all() or (p < 0).any():
        raise ValueError("Unexpected CT position")
    a = p.astype(int)
    f = p - a
    values = np.zeros(len(p))
    for x in range(2):
        for y in range(2):
            for z in range(2):
                i, j, k = (a + [x, y, z]).T
                weight = (
                    (f[:, 0] if x else 1 - f[:, 0])
                    * (f[:, 1] if y else 1 - f[:, 1])
                    * (f[:, 2] if z else 1 - f[:, 2])
                )
                code = (k // size * 256 + j // size) * 256 + i // size
                order = code.argsort()
                for h in np.split(order, np.where(np.diff(code[order]))[0] + 1):
                    c = code[h[0]]
                    data = chunk(c % 256, c // 256 % 256, c // 65536)
                    values[h] += weight[h] * data[k[h] % size, j[h] % size, i[h] % size]
    return values.reshape(points.shape[:-1])


def zarr_reader(path):
    from numcodecs import blosc

    meta = json.loads((path / ".zarray").read_text())
    if (
        any(
            meta.get(k) != v
            for k, v in {
                "zarr_format": 2,
                "dtype": "|u1",
                "shape": [24297, 8343, 8343],
                "chunks": [64, 64, 64],
                "dimension_separator": "/",
                "order": "C",
                "filters": None,
            }.items()
        )
        or meta["compressor"]["id"] != "blosc"
    ):
        raise ValueError("Expected PHerc1447 level-zero CT")

    @lru_cache(maxsize=128)
    def chunk(x, y, z):
        raw = (path / f"{z}/{y}/{x}").read_bytes()
        return np.frombuffer(blosc.decompress(raw), dtype="u1").reshape(64, 64, 64)

    return chunk


def samples(charts, pairs, budget):
    # Probe every chart at least once and add uniformly spaced face IDs.
    _, one = np.unique(charts, return_index=True)
    inside = np.unique(
        np.r_[one, np.linspace(0, len(charts) - 1, min(len(charts), budget), dtype=int)]
    )
    yield inside, np.tile([0.2, 0.3, 0.5], (len(inside), 1)), False
    if len(pairs):
        corners = pairs.ravel()
        row = np.arange(len(corners))
        for c in (0.0, 0.125):
            w = np.empty((len(corners), 3))
            w[row, corners % 3] = np.where(row % 2 == 0, 0.375, 0.625) * (1 - c)
            w[row, (corners + 1) % 3] = np.where(row % 2 == 0, 0.625, 0.375) * (1 - c)
            w[row, (corners + 2) % 3] = c
            yield corners // 3, w, c == 0


def mix(weights, values):
    return np.einsum("nf,nfd->nd", weights, values)


def audit(
    prefix, ct_file, shift_file, folder, budget=1024, ct_zarr=None, reference=None
):
    if budget < 1:
        raise ValueError("Expected a positive sampling budget")
    paths = {k: prefix.with_suffix("." + k) for k in ("pos", "tri", "rays")}
    paths.update(ct=ct_file, shift=shift_file)

    def read(raw, n, dt="<f8"):
        return np.memmap(paths[raw], dtype=dt, mode="r").reshape(-1, n)

    def array(k):
        paths["patch_" + k] = folder / (k + ".npy")
        return np.load(paths["patch_" + k], mmap_mode="r", allow_pickle=False)

    x = read("pos", 3)
    n = read("rays", 6)[:, :3]
    faces = read("tri", 3, "<i4")
    ct = read("ct", 31, "<f4")
    shift = np.load(shift_file, mmap_mode="r", allow_pickle=False)
    index, uv, tri, charts = [array(k) for k in ("index", "uv", "tri", "chart")]
    if not (
        len(x) == len(n) == len(ct)
        and shift.shape == x.shape
        and len(faces)
        and index.ndim == 1
        and uv.shape == (len(index), 2)
        and uv.dtype.kind == "f"
        and all(z.dtype.kind in "iu" for z in (tri, charts, index))
        and tri.shape == faces.shape
        and charts.shape == (len(faces),)
        and tri.min() >= 0
        and tri.max() < len(index)
        and index.min() >= 0
        and index.max() < len(x)
        and charts.min() >= 0
        and np.isfinite(uv).all()
    ):
        raise ValueError("Invalid CT or candidate layout")
    for s in blocks(len(faces)):
        if not np.array_equal(index[tri[s]], faces[s]):
            raise ValueError("Changed face correspondence")
    hashes = {k: digest(p) for k, p in paths.items()}
    hashes["signed_depth"] = hashlib.sha256(shift[:, 0].tobytes()).hexdigest()
    if reference is not None:
        receipt = json.loads(reference.read_text())
        if (
            not receipt["physical_and_embedding_checks"]
            or not receipt["signed_depth_identical"]
            or any(
                hashes[k] != receipt["sha256"][k]
                for k in ("pos", "tri", "rays", "signed_depth")
            )
        ):
            raise ValueError("Mismatched E20 sampler")
    pairs, count = edges(faces, tri, charts, budget)
    # The sparse samples never need the full input resident.
    if hasattr(mmap, "MADV_RANDOM"):
        for data_array in (ct, x, n, shift, uv, index, tri, faces):
            data_array._mmap.madvise(mmap.MADV_RANDOM)
            data_array._mmap.madvise(mmap.MADV_DONTNEED)

    errors = dict.fromkeys(
        (
            "max_profile_diff",
            "max_xyz_diff_vox",
            "max_paired_seam_diff",
            "max_weight_diff",
        ),
        0.0,
    )
    sampled = 0
    raw = []
    for ids, weights, seam in samples(charts, pairs, budget):
        sampled += len(ids)
        for s in blocks(len(ids), 4096):
            faces_i = ids[s]
            f = faces[faces_i]
            h = tri[faces_i]
            q = uv[h].astype(float)
            expected = weights[s]
            w = barycentric(q, mix(expected, q))

            def data(face):
                depth = shift[face, 0]
                xyz = x[face] + depth[:, :, None] * n[face]
                layers = profile(ct[face.ravel()], depth.ravel()).reshape(-1, 3, 27)
                return xyz, layers

            xyz, values = data(f)
            y, layers = data(index[h])
            orig, after = mix(expected, xyz), mix(w, y)
            source, target = mix(expected, values), mix(w, layers)

            def check(key, delta):
                if not np.isfinite(delta).all():
                    raise ValueError("Nonfinite transfer error")
                errors[key] = max(errors[key], float(abs(delta).max()))

            check("max_weight_diff", w - expected)
            check("max_profile_diff", target - source)
            check("max_xyz_diff_vox", np.linalg.norm(after - orig, axis=1))
            if seam:
                check("max_paired_seam_diff", target[::2] - target[1::2])
            if ct_zarr and not s.start:
                # Include edge pairs and points displaced inside each patch.
                def coords(v, normal):
                    return (
                        v[:, None]
                        + normal[:, None]
                        * np.arange(-5, 6)[None, :, None]
                        / np.linalg.norm(normal, axis=1)[:, None, None]
                    )

                raw.append(
                    np.stack(
                        [
                            coords(orig[:64], mix(expected[:64], n[f[:64]])),
                            coords(after[:64], mix(w[:64], n[index[h[:64]]])),
                        ]
                    )
                )
    result = {
        "faces": len(faces),
        "subpixel_probes": int(sampled),
        "bound_to_e20": reference is not None,
        "source_ct_sampled": ct_zarr is not None,
        "charts_tested": len(np.unique(charts)),
        "split_edges": count,
        "sampled_seam_pairs": len(pairs),
        "layers": 27,
        **errors,
    }
    passed = max(errors.values()) <= 1.0e-6
    if ct_zarr:
        chunk = zarr_reader(ct_zarr)
        points = np.concatenate(raw, axis=1)
        ref, test = trilinear(points, chunk)
        idx = np.random.default_rng(91).choice(len(x), min(128, len(x)), replace=False)
        profile_xyz = (
            x[idx, None, :] + n[idx, None, :] * np.arange(-15, 16)[None, :, None]
        )
        check_ct = trilinear(profile_xyz, chunk).astype("<f4")
        matches = np.array_equal(check_ct, ct[idx])
        diff = float(abs(ref - test).max())
        result["raw_ct"] = {
            "samples": int(ref.size),
            "max_diff": diff,
            "source_samples": int(check_ct.size),
            "source_match": matches,
        }
        passed = passed and matches and diff <= 1.0e-6
    return result | {
        "pass": bool(passed),
        "sha256": hashes,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("prefix", "ct_file", "shift_file", "folder", "report"):
        parser.add_argument(field, type=Path)
    parser.add_argument("--budget", type=int, default=1024)
    parser.add_argument("--ct-zarr", type=Path)
    parser.add_argument("--reference", type=Path)
    opts = vars(parser.parse_args())
    out = opts.pop("report")
    report = audit(**opts)
    with out.open("x") as fp:
        json.dump(report, fp, indent=2, allow_nan=False)
        fp.write("\n")
    if not report["pass"]:
        raise SystemExit(1)
