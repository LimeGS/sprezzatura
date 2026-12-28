"""Spatial holdout of physical CT samples. Use only E26 and the E27 solver pair."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

PITCH = 8.64
CACHE = "698c5b1a32434e07d31ded3a70ec3e6a"


def check(ok: bool, msg: str) -> None:
    if not ok:
        raise ValueError(msg)


def sha(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path: Path) -> dict:
    return json.loads(path.read_bytes())


def volume(cache: Path, receipt: dict) -> tuple[np.ndarray, np.ndarray]:
    lo, hi = (np.array(receipt[f"ct_{name}_zyx"]) for name in ("lo", "hi"))
    vol = np.zeros(hi - lo, "u1")
    for key, wanted in receipt["ct_sources"].items():
        buf = (cache / CACHE / (key + ".bin")).read_bytes()
        check(buf[:32].hex() == hashlib.sha256(buf[32:]).hexdigest() == wanted, key)
        raw = np.frombuffer(buf, dtype="u1", offset=32).reshape(128, 128, 128)
        origin = np.array(list(map(int, key.split("_")))) * 128
        low, high = np.maximum(lo, origin), np.minimum(hi, origin + 128)
        vol[tuple(map(slice, low - lo, high - lo))] = raw[
            tuple(map(slice, low - origin, high - origin))
        ]
    out = io.BytesIO()
    np.save(out, vol)
    check(
        hashlib.sha256(out.getbuffer()).hexdigest() == receipt["ct_sha256"], "CT volume"
    )
    return vol, lo[::-1]


def mesh(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    lines = path.read_bytes().splitlines()

    def values(prefix: bytes, cols: int) -> np.ndarray:
        data = b" ".join(s[len(prefix) :] for s in lines if s.startswith(prefix))
        return np.fromstring(data, sep=" ").reshape(-1, cols)

    p, uv = values(b"v ", 3), values(b"vt ", 2)
    idx = b" ".join(s[2:] for s in lines if s.startswith(b"f ")).replace(b"/", b" ")
    idx = np.fromstring(idx, sep=" ", dtype="i4").reshape(-1, 3, 3) - 1
    check(len(p) == len(uv) and np.isfinite(uv).all() and np.isfinite(p).all(), "OBJ")
    check(
        (idx[:, :, 0] == idx[:, :, 1]).all() and idx.min() >= 0 and idx.max() < len(p),
        "indices",
    )
    return p / PITCH, idx[:, :, 0].copy(), (uv - uv.min(0)) / PITCH


def basis(corners: np.ndarray) -> np.ndarray:
    return (corners[:, 1:] - corners[:, :1]).transpose(0, 2, 1)


def hits(
    corners: np.ndarray, q: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Count all triangles at the queries, rejecting even multiple edge hits."""
    tree = cKDTree(q)
    count = np.zeros(len(q), dtype="i4")
    index = np.full(len(q), -1, dtype="i4")
    weights = np.full((len(q), 3), np.nan)
    for start in range(0, len(corners), 32000):
        xy = corners[start : start + 32000]
        low, high = xy.min(1), xy.max(1)
        near = tree.query_ball_point(
            (low + high) / 2, (high - low).max(1) / 2 + 1e-7, p=np.inf
        )
        size = np.fromiter(map(len, near), dtype=int)
        rows = np.flatnonzero(size)
        if not len(rows):
            continue
        ti = np.repeat(rows, size[rows])
        qi = np.concatenate(near[rows])
        m = basis(xy[ti])
        uv = np.linalg.solve(m, (q[qi] - xy[ti, 0])[..., None])[..., 0]
        w = np.column_stack([1 - uv.sum(1), uv])
        ok = w.min(1) >= -1e-9
        np.add.at(count, qi[ok], 1)
        index[qi[ok]] = ti[ok] + start
        weights[qi[ok]] = w[ok]
    return count, index, weights


def components(f: np.ndarray, n: int) -> tuple[int, np.ndarray]:
    i = f.ravel()
    j = np.roll(f, -1, axis=1).ravel()
    graph = coo_matrix((np.ones(len(i)), (i, j)), shape=(n, n))
    total, c = connected_components(graph, directed=False)
    check((c[f] == c[f[:, :1]]).all(), "face components")
    return total, c[f[:, 0]]


def tiles(layout: np.ndarray) -> np.ndarray:
    """Extract full tiles only, aligned to the E26 image origin."""
    h, w = np.asarray(layout.shape) // 16
    return (
        layout[: 16 * h, : 16 * w]
        .reshape(h, 16, w, 16)
        .transpose(0, 2, 1, 3)
        .reshape(-1, 16, 16)
    )


def tangents(image: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    clean = gaussian_filter(image, sigma=(0, 1, 1), radius=(0, 3, 3))
    gy, gx = np.gradient(clean, axis=(1, 2))
    z = (gx + 1j * gy)[:, 4:-4, 4:-4].reshape(len(image), -1)
    energy = np.abs(z) ** 2
    total = energy.sum(1)
    coh = np.abs((z**2).sum(1)) / np.maximum(total, 1e-30)
    return np.stack([-z.imag, z.real], axis=-1), energy, (total > 0) & (coh >= 0.15)


def orient(direction: np.ndarray, weight: np.ndarray, jac: np.ndarray) -> np.ndarray:
    axis = np.einsum("...jk,...k->...j", jac, direction)
    z = axis[..., 0] + 1j * axis[..., 1]
    unit = z / np.where(np.abs(z) > 0, np.abs(z), 1.0)
    means = np.sum(weight * unit**2, axis=1)
    check(np.all(np.abs(means) > 0), "angular cancellation")
    return np.angle(means) / 2


def comparison(theta: np.ndarray, xy: np.ndarray) -> dict:
    rows, group = np.unique(xy // 64, axis=0, return_inverse=True)
    phasor = np.exp(4j * theta)
    c = np.abs(phasor.mean(0))
    delta = float(c[1] - c[0])
    result = {
        "tiles": len(xy),
        "blocks": len(rows),
        "C0": float(c[0]),
        "C1": float(c[1]),
        "delta": delta,
    }
    if len(rows) >= 8:
        rng = np.random.default_rng(1447)
        sums = np.zeros((len(rows), 2), dtype=complex)
        np.add.at(sums, group, phasor)
        weights = rng.multinomial(len(rows), np.ones(len(rows)) / len(rows), size=4096)
        snapshot = np.abs(weights @ sums) / (weights @ np.bincount(group))[:, None]
        result["interval"] = np.percentile(
            snapshot[:, 1] - snapshot[:, 0], [2.5, 97.5]
        ).tolist()
    return result


def run(r: Path, pair: Path, output: Path) -> None:
    field = r / "jointAB/b_0168_0008_0005/turn_-091"
    d = read(field.parent / "done.json")
    paths = (
        "sheet/mesh.obj",
        "sheet/xyz.npy",
        "sheet/normals.npy",
        "sheet/mask.npy",
        "ct0.npy",
    )
    for path in paths:
        check(sha(field / path) == d["output_sha256"]["turn_-091/" + path], path)
    source = field / "sheet"
    p, faces, uv = mesh(source / "mesh.obj")
    ncomp, comp = components(faces, len(p))
    meta = read(source / "SHEET-EXTRACT.json")
    check(
        meta["vertices"] == len(p)
        and meta["faces"] == len(faces)
        and meta["pitch_um"] == PITCH,
        "meta",
    )
    report = {
        "reference": sha(source / "mesh.obj"),
        "components": ncomp,
        "CT": d["ct_sha256"],
        "evidence": {},
    }
    image = np.load(source / "xyz.npy") / PITCH
    normal = np.load(source / "normals.npy")
    mask = np.load(source / "mask.npy").astype(bool)
    lo, hi = [
        (np.array(d["core_" + side + "_zyx"]) * 2 + [0, 480, 0])[::-1]
        for side in ("start", "stop")
    ]
    core = mask & ((image >= lo) & (image < hi)).all(2)
    report["in_core"] = int(core.sum())
    crop = read(r / "fibres/AB91/crop.json")
    a, b = crop["offset_yx"]
    check(
        crop["shape"] == [512, 512] and crop["ct_sha256"] == sha(field / "ct0.npy"),
        "crop",
    )
    region = np.s_[a : a + 512, b : b + 512]
    seen = image[region][mask[region]]
    core[region] = False
    report["outside_crop"] = int(core.sum())
    dist = cKDTree(seen).query(image[core], distance_upper_bound=16)[0]
    core[core] = dist >= 16
    report["after_guard"] = int(core.sum())
    trace_file = r / "fibres/seam-91--2/eight/fibers.json"
    report["trace"] = sha(trace_file)
    trace = read(trace_file)["fibers"][0]["spans"][0]["points"]
    positions = np.array(trace)[:, :2] + [b, a]
    counts, trace_faces, _ = hits(uv[faces], positions)
    check(
        (counts == 1).all() and len(np.unique(comp[trace_faces])) == 1,
        "trace component",
    )
    primary = int(comp[trace_faces[0]])
    report["trace_component"] = primary
    q = np.column_stack(np.nonzero(core))[:, ::-1]
    count, face, w = hits(uv[faces], q)
    good = count == 1
    report["reference_unique"] = int(good.sum())
    check(good.any(), "unique sites")
    q, face, w = q[good], face[good], w[good]
    yx = tuple(q[:, ::-1].T)
    xyz = np.einsum("ni,nij->nj", w, p[faces[face]])
    error = np.linalg.norm(xyz - image[yx], axis=1)
    report["grid_obj_p95_max_vox"] = np.percentile(error, [95, 100]).tolist()
    # E26 runs turn_metric on the native grid after rasterization.
    keep = ((xyz >= lo) & (xyz < hi)).all(1)
    tree = cKDTree(seen)
    keep &= tree.query(xyz, distance_upper_bound=16)[0] >= 16
    q, face, w, xyz = q[keep], face[keep], w[keep], xyz[keep]
    yx = tuple(q[:, ::-1].T)
    report["reference_after_obj_guard"] = len(q)
    check(
        np.max(np.abs(np.einsum("ni,nij->nj", w, uv[faces[face]]) - q)) < 1e-6,
        "physical positions",
    )
    check(
        np.max(np.abs(np.linalg.norm(normal[yx], axis=1) - 1.0)) < 1e-7, "unit normals"
    )
    report["guard_min_vox"] = float(tree.query(xyz, distance_upper_bound=17)[0].min())
    check(report["guard_min_vox"] >= 16, "3D guard")
    common = np.ones(len(q), bool)
    jac = []
    ref_inv = np.linalg.inv(basis(uv[faces[face]]))
    for arm in ("zero", "low"):
        path = pair / arm / "sheet"
        data = read(path / "SHEET-EXTRACT.json")
        check(
            data["fibre_align"]["converged"] and data["pitch_um"] == PITCH,
            arm + " solver",
        )
        pp, ff, uu = mesh(path / "mesh.obj")
        check(np.array_equal(pp, p) and np.array_equal(ff, faces), "support changed")
        far = np.einsum("ni,nij->nj", w, uu[ff[face]])
        count, mapped, mapped_w = hits(uu[ff], far)
        unique = count == 1
        check(np.all(mapped[unique] == face[unique]), "wrong face")
        ev = np.einsum("ni,nij->nj", mapped_w[unique], pp[ff[mapped[unique]]])
        err = np.linalg.norm(ev - xyz[unique], axis=1).max()
        check(err < 1e-6, "physical positions")
        common &= unique
        jac.append(basis(uu[ff[face]]) @ ref_inv)
        check(np.all(np.linalg.det(jac[-1]) > 0), "inverted jacobian")
        report[arm] = {
            "mesh": sha(path / "mesh.obj"),
            "transport_max_vox": float(err),
            "unique": int(unique.sum()),
            "missing": int((count == 0).sum()),
        }
    check(
        not report["zero"]["missing"] and not report["low"]["missing"], "missing sites"
    )
    report["common"] = int(common.sum())
    ids = np.full(mask.shape, -1, int)
    ids[yx] = np.where(common, np.arange(len(q)), -1)
    t = tiles(ids)
    t = t[t.min((1, 2)) >= 0]
    report["complete_tiles"] = len(t)
    match = (comp[face[t]] == comp[face[t[:, :1, :1]]]).all((1, 2))
    for ax in (1, 2):
        match &= (np.linalg.norm(np.diff(xyz[t], axis=ax), axis=-1) <= 3.0).all((1, 2))
    t = t[match]
    report["continuous_tiles"] = len(t)
    check(len(t) > 0, "no continuous tiles")
    tile_xy = q[t[:, 0, 0]]
    component = comp[face[t[:, 0, 0]]]
    report["tiles_by_component"] = {
        str(i): int((component == i).sum()) for i in range(ncomp)
    }
    interior = t[:, 4:-4, 4:-4].reshape(len(t), -1)
    vol, origin = volume(r / "run/cache", d)
    status = np.load(field / "ct0.npy")[yx]
    points = xyz
    ref_coords = (
        ((image[yx] * PITCH - origin * PITCH) / PITCH).astype("f4").astype("f8")
    )
    ref_ct = map_coordinates(
        vol, ref_coords[:, ::-1].T, order=1, output="d", cval=np.nan
    )
    error = float(np.abs(ref_ct - status).max())
    report["CT0_max_error"] = error
    check(error < 0.001, "CT0")
    raw = {}
    for depth in (-4, -2, 0, 2, 4):
        coords = (
            ((points * PITCH - origin * PITCH) / PITCH + depth * normal[yx])
            .astype("f4")
            .astype("f8")
        )
        intensity = map_coordinates(
            vol, coords[:, ::-1].T, order=1, output="d", cval=np.nan
        )
        check(np.isfinite(intensity).all(), "nonfinite CT")
        if depth == 0:
            report["grid_obj_CT0_p95_max"] = np.percentile(
                np.abs(intensity - status), [95, 100]
            ).tolist()
        dz, weight, valid = tangents(intensity[t])
        angles = np.column_stack(
            [orient(dz[valid], weight[valid], j[interior[valid]]) for j in jac]
        )
        baseline = orient(dz[valid], weight[valid], np.eye(2))
        raw[f"baseline_{depth}"] = baseline
        raw[f"angles_{depth}"] = angles
        raw[f"xy_{depth}"] = tile_xy[valid]
        raw[f"component_{depth}"] = component[valid]
        result = {}
        for i in np.unique(component[valid]):
            sel = component[valid] == i
            result[str(i)] = comparison(angles[sel], tile_xy[valid][sel])
        for i in np.unique(component[valid]):
            sel = component[valid] == i
            alt = comparison(
                np.column_stack([baseline[sel], angles[sel, 1]]), tile_xy[valid][sel]
            )
            result[str(i)]["plain_vs_low"] = alt
        report["evidence"][str(depth)] = result
    primary_rows = [
        report["evidence"][str(depth)].get(str(primary), {})
        for depth in (-4, -2, 0, 2, 4)
    ]
    report["positive_depths"] = sum(row.get("delta", 0) > 0 for row in primary_rows)
    report["positive_signal"] = (
        primary_rows[1].get("interval", [0])[0] > 0 and report["positive_depths"] >= 3
    )
    output.mkdir(exist_ok=False)
    np.savez_compressed(output / "angles.npz", **raw)
    (output / "holdout.json").write_text(
        json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for key in ("r2", "pair", "output"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    run(args.r2, args.pair, args.output)
