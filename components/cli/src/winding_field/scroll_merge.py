"""Register overlapping tiles, solve relative signs and blend generations."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import hashlib
import io
import itertools
import math
import os
from pathlib import Path
import time
import uuid

import numpy as np

from .util import atomic_json, file_sha


from .scroll_files import FIELD_CHUNK, JOINS, MERGE_SCHEMA, PLAN_SCHEMA, SEAM_BINS, _json


def _tile_done(run):
    try:
        state = _json(run / "RUN.json")
    except (OSError, ValueError):
        return False
    return "field" in state.get("stages", {}) and (run / "FIELD.json").is_file()


def _check_winding_fields(root, tiles):
    """Reject an old field generation before either skipping it or blending it."""
    folder = root / "winding-surface"
    manifest = folder / "winding_tiles.json"
    proof = folder / "winding_receipt.json"
    if any(p.is_symlink() or not p.is_file() for p in (manifest, proof)):
        raise ValueError("missing winding publication")
    manifest_sha = file_sha(manifest)
    if _json(proof).get("manifest_sha256") != manifest_sha:
        raise ValueError("receipt belongs to another winding publication")
    for tile in tiles:
        run = root / "tiles" / tile["id"]
        receipt = run / "WINDING_SURFACE.json"
        if not (receipt.exists() or _tile_done(run)):
            continue
        if (
            not receipt.is_file()
            or _json(receipt).get("manifest_sha256") != manifest_sha
            or _json(run / "RUN.json").get("winding_tiles_input", {}).get("manifest_sha256")
            != manifest_sha
        ):
            raise ValueError("field tile belongs to another winding publication")


# --- merge ------------------------------------------------------------------------------


def _ramp(index, lo, hi, last, width):
    """Linear cross-fade weight over ``width`` nodes on interior tile faces only."""
    w = np.ones(index.shape, np.float64)
    if lo > 0:
        w = np.minimum(w, (index - lo + 0.5) / width)
    if hi < last:
        w = np.minimum(w, (hi - index + 0.5) / width)
    return np.clip(w, 0.0, 1.0)


def _encode(values, observed):
    """The core BlockStore payload codec: float32 delta + float64 offset + packed bits."""
    offset = np.float64(values.mean())
    delta = (values - offset).astype(np.float32)
    restored = delta.astype(np.float64) + offset
    error = float(np.max(np.abs(restored - values)))
    if not (np.isfinite(delta).all() and np.isfinite(restored).all() and math.isfinite(error)):
        raise ValueError("nonfinite merged chunk encoding")
    stream = io.BytesIO()
    np.savez_compressed(stream, delta=delta, offset=offset, observed=np.packbits(observed))
    return stream.getvalue(), error


class _Tile:
    def __init__(self, plan_root, tile, grid):
        from .artifacts import Tiles
        from .surface_sources import FieldSource

        self.tile = tile
        self.run = Path(plan_root) / "tiles" / tile["id"]
        meta = _json(self.run / "FIELD.json")
        self.geometry = meta["geometry"]
        self.prepared = _json(self.run / "PREPARED.json")
        expected = [tile["nodes_hi"][i] - tile["nodes_lo"][i] + 1 for i in range(3)]
        if list(self.geometry["shape_zyx"]) != expected:
            raise ValueError(f"tile {tile['id']} field shape differs from its plan")
        offset_um = np.asarray(self.geometry["origin_xyz"], float)[::-1] - grid["origin_zyx_um"]
        offset = offset_um / grid["spacing_um"]
        if not np.allclose(offset, tile["nodes_lo"], atol=1e-6) or not np.allclose(
            self.geometry["spacing_xyz"], grid["spacing_um"], rtol=1e-12, atol=0
        ):
            raise ValueError(f"tile {tile['id']} is not on the plan grid")
        descriptor = dict(
            kind="chunks",
            path=str(self.run / "field/CHECKPOINT.json"),
            sha256=meta["checkpoint_sha256"],
        )
        self.stored = FieldSource(
            dict(descriptor, support_policy="stored"), self.geometry, cache_bytes=64 << 20
        )
        self.observed = FieldSource(
            dict(descriptor, support_policy="observed"), self.geometry, cache_bytes=64 << 20
        )
        self.maps = Tiles(self.run / "maps", readonly=True)
        self.lo = np.asarray(tile["nodes_lo"])
        self.hi = np.asarray(tile["nodes_hi"])
        self.core_lo = np.asarray(tile["core_lo"])
        self.core_hi = np.asarray(tile["core_hi"])
        manifest = _json(self.run / "field/CHECKPOINT.json")
        self.chunk = int(manifest["chunk"])
        self.chunks = [tuple(map(int, k.split("-"))) for k in manifest["chunks"]]

    def close(self):
        self.stored.close()
        self.observed.close()
        self.maps.close()


CORRECTION_STEP = 4


def tile_correction(task):
    """Low-pass of (tile - coarse) on a CORRECTION_STEP-reduced grid.

    A tile is gauged by one prior node and relaxed for a few sweeps, so its low
    frequencies drift from the coarse field differently in every tile; neighbours then
    disagree by up to a winding in their overlap. Subtracting this smooth difference
    keeps the tile's detail below ``sigma`` and takes everything coarser from the one
    coarse solve that spans all tiles (a coarse-grid correction).
    """
    from scipy.ndimage import gaussian_filter

    from .field_prior import FieldPrior

    plan_root, tile_info, grid, coarse_dir, sigma_mm, out = task
    tile = _Tile(plan_root, tile_info, grid)
    step = CORRECTION_STEP
    try:
        if tile.chunk != FIELD_CHUNK:
            raise ValueError("--join coarse needs tiles solved with --field-chunk 64")
        prior = FieldPrior(coarse_dir, tile.geometry, tile.prepared.get("source"))
        shape = np.asarray(tile.geometry["shape_zyx"])
        reduced = (shape + step - 1) // step
        sums = np.zeros(reduced)
        counts = np.zeros(reduced)
        spacing = np.asarray(tile.geometry["spacing_xyz"], float)
        origin = np.asarray(tile.geometry["origin_xyz"], float)
        for key in tile.chunks:
            lo = np.asarray(key) * FIELD_CHUNK
            hi = np.minimum(lo + FIELD_CHUNK, shape)
            values, stored = tile.stored.read(lo.tolist(), hi.tolist())
            if not stored.any():
                continue
            index = np.stack(
                np.meshgrid(*[np.arange(a, b) for a, b in zip(lo, hi)], indexing="ij"), -1
            )
            xyz = index[..., ::-1].reshape(-1, 3) * spacing + origin
            coarse, valid = prior.sample(xyz)
            coarse = np.asarray(coarse, float).reshape(values.shape)
            good = stored & np.asarray(valid, bool).reshape(values.shape) & np.isfinite(coarse)
            cells = tuple((index[..., i] // step)[good] for i in range(3))
            np.add.at(sums, cells, (values - coarse)[good])
            np.add.at(counts, cells, 1.0)
        prior.close()
        sigma = sigma_mm * 1000.0 / float(grid["spacing_um"]) / step
        weight = gaussian_filter(counts, sigma, mode="nearest")
        low = gaussian_filter(sums, sigma, mode="nearest") / np.maximum(weight, 1e-12)
        low[weight < 1e-9] = 0.0
        path = Path(out) / f"{tile_info['id']}.npz"
        np.savez(path, low=low, step=step)
        used = counts > 0
        return tile_info["id"], dict(
            path=str(path),
            sha256=file_sha(path),
            p95_abs_correction=float(np.percentile(np.abs(low[used]), 95)) if used.any() else 0.0,
        )
    finally:
        tile.close()


def _tile_sign(tile_id):
    return float(_WORKER["corrections"].get(tile_id, {}).get("affine", {}).get("sign", 1))


def _join_map(fn, tasks, workers):
    if not tasks:
        return []
    count = max(1, int(workers or 1))
    if count <= 1 or len(tasks) <= 1:
        return [fn(task) for task in tasks]
    import concurrent.futures
    import multiprocessing as mp

    with concurrent.futures.ProcessPoolExecutor(
        max_workers=min(count, len(tasks)),
        mp_context=mp.get_context("spawn"),
    ) as pool:
        return list(pool.map(fn, tasks))


def _observed_gradient(values, seen, spacing_xyz):
    vals = np.asarray(values, dtype=np.float64)
    mask = np.asarray(seen, dtype=bool) & np.isfinite(vals)
    spacing_zyx = np.asarray(spacing_xyz, dtype=np.float64)[::-1]
    grad_zyx = np.zeros(vals.shape + (3,), dtype=np.float64)
    ok = mask.copy()
    for axis in range(3):
        n = vals.shape[axis]
        step = float(spacing_zyx[axis])
        if n < 2 or step <= 0.0:
            ok.fill(False)
            break
        d = np.zeros_like(vals)
        axis_ok = np.zeros(vals.shape, dtype=bool)
        if n >= 3:
            c_mid = tuple(slice(1, n - 1) if k == axis else slice(None) for k in range(3))
            c_lo = tuple(slice(0, n - 2) if k == axis else slice(None) for k in range(3))
            c_hi = tuple(slice(2, n) if k == axis else slice(None) for k in range(3))
            both = mask[c_mid] & mask[c_lo] & mask[c_hi]
            d[c_mid] = np.where(both, (vals[c_hi] - vals[c_lo]) / (2.0 * step), 0.0)
            axis_ok[c_mid] = both
        f_lo = tuple(slice(0, n - 1) if k == axis else slice(None) for k in range(3))
        f_hi = tuple(slice(1, n) if k == axis else slice(None) for k in range(3))
        diff_fwd = vals[f_hi] - vals[f_lo]
        fwd = mask[f_lo] & mask[f_hi] & ~axis_ok[f_lo]
        d[f_lo] = np.where(fwd, diff_fwd / step, d[f_lo])
        axis_ok[f_lo] |= fwd
        bwd = mask[f_lo] & mask[f_hi] & ~axis_ok[f_hi]
        d[f_hi] = np.where(bwd, diff_fwd / step, d[f_hi])
        axis_ok[f_hi] |= bwd
        grad_zyx[..., axis] = d
        ok &= axis_ok
    return grad_zyx[..., ::-1], ok


def pair_sign_coupling(task):
    plan_root, first, second, grid = task
    overlap_lo = np.maximum(first["nodes_lo"], second["nodes_lo"])
    overlap_hi = np.minimum(first["nodes_hi"], second["nodes_hi"])
    ext = overlap_hi - overlap_lo + 1
    if (ext < 2).any():
        return None
    ta, tb = _Tile(plan_root, first, grid), _Tile(plan_root, second, grid)
    a_off = overlap_lo - ta.lo
    b_off = overlap_lo - tb.lo
    block = 128
    cos_sum = 0.0
    dot_sum = 0.0
    count = 0
    try:
        for z0 in range(0, int(ext[0]), block):
            for y0 in range(0, int(ext[1]), block):
                for x0 in range(0, int(ext[2]), block):
                    blk_lo = np.array([z0, y0, x0], dtype=np.int64)
                    blk_hi = np.minimum(blk_lo + block, ext)
                    pad_lo = np.maximum(blk_lo - 1, 0)
                    pad_hi = np.minimum(blk_hi + 1, ext)
                    va, sa = ta.observed.read((a_off + pad_lo).tolist(), (a_off + pad_hi).tolist())
                    if not sa.any():
                        continue
                    vb, sb = tb.observed.read((b_off + pad_lo).tolist(), (b_off + pad_hi).tolist())
                    if not (sa & sb).any():
                        continue
                    ga, oka = _observed_gradient(va, sa, ta.geometry["spacing_xyz"])
                    gb, okb = _observed_gradient(vb, sb, tb.geometry["spacing_xyz"])
                    sub = tuple(
                        slice(int(blk_lo[k] - pad_lo[k]), int(blk_hi[k] - pad_lo[k]))
                        for k in range(3)
                    )
                    valid = oka[sub] & okb[sub]
                    if not valid.any():
                        continue
                    ga_v = ga[sub][valid]
                    gb_v = gb[sub][valid]
                    na = np.linalg.norm(ga_v, axis=-1)
                    nb = np.linalg.norm(gb_v, axis=-1)
                    good = (na > 1e-9) & (nb > 1e-9)
                    if not good.any():
                        continue
                    dots = np.sum(ga_v[good] * gb_v[good], axis=-1)
                    cos = np.clip(dots / (na[good] * nb[good]), -1.0, 1.0)
                    cos_sum += float(cos.sum())
                    dot_sum += float(dots.sum())
                    count += int(good.sum())
    finally:
        ta.close()
        tb.close()
    if count == 0 or abs(cos_sum) <= 1e-9:
        return None
    return first["id"], second["id"], cos_sum, count, dot_sum


def _tile_anchor_stats(task):
    from .field_prior import FieldPrior

    plan_root, tile_info, grid, coarse_dir = task
    tile = _Tile(plan_root, tile_info, grid)
    prior = FieldPrior(coarse_dir, tile.geometry, tile.prepared.get("source"))
    cos_sum = 0.0
    count = 0
    try:
        shape = np.asarray(tile.geometry["shape_zyx"], dtype=np.int64)
        spacing = np.asarray(tile.geometry["spacing_xyz"], dtype=np.float64)
        origin = np.asarray(tile.geometry["origin_xyz"], dtype=np.float64)
        for key in tile.chunks:
            lo = np.asarray(key, dtype=np.int64) * tile.chunk
            hi = np.minimum(lo + tile.chunk, shape)
            pad_lo = np.maximum(lo - 1, 0)
            pad_hi = np.minimum(hi + 1, shape)
            values, seen = tile.observed.read(pad_lo.tolist(), pad_hi.tolist())
            if not seen.any():
                continue
            grad, ok = _observed_gradient(values, seen, spacing)
            sub = tuple(slice(int(lo[k] - pad_lo[k]), int(hi[k] - pad_lo[k])) for k in range(3))
            grad = grad[sub]
            ok = ok[sub]
            zyx = np.argwhere(ok)
            if len(zyx) == 0:
                continue
            stride = max(1, len(zyx) // 2048)
            zyx_s = zyx[::stride]
            g_s = grad[zyx_s[:, 0], zyx_s[:, 1], zyx_s[:, 2]]
            na = np.linalg.norm(g_s, axis=-1)
            nz = na > 1e-9
            if not nz.any():
                continue
            zyx_s = zyx_s[nz]
            g_s = g_s[nz]
            na = na[nz]
            xyz = (zyx_s[:, ::-1] + lo[::-1]) * spacing + origin
            g_prior, defined = prior.gradient(xyz)
            g_prior = np.asarray(g_prior, dtype=np.float64)
            mask = np.asarray(defined, dtype=bool) & np.all(np.isfinite(g_prior), axis=-1)
            if not mask.any():
                continue
            nb = np.linalg.norm(g_prior[mask], axis=-1)
            good = nb > 1e-9
            if not good.any():
                continue
            dots = np.sum(g_s[mask][good] * g_prior[mask][good], axis=-1)
            cos = np.clip(dots / (na[mask][good] * nb[good]), -1.0, 1.0)
            cos_sum += float(cos.sum()) * stride
            count += int(good.sum()) * stride
    finally:
        prior.close()
        tile.close()
    return tile_info["id"], cos_sum, count


def _tile_radial_flux(task):
    plan_root, tile_info, grid = task
    tile = _Tile(plan_root, tile_info, grid)
    count = 0
    sum_pos = np.zeros(3, dtype=np.float64)
    sum_u = np.zeros(3, dtype=np.float64)
    sum_u_dot_r_xy = 0.0
    sum_u_dot_r_xyz = 0.0
    try:
        shape = np.asarray(tile.geometry["shape_zyx"], dtype=np.int64)
        spacing = np.asarray(tile.geometry["spacing_xyz"], dtype=np.float64)
        origin = np.asarray(tile.geometry["origin_xyz"], dtype=np.float64)
        grid_center = np.asarray(grid["origin_zyx_um"], dtype=np.float64)[::-1] + 0.5 * (
            np.asarray(grid["shape_zyx"], dtype=np.float64)[::-1] - 1.0
        ) * float(grid["spacing_um"])
        for key in tile.chunks:
            lo = np.asarray(key, dtype=np.int64) * tile.chunk
            hi = np.minimum(lo + tile.chunk, shape)
            pad_lo = np.maximum(lo - 1, 0)
            pad_hi = np.minimum(hi + 1, shape)
            values, seen = tile.observed.read(pad_lo.tolist(), pad_hi.tolist())
            if not seen.any():
                continue
            grad, ok = _observed_gradient(values, seen, spacing)
            sub = tuple(slice(int(lo[k] - pad_lo[k]), int(hi[k] - pad_lo[k])) for k in range(3))
            grad = grad[sub]
            ok = ok[sub]
            zyx = np.argwhere(ok)
            if len(zyx) == 0:
                continue
            g = grad[zyx[:, 0], zyx[:, 1], zyx[:, 2]]
            norm = np.linalg.norm(g, axis=-1)
            nz = norm > 1e-9
            if not nz.any():
                continue
            zyx = zyx[nz]
            u = g[nz] / norm[nz, None]
            xyz = (zyx[:, ::-1] + lo[::-1]) * spacing + origin
            rel = xyz - grid_center
            count += len(rel)
            sum_pos += rel.sum(axis=0)
            sum_u += u.sum(axis=0)
            sum_u_dot_r_xy += float(np.sum(u[:, 0] * rel[:, 0] + u[:, 1] * rel[:, 1]))
            sum_u_dot_r_xyz += float(np.sum(u * rel))
    finally:
        tile.close()
    return (
        tile_info["id"],
        count,
        sum_pos.tolist(),
        sum_u.tolist(),
        sum_u_dot_r_xy,
        sum_u_dot_r_xyz,
    )


def _solve_component_z2_signs(count, edges):
    if count <= 1:
        return [1] * count, dict(solver="trivial", frustrated=0)
    from winding_surface_observations import synchronize_tile_signs

    from . import winding_surface

    couplings: dict[tuple[int, int], float] = {}
    for u, v, w, _cnt in edges:
        a, b = (int(u), int(v)) if int(u) < int(v) else (int(v), int(u))
        if a != b and float(w) != 0.0:
            couplings[(a, b)] = couplings.get((a, b), 0.0) + float(w)
    if not couplings:
        return [1] * count, dict(solver="trivial")
    if count > 2048:
        signs = winding_surface._solve_large_component_z2(couplings, list(range(count)))
        return [1 if int(s) >= 0 else -1 for s in signs], dict(solver="sparse_spectral")
    stubs = [winding_surface._TileIdStub(str(i)) for i in range(count)]
    signs_raw, _audit = synchronize_tile_signs(
        stubs, mode="tile_sync", pairwise_couplings=couplings
    )
    return [1 if int(s) >= 0 else -1 for s in signs_raw], dict(solver="dense_spectral")


def _sync_join_signs(plan_root, tiles, grid, workers, coarse_dir):
    if not tiles:
        return {}, dict(
            enabled=True,
            tiles=0,
            pairs_tested=0,
            pairs_coupled=0,
            components=0,
            flipped_tiles=0,
            anchor_source="coarse" if coarse_dir is not None else "radial_flux",
            signs={},
        )
    index = {t["id"]: k for k, t in enumerate(tiles)}
    pair_tasks = [
        (str(plan_root), a, b, grid)
        for a, b in itertools.combinations(tiles, 2)
        if (np.asarray(a["nodes_lo"]) <= b["nodes_hi"]).all()
        and (np.asarray(b["nodes_lo"]) <= a["nodes_hi"]).all()
    ]
    raw_couplings = _join_map(pair_sign_coupling, pair_tasks, workers)
    couplings = [c for c in raw_couplings if c is not None]
    adj = [[] for _ in range(len(tiles))]
    edge_tuples = []
    for aid, bid, cos_sum, cnt, _dot_sum in couplings:
        u, v = index[aid], index[bid]
        adj[u].append(v)
        adj[v].append(u)
        edge_tuples.append((u, v, cos_sum, cnt))
    visited = [False] * len(tiles)
    components = []
    for start in range(len(tiles)):
        if visited[start]:
            continue
        comp = []
        stack = [start]
        visited[start] = True
        while stack:
            cur = stack.pop()
            comp.append(cur)
            for nxt in adj[cur]:
                if not visited[nxt]:
                    visited[nxt] = True
                    stack.append(nxt)
        comp.sort()
        components.append(comp)
    comp_id = [0] * len(tiles)
    for cid, comp in enumerate(components):
        for g in comp:
            comp_id[g] = cid
    comp_edges = [[] for _ in components]
    for u, v, w, cnt in edge_tuples:
        cid = comp_id[u]
        comp_edges[cid].append((u, v, w, cnt))
    rel_signs = [1] * len(tiles)
    solver_modes = []
    for cid, comp in enumerate(components):
        loc = {g: i for i, g in enumerate(comp)}
        local_edges = [(loc[u], loc[v], w, cnt) for u, v, w, cnt in comp_edges[cid]]
        local_signs, meta = _solve_component_z2_signs(len(comp), local_edges)
        solver_modes.append(meta["solver"])
        for g, s in zip(comp, local_signs, strict=True):
            rel_signs[g] = s

    anchor_map = {}
    if coarse_dir is not None:
        anchor_tasks = [(str(plan_root), t, grid, str(coarse_dir)) for t in tiles]
        for tid, score, cnt in _join_map(_tile_anchor_stats, anchor_tasks, workers):
            anchor_map[tid] = (score, cnt)

    flux_map = None
    center_xy = np.zeros(2, dtype=np.float64)
    center_xyz = np.zeros(3, dtype=np.float64)

    def _ensure_flux():
        nonlocal flux_map, center_xy, center_xyz
        if flux_map is not None:
            return
        flux_map = {}
        tot_cnt = 0
        tot_pos = np.zeros(3, dtype=np.float64)
        for tid, cnt, pos, u, xy, xyz in _join_map(
            _tile_radial_flux, [(str(plan_root), t, grid) for t in tiles], workers
        ):
            flux_map[tid] = (
                cnt,
                np.asarray(u, dtype=np.float64),
                float(xy),
                float(xyz),
            )
            tot_cnt += cnt
            tot_pos += np.asarray(pos, dtype=np.float64)
        if tot_cnt > 0:
            center_xyz = tot_pos / float(tot_cnt)
            center_xy = center_xyz[:2]

    if coarse_dir is None:
        _ensure_flux()

    signs = {}
    component_details = []
    for cid, comp in enumerate(components):
        comp_flip = None
        anchor_used = "canonical"
        if coarse_dir is not None:
            c_score = sum(rel_signs[g] * anchor_map[tiles[g]["id"]][0] for g in comp)
            c_cnt = sum(anchor_map[tiles[g]["id"]][1] for g in comp)
            if c_cnt > 0 and abs(c_score) > 1e-9:
                comp_flip = 1 if c_score >= 0.0 else -1
                anchor_used = "coarse"
        if comp_flip is None:
            _ensure_flux()
            flux_xy = 0.0
            flux_3d = 0.0
            comp_cnt = 0
            comp_u = np.zeros(3, dtype=np.float64)
            for g in comp:
                cnt, sum_u, dot_xy, dot_xyz = flux_map[tiles[g]["id"]]
                comp_cnt += cnt
                comp_u += rel_signs[g] * sum_u
                flux_xy += rel_signs[g] * (dot_xy - float(np.dot(center_xy, sum_u[:2])))
                flux_3d += rel_signs[g] * (dot_xyz - float(np.dot(center_xyz, sum_u)))
            radial_tol = 1e-3 * comp_cnt * float(grid["spacing_um"])
            if abs(flux_xy) > radial_tol:
                comp_flip = 1 if flux_xy >= 0.0 else -1
                anchor_used = "radial_xy"
            elif abs(flux_3d) > radial_tol:
                comp_flip = 1 if flux_3d >= 0.0 else -1
                anchor_used = "radial_3d"
            elif comp_cnt > 0 and float(np.linalg.norm(comp_u)) > 1e-6 * comp_cnt:
                axis = int(np.argmax(np.abs(comp_u)))
                comp_flip = 1 if comp_u[axis] >= 0.0 else -1
                anchor_used = "planar_axis"
            else:
                comp_flip = rel_signs[comp[0]]
                anchor_used = "canonical"
        for g in comp:
            signs[tiles[g]["id"]] = int(comp_flip * rel_signs[g])
        component_details.append(
            dict(
                size=len(comp),
                anchor=anchor_used,
                solver=solver_modes[cid],
                flipped=int(sum(1 for g in comp if signs[tiles[g]["id"]] < 0)),
            )
        )
    frustrated = sum(
        1 for u, v, w, _cnt in edge_tuples if signs[tiles[u]["id"]] * signs[tiles[v]["id"]] * w < 0
    )
    return signs, dict(
        enabled=True,
        tiles=len(tiles),
        pairs_tested=len(pair_tasks),
        pairs_coupled=len(couplings),
        components=len(components),
        frustrated_pairs=int(frustrated),
        flipped_tiles=int(sum(1 for v in signs.values() if v < 0)),
        anchor_source="coarse" if coarse_dir is not None else "radial_flux",
        component_details=component_details,
        signs=signs,
    )


JOIN_STEP = 4
JOIN_MINIMUM = 16
JOIN_TILT_WEIGHT = 0.1


def pair_moments(task):
    """Normal equations of one tile pair for the overlap join.

    On the nodes both tiles observed, their fields may differ only by what the two
    corrections explain: ``C_a - C_b = W_a - W_b`` with ``C = constant + tilt · position``.
    Nodes are taken every JOIN_STEP on the global grid; positions are measured from each
    tile's centre in half-tiles, so the four unknowns of a tile have comparable scale.
    """
    if len(task) == 4:
        plan_root, first, second, grid = task
        sign_a = 1
        sign_b = 1
    else:
        plan_root, first, second, grid, sign_a, sign_b = task
    a, b = _Tile(plan_root, first, grid), _Tile(plan_root, second, grid)
    gram, rhs, count, square = np.zeros((8, 8)), np.zeros(8), 0, 0.0
    try:
        lo, hi = np.maximum(a.lo, b.lo), np.minimum(a.hi, b.hi) + 1
        blocks = [
            range(int(lo_) // FIELD_CHUNK * FIELD_CHUNK, int(h), FIELD_CHUNK)
            for lo_, h in zip(lo, hi)
        ]
        for corner in itertools.product(*blocks) if (hi > lo).all() else ():
            first_node = np.maximum(lo, corner)
            first_node += -first_node % JOIN_STEP
            last_node = np.minimum(hi, np.asarray(corner) + FIELD_CHUNK)
            if (last_node <= first_node).any():
                continue
            pick = (slice(None, None, JOIN_STEP),) * 3
            va, seen = a.observed.read((first_node - a.lo).tolist(), (last_node - a.lo).tolist())
            va, seen = va[pick], seen[pick]
            if not seen.any():
                continue
            vb, other = b.observed.read((first_node - b.lo).tolist(), (last_node - b.lo).tolist())
            seen = seen & other[pick]
            if not seen.any():
                continue
            nodes = np.stack(
                np.meshgrid(
                    *[np.arange(f, end, JOIN_STEP) for f, end in zip(first_node, last_node)],
                    indexing="ij",
                ),
                -1,
            )[seen].astype(np.float64)
            design = np.empty((len(nodes), 8))
            for column, tile, sign in ((0, a, 1.0), (4, b, -1.0)):
                centre = (tile.lo + tile.hi) / 2
                design[:, column] = sign
                design[:, column + 1 : column + 4] = sign * (
                    (nodes - centre) / np.maximum((tile.hi - tile.lo) / 2, 1.0)
                )
            difference = (float(sign_a) * va - float(sign_b) * vb[pick])[seen]
            gram += design.T @ design
            rhs += design.T @ difference
            count += len(difference)
            square += float(difference @ difference)
    finally:
        a.close()
        b.close()
    return first["id"], second["id"], gram, rhs, count, square


def join_tiles(
    plan_root,
    tiles,
    grid,
    workers,
    tilt_weight=JOIN_TILT_WEIGHT,
    allow_sign_flip=False,
    coarse_dir=None,
):
    """One constant and one tilt per tile, from every overlap at once.

    A tile solved on its own follows the sheets inside it, but its level and a gentle
    slope are set by its single gauge node and its boundaries, so neighbours disagree on
    the nodes they share. Pulling each tile to the coarse field removes that disagreement
    and also the tile's sheet-following, because the coarse grid is wider than the sheet
    spacing. Here the tiles are corrected against each other instead: the least-squares
    corrections that make all overlaps agree, the smallest ones among those (the mean
    level and slope the tiles took from their prior stay).
    """
    from scipy.sparse import coo_matrix, diags
    from scipy.sparse.linalg import spsolve

    signs = {}
    sign_sync = None
    if allow_sign_flip:
        signs, sign_sync = _sync_join_signs(plan_root, tiles, grid, workers, coarse_dir)
    index = {t["id"]: k for k, t in enumerate(tiles)}
    jobs = [
        (
            (str(plan_root), a, b, grid, signs[a["id"]], signs[b["id"]])
            if allow_sign_flip
            else (str(plan_root), a, b, grid)
        )
        for a, b in itertools.combinations(tiles, 2)
        if (np.asarray(a["nodes_lo"]) <= b["nodes_hi"]).all()
        and (np.asarray(b["nodes_lo"]) <= a["nodes_hi"]).all()
    ]
    size = 4 * len(tiles)
    rows, cols, vals = [], [], []
    rhs = np.zeros(size)
    pairs = []
    if jobs:
        with ProcessPoolExecutor(max_workers=workers, mp_context=_spawn()) as pool:
            for a, b, gram, vector, count, square in pool.map(pair_moments, jobs):
                if count < JOIN_MINIMUM:
                    continue
                where = np.concatenate([np.arange(4) + 4 * index[a], np.arange(4) + 4 * index[b]])
                rows.append(np.repeat(where, 8))
                cols.append(np.tile(where, 8))
                vals.append(gram.ravel())
                rhs[where] += vector
                pairs.append((a, b, where, gram, vector, count, square))
    solution = np.zeros(size)
    if pairs:
        matrix = coo_matrix(
            (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), (size, size)
        ).tocsc()
        # The same constant and slope added to every tile changes no overlap, and inside a
        # narrow overlap a tilt across it is almost a constant. Tilts are therefore charged
        # (tilt_weight per shared node and half-tile unit), so a step between tiles becomes
        # constants, not ramps; the tiny ridge on constants leaves the mean level alone.
        shared = matrix.diagonal()[0::4]
        penalty = np.repeat(1e-9 * shared.max(), size)
        for axis in (1, 2, 3):
            penalty[axis::4] += tilt_weight * shared
        solution = np.asarray(spsolve(matrix + diags(penalty, format="csc"), rhs))
    before, after = [], []
    for a, b, where, gram, vector, count, square in pairs:
        p = solution[where]
        before.append(math.sqrt(square / count))
        after.append(math.sqrt(max(0.0, square - 2 * p @ vector + p @ gram @ p) / count))
    corrections = {}
    for tile in tiles:
        constant, *tilt = solution[4 * index[tile["id"]] :][:4].tolist()
        extent = np.asarray(tile["nodes_hi"]) - tile["nodes_lo"]
        affine = dict(
            constant=constant,
            tilt=tilt,
            centre=(extent / 2).tolist(),
            scale=np.maximum(extent / 2, 1.0).tolist(),
        )
        if allow_sign_flip:
            affine["sign"] = int(signs[tile["id"]])
        corrections[tile["id"]] = dict(affine=affine)
    summary = dict(
        method="overlap",
        step=JOIN_STEP,
        pairs=len(pairs),
        pairs_without_shared_nodes=len(jobs) - len(pairs),
        rms_before=dict(median=float(np.median(before)), worst=float(np.max(before)))
        if pairs
        else None,
        rms_after=dict(median=float(np.median(after)), worst=float(np.max(after)))
        if pairs
        else None,
    )
    if allow_sign_flip:
        summary = dict(summary, sign_sync=sign_sync)
    return corrections, summary


_WORKER = {}


def _spawn():
    # Fresh interpreters: forking a parent that already holds threads/SQLite can deadlock.
    import multiprocessing

    return multiprocessing.get_context("spawn")


def _worker_init(plan_root, tiles, grid, overlap, out, corrections=None):
    _WORKER.update(plan_root=plan_root, grid=grid, overlap=overlap, out=Path(out), open={})
    _WORKER["tiles"] = {t["id"]: t for t in tiles}
    _WORKER["corrections"] = corrections or {}
    _WORKER["low"] = {}


def _worker_tile(tile_id):
    opened = _WORKER["open"]
    if tile_id not in opened:
        opened[tile_id] = _Tile(_WORKER["plan_root"], _WORKER["tiles"][tile_id], _WORKER["grid"])
    return opened[tile_id]


def _correction(tile_id, local_lo, local_hi):
    """A tile's correction on local nodes: its join constant and tilt, or the trilinear
    value of its reduced low-pass against the coarse field."""
    record = _WORKER["corrections"].get(tile_id)
    if record is None:
        return 0.0
    if "affine" in record:
        affine = record["affine"]
        value = np.full([b - a for a, b in zip(local_lo, local_hi)], affine["constant"])
        for axis in range(3):
            along = (np.arange(local_lo[axis], local_hi[axis]) - affine["centre"][axis]) / affine[
                "scale"
            ][axis]
            value += (affine["tilt"][axis] * along).reshape(
                [-1 if i == axis else 1 for i in range(3)]
            )
        return value
    if tile_id not in _WORKER["low"]:
        if file_sha(record["path"]) != record["sha256"]:
            raise ValueError("tile correction changed: " + tile_id)
        with np.load(record["path"], allow_pickle=False) as data:
            _WORKER["low"][tile_id] = (data["low"], int(data["step"]))
    from scipy.ndimage import map_coordinates

    low, step = _WORKER["low"][tile_id]
    axes = [(np.arange(a, b) - (step - 1) / 2) / step for a, b in zip(local_lo, local_hi)]
    coords = np.stack(np.meshgrid(*axes, indexing="ij"), 0)
    return map_coordinates(low, coords, order=1, mode="nearest")


def _merge_chunk(task):
    key, tile_ids = task
    grid, overlap = _WORKER["grid"], _WORKER["overlap"]
    shape = np.asarray(grid["shape_zyx"])
    lo = np.asarray(key) * FIELD_CHUNK
    hi = np.minimum(lo + FIELD_CHUNK, shape)
    size = tuple((hi - lo).tolist())
    total = np.zeros(size)
    weight = np.zeros(size)
    observed = np.zeros(size, bool)
    layers = []
    owners = []
    phase, phase_weight = 0j, 0.0
    low, high = math.inf, -math.inf
    width = 2 * overlap + 1
    for tile_id in tile_ids:
        tile = _worker_tile(tile_id)
        first = np.maximum(lo, tile.lo)
        last = np.minimum(hi, tile.hi + 1)
        if (last <= first).any():
            continue
        local_lo, local_hi = first - tile.lo, last - tile.lo
        values, stored = tile.stored.read(local_lo.tolist(), local_hi.tolist())
        _, seen = tile.observed.read(local_lo.tolist(), local_hi.tolist())
        if not stored.any():
            continue
        values = _tile_sign(tile_id) * values - _correction(tile_id, local_lo, local_hi)
        axes = [np.arange(first[i], last[i]) for i in range(3)]
        w = (
            _ramp(axes[0], tile.lo[0], tile.hi[0], shape[0] - 1, width)[:, None, None]
            * _ramp(axes[1], tile.lo[1], tile.hi[1], shape[1] - 1, width)[None, :, None]
            * _ramp(axes[2], tile.lo[2], tile.hi[2], shape[2] - 1, width)[None, None, :]
        )
        w = np.where(stored, np.maximum(w, 1e-12), 0.0)
        region = tuple(slice(a - b, c - b) for a, b, c in zip(first, lo, last))
        total[region] += w * values
        weight[region] += w
        observed[region] |= seen & stored
        layer = np.full(size, np.nan)
        layer[region] = np.where(stored, values, np.nan)
        layers.append((tile_id, layer))
        # Sheet phase comes from the tile that owns these nodes (cores partition the grid).
        own_lo = np.maximum(first, tile.core_lo)
        own_hi = np.minimum(last, tile.core_hi + 1)
        if (own_hi > own_lo).all():
            from .field import map_axes

            meta = tile.prepared
            channel = (
                "surface_phase"
                if meta.get("surface_method") in ("lasagna", "winding-surface")
                else "presence"
            )
            presence = tile.maps.sample(
                (channel,), map_axes(meta, tile.geometry, own_lo - tile.lo, own_hi - tile.lo)
            )[channel]
            own = tuple(slice(a - b, c - b) for a, b, c in zip(own_lo, lo, own_hi))
            own_tile = tuple(slice(a - b, c - b) for a, b, c in zip(own_lo, first, own_hi))
            owners.append((own, presence, seen[own_tile] & stored[own_tile]))
    seams = {}
    for (a, la), (b, lb) in itertools.combinations(layers, 2):
        both = np.isfinite(la) & np.isfinite(lb)
        if both.any():
            diff = np.abs(la[both] - lb[both])
            seams[f"{a}|{b}"] = np.histogram(diff, SEAM_BINS)[0]
    if not weight.any():
        return key, None, seams, (phase, phase_weight, low, high)
    values = np.where(weight > 0, total / np.where(weight > 0, weight, 1.0), 0.0)
    for own, presence, valid in owners:
        if valid.any():
            field = values[own][valid]
            wts = presence[valid]
            phase += complex(np.sum(wts * np.exp(2j * np.pi * field)))
            phase_weight += float(wts.sum())
            low, high = min(low, float(field.min())), max(high, float(field.max()))
    raw, error = _encode(values, observed)
    label = "-".join(map(str, key))
    name = f"{label}.g{uuid.uuid4().hex}.npz"
    path = _WORKER["out"] / name
    with open(path, "xb") as handle:
        handle.write(raw)
        handle.flush()
        os.fsync(handle.fileno())
    record = dict(
        path=name,
        sha256=hashlib.sha256(raw).hexdigest(),
        bytes=len(raw),
        quantization_max=error,
    )
    return key, record, seams, (phase, phase_weight, low, high)


def _percentile(hist, q):
    total = hist.sum()
    if not total:
        return None
    index = int(np.searchsorted(np.cumsum(hist), q * total))
    edge = SEAM_BINS[min(index + 1, len(SEAM_BINS) - 1)]
    # The last bin is open-ended (>= 4 windings): report its finite lower edge, so receipts
    # stay valid JSON; over_four_windings counts those nodes.
    return float(edge if np.isfinite(edge) else SEAM_BINS[-2])


def merge(args):
    root = Path(args.plan).resolve()
    document = _json(root / "TILES.json")
    if document.get("schema") != PLAN_SCHEMA:
        raise ValueError("not a scroll tile plan")
    output = Path(args.output).resolve()
    if output.exists():
        raise ValueError("merge output must be a new directory")
    method = getattr(args, "join", "overlap")
    if method not in JOINS:
        raise ValueError("--join must be one of " + ", ".join(JOINS))
    if method == "coarse" and document.get("coarse") is None:
        raise ValueError("--join coarse requires a plan with --coarse")
    grid = document["grid"]
    tiles = [t for t in document["tiles"] if t["supported"]]
    missing = [t["id"] for t in tiles if not _tile_done(root / "tiles" / t["id"])]
    if missing and not args.allow_missing:
        raise ValueError(f"{len(missing)} tiles have no completed field, e.g. {missing[:5]}")
    tiles = [t for t in tiles if t["id"] not in missing]
    if document.get("winding_surface"):
        _check_winding_fields(root, tiles)
    geometries = {}
    tasks = {}
    for tile in tiles:
        probe = _Tile(root, tile, grid)
        try:
            geometries[tile["id"]] = probe.geometry
            for key in probe.chunks:
                node_lo = probe.lo + np.asarray(key) * probe.chunk
                node_hi = np.minimum(node_lo + probe.chunk, probe.hi + 1) - 1
                for merged in itertools.product(
                    *(
                        range(a // FIELD_CHUNK, b // FIELD_CHUNK + 1)
                        for a, b in zip(node_lo, node_hi)
                    )
                ):
                    tasks.setdefault(merged, set()).add(tile["id"])
        finally:
            probe.close()
    frames = {g["frame"] for g in geometries.values()}
    steps = {g["sheet_step"] for g in geometries.values()}
    units = {g["voxel_um"] for g in geometries.values()}
    if len(frames) != 1 or len(steps) != 1 or len(units) != 1:
        raise ValueError("tiles differ in frame, sheet step or units")
    # Every stored tile chunk also contributes to neighbours' overlaps.
    for merged in list(tasks):
        lo = np.asarray(merged) * FIELD_CHUNK
        hi = lo + FIELD_CHUNK - 1
        for tile in tiles:
            if (np.asarray(tile["nodes_lo"]) <= hi).all() and (
                np.asarray(tile["nodes_hi"]) >= lo
            ).all():
                tasks[merged].add(tile["id"])
    field_dir = output / "field"
    field_dir.mkdir(parents=True)
    # The same writer lease as the core BlockStore: readers (prepared mesh) take it shared.
    import fcntl

    lease = os.open(
        field_dir / ".writer.lock", os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600
    )
    fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
    started = time.time()
    corrections = {}
    join = None
    if method == "overlap":
        coarse_doc = document.get("coarse")
        if document.get("surface_model") == "winding-surface" and coarse_doc is not None:
            if (
                file_sha(Path(coarse_doc["path"]) / "field/CHECKPOINT.json")
                != coarse_doc["checkpoint_sha256"]
            ):
                raise ValueError("coarse field changed since the plan")
        corrections, join = join_tiles(
            root,
            tiles,
            grid,
            args.workers,
            allow_sign_flip=(document.get("surface_model") == "winding-surface"),
            coarse_dir=(coarse_doc["path"] if coarse_doc else None),
        )
    elif method == "coarse" and args.coarse_sigma_mm > 0:
        correction_dir = output / "corrections"
        correction_dir.mkdir()
        coarse = document["coarse"]
        if file_sha(Path(coarse["path"]) / "field/CHECKPOINT.json") != coarse["checkpoint_sha256"]:
            raise ValueError("coarse field changed since the plan")
        jobs = [
            (str(root), t, grid, coarse["path"], args.coarse_sigma_mm, str(correction_dir))
            for t in tiles
        ]
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=_spawn()) as pool:
            corrections = dict(pool.map(tile_correction, jobs))
    chunks = {}
    seams = {}
    phase, phase_weight, low, high = 0j, 0.0, math.inf, -math.inf
    ordered = sorted(tasks.items())
    with ProcessPoolExecutor(
        max_workers=args.workers,
        mp_context=_spawn(),
        initializer=_worker_init,
        initargs=(
            str(root),
            tiles,
            grid,
            document["overlap_nodes"],
            str(field_dir),
            corrections,
        ),
    ) as pool:
        for key, record, chunk_seams, stats in pool.map(
            _merge_chunk, [(k, sorted(v)) for k, v in ordered], chunksize=4
        ):
            if record is not None:
                chunks["-".join(map(str, key))] = record
            for pair, hist in chunk_seams.items():
                seams[pair] = seams.get(pair, 0) + hist
            phase += stats[0]
            phase_weight += stats[1]
            low, high = min(low, stats[2]), max(high, stats[3])
    frame = frames.pop()
    sheet_step = steps.pop()
    geometry = dict(
        frame=frame,
        voxel_um=units.pop(),
        origin_xyz=grid["origin_zyx_um"][::-1],
        spacing_xyz=[grid["spacing_um"]] * 3,
        shape_zyx=grid["shape_zyx"],
        sheet_step=sheet_step,
    )
    identity = dict(
        schema=MERGE_SCHEMA,
        geometry=geometry,
        plan_sha256=file_sha(root / "TILES.json"),
        tiles={
            tid: _json(root / "tiles" / tid / "FIELD.json")["checkpoint_sha256"]
            for tid in geometries
        },
        blend="linear cross-fade over 2*overlap+1 nodes on interior tile faces",
        join=dict(method="overlap", step=JOIN_STEP, tiles=corrections) if join else None,
        coarse_correction=dict(
            sigma_mm=args.coarse_sigma_mm,
            reduced_step=CORRECTION_STEP,
            coarse_checkpoint_sha256=document["coarse"]["checkpoint_sha256"],
            tiles={tid: c["sha256"] for tid, c in corrections.items()},
        )
        if corrections and not join
        else None,
    )
    manifest = dict(
        identity=identity,
        shape=grid["shape_zyx"],
        chunk=FIELD_CHUNK,
        chunks=chunks,
        progress=dict(merged_chunks=len(chunks), physical_acceptance=False),
        initialization="field-prior tiles joined on their overlaps and blended; not a global solve"
        if join
        else "weighted blend of field-prior tiles; not a global solve",
    )
    atomic_json(field_dir / "CHECKPOINT.json", manifest)
    os.close(lease)
    seam_report = {}
    for pair, hist in sorted(seams.items()):
        total = int(hist.sum())
        seam_report[pair] = dict(
            nodes=total,
            median_abs_dW=_percentile(hist, 0.5),
            p95_abs_dW=_percentile(hist, 0.95),
            over_half_winding=int(hist[SEAM_BINS[1:] > 0.5].sum()),
            over_four_windings=int(hist[-1]),
        )
    worst = max((v["p95_abs_dW"] or 0.0 for v in seam_report.values()), default=0.0)
    atomic_json(output / "SEAMS.json", dict(pairs=seam_report, worst_p95_abs_dW=worst))
    levels = []
    offset = None
    if phase_weight > 0 and math.isfinite(low) and high - low > 1e-6:
        offset = float(np.angle(phase) / (2 * np.pi) % 1)
        levels = (
            np.arange(math.ceil(low - offset + 1e-6), math.floor(high - offset - 1e-6) + 1) + offset
        ).tolist()
    atomic_json(
        output / "LEVELS.json",
        dict(
            levels=levels,
            phase_offset=offset,
            concentration=abs(phase) / max(phase_weight, 1e-12),
            raw_low=low if math.isfinite(low) else None,
            raw_high=high if math.isfinite(high) else None,
            sheet_step=sheet_step,
        ),
    )
    field_meta = dict(
        schema=MERGE_SCHEMA,
        status="FIELD_READY",
        geometry=geometry,
        checkpoint_sha256=file_sha(field_dir / "CHECKPOINT.json"),
        tiles=len(geometries),
        missing_tiles=missing,
        merged_chunks=len(chunks),
        worst_seam_p95_abs_dW=worst,
        join=join,
        coarse_correction=dict(
            sigma_mm=args.coarse_sigma_mm,
            p95_abs_correction={tid: c["p95_abs_correction"] for tid, c in corrections.items()},
        )
        if corrections and not join
        else None,
        global_converged=False,
        physical_acceptance=False,
        numerical_status="independently solved field-prior tiles, joined on their overlaps "
        "and blended; seams in SEAMS.json"
        if join
        else "blend of independently solved field-prior tiles; seams in SEAMS.json",
        seconds=time.time() - started,
    )
    atomic_json(output / "FIELD.json", field_meta)
    surface = dict(
        schema="winding-surfaces-v1",
        field=dict(
            kind="chunks",
            path=str(field_dir / "CHECKPOINT.json"),
            sha256=field_meta["checkpoint_sha256"],
            support_policy="observed",
        ),
        geometry=dict(
            geometry,
            calibration=f"raw field phi; W = phi / {sheet_step}; levels from Lasagna phase",
        ),
        levels=levels[:4096],
        execution=dict(tile=FIELD_CHUNK, level_batch=1, mesh_bytes=8 << 30),
    )
    atomic_json(output / "surface-run.json", surface)
    return dict(
        status="MERGED",
        output=str(output),
        merged_chunks=len(chunks),
        tiles=len(geometries),
        missing_tiles=len(missing),
        levels=len(levels),
        worst_seam_p95_abs_dW=worst,
    )
