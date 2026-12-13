"""Clean mesh components and rasterize a cylindrical surface."""

import numpy as np
from scipy import fft, ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


from . import geometry_native
from .spiral_cut import centre_xy as _centre


EPS = 1e-4  # grid rows/columns lying exactly on a slab boundary are kept
UNAMBIGUOUS_SPREAD_UM = 25.0


def _filter_3d_components(vertices, faces, min_area_mm2, voxel_um, *, return_vertex_map=False):
    """Filter 3D mesh faces by connected-component area; return compacted mesh and stats."""
    if not len(vertices) or not len(faces):
        empty_stats = dict(kept_area_mm2=0.0, dropped_components=0, dropped_area_mm2=0.0)
        out = (
            np.empty((0, 3), np.float64),
            np.empty((0, 3), np.int32),
            np.empty(0, np.float64),
            np.empty(0, np.float64),
            empty_stats,
        )
        if return_vertex_map:
            return (*out, np.full(len(vertices), -1, dtype=np.int64))
        return out
    v0 = vertices[faces[:, 0]]
    areas = 0.5 * np.linalg.norm(
        np.cross(vertices[faces[:, 1]] - v0, vertices[faces[:, 2]] - v0), axis=1
    )
    non_deg = (
        (faces[:, 0] != faces[:, 1])
        & (faces[:, 1] != faces[:, 2])
        & (faces[:, 0] != faces[:, 2])
        & (areas > 0)
    )
    faces = faces[non_deg]
    areas = areas[non_deg]
    if not len(faces):
        empty_stats = dict(kept_area_mm2=0.0, dropped_components=0, dropped_area_mm2=0.0)
        out = (
            np.empty((0, 3), np.float64),
            np.empty((0, 3), np.int32),
            np.empty(0, np.float64),
            np.empty(0, np.float64),
            empty_stats,
        )
        if return_vertex_map:
            return (*out, np.full(len(vertices), -1, dtype=np.int64))
        return out
    used_v, local_f = np.unique(faces, return_inverse=True)
    local_f = local_f.reshape(-1, 3)
    n = len(used_v)
    graph = coo_matrix(
        (
            np.ones(3 * len(local_f), dtype=np.int8),
            (
                np.r_[local_f[:, 0], local_f[:, 1], local_f[:, 2]],
                np.r_[local_f[:, 1], local_f[:, 2], local_f[:, 0]],
            ),
        ),
        shape=(n, n),
    )
    _, label = connected_components(graph, directed=False)
    component_mm2 = (
        np.bincount(label[local_f[:, 0]], weights=areas, minlength=label.max() + 1)
        * voxel_um**2
        / 1e6
    )
    kept_components = component_mm2 >= min_area_mm2
    stats = dict(
        kept_area_mm2=float(component_mm2[kept_components].sum()),
        dropped_components=int((~kept_components).sum()),
        dropped_area_mm2=float(component_mm2[~kept_components].sum()),
    )
    keep = kept_components[label[local_f[:, 0]]]
    if not keep.any():
        out = (
            np.empty((0, 3), np.float64),
            np.empty((0, 3), np.int32),
            np.empty(0, np.float64),
            np.empty(0, np.float64),
            stats,
        )
        if return_vertex_map:
            return (*out, np.full(len(vertices), -1, dtype=np.int64))
        return out
    kept_orig_f = faces[keep]
    kept_areas = areas[keep]
    ranks = component_mm2[label[local_f[keep, 0]]]
    comp_used, comp_f = np.unique(kept_orig_f, return_inverse=True)
    out = (
        vertices[comp_used],
        comp_f.reshape(-1, 3).astype(np.int32),
        kept_areas,
        ranks,
        stats,
    )
    if return_vertex_map:
        vmap = np.full(len(vertices), -1, dtype=np.int64)
        vmap[comp_used] = np.arange(len(comp_used), dtype=np.int64)
        return (*out, vmap)
    return out


def _gaussian_filter1d_exact(arr, sigma, axis=-1, truncate=4.0):
    sd = float(sigma)
    if sd <= 0.0:
        return np.array(arr, dtype=np.float64, copy=True)
    lw = int(truncate * sd + 0.5)
    if lw <= 32 or lw > 5_000_000:
        return ndimage.gaussian_filter1d(arr, sd, axis=axis, mode="nearest", truncate=truncate)
    x = np.arange(-lw, lw + 1, dtype=np.float64)
    phi_x = np.exp(-0.5 / (sd * sd) * x * x)
    k = phi_x / phi_x.sum()

    a = np.moveaxis(np.asarray(arr, dtype=np.float64), axis, -1)
    n = a.shape[-1]
    if n == 1:
        return np.array(arr, dtype=np.float64, copy=True)

    k_pos = k[lw:]
    csum_rev = np.cumsum(k_pos[::-1])[::-1]
    idx = np.arange(1, n + 1)
    left_tail = np.where(idx <= lw, csum_rev[np.minimum(idx, lw)], 0.0)
    right_tail = left_tail[::-1]

    m = min(lw, n - 1)
    n_fft = fft.next_fast_len(n + m, real=True)
    k_pad = np.zeros(n_fft, dtype=np.float64)
    k_pad[: m + 1] = k[lw : lw + m + 1]
    if m > 0:
        k_pad[n_fft - m :] = k[lw - m : lw]
    k_fft = fft.rfft(k_pad)

    orig_shape = a.shape
    flat = a.reshape(-1, n)
    out = np.empty_like(flat)
    chunk_rows = 256
    for start in range(0, len(flat), chunk_rows):
        chunk = flat[start : start + chunk_rows]
        conv = fft.irfft(fft.rfft(chunk, n=n_fft, axis=-1) * k_fft, n=n_fft, axis=-1)[:, :n]
        out[start : start + chunk_rows] = (
            conv + chunk[:, :1] * left_tail + chunk[:, -1:] * right_tail
        )
    return np.moveaxis(out.reshape(orig_shape), -1, axis)


def _gaussian_filter_2d_exact(arr, sigma, truncate=4.0):
    out = _gaussian_filter1d_exact(arr, sigma[0], axis=0, truncate=truncate)
    return _gaussian_filter1d_exact(out, sigma[1], axis=1, truncate=truncate)


def _reference_hits(vertices, faces, u, w, nth, rank):
    """NumPy candidate expansion, kept as a parity oracle."""
    f0_all, f1_all, f2_all = faces[:, 0], faces[:, 1], faces[:, 2]
    u0, u1, u2 = u[f0_all], u[f1_all], u[f2_all]
    w0, w1, w2 = w[f0_all], w[f1_all], w[f2_all]
    umin = np.minimum(np.minimum(u0, u1), u2)
    umax = np.maximum(np.maximum(u0, u1), u2)
    # A turn is open at theta = 0; drop any rogue triangle straddling the branch cut.
    no_wrap = (umax - umin) <= nth / 2
    if not no_wrap.any():
        return None
    wmin = np.minimum(np.minimum(w0, w1), w2)
    wmax = np.maximum(np.maximum(w0, w1), w2)
    c0 = np.maximum(np.ceil(umin - EPS).astype(np.int64), 0)
    c1 = np.minimum(np.floor(umax + EPS).astype(np.int64), nth - 1)
    q0 = np.ceil(wmin - EPS).astype(np.int64)
    q1 = np.floor(wmax + EPS).astype(np.int64)
    nc = np.maximum(c1 - c0 + 1, 0)
    nq = np.maximum(q1 - q0 + 1, 0)
    count = nc * nq
    a1 = w1 - w2
    b1 = u2 - u1
    a2 = w2 - w0
    b2 = u0 - u2
    det = a1 * b2 + b1 * (w0 - w2)
    idx_tri = np.flatnonzero(no_wrap & (count > 0) & (np.abs(det) > 1e-12))
    if not len(idx_tri):
        return None

    c0_s = c0[idx_tri]
    nc_s = nc[idx_tri]
    q0_s = q0[idx_tri]
    cnt_s = count[idx_tri]
    a1_s, b1_s = a1[idx_tri], b1[idx_tri]
    a2_s, b2_s = a2[idx_tri], b2[idx_tri]
    det_s = det[idx_tri]
    uc_s, wc_s = u2[idx_tri], w2[idx_tri]
    f_sub = faces[idx_tri]
    r_sub = rank[idx_tri]

    tri_chunks, cc_chunks, qq_chunks, p_chunks = [], [], [], []
    block_size = 65536
    for s in range(0, len(idx_tri), block_size):
        e = min(s + block_size, len(idx_tri))
        cnt_b = cnt_s[s:e]
        total_c = int(cnt_b.sum())
        if not total_c:
            continue
        idx_dtype = np.int32 if total_c < (1 << 30) else np.int64
        loc = np.repeat(np.arange(e - s, dtype=np.int32), cnt_b)
        off = np.arange(total_c, dtype=idx_dtype) - np.repeat(
            np.cumsum(cnt_b, dtype=idx_dtype) - cnt_b.astype(idx_dtype, copy=False), cnt_b
        )
        nc_b = nc_s[s:e]
        nc_loc = nc_b[loc].astype(idx_dtype, copy=False)
        qq = q0_s[s:e][loc] + (off // nc_loc)
        cc = c0_s[s:e][loc] + (off % nc_loc)
        du = cc - uc_s[s:e][loc]
        dw = qq - wc_s[s:e][loc]
        det_loc = det_s[s:e][loc]
        l1 = (a1_s[s:e][loc] * du + b1_s[s:e][loc] * dw) / det_loc
        m1 = l1 >= -EPS
        if not m1.any():
            continue
        loc = loc[m1]
        cc = cc[m1]
        qq = qq[m1]
        du = du[m1]
        dw = dw[m1]
        det_loc = det_loc[m1]
        l1 = l1[m1]
        l2 = (a2_s[s:e][loc] * du + b2_s[s:e][loc] * dw) / det_loc
        l3 = 1 - l1 - l2
        m2 = (l2 >= -EPS) & (l3 >= -EPS)
        if not m2.any():
            continue
        loc = loc[m2]
        cc = cc[m2]
        qq = qq[m2]
        l1 = l1[m2]
        l2 = l2[m2]
        l3 = l3[m2]
        g_tri = loc.astype(np.int64) + s
        P_b = (
            l1[:, None] * vertices[f_sub[g_tri, 0]]
            + l2[:, None] * vertices[f_sub[g_tri, 1]]
            + l3[:, None] * vertices[f_sub[g_tri, 2]]
        )
        tri_chunks.append(g_tri)
        cc_chunks.append(cc.astype(np.int64, copy=False))
        qq_chunks.append(qq.astype(np.int64, copy=False))
        p_chunks.append(P_b)

    if not tri_chunks:
        return None
    if len(tri_chunks) == 1:
        tri, cc, qq, P = tri_chunks[0], cc_chunks[0], qq_chunks[0], p_chunks[0]
    else:
        tri = np.concatenate(tri_chunks)
        cc = np.concatenate(cc_chunks)
        qq = np.concatenate(qq_chunks)
        P = np.concatenate(p_chunks)

    return tri, cc, qq, P, r_sub


def rasterise(vertices, faces, areas, recipe, rows_origin, *, precomputed_ranks=None):
    """Rasterise one turn's triangles (world XYZ) onto the global theta x z grid.

    Returns None when nothing is kept, else dict(rows=[r0, r1], xyz (rows, nth, 3) world
    float64 with NaN for empty, stats). ``rows_origin`` is (origin_z, spacing_z).
    """
    engine = geometry_native.for_recipe(recipe)
    nth = recipe["nth"]
    voxel_um = recipe["geometry"]["voxel_um"]
    z_origin, dz = rows_origin
    if not len(vertices) or not len(faces):
        return None
    if precomputed_ranks is not None:
        rank = np.asarray(precomputed_ranks, dtype=np.float64)
        stats = dict(
            kept_area_mm2=float(np.asarray(areas, dtype=np.float64).sum() * voxel_um**2 / 1e6),
            dropped_components=0,
            dropped_area_mm2=0.0,
        )
    else:
        n = len(vertices)
        graph = coo_matrix(
            (
                np.ones(3 * len(faces), dtype=np.int8),
                (
                    np.r_[faces[:, 0], faces[:, 1], faces[:, 2]],
                    np.r_[faces[:, 1], faces[:, 2], faces[:, 0]],
                ),
            ),
            shape=(n, n),
        )
        _, label = connected_components(graph, directed=False)
        component_mm2 = (
            np.bincount(label[faces[:, 0]], weights=areas, minlength=label.max() + 1)
            * voxel_um**2
            / 1e6
        )
        kept_components = component_mm2 >= recipe["min_area_mm2"]
        stats = dict(
            kept_area_mm2=float(component_mm2[kept_components].sum()),
            dropped_components=int((~kept_components).sum()),
            dropped_area_mm2=float(component_mm2[~kept_components].sum()),
        )
        keep = kept_components[label[faces[:, 0]]]
        if not keep.any():
            return None
        faces = faces[keep]
        rank = component_mm2[label[faces[:, 0]]]
    cx, cy = _centre(recipe["umbilicus"], vertices[:, 2])
    theta = np.arctan2(vertices[:, 1] - cy, vertices[:, 0] - cx)
    np.mod(theta, 2 * np.pi, out=theta)
    u = theta / (2 * np.pi) * nth - 0.5  # column centres at integers
    w = (vertices[:, 2] - z_origin) / dz  # global field Z node index
    if engine is None:
        result = _reference_hits(vertices, faces, u, w, nth, rank)
        if result is None:
            return None
        tri, cc, qq, P, r_sub = result
    else:
        result = engine.hits(vertices, faces, u, w, nth, EPS)
        if result is None:
            return None
        tri, cc, qq, P = result
        r_sub = rank

    r0, r1 = int(qq.min()), int(qq.max()) + 1
    nrow = r1 - r0
    if nrow * int(nth) > np.iinfo(np.intp).max // (3 * np.dtype(np.float64).itemsize):
        raise ValueError("spiral grid exceeds addressable XYZ output")
    node = (qq - r0) * nth + cc
    order = np.argsort(node, kind="stable")
    sorted_node = node[order]
    change = np.empty(len(sorted_node), dtype=bool)
    change[0] = True
    change[1:] = sorted_node[1:] != sorted_node[:-1]
    start = np.flatnonzero(change)
    unique = sorted_node[start]
    hits = np.diff(np.append(start, len(sorted_node)))
    multi_mask = hits > 1
    n_multi = int(multi_mask.sum())

    if n_multi == 0:
        stats.update(
            nodes=int(len(unique)),
            multi_hit_nodes=0,
            multi_hit_sep_lt10um=0,
            multi_hit_sep_10_80um=0,
            multi_hit_sep_gt80um=0,
            multi_hit_share=0.0,
        )
        xyz = np.full((nrow * nth, 3), np.nan)
        xyz[unique] = P[order[start]]
        return dict(rows=[r0, r1], xyz=xyz.reshape(nrow, nth, 3), stats=stats)

    px, py = _centre(recipe["umbilicus"], P[:, 2])
    radius = np.hypot(P[:, 0] - px, P[:, 1] - py)
    # Several triangles can hit one node (shared edges or folds). Build the smooth reference
    # radius from all unambiguous nodes (single-hit or radial spread < 25 um) without wrapping
    # across the open theta = 0 cut.
    sorted_radius = radius[order]
    min_r = np.minimum.reduceat(sorted_radius, start)
    max_r = np.maximum.reduceat(sorted_radius, start)
    all_spread_um = (max_r - min_r) * voxel_um
    ref = np.zeros(nrow * nth)
    weight = np.zeros(nrow * nth)
    unambiguous = all_spread_um < UNAMBIGUOUS_SPREAD_UM
    if unambiguous.any():
        u_vals = 0.5 * (min_r[unambiguous] + max_r[unambiguous])
        u_idx = unique[unambiguous]
        ref[u_idx] = u_vals
        weight[u_idx] = 1.0
    smooth = recipe["smoothing_um"] / voxel_um
    median = float(np.median(radius))
    sigma = (smooth / dz, smooth / max(2 * np.pi * median / nth, 1e-12))
    R = _gaussian_filter_2d_exact(ref.reshape(nrow, nth), sigma).ravel()
    S = _gaussian_filter_2d_exact(weight.reshape(nrow, nth), sigma).ravel()
    good_s = S > 1e-3
    if good_s.all():
        reference = R / S
    else:
        # Angular 1-D fallback profile so folded openings far from single-hit anchors still follow
        # the spiral's monotone radial ramp rather than a single turn-wide median.
        fallback_col = np.full(nth, median)
        if unambiguous.any():
            u_cols = u_idx % nth
            col_order = np.argsort(u_cols)
            c_sorted, v_sorted = u_cols[col_order], u_vals[col_order]
            c_change = np.empty(len(c_sorted), dtype=bool)
            c_change[0] = True
            c_change[1:] = c_sorted[1:] != c_sorted[:-1]
            c_start = np.flatnonzero(c_change)
            c_uniq = c_sorted[c_start]
            if engine is not None:
                c_med = engine.medians(v_sorted, c_start)
            else:
                c_cnt = np.diff(np.append(c_start, len(c_sorted)))
                c_med = np.array(
                    [np.median(v_sorted[s : s + n_c]) for s, n_c in zip(c_start, c_cnt)], np.float64
                )
            fallback_col = np.interp(np.arange(nth, dtype=np.float64), c_uniq, c_med)
        fallback = np.broadcast_to(fallback_col[None, :], (nrow, nth)).ravel()
        reference = np.where(good_s, R / np.maximum(S, 1e-9), fallback)
    spread = all_spread_um[multi_mask]
    total = max(len(unique), 1)
    stats.update(
        nodes=int(len(unique)),
        multi_hit_nodes=n_multi,
        multi_hit_sep_lt10um=int((spread < 10).sum()),
        multi_hit_sep_10_80um=int(((spread >= 10) & (spread <= 80)).sum()),
        multi_hit_sep_gt80um=int((spread > 80).sum()),
        multi_hit_share=round(float(n_multi / total), 6),
    )
    if engine is not None:
        xyz = engine.resolve(node, order, radius, r_sub[tri], reference, P)
        return dict(rows=[r0, r1], xyz=xyz.reshape(nrow, nth, 3), stats=stats)
    xyz = np.full((nrow * nth, 3), np.nan)
    single = hits == 1
    if single.any():
        xyz[unique[single]] = P[order[start[single]]]
    two = hits == 2
    if two.any():
        s2 = start[two]
        a = order[s2]
        b = order[s2 + 1]
        ra, rb = r_sub[tri[a]], r_sub[tri[b]]
        ref2 = reference[unique[two]]
        ea = np.abs(radius[a] - ref2)
        eb = np.abs(radius[b] - ref2)
        b_wins = (eb < ea) | ((eb == ea) & (rb > ra))
        xyz[unique[two]] = P[np.where(b_wins, b, a)]
    ge3 = hits >= 3
    if ge3.any():
        m_start = start[ge3]
        m_hits = hits[ge3]
        m_off = np.arange(int(m_hits.sum())) - np.repeat(np.cumsum(m_hits) - m_hits, m_hits)
        m_idx = order[np.repeat(m_start, m_hits) + m_off]
        m_node = node[m_idx]
        m_key = np.lexsort((-r_sub[tri[m_idx]], np.abs(radius[m_idx] - reference[m_node]), m_node))
        m_first_sel = m_key[np.r_[True, m_node[m_key][1:] != m_node[m_key][:-1]]]
        m_first = m_idx[m_first_sel]
        xyz[node[m_first]] = P[m_first]
    return dict(rows=[r0, r1], xyz=xyz.reshape(nrow, nth, 3), stats=stats)
