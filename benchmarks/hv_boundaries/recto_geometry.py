"""E7 and common mesh checks. Never modify the native input patch."""

import numpy as np
from local_surface import sample
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree


def trace_shift(p, n, layers, lines):
    # Five consecutive samples on one trace, with two samples in each direction.
    points = lines[:, 2:]
    start = lines[:, 1].cumsum()
    idx = np.arange(2, len(lines) - 2)
    idx = idx[start[idx - 2] == start[idx + 2]]
    span = points[idx + 2] - points[idx - 2]
    step = np.linalg.norm(np.diff(points, axis=0), axis=1)
    good = (np.linalg.norm(span, axis=1) >= 3) & (
        step[idx[:, None] + [-2, -1, 0, 1]].max(1) <= 2.5
    )
    idx = idx[good]
    shifts = np.zeros((len(p), 2))
    for col, fam in enumerate((1, 0)):
        pick = idx[lines[idx, 0] == fam]
        if not len(pick):
            continue
        target = p + n * layers[:, col + 1, None]
        dist, near = cKDTree(points[pick]).query(target)
        mid = pick[near]
        residual = np.sum(
            (points[mid[:, None] + np.arange(-2, 3)] - target[:, None]) * n[:, None],
            axis=2,
        )
        ok = (dist <= 3) & (np.ptp(residual, axis=1) <= 1.5)
        shifts[ok, col] = np.median(residual[ok], axis=1).clip(-2, 2)
    return 0.2 * shifts.sum(1), (shifts != 0).any(1)


def continuity(nodes, valid, faces, layers, lines):
    p, n = nodes[valid, :3], nodes[valid, 3:6]
    delta, use = trace_shift(p, n, layers, lines)
    adj = np.full(len(nodes), -1)
    adj[valid] = np.arange(valid.sum())
    a, b = adj[faces].ravel(), adj[faces[:, [1, 2, 0]]].ravel()
    keep = (a >= 0) & (b >= 0)
    a, b = a[keep], b[keep]
    affinity = np.maximum(0, (n[a] * n[b]).sum(1)) ** 4
    mat = csr_matrix((affinity, (a, b)), shape=(len(p), len(p)))
    mat = mat + mat.T
    prior = layers[:, 0] + delta
    z = prior.copy()
    for _ in range(3):
        z = (prior + 0.08 * (mat @ z)) / (1 + 0.08 * mat.sum(1).A1)
    return layers + (z - layers[:, 0])[:, None], use


def bounds(nodes, w, origin, level):
    """CPU defaults in voxel units. Check contiguous half-voxel samples."""
    from recto_layers import UM

    pos = (nodes[:, :3] - origin) / 2
    val = sample(w, pos)
    if not np.isfinite(val).all():
        raise ValueError("seed outside W")
    # Exact gradient of the trilinear cell through the vertex.
    grad = []
    for j in range(3):
        x = pos.copy()
        x[:, j] = np.minimum(np.floor(pos[:, j]), w.shape[2 - j] - 2)
        v = sample(w, x)
        x[:, j] += 1
        grad.append((sample(w, x) - v) / (2 * UM))
    pitch = np.clip(1 / np.maximum(np.linalg.norm(grad, axis=0), 1e-12), 40, 600)
    t = np.arange(0.5, 14, 0.5)
    points = nodes[:, None, 3:6] * t[None, :, None] / 2
    # Absorb roundoff when the half-voxel step hits the exact W limit.
    eps = 1e-12
    limits = []
    for sign in (-1, 1):
        q = sample(w, pos[:, None] + sign * points)
        ok = (
            (abs(q - val[:, None]) <= 0.35 + eps)
            & (abs(q - level) <= np.maximum(0.35, abs(val - level))[:, None] + eps)
            & (t * UM <= np.minimum(120, 0.35 * pitch)[:, None] + eps)
        )
        limits.append(0.5 * sign * np.logical_and.accumulate(ok, axis=1).sum(1))
    return limits


def shape_stats(vertices, faces):
    a, b, c = vertices[faces].transpose(1, 0, 2)
    u, v = b - a, c - a
    normal = np.cross(u, v)
    return np.c_[
        normal,
        np.linalg.norm(normal, axis=1),
        np.linalg.norm(u, axis=1),
        (u * v).sum(1),
    ]


def bad_faces(ref, vertices, faces):
    """Compare normal cosine and both singular stretches to Surface Nets."""
    a, b, c = vertices[faces].transpose(1, 0, 2)
    un = b - a
    vn = c - a
    normal = np.cross(un, vn)
    area = np.linalg.norm(normal, axis=1)
    base, length, dot = ref[:, 3:].T
    x1 = np.maximum(1e-12, length)
    x2 = dot / x1
    y2 = np.maximum(1e-12, base / x1)
    gu = un / x1[:, None]
    gv = (vn - gu * x2[:, None]) / y2[:, None]
    g = (gu * gu).sum(1)
    h = (gv * gv).sum(1)
    maj2 = 0.5 * (g + h + np.hypot(g - h, 2 * (gu * gv).sum(1)))
    return (base > 1e-24) & (
        ((normal * ref[:, :3]).sum(1) < 0.35 * base * area)
        | (maj2 > 1.45**2)
        | (area * 1.45 < base * np.sqrt(maj2))
    )


def guard(nodes, faces, valid, target, w, origin, level):
    """Backtrack toward the native result. Keep unsupported nodes fixed."""
    if not np.isfinite(target).all():
        raise ValueError("invalid estimate")
    locked = nodes[:, 6:]
    proposal = locked.copy()
    proposal[valid] = nodes[valid, :3] + nodes[valid, 3:6] * target[:, None]
    change = proposal - locked
    stats = shape_stats(nodes[:, :3], faces)
    original = bad_faces(stats, locked, faces)
    scale = np.ones(len(nodes))
    scale[faces[original].ravel()] = 0
    mag = np.linalg.norm(change, axis=1)
    bad_initial = 0
    seed = sample(w, (nodes[valid, :3] - origin) / 2)
    for turn in range(256):
        v = locked + change * scale[:, None]
        bad = bad_faces(stats, v, faces) & ~original
        off = np.zeros(len(nodes), bool)
        val = sample(w, (v[valid] - origin) / 2)
        off[valid] = (
            ~np.isfinite(val)
            | (abs(val - seed) > 0.3500001)
            | (abs(val - level) > np.maximum(0.35, abs(seed - level)) + 1e-7)
        ) & (scale[valid] > 0)
        block = faces[bad]
        moves = (mag * scale)[block]
        off[block[moves >= moves.max(axis=1, keepdims=True) - 1e-12]] = True
        if not off.any():
            return v, scale[valid], int(bad_initial)
        if turn == 0:
            bad_initial = bad.sum()
        scale[off] *= 0.8
        scale[scale < 1e-4] = 0
    raise ValueError("geometry guard failed")
