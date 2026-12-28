"""Fixed-parameter local surface experiment in the voxel frame, outside production."""

import numpy as np
from scipy.ndimage import map_coordinates

# Integer offsets along the 3D normal. XYZ coordinates, ZYX arrays.
D = np.arange(-14, 15)
XY = np.mgrid[-4:5, -4:5].reshape(2, -1).T * 2
CENTER = 40
HIDDEN = (np.abs(XY) <= 2).all(1)
ANGLES = np.arange(8) * np.pi / 4
SPOKES = (
    np.stack((np.cos(ANGLES), np.sin(ANGLES)), axis=-1)[:, None, :]
    * np.array([4, 6, 8])[None, :, None]
).reshape(-1, 2)


def sample(a, pos):
    return map_coordinates(
        a,
        np.moveaxis(pos[..., ::-1], -1, 0),
        order=1,
        mode="constant",
        cval=np.nan,
        output=np.float64,
    )


def frame(n):
    axis = np.eye(3)[np.argmin(np.abs(n), axis=1)]
    u = np.cross(n, axis)
    u /= np.linalg.norm(u, axis=1)[:, None]
    return u, np.cross(n, u)


def coords(p, n, offsets):
    u, v = frame(n)
    tangent = (
        p[:, None]
        + u[:, None] * offsets[None, :, 0, None]
        + v[:, None] * offsets[None, :, 1, None]
    )
    return tangent[:, :, None, :] + D[None, None, :, None] * n[:, None, None, :]


def nearest(values):
    # Equidistant alternative interfaces are ambiguous.
    dist = np.abs(values)
    best = dist.min(-1, keepdims=True)
    chosen = (dist == best) & (dist <= 6)
    return np.where(chosen.sum(-1) == 1, np.where(chosen, values, 0).sum(-1), np.nan)


def ct_interface(ct):
    """Center of a contiguous dark run bounded by >=3 bright samples on both sides."""
    bright = ct >= 80
    dark = ct < 80
    valid = bright | dark
    idx = np.arange(len(D))
    prev = np.maximum.accumulate(np.where(bright, idx, -1), axis=-1)
    # Test only the first bright sample after a run of at least two dark ones.
    j = idx[None, :] if ct.ndim == 2 else idx
    left = prev[..., 2:-3]
    right = j[..., 3:-2]
    good = (
        (left >= 2)
        & (right - left >= 3)
        & bright[..., 3:-2]
        & bright[..., 4:-1]
        & bright[..., 5:]
    )
    for shift in (1, 2):
        good &= np.take_along_axis(bright, np.maximum(left - shift, 0), axis=-1)
    # A missing sample cannot act as a dark valley.
    bad = (~valid).cumsum(axis=-1)
    good &= bad[..., 3:-2] == np.take_along_axis(bad, left.clip(min=0), axis=-1)
    return nearest(np.where(good, (left + right) * 0.5 + D[0], np.inf))


def signed_interfaces(v, h):
    strong = (np.maximum(v, h) >= 0.25) & (np.abs(h - v) >= 0.25 * (h + v))
    f = np.where(strong, np.sign(h - v), 0)
    idx = np.arange(len(D))
    prev = np.maximum.accumulate(np.where(f != 0, idx, -1), axis=-1)
    left = prev[..., :-2]
    right = idx[1:-1]
    a = np.take_along_axis(f, left.clip(min=0), axis=-1)
    b = f[..., 1:-1]
    good = (left >= 1) & (right - left <= 7) & (a == -b) & (b != 0) & (b == f[..., 2:])
    good &= np.take_along_axis(f, (left - 1).clip(min=0), axis=-1) == a
    bad = (~np.isfinite(v + h)).cumsum(axis=-1)
    good &= bad[..., 1:-1] == np.take_along_axis(bad, left.clip(min=0), axis=-1)
    return tuple(
        nearest(np.where(good & (b == sign), (left + right) * 0.5 + D[0], np.inf))
        for sign in [1, -1]
    )


def bilateral(ct, p, n):
    """Two opposed flanks in at least two independent tangential axes."""
    traces = sample(ct, coords(p, n, SPOKES))
    gaps = ct_interface(traces).reshape(-1, 8, 3)
    full = np.isfinite(traces).all(axis=(1, 2))
    side = (np.abs(gaps) <= 3).any(-1)
    pairs = (side[:, :4] & side[:, 4:]).sum(1)
    return np.where(full, pairs, -1), side.sum(1)


def laplace():
    a = np.zeros((81, 81))
    for i in range(81):
        for j in (i + 1, i + 9):
            if j < 81 and np.abs(XY[i] - XY[j]).sum() == 2:
                a[i, i] += 1
                a[j, j] += 1
                a[i, j] = a[j, i] = -1
    return a


L = laplace()


def fit(ct, anatomy=None):
    """Minimize the screened membrane energy. Do not use central anchor samples."""
    finite = np.isfinite(ct) & ~HIDDEN
    weights = finite.astype(float)
    rhs = np.where(finite, ct, 0.0)
    if anatomy is not None:
        keep = np.isfinite(anatomy) & ~HIDDEN
        weights += 0.5 * keep
        rhs += 0.5 * np.where(keep, anatomy, 0.0)
    system = np.broadcast_to(L, (len(weights), 81, 81)).copy()
    i = np.arange(81)
    system[:, i, i] += weights + 0.01
    return np.linalg.solve(system, rhs[..., None])[..., 0]


def reconstruct(ct, q, p, n):
    points = coords(p, n, XY)
    anchors = ct_interface(sample(ct, points))
    vh, hv = signed_interfaces(*(sample(q[..., i], points) for i in (0, 1)))
    good = np.isfinite(anchors) & ~HIDDEN
    # Same domain in all arms. At least one opposed pair of CT anchors.
    eligible = (good & good[:, ::-1]).any(1)
    estimates = np.stack([fit(anchors, a)[:, CENTER] for a in (None, vh, hv)], axis=1)
    estimates[~eligible] = np.nan
    return np.c_[estimates, good.sum(1), np.sum(np.isfinite(vh) & ~HIDDEN, axis=1)]
