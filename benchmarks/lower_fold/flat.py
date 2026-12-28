"""Lower fold UV benchmark. All coordinates are in CT voxels or equal-pitch pixels."""

from pathlib import Path

import numpy as np
from scipy import sparse as sp
from scipy.fft import fft2
from scipy.ndimage import gaussian_filter
from scipy.sparse.linalg import factorized

Y0 = 21120
P = 128
S = 64


def source(base, n):
    path = Path(base) / ("all" + str(n))
    xyz, mask, gray = [
        np.load(path / (k + ".npy"), mmap_mode="r") for k in ("pts", "mask", "gray")
    ]
    return xyz.transpose(1, 2, 0)[Y0:], mask[Y0:], gray[Y0:]


def spectrum(g):
    """Fourth angular moment on a tapered annulus, period 7..40 source pixels."""
    w = np.hanning(g.shape[0])
    v = fft2((g - g.mean()) * w[:, None] * w[None, :])
    t = np.fft.fftfreq(g.shape[0])
    z = t[None, :] + 1j * t[:, None]
    u = (abs(z) > 1 / 40) & (abs(z) < 1 / 7)
    mass = abs(v[u]) ** 1.5
    return (mass @ (z[u] / abs(z[u])) ** 4) / max(1e-20, mass.sum())


def fourth(g):
    gy, gx = np.gradient(gaussian_filter(g, 1.65))
    mag = np.hypot(gx, gy)
    return np.sum((gx + 1j * gy) ** 4 / (mag + 1e-4) ** 3) / max(1e-6, mag.sum())


def angles(gray, mask):
    h, w = mask.shape
    training = np.zeros(((h + S - 1) // S, (w + S - 1) // S), complex)
    test = []
    for i in range(h // P):
        for j in range(w // P):
            s = np.s_[i * P : (i + 1) * P, j * P : (j + 1) * P]
            if np.mean(mask[s] > 0) < 0.995:
                continue
            g = np.array(gray[s], dtype="f4")
            if (i + j) % 2:
                z = spectrum(g)
                if abs(z) >= 0.09:
                    test.append(
                        (j * P + P // 2, i * P + P // 2, np.angle(z) / 4, abs(z))
                    )
            else:
                z = fourth(g)
                if abs(z) >= 0.05:
                    training[2 * i : 2 * i + 2, 2 * j : 2 * j + 2] = z
    return training, np.asarray(test)


def metric(xyz, mask):
    """Robust cell target from local 3D edge vectors, independent of the CT frame fit."""
    h, w = mask.shape
    H, W = (h + S - 1) // S, (w + S - 1) // S
    gram = np.zeros((H, W, 3))
    support = np.zeros((H, W))
    for i in range(H):
        y, x = np.mgrid[i * S : i * S + S : 4, 0 : W * S : 4]
        valid = (y < h - 1) & (x < w - 1)
        y = np.minimum(y, h - 2)
        x = np.minimum(x, w - 2)
        valid &= (
            mask[y, x] & mask[y, x + 1] & mask[y + 1, x] & mask[y + 1, x + 1]
        ) != 0
        a, b, c, d = (
            xyz[y + r, x + k].astype(float) for r, k in [(0, 0), (0, 1), (1, 0), (1, 1)]
        )
        # The two face Jacobians share a diagonal.
        u = np.stack((b - a, c - d), axis=2)
        v = np.stack((c - a, b - d), axis=2)
        products = np.stack(
            [(u * u).sum(-1), (v * v).sum(-1), (u * v).sum(-1)], axis=-1
        )
        products[~valid] = [1, 1, 0]
        products = products.reshape(S // 4, W, S // 4, 2, 3).transpose(1, 0, 2, 3, 4)
        gram[i] = np.median(products.reshape(W, -1, 3), axis=1)
        support[i] = valid.reshape(S // 4, W, S // 4).mean(axis=(0, 2))
    G = gram[..., [0, 2, 2, 1]].reshape(H, W, 2, 2)
    values, basis = np.linalg.eigh(G)
    U = (basis * np.sqrt(values.clip(0.55**2, 1.6**2))[..., None, :]) @ basis.swapaxes(
        -1, -2
    )
    return U, support


def prepare(base, n, output):
    xyz, mask, g = source(base, n)
    z, test = angles(g, mask)
    U, ok = metric(xyz, mask)
    np.savez(output, U=U, ok=ok, z=z, test=test)
    print(
        n,
        "reference windows",
        np.count_nonzero(z) // 4,
        "validation windows",
        len(test),
        flush=True,
    )


def torsion(angle):
    """Residual orientation about global circular mean; the period is pi/2."""
    if not np.size(angle):
        raise ValueError("No observations")
    phase = np.exp(4j * angle)
    residual = np.angle(phase * np.conj(phase.mean()), deg=True) / 4
    return float(np.sqrt(np.mean(residual**2))), float(np.percentile(abs(residual), 95))


def matrix(a):
    c, s = np.cos(a), np.sin(a)
    return np.stack([c, -s, s, c], axis=-1).reshape(np.shape(a) + (2, 2))


def frame_transform(z, J):
    # The polar rotation transports the orthogonal frame without its shear.
    polar = np.arctan2(J[..., 1, 0] - J[..., 0, 1], J[..., 0, 0] + J[..., 1, 1])
    return z * np.exp(4j * polar)


def grad(d):
    dx, dy = np.diff(d, axis=1), np.diff(d, axis=0)
    return np.stack([0.5 * (dx[1:] + dx[:-1]), 0.5 * (dy[:, 1:] + dy[:, :-1])], axis=-1)


def fit(metric, z, ok, weight=0.4, amount=0.9):
    """Fit a compatible gradient to local metric and orient it using a CT cross field."""
    H, W = ok.shape
    m = 1 + W
    starts = np.arange((H + 1) * m).reshape(H + 1, m)[:-1, :-1].ravel()
    cols = (starts[:, None] + [0, 1, m, m + 1]).ravel()
    rows = np.repeat(np.arange(len(starts)), 4)

    def op(coeff):
        return sp.csr_matrix(
            (np.tile(coeff, len(starts)), (rows, cols)),
            shape=(len(starts), (H + 1) * m),
        )

    dx = op([-0.5, 0.5, -0.5, 0.5])
    dy = op([-0.5, -0.5, 0.5, 0.5])
    twist = op([1.0, -1.0, -1.0, 1.0])
    w = sp.diags(0.08 + 0.92 * ok.ravel())
    X = dx.T @ w
    Y = dy.T @ w
    system = X @ dx + Y @ dy + 0.22 * twist.T @ twist + sp.eye(m * (H + 1)) * 1e-6
    solve = factorized(system.tocsc())
    frame = gaussian_filter(z.real, 1.85) + 1j * gaussian_filter(z.imag, 1.85)
    confidence = np.minimum(abs(frame) / 0.055, 1)
    guide = -0.25 * np.angle(frame)
    U = np.eye(2) + amount * (metric - np.eye(2))
    a = np.zeros_like(ok)
    for _ in range(11):
        R = matrix(a)
        target = R @ U - np.eye(2)
        d = solve(
            X @ target[..., 0].reshape(-1, 2) + Y @ target[..., 1].reshape(-1, 2)
        ).reshape(H + 1, m, 2)
        J = grad(d) + np.eye(2)
        A = J @ U
        a = np.arctan2(A[..., 1, 0] - A[..., 0, 1], A[..., 0, 0] + A[..., 1, 1])
        a += weight * confidence * np.angle(np.exp(4j * (guide - a))) / 4
    # Sufficient global injectivity bound. The spectral norm is convex.
    # Bilinear cells attain their Jacobian norm bound at a corner.
    dx, dy = np.diff(d, axis=1), np.diff(d, axis=0)
    L = max(
        np.linalg.norm(
            np.stack((dx[r : H + r], dy[:, c : W + c]), axis=-1), ord=2, axis=(-2, -1)
        ).max()
        for r in (0, 1)
        for c in (0, 1)
    )
    return d * min(1, 0.84 / max(L, 1e-9))


def seams(z, strain, ok):
    """A transverse low-confidence path, then one branch separating the lower lobes."""
    H, W = z.shape
    # Search in the middle of the crop. A path bends by at most one cell per column.
    lo, hi = round(0.28 * H), round(0.73 * H)
    sm = gaussian_filter(z.real, 2) + 1j * gaussian_filter(z.imag, 2)
    cost = (
        0.55 * np.minimum(1, abs(sm) / 0.07)
        - np.minimum(1, gaussian_filter(strain, 1.1) / 0.28)
    ) * ok
    cost += 0.12 * ((np.arange(H)[:, None] / H - 0.5) / 0.23) ** 2
    val = cost[lo:hi, :].copy()
    back = np.zeros_like(val, dtype=int)
    for x in range(1, W):
        s = np.pad(val[:, x - 1], 1, constant_values=np.inf)
        costs = np.stack([s[:-2] + 0.12, s[1:-1], s[2:] + 0.12])
        val[:, x] += costs.min(0)
        back[:, x] = costs.argmin(0) - 1
    y = int(val[:, -1].argmin())
    path = []
    for x in range(W - 1, -1, -1):
        path.append(y + lo)
        y += int(back[y, x])
    path = np.array(path[::-1])
    yy, xx = np.indices((H, W))
    lower = yy >= path
    s = np.cumsum(np.where(lower, z, 0).sum(0))
    split = np.arange(int(W * 0.33), int(W * 0.69))
    loss = abs(s[-1]) - abs(s[split - 1]) - abs(s[-1] - s[split - 1])
    edge = np.where(lower, ok, 0).sum(0)
    k = int(split[np.argmin(loss + 0.025 * edge[split])])
    ids = np.where(lower, 1 + (xx >= k), 0).astype("u1")
    return ids, {"rows": path.tolist(), "split": k}


def classify(U, ok, z, d, mode):
    strain = np.linalg.norm(U - np.eye(2), axis=(-2, -1))
    J = grad(d) + np.eye(2)
    if mode == 0:
        return np.zeros_like(ok, dtype="u1"), np.zeros(1), {}
    labels, info = seams(z, strain, ok)
    if mode == 1:
        labels = np.minimum(labels, 1)
    transformed = frame_transform(z, J)
    rot = np.array(
        [-0.25 * np.angle(np.sum(transformed[labels == k])) for k in range(mode + 1)]
    )
    return labels, rot, info


def sample_uv(d, xx, yy):
    i = (yy // S).astype(int)
    j = (xx // S).astype(int)
    u, v = (xx / S - j)[..., None], (yy / S - i)[..., None]
    top = d[i, j] * (1 - u) + d[i, j + 1] * u
    bot = d[i + 1, j] * (1 - u) + d[i + 1, j + 1] * u
    return np.stack([xx, yy], axis=-1) + S * ((1 - v) * top + v * bot)


def score(test, d, ids, rot):
    x, y, a, _conf = test.T
    ij = (y.astype(int) // S, x.astype(int) // S)
    # Common centre convention even when a seam passes through a window.
    # Transport both directions with centred 48-pixel chords in the unplaced map.
    J = (
        np.stack(
            [
                sample_uv(d, x + 24, y) - sample_uv(d, x - 24, y),
                sample_uv(d, x, y + 24) - sample_uv(d, x, y - 24),
            ],
            axis=-1,
        )
        / 48
    )
    Q = matrix(rot[ids[ij]]) @ J @ matrix(a)
    b = np.arctan2(Q[:, 1, :], Q[:, 0, :])
    rms, p95 = torsion(b.ravel())
    return {"windows": len(x), "rms_deg": rms, "p95_deg": p95}


def layout(archive, mode, weight=0.4, amount=0.9):
    o = np.load(archive)
    U, ok, z, test = (o[k] for k in ["U", "ok", "z", "test"])
    d = (
        fit(U, z, ok, weight, amount)
        if weight or amount
        else np.zeros((len(ok) + 1, ok.shape[1] + 1, 2))
    )
    ids, rot, info = classify(U, ok, z, d, mode)
    result = {
        "torsion": score(test, d, ids, rot),
        "rotation_deg": np.rad2deg(rot).tolist(),
        "seam": info,
    }
    return d, ids, rot, result
