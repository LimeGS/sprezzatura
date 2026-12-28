"""E4-E6 and E8. Depth is in CT voxels along the original +W normal."""

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.special import ndtr
from sklearn.ensemble import ExtraTreesRegressor

D = np.arange(-15, 16)
UM = 8.64


def crossing(x, a, b, t):
    return a + (t - x[a]) * (b - a) / (x[b] - x[a])


def reference(x, q):
    """Return proxy R,H,V,B, threshold R, gap endpoints and dense orientation.
    No reference selection or band indices enter inference.
    """
    runs = np.flatnonzero(np.diff(np.r_[False, x >= 80, False])).reshape(-1, 2)
    candidates = [(abs((l + h - 1) / 2 - 15), l, h) for l, h in runs if h - l >= 3]
    candidates.sort()
    if (
        not candidates
        or candidates[0][0] > 3
        or (len(candidates) > 1 and candidates[0][0] == candidates[1][0])
    ):
        return None
    _, l, h = candidates[0]
    if (
        h - l > 14
        or l < 3
        or h > 29
        or max(x[l - 2 : l].max(), x[h : h + 2].max()) >= 80
    ):
        return None

    # Half-height between the nearby floor and peak on each side.
    def edge(i, step):
        low = min(x[i - step], x[i - 2 * step])
        high = max(x[i], x[i + step], x[i + 2 * step])
        if high - low < 35:
            return None
        threshold = (low + high) / 2
        for j in range(-1, 3):
            a = i + (j - 1) * step
            b = a + step
            if x[a] < threshold <= x[b]:
                return crossing(x, a, b, threshold) - 15

    r = edge(l, 1)
    b = edge(h - 1, -1)
    if r is None or b is None or not 2 <= b - r <= 14:
        return None
    threshold = crossing(x, l - 1, l, 80) - 15
    idx = q[l:h].argmax(0) + l
    v, hor = D[idx]
    both = q[l:h].max(0).min() >= 0.25
    sign = int(np.sign(v - hor)) if both else 0
    # Impute a layer position only when the corresponding peak is unavailable
    # or incompatible with the assumed order. This is a prior, not a label.
    if not (sign == 1 and r < hor < v < b):
        hor = r + 0.25 * (b - r)
        v = r + 0.75 * (b - r)
    prev = np.flatnonzero(x[:l] >= 80)
    end = prev[-1] if len(prev) else -1
    if end < 2 or np.any(x[end - 2 : end + 1] < 80):
        end = -1
    return r, hor, v, b, threshold, l, end, sign


def eligible(y):
    return (y[:, 6] >= 2) & (y[:, 5] - y[:, 6] - 1 <= 7)


def compress(x, ref):
    """E5. Translate previous material up to the target without moving the target."""
    l = ref[:, 5].astype(int)
    end = ref[:, 6].astype(int)
    if np.any((end < 2) | (end >= l - 2) | (l - end - 1 > 7)):
        raise ValueError("missing opposing face")
    idx = np.arange(len(D))[None, :]
    # Keep the original samples at and beyond l. Extend the far edge at left.
    shifted = np.maximum(0, idx - (l - end - 1)[:, None])
    z = np.where(idx < l[:, None], np.take_along_axis(x, shifted, axis=1), x)
    return z


def simulate(x, ref, rng, bridge=False):
    z = compress(x, ref)
    if bridge:
        # Stress test only. Erase the residual dip from the two original edges.
        i = np.arange(len(z))
        j = ref[:, 5].astype(int)
        for k in range(1, 5):
            z[i, j - 3 + k] = ((5 - k) * z[i, j - 3] + k * z[i, j + 2]) / 5
    # Convolve only true samples. No padding from the synthetic shift enters the window.
    roi = z[:, 7:24]
    s = rng.integers(0, 3, size=len(x))
    for i, sigma in enumerate((0.35, 0.6, 0.9)):
        roi[s == i] = gaussian_filter1d(roi[s == i], sigma, axis=1, mode="nearest")
    return np.clip(z + rng.normal(0, 3, z.shape), 0, 255)


def features(x):
    # Hide the padded far end of compressed profiles.
    z = x[:, 7:24]
    return np.c_[z, np.diff(z, axis=1)]


def train(x, y):
    # Leaf means are convex combinations of strictly ordered depth vectors.
    return ExtraTreesRegressor(
        n_estimators=48, min_samples_leaf=5, random_state=1447, n_jobs=1
    ).fit(features(x), y[:, :4])


def gradient_edge(x, prior):
    """E4. Rising slope with quadratic interpolation about its local maximum."""
    g = np.diff(gaussian_filter1d(x, 0.65, axis=1), axis=1)
    t = D[:-1] + 0.5
    score = g - 2.5 * (t - prior[:, None]) ** 2
    j = score[:, 1:-1].argmax(1) + 1
    a, b, c = np.take_along_axis(g, j[:, None] + [-1, 0, 1], axis=1).T
    delta = np.clip(0.5 * (c - a) / np.maximum(2 * b - a - c, 1e-6), -0.5, 0.5)
    return np.where(b >= 9, t[j] + delta, prior)


def forward_fit(x, layers):
    """E8. Two material intensities with separate backgrounds and Gaussian blur."""
    r, h, v, b = layers.T
    split = (h + v) / 2

    def mean_at(center):
        ix = np.clip(np.rint(center).astype(int) + 15, 1, len(D) - 2)
        return np.take_along_axis(x, ix[:, None] + [-1, 0, 1], axis=1).mean(1)

    left, right = mean_at(r - 1.8), mean_at(b + 1.8)
    hi, vi = mean_at(h), mean_at(v)
    # A short normal scan at the locked tangent frame. No free tilt.
    t = np.rint(r[:, None]) + np.arange(-3, 5)
    obs = np.take_along_axis(x, t.astype(int) + 15, axis=1)
    best = np.full(len(x), np.inf)
    output = layers.copy()
    for sigma in (0.65, 1.1, 1.6):
        fixed = (vi - hi)[:, None] * ndtr((t - split[:, None]) / sigma) + (right - vi)[
            :, None
        ] * ndtr((t - b[:, None]) / sigma)
        for shift in np.arange(-1.5, 1.51, 0.25):
            pred = (
                left[:, None]
                + (hi - left)[:, None] * ndtr((t - (r + shift)[:, None]) / sigma)
                + fixed
            )
            loss = np.minimum((pred - obs) ** 2, 35**2).mean(1) + 38 * shift**2
            take = (loss < best) & (r + shift < h - 0.15) & (hi - left > 15)
            output[take, 0] = r[take] + shift
            best[take] = loss[take]
    return output
