"""Sample sparse human trajectories in the original local 9 µm ZYX grid.

No global distance transforms, synthetic connections or inferred negatives.
Cache each volume's occupied cells in z order, rasterize only the sampled patch.
"""

import json
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


def _inside(points, shape):
    return (
        points.ndim == 2
        and points.shape[1] == 3
        and np.isfinite(points).all()
        and np.all(points >= 0)
        and np.all(points < np.asarray(shape) - 0.5)
    )


def _cells(points, instances):
    """Rasterize connected runs. Also include cells between successive samples.

    With a source step <=0.8 voxels there is at most one plane crossing per
    axis. Only segments crossing two or three planes can add intermediate
    cells. Simultaneous crossings at edges/corners have zero dwell time.
    """
    p = np.asarray(points, dtype=np.float64)
    v = np.floor(p + 0.5).astype(np.int32)
    ids = np.arange(len(v))
    spans = np.flatnonzero(
        (instances[:-1] == instances[1:]) & (np.sum(v[:-1] != v[1:], axis=1) >= 2)
    )
    if not len(spans):
        return v, ids
    delta = p[spans + 1] - p[spans]
    step = v[spans + 1] - v[spans]
    t = np.full(delta.shape, np.inf)
    np.divide(v[spans] + 0.5 * step - p[spans], delta, where=step != 0, out=t)
    t.sort(axis=1)
    take, j = np.nonzero(np.isfinite(t[:, 1:]) & (t[:, 1:] > t[:, :-1] + 1e-10))
    mid = (t[take, j] + t[take, j + 1]) * 0.5
    q = p[spans[take]] + mid[:, None] * delta[take]
    return (
        np.concatenate((v, np.floor(q + 0.5).astype(np.int32))),
        np.concatenate((ids, spans[take] + (mid > 0.5))),
    )


def _erase(mask, voxels, excluded):
    if excluded is not None and len(excluded):
        if not _inside(excluded, mask.shape):
            raise ValueError("Invalid excluded_zyx")
        voxels = np.concatenate((voxels, np.floor(excluded + 0.5).astype(np.int32)))
    if not len(voxels) or not mask.any():
        return
    # A trace may be anywhere within its traversed cell. At distance <=3
    # from the trace, an integer voxel centre is <=3+sqrt(3)/2 from that
    # cell's centre. Squared integer offsets are therefore at most 14.
    offsets = np.indices((7, 7, 7)).reshape(3, -1).T - 3
    offsets = offsets[(offsets * offsets).sum(axis=1) <= 14]
    shape = np.array(mask.shape)
    interior = ((voxels >= 3) & (voxels < shape - 3)).all(axis=1)
    strides = np.array([shape[1] * shape[2], shape[2], 1])
    flat = np.unique(voxels[interior] @ strides)
    for offset in offsets @ strides:
        mask.flat[flat + offset] = 0
    edges = voxels[~interior]
    if len(edges):
        for offset in offsets:
            q = edges + offset
            keep = ((q >= 0) & (q < shape)).all(axis=1)
            mask[tuple(q[keep].T)] = 0


def clear_nearby(mask, points, instances, excluded=None):
    """Remove reviewed negatives within three voxels of any trace, in place.

    Includes even partially occupied cells and discarded human points when
    available. Apply to the full mask before cropping, including near borders.
    """
    if mask.ndim != 3 or not _inside(points, mask.shape):
        raise ValueError("Invalid background grid or centre coordinates")
    if instances.shape != (len(points),):
        raise ValueError("Expected one instance per point")
    _erase(mask, _cells(points, instances)[0], excluded)


def _validate(points, instances, families, parent, shape):
    if points.dtype != np.float32 or not _inside(points, shape):
        raise ValueError("Expected finite local float32 ZYX points in the CT")
    if any(arr.shape != (len(points),) for arr in (instances, families, parent)):
        raise ValueError("One instance, family, and parent required per point")
    if instances.dtype != np.int32 or parent.dtype != np.int32:
        raise ValueError("instances and parent must be int32")
    if np.any(instances <= 0) or np.any(parent <= 0):
        raise ValueError("Instance and parent IDs must be positive")
    if families.dtype != np.uint8 or not np.isin(families, [1, 2, 255]).all():
        raise ValueError("Expected uint8 families: 1=V, 2=H, 255=unknown")
    if not len(points):
        return
    same = instances[1:] == instances[:-1]
    if len(np.unique(instances[np.r_[True, ~same]])) != 1 + int((~same).sum()):
        raise ValueError("Disconnected runs require distinct instance IDs")
    if np.any(same & ((parent[1:] != parent[:-1]) | (families[1:] != families[:-1]))):
        raise ValueError("One parent and family required per continuous run")
    if np.any(same & ((np.diff(points, axis=0) ** 2).sum(axis=1) > 0.8**2)):
        raise ValueError("Gap within instance: split the run before rasterizing")


def _skeleton(points, instances, families, parent, shape):
    # Tangents in source coordinates see both sides of crop boundaries.
    tangent = np.zeros_like(points)
    if len(points) >= 3:
        same = instances[1:] == instances[:-1]
        tangent[1:-1] = (points[2:] - points[:-2]) * (same[:-1] & same[1:])[:, None]
    norm = np.linalg.norm(tangent, axis=1)
    tangent /= np.maximum(norm, 1e-6)[:, None]
    v, ix = _cells(points, instances)
    if not len(v):
        return {
            "v": v,
            "ids": instances,
            "parent": parent,
            "family": families,
            "tangent": tangent,
            "valid": norm > 0,
        }
    # Group by cell. Prefer an interior sample near the voxel centre for
    # the tangent. Multiple runs in a cell never imply an affinity.
    flat = np.ravel_multi_index(v.T, shape)
    order = np.argsort(flat, kind="stable")
    flat = flat[order]
    ix = ix[order]
    v = v[order]
    start = np.r_[0, 1 + np.flatnonzero(flat[1:] != flat[:-1])]
    ambiguous = np.minimum.reduceat(instances[ix], start) != np.maximum.reduceat(
        instances[ix], start
    )
    mixed = np.minimum.reduceat(families[ix], start) != np.maximum.reduceat(
        families[ix], start
    )
    distance = ((points[ix] - v) ** 2).sum(axis=1) + (norm[ix] < 1e-6) * 100.0
    closest = np.minimum.reduceat(distance, start)
    chosen = np.minimum.reduceat(
        np.where(
            distance == np.repeat(closest, np.diff(np.r_[start, len(ix)])),
            np.arange(len(ix)),
            len(ix),
        ),
        start,
    )
    winner = ix[chosen]
    return {
        "v": v[start],
        "ids": np.where(ambiguous, 0, instances[winner]),
        "parent": np.where(ambiguous, 0, parent[winner]),
        "family": np.where(mixed, 255, families[winner]),
        "tangent": tangent[winner, ::-1],  # XYZ
        "valid": (norm[winner] >= 1e-6) & ~ambiguous,
    }


def _load(root, row, patch):
    ct = np.load(root / row["ct"], mmap_mode="r", allow_pickle=False)
    if ct.ndim != 3 or ct.dtype != np.uint8 or min(ct.shape) < patch:
        raise ValueError(f"Expected uint8 ZYX volume covering patch {patch}³")
    if "shape" in row and tuple(row["shape"]) != ct.shape:
        raise ValueError("Manifest and CT shapes disagree")
    with np.load(root / row["annotations"], allow_pickle=False) as f:
        p, ids, family, parent = (
            f[k] for k in ("points_zyx", "instances", "families", "parent")
        )
        _validate(p, ids, family, parent, ct.shape)
        cells = _skeleton(p, ids, family, parent, ct.shape)
        ex = f.get("excluded_zyx", np.empty((0, 3), np.float32))
        if not _inside(ex, ct.shape):
            raise ValueError("Invalid exclusion coordinates")
        ignored = np.floor(ex + 0.5).astype(np.int32)
        ignored = ignored[np.argsort(ignored[:, 0])]
        bg = bg_cdf = None
        if row.get("background"):
            bg = np.load(root / row["background"], allow_pickle=False)
            if bg.shape != ct.shape or bg.dtype != np.uint8 or bg.max() > 1:
                raise ValueError(
                    "Expected uint8 binary background on the local CT grid"
                )
            if bg[tuple(cells["v"].T)].any():
                raise ValueError("Reviewed background intersects observed centres")
            _erase(bg, cells["v"], ex)
            bg_cdf = bg.sum(axis=(1, 2), dtype=np.int64).cumsum()
            if not bg_cdf[-1]:
                bg = bg_cdf = None
        if not len(p) and bg is None:
            raise ValueError("No eligible annotations or reviewed negatives")
    return {
        "ct": ct,
        "bg": bg,
        "bg_cdf": bg_cdf,
        "cells": cells,
        "ignored": ignored,
        "anchors": {fam: p[family == fam] for fam in (1, 2)},
        "points": p,
    }


def _crop_start(region, rng, patch, family, uniform, negative):
    shape = np.array(region["ct"].shape)
    if region["bg"] is not None and (negative or not len(region["points"])):
        # Uniform over eligible negative voxels without a potentially huge
        # (N,3) table of background coordinates.
        cdf = region["bg_cdf"]
        idx = rng.integers(cdf[-1])
        z = cdf.searchsorted(idx, side="right")
        k = idx - (cdf[z - 1] if z else 0)
        yx = np.flatnonzero(region["bg"][z])[k]
        anchor = np.array([z, yx // shape[2], yx % shape[2]])
    elif rng.random() < uniform:
        return rng.integers(0, shape - patch + 1)
    else:
        eligible = region["anchors"][family]
        if not len(eligible):
            eligible = region["points"]
        anchor = np.floor(eligible[rng.integers(len(eligible))] + 0.5).astype(int)
    radius = patch // 4
    jitter = rng.integers(-radius, radius + 1, size=3)
    return np.clip(anchor - patch // 2 + jitter, 0, shape - patch)


def _raster(region, start, patch, rng, augment):
    """Raster sparse cells into a local target. Flips operate on sparse XYZ."""
    shape = (patch,) * 3
    stop = start + patch
    crop = tuple(map(slice, start, stop))
    flip = (rng.random(3) < 0.5) if augment else np.zeros(3, dtype=bool)
    axes = tuple(np.flatnonzero(flip))
    cells = region["cells"]
    lo, hi = np.searchsorted(cells["v"][:, 0], [start[0], stop[0]])
    block = cells["v"][lo:hi, 1:]
    select = lo + np.flatnonzero(
        (block[:, 0] >= start[1])
        & (block[:, 0] < stop[1])
        & (block[:, 1] >= start[2])
        & (block[:, 1] < stop[2])
    )
    if not len(select) and (region["bg"] is None or not region["bg"][crop].any()):
        return None
    x = np.array(np.flip(region["ct"][crop], axes), dtype=np.float32, order="C")
    mean, std = x.mean(), x.std()
    x -= mean
    x /= max(std, 10.0)
    if augment:
        x *= rng.uniform(0.85, 1.15)
        x += rng.uniform(-0.15, 0.15)
        if rng.random() < 0.5:
            x += rng.standard_normal(shape, dtype=np.float32) * rng.uniform(0.0, 0.05)

    local = cells["v"][select] - start
    local[:, flip] = patch - 1 - local[:, flip]
    key = tuple(local.T)
    # Guard rejected trajectories and their 1-cell neighbourhood from
    # PU pressure as well, including rejections just outside the patch.
    ex = region.get("ignored")
    ignore = np.zeros(shape, bool)
    if ex is not None and len(ex):
        u, w = np.searchsorted(ex[:, 0], [start[0] - 1, stop[0] + 1])
        q = ex[u:w] - start
        q = q[((q >= -1) & (q <= patch)).all(1)]
        q[:, flip] = patch - 1 - q[:, flip]
        if len(q):
            flat = np.unique((q + 2) @ np.array([(patch + 4) ** 2, patch + 4, 1]))
            ext = np.zeros((patch + 4,) * 3, bool)
            for d in (np.indices((3, 3, 3)).reshape(3, -1).T - 1) @ np.array(
                [(patch + 4) ** 2, patch + 4, 1]
            ):
                ext.flat[flat + d] = True
            ignore = ext[2:-2, 2:-2, 2:-2].copy()
    semantic = np.full(shape, 255, np.uint8)
    if region["bg"] is not None:
        semantic[np.flip(region["bg"][crop], axes) != 0] = 0
    centre = np.zeros(shape, bool)
    instance = np.zeros(shape, np.int32)
    parent = np.zeros(shape, np.int32)
    valid = np.zeros(shape, bool)
    direction = np.zeros((3, *shape), np.float32)
    semantic[key] = cells["family"][select]
    centre[key] = True
    instance[key] = cells["ids"][select]
    parent[key] = cells["parent"][select]
    good = select[cells["valid"][select]]
    pos = local[cells["valid"][select]]
    valid[tuple(pos.T)] = True
    vectors = cells["tangent"][good]
    vectors[:, flip[::-1]] *= -1
    direction[(slice(None), *pos.T)] = vectors.T
    return {
        k: torch.from_numpy(a)
        for k, a in {
            "ct": x[None],
            "semantic": semantic,
            "centre": centre,
            "instances": instance,
            "pu_exclude": ignore,
            "parent": parent,
            "direction": direction,
            "direction_valid": valid,
        }.items()
    }


class FiberDataset(Dataset):
    """Index-seeded crops, reproducible with worker prefetch and on resume.

    Scrolls have equal quotas. A train cycle interleaves up to two windows
    per scroll, with four draws per window for spatial-index cache locality.
    Validation/test visit the complete set of windows before repeats within
    each scroll. In reviewed windows, one in four draws anchors on a verified
    negative. All other draws can sample uniformly, otherwise alternate H/V.
    """

    def __init__(
        self,
        manifest,
        split,
        count,
        start=0,
        seed=301018,
        patch=128,
        augment=True,
        uniform=0.15,
        cache=3,
    ):
        if split not in ("train", "validation", "test"):
            raise ValueError("Unknown split")
        if count < 0 or start < 0 or patch < 2 or cache < 1 or seed < 0:
            raise ValueError("Invalid sample count, start, patch, cache or seed")
        if not 0 <= uniform <= 1:
            raise ValueError("uniform must be a probability")
        manifest = Path(manifest).resolve()
        self.root = manifest.parent
        self.records = [
            r for r in json.loads(manifest.read_text()) if r["split"] == split
        ]
        if not self.records:
            raise ValueError(f"No records for split {split}")
        self.split = split
        self.count, self.start = count, start
        self.seed = seed
        self.patch, self.uniform = patch, uniform
        self.augment = augment and split == "train"
        self.cache_size = cache
        self.cache = OrderedDict()
        self.by_scroll = {}
        for i, r in enumerate(self.records):
            if float(r["voxel_size_um"]) != 9.0:
                raise ValueError("FiberDataset expects 9.0 µm local grids")
            self.by_scroll.setdefault(r["scroll"], []).append(i)
        self.scrolls = sorted(self.by_scroll)

    def __getstate__(self):
        # Avoid serializing full volumes under DataLoader spawn.
        return {**self.__dict__, "cache": OrderedDict()}

    def __len__(self):
        return self.count

    def descriptor(self, index):
        """Resolve an absolute sample index to (record, preferred H/V, review)."""
        visit, slot = divmod(index, len(self.scrolls))
        choices = self.by_scroll[self.scrolls[slot]]
        if self.split == "train":
            group, position = divmod(visit, 8)
            window = group * 2 + (position % 2)
            repeat = position // 2
            family = 1 + (repeat + window + slot + group) % 2
            negative = repeat == (group + slot) % 4
        else:
            window = visit
            repeat = visit // len(choices)
            family = 1 + (repeat + slot + visit % len(choices)) % 2
            negative = (repeat + visit % len(choices)) % 4 == 0
        cycle, pos = divmod(window, len(choices))
        permutation = np.random.default_rng([self.seed, cycle, slot, 1]).permutation(
            choices
        )
        return int(permutation[pos]), family, negative

    def __getitem__(self, index):
        if index < 0 or index >= self.count:
            raise IndexError(index)
        index = int(index) + self.start
        i, family, negative = self.descriptor(index)
        if i not in self.cache:
            if len(self.cache) >= self.cache_size:
                self.cache.popitem(last=False)
            self.cache[i] = _load(self.root, self.records[i], self.patch)
        self.cache.move_to_end(i)
        region = self.cache[i]
        rng = np.random.default_rng([self.seed, index])
        start = _crop_start(region, rng, self.patch, family, self.uniform, negative)
        row = _raster(region, start, self.patch, rng, self.augment)
        if row is None:
            # A uniform draw may contain nothing but unlabelled voxels.
            start = _crop_start(region, rng, self.patch, family, 0.0, negative)
            row = _raster(region, start, self.patch, rng, self.augment)
            if row is None:
                raise RuntimeError("Anchored crop has no supervision")
        return row
