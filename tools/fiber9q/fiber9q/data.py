"""Five physical partitions of the pinned Dataset004 v2 9 µm human traces.

All crop coordinates are local ZYX indices on the resampled grid. Direction
and sub-voxel displacement components are XYZ. Assign entire *source* cubes
before drawing any windows, so even the resampling filter stays in its role.
"""

import hashlib
import json
from copy import deepcopy
from itertools import combinations
from pathlib import Path

import numpy as np
import torch
from fiber9.data import FiberDataset, _crop_start, _load, _raster
from fiber9.integrity import verify
from fiber9.prepare import SOURCE_UM, SOURCES, SPLIT, STRIDE, Cube, build
from fiber9.sparse import collate as _collate

COUNTS = {"train": 9, "calibration": 3, "search": 3, "validation": 8, "test": 7}
GUARD = 192  # native 7.91 µm voxels between half-open source boxes
KINDS = ("anchor", "overlap", "border", "hard", "extreme")


def _partition(rows):
    """Fixed physical ranks, independent of file order and model predictions."""
    parts = {role: [] for role in COUNTS}
    for key in ("ct_sha256", "annotations_sha256"):
        if len({r[key] for r in rows}) != len(rows):
            raise ValueError(f"Duplicate {key}")
    for row in sorted(rows, key=lambda r: r["source"]["origin_zyx"]):
        role = row["split"]
        if row["scroll"] == "s5":
            role = next(
                (
                    s
                    for s in ("train", "calibration", "search")
                    if len(parts[s]) < COUNTS[s]
                ),
                "search",
            )
        parts[role].append({**row, "split": role})
    if {s: len(v) for s, v in parts.items()} != COUNTS:
        raise ValueError("Unexpected Dataset004 roles or counts")
    for a, b in combinations([r for group in parts.values() for r in group], 2):
        if a["scroll"] != b["scroll"] or a["split"] == b["split"]:
            continue
        p, q = a["source"], b["source"]
        x, y = np.array(p["origin_zyx"]), np.array(q["origin_zyx"])
        gap = np.maximum(x, y) - np.minimum(x + p["shape"], y + q["shape"])
        if gap.max() < GUARD:
            raise ValueError("Insufficient spatial guard between roles")
    return parts


def _verified(path):
    digest, rows = verify(path, required=("train", "validation", "test"))
    pins = {c.id: c for c in (Cube(*line.split()) for line in SOURCES)}
    for r in rows:
        c = pins.get(r["id"])
        src = r.get("source", {})
        if "background" in r:
            reviews = r.get("background_reviews", [])
            if (
                not reviews
                or reviews[-1].get("background_sha256") != r["background_sha256"]
                or any(
                    review.get("protocol") != "fiber9-review-v1"
                    or not (review.get("reviewer") or "").strip()
                    or not review.get("slices")
                    or review.get("added_voxels", 0) < 1
                    for review in reviews
                )
            ):
                raise ValueError("Background lacks a matching R2 human review record")
        if (
            c is None
            or r["split"] != SPLIT[c.scroll]
            or src.get("shape") != [c.size] * 3
            or src.get("voxel_size_um") != SOURCE_UM
            or src.get("source_step_per_output_voxel") != STRIDE
            or src.get("output_zero_in_source_zyx") != (c.origin + c.offset).tolist()
            or "excluded_metadata" not in r
        ):
            raise ValueError("Expected pinned Dataset004 v2 source geometry")
    if (
        sum(r["counts"].get("metadata", 0) for r in rows) != 44
        or sum(r["counts"]["instances"] for r in rows) != 12368
    ):
        raise ValueError("Unexpected Dataset004 v2 exclusions or runs")
    return digest, _partition(rows)


def _region(root, row, patch):
    """Precompute sparse offsets to the closest observed polyline segment.

    Project onto each of the two adjacent segments of an observed point.
    Never connect different runs. Omit cells only traversed between samples,
    projections outside the observed cell and cells lacking a unique tangent.
    """
    reg = _load(root, row, patch)
    pts = reg["points"]
    with np.load(root / row["annotations"], allow_pickle=False) as f:
        ids = f["instances"]
    left = np.flatnonzero(ids[:-1] == ids[1:])
    origin = pts[np.r_[left, left + 1]]
    delta = pts[np.r_[left + 1, left]] - origin
    norm2 = (delta * delta).sum(1)
    voxel = np.floor(origin + 0.5).astype(np.int32)
    disp = origin - voxel.astype(np.float32)
    t = -(disp * delta).sum(1) / np.maximum(norm2, 1e-12)
    disp += np.clip(t, 0, 1)[:, None] * delta
    keep = (norm2 > 0) & (np.abs(disp) <= 0.5).all(axis=1)
    flat = np.ravel_multi_index(voxel[keep].T, reg["ct"].shape)
    disp = disp[keep]
    order = np.lexsort(((disp * disp).sum(1), flat))
    first = order[np.diff(flat[order], prepend=-1) != 0]
    reg["offset_flat"] = flat[first]
    reg["offset_xyz"] = disp[first, ::-1]
    return reg


def _sample(reg, start, patch, rng=None, augment=False):
    sample = _raster(reg, start, patch, None, False)
    if sample is None:
        return None
    good = sample["direction_valid"].numpy()
    local = np.argwhere(good)
    flat = np.ravel_multi_index((local + start).T, reg["ct"].shape)
    source = reg["offset_flat"]
    ix = np.searchsorted(source, flat)
    match = ix < len(source)
    match[match] = source[ix[match]] == flat[match]
    key = tuple(local[match].T)
    valid = np.zeros_like(good)
    valid[key] = True
    xyz = np.zeros((3, *good.shape), dtype=np.float32)
    xyz[(slice(None), *key)] = reg["offset_xyz"][ix[match]].T
    sample.update(offset=torch.from_numpy(xyz), offset_valid=torch.from_numpy(valid))
    if augment:
        # Transform both kinds of vectors together, including their signs.
        flip = rng.random(3) < 0.5
        axes = tuple(int(i) - 3 for i in np.flatnonzero(flip))
        if axes:
            sample = {k: torch.flip(v, axes) for k, v in sample.items()}
            for key in ("direction", "offset"):
                for axis in np.flatnonzero(flip):
                    sample[key][2 - axis].neg_()
        x = sample["ct"].numpy()
        x *= rng.uniform(0.85, 1.15)
        x += rng.uniform(-0.15, 0.15)
        if rng.random() < 0.5:
            x += rng.standard_normal(x.shape, dtype=np.float32) * rng.uniform(0.0, 0.05)
    return sample


def collate(samples):
    """Pack sparse edges, centres and offsets before host-to-device transfer."""
    batch = _collate(samples)
    for name, mask in (("offset", "offset_valid"), ("centre", "centre")):
        ix = [torch.from_numpy(np.flatnonzero(r[mask].numpy())) for r in samples]
        padded = torch.nn.utils.rnn.pad_sequence(ix, batch_first=True, padding_value=-1)
        batch[name + "_sign"] = padded >= 0
        batch[name + "_index"] = padded.clamp_min_(0)
    return batch


class _Train(FiberDataset):
    """Keep absolute-index seeds and family/review mixing from Fiber9 R2."""

    def __init__(self, manifest, records, count, **kwargs):
        super().__init__(manifest, "train", count, cache=len(records), **kwargs)
        self.records = deepcopy(records)
        self.by_scroll = {"s5": list(range(len(records)))}
        self.scrolls = ["s5"]

    def __getitem__(self, index):
        if index < 0 or index >= self.count:
            raise IndexError(index)
        index = int(index) + self.start
        i, family, negative = self.descriptor(index)
        if i not in self.cache:
            self.cache[i] = _region(self.root, self.records[i], self.patch)
        reg = self.cache[i]
        rng = np.random.default_rng([self.seed, index])
        for uniform in (self.uniform, 0.0):
            start = _crop_start(reg, rng, self.patch, family, uniform, negative)
            sample = _sample(reg, start, self.patch, rng, self.augment)
            if sample is not None:
                return sample
        raise RuntimeError("Anchored crop has no supervision")


def _origins(reg, patch):
    """Frozen selectors. No prediction, BF16 or otherwise, influences sampling."""
    cells = reg["cells"]
    v = cells["v"]
    shape = np.array(reg["ct"].shape)
    limit = shape - patch
    # Anchor on a compact neighbourhood with both families if possible.
    side = patch // 3
    blocks = np.ravel_multi_index((v // side).T, (shape + side - 1) // side)
    _, inv = np.unique(blocks, return_inverse=True)
    a, b = (np.bincount(inv, weights=cells["family"] == f) for f in (1, 2))
    # Some S5 cubes contain mostly H. Ensure the rarer family appears
    # even when no small block includes both (especially for smoke runs).
    mixed = (a > 0) & (b > 0)
    candidates = mixed
    if not mixed.any():
        rare = a if a.sum() <= b.sum() else b
        candidates = rare > 0 if rare.any() else (a + b > 0)
    winner = np.argmax(candidates * (a + 1) * (b + 1))
    group = v[inv == winner]
    centre = group[len(group) // 2]
    first = np.clip(centre - patch // 2, 0, limit)
    axis = int(np.minimum(centre, shape - 1 - centre).argmax())
    room = min(limit[axis], centre[axis], shape[axis] - 1 - centre[axis], patch // 4)
    if room < 1:
        raise ValueError("Insufficient room for a distinct overlapping pair")
    first[axis] = np.clip(centre[axis] - patch // 2 - room // 2, 0, limit[axis] - room)
    second = first.copy()
    second[axis] += room
    used = {tuple(first), tuple(second)}
    yield "anchor", first
    yield "overlap", second

    def distinct(point, face=None):
        base = np.clip(point - patch // 2, 0, limit)
        if face is not None:
            base[face] = 0 if point[face] < shape[face] // 2 else limit[face]
        for d in (0, 1, -1, 2, -2, 3, -3, 4, -4):
            for i in range(3):
                if i == face:
                    continue
                start = base.copy()
                start[i] += d
                if (
                    tuple(start) not in used
                    and (start >= 0).all()
                    and (start <= limit).all()
                    and (start <= point).all()
                    and (point < start + patch).all()
                ):
                    used.add(tuple(start))
                    return start
        raise ValueError("Could not place distinct supervised windows")

    boundary = np.minimum(v, shape - 1 - v)
    i, face = np.unravel_index(boundary.argmin(), boundary.shape)
    yield "border", distinct(v[i], face)
    # Prefer crossing traces, otherwise uncertain family, then low intensity.
    value = reg["ct"][tuple(v.T)]
    hard = np.flatnonzero(cells["ids"] == 0)
    if not len(hard):
        hard = np.flatnonzero(cells["family"] == 255)
    yield "hard", distinct(v[hard[len(hard) // 2] if len(hard) else value.argmin()])
    yield "extreme", distinct(v[value.argmax()])


def _check_patch(records, patch):
    if patch < 8 or any(patch >= min(r["shape"]) for r in records):
        raise ValueError("Patch must be at least 8 and smaller than every cube")


class Cohort:
    """Verified split policy. The original R2 manifest remains immutable."""

    def __init__(self, manifest):
        self.manifest = Path(manifest).resolve()
        digest, self._parts = _verified(self.manifest)
        self._policy = {
            "version": "dataset004-v2-five-roles-2",
            "manifest_sha256": digest,
            "guard_source_voxels": GUARD,
            "guard_um": GUARD * SOURCE_UM,
            "windows_per_cube": list(KINDS),
            "roles": {s: [r["id"] for r in rows] for s, rows in self._parts.items()},
        }
        self.fingerprint = hashlib.sha256(
            json.dumps(self._policy, sort_keys=True).encode()
        ).hexdigest()

    @classmethod
    def prepare(cls, cache, output, *, jobs=1, offline=False):
        build(Path(cache), Path(output), jobs=jobs, offline=offline)
        return cls(Path(output) / "manifest.json")

    @property
    def splits(self):
        return deepcopy(self._parts)

    def describe(self):
        return {
            **deepcopy(self._policy),
            "fingerprint": self.fingerprint,
            "counts": {s: len(rows) for s, rows in self._parts.items()},
            "history": "Earlier R2 prototypes used all S5 for training and S1A for validation. Start from scratch. S3 is reserved for final evaluation.",
        }

    def train(self, count, patch, *, seed=301018, start=0, augment=True):
        rows = self._parts["train"]
        _check_patch(rows, patch)
        return _Train(
            self.manifest,
            rows,
            count,
            patch=patch,
            start=start,
            seed=seed,
            augment=augment,
        )

    def windows(self, split, patch, count=None, *, final=False):
        if split not in self._parts or split == "train":
            raise ValueError("Expected an evaluation role")
        if split == "test" and not final:
            raise ValueError("The test scroll is reserved for a final evaluation")
        rows = self._parts[split]
        _check_patch(rows, patch)
        capacity = len(rows) * len(KINDS)
        remaining = capacity if count is None else count
        if not 1 <= remaining <= capacity:
            raise ValueError(f"Expected 1 to {capacity} windows")
        for row in rows:
            reg = _region(self.manifest.parent, row, patch)
            for kind, start in _origins(reg, patch):
                sample = _sample(reg, start, patch)
                if sample is None:
                    raise RuntimeError("Evaluation window lacks supervision")
                batch = collate([sample])
                batch["window"] = {
                    "kind": kind,
                    "cube": row["id"],
                    "origin_zyx": start.tolist(),
                    "split": split,
                    "patch": patch,
                    "sha256": hashlib.sha256(batch["ct"].numpy().tobytes()).hexdigest(),
                }
                yield batch
                remaining -= 1
                if not remaining:
                    return
