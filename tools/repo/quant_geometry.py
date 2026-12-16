"""Precision gates on paired native map cubes and exported geometry.

A high risk score requests a BF16 retry. Scores are heuristics. Always measure
misses on held-out cubes. Product comparisons require the same spatial frame.
"""

from __future__ import annotations

import argparse
import io
import json
import math
import re
import struct
import subprocess
from pathlib import Path

import numpy as np

if __package__:
    from .quant_bench import dice, metrics
else:
    from quant_bench import dice, metrics


# The workflow accepts probability >= 0.2. Compare the raw float32 logits.
SUPPORT_LOGIT = np.float32(-1.38629436)
RISK_METRIC = {"winding": "winding-margin-v1", "qual": "ridge-margin-v1"}


DEFAULT_LIMITS = {
    "qual": {
        "min_dice": 0.995,
        "max_probability_mae": 0.001,
        "max_node_change": 0.005,
        "max_unmatched": 0.005,
        "max_node_median": 0.1,
        "max_axis_median": 0.5,
    },
    "winding": {
        "min_dice": 0.995,
        "max_phase_mae": 0.005,
        "max_gradient_mae": 0.005,
        "max_level_change": 0.001,
        "max_axis_median": 0.5,
        "max_axis_p95": 2.0,
        "max_discontinuity": 0.001,
    },
}


def _core(model, maps, border):
    channels = {"qual": 2, "winding": 5}[model]
    if (
        maps.ndim != 4
        or maps.shape[0] != channels
        or len(set(maps.shape[1:])) != 1
        or not 0 <= 2 * border < maps.shape[-1]
    ):
        raise ValueError("expected CZYX cube and nonempty core")
    if not np.isfinite(maps).all():
        raise ValueError("nonfinite map")
    if model == "qual" and (maps.min() < 0 or maps.max() > 1):
        raise ValueError("invalid probability")
    sl = slice(border, -border or None)
    return maps[:, sl, sl, sl]


def risk(model, maps, border, worker=None, device="cpu"):
    """Use the exact native ridge margin or count decisions near a winding threshold."""
    core = _core(model, maps, border)
    if model == "qual":
        if worker is None:
            # Preserve the historical map-only diagnostic for direct callers.
            # evaluate() always requires the native worker for Qual.
            p = core.astype(np.float64)
            return float(np.rint(np.mean(4 * p * (1 - p)) * 1e6) / 1e6)
        if border < 8:
            raise ValueError("Qual needs a native ridge worker and border >= 8")
        if isinstance(worker, RidgeStream):
            return worker.measure(device, maps, border)[1]
        cmd = [
            Path(worker).resolve(),
            "ridge-risk",
            device,
            str(maps.shape[-1]),
            str(border),
        ]
        raw = subprocess.check_output(
            cmd, input=np.asarray(maps, dtype="=f4").tobytes()
        )
        score = float(raw)
        if not 0 <= score <= 1:
            raise ValueError("invalid ridge risk")
        return score

    logits = np.asarray(maps[0], dtype=np.float32)
    support = logits >= SUPPORT_LOGIT
    phase = maps[1][support].astype(np.float64)
    if not phase.size:
        return 1.0
    near_band = int(np.count_nonzero(np.abs(logits - SUPPORT_LOGIT) <= 0.0625))
    near_phase = int(np.count_nonzero(np.abs(phase - np.rint(phase)) >= 0.48))
    score = min(1.0, (near_band + near_phase) / phase.size)
    return float(np.rint(score * 1e6) / 1e6)


def fallback(policy, score):
    """Reject an unknown threshold or invalid score. Ties retry in BF16."""
    threshold = policy.get("threshold")
    return bool(
        threshold is None
        or not 0 <= threshold <= 1.000001
        or not 0 <= score <= 1
        or score >= threshold
    )


def audit_policy(policy, rows):
    """Count failed windows that bypassed the retry, before any substitution."""
    rows = list(rows)
    failed = misses = retries = 0
    for row in rows:
        bad = not row["passed"]
        retry = fallback(policy, row["risk"])
        failed += int(bad)
        misses += int(bad and not retry)
        retries += int(retry)
    return {
        "windows": len(rows),
        "failed": failed,
        "false_negatives": misses,
        "false_negative_rate": misses / failed if failed else None,
        "fallback_count": retries,
        "fallback_fraction": retries / len(rows) if rows else None,
        "accepted_count": len(rows) - retries,
    }


def fit_policy(rows, max_false_negative=0.0):
    """Keep the largest observed acceptance range within a measured miss budget."""
    rows = list(rows)
    if not 0 <= max_false_negative <= 1 or any(not 0 <= r["risk"] <= 1 for r in rows):
        raise ValueError("invalid false negative budget or risk")
    bad = sorted(r["risk"] for r in rows if not r["passed"])
    allowed = math.floor(len(bad) * max_false_negative)
    threshold = None
    if allowed < len(bad):
        threshold = bad[allowed]
    elif rows:
        threshold = max(r["risk"] for r in rows) + 0.5e-6
    policy = {"threshold": threshold, "max_false_negative": max_false_negative}
    kinds = {row.get("risk_metric") for row in rows}
    if len(kinds) > 1:
        raise ValueError("cannot mix risk metrics")
    if kinds and None not in kinds:
        policy["metric"] = kinds.pop()
    policy["calibration"] = audit_policy(policy, rows)
    return policy


def _read_ridge(source, maximum):
    result = []
    for _ in range(2):
        header = source.read(4)
        if len(header) != 4:
            raise ValueError("missing ridge node count")
        (count,) = struct.unpack("=I", header)
        if count > maximum:
            raise ValueError("invalid ridge node count")
        raw = source.read(40 * count)
        if len(raw) != 40 * count:
            raise ValueError("invalid ridge payload size")
        nodes = np.frombuffer(raw, "=f4").reshape(count, 10)
        if not np.isfinite(nodes).all():
            raise ValueError("nonfinite native ridge node")
        result.append(nodes.astype(np.float64))
    return result


class RidgeStream:
    """One synchronous Qual worker per device and geometry. Use as a context manager.

    Each request yields both node sets and the margin risk. Keep the last
    exact input bytes so evaluate() can fetch its risk without a third pass.
    Never cache by object identity: a caller may recycle its output tensor.
    """

    def __init__(self, worker, device, side, border):
        if not (8 <= border <= 511 and 2 * border < side <= 1024):
            raise ValueError("invalid ridge stream geometry")
        self.command = [
            Path(worker).resolve(),
            "ridge-stream",
            str(device),
            str(side),
            str(border),
        ]
        self.device, self.side, self.border = str(device), side, border
        self._proc = self._last = None
        self.requests = 0

    def __enter__(self):
        if self._proc is not None:
            raise RuntimeError("ridge worker already running")
        self._proc = subprocess.Popen(
            self.command, stdin=subprocess.PIPE, stdout=subprocess.PIPE
        )
        self.requests = 0
        return self

    def __exit__(self, kind, value, tb):
        proc = self._proc
        self._proc = self._last = None
        if kind is not None:
            proc.kill()
        try:
            extra, _ = proc.communicate(timeout=15)
        except BaseException:
            proc.kill()
            proc.wait()
            raise
        if kind is None and (proc.returncode or extra):
            raise RuntimeError("ridge worker failed or returned trailing data")

    def measure(self, device, maps, border):
        proc = self._proc
        if proc is None or proc.poll() is not None:
            raise RuntimeError("ridge worker is not active")
        if (
            str(device) != self.device
            or border != self.border
            or maps.shape != (2, self.side, self.side, self.side)
        ):
            raise ValueError("ridge stream device or geometry mismatch")
        _core("qual", maps, border)
        payload = np.asarray(maps, dtype="=f4").tobytes()
        if self._last is not None and self._last[0] == payload:
            return self._last[1], self._last[2]
        try:
            if proc.stdin.write(payload) != len(payload):
                raise RuntimeError("short ridge request")
            proc.stdin.flush()
            line = proc.stdout.readline(10)
            if (
                not re.fullmatch(rb"[01]\.[0-9]{6}\n", line)
                or not 0 <= float(line) <= 1
            ):
                raise ValueError("invalid ridge risk")
            nodes = _read_ridge(proc.stdout, (self.side - 2 * border) ** 3)
        except BaseException:
            # A partial frame cannot be resynchronized.
            self._last = None
            proc.kill()
            raise
        for group in nodes:
            group.flags.writeable = False
        self.requests += 1
        self._last = payload, tuple(nodes), float(line)
        return self._last[1], self._last[2]


def _ridge(worker, device, maps, border):
    if worker is None or border < 8:
        raise ValueError("Qual needs a native ridge worker and border >= 8")
    if isinstance(worker, RidgeStream):
        return list(worker.measure(device, maps, border)[0])
    cmd = [Path(worker).resolve(), "ridge", device, str(maps.shape[-1]), str(border)]
    raw = subprocess.check_output(cmd, input=np.asarray(maps, dtype="=f4").tobytes())
    source = io.BytesIO(raw)
    result = _read_ridge(source, (maps.shape[-1] - 2 * border) ** 3)
    if source.read(1):
        raise ValueError("invalid ridge payload size")
    return result


def _nearest(a, b):
    """Nearest sampled points in b. Both sets must be nonempty."""
    try:
        from scipy.spatial import cKDTree
    except ImportError:
        # Bound memory on installations without the optional tree accelerator.
        d = np.full(len(a), np.inf)
        i = np.zeros(len(a), dtype=np.int64)
        for j in range(0, len(a), 256):
            x = a[j : j + 256]
            for k in range(0, len(b), 1024):
                dist = np.sum((x[:, None, :] - b[None, k : k + 1024, :]) ** 2, axis=2)
                idx = np.argmin(dist, axis=1)
                best = dist[np.arange(len(x)), idx]
                change = best < d[j : j + len(x)]
                pos = j + np.flatnonzero(change)
                d[pos], i[pos] = best[change], k + idx[change]
        return np.sqrt(d), i
    return cKDTree(b).query(a)


def _angles(a, b):
    denom = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    valid = denom > 0
    cosine = np.abs(np.einsum("ij,ij->i", a, b)[valid]) / denom[valid]
    return np.degrees(np.arccos(np.clip(cosine, 0, 1))), int((~valid).sum())


def _nodes(a, b):
    report = {
        "reference_nodes": len(a),
        "candidate_nodes": len(b),
        "count_change": abs(len(a) - len(b)) / max(1, len(a)),
    }
    if not len(a) or not len(b):
        report.update(matched_nodes=0, unmatched_fraction=float(len(a) != len(b)))
        return report
    # Inspect both directions to catch missing and surplus sections separately.
    distances, angles, indices = [], [], []
    for x, y in ((a, b), (b, a)):
        d, idx = _nearest(x[:, :3], y[:, :3])
        theta, missing = _angles(x[:, 3:6], y[idx, 3:6])
        if missing:
            raise ValueError("undefined ridge direction")
        indices.append(idx)
        distances.append(d)
        angles.append(theta)
    # Mutual nearest neighbours within half a sample cannot use the same
    # node twice, even if missing and surplus nodes cancel in the count.
    mutual = indices[1][indices[0]] == np.arange(len(a))
    matches = int((mutual & (distances[0] <= 0.5)).sum())
    report.update(
        matched_nodes=matches,
        unmatched_fraction=(max(len(a), len(b)) - matches) / max(len(a), len(b)),
        median_samples=max(float(np.median(d)) for d in distances),
        p95_samples=max(float(np.quantile(d, 0.95)) for d in distances),
        axis_median_deg=max(float(np.median(t)) for t in angles),
    )
    return report


def _new_jumps(a, b, mask=None):
    # Edges inside the fixed reference band with new jumps above half a turn.
    jumps = edges = 0
    if mask is None:
        mask = a[0] >= 0
    for axis in range(3):
        x, y = (np.moveaxis(m[1], axis, 0) for m in (a, b))
        band = np.moveaxis(mask, axis, 0)
        valid = band[:-1] & band[1:]
        edges += int(valid.sum())
        jumps += int(
            (
                valid & (np.abs(x[1:] - x[:-1]) <= 0.5) & (np.abs(y[1:] - y[:-1]) > 0.5)
            ).sum()
        )
    return jumps / edges if edges else None


def _winding_region(ref, test, support, candidate, delta, gradient):
    """The full probability support precedes the solver's gradient validity test."""
    n = int(support.sum())
    result = {
        "reference_voxels": n,
        "candidate_voxels": int(candidate.sum()),
        "band_dice": dice(support, candidate),
    }
    if not n:
        return result
    error = np.abs(delta[support])
    x, y = ref[1][support], test[1][support]
    flips = np.rint(x) != np.rint(y)
    angles, missing = _angles(
        ref[2:, support].T.astype(float), test[2:, support].T.astype(float)
    )
    result.update(
        level_changes=int(flips.sum()),
        level_change_fraction=float(flips.mean()),
        half_turn_exceedances=int((error > 0.5).sum()),
        max_abs_turns=float(error.max()),
        max_rounded_change_turns=float(error[flips].max(initial=0)),
        phase_mae_turns=float(error.mean()),
        gradient_mae_turns_per_sample=float(gradient[support].mean()),
        axis_median_deg=float(np.median(angles)) if angles.size else None,
        axis_p95_deg=float(np.quantile(angles, 0.95)) if angles.size else None,
        undefined_normals=missing,
        new_jump_fraction=_new_jumps(ref, test, support),
    )
    return result


def _regions(ref, test, border):
    # Finite differences across the crop boundary remain observable in
    # the full window. Use native one-sided stencils at the outer faces.
    delta = test[1].astype(float) - ref[1]
    squared = np.zeros_like(delta)
    if delta.shape[0] > 1:
        for axis in range(3):
            derivative = np.gradient(delta, axis=axis)
            squared += derivative * derivative
    gradient = np.sqrt(squared)
    support, candidate = (m[0] >= SUPPORT_LOGIT for m in (ref, test))
    yield "full", _winding_region(ref, test, support, candidate, delta, gradient)
    if border:
        core = (slice(border, -border),) * 3
        support[core] = False
        candidate[core] = False
        yield "edge", _winding_region(ref, test, support, candidate, delta, gradient)


def evaluate(model, ref, test, border, worker=None, device="cpu", limits=None):
    """Worst normalized error across all active gates. Values above one fail."""
    thresholds = DEFAULT_LIMITS[model].copy()
    if limits:
        if limits.keys() - thresholds.keys():
            raise ValueError("unknown geometry limit")
        thresholds.update(limits)
    if (
        any(not math.isfinite(t) or t < 0 for t in thresholds.values())
        or thresholds["min_dice"] > 1
    ):
        raise ValueError("invalid geometry limit")
    if ref.shape != test.shape:
        raise ValueError("map shape mismatch")
    a, b = (_core(model, m, border) for m in (ref, test))
    result = metrics(model, ref, test, border)
    errors = {}
    violations = []

    def gate(key, value, suffix=""):
        if value is None:
            return  # Neither mask contains foreground or no edge exists.
        bound = thresholds[key]
        if key == "min_dice":
            value, bound = 1 - value, 1 - bound
        errors[key + suffix] = float(value / max(bound, 1e-12))
        if value > bound:
            violations.append(key + suffix)

    if model == "qual":
        gate("max_probability_mae", result["probability_mae"])
        pairs = zip(
            _ridge(worker, device, ref, border),
            _ridge(worker, device, test, border),
            strict=True,
        )
        result["ridge"] = []
        for i, (x, y) in enumerate(pairs):
            node = _nodes(x, y)
            result["ridge"].append(node)
            suffix = f"[{i}]"
            gate("min_dice", result["dice_by_family"][i], suffix)
            gate("max_node_change", node["count_change"], suffix)
            gate("max_unmatched", node["unmatched_fraction"], suffix)
            gate("max_node_median", node.get("median_samples"), suffix)
            gate("max_axis_median", node.get("axis_median_deg"), suffix)
    else:
        gate("min_dice", result["band_dice"])
        mask = a[0] >= 0
        if mask.any():
            theta, missing = _angles(
                a[2:, mask].T.astype(float), b[2:, mask].T.astype(float)
            )
            if missing:
                violations.append("undefined_normals")
                errors["undefined_normals"] = 1 + missing / int(mask.sum())
            result["axis_p95_deg"] = (
                float(np.quantile(theta, 0.95)) if theta.size else None
            )
            result["new_jump_fraction"] = _new_jumps(a, b)
            gate("max_phase_mae", result["phase_mae_turns"])
            gate("max_level_change", result["level_change_fraction"])
            gate("max_axis_median", result["axis_median_deg"])
            gate("max_axis_p95", result["axis_p95_deg"])
            gate("max_discontinuity", result["new_jump_fraction"])
        for name, region in _regions(ref, test, border):
            result[name] = region
            suffix = f"[{name}]"
            gate("min_dice", region["band_dice"], suffix)
            if region["reference_voxels"]:
                if region["undefined_normals"]:
                    violations.append("undefined_normals" + suffix)
                    errors["undefined_normals" + suffix] = (
                        1 + region["undefined_normals"] / region["reference_voxels"]
                    )
                for key, value in (
                    ("max_phase_mae", "phase_mae_turns"),
                    ("max_gradient_mae", "gradient_mae_turns_per_sample"),
                    ("max_level_change", "level_change_fraction"),
                    ("max_axis_median", "axis_median_deg"),
                    ("max_axis_p95", "axis_p95_deg"),
                    ("max_discontinuity", "new_jump_fraction"),
                ):
                    gate(key, region[value], suffix)
    return {
        "passed": not violations,
        "penalty": max(errors.values(), default=0.0),
        "risk": risk(model, test, border, worker, device),
        "risk_metric": RISK_METRIC[model],
        "metrics": result,
        "violations": violations,
    }


def _distance(a, b):
    """Symmetric sampled Hausdorff, never treating an absent product as zero error."""
    if not len(a) or not len(b):
        return {
            "reference_samples": len(a),
            "candidate_samples": len(b),
            "hausdorff_p95": None,
            "hausdorff_max": None,
        }
    d = [_nearest(x, y)[0] for x, y in ((a, b), (b, a))]
    return {
        "reference_samples": len(a),
        "candidate_samples": len(b),
        "hausdorff_p95": max(float(np.quantile(x, 0.95)) for x in d),
        "hausdorff_max": max(float(x.max()) for x in d),
    }


def _fibres(path):
    groups = [[], []]
    with Path(path).open("rb") as f:
        if f.read(8) != b"SPZFIBR1":
            raise ValueError("expected a native fibres.bin file")
        size = Path(path).stat().st_size
        while header := f.read(5):
            if len(header) != 5:
                raise ValueError("short fibre header")
            family, count = struct.unpack("<BI", header)
            if family > 1 or count < 2 or 12 * count > size - f.tell():
                raise ValueError("invalid fibre record")
            xyz = np.frombuffer(f.read(12 * count), "<f4").reshape(count, 3)
            if not np.isfinite(xyz).all():
                raise ValueError("nonfinite fibre")
            groups[family].append(xyz.astype(float))
    return groups


def _broken_links(source, target):
    """Fraction of adjacent samples whose nearest matches change trace or exceed one sample."""
    if not source:
        return None
    if not target:
        return 1.0
    distances, idx = _nearest(np.concatenate(source), np.concatenate(target))
    labels = np.repeat(np.arange(len(target)), [len(t) for t in target])[idx]
    links = np.ones(len(idx) - 1, dtype=bool)
    links[np.cumsum([len(t) for t in source])[:-1] - 1] = False
    broken = (labels[1:] != labels[:-1]) | (distances[1:] > 1) | (distances[:-1] > 1)
    return float(broken[links].mean())


def _trace_comparison(ref, test):
    result = []
    for a, b in zip(_fibres(ref), _fibres(test), strict=True):
        la, lb = [
            sum(float(np.linalg.norm(np.diff(t, axis=0), axis=1).sum()) for t in group)
            for group in (a, b)
        ]
        distance = _distance(
            *(np.concatenate(g) if g else np.empty((0, 3)) for g in (a, b))
        )
        result.append(
            dict(
                **distance,
                broken_link_fraction=_broken_links(a, b),
                merged_link_fraction=_broken_links(b, a),
                reference_length=la,
                candidate_length=lb,
                reference_traces=len(a),
                candidate_traces=len(b),
                length_loss_fraction=max(0.0, 1 - lb / la) if la else None,
                excess_trace_fraction=max(0.0, len(b) / len(a) - 1) if a else None,
            )
        )
    return result


def _mesh(archive, uv):
    dim = 2 if uv else 3
    xyz = np.asarray(archive["uv" if uv else "vertices_xyz"], dtype=float)
    faces = archive["faces"]
    if (
        xyz.ndim != 2
        or xyz.shape[1] != dim
        or not np.isfinite(xyz).all()
        or faces.ndim != 2
        or faces.shape[1] != 3
        or not faces.size
        or faces.dtype.kind not in "iu"
        or faces.min() < 0
        or faces.max() >= len(xyz)
    ):
        raise ValueError("invalid mesh")
    edges = np.concatenate([faces[:, i] for i in ([0, 1], [1, 2], [0, 2])])
    unique, counts = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)
    p, q, r = xyz[faces].transpose(1, 0, 2)
    a, b = q - p, r - p
    if uv:
        cross = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
        area = np.abs(cross) / 2
    else:
        area = np.linalg.norm(np.cross(a, b), axis=1) / 2
    topology = {
        "vertices": len(xyz),
        "faces": len(faces),
        "edges": len(unique),
        "euler": len(xyz) - len(unique) + len(faces),
        "boundary_edges": int((counts == 1).sum()),
        "nonmanifold_edges": int((counts > 2).sum()),
        "zero_area_faces": int((area == 0).sum()),
    }
    if uv:
        topology["negative_orientation_faces"] = int((cross < 0).sum())
    return xyz, topology, float(area.sum())


def compare_products(kind, reference, candidate):
    """Compare a matched pair of native exports in the same frame and units."""
    if kind == "fibres":
        return {"families": _trace_comparison(reference, candidate)}
    if kind == "field":
        a, b = [
            np.load(p, allow_pickle=False, mmap_mode="r")
            for p in (reference, candidate)
        ]
        if a.shape != b.shape or a.ndim != 3:
            raise ValueError("expected equal ZYX field grids")
        changed = present = lost = gained = large = 0
        peak = peak_changed = 0.0
        error = 0.0
        for x, y in zip(a, b, strict=True):
            u, v = np.isfinite(x), np.isfinite(y)
            valid = u & v
            present += int(valid.sum())
            lost += int((u & ~v).sum())
            gained += int((v & ~u).sum())
            delta = np.abs(x[valid].astype(float) - y[valid])
            flips = np.rint(x[valid]) != np.rint(y[valid])
            error += float(delta.sum())
            changed += int(flips.sum())
            large += int((delta > 0.5).sum())
            peak = max(peak, float(delta.max(initial=0)))
            peak_changed = max(peak_changed, float(delta[flips].max(initial=0)))
        return {
            "common_voxels": present,
            "level_changes": changed,
            "max_abs_turns": peak if present else None,
            "max_rounded_change_turns": peak_changed if changed else None,
            "half_turn_exceedances": large,
            "lost_voxels": lost,
            "gained_voxels": gained,
            "mae_turns": error / present if present else None,
            "level_change_fraction": changed / present if present else None,
        }
    with (
        np.load(reference, allow_pickle=False) as a,
        np.load(candidate, allow_pickle=False) as b,
    ):
        if kind in ("mesh", "uv"):
            x, tx, ax = _mesh(a, kind == "uv")
            y, ty, ay = _mesh(b, kind == "uv")
            return dict(
                **_distance(x, y),
                reference_topology=tx,
                candidate_topology=ty,
                reference_area=ax,
                candidate_area=ay,
                topology_counts_equal=tx == ty,
            )
        if kind != "grid":
            raise ValueError("unknown product")
        for key in ("uv_origin", "pitch"):
            if (key in a or key in b) and (
                key not in a or key not in b or not np.array_equal(a[key], b[key])
            ):
                raise ValueError("surface grid alignment differs")
        x, y = a["points_xyz"], b["points_xyz"]
        u, v = a["valid"].astype(bool), b["valid"].astype(bool)
        if (
            u.ndim != 2
            or u.shape != v.shape
            or x.shape != y.shape
            or x.shape != u.shape + (3,)
        ):
            raise ValueError("expected aligned grid.npz rasters")
        if not np.isfinite(x[u]).all() or not np.isfinite(y[v]).all():
            raise ValueError("invalid raster coordinates")
        common = u & v
        d = np.linalg.norm(x[common].astype(float) - y[common], axis=1)
        return dict(
            **_distance(x[u], y[v]),
            coverage_dice=dice(u, v),
            paired_median=float(np.median(d)) if len(d) else None,
            paired_p95=float(np.quantile(d, 0.95)) if len(d) else None,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("product", choices=["fibres", "field", "mesh", "uv", "grid"])
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    print(
        json.dumps(
            compare_products(args.product, args.reference, args.candidate),
            allow_nan=False,
            indent=2,
        )
    )
