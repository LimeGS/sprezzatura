"""Per-window Fiber9Q diagnostics in the 9 µm lattice.

Only the two family probabilities enter the original native Qual benchmark.
The centre, direction, offset and affinity heads have separate checks. A
map-only result or a set of empty comparisons cannot qualify a profile.
"""

import numpy as np
import quant_geometry as qual
from scipy import ndimage, special

LIMITS = qual.DEFAULT_LIMITS["qual"]
FAMILIES = ("v", "h")


def _array(value):
    if hasattr(value, "detach"):
        value = value.detach().cpu()
        if value.is_floating_point():
            value = value.float()
        value = value.numpy()
    return np.asarray(value)


def _raw(value):
    x = _array(value).astype(np.float32, copy=False)
    if x.ndim != 5 or x.shape[:2] != (1, 16) or len(set(x.shape[2:])) != 1:
        raise ValueError("expected one [1,16,Z,Y,X] cube")
    if not np.isfinite(x).all():
        raise ValueError("nonfinite logits")
    return x[0]


def _maps(x):
    return special.softmax(x[:3], axis=0)[1:]


def _avg(values):
    return float(values.mean(dtype=np.float64)) if values.size else None


def _quantile(values, p):
    return float(np.quantile(values, p)) if values.size else None


def _angle(a, b):
    # A tangent is an unoriented axis. A missing axis incurs the full 90°.
    a, b = a.astype(float), b.astype(float)
    d = np.linalg.norm(a, axis=0) * np.linalg.norm(b, axis=0)
    cosine = np.abs((a * b).sum(axis=0)) / np.where(d > 0, d, 1)
    return np.degrees(np.arccos(np.minimum(1, cosine)))


def _offset(x, mask):
    return 0.5 * np.tanh(x[7:10, mask])


def _edges(batch, shape):
    # Indices address [six directed channels,Z,Y,X]. Zero signs are padding.
    if "edge_sign" not in batch and "edge_index" not in batch:
        return np.empty(0, np.int64), np.empty(0, np.int8)
    sign, index = (_array(batch[k]) for k in ("edge_sign", "edge_index"))
    if (
        sign.ndim != 2
        or sign.shape[0] != 1
        or sign.shape != index.shape
        or index.dtype.kind not in "iu"
    ):
        raise ValueError("expected a single list of sparse edge indices")
    keep = sign != 0
    i, s = index[keep], sign[keep]
    if (
        (i < 0).any()
        or (i >= 6 * np.prod(shape)).any()
        or not np.isin(s, [-1, 1]).all()
    ):
        raise ValueError("invalid sparse edge")
    return i.astype(np.int64, copy=False), s


def _links(x, p, indices):
    """Count surviving links only when both endpoints are also detected."""
    shape = p.shape[1:]
    channel, start = np.divmod(indices, np.prod(shape))
    axis = channel % 3
    step = np.where(channel < 3, 1, 4)
    stride = np.array([shape[1] * shape[2], shape[2], 1])[axis]
    if np.any(
        (start // stride) % np.asarray(shape)[axis] + step >= np.asarray(shape)[axis]
    ):
        raise ValueError("sparse edge crosses a patch boundary")
    end = start + stride * step
    present = (p.sum(0) + special.expit(x[3]) >= 1).ravel()
    linked = x[10:].ravel()[indices] >= 0
    return linked, linked & present[start] & present[end]


def truth(pred, batch):
    """Sparse human labels only. Unknown cells contribute no negative evidence."""
    x = _raw(pred)
    p = _maps(x)
    y = _array(batch["semantic"])[0]
    centre = _array(batch["centre"])[0].astype(bool)
    if p.shape[1:] != y.shape or centre.shape != y.shape:
        raise ValueError("annotation and prediction shapes differ")
    hit = p.sum(axis=0) >= 0.5
    near = ndimage.maximum_filter(hit, size=3, mode="constant")
    axes = _array(batch["direction_valid"])[0].astype(bool)
    angle = _angle(x[4:7, axes], _array(batch["direction"])[0, :, axes].T)
    valid = _array(batch["offset_valid"])[0].astype(bool)
    shift = np.linalg.norm(
        _offset(x, valid) - _array(batch["offset"])[0, :, valid].T, axis=0
    )
    i, s = _edges(batch, y.shape)
    connected, surviving = _links(x, p, i)
    report = {
        "annotated_voxels": int(centre.sum()),
        "reviewed_voxels": int((y == 0).sum()),
        "reviewed_fpr": _avg(hit[y == 0]),
        "recall_exact": _avg(hit[centre]),
        "recall_1vx": _avg(near[centre]),
        "centre_recall": _avg(x[3, centre] >= 0),
        "predicted_share": _avg(hit),
        "directions": int(axes.sum()),
        "axial_deg": _avg(angle),
        "axial_p95_deg": _quantile(angle, 0.95),
        "offsets": int(valid.sum()),
        "offset_median_samples": _quantile(shift, 0.5),
        "offset_p95_samples": _quantile(shift, 0.95),
        "positive_links": int((s > 0).sum()),
        "negative_links": int((s < 0).sum()),
        "link_recall": _avg(connected[s > 0]),
        "continuity": _avg(surviving[s > 0]),
        "false_bridge_rate": _avg(connected[s < 0]),
    }
    family = p.argmax(axis=0) + 1
    for j, name in enumerate(FAMILIES, 1):
        known = y == j
        report[name + "_voxels"] = int(known.sum())
        report[name + "_given_axis"] = _avg(family[known] == j)
        report[name + "_recall"] = _avg((hit & (family == j))[known])
        report[name + "_qual_recall"] = _avg(p[j - 1, known] >= 0.5)
    v, h = report["v_given_axis"], report["h_given_axis"]
    report["axis_balanced_accuracy"] = (v + h) / 2 if None not in (v, h) else None
    return report


def _topology(a, b):
    """Count 26-connected components and detect splits masked by equal counts."""
    (u, n), (v, m) = (ndimage.label(x, np.ones((3, 3, 3), bool)) for x in (a, b))
    common = a & b
    pairs = np.unique(u[common].astype(np.int64) * (m + 1) + v[common])
    left = np.bincount(pairs // (m + 1), minlength=n + 1)[1:]
    right = np.bincount(pairs % (m + 1), minlength=m + 1)[1:]
    return {
        "reference_components": n,
        "candidate_components": m,
        "splits": int((left > 1).sum()),
        "merges": int((right > 1).sum()),
        "lost": int((left == 0).sum()),
        "added": int((right == 0).sum()),
    }


def _gate(report, key, value, limit):
    if value is None:
        return
    if value > limit:
        report["violations"].append(key)
    report["penalty"] = max(report["penalty"], float(value / limit))


def _map_checks(report, a, b, border):
    edge = np.ones(a.shape[1:], bool)
    edge[(slice(border, -border),) * 3] = False
    for name, mask in (("core", ~edge), ("edge", edge), ("full", Ellipsis)):
        output = report["metrics"][name] = {}
        for f, x, y in zip(FAMILIES, a, b, strict=True):
            u, v = x[mask], y[mask]
            mae = _avg(np.abs(u.astype(float) - v))
            dice = qual.dice(u >= 0.5, v >= 0.5)
            row = output[f] = {
                "probability_mae": mae,
                "dice": dice,
                "reference_voxels": int((u >= 0.5).sum()),
            }
            _gate(
                report,
                f"{name}.{f}.probability_mae",
                mae,
                LIMITS["max_probability_mae"],
            )
            if dice is not None:
                _gate(report, f"{name}.{f}.dice", 1 - dice, 1 - LIMITS["min_dice"])
            if name == "full":
                t = row["topology"] = _topology(u >= 0.5, v >= 0.5)
                # A single bridge can destroy a long trace even if Dice passes.
                if t["splits"] or t["merges"]:
                    _gate(report, f"{f}.connectivity", 1, 0.5)
                _gate(
                    report,
                    f"{f}.component_churn",
                    (t["lost"] + t["added"]) / max(1, t["reference_components"]),
                    LIMITS["max_node_change"],
                )


def _head_checks(report, x, y, batch, ref, test):
    foreground = (np.maximum(ref, test) >= 0.5).any(axis=0)
    axes = foreground.copy()
    if "direction_valid" in batch:
        axes |= _array(batch["direction_valid"])[0].astype(bool)
    u, v = x[4:7, axes], y[4:7, axes]
    # Two undefined axes carry no comparative information.
    keep = (u != 0).any(axis=0) | (v != 0).any(axis=0)
    angle = _angle(u[:, keep], v[:, keep])
    offsets = foreground.copy()
    if "offset_valid" in batch:
        offsets |= _array(batch["offset_valid"])[0].astype(bool)
    delta = np.linalg.norm(_offset(x, offsets) - _offset(y, offsets), axis=0)
    i, s = _edges(batch, foreground.shape)
    a, pa = _links(x, ref, i)
    b, pb = _links(y, test, i)
    centre = special.expit(x[3]), special.expit(y[3])
    heads = report["metrics"]["heads"] = {
        "centre_mae": _avg(np.abs(centre[0] - centre[1])),
        "axis_median_deg": _quantile(angle, 0.5),
        "axis_p95_deg": _quantile(angle, 0.95),
        "offset_median_samples": _quantile(delta, 0.5),
        "offset_p95_samples": _quantile(delta, 0.95),
        "new_breaks": _avg((a & ~b)[s > 0]),
        "lost_continuity": _avg((pa & ~pb)[s > 0]),
        "new_bridges": _avg((~a & b)[s < 0]),
    }
    for key, limit in (
        ("centre_mae", "max_probability_mae"),
        ("axis_median_deg", "max_axis_median"),
        ("offset_median_samples", "max_node_median"),
        ("new_breaks", "max_unmatched"),
        ("new_bridges", "max_unmatched"),
        ("lost_continuity", "max_unmatched"),
    ):
        _gate(report, key, heads[key], LIMITS[limit])


def compare(ref, pred, batch, *, worker=None, device="cpu", border=8):
    """Run the unchanged native benchmark, then apply additional Fiber9Q gates."""
    x, y = _raw(ref), _raw(pred)
    if x.shape != y.shape or border < 8 or 2 * border >= x.shape[-1]:
        raise ValueError("need aligned Qual cubes with border >= 8 and nonempty core")
    a, b = _maps(x), _maps(y)
    if worker is None:
        report = {
            "metrics": qual.metrics("qual", a, b, border),
            "risk": qual.risk("qual", b, border),
            "risk_metric": "map-only",
            "penalty": 0.0,
            "violations": [],
        }
    else:
        report = qual.evaluate("qual", a, b, border, worker, device)
    _map_checks(report, a, b, border)
    _head_checks(report, x, y, batch, a, b)
    report["maps_passed"] = not report["violations"]
    if worker is None:
        report["violations"].append("native_ridge_missing")
    report["passed"] = not report["violations"]
    return report


def overlap(ref_a, pred_a, batch_a, ref_b, pred_b, batch_b):
    """Compare seam changes relative to BF16, in common cube coordinates."""
    wa, wb = batch_a["window"], batch_b["window"]
    if wa["cube"] != wb["cube"] or wa.get("split") != wb.get("split"):
        raise ValueError("overlap requires the same cube and split")
    x, y, u, v = (_raw(z) for z in (ref_a, pred_a, ref_b, pred_b))
    if not x.shape == y.shape == u.shape == v.shape:
        raise ValueError("overlap requires equal patch shapes")
    origins = np.asarray([wa["origin_zyx"], wb["origin_zyx"]])
    if origins.shape != (2, 3) or origins.dtype.kind not in "iu":
        raise ValueError("expected integer ZYX origins")
    size = x.shape[-1] - np.abs(origins[1] - origins[0])
    if np.any(size <= 0) or np.array_equal(*origins):
        raise ValueError("need distinct overlapping windows")
    slices = [
        tuple(map(slice, start, start + size))
        for start in origins.max(axis=0) - origins
    ]
    a, b = (_maps(z[(slice(None), *slices[0])]) for z in (x, y))
    c, d = (_maps(z[(slice(None), *slices[1])]) for z in (u, v))
    report = {"violations": [], "penalty": 0.0, "metrics": {"voxels": int(size.prod())}}
    for f, i in zip(FAMILIES, range(2), strict=True):
        reference = (a[i] >= 0.5) != (c[i] >= 0.5)
        candidate = (b[i] >= 0.5) != (d[i] >= 0.5)
        row = report["metrics"][f] = {
            "reference_mae": _avg(np.abs(a[i] - c[i])),
            "candidate_mae": _avg(np.abs(b[i] - d[i])),
            "seam_delta_mae": _avg(np.abs((b[i] - d[i]) - (a[i] - c[i]))),
            "new_disagreements": _avg(candidate & ~reference),
        }
        _gate(
            report,
            f"{f}.seam_delta_mae",
            row["seam_delta_mae"],
            LIMITS["max_probability_mae"],
        )
        _gate(
            report,
            f"{f}.new_disagreements",
            row["new_disagreements"],
            LIMITS["max_unmatched"],
        )
    report["passed"] = not report["violations"]
    return report


def summarize(reports, overlaps):
    """Every tested window and pair must pass. Never average away a failure."""
    reports, overlaps = list(reports), list(overlaps)
    errors = [
        f"{name}[{i}].{key}"
        for name, rows in (("window", reports), ("overlap", overlaps))
        for i, report in enumerate(rows)
        for key in (report["violations"] or ([] if report["passed"] else ["failed"]))
    ]
    if not reports or not overlaps:
        errors.append("missing_windows_or_overlaps")
    for i, f in enumerate(FAMILIES):
        if not any(r["metrics"]["core"][f]["reference_voxels"] for r in reports):
            errors.append(f"{f}.empty_mask")
        if not any(
            row[i]["matched_nodes"]
            for r in reports
            if (row := r["metrics"].get("ridge"))
        ):
            errors.append(f"{f}.no_matched_nodes")
    return {
        "passed": not errors,
        "violations": errors,
        "windows": len(reports),
        "overlaps": len(overlaps),
        "penalty": max((r["penalty"] for r in reports + overlaps), default=0.0),
    }
