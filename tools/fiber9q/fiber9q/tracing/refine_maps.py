"""Paired presence maps on the human S1A skeleton before ridge extraction.

Thresholds and density budgets apply to p(V) + p(H). V/H recall requires
the larger probability to match the annotated family. Equal channels
abstain. Only occupied cells with a known family enter the denominators.
Full-volume density and map agreement do not imply human specificity.
"""

import math
import struct
from pathlib import Path

import numpy as np
from fiber9.data import _skeleton, _validate
from fiber9.prepare import atomic, save_json

from .context_report import _write

_THRESHOLDS = (0.25, 0.5, 0.75)
_BUDGETS = (5, 10, 20)
_SETTINGS = [("threshold", t) for t in _THRESHOLDS] + [
    ("density", t / 100) for t in _BUDGETS
]
_METRICS = ("recall", "recall_1vx", "family_recall", "family_recall_1vx")
_MODELS = ("v2", "qual")
_FAMILIES = ("all", "v", "h")


def annotated_cells(row: dict, truth: Path) -> tuple[np.ndarray, np.ndarray]:
    """Rasterize native XYZ runs on the training lattice. Return unique ZYX and V/H."""
    shape, counts = row["shape"], row["counts"]
    if (
        (row["scroll"], row["split"], row["voxel_size_um"]) != ("s1a", "validation", 9)
        or len(shape) != 3
        or not all(type(n) is int and 2 <= n <= 512 for n in shape)
    ):
        raise ValueError("Expected 9 µm S1A validation geometry")
    runs, n = counts["instances"], counts["points"]
    if not 0 < runs <= n // 2 or truth.stat().st_size != 4 + 12 * (runs + n):
        raise ValueError("Unexpected annotation size")
    raw = truth.read_bytes()
    if struct.unpack_from("<I", raw)[0] != runs:
        raise ValueError("Unexpected annotation run count")
    points = np.empty((n, 3), np.float32)
    instances = np.empty(n, np.int32)
    parents = np.empty(n, np.int32)
    families = np.empty(n, np.uint8)
    pos, start = 4, 0
    for i in range(runs):
        family, parent, length = struct.unpack_from("<IiI", raw, pos)
        pos += 12
        stop = start + length
        if length < 2 or stop > n or family not in (1, 2, 255):
            raise ValueError("Invalid human run")
        xyz = np.frombuffer(raw, "<f4", length * 3, pos).reshape(length, 3)
        points[start:stop] = xyz[:, ::-1]
        instances[start:stop] = i + 1
        parents[start:stop] = parent
        families[start:stop] = family
        pos += length * 12
        start = stop
    if start != n or pos != len(raw):
        raise ValueError("Invalid human point count")
    _validate(points, instances, families, parents, shape)
    cells = _skeleton(points, instances, families, parents, shape)
    keep = cells["family"] != 255
    return cells["v"][keep], cells["family"][keep]


def _neighbours(zyx, shape):
    # Centre first. Replicating a boundary voxel preserves the maximum.
    strides = np.array([shape[1] * shape[2], shape[2], 1], dtype=np.int32)
    centre = zyx @ strides
    ids = [centre]
    for axis, stride in enumerate(strides):
        ids.extend(
            (
                centre - stride * (zyx[:, axis] > 0),
                centre + stride * (zyx[:, axis] < shape[axis] - 1),
            )
        )
    return np.column_stack(ids)


def _read(path, shape, neighbours, family):
    n = math.prod(shape)
    if path.stat().st_size != 8 * n:
        raise ValueError("Expected two float32 probability volumes")
    maps = np.memmap(path, dtype="<f4", shape=(2, n), mode="r")
    if not (maps.min() >= 0 and maps.max() <= 1):
        raise ValueError("Invalid presence probabilities")
    v, h = maps
    correct = np.where(
        family[:, None] == 1,
        v[neighbours] > h[neighbours],
        h[neighbours] > v[neighbours],
    )
    p = v + h
    if p.max() > 1.00001:
        raise ValueError("Inconsistent V/H probabilities")
    # Use an in-place selection on one disposable float32 array, not a full
    # int64 argsort. The cutoffs depend on the volume alone, never on truth.
    sizes = [max(1, n * k // 100) for k in _BUDGETS]
    work = p.copy()
    work.partition(sorted({n - size for size in sizes}))
    cuts = [(t, None) for t in _THRESHOLDS] + [
        (float(work[n - size]), size) for size in sizes
    ]
    return p, correct, cuts


def _mask(p, cutoff, budget):
    if budget is None:
        return p >= cutoff, 0
    mask = p > cutoff
    need = budget - np.count_nonzero(mask)
    # Resolve cutoff ties in flat ZYX order. Chunk even an all-equal volume.
    tied = 0
    for lo in range(0, p.size, 1 << 20):
        tie = p[lo : lo + (1 << 20)] == cutoff
        count = np.count_nonzero(tie)
        tied += count
        if count and need:
            take = min(need, count)
            mask[lo + np.flatnonzero(tie)[:take]] = True
            need -= take
    if need or np.count_nonzero(mask) != budget:
        raise ValueError("Unmatched map density")
    return mask, tied


def _sum_abs_error(left, right):
    # Bound the temporary even for the largest original cube.
    return math.fsum(
        np.abs(left[i : i + (1 << 20)] - right[i : i + (1 << 20)]).sum(dtype=np.float64)
        for i in range(0, len(left), 1 << 20)
    )


def compare_cube(row: dict, v2: Path, qual: Path, truth: Path) -> dict:
    """Compare two stitched [V,H] maps, one prediction per original CT voxel."""
    zyx, family = annotated_cells(row, truth)
    near = _neighbours(zyx, row["shape"])
    models = [_read(path, row["shape"], near, family) for path in (v2, qual)]
    n = math.prod(row["shape"])
    channels = [
        np.memmap(path, dtype="<f4", shape=(2, n), mode="r") for path in (v2, qual)
    ]
    result = {
        "id": row["id"],
        "shape": row["shape"],
        "voxels": n,
        "counts": [],
        "sum_abs_error": _sum_abs_error(models[0][0], models[1][0]),
        "sum_abs_error_v": _sum_abs_error(channels[0][0], channels[1][0]),
        "sum_abs_error_h": _sum_abs_error(channels[0][1], channels[1][1]),
    }
    del channels
    for k, (mode, value) in enumerate(_SETTINGS):
        counts = {"mode": mode, "value": value}
        first = None
        for model, (p, correct, cuts) in zip(_MODELS, models, strict=True):
            cutoff, budget = cuts[k]
            mask, tied = _mask(p, cutoff, budget)
            if first is None:
                first = mask
            else:
                counts["intersection"] = int(np.count_nonzero(first & mask))
            hits = mask[near]
            same = hits & correct
            fields = np.column_stack((hits[:, 0], hits.any(1), same[:, 0], same.any(1)))
            counts[model] = {
                "positive": int(np.count_nonzero(mask)),
                "cutoff": cutoff,
                "tied": int(tied),
            }
            for j, name in enumerate(_FAMILIES):
                selected = fields if not j else fields[family == j]
                counts[model][name] = {
                    "support": len(selected),
                    **dict(zip(_METRICS, selected.sum(0).tolist(), strict=True)),
                }
            del mask
        result["counts"].append(counts)
    return result


def _pooled(records):
    n = sum(r["voxels"] for r in records)
    mae = {
        "map_mae" + suffix: math.fsum(r["sum_abs_error" + suffix] for r in records) / n
        for suffix in ("", "_v", "_h")
    }
    rows = []
    for k, (mode, value) in enumerate(_SETTINGS):
        group = [r["counts"][k] for r in records]
        if any((r["mode"], r["value"]) != (mode, value) for r in group):
            raise ValueError("Inconsistent map comparison settings")
        if mode == "density" and any(
            r["v2"]["positive"] != r["qual"]["positive"] for r in group
        ):
            raise ValueError("Unmatched foreground budgets")
        union_sum = sum(r[m]["positive"] for r in group for m in _MODELS)
        both = sum(r["intersection"] for r in group)
        for family in _FAMILIES:
            if any(
                r["v2"][family]["support"] != r["qual"][family]["support"]
                for r in group
            ):
                raise ValueError("Unmatched human support")
            support = sum(r["v2"][family]["support"] for r in group)
            row = {
                "mode": mode,
                "value": value,
                "family": family,
                "support": support,
                "voxels": n,
                **mae,
                "map_dice": 2 * both / union_sum if union_sum else None,
            }
            for model in _MODELS:
                row[f"{model}_density"] = sum(r[model]["positive"] for r in group) / n
                row[f"{model}_tie_share"] = sum(r[model]["tied"] for r in group) / n
                for metric in _METRICS:
                    total = sum(r[model][family][metric] for r in group)
                    row[f"{model}_{metric}"] = total / support if support else None
            for metric in _METRICS:
                row[f"delta_{metric}_pp"] = (
                    100 * (row[f"v2_{metric}"] - row[f"qual_{metric}"])
                    if support
                    else None
                )
            rows.append(row)
    return rows


def _plot(folder, summary):
    from matplotlib.figure import Figure

    fig = Figure(figsize=(10, 4), dpi=130, layout="constrained")
    fig.suptitle("Presencia por familia a igual densidad · S1A · 9 µm")
    for name, ax in zip(_FAMILIES, fig.subplots(1, 3), strict=True):
        data = [r for r in summary if r["mode"] == "density" and r["family"] == name]
        for model, label, style in (
            ("v2", "Fiber9Q", "o-"),
            ("qual", "Qual V2", "s--"),
        ):
            y = [r[f"{model}_family_recall"] for r in data]
            ax.plot(
                _BUDGETS,
                [100 * x if x is not None else np.nan for x in y],
                style,
                label=label,
            )
        ax.set_title({"all": "Ambas", "v": "Vertical", "h": "Horizontal"}[name])
        ax.set(ylim=(0, 100), xlabel="Densidad (%)", xticks=_BUDGETS)
        if name == "all":
            ax.set_ylabel("Recall exacto de familia (%)")
            ax.legend()
        ax.grid(alpha=0.2)
    with atomic(folder / "presence.png") as path:
        fig.savefig(path, format="png")


def publish_maps(folder: Path, records: list[dict], *, plot: bool = False) -> dict:
    """Pool hit counts across cubes with paired support and publish one comparison."""
    if not records or len({r["id"] for r in records}) != len(records):
        raise ValueError("Expected distinct map pairs")
    rows = _pooled(records)
    doc = {
        "summary": rows,
        "cubes": records,
        "protocol": {
            "score": "p(V)+p(H), family by larger channel, equal channels abstain",
            "support": "Unique known-family 9 µm cells after human skeleton rasterization",
            "tolerance": "1vx includes centre and six axial neighbours in the same cube",
            "density": "Per-cube top fraction by score. Resolve ties in C-order ZYX",
            "delta_pp": "Fiber9Q minus Qual V2",
            "map_dice": "Agreement of foreground masks over all voxels",
            "map_mae": "Mean absolute difference over all voxels for foreground and each probability channel",
        },
    }
    save_json(folder / "presence.json", doc)
    _write(
        folder / "presence.csv",
        [
            {"cube": name, **r}
            for name, group in [("S1A", rows)]
            + [(c["id"], _pooled([c])) for c in records]
            for r in group
        ],
    )
    if plot:
        _plot(folder, rows)
    print("Presencia · S1A · pares Fiber9Q / Qual V2 (%)")
    print(
        "Criterio       Densidad      Recall      Familia    Familia ≤9µm    Δ familia (pp)"
    )
    for r in rows:
        if r["family"] != "all" or not r["support"]:
            continue
        prefix = "P≥" if r["mode"] == "threshold" else "Top "
        pairs = [
            " / ".join(f"{100 * r[m + '_' + k]:4.1f}" for m in _MODELS)
            for k in ("density", "recall", "family_recall", "family_recall_1vx")
        ]
        print(
            f"{prefix + format(r['value'], '.0%'):8}  "
            + "  ".join(pairs)
            + f"   {r['delta_family_recall_pp']:+.2f}"
        )
    print("Las regiones sin anotar se consideran desconocidas.")
    return doc
