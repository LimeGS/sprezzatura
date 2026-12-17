"""Pre-trace S1A diagnostics on matched V/H maps at T=1.

The lattice scores count unique human cells. Continuity integrates the
original 3D polylines inside voxels, with the family of each known run.
This preserves the order and length of separate passages through a cell.
"""

from pathlib import Path

import numpy as np

from . import map_profiles
from . import refine_maps as ref
from .context_report import _write
from .map_models import LABELS

_INTERNAL = ("v2", "b3_6000", "b3_10000")
_LONG_UM = 90.0


def _arcs(row: dict, truth: Path) -> tuple[np.ndarray, ...]:
    """Split at voxel faces. Validation limits each axis to one crossing per edge."""
    points, runs, family = map_profiles._read(row, truth)
    start = np.flatnonzero((runs[:-1] == runs[1:]) & (family[:-1] != 255))
    p = points[start]
    d = points[start + 1] - p
    cell = np.floor(p + 0.5)
    step = np.floor(points[start + 1] + 0.5) - cell
    times = np.ones((len(start), 5))
    times[:, 0] = 0
    np.divide(cell + step * 0.5 - p, d, out=times[:, 1:4], where=step != 0)
    times.sort(axis=1)
    length = (
        np.diff(times) * (row["voxel_size_um"] * np.linalg.norm(d, axis=1))[:, None]
    )
    i, j = np.nonzero(length > 0)
    if not len(i):
        raise ValueError("Expected positive human arc length")
    t = (times[i, j] + times[i, j + 1]) * 0.5
    zyx = np.floor(p[i] + d[i] * t[:, None] + 0.5).astype(np.int32)
    ids = runs[start[i]]
    # Coalesce adjacent intervals only within one continuous native run.
    change = (ids[1:] != ids[:-1]) | np.any(zyx[1:] != zyx[:-1], axis=1)
    keep = np.r_[0, 1 + np.flatnonzero(change)]
    return (
        zyx[keep],
        family[start[i[keep]]],
        ids[keep],
        np.add.reduceat(length[i, j], keep),
    )


def _gaps(model: str, ids: np.ndarray, length: np.ndarray, hits: np.ndarray) -> dict:
    change = (ids[1:] != ids[:-1]) | (hits[1:] != hits[:-1])
    starts = np.r_[0, 1 + np.flatnonzero(change)]
    spans = np.add.reduceat(length, starts)
    covered = np.where(hits[starts], spans, 0.0)
    gaps = np.where(hits[starts], 0.0, spans)
    runs = ids[starts]
    first = np.r_[0, 1 + np.flatnonzero(runs[1:] != runs[:-1])]
    return {
        "model": model,
        "runs": len(first),
        "length_um": float(length.sum()),
        "covered_um": float(covered.sum()),
        "continuous_um": float(np.maximum.reduceat(covered, first).sum()),
        "long_gap_um": float(gaps[gaps >= _LONG_UM].sum()),
        "sum_longest_gap_um": float(np.maximum.reduceat(gaps, first).sum()),
        "max_gap_um": float(gaps.max()),
    }


def _paired(
    model: str, hits: np.ndarray, bases: dict[str, np.ndarray], oracle: np.ndarray
) -> list[dict]:
    reference = bases["v2"]
    # An internal model is unique when both other internal checkpoints miss.
    # All external candidates are compared with the union of the three.
    other = (
        np.logical_or.reduce([bases[k] for k in _INTERNAL if k != model])
        if model in _INTERNAL
        else oracle
    )
    rows = []
    for tol in (0, 1):
        a, b = reference[:, tol], hits[:, tol]
        rows.append(
            {
                "model": model,
                "tolerance": tol,
                "support": len(a),
                "both": int(np.count_nonzero(a & b)),
                "v2_only": int(np.count_nonzero(a & ~b)),
                "model_only": int(np.count_nonzero(~a & b)),
                "neither": int(np.count_nonzero(~a & ~b)),
                "unique": int(np.count_nonzero(b & ~other[:, tol])),
            }
        )
    return rows


def _patterns(top: dict[str, np.ndarray]) -> list[dict]:
    """Count all hit combinations of the four checkpoints, including no hits."""
    names = (*_INTERNAL, "qual")
    keys = np.zeros_like(top["v2"], dtype=np.uint8)
    for i, name in enumerate(names):
        keys |= top[name].astype(np.uint8) << i
    rows = []
    for tol, column in enumerate(keys.T):
        for bits, n in enumerate(np.bincount(column, minlength=16)):
            pattern = {name: (bits >> i) & 1 for i, name in enumerate(names)}
            rows.append({"tolerance": tol, **pattern, "count": int(n)})
    return rows


def _scores(kind: str, counts: dict) -> dict:
    r = counts.copy()
    if kind == "gaps":
        r["mean_longest_gap_um"] = r["sum_longest_gap_um"] / r["runs"]
        for metric in ("covered", "continuous", "long_gap"):
            # Grouped arc sums and the direct total differ by roundoff.
            r[metric + "_fraction"] = min(1.0, r[metric + "_um"] / r["length_um"])
    elif kind == "density":
        for metric in ("exact", "near"):
            r[metric] = r[metric + "_count"] / r["support"] if r["support"] else None
    return r


def measure(row: dict, truth: Path, paths: dict[str, Path]) -> dict:
    """Measure one cube. Retain sparse top-decile hits across candidates only."""
    if not set(LABELS) <= paths.keys() or "oracle" in paths:
        raise ValueError("Missing base maps or reserved model name")
    zyx, family = ref.annotated_cells(row, truth)
    if not len(family):
        raise ValueError("Expected known-family human cells")
    arc, f, ids, length = _arcs(row, truth)
    near = ref._neighbours(np.concatenate((zyx, arc)), row["shape"])
    targets = np.concatenate((family, f))
    n = len(family)
    density, gaps, top = [], [], {}
    for model, path in paths.items():
        # One full-volume partition locates all three cutoffs. The prediction
        # array and the mask can be released before the next model is opened.
        p, correct, cuts = ref._read(path, row["shape"], near, targets)
        for budget, (cutoff, size) in zip(
            ref._BUDGETS, cuts[len(ref._THRESHOLDS) :], strict=True
        ):
            mask, tied = ref._mask(p, cutoff, size)
            valid = mask[near[:n]] & correct[:n]
            hits = np.column_stack((valid[:, 0], valid.any(axis=1)))
            if budget == 10:
                top[model] = hits
                ok = (mask[near[n:]] & correct[n:]).any(axis=1)
                gaps.append(_scores("gaps", _gaps(model, ids, length, ok)))
            del mask
            for j, name in enumerate(ref._FAMILIES):
                group = hits if not j else hits[family == j]
                exact, nearby = group.sum(axis=0).tolist()
                density.append(
                    _scores(
                        "density",
                        {
                            "model": model,
                            "budget": budget,
                            "family": name,
                            "support": len(group),
                            "exact_count": exact,
                            "near_count": nearby,
                            "positive": size,
                            "voxels": p.size,
                            "tied": int(tied),
                        },
                    )
                )
        del p, correct
    oracle = np.logical_or.reduce([top[k] for k in _INTERNAL])
    paired = [r for key, hits in top.items() for r in _paired(key, hits, top, oracle)]
    paired.extend(_paired("oracle", oracle, top, oracle))
    return {
        "id": row["id"],
        "density": density,
        "gaps": gaps,
        "complementarity": paired,
        "patterns": _patterns(top),
    }


_FIELDS = {
    "patterns": (("tolerance", *_INTERNAL, "qual"), ("count",)),
    "density": (
        ("model", "budget", "family"),
        ("support", "exact_count", "near_count", "positive", "voxels", "tied"),
    ),
    "gaps": (
        ("model",),
        (
            "runs",
            "length_um",
            "covered_um",
            "continuous_um",
            "long_gap_um",
            "sum_longest_gap_um",
            "max_gap_um",
        ),
    ),
    "complementarity": (
        ("model", "tolerance"),
        ("support", "both", "v2_only", "model_only", "neither", "unique"),
    ),
}


def aggregate(docs: list[dict]) -> dict:
    """Micro-average by cell, length or run across distinct validation cubes."""
    if not docs or len({d["id"] for d in docs}) != len(docs):
        raise ValueError("Expected distinct diagnostic cubes")
    summary = {
        "cubes": docs,
        "protocol": {
            "patterns": "Top 10% joint counts across the four checkpoints. One indicates a correct-family hit.",
            "density": "T=1. Per-cube Top 5/10/20% on V+H. Break ties by flat ZYX. Equal channels abstain.",
            "support": "Unique cells of known V/H. Near adds six axial neighbours to the centre.",
            "gaps": "Top 10%, near. Intersect each known-family 3D run with cells, retaining its family at crossings. Never join parents.",
            "continuous_fraction": "Sum of the longest covered interval per run divided by the total human length.",
            "long_gap_fraction": f"Fraction of total human length in uncovered intervals of at least {_LONG_UM:g} µm.",
            "complementarity": "Top 10%, tolerance in voxels, paired against V2. Oracle is the union of the three internal hit sets. It has no common density budget.",
            "unique": "Hits missed by all other internal checkpoints. Qual is external and never contributes to the oracle.",
        },
    }
    for kind, (keys, fields) in _FIELDS.items():
        pooled = []
        for rows in zip(*(d[kind] for d in docs), strict=True):
            labels = {k: rows[0][k] for k in keys}
            if any(r[k] != v for r in rows for k, v in labels.items()):
                raise ValueError("Mismatched map diagnostics")
            counts = {
                k: (max if k == "max_gap_um" else sum)(r[k] for r in rows)
                for k in fields
            }
            pooled.append(_scores(kind, {**labels, **counts}))
        summary[kind] = pooled
    return summary


def _label(key: str) -> str:
    if key in LABELS:
        return LABELS[key]
    if key == "oracle":
        return "Unión interna"
    name, _, mode = key.partition("_")
    return (
        name
        + " · "
        + {"prob": "Prob.", "logit": "Logit", "rank": "Rango"}.get(mode, mode)
    )


def _table(
    dest: Path,
    title: str,
    note: str,
    models: list[str],
    headers: list[str],
    values: list[list],
    lower: int = 0,
) -> None:
    from .map_charts import _INK, _panel, _save

    fig = _panel(
        title,
        note
        + (
            "\nEl verde se intensifica a medida que se reducen los huecos o aumenta la cobertura de cada columna."
            if lower
            else "\nEl verde se intensifica a medida que aumenta el valor de cada columna. El guion indica que falta soporte."
        ),
    )
    ax = fig.add_axes([0.16, 0.145, 0.81, 0.64])
    matrix = np.array(values, dtype=float)
    colors = np.ones((*matrix.shape, 3))
    for j, col in enumerate(matrix.T):
        valid = np.isfinite(col)
        for i, value in enumerate(col):
            label = f"{value:.2f}".replace(".", ",") if np.isfinite(value) else "—"
            ax.text(j, i, label, ha="center", va="center", color=_INK, fontsize=10)
        if not valid.any():
            continue
        signed = col[valid] * (-1 if j < lower else 1)
        span = np.ptp(signed)
        intensity = (signed - signed.min()) / span if span else np.zeros_like(signed)
        colors[valid, j] -= (0.12 + 0.88 * intensity[:, None]) * np.array(
            [0.78, 0.37, 0.41]
        )
    ax.imshow(colors, aspect="auto", interpolation="nearest")
    ax.set_xticks(
        np.arange(len(headers)), headers, color=_INK, fontsize=10, weight="bold"
    )
    ax.xaxis.tick_top()
    ax.set_yticks(np.arange(len(models)), [_label(k) for k in models], color=_INK)
    ax.tick_params(length=0, pad=8)
    for i in range(len(models) - 1):
        ax.axhline(
            i + 0.5,
            color="white",
            lw=2.7
            if models[i + 1].endswith("_prob") or models[i + 1] == "oracle"
            else 0.6,
        )
    for i in range(len(headers) - 1):
        ax.axvline(i + 0.5, color="white", lw=1.4)
    ax.spines[:].set_visible(False)
    _save(fig, dest)


def plot(dest: Path, summary: dict) -> None:
    """Publish pooled and per-cube counts beside three Spanish comparison panels."""
    dest.mkdir(parents=True, exist_ok=True)
    for kind in _FIELDS:
        _write(
            dest / (kind + ".csv"),
            [
                {"cube": d.get("id", "S1A"), **r}
                for d in [summary, *summary["cubes"]]
                for r in d[kind]
            ],
        )
    models = [r["model"] for r in summary["gaps"]]
    density = {(r["model"], r["family"], r["budget"]): r for r in summary["density"]}
    groups = [
        ("all", 5, "5 %"),
        ("all", 10, "10 %"),
        ("all", 20, "20 %"),
        ("v", 10, "10 % V"),
        ("h", 10, "10 % H"),
    ]
    _table(
        dest / "density.png",
        "Aciertos de familia a igual volumen seleccionado",
        "Porcentaje de celdas humanas con familia correcta. Cada cubo aporta su propio Top 5, 10 o 20 %. La tolerancia de 1 vóxel incluye los seis vecinos axiales.",
        models,
        [
            f"Top {name}\n{label}"
            for _, _, name in groups
            for label in ("Exacto", "≤ 1 vóxel")
        ],
        [
            [
                100 * r[k] if r[k] is not None else None
                for f, b, _ in groups
                for r in [density[m, f, b]]
                for k in ("exact", "near")
            ]
            for m in models
        ],
    )
    _table(
        dest / "gaps.png",
        "Continuidad del mapa sobre las fibras humanas",
        "Top 10 % con tolerancia de 1 vóxel. Las tres últimas columnas dividen longitudes por el total anotado. La última suma el mayor tramo cubierto de cada recorrido.",
        models,
        [
            "Mayor hueco medio\npor recorrido (µm)",
            "Mayor hueco\nglobal (µm)",
            "Longitud en huecos\nde ≥ 90 µm (%)",
            "Longitud\ncubierta (%)",
            "Tramo continuo\npor recorrido (%)",
        ],
        [
            [
                r["mean_longest_gap_um"],
                r["max_gap_um"],
                100 * r["long_gap_fraction"],
                100 * r["covered_fraction"],
                100 * r["continuous_fraction"],
            ]
            for r in summary["gaps"]
        ],
        lower=3,
    )
    paired = {(r["model"], r["tolerance"]): r for r in summary["complementarity"]}
    others = [*models, "oracle"]
    rows = []
    for model in others:
        cells = []
        for tol in (0, 1):
            r = paired[model, tol]
            a, b = r["v2_only"], r["model_only"]
            cells.extend(100 * x / r["support"] for x in (-a, b, b - a, r["unique"]))
        rows.append(cells)
    _table(
        dest / "complementarity.png",
        "Aciertos ganados y perdidos frente a V2-6000",
        "Top 10 % por cubo en puntos porcentuales. Los exclusivos faltan en los demás modelos internos. La unión de V2 y ambos B3 puede exceder el presupuesto.",
        others,
        [
            f"{name}\n{col}"
            for name in ("Exacto", "≤ 1 vóxel")
            for col in ("Pérdidas", "Ganancias", "Balance", "Exclusivos")
        ],
        rows,
    )
