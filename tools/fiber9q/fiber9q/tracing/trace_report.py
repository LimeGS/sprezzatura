"""Pool native tracing scores across cubes using physical lengths and event counts."""

import math

_GEOMETRY = ("pitch_um", "tolerance_voxels", "quadrature_max_voxels", "distance_cap_um")
_COUNTS = (
    "truth_runs",
    "predicted_paths",
    "fragments",
    "recovered_runs",
    "fragmented_runs",
    "seam_crossings",
    "seam_survived",
    "merge_eligible_paths",
    "merge_evidence_paths",
)
_LENGTHS = (
    "truth_length_um",
    "predicted_length_um",
    "matched_length_um",
    "longest_length_um",
    "predicted_near_truth_um",
)


def _ratio(n, d):
    return min(1.0, n / d) if d else None


def _harmonic(a, b):
    if a is None or b is None:
        return None
    return 2 * a * b / (a + b) if a + b else 0.0


def _pool(rows):
    for row in rows:
        for field in _COUNTS + _LENGTHS:
            if not math.isfinite(row[field]) or row[field] < 0:
                raise ValueError(f"invalid trace measure {field}")

    totals = {key: sum(row[key] for row in rows) for key in _COUNTS}
    totals.update({key: math.fsum(row[key] for row in rows) for key in _LENGTHS})

    def average(field, support):
        if not totals[support]:
            return None
        # No same-family counterpart makes the uncapped distance undefined.
        # Skipping that cube would reward missing predictions.
        terms = []
        for row in rows:
            if not row[support]:
                continue
            value = row[field]
            if value is None:
                return None
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"invalid trace measure {field}")
            terms.append(value * row[support])
        return math.fsum(terms) / totals[support]

    recall = _ratio(totals["matched_length_um"], totals["truth_length_um"])
    proximity = _ratio(totals["predicted_near_truth_um"], totals["predicted_length_um"])
    forward = average("distance_um", "truth_length_um")
    reverse = average("reverse_distance_um", "predicted_length_um")
    return {
        **totals,
        "skeleton_recall": recall,
        "longest_fraction": _ratio(
            totals["longest_length_um"], totals["truth_length_um"]
        ),
        "fragmentation_rate": _ratio(
            totals["fragmented_runs"], totals["recovered_runs"]
        ),
        "seam_continuity": _ratio(totals["seam_survived"], totals["seam_crossings"]),
        "merge_evidence_rate": _ratio(
            totals["merge_evidence_paths"], totals["merge_eligible_paths"]
        ),
        "axial_deg": average("axial_deg", "matched_length_um"),
        "distance_um": forward,
        "reverse_distance_um": reverse,
        "capped_distance_um": average("capped_distance_um", "truth_length_um"),
        "observed_chamfer_um": (forward + reverse) / 2
        if None not in (forward, reverse)
        else None,
        "observed_centerline_f1": _harmonic(recall, proximity),
        # Sparse human curves do not define reviewed background or dense masks.
        "cldice": None,
        "background_fpr": None,
    }


def summarize(metrics: list[dict]) -> dict:
    """Accumulate f9trace::score outputs for one model under a single geometry."""
    if not metrics:
        raise ValueError("no cubes to summarize")
    geometry = {key: metrics[0][key] for key in _GEOMETRY}
    for key, value in geometry.items():
        if (
            not math.isfinite(value)
            or value <= 0
            or any(m[key] != value for m in metrics)
        ):
            raise ValueError(f"invalid or inconsistent {key}")
    rows = {key: _pool([m[key] for m in metrics]) for key in ("all", "v", "h")}
    return {
        **geometry,
        **rows,
        "excluded_ambiguous_runs": sum(m["excluded_ambiguous_runs"] for m in metrics),
        "balanced_continuity": _harmonic(
            rows["v"]["longest_fraction"], rows["h"]["longest_fraction"]
        ),
    }


def print_table(models: dict[str, dict]) -> str:
    """Return a Spanish leaderboard, preserving missing observations."""

    def descending(value):
        return -value if value is not None else math.inf

    def rank(name):
        score = models[name]
        return (
            descending(score["balanced_continuity"]),
            descending(score["all"]["skeleton_recall"]),
            name,
        )

    def fmt(value, factor=100):
        return "—" if value is None else f"{factor * value:.2f}"

    rows = [
        (
            "Modelo",
            "Bal. %",
            "Recall %",
            "Cont. %",
            "Vert. %",
            "Horiz. %",
            "Ángulo °",
            "Frag. %",
            "Fusión* %",
            "Unión %",
            "Trazado m",
        )
    ]
    for name in sorted(models, key=rank):
        score = models[name]
        all_rows = score["all"]
        rows.append(
            (
                name,
                fmt(score["balanced_continuity"]),
                fmt(all_rows["skeleton_recall"]),
                fmt(all_rows["longest_fraction"]),
                fmt(score["v"]["longest_fraction"]),
                fmt(score["h"]["longest_fraction"]),
                fmt(all_rows["axial_deg"], 1),
                fmt(all_rows["fragmentation_rate"]),
                fmt(all_rows["merge_evidence_rate"]),
                fmt(all_rows["seam_continuity"]),
                fmt(all_rows["predicted_length_um"], 1e-6),
            )
        )
    widths = [max(map(len, col)) for col in zip(*rows)]
    lines = [
        "  ".join(
            value.rjust(w) if i else value.ljust(w)
            for i, (value, w) in enumerate(zip(row, widths))
        )
        for row in rows
    ]
    lines.append(
        "Cont. mide la fracción cubierta por la traza continua más larga en cada tramo humano, ponderada por longitud."
    )
    lines.append(
        "Bal. es la media armónica de la continuidad vertical y horizontal. Unión mide continuidad entre parches."
    )
    lines.append(
        "* Posibles fusiones entre familias en trazas con apoyo humano. El guion indica que faltan datos."
    )
    return "\n".join(lines)
