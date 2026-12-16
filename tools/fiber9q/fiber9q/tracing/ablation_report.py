"""Paired comparisons of tracing variants on the same validation cubes."""

import math
from pathlib import Path

from fiber9.prepare import atomic, save_json

from .context_report import _row, _write, performance
from .trace_report import summarize

_LABELS = {
    "A": "Base",
    "B": "Calibración",
    "C": "Desplazamiento",
    "D": "Dirección",
    "E": "Afinidades",
    "F": "Combinación",
    "G": "Qual V2",
    "H": "Centro",
}
_COUNTERS = ("shifted", "rotated", "affinity_edges", "centre_nodes")
_RATES = {
    "balanced": "balanced_continuity",
    "v": "v_continuity",
    "h": "h_continuity",
    "recall": "skeleton_recall",
    "continuity": "longest_fraction",
    "fragmentation": "fragmentation_rate",
}


def _rows(name, result, validation):
    variant, side = result["variant"], result["side"]
    if variant not in _LABELS or name != f"{variant}@{side}":
        raise ValueError(f"Invalid ablation variant {name}")
    records = result["cubes"]
    if [r["id"] for r in records] != validation:
        raise ValueError("Inconsistent validation cubes")
    meta = {"variant": variant, "min_strength": result["min_strength"]}
    total = _row(name, result, "S1A", result["summary"], result["performance"]) | meta
    cubes = []
    for record in records:
        perf = performance([record], [record["zyx"]], side)
        row = _row(name, result, record["id"], record["metrics"], perf) | meta
        # Peaks and sample counts accrue across the worker's entire session.
        for key in (
            "process_peak_gib",
            "pool_peak_gib",
            "process_peak_bytes",
            "pool_peak_bytes",
            "memory_samples",
            "worker_sessions",
            "sampled_sessions",
        ):
            del row[key]
        row["worker_session"] = record["worker_session"]
        for key in _COUNTERS:
            count = record[key]
            if type(count) is not int or count < 0:
                raise ValueError(f"Invalid count for {key}")
            row[key] = count
        cubes.append(row)
    total.update({key: sum(row[key] for row in cubes) for key in _COUNTERS})
    # Keep the primary ranking over all eight cubes. Larger inputs have
    # actual neighbours where a 225³ crop would contain reflected context.
    large = [r for r in records if r["zyx"] == [450] * 3]
    if len(large) == 2:
        q = summarize([r["metrics"] for r in large])
        perf = performance(large, [r["zyx"] for r in large], side)
        total.update(
            large_balanced_continuity=q["balanced_continuity"],
            large_recall=q["all"]["skeleton_recall"],
            large_effective_mvox_s=perf["effective_mvox_s"],
        )
    return [total, *cubes]


def _compare(row, ref, suffix):
    for label, key in _RATES.items():
        x, y = row[key], ref.get(key)
        row[f"{label}_delta_pp_vs_{suffix}"] = (
            None if x is None or y is None else 100 * (x - y)
        )
    row[f"speedup_vs_{suffix}"] = ref["trace_s"] / row["trace_s"] if ref else None


def _rank(row):
    def descending(x):
        return math.inf if x is None else -x

    return (
        descending(row["balanced_continuity"]),
        descending(row["skeleton_recall"]),
        row["model"],
    )


def _table(rows):
    def fmt(x, scale=1):
        return "—" if x is None else f"{x * scale:.3f}"

    table = [
        (
            "Modelo",
            "Variante",
            "Bal.%",
            "V%",
            "H%",
            "Recall%",
            "ΔA",
            "Δ192",
            "Trazas",
            "Frag.%",
            "Seg.",
            "MVox/s",
            "×A",
            "×192",
            "CUDA",
            "PID",
        )
    ]
    for r in rows:
        table.append(
            (
                r["model"],
                _LABELS[r["variant"]],
                fmt(r["balanced_continuity"], 100),
                fmt(r["v_continuity"], 100),
                fmt(r["h_continuity"], 100),
                fmt(r["skeleton_recall"], 100),
                fmt(r["balanced_delta_pp_vs_A"]),
                fmt(r["balanced_delta_pp_vs_192"]),
                str(r["predicted_paths"]),
                fmt(r["fragmentation_rate"], 100),
                fmt(r["trace_s"]),
                fmt(r["effective_mvox_s"]),
                fmt(r["speedup_vs_A"]),
                fmt(r["speedup_vs_192"]),
                fmt(r["pool_peak_gib"]),
                fmt(r["process_peak_gib"]),
            )
        )
    widths = [max(map(len, col)) for col in zip(*table, strict=True)]
    for row in table:
        print(
            " ".join(
                x.rjust(w) if i > 1 else x.ljust(w)
                for i, (x, w) in enumerate(zip(row, widths, strict=True))
            )
        )
    print("Bal. es la media armónica de la continuidad vertical y horizontal.")
    print("Δ mide puntos porcentuales de Bal. y × mide velocidad relativa de trazado.")
    print("A compara con la base del mismo tamaño y 192 con la misma variante a 192³.")
    print(
        "Picos en GiB del motor CUDA y del proceso muestreado (PID). — indica datos ausentes."
    )


def _plot(folder, rows):
    from matplotlib.figure import Figure

    fig = Figure(figsize=(12, 2.0 + 0.39 * len(rows)), dpi=140, layout="constrained")
    axes = fig.subplots(1, 3, sharey=True)
    fig.suptitle(
        "Dataset004 · S1A · 9 µm     /     Comparación de variantes de trazado",
        fontsize=15,
        weight="bold",
    )
    measures = (
        ("balanced_continuity", "Continuidad V/H (%)", 100),
        ("effective_mvox_s", "Trazado (MVox/s)", 1),
        ("pool_peak_gib", "Pico del motor CUDA (GiB)", 1),
    )
    for ax, (key, title, scale) in zip(axes, measures, strict=True):
        ax.set_title(title, loc="left", fontsize=11, pad=10)
        ax.set_axisbelow(True)
        ax.grid(axis="x", alpha=0.22)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=6)
        for y, row in enumerate(rows):
            value = row[key]
            color = {"A": "#275891", "G": "#b14c1c"}.get(row["variant"], "#00796b")
            if value is None:
                ax.text(0, y, "—", va="center")
                continue
            x = value * scale
            ax.barh(y, x, height=0.6, color=color)
            ax.annotate(
                f"{x:.3f}",
                (x, y),
                xytext=(5, 0),
                textcoords="offset points",
                va="center",
                fontsize=9,
            )
        ax.set_xlim(0, max((r[key] or 0) * scale for r in rows) * 1.28 or 1)
    axes[0].set_yticks(
        range(len(rows)), [f"{r['model']}  {_LABELS[r['variant']]}" for r in rows]
    )
    axes[0].set_ylim(len(rows) - 0.45, -0.55)
    with atomic(folder / "comparacion.png") as tmp:
        fig.savefig(tmp, format="png")


def publish(
    folder: Path, spec: dict, selection: dict, results: dict, *, plot: bool = False
) -> Path:
    """Rank complete evaluation runs. Calibration trials stay in the selection record."""
    if not results:
        raise ValueError("No complete configurations")
    validation = spec["validation"]
    if not validation or len(set(validation)) != len(validation):
        raise ValueError("Invalid validation cubes")
    groups = {name: _rows(name, result, validation) for name, result in results.items()}
    for group in groups.values():
        for i, row in enumerate(group):
            base = groups.get(f"A@{row['side']}")
            same = groups.get(f"{row['variant']}@192")
            _compare(row, base[i] if base else {}, "A")
            if same and any(
                row[k] != same[i][k] for k in ("checkpoint_sha256", "min_strength")
            ):
                same = None
            _compare(row, same[i] if same else {}, "192")
    rows = sorted((group[0] for group in groups.values()), key=_rank)
    order = [row["model"] for row in rows]
    best = next(
        (
            row["model"]
            for row in rows
            if row["variant"] != "G" and row["balanced_continuity"] is not None
        ),
        None,
    )
    _write(folder / "leaderboard.csv", rows)
    _write(folder / "cubes.csv", [row for name in order for row in groups[name][1:]])
    save_json(
        folder / "results.json",
        {
            "protocol": spec,
            "selection": selection,
            "order": order,
            "best_v2": best,
            "models": results,
            "leaderboard": rows,
        },
    )
    if selection.get("failures"):
        print(
            f"Comparación parcial. Configuraciones fallidas {len(selection['failures'])}."
        )
    _table(rows)
    if best:
        print("Mejor V2 por continuidad balanceada en S1A", best)
    for filename in ("leaderboard.csv", "cubes.csv", "results.json"):
        print(folder / filename)
    if plot:
        _plot(folder, rows)
        print(folder / "comparacion.png")
    return folder
