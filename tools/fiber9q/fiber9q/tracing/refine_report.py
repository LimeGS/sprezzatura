"""Report paired S1A tracing trials, keeping network batches and maps separate."""

from pathlib import Path
from textwrap import shorten

from fiber9.prepare import atomic, save_json

from .ablation_report import _COUNTERS, _compare, _rank
from .context_report import _row, _write, performance
from .trace_report import summarize


def _rows(name, result, validation, shapes):
    records = result["cubes"]
    side, halo = result["side"], result["halo"]
    if [r["id"] for r in records] != validation:
        raise ValueError("Inconsistent validation cubes")
    if [r["zyx"] for r in records] != shapes:
        raise ValueError("Inconsistent cube shapes")
    if any(r["halo"] != halo for r in records):
        raise ValueError("Inconsistent halo")
    meta = {
        "variant": result["variant"],
        "description": result["description"],
        "halo": halo,
        "core": side - 2 * halo,
    }
    total = _row(name, result, "S1A", result["summary"], result["performance"]) | meta
    cubes = []
    for r in records:
        perf = performance([r], [r["zyx"]], side, halo=halo)
        row = _row(name, result, r["id"], r["metrics"], perf) | meta
        # Peak memory belongs to the worker session rather than the cube.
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
        row["worker_session"] = r["worker_session"]
        for key in _COUNTERS:
            if type(r[key]) is not int or r[key] < 0:
                raise ValueError(f"Invalid count for {key}")
            row[key] = r[key]
        cubes.append(row)
    total.update({key: sum(row[key] for row in cubes) for key in _COUNTERS})
    large = [r for r in records if r["zyx"] == [450] * 3]
    if len(large) == 2:
        q = summarize([r["metrics"] for r in large])
        perf = performance(large, [r["zyx"] for r in large], side, halo=halo)
        total.update(
            large_balanced_continuity=q["balanced_continuity"],
            large_recall=q["all"]["skeleton_recall"],
            large_effective_mvox_s=perf["effective_mvox_s"],
        )
    return [total, *cubes]


def _paired(row, reference, suffix):
    _compare(row, reference, suffix)
    for key, label, unit, scale in (
        ("merge_evidence_rate", "merge", "pp", 100),
        ("seam_continuity", "seam", "pp", 100),
        ("axial_deg", "axial", "deg", 1),
    ):
        a, b = row.get(key), reference.get(key)
        # A change in core width can move the seam planes.
        if label == "seam" and row["core"] != reference.get("core"):
            b = None
        row[f"{label}_delta_{unit}_vs_{suffix}"] = (
            None if a is None or b is None else scale * (a - b)
        )


def _table(rows):
    columns = (
        ("model", "Modelo", 1),
        ("balanced_continuity", "Bal.%", 100),
        ("balanced_delta_pp_vs_A264", "Δ264", 1),
        ("balanced_delta_pp_vs_A", "ΔA", 1),
        ("v_continuity", "V%", 100),
        ("h_continuity", "H%", 100),
        ("skeleton_recall", "Rec.%", 100),
        ("fragmentation_rate", "Frag.%", 100),
        ("seam_continuity", "Unión%", 100),
        ("merge_evidence_rate", "Fus.%", 100),
        ("axial_deg", "Eje°", 1),
        ("predicted_paths", "Trazas", 1),
        ("trace_s", "Seg.", 1),
        ("effective_mvox_s", "MVox/s", 1),
        ("speedup_vs_A264", "×264", 1),
        ("pool_peak_gib", "CUDA", 1),
        ("process_peak_gib", "PID", 1),
    )

    def fmt(value, scale):
        if value is None:
            return "—"
        if isinstance(value, str):
            return value
        return (
            str(value) if type(value) is int and scale == 1 else f"{value * scale:.3f}"
        )

    lines = [[label for _, label, _ in columns]]
    for row in rows:
        lines.append([fmt(row.get(key), scale) for key, _, scale in columns])
    widths = [max(map(len, col)) for col in zip(*lines, strict=True)]
    for line in lines:
        print(" ".join(value.rjust(w) for value, w in zip(line, widths, strict=True)))
    print("Bal. combina V y H por media armónica. Δ264 y ×264 usan A@264 como base.")
    print(
        "ΔA usa A del mismo tamaño. Las diferencias se expresan en puntos porcentuales."
    )
    print("Unión mide continuidad entre ventanas. Fus. indica evidencia de fusión.")
    print("Los halos cambian las posiciones y la cantidad de uniones evaluadas.")
    print(
        "CUDA y PID son picos en GiB del motor y del proceso. — indica datos ausentes."
    )


def _plot(folder, rows):
    from matplotlib.figure import Figure
    from matplotlib.patches import Patch

    fig = Figure(figsize=(13, 1.7 + 0.36 * len(rows)), dpi=140, layout="constrained")
    axes = fig.subplots(1, 3, sharey=True)
    palette = {"A": "#2c5d92", "G": "#aa491d", "V2": "#04786c"}
    fig.suptitle("Dataset004 · S1A · Trazado a 9 µm", size=15, weight="bold")
    axes[1].legend(
        handles=[
            Patch(color=palette[k], label=label)
            for k, label in (("A", "Base"), ("V2", "Variantes"), ("G", "Qual V2"))
        ],
        loc="upper center",
        bbox_to_anchor=(0.5, -0.05),
        ncol=3,
        frameon=False,
    )
    measures = (
        ("balanced_continuity", "Continuidad V/H (%)", 100),
        ("effective_mvox_s", "Trazado (MVox/s)", 1),
        ("pool_peak_gib", "Pico del motor CUDA (GiB)", 1),
    )
    for ax, (key, title, scale) in zip(axes, measures, strict=True):
        ax.set_title(title, loc="left", size=11, pad=10)
        ax.set_axisbelow(True)
        ax.grid(axis="x", alpha=0.22)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=6)
        for y, row in enumerate(rows):
            if row[key] is None:
                ax.text(0, y, "—", va="center")
                continue
            x = row[key] * scale
            color = palette.get(row["variant"], palette["V2"])
            ax.barh(y, x, height=0.62, color=color)
            ax.annotate(
                f"{x:.3f}",
                (x, y),
                xytext=(4, 0),
                textcoords="offset points",
                va="center",
                size=9,
            )
        ax.set_xlim(0, max((r[key] or 0) * scale for r in rows) * 1.3 or 1)
    labels = [
        f"{r['model']}  {shorten(r['description'], width=27, placeholder='…')}"
        for r in rows
    ]
    axes[0].set_yticks(range(len(rows)), labels, fontsize=9)
    axes[0].set_ylim(len(rows) - 0.45, -0.55)
    with atomic(folder / "comparacion.png") as tmp:
        fig.savefig(tmp, format="png")


def publish(
    folder: Path, spec: dict, results: dict, failures: dict, *, plot: bool
) -> dict:
    """Compare matched support and select V2 only from completed 264³ trials."""
    validation = spec["validation"]
    if not validation or len(set(validation)) != len(validation):
        raise ValueError("Invalid validation cubes")
    if not results or results.keys() & failures.keys():
        raise ValueError("Expected distinct successful and failed trials")
    weights = {
        result["identity"]["checkpoint"]
        for result in results.values()
        if result["variant"] != "G"
    }
    if len(weights) > 1:
        raise ValueError("Different V2 checkpoints")
    shapes = [r["zyx"] for r in next(iter(results.values()))["cubes"]]
    groups = {
        key: _rows(key, result, validation, shapes) for key, result in results.items()
    }
    for group in groups.values():
        for i, row in enumerate(group):
            for suffix in ("A264", "A"):
                side = 264 if suffix == "A264" else row["side"]
                ref = groups.get(f"A@{side}")
                _paired(row, ref[i] if ref else {}, suffix)
    rows = sorted((group[0] for group in groups.values()), key=_rank)
    order = [row["model"] for row in rows]
    best = next(
        (
            r["model"]
            for r in rows
            if r["variant"] != "G"
            and r["side"] == 264
            and r["balanced_continuity"] is not None
        ),
        None,
    )
    doc = {
        "protocol": spec,
        "order": order,
        "models": results,
        "leaderboard": rows,
        "best_v2": best,
        "failures": failures,
    }
    _write(folder / "leaderboard.csv", rows)
    _write(folder / "cubes.csv", [cube for key in order for cube in groups[key][1:]])
    save_json(folder / "traces.json", doc)
    if failures:
        print(f"Comparación parcial. Se omitieron {len(failures)} configuraciones.")
    _table(rows)
    if best:
        print("Mejor Fiber9Q a 264³ por continuidad balanceada en S1A", best)
    if plot:
        _plot(folder, rows)
    return doc
