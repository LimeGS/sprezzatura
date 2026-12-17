"""Plot differences for identical cubes and temperatures between B3 snapshots."""

import numpy as np

from . import map_charts as charts
from .map_stats import TEMPERATURES

_METRICS = (
    ("balanced_continuity", "Continuidad V/H"),
    ("skeleton_recall", "Cobertura a 18 µm"),
    ("lattice_trace_1vx", "Aciertos de traza V/H a 9 µm"),
)


def differences(rows, cubes, ids, field):
    """Use native pooled scores for the last row, keeping cube weights intact."""
    matrices = [charts._matrix([r for r in cubes if r["cube"] == c]) for c in ids]
    matrices.append(charts._matrix(rows))

    def column(model):
        return np.array(
            [[m[model, t][field] for t in TEMPERATURES] for m in matrices], dtype=float
        )

    return (column("b3_6000") - column("b3_10000")) * 100


def plot(dest, rows, cubes, ids):
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.patches import Patch

    fig = charts._panel(
        "B3-6000 menos B3-10000   /   diferencia en puntos porcentuales",
        "Cada columna compara los dos checkpoints con la misma temperatura T. Los tonos más intensos indican diferencias mayores en una escala común.\n"
        "La última fila combina los ocho cubos. La cobertura usa longitud de fibra y los aciertos a 9 µm se cuentan sobre los vóxeles humanos.",
    )
    first = charts._MODELS["b3_6000"][1]
    last = charts._MODELS["b3_10000"][1]
    fig.legend(
        handles=[
            Patch(color=first, label="Mayor en B3-6000"),
            Patch(color=last, label="Mayor en B3-10000"),
        ],
        loc="center right",
        bbox_to_anchor=(0.974, 0.945),
        ncol=2,
        frameon=False,
        labelcolor=charts._INK,
    )
    fig.subplots_adjust(left=0.205, right=0.973, top=0.793, bottom=0.192, wspace=0.09)
    cmap = LinearSegmentedColormap.from_list("b3_pair", [last, "#f1f5f9", first])
    panels = [differences(rows, cubes, ids, key) for key, _ in _METRICS]
    limit = max(0.01, float(np.max(np.abs(np.nan_to_num(panels)))))
    for i, (ax, (_, title), panel) in enumerate(
        zip(fig.subplots(1, 3), _METRICS, panels, strict=True)
    ):
        ax.imshow(
            panel,
            aspect="auto",
            cmap=cmap,
            vmin=-limit,
            vmax=limit,
            interpolation="nearest",
        )
        ax.set_title(title, weight="bold", fontsize=12, pad=13, color=charts._INK)
        ax.set_xticks(
            range(len(TEMPERATURES)), [charts._number(t) for t in TEMPERATURES]
        )
        ax.set_xlabel("Temperatura T", color=charts._MUTED, labelpad=7)
        ax.set_yticks(range(len(ids) + 1), [*ids, "Total S1A"] if not i else [])
        ax.tick_params(length=0, pad=8, colors=charts._MUTED, labelsize=10)
        ax.spines[:].set_visible(False)
        ax.axhline(len(ids) - 0.5, lw=2, color=charts._INK)
        for (j, k), v in np.ndenumerate(panel):
            label = (
                "—"
                if not np.isfinite(v)
                else ("0,00" if abs(v) < 0.005 else f"{v:+.2f}".replace(".", ","))
            )
            ax.text(
                k,
                j,
                label,
                ha="center",
                va="center",
                fontsize=10,
                weight="bold" if j == len(ids) else "normal",
                color="white" if abs(v) > 0.72 * limit else charts._INK,
            )
    charts._save(fig, dest / "b3_delta.png")
