"""Compare distributions on the full lattice and on annotated sites at each T."""

from pathlib import Path

import numpy as np

from . import map_charts as charts

_SERIES = (
    ("histogram", "Volumen completo", "#4154ab"),
    ("human_histogram", "Vóxeles anotados", "#bc4f12"),
)


def _shares(counts):
    """Normalize within each population. Empty bins stay empty on a log axis."""
    h = np.asarray(counts, dtype=float)
    if h.shape != (100,) or not np.isfinite(h).all() or (h < 0).any() or h.sum() <= 0:
        raise ValueError("Expected 100 nonnegative bins with positive support")
    return np.where(h > 0, 100 * h / h.sum(), np.nan)


def _curves(stats):
    if set(stats) != set(charts._MODELS):
        raise ValueError("Expected both B3 checkpoints and both reference models")
    curves = {}
    for model in charts._MODELS:
        items = stats[model]["temperatures"]
        by_t = {r["temperature"]: r for r in items}
        if len(items) != len(by_t) or set(by_t) != set(charts._TEMPS):
            raise ValueError("Expected five distinct temperatures per model")
        for t, row in by_t.items():
            for key, _, _ in _SERIES:
                curves[model, t, key] = _shares(row[key])
    return curves


def plot(dest: Path, stats: dict) -> None:
    """Overlay frequencies per 0.01 interval on one common logarithmic scale."""
    curves = _curves(stats)
    low = min(-1, int(np.floor(np.log10(np.nanmin(list(curves.values()))))))
    ticks = 10.0 ** np.arange(2, low - 1, -2 if low < -2 else -1)
    fig = charts._panel(
        "Distribución de la presencia en los ocho cubos",
        "Cada curva suma el 100 % de su grupo en 100 intervalos de ancho 0,01. La escala vertical es logarítmica. Los intervalos vacíos quedan en blanco.\n"
        "El volumen completo incluye los vóxeles anotados. La curva naranja usa solo las anotaciones humanas con familia V/H conocida.",
    )
    fig.subplots_adjust(left=0.095, bottom=0.17, top=0.78, wspace=0.2, hspace=0.28)
    axes = fig.subplots(len(charts._MODELS), len(charts._TEMPS))
    x = (np.arange(100) + 0.5) / 100
    for i, (model, (name, _, _)) in enumerate(charts._MODELS.items()):
        for j, t in enumerate(charts._TEMPS):
            ax = axes[i, j]
            charts._style(ax, "T = " + charts._number(t) if not i else "")
            for key, label, color in _SERIES:
                ax.plot(
                    x,
                    curves[model, t, key],
                    marker=".",
                    ms=2.6,
                    color=color,
                    lw=1.55,
                    label=label,
                )
            ax.set_yscale("log")
            ax.set_yticks(ticks)
            ax.set_ylim(10.0 ** (low - 0.22), 150)
            ax.set_xlim(-0.025, 1.025)
            ax.set_xticks([0, 0.25, 0.5, 0.75, 1], ["0", "0,25", "0,5", "0,75", "1"])
            ax.tick_params(labelleft=j == 0, labelbottom=i == len(charts._MODELS) - 1)
            if not j:
                ax.set_ylabel(
                    name, fontsize=11, color=charts._INK, weight="bold", labelpad=10
                )
    axes[-1, len(charts._TEMPS) // 2].set_xlabel(
        "Presencia a temperatura T", color=charts._MUTED, labelpad=7, fontsize=10
    )
    fig.text(
        0.095, 0.837, "Frecuencia por intervalo (%)", color=charts._MUTED, fontsize=11
    )
    charts._legend(fig, axes[0, 0])
    charts._save(fig, dest / "distributions.png")
