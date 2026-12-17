"""Co-occurrence of same-family map and trace hits on the human lattice."""

from pathlib import Path

import numpy as np

from . import map_charts as charts

_GROUPS = (
    ("both", "Ambos", "#08736c"),
    ("map_only", "Solo mapa", "#91d2c6"),
    ("trace_only", "Solo trazado", "#4959bd"),
    ("neither", "Ninguno", "#dfe7ed"),
)


def _percent(value):
    return f"{value:.1%}".replace(".", ",").replace("%", " %")


def _panel(ax, name, rows, near, left):
    suffix = "_1vx" if near else ""
    values = np.array(
        [[r[k + suffix] for r in rows] for k, _, _ in _GROUPS], dtype=float
    )
    support = np.array([r["top10_near" if near else "top10_exact"] for r in rows])
    if (
        (values < 0).any()
        or not np.allclose(values.sum(0), 1, atol=1e-6, rtol=0)
        or not np.allclose(support, support[0], atol=1e-6, rtol=0)
        or not np.allclose(values[0] + values[1], support, atol=1e-6, rtol=0)
    ):
        raise ValueError("Inconsistent map/trace proportions or top-decile support")
    label = "Hasta 9 µm" if near else "Mismo vóxel"
    charts._style(ax, f"{name}   ·   {label}")
    x = np.arange(len(rows))
    bottom = np.zeros(len(rows))
    for series, (_, tag, color) in zip(values, _GROUPS, strict=True):
        ax.bar(x, 100 * series, bottom=bottom * 100, width=0.81, color=color, label=tag)
        bottom += series
    for i, (both, trace_only) in enumerate(zip(values[0], values[2], strict=True)):
        for y, value, ink in (
            (-0.24, support[i], "#08736c"),
            (-0.35, both + trace_only, "#4959bd"),
        ):
            ax.text(
                i,
                y,
                _percent(value),
                ha="center",
                va="center",
                color=ink,
                transform=ax.get_xaxis_transform(),
                fontsize=9,
                weight="medium",
            )
        if both >= 0.11:
            ax.text(
                i,
                both * 50,
                f"{both * 100:.1f}".replace(".", ","),
                ha="center",
                va="center",
                color="white",
                fontsize=9,
            )
    ax.set_xticks(x, [charts._number(t) for t in charts._TEMPS])
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylim(0, 100)
    if left:
        for y, text, ink in (
            (-0.075, "T", charts._MUTED),
            (-0.24, "Mapa", "#08736c"),
            (-0.35, "Trazado", "#4959bd"),
        ):
            ax.text(
                -0.035,
                y,
                text,
                ha="right",
                va="center",
                fontsize=9,
                color=ink,
                transform=ax.transAxes,
                weight="bold",
            )
        ax.set_ylabel("Vóxeles anotados (%)", color=charts._MUTED)


def plot(dest: Path, rows: list[dict]) -> None:
    """Compare exact and one-voxel coverage of the same annotated sites."""
    table = charts._matrix(rows)
    fig = charts._panel(
        "Coincidencia del mapa y el trazado con la anotación V/H",
        "Cada porcentaje usa todos los vóxeles anotados de familia conocida. En «Ambos», mapa y trazado aciertan la familia con la misma tolerancia.\n"
        "El Top 10 % del mapa se mantiene fijo al variar la temperatura T. El trazador usa el campo completo. Las categorías muestran coincidencias.",
    )
    fig.subplots_adjust(bottom=0.216, hspace=0.77, wspace=0.22)
    axes = fig.subplots(2, len(charts._MODELS))
    for j, (model, (name, _, _)) in enumerate(charts._MODELS.items()):
        group = [table[model, t] for t in charts._TEMPS]
        for i in range(2):
            _panel(axes[i, j], name, group, near=i == 1, left=j == 0)
    charts._legend(fig, axes[0, 0])
    charts._save(fig, dest / "transfer.png")
