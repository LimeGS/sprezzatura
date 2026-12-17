"""Matched model and temperature panels for the 9 µm validation study."""

from pathlib import Path

import numpy as np
from fiber9.prepare import atomic

from .map_models import LABELS
from .map_stats import TEMPERATURES as _TEMPS

_MODELS = {
    "b3_6000": (LABELS["b3_6000"], "#007b74", "o"),
    "b3_10000": (LABELS["b3_10000"], "#a13672", "D"),
    "v2": (LABELS["v2"], "#4456be", "s"),
    "qual": (LABELS["qual"], "#c05112", "^"),
}
_COLORS = ("#152a42", "#3071bb", "#00a696", "#da8f00", "#b4315c")
_TUBE = ("tube_mae_r0_5", "tube_mae_r1", "tube_mae_r2", "tube_mae_r3")
_INK = "#142f42"
_MUTED = "#506778"


def _number(x):
    return f"{x:g}".replace(".", ",")


def _panel(title, note):
    from matplotlib.figure import Figure

    fig = Figure(figsize=(15, 9), dpi=145, facecolor="white")
    fig.subplots_adjust(
        left=0.067, right=0.972, wspace=0.29, hspace=0.59, top=0.788, bottom=0.157
    )
    fig.text(
        0.057,
        0.945,
        "DATASET004     /     VALIDACIÓN S1A     /     9 µm",
        color="#007b74",
        fontsize=10,
        weight="bold",
    )
    fig.text(0.055, 0.885, title, color=_INK, weight="bold", fontsize=21)
    fig.text(0.055, 0.045, note, color=_MUTED, fontsize=10.5, linespacing=1.45)
    return fig


def _style(ax, title):
    ax.set_title(title, loc="left", pad=14, size=12, weight="bold", color=_INK)
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    ax.tick_params(which="both", length=0, pad=6, colors=_MUTED, labelsize=10)
    ax.grid(axis="y", color="#e0e8ed", linewidth=1)
    ax.margins(x=0.055, y=0.12)
    ax.yaxis.set_major_formatter(lambda x, _: _number(round(x, 6)))


def _legend(fig, ax, *, temp=False):
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        ncol=len(labels),
        frameon=False,
        labelcolor=_INK,
        loc="center right",
        bbox_to_anchor=(0.976, 0.945),
        fontsize=10 if temp else 11,
        columnspacing=1.25,
        handlelength=1.9,
    )


def _save(fig, dest):
    with atomic(dest) as tmp:
        fig.savefig(tmp, format="png")
    fig.clear()


def _by_temperature(ax, table, key, label, factor=1.0):
    _style(ax, label)
    for model, (name, color, marker) in _MODELS.items():
        series = np.array([table[model, t][key] for t in _TEMPS], dtype=float)
        ax.plot(
            _TEMPS,
            series * factor,
            marker=marker,
            lw=2.1,
            ms=7,
            mec="white",
            color=color,
            label=name,
        )
    ax.set_xticks(_TEMPS, [_number(t) for t in _TEMPS])
    ax.invert_xaxis()
    ax.set_xlabel("Temperatura", fontsize=10, color=_MUTED, labelpad=6)


def _summary(dest, table, stats):
    fig = _panel(
        "Del mapa de presencia al trazado",
        "T = 1 conserva el mapa original. La temperatura transforma P(V) + P(H) y mantiene el orden del Top 10 % de cada cubo.\n"
        "El trazado usa una tolerancia de 18 µm. La cobertura V/H del mapa exige acertar la familia anotada. Una zona sin anotaciones puede contener fibras.",
    )
    a, b, c, d, e, f = fig.subplots(2, 3).flat
    _by_temperature(a, table, "balanced_continuity", "Continuidad V/H (%)", 100)
    _by_temperature(b, table, "skeleton_recall", "Cobertura del trazado (%)", 100)
    _by_temperature(e, table, "entropy_bits", "Entropía binaria media (bits)")
    _by_temperature(
        f, table, "intermediate_share", "Volumen con 0,1 < P < 0,9 (%)", 100
    )
    _legend(fig, a)
    _style(c, "Top 10 % · cobertura V/H (%)")
    _style(d, "Distribución de presencia · T = 1")
    for i, (model, (name, color, _)) in enumerate(_MODELS.items()):
        row = table[model, 1.0]
        for j, key in enumerate(("top10_exact", "top10_near")):
            x = j + (i - (len(_MODELS) - 1) / 2) * 0.21
            y = row[key] * 100
            c.bar(x, y, width=0.19, color=color)
            c.annotate(
                f"{y:.1f}".replace(".", ","),
                (x, y),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                color=color,
                fontsize=9,
            )
        item = next(r for r in stats[model]["temperatures"] if r["temperature"] == 1.0)
        h = np.array(item["histogram"], dtype=float)
        if h.shape != (100,) or not h.sum() > 0 or (h < 0).any():
            raise ValueError("Expected 100 nonnegative histogram bins")
        y = np.where(h > 0, h / h.sum() * 100, np.nan)
        d.plot(
            (np.arange(len(h)) + 0.5) / len(h),
            y,
            lw=1.95,
            marker=".",
            ms=1.25,
            color=color,
        )
    c.set_xticks([0, 1], ["Exacta", "Hasta 9 µm"])
    c.set_yticks(range(0, 101, 25))
    c.set_ylim(0, 114)
    d.set_yscale("log")
    d.set_ylabel("Volumen por intervalo (%)", color=_MUTED)
    d.set_xlabel("P(V) + P(H)", fontsize=10, color=_MUTED, labelpad=6)
    d.xaxis.set_major_formatter(lambda x, _: _number(x))
    _save(fig, dest / "summary.png")


def _profiles(dest, table):
    fig = _panel(
        "Respuesta transversal al eje anotado",
        "Cada cubo pesa lo mismo. El ancho y el desplazamiento del pico resumen las medianas por cubo de las detecciones válidas.\n"
        "El ancho a media altura mide la respuesta del modelo. Los perfiles y el contraste incluyen las secciones sin detección.",
    )
    # Model-specific radial responses above. The three measurement
    # panels below share a model legend and a common temperature axis.
    grid = fig.add_gridspec(2, 1, hspace=0.72)
    top = grid[0].subgridspec(1, len(_MODELS)).subplots()
    bottom = grid[1].subgridspec(1, 3).subplots()
    for ax, (model, (name, _, _)) in zip(top, _MODELS.items(), strict=True):
        _style(ax, name)
        for t, color in zip(_TEMPS, _COLORS, strict=True):
            row = table[model, t]
            ax.plot(
                row["radii_um"],
                row["mean_profile"],
                color=color,
                lw=2.1,
                label="T = " + _number(t),
            )
        ax.set_xticks([0, 9, 18, 27, 36])
        ax.set_xlabel("Distancia al eje (µm)", color=_MUTED)
        ax.set_ylim(-0.015, 1.015)
    top[0].set_ylabel("Presencia media", color=_MUTED)
    _legend(fig, top[0], temp=True)
    for ax, key, title in zip(
        bottom,
        ("fwhm_um", "peak_abs_um", "contrast"),
        (
            "Ancho a media altura (µm)",
            "Distancia del pico al eje (µm)",
            "Contraste · P(0) − P(27 µm)",
        ),
        strict=True,
    ):
        _by_temperature(ax, table, key, title)
    handles, labels = bottom[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        ncol=len(labels),
        frameon=False,
        bbox_to_anchor=(0.5, 0.469),
        loc="center",
        labelcolor=_INK,
        fontsize=10,
    )
    _save(fig, dest / "profiles.png")


def _shape(dest, table, cubes):
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.gridspec import GridSpec

    fig = _panel(
        "Forma de la señal y variación por cubo",
        "Arriba, diferencia absoluta media entre los perfiles y tubos binarios de radio hipotético centrados en la anotación.\n"
        "Abajo, mediciones por cubo en T = 1. Los radios sirven como referencias de forma. El ensayo no mide el diámetro físico de las fibras.",
    )
    grid = GridSpec(1, len(_MODELS), figure=fig, bottom=0.56, wspace=0.29)
    top = grid.subplots()
    for ax, (model, (name, _, _)) in zip(top, _MODELS.items(), strict=True):
        _style(ax, name)
        for t, color in zip(_TEMPS, _COLORS, strict=True):
            y = [table[model, t][k] for k in _TUBE]
            ax.plot(
                [4.5, 9, 18, 27],
                y,
                marker="o",
                ms=5,
                lw=1.9,
                color=color,
                label="T = " + _number(t),
            )
        ax.set_xticks([4.5, 9, 18, 27], ["4,5", "9", "18", "27"])
        ax.set_xlabel("Radio del tubo (µm)", color=_MUTED)
    ceiling = max(ax.get_ylim()[1] for ax in top)
    for ax in top:
        ax.set_ylim(0, ceiling)
    top[0].set_ylabel("Diferencia media", color=_MUTED)
    _legend(fig, top[0], temp=True)
    matrix = GridSpec(
        1, 3, figure=fig, left=0.215, right=0.972, bottom=0.139, top=0.414, wspace=0.12
    )
    cmap = LinearSegmentedColormap.from_list(
        "response", ["#f0f5f8", "#a7d6d3", "#146466"]
    )
    for i, (key, title) in enumerate(
        [
            ("fwhm_um", "Ancho a media altura (µm)"),
            ("peak_abs_um", "Distancia del pico al eje (µm)"),
            ("contrast", "Contraste a 27 µm"),
        ]
    ):
        ax = fig.add_subplot(matrix[0, i])
        values = np.array(
            [[group[m, 1.0][key] for m in _MODELS] for group in cubes.values()],
            dtype=float,
        )
        img = ax.imshow(values, cmap=cmap, aspect="auto", interpolation="nearest")
        ax.set_title(title, fontsize=11, weight="bold", color=_INK, pad=12)
        ax.spines[:].set_visible(False)
        ax.set_xticks(range(len(_MODELS)), [v[0] for v in _MODELS.values()])
        ax.set_yticks(range(len(cubes)), list(cubes) if i == 0 else [])
        ax.tick_params(length=0, labelsize=10, colors=_MUTED, pad=8)
        ax.tick_params(axis="x", labelsize=9)
        for pos, x in np.ndenumerate(values):
            ax.text(
                pos[1],
                pos[0],
                f"{x:.2f}".replace(".", ",") if np.isfinite(x) else "—",
                ha="center",
                va="center",
                fontsize=10,
                color="white" if np.isfinite(x) and img.norm(x) > 0.79 else _INK,
            )
    _save(fig, dest / "shape.png")


def _matrix(rows):
    data = {(r["model"], r["temperature"]): r for r in rows}
    if len(data) != len(rows) or set(data) != {(m, t) for m in _MODELS for t in _TEMPS}:
        raise ValueError("Expected 4 models and 5 temperatures exactly once")
    return data


def plot(dest: Path, rows: list[dict], stats: dict, cube_rows: list[dict]) -> None:
    """Render pooled results and eight matched cube comparisons on fixed scales."""
    table = _matrix(rows)
    ids = sorted({row["cube"] for row in cube_rows})
    if len(ids) != 8:
        raise ValueError("Expected eight validation cubes")
    cubes = {cube: _matrix([r for r in cube_rows if r["cube"] == cube]) for cube in ids}
    _summary(dest, table, stats)
    _profiles(dest, table)
    _shape(dest, table, cubes)
