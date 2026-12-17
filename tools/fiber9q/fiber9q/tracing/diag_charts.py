"""S5 calibration surfaces and paired S1A validation of pre-B4 traces."""

from itertools import product
from pathlib import Path

import numpy as np

from .map_charts import _INK, _MUTED, _number, _save
from .map_models import LABELS

FIGURES = {
    "validation.png": "S1A · ajuste",
    "cubes.png": "S1A · cubos",
    "tradeoffs.png": "S1A · coste",
    "cal_continuity.png": "S5 · continuidad",
    "cal_coverage.png": "S5 · cobertura",
}
_METHODS = {"prob": "prob.", "logit": "logits", "rank": "rangos"}
_NAMES = {
    **{k: LABELS[k] for k in ("v2", "b3_6000", "b3_10000")},
    **{
        f"E{i}_{m}": f"E{i} · {label}"
        for i in range(1, 7)
        for m, label in _METHODS.items()
    },
    "qual": LABELS["qual"],
}
_CANDIDATES = tuple(_NAMES)[:-1]
_TEMPS = (1, 1.25, 1.5, 2)
_THRESHOLDS = (0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4)
_SCORES = {
    "balanced_continuity": "Continuidad V/H",
    "skeleton_recall": "Cobertura del trazado",
}
_TEAL = "#00746e"
_PLUM = "#9b315f"
_BLUE = "#4256be"


def _index(rows, fields, expected):
    table = {tuple(row[k] for k in fields): row for row in rows}
    if len(table) != len(rows) or set(table) != set(expected):
        raise ValueError(f"Missing, unexpected or duplicate trace for {fields}")
    return table


def _mode(model):
    return "base" if model == "qual" else "tuned"


def _page(title, subtitle, finalists, *, calibration=False, bottom=0.105, gap=0.06):
    from matplotlib.figure import Figure

    fig = Figure(figsize=(16, 9.7), dpi=140, facecolor="white")
    fig.subplots_adjust(left=0.127, right=0.972, bottom=bottom, top=0.765, wspace=gap)
    split = "CALIBRACIÓN S5" if calibration else "VALIDACIÓN S1A"
    fig.text(
        0.04,
        0.946,
        f"DATASET004     /     {split}     /     9 µm",
        weight="bold",
        color=_TEAL,
        size=10,
    )
    fig.text(
        0.97,
        0.946,
        "Selección en S5    ◆  " + _NAMES[finalists["overall"]],
        ha="right",
        weight="bold",
        color=_TEAL,
        size=11,
    )
    fig.text(0.039, 0.883, title, weight="bold", size=21, color=_INK)
    fig.text(0.04, 0.843, subtitle, color=_MUTED, size=11)
    return fig


def _rows(ax, models, finalists, first):
    ax.set_ylim(len(models) - 0.5, -0.5)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=7, colors=_MUTED, labelsize=10)
    names = [("◆  " if m == finalists["overall"] else "") + _NAMES[m] for m in models]
    ax.set_yticks(range(len(models)), names if first else [])
    if first:
        for label, m in zip(ax.get_yticklabels(), models, strict=True):
            if m in finalists.values():
                label.set_color(_TEAL)
                label.set_weight("bold")
    for cut in range(3 if "v2" in models else 2, len(models), 3):
        ax.axhline(cut - 0.5, lw=1.2, color="white", zorder=1)


def _heat(ax, data, title, ticks, scale, *, delta=False):
    from matplotlib.colors import LinearSegmentedColormap

    colors = [_PLUM, "#f6f8fa", _TEAL] if delta else ["#f2f6fb", "#a1d9d4", "#00565a"]
    cmap = LinearSegmentedColormap.from_list("trace", colors)
    img = ax.imshow(
        data,
        aspect="auto",
        interpolation="nearest",
        cmap=cmap,
        vmin=scale[0],
        vmax=scale[1],
    )
    ax.set_title(title, fontsize=12, weight="bold", pad=11, color=_INK)
    ax.set_xticks(range(len(ticks)), ticks)
    ax.xaxis.tick_top()
    ax.tick_params(axis="x", labelsize=9)
    for (y, x), value in np.ndenumerate(data):
        text = "—"
        if np.isfinite(value):
            text = (f"{value:+.1f}" if delta else f"{value:.1f}").replace(".", ",")
            if text in ("+0,0", "-0,0"):
                text = "0,0"
        rgb = cmap(img.norm(value))[:3]
        dark = np.isfinite(value) and np.dot(rgb, (0.213, 0.715, 0.072)) < 0.53
        ax.text(
            x,
            y,
            text,
            color="white" if dark else _INK,
            fontsize=9.5 if delta else 8.3,
            va="center",
            ha="center",
        )


def _calibration(dest, table, val, finalists, key, name):
    from matplotlib.patches import Rectangle

    fig = _page(
        _SCORES[key] + " según la temperatura y el umbral",
        "Cada bloque fija la temperatura T. Las columnas indican el umbral y las celdas muestran porcentajes en una escala común.",
        finalists,
        calibration=True,
        gap=0.04,
    )
    panels = (
        np.array(
            [
                [[table[m, t, h][key] for h in _THRESHOLDS] for m in _CANDIDATES]
                for t in _TEMPS
            ],
            dtype=float,
        )
        * 100
    )
    scale = (np.nanmin(panels), np.nanmax(panels))
    for i, (ax, t) in enumerate(zip(fig.subplots(1, 4), _TEMPS, strict=True)):
        _rows(ax, _CANDIDATES, finalists, i == 0)
        _heat(
            ax,
            panels[i],
            "T = " + _number(t),
            [f"{h:.2f}".replace(".", ",") for h in _THRESHOLDS],
            scale,
        )
        for y, m in enumerate(_CANDIDATES):
            row = val[m, "tuned"]
            if row["temperature"] == t:
                x = _THRESHOLDS.index(row["threshold"])
                ax.add_patch(
                    Rectangle(
                        (x - 0.48, y - 0.47),
                        0.96,
                        0.94,
                        fill=False,
                        lw=1.9,
                        ec="#e78415",
                    )
                )
    fig.text(
        0.04,
        0.045,
        "El marco naranja indica el ajuste elegido por continuidad y luego por cobertura. El verde en los nombres identifica a los finalistas de S5.",
        size=10.5,
        color=_MUTED,
    )
    _save(fig, dest / name)


def _delta(data, ids, models, key):
    def values(model):
        return np.array([data[c, model, _mode(model)][key] for c in ids], dtype=float)

    return 100 * (np.stack([values(m) for m in models]) - values("v2"))


def _cubes(dest, data, ids, finalists):
    fig = _page(
        "Diferencia por cubo frente a V2-6000",
        "Puntos porcentuales respecto de V2-6000 con ajuste de S5. El verde indica una mejora y el magenta una caída. Qual V2 usa el ajuste base.",
        finalists,
        bottom=0.142,
    )
    models = [m for m in _NAMES if m != "v2"]
    panels = [_delta(data, ids, models, key) for key in _SCORES]
    limit = max(0.1, float(np.max(np.abs(np.nan_to_num(panels)))))
    ticks = [f"C{j + 1}" for j in range(len(ids))]
    for i, (ax, panel, label) in enumerate(
        zip(fig.subplots(1, 2), panels, _SCORES.values(), strict=True)
    ):
        _rows(ax, models, finalists, i == 0)
        _heat(ax, panel, label, ticks, (-limit, limit), delta=True)
    for i, cube in enumerate(ids):
        fig.text(
            0.04 + 0.235 * (i % 4),
            0.083 - 0.035 * (i // 4),
            f"{ticks[i]}  {cube}",
            family="monospace",
            size=9.5,
            color=_MUTED,
        )
    _save(fig, dest / "cubes.png")


def _stripe(ax, finalists, first):
    _rows(ax, list(_NAMES), finalists, first)
    for i, model in enumerate(_NAMES):
        if model == finalists["overall"] or i // 3 % 2:
            color = "#d8f0ed" if model == finalists["overall"] else "#f1f5f8"
            ax.axhspan(i - 0.5, i + 0.5, facecolor=color, ec="none", zorder=-1)
    ax.xaxis.set_major_formatter(lambda x, _: _number(round(x, 6)))
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#dfe7ec", lw=0.8)


def _column(ax, x, label, values, color=_INK):
    ax.text(
        x,
        1.035,
        label,
        transform=ax.transAxes,
        ha="center",
        color=color,
        size=10,
        weight="bold",
    )
    for y, value in enumerate(values):
        ax.text(
            x,
            y,
            value,
            transform=ax.get_yaxis_transform(),
            ha="center",
            va="center",
            size=9.5,
            color=color,
        )


def _validation(dest, val, finalists):
    fig = _page(
        "Efecto del ajuste de S5 en los ocho cubos de S1A",
        "La base usa T = 1 y umbral 0,25. Los puntos muestran los resultados antes y después del ajuste de cada candidato. Qual V2 se mantiene fijo.",
        finalists,
        bottom=0.127,
    )
    base = [val[m, "base"] for m in _NAMES]
    tuned = [val[m, "tuned"] for m in _CANDIDATES]
    settings = fig.add_axes((0.127, 0.127, 0.112, 0.638))
    _stripe(settings, finalists, True)
    settings.set_xticks([])
    for x, title, key in [(0.22, "T", "temperature"), (0.7, "Umbral", "threshold")]:
        _column(settings, x, title, [_number(r[key]) for r in tuned] + ["—"])
    for i, (key, title) in enumerate(_SCORES.items()):
        ax = fig.add_axes((0.255 + 0.372 * i, 0.127, 0.208, 0.638))
        _stripe(ax, finalists, False)
        ax.set_title(title + " (%)", fontsize=11.5, weight="bold", color=_INK, pad=16)
        b = 100 * np.array([r[key] for r in base], dtype=float)
        t = 100 * np.array([r[key] for r in tuned], dtype=float)
        y = np.arange(len(t))
        ax.hlines(y, b[:-1], t, color="#8294a3", lw=1.8)
        ax.plot(b, range(len(b)), "o", mfc="white", mec=_BLUE, mew=1.6, ms=7)
        ax.plot(t, y, "o", color=_TEAL, ms=4.4)
        ax.margins(x=0.08)
        ax.locator_params(axis="x", nbins=5)
        for x, label, values, color in [
            (1.105, "Base", b, _BLUE),
            (1.32, "Ajuste", t, _TEAL),
            (1.535, "Δ", t - b[:-1], _INK),
        ]:
            texts = [
                (f"{v:+.2f}" if label == "Δ" else f"{v:.2f}").replace(".", ",")
                if np.isfinite(v)
                else "—"
                for v in values
            ]
            _column(ax, x, label, texts, color)
    fig.text(
        0.04,
        0.045,
        "Δ expresa el cambio en puntos porcentuales. El verde en los nombres identifica a los finalistas de S5. La fila resaltada marca la selección global de S5.",
        size=10.5,
        color=_MUTED,
    )
    _save(fig, dest / "validation.png")


def _tradeoffs(dest, val, finalists):
    fig = _page(
        "Calidad geométrica y coste del trazado",
        "Resultados con el ajuste de S5 y Qual V2 en su configuración base. Las barras parten de cero. La raya indica que faltan datos para calcular la métrica.",
        finalists,
        gap=0.32,
        bottom=0.132,
    )
    fig.subplots_adjust(right=0.935)
    columns = [
        ("balanced_continuity", "Continuidad V/H (%)", 100),
        ("fragmentation_rate", "Fragmentación (%)", 100),
        ("axial_deg", "Error axial (°)", 1),
        ("predicted_paths", "Trazas", 1),
        ("trace_s", "Trazado (s)", 1),
    ]
    for i, (ax, (key, title, factor)) in enumerate(
        zip(fig.subplots(1, 5), columns, strict=True)
    ):
        _stripe(ax, finalists, i == 0)
        vals = np.array([val[m, _mode(m)][key] for m in _NAMES], dtype=float) * factor
        ax.barh(
            range(len(vals)),
            vals,
            height=0.53,
            color=(_TEAL, _PLUM, _PLUM, _BLUE, _BLUE)[i],
        )
        ax.set_xlim(left=0)
        ax.set_xticks([])
        ax.set_title(title, fontsize=11, weight="bold", color=_INK, pad=15)
        labels = [
            (
                "—"
                if not np.isfinite(v)
                else f"{v:,.0f}".replace(",", " ")
                if key == "predicted_paths"
                else f"{v:.2f}".replace(".", ",")
            )
            for v in vals
        ]
        _column(ax, 1.14, "", labels)
    fig.text(
        0.04,
        0.058,
        "La fragmentación se calcula sobre fibras recuperadas y el error axial sobre longitud coincidente. El tiempo mide solo el trazado.\n"
        "El número de trazas describe el volumen de predicciones. Las zonas sin anotación pueden contener fibras.",
        color=_MUTED,
        size=10.5,
        linespacing=1.5,
    )
    _save(fig, dest / "tradeoffs.png")


def plot(
    dest: Path,
    cal: list[dict],
    val: list[dict],
    by_cube: list[dict],
    finalists: dict[str, str],
) -> None:
    """Require the complete paired study and retain the upstream S5 selections."""
    grid = _index(
        cal,
        ("model", "temperature", "threshold"),
        product(_CANDIDATES, _TEMPS, _THRESHOLDS),
    )
    expected = [*product(_CANDIDATES, ("base", "tuned")), ("qual", "base")]
    paired = _index(val, ("model", "mode"), expected)
    ids = sorted({r["cube"] for r in by_cube})
    if len(ids) != 8:
        raise ValueError("Expected eight S1A cubes")
    cubes = _index(
        by_cube,
        ("cube", "model", "mode"),
        ((c, m, mode) for c in ids for m, mode in expected),
    )
    for (m, mode), row in paired.items():
        setting = row["temperature"], row["threshold"]
        if mode == "base" and setting != (1, 0.25):
            raise ValueError("Expected reference temperature 1 and threshold 0.25")
        if mode == "tuned" and (m, *setting) not in grid:
            raise ValueError("Validation setting outside S5 calibration grid")
        for c in ids:
            item = cubes[c, m, mode]
            if (item["temperature"], item["threshold"]) != setting:
                raise ValueError("Cube setting differs from pooled setting")
    _validation(dest, paired, finalists)
    _cubes(dest, cubes, ids, finalists)
    _tradeoffs(dest, paired, finalists)
    for key, name in zip(
        _SCORES, ("cal_continuity.png", "cal_coverage.png"), strict=True
    ):
        _calibration(dest, grid, paired, finalists, key, name)
