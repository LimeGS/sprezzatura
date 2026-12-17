"""Aligned S1A sections for the pre-B4 diagnostic. S5 sets the model choices."""

from pathlib import Path

import numpy as np

from .map_images import _BG, _DIM, _H, _TEXT, _V, _save, _zoom
from .map_models import LABELS, MODELS
from .map_stats import temper
from .refine_maps import annotated_cells

FIGURES = {
    "ensembles.png": "Ensembles",
    "traces.png": "Trazado",
    "temperatures.png": "Temperaturas",
}
_TEMPERATURES = (1.0, 1.25, 1.5, 2.0)
_METHODS = {"prob": "probabilidades", "logit": "logits", "rank": "rangos"}
_LABELS = {
    **LABELS,
    **{
        f"E{i}_{k}": f"E{i} · {name}"
        for k, name in _METHODS.items()
        for i in range(1, 7)
    },
}


def _plane(path: Path, shape: tuple, z: int) -> np.ndarray:
    """Copy one V/H plane. The upstream benchmark verifies the whole volume."""
    if path.stat().st_size != 8 * np.prod(shape):
        raise ValueError(f"Incorrect V/H map size in {path.name}")
    vh = np.memmap(path, "<f4", "r", shape=(2, *shape))[:, z].copy()
    if not (vh.min() >= 0 and vh.max() <= 1 and vh.sum(0).max() <= 1.00001):
        raise ValueError(f"Invalid V/H scores in {path.name}")
    return vh


def _segments(path: Path, shape: tuple, z: int) -> tuple[np.ndarray, np.ndarray]:
    """Project only parts of verified native links inside [z - 0.5, z + 0.5)."""
    from benchmarks.fibre_quality.curves import load_spzfibr

    parts = {"V": [], "H": []}
    upper = np.array(shape[::-1]) - 0.5
    slab = np.array([z - 0.5, z + 0.5])
    for curve in load_spzfibr(path):
        xyz = curve.xyz
        if not ((xyz >= -0.5) & (xyz < upper)).all():
            raise ValueError("Trace outside CT")
        p, q = xyz[:-1], xyz[1:]
        mask = (np.maximum(p[:, 2], q[:, 2]) >= slab[0]) & (
            np.minimum(p[:, 2], q[:, 2]) < slab[1]
        )
        if not mask.any():
            continue
        a = p[mask]
        d = q[mask] - a
        t = np.tile([0.0, 1.0], (len(a), 1))
        moving = d[:, 2] != 0
        # Sort the clipping parameters for links that run backwards along Z.
        cuts = (slab - a[moving, 2:]) / d[moving, 2:]
        t[moving] = np.sort(cuts.clip(0, 1), axis=1)
        xy = a[:, None, :2] + d[:, None, :2] * t[:, :, None]
        parts[curve.family].append(xy)
    return tuple(
        np.concatenate(links) if links else np.empty((0, 2, 2))
        for links in parts.values()
    )


def _sheet(info, title, note, rows, cols, *, scale=True):
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize
    from matplotlib.figure import Figure

    width = (13.5 / cols) - 0.14
    height = 1.13 + (width + 0.46) * rows
    fig = Figure(figsize=(14.5, height), dpi=160, facecolor=_BG)
    fig.text(0.04, 1 - 0.37 / height, title, color=_TEXT, fontsize=19, weight="bold")
    fig.text(0.04, 1 - 0.65 / height, info, color=_DIM, fontsize=11)
    fig.text(0.04, 1 - 0.92 / height, note, color=_DIM, fontsize=10)
    if scale:
        ax = fig.add_axes([0.74, 1 - 0.60 / height, 0.22, 0.105 / height])
        bar = fig.colorbar(
            ScalarMappable(norm=Normalize(0, 1), cmap="magma"),
            cax=ax,
            orientation="horizontal",
        )
        bar.outline.set_visible(False)
        ax.xaxis.set_major_formatter(lambda p, _: f"{p:.1f}".replace(".", ","))
        ax.tick_params(colors=_DIM, labelsize=9, length=0)
        ax.set_title("Presencia  ·  P(V) + P(H)", color=_TEXT, fontsize=11, pad=8)
    else:
        for x, label, color in [
            (0.735, "●  V  vertical", _V),
            (0.845, "●  H  horizontal", _H),
        ]:
            fig.text(x, 1 - 0.50 / height, label, color=color, fontsize=12)

    def panel(i, j, label):
        x = 0.04 + j * (width + 0.14) / 14.5
        y = 1 - (1.4 + i * (width + 0.46) + width) / height
        ax = fig.add_axes([x, y, width / 14.5, width / height])
        ax.set_axis_off()
        ax.set_title(label, color=_TEXT, fontsize=11, pad=6)
        return ax

    return fig, panel


def _presence(ax, values):
    ax.imshow(values, vmin=0, vmax=1, cmap="magma", interpolation="nearest")


def _overlay(ax, links, origin):
    """Use round marks for through-plane fibres with a tiny XY projection."""
    from matplotlib.collections import LineCollection

    for lines, color in zip(links, (_V, _H), strict=True):
        xy = lines - origin
        short = np.linalg.norm(xy[:, 1] - xy[:, 0], axis=1) < 0.5
        ax.add_collection(
            LineCollection(xy[~short], colors=color, linewidths=1.4, capstyle="round")
        )
        ax.scatter(*xy[short].mean(axis=1).T, color=color, s=9, linewidths=0)


def _detail(info, reference, planes, selected, traces, settings, shape, z, zoom, out):
    from matplotlib.colors import to_rgb

    top, left, side = zoom
    fig, panel = _sheet(
        info,
        "Familias y trazado sobre la TC",
        f"Detalle de {side * 9} µm por lado. En cada par de filas, arriba se ve V/H a T = 1 y abajo el trazado de un corte de 9 µm. Qual V2 usa el ajuste base.",
        4,
        4,
        scale=False,
    )
    reference(panel(0, 0, "TC · anotaciones humanas"), detail=True, human=True)
    reference(panel(1, 0, "TC · detalle"), detail=True)
    colors = np.array([to_rgb(_V), to_rgb(_H)])
    for i, keys in [(0, selected), (2, MODELS)]:
        for j, key in enumerate(keys, 4 - len(keys)):
            vh = planes[key][:, top : top + side, left : left + side]
            rgb = vh.transpose(1, 2, 0) @ colors
            panel(i, j, _LABELS[key]).imshow(rgb.clip(0, 1), interpolation="nearest")
            t = settings[key]["temperature"]
            threshold = settings[key]["threshold"]
            title = f"T = {t:g}   ·   umbral = {threshold:g}".replace(".", ",")
            ax = panel(i + 1, j, title)
            reference(ax, detail=True, dim=True)
            _overlay(ax, _segments(traces[key], shape, z), (left, top))
    _save(fig, out)


def render(
    row: dict,
    stage: Path,
    dest: Path,
    paths: dict[str, Path],
    finalists: dict[str, str],
    traces: dict[str, Path],
    settings: dict[str, dict],
) -> dict:
    """Choose the slice and crop from human support before reading any predictions."""
    from matplotlib.patches import Rectangle

    shape = tuple(row["shape"])
    points, families = annotated_cells(row, stage / "truth.bin")
    if not len(points):
        raise ValueError("No known family for an S1A section")
    z = int(np.bincount(points[:, 0], minlength=shape[0]).argmax())
    use = points[:, 0] == z
    y, x = points[use, 1:].T
    family = families[use]
    zoom = _zoom(y, x, family, shape[1:])
    top, left, side = zoom
    if (stage / "ct.u8").stat().st_size != np.prod(shape):
        raise ValueError("Incorrect CT size")
    ct = np.memmap(stage / "ct.u8", "u1", "r", shape=shape)[z]
    low, high = np.percentile(ct, [0.5, 99.5])
    planes = {key: _plane(paths[key], shape, z) for key in _LABELS}
    selected = [finalists[method] for method in _METHODS]
    overall = finalists["overall"]
    info = f"{row['id']}   /   z = {z}   /   9 µm   /   {len(x)} vóxeles anotados"

    def reference(ax, *, detail=False, human=False, dim=False):
        y0, x0 = (top, left) if detail else (0, 0)
        section = ct[y0 : y0 + side, x0 : x0 + side] if detail else ct
        ax.imshow(
            section,
            cmap="gray",
            vmin=low,
            vmax=high + (high - low) * dim * 0.55,
            interpolation="nearest",
        )
        ax.autoscale(False)
        if human:
            ax.scatter(
                x - x0,
                y - y0,
                s=12 if detail else 4,
                c=np.where(family == 1, _V, _H),
                edgecolors=_BG,
                linewidths=0.25,
            )
            if not detail:
                ax.add_patch(
                    Rectangle(
                        (left - 0.5, top - 0.5),
                        side,
                        side,
                        fill=False,
                        lw=1,
                        edgecolor="white",
                        linestyle="--",
                    )
                )

    fig, panel = _sheet(
        info,
        "Presencia en los 22 mapas",
        "T = 1 en todo el panel. El recuadro marca el detalle del trazado. En la TC, el celeste indica V y el naranja indica H.",
        4,
        6,
    )
    reference(panel(0, 0, "TC"))
    reference(panel(0, 1, "Anotaciones humanas"), human=True)
    for n, (key, title) in enumerate(_LABELS.items(), 2):
        _presence(panel(*divmod(n, 6), title), planes[key].sum(0))
    _save(fig, dest / "ensembles.png")
    _detail(
        info,
        reference,
        planes,
        selected,
        traces,
        settings,
        shape,
        z,
        zoom,
        dest / "traces.png",
    )

    keys = list(dict.fromkeys([*selected, overall, "qual"]))
    fig, panel = _sheet(
        info,
        "Temperatura en los mapas finalistas",
        f"S5 seleccionó {_LABELS[overall]} entre todos los candidatos. Para Qual V2, el trazado se evaluó únicamente a T = 1.",
        len(keys),
        len(_TEMPERATURES),
    )
    for i, key in enumerate(keys):
        p = planes[key].sum(0)
        for j, t in enumerate(_TEMPERATURES):
            label = f"{_LABELS[key]}   ·   T = {t:g}".replace(".", ",")
            _presence(panel(i, j, label), temper(p, t))
    _save(fig, dest / "temperatures.png")
    return {
        "z": z,
        "support": len(x),
        "zoom_yx": [top, left],
        "zoom_side": side,
        "trace_models": [*selected, *MODELS],
        "temperature_models": keys,
    }
