"""Aligned views of 9 µm S1A human centre lines and four presence maps."""

from pathlib import Path

import numpy as np
from fiber9.prepare import atomic
from scipy.special import expit, logit

from .refine_maps import annotated_cells

_MODELS = (
    ("b3_6000", "B3-6000"),
    ("b3_10000", "B3-10000"),
    ("v2", "V2-6000"),
    ("qual", "Qual V2"),
)
_ROW_STRIDE = 3.04
_TEMPS = (1.0, 0.75, 0.5, 0.35, 0.25)
_BG, _TEXT, _DIM = "#101924", "#F4F8FC", "#BCCADC"
_V, _H = "#36C7FF", "#FF914D"
_MARKS = (
    ("#6FF4C5", "o", "Acierto exacto"),
    ("#FF778A", "x", "Fuera del Top 10 %"),
    ("#FFDA58", "s", "Otra familia o empate"),
)


def _zoom(y, x, family, shape):
    """Maximize human support from both families. Never use a model to set the ROI."""
    side = min(96, *shape)

    def counts(code):
        a = np.zeros(shape, np.int32)
        a[y, x] = family == code
        b = np.pad(a, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
        return b[side:, side:] - b[side:, :-side] - b[:-side, side:] + b[:-side, :-side]

    score = (1 + counts(1)) * (1 + counts(2))
    top, left = np.unravel_index(score.argmax(), score.shape)
    return int(top), int(left), side


def _plane(file: Path, shape: tuple, z: int):
    """Apply the cube-wide top decile with flat ZYX tie order, keeping only one plane."""
    n = int(np.prod(shape))
    if file.stat().st_size != 8 * n:
        raise ValueError("Incorrect map size")
    a = np.memmap(file, "<f4", "r", shape=(2, *shape))
    if not (a.min() >= 0 and a.max() <= 1):
        raise ValueError("Invalid V/H values")
    budget = max(1, n // 10)
    scratch = (a[0] + a[1]).ravel()
    if scratch.max() > 1.00001:
        raise ValueError("Invalid total presence")
    scratch.partition(n - budget)
    cutoff = scratch[n - budget]
    # Partition guarantees that only the last 'budget' slots can exceed cutoff.
    need = budget - np.count_nonzero(scratch[-budget:] > cutoff)
    del scratch
    v, h = a[:, z].copy()
    p = v + h
    mask = p > cutoff
    if need and np.any(p == cutoff):
        for i in range(0, z, 8):
            end = min(i + 8, z)
            need -= np.count_nonzero(a[0, i:end] + a[1, i:end] == cutoff)
            if need <= 0:
                break
        if need > 0:
            mask.ravel()[np.flatnonzero(p == cutoff)[:need]] = True
    return v, h, mask, float(cutoff)


def _frame(row, z, support, title, subtitle, rows):
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize
    from matplotlib.figure import Figure

    height = 1.23 + rows * _ROW_STRIDE
    fig = Figure(figsize=(14.5, height), dpi=180, facecolor=_BG)
    fig.text(0.04, 1 - 0.37 / height, title, fontsize=19, color=_TEXT, weight="bold")
    fig.text(
        0.04,
        1 - 0.65 / height,
        f"{row['id']}   /   z = {z}   /   9 µm   /   {support} vóxeles anotados",
        color=_DIM,
        fontsize=11,
    )
    fig.text(0.04, 1 - 0.92 / height, subtitle, color=_DIM, fontsize=10)
    cax = fig.add_axes([0.737, 1 - 0.60 / height, 0.222, 0.105 / height])
    cb = fig.colorbar(
        ScalarMappable(norm=Normalize(0.0, 1.0), cmap="magma"),
        cax=cax,
        orientation="horizontal",
    )
    cb.outline.set_visible(False)
    cax.xaxis.set_major_formatter(lambda p, _: f"{p:.1f}".replace(".", ","))
    cax.tick_params(colors=_DIM, labelsize=9, length=0, pad=5)
    cax.set_title("Presencia  ·  P(V) + P(H)", color=_TEXT, fontsize=11, pad=8)
    return fig


def _panel(fig, i, j, label):
    """Use five aligned square panels per row for both figures."""
    x = 0.04 + j * 0.186
    top = 1.41 + i * _ROW_STRIDE
    w, h = fig.get_size_inches()
    width = 0.176
    ax = fig.add_axes([x, 1 - (top + width * w) / h, width, width * w / h])
    ax.set_axis_off()
    ax.set_title(label, color=_TEXT, fontsize=11, weight="medium", pad=7)
    return ax


def _save(fig, path):
    with atomic(path) as tmp:
        fig.savefig(tmp, format="png", facecolor=_BG)
    fig.clear()


def _overview(row, z, ct, y, x, family, zoom, planes, out):
    from matplotlib.colors import to_rgb
    from matplotlib.patches import Rectangle

    fig = _frame(
        row,
        z,
        len(x),
        "Localización de fibras",
        "El recuadro en la TC delimita la ampliación de la segunda fila. La última fila usa el corte completo.",
        rows=3,
    )
    top, left, side = zoom
    region = np.s_[top : top + side, left : left + side]

    limits = np.percentile(ct, [0.5, 99.5])
    for i, box, label in [
        (0, np.s_[:, :], "TC · anotaciones humanas"),
        (1, region, f"Detalle · {side * 9} × {side * 9} µm"),
    ]:
        ax = _panel(fig, i, 0, label)
        ax.imshow(
            ct[box],
            cmap="gray",
            vmin=limits[0],
            vmax=limits[1],
            interpolation="nearest",
        )
        ax.autoscale(False)
        if i == 0:
            ax.add_patch(
                Rectangle(
                    (left - 0.5, top - 0.5),
                    side,
                    side,
                    fill=False,
                    edgecolor="white",
                    lw=1,
                    linestyle="--",
                )
            )
        ax.scatter(
            x - i * left,
            y - i * top,
            s=4.2 if i == 0 else 10,
            c=np.where(family == 1, _V, _H),
            linewidths=0.25,
            edgecolors=_BG,
        )
    ax = _panel(fig, 2, 0, "Top 10 % del volumen")

    def note(u, v, label, color=_DIM):
        ax.text(
            u, v, label, color=color, fontsize=10, transform=ax.transAxes, va="center"
        )

    note(0.01, 0.92, "Familias del detalle", _TEXT)
    note(0.01, 0.81, "●  V  vertical", _V)
    note(0.48, 0.81, "●  H  horizontal", _H)
    note(0.01, 0.64, "Anotaciones sobre la máscara", _TEXT)
    for i, (color, mark, label) in enumerate(_MARKS):
        ax.scatter(
            0.03, 0.52 - 0.105 * i, c=color, marker=mark, s=24, transform=ax.transAxes
        )
        note(0.10, 0.52 - 0.105 * i, label)
    note(0.01, 0.13, "Gris · Top 10 % de cada cubo")
    note(0.01, 0.035, "Sin anotar · estado desconocido")
    summary = {}
    for j, (key, name) in enumerate(_MODELS, 1):
        v, h, mask, cutoff = planes[key]
        _panel(fig, 0, j, name).imshow(
            v + h, cmap="magma", vmin=0, vmax=1, interpolation="nearest"
        )
        rgb = v[region][..., None] * np.array(to_rgb(_V)) + h[region][
            ..., None
        ] * np.array(to_rgb(_H))
        _panel(fig, 1, j, "Familias V y H").imshow(
            rgb.clip(0, 1), interpolation="nearest"
        )
        correct = np.where(family == 1, v[y, x] > h[y, x], h[y, x] > v[y, x])
        classes = np.where(mask[y, x], np.where(correct, 0, 2), 1)
        exact, missed, wrong = np.bincount(classes, minlength=3).tolist()
        summary[key] = {
            "cutoff": cutoff,
            "exact": exact,
            "missed": missed,
            "wrong_family": wrong,
        }
        ax = _panel(
            fig,
            2,
            j,
            f"{exact}/{len(x)} aciertos  ({100 * exact / len(x):.1f} %)".replace(
                ".", ","
            ),
        )
        ax.imshow(mask, cmap="gray", vmin=0, vmax=2, interpolation="nearest")
        ax.autoscale(False)
        for i, (color, mark, _) in enumerate(_MARKS):
            use = classes == i
            ax.scatter(
                x[use],
                y[use],
                marker=mark,
                c=color,
                s=6 if i == 1 else 4,
                linewidths=0.7 if i == 1 else 0,
            )
    _save(fig, out)
    return summary


def _temperature(row, z, support, planes, out):
    fig = _frame(
        row,
        z,
        support,
        "Efecto de la temperatura",
        "Cada fila usa el mismo mapa. La temperatura modifica el contraste y conserva el orden de presencia.",
        rows=len(_MODELS),
    )
    for i, (key, label) in enumerate(_MODELS):
        p = np.clip(planes[key][0] + planes[key][1], 0.0, 1.0).astype(float)
        for j, t in enumerate(_TEMPS):
            ax = _panel(
                fig,
                i,
                j,
                f"{label}   ·   T = {t:g}".replace(".", ","),
            )
            ax.imshow(
                p if t == 1 else expit(logit(p) / t),
                vmin=0,
                vmax=1,
                cmap="magma",
                interpolation="nearest",
            )
    _save(fig, out)


def render(row: dict, stage: Path, dest: Path) -> dict:
    """Render aligned views of the most densely annotated S1A slice."""
    shape = tuple(row["shape"])
    points, families = annotated_cells(row, stage / "truth.bin")
    if not len(points):
        raise ValueError("No known family for a comparison slice")
    z = int(np.bincount(points[:, 0], minlength=shape[0]).argmax())
    plane = points[:, 0] == z
    y, x = points[plane, 1:].T
    family = families[plane]
    zoom = _zoom(y, x, family, shape[1:])
    if (stage / "ct.u8").stat().st_size != int(np.prod(shape)):
        raise ValueError("Incorrect CT size")
    ct = np.memmap(stage / "ct.u8", "u1", "r", shape=shape)[z]
    planes = {key: _plane(stage / (key + ".f32"), shape, z) for key, _ in _MODELS}
    metadata = _overview(row, z, ct, y, x, family, zoom, planes, dest / "maps.png")
    _temperature(row, z, len(x), planes, dest / "temperatures.png")
    return {
        "z": z,
        "support": len(x),
        "zoom_yx": list(zoom[:2]),
        "zoom_side": zoom[2],
        "models": metadata,
    }
