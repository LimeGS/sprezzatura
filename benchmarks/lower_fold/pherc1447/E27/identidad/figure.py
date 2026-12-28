"""Plot source anchors, field labels and paired, co-registered CT slices."""

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from local27 import BASE, R, inputs, parent, read, require
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D

from audit import FOLDER
from extract import COORD, membership


def section(xyz, t, plane):
    z = xyz[:, 2] - plane
    g = t[((z[t] >= 0).sum(1) > 0) & ((z[t] < 0).sum(1) > 0)]
    h = np.roll(g, -1, axis=1)
    take = (z[g] >= 0) != (z[h] >= 0)
    i, j = g[take], h[take]
    a = z[i] / (z[i] - z[j])
    return (xyz[i, :2] * (1 - a[:, None]) + xyz[j, :2] * a[:, None]).reshape(-1, 2, 2)


def run():
    d = dict(np.load(FOLDER / "anchors.npz"))
    m = d["origin"] == 90
    cls = membership(d["A"], 90)
    q = d["xyz"]
    z, f = np.unique(np.rint(q[m & (cls == 1), 2]).astype(int), return_counts=True)
    plane = int(z[f.argmax()])
    require(plane == 21641, "modal integer z")
    meta = read(parent(COORD, "AB") / "done.json")
    co = np.array(meta["ct_lo_zyx"])
    im = inputs(meta)[plane - co[0]]
    extent = [
        co[2] - 0.5,
        co[2] + im.shape[1] - 0.5,
        co[1] + im.shape[0] - 0.5,
        co[1] - 0.5,
    ]
    ink = "#132938"
    colors = ["#347775", "#c14425", "#6c6a68", "#bf9c69"]
    line = ["#fff937", "#34f3fb"]
    bg = "#faf9f6"
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10.0,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#9da8aa",
            "axes.labelcolor": ink,
            "axes.titlecolor": ink,
            "text.color": ink,
            "xtick.color": ink,
            "ytick.color": ink,
        }
    )
    fig, ax = plt.subplots(2, 2, figsize=(13, 9), dpi=160, facecolor=bg)
    fig.subplots_adjust(
        left=0.075, right=0.965, bottom=0.138, top=0.832, wspace=0.205, hspace=0.52
    )
    fig.text(
        0.075,
        0.95,
        "PHerc1447    /    E27    /    IDENTIDAD EN EL PLIEGUE D",
        color=colors[0],
        size=11,
        weight="bold",
    )
    fig.text(
        0.075,
        0.9,
        "¿Dónde discrepan las etiquetas de E23 y el control?",
        fontsize=21,
        weight="bold",
    )
    fig.text(
        0.075,
        0.865,
        "12.065 anclas brillantes de E23 −90, seleccionadas en 21.634 < Z < 21.679. El color indica proximidad a las mallas A a dos vóxeles.",
        size=11,
    )
    for i, xy in enumerate(((q[:, 0], q[:, 1]), (q[:, 2], d["level"]))):
        a = ax[0, i]
        a.set_facecolor(bg)
        a.grid(color="#d9e3e3", lw=0.7, zorder=-1)
        a.ticklabel_format(useOffset=False)
        for k in (0, 3, 1):
            mask = m & (cls == k)
            a.scatter(
                xy[0][mask],
                xy[1][mask],
                s=6 if k == 1 else 4,
                c=colors[k],
                alpha=0.8 if k == 1 else 0.4,
                lw=0,
                zorder=3,
            )
    ax[0, 0].set(
        title="Ubicación en el CT · proyección XY",
        xlabel="X  (vóxeles)",
        ylabel="Y  (vóxeles)",
        xlim=(2891, 3019),
        ylim=(5186, 5106),
    )
    box = plt.Rectangle(
        (2921, 5128), 77, 38, fill=False, ls="--", lw=1.1, color=ink, zorder=4
    )
    ax[0, 0].add_patch(box)
    ax[0, 1].set(
        title="Nivel continuo del campo original",
        xlabel="Z  (vóxeles)",
        ylabel="Nivel de vuelta",
        xlim=(21633, 21680),
        ylim=(-91.5, -88.9),
        yticks=[-91, -90.5, -90, -89.5, -89],
    )
    ax[0, 1].axvline(plane, c=ink, lw=1.1, ls="--", zorder=4)
    for a in ax[0]:
        a.title.set_weight("bold")
    names = ["Solo −90 · 9.297", "Solo −91 · 1.047", "Ninguna · 1.721"]
    fig.legend(
        [
            Line2D([], [], linestyle="none", marker="o", color=colors[k], ms=7)
            for k in (0, 1, 3)
        ],
        names,
        loc="center",
        bbox_to_anchor=(0.5, 0.466),
        ncol=3,
        frameon=False,
        fontsize=11,
    )
    for i, source in enumerate(("E23", "AB")):
        a = ax[1, i]
        a.imshow(
            im,
            cmap="gray",
            origin="upper",
            extent=extent,
            interpolation="nearest",
            vmin=0,
            vmax=220,
        )
        for j, n in enumerate((90, 91)):
            f = (
                R / f"code/refs/E23{n}.npz"
                if i == 0
                else BASE / f"ensemble/AB{n}/mesh.npz"
            )
            with np.load(f) as mesh:
                x, t = (
                    [mesh[k] for k in ("p", "t")]
                    if i == 0
                    else [mesh[k] for k in ("xyz_vox", "tri")]
                )
            segments = section(x, t, plane)
            for color, width in [("#14222a", 2.4), (line[j], 1.14)]:
                a.add_collection(
                    LineCollection(segments, colors=color, linewidths=width)
                )
        a.set_xlim(2921, 2998)
        a.set_ylim(5166, 5128)
        a.ticklabel_format(useOffset=False)
        a.set_xlabel("X  (vóxeles)")
        a.set_ylabel("Y  (vóxeles)")
        a.set_title(
            ("Mallas E23" if not i else "Mallas A ensambladas") + "  ·  Z = 21.641",
            fontweight="bold",
        )
        a.plot([2924, 2934], [5163, 5163], color="white", lw=2)
        a.text(
            2929,
            5161.5,
            "86,4 µm",
            ha="center",
            size=9,
            color="white",
            bbox={
                "facecolor": "#162532",
                "alpha": 0.85,
                "edgecolor": "none",
                "pad": 1.0,
            },
        )
    fig.text(
        0.075,
        0.053,
        "Corte del CT original en el recuadro. El plano concentra más anclas discordantes tras redondear Z al entero más próximo.",
        size=10,
    )
    fig.text(
        0.075,
        0.024,
        "La línea amarilla indica −90 y la celeste, −91. Las curvas son intersecciones con triángulos. No identifican por sí solas la hoja real.",
        size=10,
    )
    fig.savefig(FOLDER / "identidad.png", facecolor=bg)
    plt.close(fig)


if __name__ == "__main__":
    run()
