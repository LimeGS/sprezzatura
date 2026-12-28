"""Display true plane intersections with native voxels, in a fixed CT window."""

import json
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.collections import LineCollection

from audit_crossings import load, topo

BG = "#10181b"
FG = "#f1f5f5"
MUTED = "#c0d0d2"
COLORS = ["#27e6ec", "#ffad36"]
W, H = 2040, 2340


def plane_segments(t, coords, axis, plane):
    points = coords[t]
    d = points[..., axis] - plane
    eligible = (d.min(1) < 0) & (d.max(1) > 0)
    points = points[eligible]
    d = d[eligible]
    hits = (d < 0) ^ (np.roll(d, -1, axis=1) < 0)
    i, j = np.nonzero(hits)
    r = (j + 1) % 3
    weight = d[i, j] / (d[i, j] - d[i, r])
    return (points[i, j] + weight[:, None] * (points[i, r] - points[i, j])).reshape(
        -1, 2, 3
    )


def main(work, src, ext):
    sites = [
        ((3268, 5402, 21584), 1, "A   ·   Contacto en la vuelta −90", "136 → 0"),
        (
            (3443, 4916, 21466),
            0,
            "B   ·   Continuación hacia el borde del recorte",
            "704 → 0",
        ),
        ((2982, 4698, 21219), 0, "C   ·   Corrección de las dos vueltas", "336 → 0"),
        ((2939, 5140, 21631), 0, "D   ·   Núcleo que sigue en conflicto", "868 → 868"),
    ]
    fig = plt.figure(figsize=(W / 100, H / 100), dpi=100, facecolor=BG)

    def text(x, y, label, size=31, color=FG, bold=False, align="left"):
        fig.text(
            x / W,
            1 - y / H,
            label,
            fontsize=size * 0.72,
            weight="bold" if bold else "normal",
            ha=align,
            va="top",
            color=color,
        )

    text(56, 30, "PHerc1447   /   Seguimiento en el CT", 46, bold=True)
    text(1490, 38, "━   −90", 37, COLORS[0], True)
    text(1760, 38, "━   −91", 37, COLORS[1], True)
    text(
        58,
        100,
        "Las líneas muestran dónde corta cada malla el mismo plano del CT. Los conteos corresponden a cada zona 3D.",
        29,
        MUTED,
    )
    text(55, 169, "Antes   ·   E22", 35, bold=True)
    text(1043, 169, "Después   ·   E23", 35, bold=True)
    seg = {}
    for n in [90, 91]:
        mesh = load(work / "aligned/union/refs", [], n)
        pos = load(work / "aligned/union/refs", [work / "aligned/union"], n)["p"]
        tri = topo(mesh)
        for i, (center, axis, _, _) in enumerate(sites):
            c = np.array(center)
            mask = (np.abs(mesh["p"] - c) < [80, 80, 55]).all(1)
            small = tri[mask[tri].any(1)]
            for j, pts in enumerate((mesh["p"], pos)):
                seg[i, j, n] = plane_segments(small, pts, axis, center[axis])
    for i, (center, axis, label, change) in enumerate(sites):
        y = 235 + i * 507
        folder = ext if i == 1 else src
        ct = np.load(folder / "ct.npy", "r")
        org = np.array(json.loads((folder / "frame.json").read_text())["ct_origin_xyz"])
        z0 = center[2] - org[2]
        a0 = center[1 - axis] - org[1 - axis]
        slice0 = center[axis] - org[axis]
        shape = [slice(z0 - 20, z0 + 21), None, None]
        shape[2 - axis] = slice0
        shape[1 + axis] = slice(a0 - 44, a0 + 45)
        raw = ct[tuple(shape)]
        text(57, y, label, 30, FG, True)
        text(
            1043,
            y,
            "XY"[axis]
            + " = "
            + str(center[axis])
            + "   ·   "
            + ("XZ" if axis == 1 else "YZ"),
            28,
            MUTED,
        )
        text(1983, y, "Pares cruzados   " + change, 29, "#f3cb84", True, "right")
        assert raw.shape == (41, 89)
        for j in [0, 1]:
            ax = fig.add_axes(
                [(56 + 987 * j) / W, 1 - (y + 46 + 432) / H, 940 / W, 432 / H]
            )
            ax.imshow(
                raw,
                origin="lower",
                cmap="gray",
                interpolation="nearest",
                vmin=30,
                vmax=182,
                extent=[-44.5, 44.5, -20.5, 20.5],
            )
            for n, clr in zip([90, 91], COLORS):
                a = (seg[i, j, n] - np.array(center))[:, :, [1 - axis, 2]]
                ax.add_collection(
                    LineCollection(a, colors=clr, linewidth=2.15, capstyle="round")
                )
            ax.set_xlim(-44.5, 44.5)
            ax.set_ylim(-20.5, 20.5)
            ax.set_axis_off()
            ax.plot(
                [-40, -28.426], [-17, -17], lw=3, color="white", solid_capstyle="butt"
            )
    text(
        56,
        2279,
        "Barra blanca de 100 µm   ·   8,64 µm por vóxel   ·   Cuatro cortes del CT original",
        28,
        MUTED,
    )
    fig.savefig(
        work / "secciones.jpg",
        facecolor=BG,
        pil_kwargs={"quality": 96, "subsampling": 0},
    )


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:4]))
