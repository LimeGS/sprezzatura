"""Render the native YZ voxels behind exact traces of the paired meshes."""

import sys
from pathlib import Path

import numpy as np
from sections import BG, COLORS, FG, MUTED, LineCollection, plane_segments, plt

from experiment24 import CENTER, Scan


def view(scan, root):
    W, H = 2040, 2610
    fig = plt.figure(figsize=(W / 100, H / 100), dpi=100, facecolor=BG)

    def text(x, y, s, size=32, c=FG, bold=False):
        fig.text(
            x / W,
            1 - y / H,
            s,
            color=c,
            size=0.72 * size,
            va="top",
            weight="bold" if bold else "normal",
        )

    text(54, 34, "PHerc1447   /   Núcleo del pliegue inferior", 47, bold=True)
    text(1500, 37, "━   −90", 41, COLORS[0], True)
    text(1760, 37, "━   −91", 41, COLORS[1], True)
    text(
        54,
        105,
        "Mismos cortes del CT   ·   8,64 µm por vóxel   ·   Cada línea muestra dónde la malla atraviesa el corte.",
        33,
        MUTED,
    )
    text(54, 190, "Antes    /    E23", 40, bold=True)
    text(1032, 190, "Después    /    E24 local", 40, bold=True)
    _mx, my, mz = CENTER - scan.co
    for col, stage in enumerate(("E23", "joint")):
        mesh = []
        for n in (90, 91):
            with np.load(root / f"{stage}{n}.npz") as z:
                mesh.append((z["t"], z["p"]))
        for row, x in enumerate((2931, 2941, 2963, 2981)):
            a = fig.add_axes(
                [
                    (54 + col * 978) / W,
                    1 - (250 + row * 549 + 528) / H,
                    954 / W,
                    528 / H,
                ]
            )
            im = scan.ct[mz - 23 : mz + 24, my - 42 : my + 43, x - scan.co[0]]
            a.imshow(
                im,
                cmap="gray",
                origin="lower",
                extent=(-42.5, 42.5, -23.5, 23.5),
                vmin=30,
                vmax=182,
                interpolation="nearest",
            )
            for color, (f, p) in zip(COLORS, mesh):
                lines = (plane_segments(f, p, 0, x) - CENTER)[:, :, 1:]
                a.add_collection(LineCollection(lines, colors=color, linewidths=2.05))
            a.text(
                0.018,
                0.965,
                f"X = {x}",
                size=20,
                transform=a.transAxes,
                va="top",
                color="white",
                bbox={"facecolor": BG, "alpha": 0.9, "edgecolor": "none", "pad": 6},
            )
            a.set(xlim=(-42.5, 42.5), ylim=(-23.5, 23.5))
            a.axis("off")
    text(
        54,
        2470,
        "Zona D   ·   Ventana de 85 × 47 vóxeles   ·   Y hacia la derecha, Z hacia arriba.",
        33,
        FG,
    )
    text(
        54,
        2521,
        "Los cortes impares se reservaron para evaluar el ajuste local al CT.",
        31,
        MUTED,
    )
    fig.add_artist(
        LineCollection(
            [
                [
                    (1757 / W, 1 - 2491 / H),
                    ((1757 + 100 / 8.64 * 954 / 85) / W, 1 - 2491 / H),
                ]
            ],
            transform=fig.transFigure,
            colors=FG,
            linewidths=5,
        )
    )
    text(1759, 2514, "100 µm", 32)
    fig.savefig(
        root / "PHerc1447-E24-nucleo.jpg", pil_kwargs={"quality": 95, "subsampling": 0}
    )
    plt.close(fig)


if __name__ == "__main__":
    view(Scan(Path(sys.argv[1]), Path(sys.argv[2])), Path(sys.argv[3]))
