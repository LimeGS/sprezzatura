"""Show witness locations and displacement from the seam, in CT coordinates."""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def plot(path):
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.8), sharex=True, sharey=True)
    fig.subplots_adjust(
        top=0.79, bottom=0.16, left=0.085, right=0.965, wspace=0.13, hspace=0.38
    )
    fig.patch.set_facecolor("#f7f6ef")
    fig.text(
        0.08,
        0.925,
        "PHerc1447    /    E26    /    LÍMITE ENTRE BLOQUES",
        fontsize=11,
        color="#00665a",
        weight="bold",
    )
    fig.text(
        0.08,
        0.86,
        "Cruces de la misma vuelta en la frontera X = 3.072",
        fontsize=22,
        color="#152b31",
        weight="bold",
    )
    for ax, key, title in zip(
        axes.ravel(),
        ["AB90", "CD90", "AB91", "CD91"],
        ["A · −90", "C · −90", "A · −91", "C · −91"],
    ):
        p = np.load(path / f"seam-{key}.npz")["xyz_voxels"]
        ax.set_facecolor("#e2e9e6")
        ax.set_axisbelow(True)
        ax.grid(color="white", lw=1)
        ax.scatter(
            p[:, 1],
            p[:, 2],
            c=np.where(p[:, 0] >= 3072, "#a44a20", "#00665a"),
            s=8,
            alpha=0.7,
            edgecolors="none",
        )
        ax.set_title(title, loc="left", weight="bold", color="#152b31")
        ax.set_title(f"{len(p):,} pares", loc="right", fontsize=11, color="#42555a")
        ax.tick_params(length=0, pad=6, labelsize=9)
        ax.set_aspect("equal", adjustable="box")
        ax.spines[:].set_visible(False)
        ax.set(xlim=(4572, 5092), ylim=(21500, 21636))
        ax.ticklabel_format(axis="both", style="plain", useOffset=False)
    for ax in axes[:, 0]:
        ax.set_ylabel("Z · vóxeles")
    for ax in axes[1]:
        ax.set_xlabel("Y · vóxeles")
    fig.text(0.085, 0.075, "X < 3.072", color="#00665a", weight="bold")
    fig.text(0.19, 0.075, "X ≥ 3.072", color="#a44a20", weight="bold")
    fig.text(
        0.30,
        0.075,
        "Cada punto representa un par de caras. Los puntos pueden superponerse.",
        color="#42555a",
    )
    fig.text(
        0.085,
        0.036,
        "ZYX (168, 8, 5) y (168, 8, 6)    ·    Vóxel de 8,64 µm    ·    Escala física idéntica en los cuatro paneles",
        fontsize=10,
        color="#42555a",
    )
    fig.savefig(path / "costura.png", dpi=155)
    fig.savefig(path / "miniatura.png", dpi=65)


if __name__ == "__main__":
    plot(Path(sys.argv[1]))
