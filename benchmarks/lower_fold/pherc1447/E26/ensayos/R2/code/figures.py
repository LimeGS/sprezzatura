"""Plot measured fields and CT samples from E26 R2."""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from PIL import Image

from campaign import block, read
from join import root

b = block((169, 9, 5))
ink = "#142d34"
red = "#d94124"
teal = "#037c78"
bg = "#f5f4ec"


def uv():
    fig, axes = plt.subplots(1, 2, figsize=(12, 6.8), facecolor=bg)
    fig.subplots_adjust(left=0.045, right=0.955, top=0.79, bottom=0.19, wspace=0.055)
    fig.text(
        0.046,
        0.917,
        "PHerc1447    /    E26 R2    /    ZYX (169, 9, 5)    /    −90",
        color=teal,
        weight="bold",
        size=11,
    )
    fig.text(
        0.046,
        0.843,
        "Un píxel puede corresponder a varios puntos del papiro",
        size=20,
        color=ink,
        weight="bold",
    )
    for ax, g, label in zip(axes, ("AB", "CD"), ("A  ·  Control", "C  ·  E24")):
        z = np.load(root / f"overlap-{g}.npz")
        im = np.asarray(Image.open(root / f"layers-{g}90.png"))
        info = read(root / f"overlap-{g}.json")
        ax.imshow(im, cmap="gray", vmin=0, vmax=230)
        mat = np.zeros((*im.shape, 4))
        mat.reshape(-1, 4)[z["pixel"]] = [0.06, 0.93, 0.85, 0.89]
        mat.reshape(-1, 4)[z["bridge_tri"].ravel()] = [1, 0.27, 0.06, 1.0]
        ax.imshow(mat, interpolation="nearest")
        hit = np.unique(z["bridge_tri"])
        ax.scatter(hit % im.shape[1], hit // im.shape[1], s=4, color=red, lw=0)
        ax.set_axis_off()
        ax.set_title(
            label
            + "     "
            + f"{info['over2']:,} / {info['owned_pixels']:,}".replace(",", ".")
            + " píxeles ambiguos",
            size=11,
            loc="left",
            color=ink,
        )
    fig.legend(
        [
            Line2D([], [], marker="s", ls="", color=teal),
            Line2D([], [], marker="s", ls="", color=red),
        ],
        [
            "Muestras separadas por más de 2 vóxeles",
            "Vértices de caras con cruces entre vueltas",
        ],
        loc="lower left",
        bbox_to_anchor=(0.035, 0.114),
        frameon=False,
        ncol=2,
        fontsize=11,
    )
    fig.text(
        0.046,
        0.072,
        "CT del primer impacto sobre el OBJ con halo, a 8,64 µm. Marcas en la superficie propia. Las coordenadas UV son locales.",
        color=ink,
        size=10,
    )
    fig.savefig(root / "ambiguedad.png", dpi=150)
    plt.close(fig)


def seam():
    fig, axes = plt.subplots(
        2, 2, figsize=(12, 7.7), facecolor=bg, sharex=True, sharey=True
    )
    fig.subplots_adjust(
        left=0.098, right=0.96, top=0.78, bottom=0.16, wspace=0.09, hspace=0.32
    )
    fig.text(
        0.058,
        0.925,
        "PHerc1447    /    E26 R2    /    X = 3.072",
        color=teal,
        weight="bold",
        size=11,
    )
    fig.text(
        0.058,
        0.86,
        "La misma frontera, reconstruida en un dominio común",
        size=20,
        color=ink,
        weight="bold",
    )
    for ax, g in zip(axes.flat, ["AB90", "AB91", "CD90", "CD91"]):
        z = np.load(root / f"join-{g}.npz")
        old = np.load(root.parent / "merged" / f"seam-{g}.npz")["xyz_voxels"]
        p = z["xyz_vox"][z["seam"]]
        ax.scatter(old[:, 1], old[:, 2], s=12, c=red, alpha=0.54, lw=0)
        from matplotlib.collections import LineCollection

        ax.add_collection(LineCollection(p[:, :, 1:], colors=teal, linewidths=1))
        ax.set_title(
            f"{g[0]} / {g[1]}   ·   −{g[2:]}          {len(old)} → 0 cruces",
            color=ink,
            fontsize=11,
            loc="left",
        )
        ax.set_facecolor("white")
        ax.spines[["right", "top"]].set_visible(False)
        ax.set_aspect("equal", adjustable="box")
        ax.autoscale()
        ax.tick_params(labelsize=8)
    axes[0, 0].set_ylabel("Z (vóxeles)")
    axes[1, 0].set_ylabel("Z (vóxeles)")
    fig.text(
        0.098,
        0.092,
        "Naranja · testigos de cruces previos       Verde · aristas compartidas tras el corte       Eje horizontal · Y (vóxeles)",
        color=ink,
        size=10,
    )
    fig.text(
        0.098,
        0.047,
        "Proyección YZ. La unión se probó en una sola frontera entre dos núcleos. No evalúa el cierre de 360°.",
        color=ink,
        size=10,
    )
    fig.savefig(root / "frontera.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    uv()
    seam()
