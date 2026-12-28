"""Orthogonal projection of the largest endpoint correction in A −91."""

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection


def plot():
    d = np.load("curves-AB91.npz")
    x = d["original"]
    y = d["aligned"]
    g = np.linalg.norm(x[:, 0] - x[:, 1], axis=2)
    i, j = np.unravel_index(g.argmax(), g.shape)
    origin = y[i, 0, j]
    diff = x[i, 1, j] - x[i, 0, j]
    up = diff / np.linalg.norm(diff)
    mask = (np.linalg.norm(y[:, 0] - origin, axis=2).min(1) < 5) & (
        np.sort(d["tile"], 1) == np.sort(d["tile"][i])
    ).all(1)
    row = (y[mask, 0] - origin).reshape(-1, 3)
    right = np.linalg.svd(row - (row @ up)[:, None] * up, full_matrices=False)[2][0]
    if right[0] < 0:
        right *= -1
    proj = np.column_stack((right, up))
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.6), dpi=157)
    fig.subplots_adjust(top=0.74, bottom=0.25, left=0.055, right=0.98, wspace=0.12)
    fig.patch.set_facecolor("#fafaf7")
    fig.text(
        0.052,
        0.91,
        "PHerc1447   /   E27     •     A −91     •     Costura entre bloques",
        fontsize=17,
        weight="bold",
        color="#172e36",
    )
    fig.text(
        0.052,
        0.84,
        "Mayor diferencia entre extremos emparejados en el núcleo. Proyección ortogonal local en vóxeles de CT.",
        fontsize=11,
        color="#33535b",
    )
    fmt = lambda v: f"{v:.3f}".replace(".", ",")
    for irow, (ax, pts) in enumerate(zip(axes, (x, y))):
        q = (pts[mask] - origin) @ proj
        # Stable colour order by source tile. One solid line when both coincide.
        order = np.argsort(d["tile"][mask], axis=1)
        q = q[np.arange(len(q))[:, None], order]
        for k, color in (
            [(0, "#006678"), (1, "#ce5a24")] if not irow else [(0, "#087f5b")]
        ):
            z = q[:, k]
            ax.add_collection(LineCollection(z, linewidths=2.2, colors=color))
            ax.scatter(
                *z.reshape(-1, 2).T,
                s=23,
                c=color,
                edgecolors="white",
                linewidth=0.6,
                zorder=4,
            )
        if not irow:
            ax.plot(*((x[i, :, j] - origin) @ proj).T, c="#36303c", lw=1.2, ls=":")
        focus = (x[i, :, j].mean(0) - origin) @ proj
        ax.set_xlim(-4, 4)
        ax.set_ylim(focus[1] - 1.8, focus[1] + 1.8)
        ax.set_aspect("equal")
        ax.grid(color="#cad9dd", alpha=0.45, linewidth=0.7)
        for s in ax.spines.values():
            s.set_color("#b9c7c7")
        ax.tick_params(labelsize=9, colors="#45626d")
        ax.set_title(
            (
                "Dos OBJ separados   ·   " + fmt(g.max()) + " vóx."
                if not irow
                else "Derivado con semiaristas parejas   ·   0 vóx."
            ),
            fontsize=12,
            loc="left",
            pad=12,
            color="#13363f",
            weight="bold",
        )
    tiles = np.sort(d["tile"][i])
    fig.text(
        0.053,
        0.15,
        "Bloque " + str(tiles[0]),
        color="#006678",
        weight="bold",
        fontsize=11,
    )
    fig.text(
        0.18,
        0.15,
        "Bloque " + str(tiles[1]),
        color="#ce5a24",
        weight="bold",
        fontsize=11,
    )
    fig.text(
        0.54,
        0.15,
        "Extremos coincidentes en XYZ",
        color="#087f5b",
        weight="bold",
        fontsize=11,
    )
    fig.text(
        0.053,
        0.07,
        "Paso de CT de 8,64 µm. Se conservan las caras de origen y los índices por bloque. La unión no corrige defectos internos.",
        color="#395b64",
        fontsize=10,
    )
    fig.savefig("costura.png")
    plt.close(fig)


if __name__ == "__main__":
    plot()
