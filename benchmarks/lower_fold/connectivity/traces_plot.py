"""Real CT reformat along a ridge and distances to triangle surfaces in 3D."""

import json
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import map_coordinates
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from paths import tensor
from sections import BG, COLORS, FG, MUTED, plt


def clusters(pts, r):
    if not len(pts):
        return 0
    graph = cKDTree(pts).sparse_distance_matrix(
        cKDTree(pts), r, output_type="coo_matrix"
    )
    return int(connected_components(graph, directed=False, return_labels=False))


def main(work, src, extra):
    W, H = 1900, 1550
    fig = plt.figure(figsize=(W / 100, H / 100), dpi=100, facecolor=BG)

    def text(x, y, s, size=30, color=FG, bold=False):
        fig.text(
            x / W,
            1 - y / H,
            s,
            fontsize=size * 0.72,
            color=color,
            weight="bold" if bold else "normal",
            va="top",
        )

    text(54, 36, "PHerc1447   /   Una misma traza en el CT 3D", 46, bold=True)
    text(
        56,
        110,
        "En verde, el recorrido medido sobre la textura del CT. Las curvas indican la distancia a cada malla.",
        30,
        MUTED,
    )
    text(
        56,
        158,
        "El corte sigue la traza. Cada paso horizontal equivale a 2 vóxeles. La longitud total es de 207 µm.",
        30,
        MUTED,
    )
    text(1390, 45, "━  −90", 35, COLORS[0], True)
    text(1630, 45, "━  −91", 35, COLORS[1], True)
    stats = {}
    for i, (s, title, vol, stage) in enumerate(
        [
            ("B", "B   /   Antes", extra, "before"),
            ("B", "B   /   Después", extra, "after"),
            ("D", "D   /   Núcleo sin corregir", src, "before"),
        ]
    ):
        z = np.load(work / f"delivery/surface_{s}.npz")
        delta = (z["before90"] - z["before91"])[:, [0, -1]]
        sel = (delta.max(1) > 2) & (delta.min(1) < -2)
        centres = z["paths"][sel, 6]
        k = int(
            np.flatnonzero(sel)[
                np.linalg.norm(centres - centres.mean(0), axis=1).argmin()
            ]
        )
        p = z["paths"][k]
        y = 242 + 395 * i
        text(56, y, title, 34, FG, True)
        text(960, y, "Distancia a los triángulos en vóxeles", 29, MUTED)
        ct = np.load(vol / "ct.npy", "r")
        co = np.array(json.loads((vol / "frame.json").read_text())["ct_origin_xyz"])
        # Reformat along the path with transverse axis from CT at the central seed.
        _, basis = tensor(ct, p[6:7] - co)
        n = basis[0, :, 2]
        if n[2] < 0:
            n = -n
        v = np.arange(-5, 5.01, 0.1)
        u = np.arange(-12, 12.01, 0.1)
        q = np.stack([np.interp(u, np.arange(-12, 13, 2), col) for col in p.T], 1)
        plane = q[None] + v[:, None, None] * n
        gray = map_coordinates(
            ct,
            (plane - co).transpose(2, 0, 1)[::-1],
            order=1,
            output=float,
            cval=np.nan,
        )
        if not np.isfinite(gray).all():
            raise ValueError("Missing CT")
        ax = fig.add_axes([56 / W, 1 - (y + 63 + 309) / H, 820 / W, 309 / H])
        ax.imshow(
            gray,
            origin="lower",
            extent=(-12, 12, -5, 5),
            aspect="auto",
            cmap="gray",
            vmin=30,
            vmax=182,
        )
        ax.plot(
            np.arange(-12, 13, 2),
            np.zeros(13),
            "o-",
            color="#37ea97",
            ms=6,
            lw=1.8,
            markeredgecolor="#15342b",
        )
        ax.set_axis_off()
        ax = fig.add_axes(
            [1015 / W, 1 - (y + 63 + 276) / H, 798 / W, 276 / H], facecolor=BG
        )
        for m, col in zip([90, 91], COLORS):
            ax.plot(
                np.arange(-12, 13, 2), z[stage + str(m)][k], "-o", color=col, lw=3, ms=6
            )
        ax.grid(color="#344344")
        ax.set_xlim(-12.4, 12.4)
        ax.set_ylim(-0.4, 16)
        ax.set_yticks([0, 4, 8, 12, 16])
        ax.set_xticks([-12, -8, -4, 0, 4, 8, 12])
        ax.tick_params(labelsize=17, colors=MUTED, length=0, pad=9)
        for spine in ax.spines.values():
            spine.set_visible(False)
        stats[s] = {
            "example": k,
            "xyz": p[6].tolist(),
            "opposite": len(centres),
            "seed_clusters": {str(r): clusters(centres, r) for r in [1, 2, 3, 5]},
        }
    text(
        56,
        1453,
        "Ejemplos elegidos entre trazas con extremos más próximos a vueltas distintas en E22, con más de 2 vóxeles de margen.",
        26,
        MUTED,
    )
    text(
        56,
        1493,
        "El eje horizontal mide la distancia recorrida desde el cruce. Cambiar de malla cercana no identifica por sí solo la hoja.",
        26,
        MUTED,
    )
    fig.savefig(
        work / "trazas.jpg", facecolor=BG, pil_kwargs={"quality": 96, "subsampling": 0}
    )
    (work / "delivery/examples.json").write_text(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:4]))
