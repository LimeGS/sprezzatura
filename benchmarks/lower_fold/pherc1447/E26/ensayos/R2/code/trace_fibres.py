"""Inspect two distinct offsets. Map rotation back to the unshifted CT sheet as well."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from campaign import read, require, save

root = Path(__file__).resolve().parents[1] / "fibres"


def lineDistance(x, y):
    d = np.diff(y, axis=0)
    q = x[:, None] - y[None, :-1]
    a = np.clip((q * d).sum(2) / (d * d).sum(1), 0, 1)
    return np.linalg.norm(q - a[:, :, None] * d, axis=2).min(1)


def crossing(xyz):
    i = np.flatnonzero(np.diff(xyz[:, 0] >= 3072))
    require(len(i) == 1, "single span crossing")
    p, q = xyz[i[0] : i[0] + 2]
    return p + (q - p) * ((3072 - p[0]) / (q[0] - p[0]))


def main():
    fig, axes = plt.subplots(1, 2, figsize=(12, 7.5), facecolor="#f6f5ef")
    fig.subplots_adjust(left=0.045, right=0.955, bottom=0.16, top=0.83, wspace=0.045)
    fig.text(
        0.045,
        0.93,
        "PHerc1447    /    −91    /    TURＮ-SLIM    /    ATLAS-FIBER-2D".replace(
            "Ｎ", "N"
        ),
        fontsize=11,
        weight="bold",
        color="#117871",
    )
    fig.text(
        0.045,
        0.87,
        "Dos trazas candidatas atraviesan el mismo plano de corte",
        fontsize=19,
        weight="bold",
        color="#13373a",
    )
    result = {}
    plane = []
    curves = []
    base = np.load(root / "AB91/input.npz")
    for ax, d in zip(axes, (-2, -4)):
        src = root / f"seam-91-{d:+d}" / "rot90"
        data = np.load(src / "trace_xy_xyz_fiber_span_idx.npy")
        meta = read(src / "fibers.json")["fibers"][0]
        require(
            len(data) == len(meta["spans"][0]["points"])
            and np.all(np.diff(data[:, -1]) == 1),
            "support",
        )
        xy = data[:, :2]
        xyz = data[:, 2:5]
        ix = np.floor(xy).astype(int)
        c, r = ix.T
        u, v = (xy - ix).T
        grid = base["xyz_vox"]
        a, b, k, e = grid[r, c], grid[r, c + 1], grid[r + 1, c], grid[r + 1, c + 1]
        w = u[:, None]
        h = v[:, None]
        middle = np.where(
            w + h <= 1,
            a + w * (b - a) + h * (k - a),
            e + (1 - w) * (k - e) + (1 - h) * (b - e),
        )
        plane.append(crossing(middle))
        curves.append(xy)
        delta = np.linalg.norm(np.diff(middle, axis=0), axis=1)
        ratio = delta / np.linalg.norm(np.diff(xy, axis=0), axis=1)
        result[str(d)] = {
            "fiber": meta["id"],
            "score": meta["score"],
            "length_px": meta["length_px"],
            "length_base_vox": float(delta.sum()),
            "normal_offset_um": d * 8.64,
            "shifted_crossing": crossing(xyz).tolist(),
            "base_crossing": plane[-1].tolist(),
            "xyz_to_uv_step_ratio": [float(ratio.min()), float(ratio.max())],
        }
        ax.imshow(Image.open(src / "overlay.png"))
        mask = base["mask"] & base["owned"].astype(bool)
        ax.contour(
            np.rot90(np.ma.masked_where(~mask, grid[:, :, 0])),
            levels=[3072],
            colors=["#ff823e"],
            linewidths=1.4,
            linestyles="dashed",
        )
        ax.set_title(
            f"{d * 8.64:.2f} µm   ·   {meta['length_px']:.1f} px   ·   puntuación {meta['score']:.3f}".replace(
                ".", ","
            ),
            loc="left",
            fontsize=12,
        )
        ax.set_axis_off()
    result["base_separation_vox"] = float(np.linalg.norm(plane[0] - plane[1]))
    result["p95_uv_px"] = [
        float(np.percentile(lineDistance(x, y), 95)) for x, y in [curves, curves[::-1]]
    ]
    save(root / "plane.json", result)
    print(result)
    fig.text(
        0.045,
        0.1,
        "Turquesa · traza del modelo       Naranja · X = 3.072 sobre la superficie de referencia       Paso de imagen · 8,64 µm",
        fontsize=11,
        color="#123a3c",
    )
    fig.text(
        0.045,
        0.055,
        "Mismo recorte rotado 90°. Desplazamiento según la normal exportada. La continuidad física de la fibra requiere validación.",
        fontsize=10,
        color="#123a3c",
    )
    fig.savefig(root / "fibras.png", dpi=145)


if __name__ == "__main__":
    main()
