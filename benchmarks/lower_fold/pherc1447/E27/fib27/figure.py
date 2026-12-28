"""Plot observed CT, trace split and angular diagnostics."""

import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from prepare import DIR, read


def draw(root: Path) -> None:
    detection = root / "fibres/seam-91--2"
    image = np.load(detection / "input.npz")["image"]
    points = np.array(
        read(detection / "eight/fibers.json")["fibers"][0]["spans"][0]["points"]
    )
    res = read(DIR / "results.json")["arms"]
    fg = "#112938"
    plt.rcParams.update(
        {
            "font.size": 10,
            "text.color": fg,
            "axes.labelcolor": fg,
            "ytick.color": fg,
            "xtick.color": fg,
            "axes.edgecolor": "#dbe4e9",
            "font.family": "DejaVu Sans",
        }
    )
    fig = plt.figure(figsize=(11, 6.8), dpi=160, facecolor="#f7fafb")
    fig.text(
        0.05,
        0.925,
        "PHerc1447  /  −91     ·     Una traza a través de X = 3.072",
        fontsize=19,
        weight="bold",
    )
    fig.text(
        0.05,
        0.865,
        "CT a −2 vóxeles de la malla base  ·  8,64 µm/px  ·  17 puntos  ·  Familia H provisional",
        fontsize=11,
    )
    x0, y0, w, h = 185, 171, 226, 120
    for i in range(2):
        left = 0.05 + i * 0.475
        ax = fig.add_axes((left, 0.445, 0.425, 0.365))
        ax.imshow(image, cmap="gray", vmin=0, vmax=200, interpolation="none")
        ax.set_xlim(x0, x0 + w)
        ax.set_ylim(y0 + h, y0)
        ax.axis("off")
        if i:
            for sl, color in ((slice(0, 11), "#61f5db"), (slice(11, None), "#ffd053")):
                ax.plot(*points[sl, :2].T, color=color, lw=1.7, marker="o", ms=3.5)
            ax.text(
                x0 + 9,
                y0 + h - 8,
                "Ajuste",
                color="#61f5db",
                weight="bold",
                backgroundcolor="#122e3e",
            )
            ax.text(
                x0 + 64,
                y0 + h - 8,
                "Reserva",
                color="#ffd053",
                weight="bold",
                backgroundcolor="#122e3e",
            )
        else:
            ax.plot([x0 + 9, x0 + 59], [y0 + h - 9] * 2, lw=2.4, color="white")
            ax.text(x0 + 9, y0 + h - 14, "432 µm", color="white", weight="bold")
    fig.text(
        0.05,
        0.375,
        "Desviación media de la horizontal en los 47,6 vóxeles de continuación",
        fontsize=13,
        weight="bold",
    )
    for i, metric in enumerate(("raw_deg", "after_fit_rotation_deg")):
        left = 0.05 + i * 0.475
        y = np.arange(3)[::-1]
        ax = fig.add_axes([left + 0.113, 0.125, 0.29, 0.146])
        vals = [
            res[k]["angle"]["held"][metric]["mean"] for k in ("plain", "zero", "low")
        ]
        colors = ["#596975", "#246991", "#007e74"]
        ax.barh(y, vals, height=0.58, color=colors)
        ax.set_facecolor("#f7fafb")
        ax.set_yticks(y, ["Sin curva", "Peso 0", "Peso 0,025"])
        ax.set_xlim(0, max(vals) * 1.3)
        ax.set_xticks([])
        ax.tick_params(length=0)
        for sp in ax.spines.values():
            sp.set_visible(False)
        for k, v in zip(y, vals):
            ax.text(
                v + max(vals) * 0.025,
                k,
                f"{v:.3f}°".replace(".", ","),
                va="center",
                fontsize=10,
            )
        fig.text(
            left,
            0.302,
            ["Ejes del solver", "Tras giro rígido según el tramo de ajuste"][i],
            weight="bold",
        )
    fig.text(
        0.05,
        0.045,
        "Una misma fibra para ambos tramos. Las barras usan escalas distintas. El giro conserva la métrica intrínseca.",
        fontsize=9,
    )
    fig.savefig(DIR / "orientacion.png")
    plt.close(fig)


if __name__ == "__main__":
    draw(Path(os.environ["R"]))
