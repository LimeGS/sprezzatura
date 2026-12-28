"""Render archived native intensities, shared witness and pilot statistics."""

import matplotlib
import numpy as np
from PIL import Image

matplotlib.use("Agg")

from matplotlib import pyplot as plt
from matplotlib.lines import Line2D

from local27 import BASE, read

fig = plt.figure(figsize=(13.4, 9), dpi=140, facecolor="#f7f5ef")
fig.text(
    0.047,
    0.943,
    "PHerc1447     /     E27      •      CT0   8,64 µm/px      •      ZYX   169, 9, 5       /       −90   C",
    fontsize=11,
    color="#235955",
    weight="bold",
)
fig.text(
    0.045,
    0.88,
    "Un píxel ocultaba dos posiciones del papiro",
    fontsize=25,
    fontfamily="DejaVu Serif",
    color="#182e34",
)
fig.text(
    0.047,
    0.839,
    "El atlas separa las muestras y conserva las 203.770 caras de este OBJ. El gris proviene del CT original.",
    fontsize=12,
    color="#24424a",
)
base = BASE / "results/b_0169_0009_0005-CD-90"
d = read(base / "report.json")
w = read(base / "witness.json")
for i, (filename, title) in enumerate(
    [("antes.png", "Primera cara visible"), ("CT0.png", "Cartas sin solapamiento")]
):
    x = 0.047 + i * 0.465
    a = fig.add_axes([x, 0.2, 0.431, 0.565], facecolor="#0f1619")
    img = np.asarray(Image.open(base / filename).convert("RGBA"))
    a.imshow(img, interpolation="nearest")
    a.set_xlim(
        386 - 823 * 0.431 * 13.4 / (2 * 0.565 * 9),
        386 + 823 * 0.431 * 13.4 / (2 * 0.565 * 9),
    )
    a.set_ylim(807, -16)
    a.set_aspect("equal", adjustable="datalim")
    a.set_xticks([])
    a.set_yticks([])
    for spine in a.spines.values():
        spine.set_visible(False)
    a.set_title(title, loc="left", pad=9, fontsize=14, weight="bold", color="#1f3941")
    pts = [w[0]["before"]] if not i else [w[0]["after"], w[2]["after"]]
    for j, pt in enumerate(pts):
        color = ["#ffbe76", "#6ff5e4"][j]
        a.scatter(*pt, s=128, facecolor="none", edgecolor=color, linewidth=1.6)
        text = ["1   ·   142", "2   ·   65"][j]
        a.annotate(
            text,
            pt,
            (pt[0] + 78, pt[1] - 39),
            fontsize=11,
            va="center",
            weight="bold",
            color="#132125",
            bbox={"boxstyle": "round,pad=0.32", "fc": color, "ec": "none"},
            arrowprops={"arrowstyle": "-", "color": color, "lw": 1.6, "shrinkB": 9},
        )
    a.text(
        748,
        761,
        ("281.237" if not i else "305.451") + " muestras",
        color="#f7f5ef",
        ha="right",
        va="bottom",
        fontsize=11,
        bbox={"fc": "#0f1619", "alpha": 0.9, "ec": "none"},
    )
    a.plot(
        [630, 630 + 1000 / 8.64],
        [795, 795],
        lw=2,
        color="#d5e3e3",
        solid_capstyle="butt",
    )
    a.text(615, 795, "1 mm UV", color="#d5e3e3", va="center", ha="right", fontsize=9)
fig.add_artist(
    Line2D([0.047, 0.944], [0.171, 0.171], transform=fig.transFigure, color="#c1c9c4")
)
fig.text(
    0.047,
    0.124,
    "Las dos muestras distan 297,00 vóxeles. Desde el píxel vecino (133, 81), la distancia correcta es 0,79 en lugar de 297,23.",
    fontsize=11.6,
    color="#182e34",
)
fig.text(
    0.047,
    0.076,
    "Persisten remolinos y una distorsión RMS del 48,67 %. Los recuentos incluyen el halo. C es la variante experimental con E24.",
    fontsize=10.7,
    color="#43565a",
)
fig.savefig(BASE / "pliegue.png")
plt.close(fig)
