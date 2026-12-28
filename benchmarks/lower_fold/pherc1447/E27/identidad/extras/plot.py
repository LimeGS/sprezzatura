"""Profiles of the five nearby field roots missing from the smooth reconstruction."""

import matplotlib as mpl

mpl.use("Agg")
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from edge import sample
from local27 import inputs, parent, read
from scipy.ndimage import gaussian_filter

data = np.load("profile.npz")
a = read(Path("smooth.json"))
k = data["root_to_A"] > 2
q = data["xyz"][k]
g = data["gradient"][k]
d = g / np.linalg.norm(g, axis=1)[:, None]
block = parent((169, 9, 5), "AB")
meta = read(block / "done.json")
w, ct = inputs(meta, False), inputs(meta)
axis = np.array(read(block / "turn_-090/config.json")["turn"]["umbilicus"]) / 8.64
fo = (np.array(meta["input_lo_zyx"]) * 2 + [0, 480, 0])[::-1]
co = np.array(meta["ct_lo_zyx"])[::-1]
t = np.linspace(-12, 12, 769)
p = q[:, None] + d[:, None] * t[None, :, None]
x, y = (np.interp(p[..., 2], axis[:, 2], axis[:, i]) for i in (0, 1))
angle = (np.arctan2(p[..., 1] - y, p[..., 0] - x) / (2 * np.pi)) % 1
profiles = [
    sample(v, (p - fo) / 2) / 1.016 + angle + 90
    for v in (w, gaussian_filter(w.astype(float), 1.0))
]
gray = sample(ct, p - co)
bg = "#fbf9f6"
ink = "#192e3c"
mpl.rcParams.update(
    {
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#bccacc",
        "axes.labelcolor": ink,
        "text.color": ink,
        "xtick.color": ink,
        "ytick.color": ink,
        "font.size": 10.0,
    }
)
fig, axes = plt.subplots(5, 2, figsize=(10, 9), dpi=140, facecolor=bg, sharex=True)
fig.subplots_adjust(
    left=0.145, right=0.965, bottom=0.135, top=0.83, hspace=0.24, wspace=0.25
)
fig.text(
    0.04, 0.95, "PHerc1447   /   E27   /   VUELTA −90", color="#227c74", weight="bold"
)
fig.text(
    0.04,
    0.908,
    "Cinco anclas donde el suavizado cambia la sección",
    weight="bold",
    size=17,
)
fig.text(
    0.04,
    0.873,
    "El origen es la posición de E23. La línea roja indica el corte del rayo con la malla ensamblada A.",
    size=11,
)
axes[0, 0].set_title("Nivel respecto de −90  ·  vueltas", weight="bold")
axes[0, 1].set_title("CT original  ·  intensidad", weight="bold")
for i, j in enumerate(a["five_indices"]):
    l, r = axes[i]
    for ax in (l, r):
        ax.set_facecolor(bg)
        ax.axvline(0, ls="--", color=ink, lw=0.9)
        ax.axvline(a["obj_signed"][i], color="#c53b27", lw=1.3)
        ax.set_xlim(-12, 12)
        ax.set_xticks([-12, -8, -4, 0, 4, 8, 12])
    l.set_ylabel("E23 " + str(j), rotation=0, labelpad=37, va="center", weight="bold")
    l.axhline(0, color="#9aa6ad", lw=1.0)
    for z, color in zip(profiles, ("#147b70", "#9452b3")):
        l.plot(t, z[i], color=color, lw=1.7)
    r.plot(t, gray[i], color="#435664", lw=1.5)
    r.axhline(80, color="#ad9f7d", ls=":", lw=1.0)
    r.set_ylim(0, 200)
    r.set_yticks([0, 80, 160])
for ax in axes[-1]:
    ax.set_xlabel("Distancia firmada sobre el gradiente  (vóxeles)")
fig.text(0.04, 0.059, "Verde · campo original", color="#147b70", weight="bold")
fig.text(0.32, 0.059, "Violeta · suavizado σ = 1 nodo", color="#9452b3", weight="bold")
fig.text(0.68, 0.059, "Rojo · intersección con A", color="#c53b27", weight="bold")
fig.text(
    0.04,
    0.025,
    "Cada curva verde cruza el nivel cero tres veces. La violeta lo cruza una vez. En el CT se marca el umbral 80.",
)
fig.savefig("profiles.png")
