"""Render CT directly from native arrays in the original local turn-slim UV."""

import json
import os
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize

out = Path(os.environ.get("PLOT_OUTPUT", "."))


def load(parent, n):
    p = next(Path(parent).glob("**/turn_-0" + str(n)))
    c = np.load(p / "ct0.npy")
    mask = np.load(p / "owned.npy")
    m = np.zeros_like(c, dtype=bool)
    for j in (0, 1):
        for k in (0, 1):
            m[j : j + mask.shape[0], k : k + mask.shape[1]] |= mask
    i, j = np.where(m)
    sel = np.s_[min(i) : max(i) + 1, min(j) : max(j) + 1]
    rec = (
        json.loads((p / "audit.json").read_text())
        if (p / "audit.json").is_file()
        else json.loads((p.parent / "done.json").read_text())["levels"][str(-n)]
    )
    a = rec["audit"]
    return np.where(m, c, np.nan)[sel], a


def fig(loc, folders, description, scale):
    gray = matplotlib.colormaps["gray"].copy()
    gray.set_bad("#06090b")
    imgs = [load(f, n) for n in [90, 91] for f in folders]
    w = max(c.shape[1] for c, a in imgs) * scale + 32
    h = max(c.shape[0] for c, a in imgs) * scale + 16
    width = 2 * w + 72
    height = 2 * h + 260
    fig = plt.figure(figsize=(width / 100, height / 100), dpi=100, facecolor="#10181e")

    def label(x, y, txt, size=16, color="#e8f1f5", bold=False):
        fig.text(
            x / width,
            1 - y / height,
            txt,
            fontsize=size,
            color=color,
            fontweight="bold" if bold else "normal",
            ha="left",
            va="center",
        )

    label(28, 36, "PHerc1447    /    " + description, 19, "#f1f7f8", True)
    label(
        28,
        73,
        "CT aplanado   ·   8,64 µm/px   ·   Ventana 20–180   ·   Mismo aumento en cada par",
        13,
        "#bad0dc",
    )
    for k, (c, a) in enumerate(imgs):
        row, col = divmod(k, 2)
        x = 24 + col * (w + 24)
        y = 142 + row * (h + 62)
        color = ["#bfd3e2", "#74dbce"][col]
        label(
            x,
            y - 22,
            "−" + str(90 + row) + "    " + ["Antes", "Con E24"][col],
            15,
            color,
            True,
        )
        rms = 100 * a["before"]["area_rms_error"]
        label(
            x + w - 160,
            y - 22,
            (f"RMS  {rms:.2f} %").replace(".", ","),
            13,
            color,
        )
        ax = fig.add_axes(
            [x / width, 1 - (y + h) / height, w / width, h / height],
            facecolor="#06090b",
        )
        ax.set(xticks=[], yticks=[])
        for s in ax.spines.values():
            s.set_visible(False)
        a1 = c.shape[1] * scale / 2
        b1 = c.shape[0] * scale / 2
        ax.imshow(
            c,
            extent=(-a1, a1, -b1, b1),
            interpolation="nearest",
            origin="upper",
            cmap=gray,
            norm=Normalize(20, 180),
        )
        ax.set(xlim=(-w / 2, w / 2), ylim=(-h / 2, h / 2))
    label(
        25,
        height - 25,
        "Recortes del field nativo   ·   turn-slim con recto protegido   ·   Vista continua previa a los cortes E21",
        12,
        "#b7c9d4",
    )
    fig.savefig(out / f"PHerc1447-{loc}.png", dpi=100)
    fig.savefig(f"thumb-{loc}.png", dpi=48)
    plt.close(fig)


fig("pliegue", ["Dbase", "D"], "Pliegue inferior", 2)
fig("bloque100", ["base100", "block100"], "Bloque 100, 5, 4", 1.5)
