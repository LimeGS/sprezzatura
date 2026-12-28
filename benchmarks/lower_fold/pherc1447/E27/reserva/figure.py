"""Display the exact E26 holdout footprint and paired statistics."""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

from hold import read


def draw(root: Path, folder: Path) -> None:
    data = read(folder / "holdout.json")
    a = np.load(folder / "angles.npz")
    p = root / "jointAB/b_0168_0008_0005/turn_-091"
    ct = np.load(p / "ct0.npy")
    mask = np.load(p / "sheet/mask.npy")
    crop = read(root / "fibres/AB91/crop.json")
    y, x = crop["offset_yx"]
    d = data["trace_component"]
    sel = a["component_-2"] == d
    xy = a["xy_-2"]
    trace = np.asarray(
        read(root / "fibres/seam-91--2/eight/fibers.json")["fibers"][0]["spans"][0][
            "points"
        ]
    )[:, :2]
    mint, rust, ink, gray = "#047366", "#ac431a", "#173739", "#627171"
    fig = plt.figure(figsize=(12.6, 7.4), facecolor="#fcfaf6")
    fig.text(
        0.046,
        0.934,
        "PHerc1447     /     E27     /     −91     /     DOMINIO DOBLE",
        color=mint,
        weight="bold",
        fontsize=11,
    )
    fig.text(
        0.046,
        0.874,
        "El peso de fibras no mejoró la orientación fuera del recorte",
        color=ink,
        weight="bold",
        fontsize=18,
    )
    fig.text(
        0.046,
        0.82,
        "CT0 de E26 como referencia espacial. Centros de los mosaicos evaluados a −2 vóxeles.",
        fontsize=11,
        color=ink,
    )
    ax = fig.add_axes([0.04, 0.387, 0.92, 0.395])
    ax.imshow(
        np.ma.masked_where(~mask.astype(bool), ct), cmap="gray", vmin=25, vmax=160
    )
    ax.add_patch(
        Rectangle((x - 0.5, y - 0.5), 512, 512, facecolor="#ffd9bf", alpha=0.55)
    )
    ax.add_patch(
        Rectangle(
            (x - 0.5, y - 0.5), 512, 512, facecolor="none", edgecolor=rust, lw=1.6
        )
    )
    ax.plot(trace[:, 0] + x, trace[:, 1] + y, color=rust, lw=2.7)
    for key, c in [(sel, "#32f4bd"), (~sel, "#d2e4fd")]:
        ax.scatter(*(xy[key] + 7.5).T, s=5, facecolor=c, edgecolor=ink, linewidths=0.18)
    ax.set_axis_off()
    ax.set_xlim(-1, ct.shape[1])
    ax.set_ylim(ct.shape[0], -2)
    fig.text(
        0.046,
        0.352,
        "■  Recorte excluido y traza",
        color=rust,
        weight="bold",
        fontsize=10.3,
    )
    fig.text(
        0.311,
        0.352,
        f"●  {sel.sum()} mosaicos del componente de la traza",
        color=mint,
        weight="bold",
        fontsize=10.3,
    )
    fig.text(
        0.688,
        0.352,
        f"●  {(~sel).sum()} de otro componente",
        color="#496596",
        weight="bold",
        fontsize=10.3,
    )
    panel = fig.add_axes([0.075, 0.095, 0.39, 0.175], facecolor="#fcfaf6")
    depths = [-4, -2, 0, 2, 4]
    rows = [data["evidence"][str(k)][str(d)] for k in depths]
    for i, item in enumerate(rows):
        lo, hi = item["interval"]
        c = mint if i == 1 else gray
        panel.plot(np.array([lo, hi]) * 1e6, [i, i], lw=1.6, color=c)
        panel.plot(item["delta"] * 1e6, i, "o", ms=6, color=c)
    panel.axvline(0, lw=1, ls="--", color=ink)
    panel.set_yticks(range(5), ["−4", "−2", "0", "+2", "+4"])
    panel.set_ylim(4.5, -0.5)
    panel.set_xlim(-32, 11)
    panel.spines[:].set_visible(False)
    panel.tick_params(length=0, labelsize=10, labelcolor=ink)
    fig.text(
        0.046,
        0.284,
        "Cambio de concentración en millonésimas",
        color=ink,
        weight="bold",
        fontsize=11.3,
    )
    fig.text(
        0.527,
        0.261,
        "A −2 vóxeles, sobre 23 bloques espaciales",
        color=ink,
        weight="bold",
        fontsize=12.3,
    )
    fig.text(
        0.527, 0.194, "0,198308  →  0,198292", color=mint, weight="bold", fontsize=20
    )
    fig.text(
        0.527,
        0.152,
        "Concentración de 0 a 1. Más alta indica mayor alineación.",
        color=ink,
        fontsize=10.5,
    )
    fig.text(
        0.527,
        0.107,
        "Diferencia muy pequeña. La textura puede incluir bordes,",
        color=ink,
        fontsize=10.5,
    )
    fig.text(
        0.527,
        0.075,
        "arrugas o fibras. Las profundidades están correlacionadas.",
        color=ink,
        fontsize=10.5,
    )
    fig.text(
        0.046,
        0.024,
        "Peso 0,025 menos peso cero con la misma curva. Intervalo descriptivo del 95 % por remuestreo de bloques UV de 64 × 64.",
        fontsize=9.9,
        color=gray,
    )
    fig.savefig(folder / "reserva.png", dpi=140)


if __name__ == "__main__":
    draw(Path(sys.argv[1]), Path(sys.argv[2]))
