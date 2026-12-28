"""A real seam example, chosen by the PNG midpoint discrepancy in A −91."""

from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from build_band import receipts
from reference import INTERIOR, E, core, require, save
from sampler import SeamSampler
from verify import truth


def draw():
    src = SeamSampler.open(E / "ensemble/AB91", "full-AB91.npz")
    pairs = core(src.mesh)
    q = src.edge(pairs[:, None], [0, 1], 0.5)["png_gray"]
    gap = np.abs(q[:, 0] - q[:, 1])
    t = np.linspace(0, 1, 401)
    for slot in np.argsort(-np.nan_to_num(gap)):
        idx = pairs[slot]
        result = src.edge(idx, np.array([[0], [1]]), t)
        if np.isfinite(result["png_gray"]).all():
            break
    raw = result["png_gray"]
    exact = result["value"]
    require(np.array_equal(exact[0], exact[1]), "seam")
    held = src.edge(idx, 0, INTERIOR)
    truth_ct = truth(held["xyz_vox"], receipts("AB91"))
    np.testing.assert_allclose(truth_ct, held["value"], rtol=0, atol=1e-7)
    save(
        Path("example.json"),
        {
            "tag": "AB91",
            "pair": int(idx),
            "tiles": src.mesh["twin_tiles"][idx].tolist(),
            "midpoint_difference": float(gap[slot]),
            "points": INTERIOR.tolist(),
            "native": truth_ct.tolist(),
        },
    )
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.7), dpi=150, sharey=True)
    fig.subplots_adjust(top=0.73, bottom=0.27, left=0.078, right=0.97, wspace=0.13)
    fig.patch.set_facecolor("#fafaf7")
    fig.text(
        0.05,
        0.92,
        "PHerc1447    /    E27       •       A −91       •       Muestreo de una costura",
        fontsize=17,
        weight="bold",
        color="#16343c",
    )
    msg = f"Par {idx}. Ambos lados tienen la misma posición 3D. El PNG difiere en {gap[slot]:.1f} niveles de gris en el punto medio."
    fig.text(
        0.05,
        0.845,
        msg.replace(f"{gap[slot]:.1f}", f"{gap[slot]:.1f}".replace(".", ",")),
        fontsize=11,
        color="#3c505b",
    )
    for i, ax in enumerate(axes):
        ax.grid(color="#cad9dd", alpha=0.45, linewidth=0.7)
        for s in ax.spines.values():
            s.set_color("#b9c7c7")
        ax.tick_params(labelsize=9, colors="#45626d")
        ax.set_title(
            "PNG con interpolación bilineal"
            if i == 0
            else "CT trilineal en las dos caras",
            fontsize=12,
            loc="left",
            pad=12,
            color="#13363f",
            weight="bold",
        )
        ax.set_xlabel("Fracción de arista", fontsize=10)
        ax.set_xlim(-0.02, 1.02)
    axes[0].set_ylabel("Nivel de gris", fontsize=10)
    axes[0].plot(t, raw[0], c="#006678", lw=2.4)
    axes[0].plot(t, raw[1], c="#ce5a24", lw=2.4)
    axes[0].plot([0.5, 0.5], q[slot], ls=":", lw=1.5, color="#242c34")
    axes[1].plot(t, exact[0], c="#087f5b", lw=2.4)
    axes[1].scatter(INTERIOR, truth_ct, c="#172e36", s=35, edgecolors="white", zorder=3)
    fig.text(0.078, 0.12, "Lado 0", color="#006678", weight="bold", fontsize=10)
    fig.text(0.19, 0.12, "Lado 1", color="#ce5a24", weight="bold", fontsize=10)
    fig.text(0.555, 0.12, "Ambos lados", color="#087f5b", weight="bold", fontsize=10)
    fig.text(
        0.715, 0.12, "●   Comprobación independiente", color="#172e36", fontsize=10
    )
    fig.text(
        0.05,
        0.04,
        "Ejemplo extremo entre pares con soporte PNG en las 401 posiciones. Se conservan el PNG y la máscara nativos.",
        fontsize=10,
        color="#3c505b",
    )
    fig.savefig("perfil.png")
    plt.close(fig)


if __name__ == "__main__":
    draw()
