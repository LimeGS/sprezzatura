"""Compare the same metric viewport in the two local UV maps."""

import json
import sys
from pathlib import Path

import numpy as np

from sections import BG, COLORS, FG, MUTED, plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from render import project


def main(work):
    dest = work / "delivery"
    metric = json.loads((dest / "uv.json").read_text())
    w, h = 2040, 2340
    fig = plt.figure(figsize=(w / 100, h / 100), dpi=100, facecolor=BG)

    def text(x, y, label, size=30, color=FG, bold=False, align="left"):
        fig.text(
            x / w,
            1 - y / h,
            label,
            fontsize=size * 0.72,
            weight="bold" if bold else "normal",
            ha=align,
            va="top",
            color=color,
        )

    text(56, 30, "PHerc1447   /   CT aplanado del pliegue", 46, bold=True)
    text(
        58,
        100,
        "Mismo encuadre y contraste en cada par. La zona C muestra por separado las dos vueltas.",
        30,
        MUTED,
    )
    text(55, 169, "Antes   ·   E22", 35, bold=True)
    text(1043, 169, "Después   ·   E23 experimental", 35, bold=True)
    for i, (site, letter) in enumerate(
        [("contact90", "A"), ("edge90", "B"), ("pair90", "C"), ("pair91", "C")]
    ):
        y = 235 + i * 507
        z = dict(np.load(dest / f"{site}.npz"))
        m = z["mask"]
        center = z["uv"][z["changed"]].mean(0)
        text(
            57,
            y,
            letter + "    /    Vuelta −" + site[-2:],
            32,
            COLORS[int(site[-1])],
            True,
        )
        text(
            1983,
            y,
            "Distorsión P95 en el parche    "
            + " → ".join(
                [
                    f"{metric[site][k][1]:.1f} %".replace(".", ",")
                    for k in ["before", "after"]
                ]
            ),
            29,
            FG,
            True,
            "right",
        )
        for j, (g, u) in enumerate([("before", "uv"), ("after", "adjusted_uv")]):
            picture, log = project(z[u], m, z[g], np.zeros(m.shape, "u1"), np.zeros(1))
            offset = log["chart_transform"][0][2:]
            if not j:
                base = offset
            if not np.allclose(offset, base, rtol=0, atol=0.00001):
                raise ValueError("Changed chart placement")
            cx, cy = np.rint(center + offset).astype(int)
            view = picture[cy - 15 : cy + 15, cx - 33 : cx + 33]
            if view.shape != (30, 66):
                raise ValueError("Invalid viewport")
            plt.imsave(dest / f"{site}_{g}.png", picture, cmap="gray", vmin=0, vmax=255)
            ax = fig.add_axes(
                [(56 + 987 * j) / w, 1 - (y + 46 + 430) / h, 940 / w, 430 / h]
            )
            ax.imshow(view, cmap="gray", interpolation="nearest", vmin=0, vmax=255)
            ax.set_axis_off()
            ax.plot(
                [2, 2 + 100 / 8.64],
                [27, 27],
                lw=3,
                color="white",
                solid_capstyle="butt",
            )
    text(
        56,
        2279,
        "Barra de 100 µm en UV   ·   8,64 µm por píxel nominal   ·   Los píxeles negros pueden incluir huecos.",
        28,
        MUTED,
    )
    fig.savefig(
        work / "aplanado.jpg",
        facecolor=BG,
        pil_kwargs={"quality": 96, "subsampling": 0},
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
