"""Scientific comparison of CT0 grids for the same indexed seam selection."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from local27 import BASE, read
from PIL import Image


def number(x):
    return f"{x:,}".replace(",", ".")


def plot():
    fig = plt.figure(figsize=(13.4, 10.55), facecolor="#f6f5f1", dpi=127)
    fig.text(
        0.04,
        0.961,
        "PHerc1447    /    E27     •     Ocho bloques cosidos de A, con guarda",
        fontsize=12,
        color="#2b625e",
    )
    fig.text(
        0.04,
        0.916,
        "Distorsión y fragmentación al cambiar el aplanado",
        fontsize=22,
        weight="bold",
        color="#103637",
    )
    types = ["reference", "candidate", "intrinsic"]
    coords = [0.04, 0.356, 0.672]
    for x, title in zip(coords, ["Turn-slim", "Parches ARAP", "Despliegue al 1 %"]):
        fig.text(x, 0.87, title, fontsize=14.5, weight="bold", color="#1e3233")
    for y, level in zip([0.52, 0.11], [90, 91]):
        key = "AB" + str(level)
        data = read(Path(key) / "check.json")
        for x, name, f in zip(
            coords,
            types,
            [BASE / "ensemble" / key, Path(key), BASE / "intrinsic" / key],
        ):
            a = data[name]
            ax = fig.add_axes([x, y + 0.034, 0.29, 0.293], facecolor="#151f20")
            with Image.open(f / "CT0.png") as im:
                # Normalize only the display scale, not CT or atlas coordinates.
                ax.imshow(im.convert("RGBA"), interpolation="antialiased")
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
            ax.set_aspect("equal", adjustable="datalim")
            h = im.height
            w = im.width
            r = (13.4 * 0.29) / (10.55 * 0.293)
            height = max(h, w / r)
            ax.set_xlim((w - r * height) / 2, (w + r * height) / 2)
            ax.set_ylim((h + height) / 2, (h - height) / 2)
            ax.text(
                0.03,
                0.92,
                "−" + str(level),
                transform=ax.transAxes,
                backgroundcolor="#101e1e",
                color="#ffffff",
                fontsize=12,
            )
            rms = f"{100 * a['area_rms']:.3f}".replace(".", ",")
            cut = f"{100 * a['cut_edges'] / a['edges']:.2f}".replace(".", ",")
            fig.text(
                x,
                y + 0.006,
                f"RMS {rms} %  ·  {number(a['charts'])} cartas",
                fontsize=12,
                weight="bold",
                color="#173f40",
            )
            fig.text(
                x,
                y - 0.018,
                f"{cut} % de aristas internas separadas en UV",
                fontsize=10,
                color="#435455",
            )
    fig.text(
        0.04,
        0.049,
        "Misma geometría e índices en cada fila. Las imágenes muestran los atlas enteros ajustados a la pantalla.",
        fontsize=11,
        color="#223d3d",
    )
    fig.text(
        0.04,
        0.026,
        "CT a 8,64 µm por píxel en los archivos nativos. Fondo oscuro sin muestra. RMS ponderado por área 3D.",
        fontsize=11,
        color="#223d3d",
    )
    fig.savefig("comparacion.png")
    plt.close(fig)


if __name__ == "__main__":
    plot()
