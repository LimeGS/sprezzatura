"""Optional plots of paired measurements from the native worker."""

from pathlib import Path

from fiber9.prepare import atomic


def plot(folder: Path, results: dict):
    from matplotlib.figure import Figure

    fig = Figure(figsize=(13, 4.6), dpi=140)
    axes = fig.subplots(1, 3)
    fig.subplots_adjust(left=0.055, right=0.98, top=0.76, bottom=0.24, wspace=0.28)
    fig.suptitle(
        "Dataset004  ·  S1A  ·  9 µm     /     Trazado por tamaño de ventana",
        x=0.055,
        y=0.945,
        ha="left",
        weight="bold",
        fontsize=15,
    )
    for ax, name in zip(
        axes,
        ("Continuidad V/H (%)", "Trazado (MVox/s)", "Pico del motor CUDA (GiB)"),
        strict=True,
    ):
        ax.set_title(name, loc="left", fontsize=11)
        ax.set_xticks((96, 128, 160, 192), ("96³", "128³", "160³", "192³"))
        ax.set_xlim(90, 198)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.grid(axis="y", alpha=0.25)
        ax.tick_params(length=0, pad=7)
    groups = {}
    for result in results.values():
        metrics = result["performance"]
        peak = metrics["pool_peak_bytes"]
        groups.setdefault(result["identity"]["label"], {})[result["side"]] = (
            100 * result["summary"]["balanced_continuity"],
            metrics["effective_mvox_s"],
            None if peak is None else peak / 2**30,
        )
    colors = ("#1769ab", "#00836c", "#8e53b1", "#ce7811")
    for i, (label, values) in enumerate(groups.items()):
        qual = label == "Qual-V2"
        x = [128, 192] if qual else [96, 128, 160, 192]
        for j, ax in enumerate(axes):
            y = [values[side][j] if side in values else None for side in x]
            ax.plot(
                x,
                y,
                "s--" if qual else "o-",
                label=label,
                color="#bd4520" if qual else colors[i % len(colors)],
                lw=1.8,
                ms=6,
            )
    for ax in axes[1:]:
        ax.set_ylim(bottom=0)
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        ncol=min(6, len(groups)),
        frameon=False,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.02),
    )
    with atomic(folder / "comparacion.png") as tmp:
        fig.savefig(tmp, format="png", bbox_inches="tight")
