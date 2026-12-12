"""Common plotting defaults. Plots are suitable for slides and vector export."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

INK = "#142d40"
TEAL = "#00776f"
BLUE = "#2451a6"
ORANGE = "#b4411f"
LIGHT = "#dce4e6"
GREY = "#536777"


def axes(ax):
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(LIGHT)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, pad=6, colors=GREY)
    ax.grid(axis="y", color=LIGHT, linewidth=0.7)
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))


def save(fig, out, stem):
    with matplotlib.rc_context({"pdf.fonttype": 42}):
        for ext in ("pdf", "png"):
            fig.savefig(
                out / f"{stem}.{ext}",
                dpi=200,
                facecolor="white",
                bbox_inches="tight",
                pad_inches=0.13,
            )
    plt.close(fig)
