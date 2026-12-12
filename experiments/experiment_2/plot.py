"""Figure 2. Equal axes and one 20-variable probe per layer."""

import numpy as np
from matplotlib.lines import Line2D

from evaluation.plotting import BLUE, GREY, INK, ORANGE, TEAL, axes, plt, save


def plot_layers(rows, scaling, out):
    models = list(dict.fromkeys(r["model"] for r in rows))
    cols = min(2, len(models))
    nrows = (len(models) + cols - 1) // cols
    fig, grid = plt.subplots(
        nrows, cols, figsize=(8, 2.4 * nrows + 1.6), squeeze=False, sharey=True
    )
    fig.subplots_adjust(
        left=0.105,
        right=0.98,
        top=1 - 1.10 / fig.get_figheight(),
        bottom=0.78 / fig.get_figheight(),
        hspace=0.51,
        wspace=0.19,
    )
    ymax = max(max(r["hi"] for r in rows), max(r["mean"] for r in scaling))
    for model, ax in zip(models, grid.flat):
        axes(ax)
        sub = [r for r in rows if r["model"] == model]
        data = {r["probe"]: r["mean"] for r in scaling if r["model"] == model}
        x = [r["relative"] for r in sub]
        ax.fill_between(
            x, [r["lo"] for r in sub], [r["hi"] for r in sub], color=BLUE, alpha=0.14, lw=0
        )
        ax.plot(x, [r["mean"] for r in sub], color=BLUE, marker="o", ms=3.8, lw=1.7)
        selected = next(r for r in sub if r["selected"])
        ax.scatter(
            selected["relative"],
            selected["mean"],
            color=ORANGE,
            marker="s",
            s=49,
            edgecolors="white",
            linewidths=0.8,
            zorder=4,
        )
        if "all" in data:
            ax.axhline(data["all"], color=TEAL, lw=1.5, ls=(0, (6, 3)))
        ax.axhline(data["random"], color=GREY, lw=1.05, ls=":")
        ax.set_title(
            f"{model}   ·   {len(sub)} layers", loc="left", color=INK, fontsize=10.5, weight="bold"
        )
        ax.set_xlim(0, 1.035)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1], ["0", "0.25", "0.50", "0.75", "1"])
        ax.set_ylim(0, max(0.1, np.ceil(ymax * 10 + 0.25) / 10))
    for ax in list(grid.flat)[len(models) :]:
        ax.set_visible(False)
    fig.text(
        0.105,
        1 - 0.23 / fig.get_figheight(),
        "Where can a single layer predict contacts?",
        fontsize=15,
        weight="bold",
        color=INK,
    )
    legend = [
        Line2D([], [], color=BLUE, marker="o", ms=4, label="Single layer"),
        Line2D([], [], color=ORANGE, ls="", marker="s", ms=6, label="Validation choice from six"),
    ]
    if "all" in data:
        legend.append(Line2D([], [], color=TEAL, ls="--", label="All layers"))
    legend.append(Line2D([], [], color=GREY, ls=":", label="Random"))
    fig.legend(
        handles=legend,
        loc="upper left",
        bbox_to_anchor=(0.092, 1 - 0.30 / fig.get_figheight()),
        frameon=False,
        fontsize=9,
        ncol=4,
        columnspacing=1.5,
        labelcolor=INK,
    )
    fig.supylabel("Long-range precision at L", fontsize=11, color=INK, x=0.004)
    fig.supxlabel(
        "Relative depth (layer / number of layers)",
        fontsize=10.5,
        color=INK,
        y=0.27 / fig.get_figheight(),
    )
    fig.text(
        0.105,
        0.014,
        f"{scaling[0]['n_test']} test chains   /   Shading shows pointwise 95% bootstrap intervals over chains.",
        fontsize=8.5,
        color=GREY,
    )
    save(fig, out, "figure2_layers")
