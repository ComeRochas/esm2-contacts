"""Figure 1. Compare decoding with all heads and at matched probe size."""

import numpy as np
from matplotlib.ticker import FixedFormatter, FixedLocator, NullLocator

from evaluation.plotting import GREY, INK, ORANGE, TEAL, axes, plt, save


def plot_scaling(rows, out):
    fig, ax = plt.subplots(figsize=(7.1, 4.4))
    fig.subplots_adjust(left=0.115, right=0.965, top=0.81, bottom=0.18)
    axes(ax)
    baseline = next(r["mean"] for r in rows if r["probe"] == "random")
    ax.set_xscale("log")
    xticks = [r["millions"] for r in rows if r["probe"] == "all"]
    top = max(r["hi"] for r in rows if r["probe"] in ("all", "selected", "random"))
    for series, color, marker, offset, label in (
        ("all", TEAL, "o", 0.96, "All layers"),
        ("selected", ORANGE, "s", 1.04, "Single layer · validation choice from six"),
    ):
        data = [r for r in rows if r["probe"] == series]
        if not data:
            continue
        x = np.array([r["millions"] for r in data]) * offset
        y = np.array([r["mean"] for r in data])
        lower = np.minimum(y, [r["lo"] for r in data])
        upper = np.maximum(y, [r["hi"] for r in data])
        ax.errorbar(
            x,
            y,
            yerr=np.vstack([y - lower, upper - y]),
            fmt=marker + "-",
            color=color,
            lw=2.2,
            ms=6.5,
            markeredgecolor="white",
            markeredgewidth=0.9,
            elinewidth=1.3,
            capsize=4,
            label=label,
        )
    ax.axhline(baseline, linestyle=(0, (4, 3)), color=GREY, lw=1.25, label="Random")
    ax.set_xlim(min(xticks) / 1.45, max(xticks) * 1.45)
    ax.xaxis.set_major_locator(FixedLocator(xticks))
    ax.xaxis.set_major_formatter(FixedFormatter([str(v) + "M" for v in xticks]))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_ylim(0, max(0.1, np.ceil(top * 10 + 0.35) / 10))
    ax.set_xlabel("ESM-2 parameters (log scale)", color=INK, labelpad=9)
    ax.set_ylabel("Long-range precision at L", color=INK, labelpad=9)
    handles, labels = ax.get_legend_handles_labels()
    order = sorted(range(len(labels)), key=lambda i: labels[i] == "Random")
    ax.legend(
        [handles[i] for i in order],
        [labels[i] for i in order],
        ncol=3,
        loc="lower left",
        bbox_to_anchor=(-0.01, 1.015),
        borderaxespad=0,
        frameon=False,
        fontsize=9,
        columnspacing=1.6,
        labelcolor=INK,
    )
    fig.text(
        0.115, 0.948, "Contact prediction across ESM-2 sizes", fontsize=15, weight="bold", color=INK
    )
    fig.text(
        0.115,
        0.008,
        f"{rows[0]['n_test']} test chains   /   95% bootstrap intervals by chain. Markers offset for clarity.",
        fontsize=8.5,
        color=GREY,
    )
    save(fig, out, "figure1_scaling")
