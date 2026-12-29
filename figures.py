"""Figures 1 and 2, saved as PNG and TIFF with 600 dpi in figures/."""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

from tables import NETWORKS, archive, resolution

INK, TEAL, GRAY = "#152b3e", "#00675d", "#51606a"
RULE, TICK = "#c5cfd2", "#9aa9b0"

plt.rcParams.update({
    "font.size": 9,
    "text.color": "#17232c",
    "axes.labelcolor": "#17232c",
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def save(fig, name):
    fig.savefig(f"figures/{name}.png", dpi=600)
    fig.savefig(f"figures/{name}.tif", dpi=600, pil_kwargs={"compression": "tiff_lzw"})


def figure1():
    """Two histories of two edges with the same counts in both windows."""
    fig = plt.figure(figsize=(6.1, 2.48))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(-1.23, 4.04)
    ax.set_ylim(-0.17, 4.15)
    ax.axis("off")
    center = dict(ha="center", va="center")

    for start, y, color, label in [(0, 3.85, INK, "Earlier window  $A$"),
                                   (1, 3.31, TEAL, "Later window  $B$")]:
        line = dict(color=color, lw=1.05, solid_capstyle="butt")
        ax.plot([start, start + 2], [y, y], **line)
        for x in (start, start + 2):
            ax.plot([x, x], [y - 0.1, y + 0.1], **line)
        box = dict(boxstyle="square,pad=.13", fc="white", ec="none")
        ax.text(start + 1, y, label, fontsize=8.9, color=color, bbox=box, **center)
    for x, label in [(0.5, "Leaving  $L$"), (1.5, "Shared  $O$"), (2.5, "Entering  $R$"),
                     (3.54, "Recurrence")]:
        ax.text(x, 2.83, label, fontsize=8.8, weight="bold", color=INK, **center)

    # records of both edges in the leaving, shared and entering interval
    histories = [[(0, 2, 0), (2, 0, 2)],
                 [(1, 1, 1), (1, 1, 1)]]
    for n, history in enumerate(histories):
        top = 2.56 - 1.35 * n
        bottom = top - 1.15
        ax.add_patch(Rectangle((1, bottom), 1, 1.15, fc="#e8edef", ec="none"))
        for x in range(4):
            ax.plot([x, x], [bottom, top], color=RULE, lw=0.75, solid_capstyle="butt")
        for y in (top, bottom):
            ax.plot([0, 3], [y, y], color=RULE, lw=0.65, solid_capstyle="butt")
        ax.text(-1.19, top - 0.575, f"History {n + 1}", fontsize=8.4, weight="bold", va="center")
        for i, counts in enumerate(history):
            y = top - 0.295 - 0.56 * i
            ax.text(-0.19, y, f"$e_{i + 1}$", fontsize=9.2, **center)
            ax.plot([0.08, 2.92], [y, y], color=TICK, lw=0.58, solid_capstyle="butt")
            for interval, count in enumerate(counts):
                marker, color = ("D", TEAL) if interval == 2 else ("o", INK)
                for offset in {0: [], 1: [0.5], 2: [0.34, 0.66]}[count]:
                    ax.scatter(interval + offset, y, s=30, marker=marker, color=color,
                               edgecolor="white", linewidth=0.45, zorder=3)
        ax.text(3.54, top - 0.42, f"$F = {n + 1}$", fontsize=10, color=TEAL, **center)
        ax.text(3.54, top - 0.81, f"{n + 1} of 2 edges", fontsize=8.3, **center)
    save(fig, "Figure_1")


def figure2():
    """Width of the interval for F at every query of the growing count archives."""
    fig, axes = plt.subplots(2, 2, figsize=(6.1, 4.45))
    fig.subplots_adjust(left=0.111, right=0.967, top=0.925, bottom=0.122, hspace=0.44,
                        wspace=0.285)

    def position(width):
        return np.log10(1 + np.asarray(width))

    for i, step in enumerate(["daily", "weekly"]):
        for j, net in enumerate(NETWORKS):
            ax = axes[i, j]
            d = archive(net, f"{step} counts, growing")
            width = d.hi - d.lo
            color, marker, size = [(INK, "o", 5), (TEAL, "D", 3)][j]
            ax.set_title(f"({'abcd'[2 * i + j]})  {net}, {step} releases", loc="left", pad=6,
                         fontsize=8.8, fontweight="bold", color=INK)
            ax.axvspan(27.5, 34.5, facecolor="#dfe6ea", lw=0, zorder=0)
            wide, exact = width[width > 0], width[width == 0]
            ax.scatter(wide.index, position(wide), s=size, color=color, marker=marker,
                       linewidths=0, zorder=4)
            ax.scatter(exact.index, position(exact), s=7, color=color, marker="|",
                       linewidths=0.6, zorder=3)

            # with weekly releases, all seven schedules have to be resolved
            days = [resolution(schedule) for _, schedule in d.groupby("first")]
            note = dict(va="center", fontsize=7.6, color=INK)
            if "none" in days:
                ax.annotate("one schedule not resolved", (d.index[-1], 3.45), ha="right", **note)
            else:
                ax.axvline(max(days), color="#6b6b6b", ls=(0, (2, 2)), lw=0.8, zorder=2)
                ax.annotate(f"day {max(days)}", (max(days), 3.45), xytext=(4, 0),
                            textcoords="offset points", **note)

            ax.set_yticks(position([0, 1, 10, 100, 1000]), ["0", "1", "10", "100", "1,000"])
            ax.set_ylim(-0.19, 3.77)
            left, right = [(6, 3), (16, 12)][j]
            ax.set_xlim(d.index[0] - left, d.index[-1] + right)
            ax.set_xticks([[28, 70, 112, 154, 193], [28, 150, 275, 400, 526]][j])
            ax.tick_params(length=0, labelsize=7.15, pad=3, colors=GRAY)
            ax.set_yticks(position([2, 3, 5, 20, 30, 50, 200, 300, 500]), minor=True)
            ax.tick_params(axis="y", which="minor", length=2.2, width=0.5, color=TICK)
            ax.grid(axis="y", color="#d3dbdf", lw=0.45, zorder=0)
            ax.axhline(0.15, color="#6b6b6b", lw=0.7, ls=(0, (1, 2)), zorder=1)
            ax.spines["left"].set_visible(False)
            ax.spines["bottom"].set_color(RULE)

    fig.text(0.016, 0.52, "Interval width (edges), log(1 + width) scale", rotation=90,
             fontsize=8.5, color=INK, ha="center", va="center")
    fig.text(0.54, 0.023, "Query day", fontsize=8.8, color=INK, ha="center")
    save(fig, "Figure_2")


if __name__ == "__main__":
    figure1()
    figure2()
