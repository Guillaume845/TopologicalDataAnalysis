"""Plots: barcodes and the hand-drawn triangulations."""

import math

import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection


def most_persistent(bars, n_per_dim=15, log=False):
    """Infinite bars plus the `n_per_dim` most persistent finite bars of each dimension.

    Large filtrations have tens of thousands of bars, almost all of them tiny.
    Persistence is death - birth on a linear scale and log(death / birth) on a log scale.
    """
    positive = [b for _, b, _ in bars if b > 0]
    eps = min(positive) if positive else 1e-12

    def persistence(b, d):
        return math.log(d / max(b, eps)) if log else d - b

    kept = []
    for k in sorted({k for k, _, _ in bars}):
        bk = [(b, d) for kk, b, d in bars if kk == k]
        infinite = [t for t in bk if t[1] == math.inf]
        finite = sorted((t for t in bk if t[1] != math.inf), key=lambda t: -persistence(*t))
        kept += [(k, b, d) for b, d in infinite + finite[:n_per_dim]]
    return kept


def plot_barcode(ax, bars, title="", log=False, end=None, linewidth=2):
    """One horizontal segment per interval, colored by dimension (C0 for H0, C1 for H1, ...).

    Infinite bars are drawn up to `end`, the right edge of the plot.
    """
    finite = [d for _, _, d in bars if d != math.inf]
    if end is None:
        top = max(finite) if finite else 1.0
        end = 3 * top if log else 1.1 * top
    positive = [b for _, b, _ in bars if b > 0]
    left = min(positive) if (log and positive) else 0.0
    bars = sorted(bars, key=lambda t: (t[0], t[1], -t[2]))
    segments = [[(max(b, left), y), (min(d, end), y)] for y, (k, b, d) in enumerate(bars)]
    ax.add_collection(LineCollection(segments, colors=[f"C{k}" for k, _, _ in bars], linewidths=linewidth))
    if log:
        ax.set_xscale("log")
    ax.set_xlim(left, end)
    ax.set_ylim(len(bars), -1)
    ax.set_yticks([])
    ax.set_title(title)


def draw_triangulation(ax, name, grid, flipped, arrows):
    """Draw a 3x3 grid triangulation with its vertex labels and gluing arrows."""
    for r in range(3):
        for c in range(3):
            diagonal = [(c, 3 - r), (c + 1, 2 - r)] if (r, c) in flipped else [(c, 2 - r), (c + 1, 3 - r)]
            ax.plot(*zip(*diagonal), "k-", lw=1)
    for i in range(4):
        ax.plot([0, 3], [i, i], "k-", lw=1)
        ax.plot([i, i], [0, 3], "k-", lw=1)
        for c in range(4):
            ax.text(c, 3 - i, grid[i][c], ha="center", va="center", color="w", fontweight="bold",
                    bbox=dict(boxstyle="circle", fc="#c0392b", ec="none"))
    sides = [(-0.3, 1.5, 0, 0.6, "a", -0.5, 1.5), (3.3, 1.5, 0, 0.6, "a", 3.5, 1.5),
             (1.5, 3.3, 0.6, 0, "b", 1.5, 3.5), (1.5, -0.3, 0.6, 0, "b", 1.5, -0.5)]
    for (x, y, dx, dy, label, lx, ly), s in zip(sides, arrows):
        if s:
            ax.annotate("", (x + s * dx, y + s * dy), (x - s * dx, y - s * dy),
                        arrowprops=dict(arrowstyle="-|>", color="g", lw=2))
            ax.text(lx, ly, label, color="g", fontsize=13, ha="center", va="center")
    ax.set_title(name, pad=20)
    ax.set_xlim(-0.7, 3.7)
    ax.set_ylim(-0.7, 3.7)
    ax.set_aspect("equal")
    ax.axis("off")


def legend_by_dimension(fig, max_dim=2, **kwargs):
    handles = [plt.Line2D([], [], color=f"C{k}", lw=2) for k in range(max_dim + 1)]
    fig.legend(handles, [f"$H_{k}$" for k in range(max_dim + 1)], **kwargs)
