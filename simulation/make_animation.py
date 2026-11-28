"""Animate a Rips filtration and its barcode, computed with this repository's code.

Run from the repository root:  python simulation/make_animation.py
Writes figures/rips.gif.
"""

import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.collections import LineCollection, PolyCollection

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from persistence import compute_barcode, rips_filtration  # noqa: E402


def two_circles(n=70, seed=1):
    """A large and a small noisy circle, side by side."""
    rng = np.random.default_rng(seed)
    n_big = int(n * 0.65)
    t1 = rng.uniform(0, 2 * np.pi, n_big)
    t2 = rng.uniform(0, 2 * np.pi, n - n_big)
    big = np.c_[np.cos(t1), np.sin(t1)]
    small = 0.5 * np.c_[np.cos(t2), np.sin(t2)] + [2.5, 0.0]
    return np.vstack([big, small]) + 0.04 * rng.normal(size=(n, 2))


def main():
    points = two_circles()
    max_edge = 2.0
    filtration = rips_filtration(points, max_dim=2, max_edge=max_edge)
    min_length = 0.05  # shorter bars are noise and would hide the two loops
    bars = [b for b in compute_barcode(filtration, p=2) if b[0] <= 1 and b[2] - b[1] > min_length]
    bars.sort(key=lambda t: (t[0], t[1], -t[2]))

    edges = [s for s in filtration if s.dim == 1]
    triangles = [s for s in filtration if s.dim == 2]
    radii = np.linspace(0, 1.9, 76)

    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11, 4.6), gridspec_kw={"width_ratios": [1.15, 1]})
    fig.subplots_adjust(left=0.03, right=0.97, bottom=0.12, top=0.88, wspace=0.12)

    def draw(frame):
        r = radii[frame]
        ax.clear()
        bx.clear()
        # left: the points, balls of radius r/2, and the Rips complex at scale r
        for x, y in points:
            ax.add_patch(plt.Circle((x, y), r / 2, color="#4c72b0", alpha=0.08, lw=0))
        tri = [points[list(s.vertices)] for s in triangles if s.val <= r]
        ax.add_collection(PolyCollection(tri, facecolors="#dd8452", alpha=0.25, edgecolors="none"))
        seg = [points[list(s.vertices)] for s in edges if s.val <= r]
        ax.add_collection(LineCollection(seg, colors="#333333", linewidths=0.6))
        ax.plot(points[:, 0], points[:, 1], "o", color="#1f3c88", ms=3.5)
        ax.set_xlim(-2.0, 3.6)
        ax.set_ylim(-1.8, 1.8)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title(f"Rips complex at scale r = {r:.2f}")

        # right: the barcode, each bar drawn only up to the current scale
        end = radii[-1]
        for y, (k, b, d) in enumerate(bars):
            if b <= r:
                bx.plot([b, min(d, r)], [y, y], color=f"C{k}", lw=2.2, solid_capstyle="butt")
        bx.axvline(r, color="gray", lw=1, ls="--")
        bx.set_xlim(0, end)
        bx.set_ylim(len(bars), -1)
        bx.set_yticks([])
        bx.set_xlabel("scale r")
        bx.set_title(f"Barcode, bars longer than {min_length}\n($H_0$ blue, $H_1$ orange)", fontsize=10)
        return []

    # hold the last frame for two seconds
    frames = list(range(len(radii))) + [len(radii) - 1] * 24
    anim = FuncAnimation(fig, draw, frames=frames)
    out = ROOT / "figures" / "rips.gif"
    anim.save(out, writer=PillowWriter(fps=12), dpi=72)
    long_loops = sorted((d - b, b, d) for k, b, d in bars if k == 1)[-2:]
    print(f"wrote {out}; two longest H1 bars (length, birth, death): {long_loops}")


if __name__ == "__main__":
    main()
