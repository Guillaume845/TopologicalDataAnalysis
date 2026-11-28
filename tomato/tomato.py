"""ToMATo: mode-seeking clustering where persistence decides which peaks are real.

1. Estimate a density at each point from its k nearest neighbours.
2. Process the points by decreasing density. A point with no denser neighbour
   is a peak and starts a cluster. Otherwise it joins the cluster of its
   densest neighbour (a discrete gradient step).
3. When a point connects two clusters, the one whose peak is lower dies,
   unless its prominence (peak density minus the density at the merge) is
   at least tau. The (peak, merge) densities are the points of the 0-dimensional
   persistence diagram of the superlevel sets of the density.

Run from this folder:  python tomato.py
"""

import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent


def knn(points, k):
    """Indices of the k nearest neighbours of each point (itself excluded), and their distances."""
    dist, idx = cKDTree(points).query(points, k=k + 1)
    return idx[:, 1:], dist[:, 1:]


def density(dist):
    """Inverse of the mean squared distance to the k nearest neighbours."""
    return 1.0 / np.mean(dist ** 2, axis=1)


def tomato(points, k_density=15, k_graph=10, tau=math.inf):
    """Return (labels, diagram). `diagram` holds (peak density, merge density) pairs.

    Peaks that never die get a merge density of 0.
    """
    neighbours, dist = knn(points, max(k_density, k_graph))
    f = density(dist[:, :k_density])
    graph = neighbours[:, :k_graph]
    n = len(points)
    order = np.argsort(-f)
    rank = np.empty(n, dtype=int)
    rank[order] = np.arange(n)
    parent = np.arange(n)

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    diagram = []
    for i in order:
        upper = [j for j in graph[i] if rank[j] < rank[i]]
        if not upper:
            continue
        g = max(upper, key=lambda j: f[j])
        parent[i] = find(g)
        for j in upper:
            e, ei = find(j), find(i)
            if e == ei:
                continue
            low, high = sorted((e, ei), key=lambda r: f[r])
            if f[low] - f[i] < tau:
                parent[low] = high
                diagram.append((f[low], f[i]))
    labels = np.array([find(i) for i in range(n)])
    roots = set(labels)
    diagram += [(f[r], 0.0) for r in roots]
    return labels, np.array(diagram)


def main(file_name="data/test.xy", k_density=15, k_graph=10, tau=0.35):
    points = np.loadtxt(HERE / file_name)[:, :2]
    _, diagram = tomato(points, k_density, k_graph)
    labels, _ = tomato(points, k_density, k_graph, tau)
    n_clusters = len(set(labels))

    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11, 5))
    top = diagram[:, 0].max() * 1.05
    ax.plot([0, top], [0, top], color="gray", lw=1)
    ax.plot([tau, top], [0, top - tau], color="C3", ls="--", lw=1, label=f"prominence = tau = {tau}")
    ax.scatter(diagram[:, 0], diagram[:, 1], s=12)
    ax.set_xlabel("density at the peak")
    ax.set_ylabel("density where the peak merges")
    ax.set_title("Persistence diagram of the density peaks")
    ax.legend(loc="upper left")
    ax.set_xlim(0, top)
    ax.set_ylim(0, top)
    ax.set_aspect("equal")

    _, colors = np.unique(labels, return_inverse=True)
    bx.scatter(points[:, 0], points[:, 1], c=colors, cmap="tab10", s=8)
    bx.set_title(f"{n_clusters} clusters with tau = {tau}")
    bx.set_aspect("equal")
    bx.set_xticks([])
    bx.set_yticks([])
    fig.tight_layout()
    out = HERE.parent / "figures" / "tomato.png"
    fig.savefig(out, dpi=110)
    print(f"{len(points)} points, {len(diagram)} peaks, {n_clusters} clusters after merging with tau = {tau}; wrote {out}")


if __name__ == "__main__":
    main()
