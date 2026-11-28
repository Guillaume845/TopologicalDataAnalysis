"""Vietoris-Rips filtration of a point cloud."""

import math
from itertools import combinations

import numpy as np

from .simplex import Simplex, sort_filtration


def distance_matrix(points):
    """Euclidean distances between all pairs of rows."""
    points = np.asarray(points, dtype=float)
    squared = (points ** 2).sum(1)
    d2 = squared[:, None] + squared[None, :] - 2 * points @ points.T
    return np.sqrt(np.maximum(d2, 0))


def rips_filtration(points=None, max_dim=2, max_edge=math.inf, distances=None):
    """Rips filtration up to dimension `max_dim`, from points or from a distance matrix.

    A simplex enters when its longest edge does: vertices at 0, an edge at the
    distance between its endpoints, a higher simplex at its diameter. Edges
    longer than `max_edge` are left out, together with every simplex that
    contains them.
    """
    dist = np.asarray(distances, dtype=float) if distances is not None else distance_matrix(points)
    n = len(dist)

    simplices = [Simplex(0, 0.0, (i,)) for i in range(n)]
    neighbours = [set() for _ in range(n)]
    for i, j in combinations(range(n), 2):
        if dist[i, j] <= max_edge:
            neighbours[i].add(j)
            simplices.append(Simplex(1, float(dist[i, j]), (i, j)))

    # cliques of size k + 1 are grown from cliques of size k by adding a larger common neighbour
    cliques = [(i, j) for i in range(n) for j in neighbours[i]]
    for k in range(2, max_dim + 1):
        larger = []
        for clique in cliques:
            common = set.intersection(*(neighbours[v] for v in clique))
            for v in common:
                if v > clique[-1]:
                    new = clique + (v,)
                    value = max(dist[a, b] for a, b in combinations(new, 2))
                    simplices.append(Simplex(k, float(value), new))
                    larger.append(new)
        cliques = larger
    return sort_filtration(simplices)
