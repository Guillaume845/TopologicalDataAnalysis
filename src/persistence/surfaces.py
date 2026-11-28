"""Test spaces whose homology is known: spheres, balls and four surfaces.

The surfaces are triangulations of a 3x3 grid of squares, each square split in
two triangles, with the sides of the grid glued in pairs (see
figures/triangulations.png). In the projective plane, the diagonal of the
bottom right square is flipped so that no edge appears twice.
"""

from itertools import combinations

from .simplex import Simplex


def _all_faces(vertex_sets, value):
    simplices = []
    for vertices in vertex_sets:
        simplices.append(Simplex(len(vertices) - 1, value(len(vertices) - 1), tuple(vertices)))
    return simplices


def ball(d):
    """The full d-simplex on vertices 1..d+1. Each simplex has value dim + 1."""
    vertices = range(1, d + 2)
    faces = [c for k in range(1, d + 2) for c in combinations(vertices, k)]
    return _all_faces(faces, lambda k: k + 1)


def sphere(d):
    """The boundary of the (d+1)-simplex. Each simplex has value dim + 1."""
    vertices = range(1, d + 3)
    faces = [c for k in range(1, d + 2) for c in combinations(vertices, k)]
    return _all_faces(faces, lambda k: k + 1)


def from_triangles(triangles):
    """All faces of a list of triangles, each simplex with value equal to its dimension."""
    faces = set()
    for t in triangles:
        t = tuple(sorted(t))
        for k in (1, 2, 3):
            faces.update(combinations(t, k))
    return _all_faces(sorted(faces), lambda k: k)


TORUS = [
    (1, 2, 4), (1, 2, 6), (1, 3, 5), (1, 3, 9), (1, 4, 9), (1, 5, 6),
    (2, 3, 7), (2, 3, 8), (2, 4, 8), (2, 6, 7), (3, 5, 7), (3, 8, 9),
    (4, 5, 7), (4, 5, 8), (4, 7, 9), (5, 6, 8), (6, 7, 9), (6, 8, 9),
]

KLEIN_BOTTLE = [
    (1, 2, 5), (1, 2, 6), (1, 3, 5), (1, 3, 9), (1, 4, 6), (1, 4, 9),
    (2, 3, 7), (2, 3, 8), (2, 5, 8), (2, 6, 7), (3, 5, 7), (3, 8, 9),
    (4, 5, 7), (4, 5, 8), (4, 6, 8), (4, 7, 9), (6, 7, 9), (6, 8, 9),
]

MOEBIUS_BAND = [
    (1, 3, 7), (1, 6, 7), (2, 4, 10), (2, 5, 11), (2, 8, 10), (2, 8, 11),
    (3, 4, 9), (3, 7, 9), (4, 9, 10), (5, 6, 12), (5, 11, 12), (6, 7, 12),
    (7, 8, 9), (7, 8, 12), (8, 9, 11), (8, 10, 12), (9, 10, 11), (10, 11, 12),
]

PROJECTIVE_PLANE = [
    (1, 3, 5), (1, 3, 10), (1, 5, 10), (2, 4, 8), (2, 4, 9), (2, 6, 8),
    (2, 6, 9), (3, 4, 7), (3, 4, 10), (3, 5, 7), (4, 7, 8), (4, 9, 10),
    (5, 6, 7), (5, 6, 10), (6, 7, 9), (6, 8, 10), (7, 8, 9), (8, 9, 10),
]

SURFACES = {
    "Moebius band": MOEBIUS_BAND,
    "Torus": TORUS,
    "Klein bottle": KLEIN_BOTTLE,
    "Projective plane": PROJECTIVE_PLANE,
}

# Vertex labels of the 4x4 grid (top row first), as drawn by hand for the report.
# `flipped` lists the squares (row, col) cut along the other diagonal, and
# `arrows` gives the direction of the gluing of the left, right, top and bottom
# sides (0: not glued).
GRIDS = {
    "Moebius band": ([[1, 3, 4, 2], [7, 9, 10, 8], [8, 11, 12, 7], [2, 5, 6, 1]], set(), (1, -1, 0, 0)),
    "Torus": ([[1, 2, 3, 1], [4, 8, 9, 4], [5, 6, 7, 5], [1, 2, 3, 1]], set(), (1, 1, 1, 1)),
    "Klein bottle": ([[1, 2, 3, 1], [5, 8, 9, 4], [4, 6, 7, 5], [1, 2, 3, 1]], set(), (1, -1, 1, 1)),
    "Projective plane": ([[1, 3, 4, 2], [5, 7, 8, 6], [6, 9, 10, 5], [2, 4, 3, 1]], {(2, 2)}, (1, -1, 1, -1)),
}
