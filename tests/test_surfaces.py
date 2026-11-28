"""Betti numbers of spaces whose homology is known, over Z/2 and Z/3."""

import pytest

from persistence import betti_numbers, boundary_matrix, compute_barcode, reduce_standard, reduce_twist
from persistence.surfaces import SURFACES, ball, from_triangles, sphere

# (Z/2, Z/3) Betti numbers (b0, b1, b2)
EXPECTED = {
    "Moebius band": ((1, 1, 0), (1, 1, 0)),
    "Torus": ((1, 2, 1), (1, 2, 1)),
    "Klein bottle": ((1, 2, 1), (1, 1, 0)),
    "Projective plane": ((1, 1, 1), (1, 0, 0)),
}


@pytest.mark.parametrize("name", list(SURFACES))
def test_surfaces(name):
    simplices = from_triangles(SURFACES[name])
    z2, z3 = EXPECTED[name]
    assert betti_numbers(compute_barcode(simplices, 2), 2) == z2
    assert betti_numbers(compute_barcode(simplices, 3), 2) == z3


@pytest.mark.parametrize("d", range(1, 8))
@pytest.mark.parametrize("p", [2, 3])
def test_spheres_and_balls(d, p):
    expected_sphere = tuple(1 if k in (0, d) else 0 for k in range(d + 1))
    expected_ball = tuple(1 if k == 0 else 0 for k in range(d + 1))
    assert betti_numbers(compute_barcode(sphere(d), p), d) == expected_sphere
    assert betti_numbers(compute_barcode(ball(d), p), d) == expected_ball


@pytest.mark.parametrize("name", list(SURFACES))
def test_twist_gives_the_same_pairs(name):
    simplices = sorted(from_triangles(SURFACES[name]), key=lambda s: (s.dim, s.val))
    columns = boundary_matrix(simplices)
    standard, _ = reduce_standard(columns)
    twist, _ = reduce_twist(columns, [s.dim for s in simplices])
    assert standard == twist
