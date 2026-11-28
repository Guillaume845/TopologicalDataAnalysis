"""Compare our Rips filtration and reduction with Gudhi on small random clouds."""

import math

import gudhi
import numpy as np
import pytest

from persistence import compute_barcode, rips_filtration


def _clean(bars, max_dim):
    """Bars of positive length below the top dimension, rounded for comparison.

    In the top dimension of a truncated Rips complex nothing can kill a class,
    and Gudhi does not report those classes, so they are left out.
    """
    out = []
    for k, b, d in bars:
        if k < max_dim and d - b > 1e-9:
            out.append((k, round(b, 9), d if d == math.inf else round(d, 9)))
    return sorted(out)


def _gudhi_bars(points, max_edge, p, max_dim):
    tree = gudhi.RipsComplex(points=points, max_edge_length=max_edge).create_simplex_tree(max_dimension=max_dim)
    tree.compute_persistence(homology_coeff_field=p)
    return [(k, b, d) for k, (b, d) in tree.persistence()]


def _noisy_circle(rng, n):
    t = rng.uniform(0, 2 * np.pi, n)
    return np.c_[np.cos(t), np.sin(t)] + 0.05 * rng.normal(size=(n, 2))


def _noisy_sphere(rng, n):
    x = rng.normal(size=(n, 3))
    return x / np.linalg.norm(x, axis=1, keepdims=True) + 0.03 * rng.normal(size=(n, 3))


@pytest.mark.parametrize("p", [2, 3])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_circle(seed, p):
    points = _noisy_circle(np.random.default_rng(seed), 30)
    ours = compute_barcode(rips_filtration(points, 2, 1.0), p)
    assert _clean(ours, 2) == _clean(_gudhi_bars(points, 1.0, p, 2), 2)


@pytest.mark.parametrize("p", [2, 3])
def test_sphere(p):
    # up to dimension 3, so that the 2-dimensional class of the sphere is compared too
    points = _noisy_sphere(np.random.default_rng(3), 40)
    bars = compute_barcode(rips_filtration(points, 3, 1.2), p)
    assert _clean(bars, 3) == _clean(_gudhi_bars(points, 1.2, p, 3), 3)
    # the cavity of the sphere appears and nothing below the edge cutoff fills it
    assert any(k == 2 and d == math.inf for k, b, d in bars)
