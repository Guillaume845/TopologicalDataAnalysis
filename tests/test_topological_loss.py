import math

import numpy as np
import pytest

from persistence import compute_barcode, distance_matrix, rips_filtration

torch = pytest.importorskip("torch")
from persistence.topological_loss import h0_death_edges, topological_loss  # noqa: E402


@pytest.mark.parametrize("seed", range(5))
def test_death_edges_match_the_barcode(seed):
    """The MST edge lengths are the deaths of the 0-dimensional bars computed by the reduction."""
    points = np.random.default_rng(seed).normal(size=(25, 3))
    d = distance_matrix(points)
    edges = h0_death_edges(d)
    from_edges = sorted(round(d[i, j], 9) for i, j in edges)
    bars = compute_barcode(rips_filtration(distances=d, max_dim=1))
    from_reduction = sorted(round(e, 9) for k, b, e in bars if k == 0 and e != math.inf)
    assert len(edges) == len(points) - 1
    assert from_edges == from_reduction


def test_loss_is_zero_for_an_isometry():
    x = torch.randn(30, 5)
    rotation, _ = torch.linalg.qr(torch.randn(5, 5))
    assert topological_loss(x, x @ rotation + 3.0).item() < 1e-8
    assert topological_loss(x, 2 * x @ rotation, latent_scale=0.5).item() < 1e-8


def test_loss_has_gradients():
    x = torch.randn(40, 10)
    z = torch.randn(40, 2, requires_grad=True)
    loss = topological_loss(x, z)
    loss.backward()
    assert loss.item() > 0
    assert torch.isfinite(z.grad).all() and z.grad.abs().sum() > 0
