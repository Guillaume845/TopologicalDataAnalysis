"""A differentiable topological loss for neural networks (needs PyTorch).

For the Rips filtration of a finite metric space, every 0-dimensional class is
born at 0 and dies when an edge merges two components. The edges that kill a
class are exactly the edges of a minimum spanning tree (Kruskal's algorithm is
the matrix reduction restricted to vertices and edges), so the 0-dimensional
diagram is the list of MST edge lengths.

The barcode is a piecewise constant function of the points, but each death is
the length of a specific edge, which is differentiable in the coordinates.
This is what makes the loss below trainable: the pairing is computed without
gradients, then the distances of the selected edges are read in the graph of
the network.

The loss is the one of Moor et al., "Topological Autoencoders" (ICML 2020):

    L_topo = 1/2 |A_X[pi_X] - A_Z[pi_X]|^2 + 1/2 |A_Z[pi_Z] - A_X[pi_Z]|^2

where A_X and A_Z are the distance matrices of a batch in the input and in the
latent space, and pi_X, pi_Z are the edges that kill a 0-dimensional class in
each space. The first term asks the latent space to keep the edges that matter
for the topology of the input; the second forbids the latent space to create
topological features that the input does not have.
"""

import numpy as np
import torch


def h0_death_edges(distances):
    """Edges (i, j) that kill a 0-dimensional class in the Rips filtration.

    `distances` is an (n, n) array. Edges are processed by increasing length,
    as in the filtration, and an edge kills a class when it joins two different
    components (union-find). This returns n - 1 edges, those of a minimum
    spanning tree.
    """
    d = np.asarray(distances)
    n = len(d)
    i, j = np.triu_indices(n, k=1)
    order = np.argsort(d[i, j], kind="stable")
    parent = list(range(n))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    edges = []
    for e in order:
        a, b = find(i[e]), find(j[e])
        if a != b:
            parent[a] = b
            edges.append((i[e], j[e]))
            if len(edges) == n - 1:
                break
    return np.array(edges, dtype=int).reshape(-1, 2)


def topological_loss(x, z, latent_scale=1.0):
    """0-dimensional topological loss between a batch `x` and its encoding `z`.

    Latent distances are multiplied by `latent_scale`. Making it a learnable
    parameter, as Moor et al. do, lets the network match the shape of the
    input without being forced to reproduce its absolute scale.
    """
    a_x = torch.cdist(x, x)
    a_z = torch.cdist(z, z) * latent_scale
    pi_x = torch.as_tensor(h0_death_edges(a_x.detach().cpu().numpy()))
    pi_z = torch.as_tensor(h0_death_edges(a_z.detach().cpu().numpy()))
    term_x = (a_x[pi_x[:, 0], pi_x[:, 1]] - a_z[pi_x[:, 0], pi_x[:, 1]]).pow(2).sum()
    term_z = (a_z[pi_z[:, 0], pi_z[:, 1]] - a_x[pi_z[:, 0], pi_z[:, 1]]).pow(2).sum()
    return 0.5 * (term_x + term_z)
