"""From pivots to barcodes, and the full pipeline."""

import math

from .boundary import boundary_matrix, boundary_matrix_signed
from .reduction import reduce_twist, reduce_zp
from .simplex import sort_filtration


def barcode(pivots, filtration):
    """Intervals (dim, birth, death) read from the reduced matrix.

    A nonzero column j with pivot i gives the pair (i, j): a class of dimension
    dim(i) born at val(i) and killed at val(j). A zero column that is nobody's
    pivot gives an infinite interval.
    """
    paired = set()
    bars = []
    for j, i in enumerate(pivots):
        if i != -1:
            bars.append((filtration[i].dim, filtration[i].val, filtration[j].val))
            paired.add(i)
    for j, i in enumerate(pivots):
        if i == -1 and j not in paired:
            bars.append((filtration[j].dim, filtration[j].val, math.inf))
    bars.sort()
    return bars


def compute_barcode(simplices, p=2):
    """Barcode of a filtration with coefficients in Z/p."""
    filtration = sort_filtration(simplices)
    dims = [s.dim for s in filtration]
    if p == 2:
        pivots, _ = reduce_twist(boundary_matrix(filtration), dims)
    else:
        pivots = reduce_zp(boundary_matrix_signed(filtration, p), dims, p)
    return barcode(pivots, filtration)


def betti_numbers(bars, max_dim=None):
    """Betti numbers of the final complex: the number of infinite bars in each dimension."""
    if max_dim is None:
        max_dim = max(k for k, _, _ in bars)
    betti = [0] * (max_dim + 1)
    for k, _, d in bars:
        if d == math.inf and k <= max_dim:
            betti[k] += 1
    return tuple(betti)


def write_barcode(bars, file_name):
    """One interval per line: `dim birth death`."""
    with open(file_name, "w") as file:
        for k, b, d in bars:
            file.write(f"{k} {b} {'inf' if d == math.inf else d}\n")
