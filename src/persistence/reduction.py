"""Reduction of the boundary matrix.

All functions return `pivots`, where `pivots[j]` is the row of the lowest
nonzero entry of the reduced column j, or -1 if that column reduced to zero.
They work on a copy of the matrix.
"""


def add_columns(a, b):
    """Sum of two sorted Z/2 columns (symmetric difference, kept sorted)."""
    i = j = 0
    result = []
    while i < len(a) and j < len(b):
        if a[i] < b[j]:
            result.append(a[i])
            i += 1
        elif b[j] < a[i]:
            result.append(b[j])
            j += 1
        else:
            i += 1
            j += 1
    return result + a[i:] + b[j:]


def reduce_standard(columns):
    """Standard left to right reduction over Z/2.

    While another column on the left has the same pivot, add it.
    Returns (pivots, number of column additions).
    """
    columns = [list(c) for c in columns]
    n = len(columns)
    column_with_pivot = [-1] * n
    pivots = [-1] * n
    additions = 0
    for j in range(n):
        while columns[j] and column_with_pivot[columns[j][-1]] != -1:
            columns[j] = add_columns(columns[j], columns[column_with_pivot[columns[j][-1]]])
            additions += 1
        if columns[j]:
            column_with_pivot[columns[j][-1]] = j
            pivots[j] = columns[j][-1]
    return pivots, additions


def _blocks_by_dimension(dims):
    """Index ranges [start, end) of each dimension, the filtration being sorted by dimension."""
    blocks = {}
    for j, d in enumerate(dims):
        start, _ = blocks.get(d, (j, j))
        blocks[d] = (start, j + 1)
    return blocks


def reduce_twist(columns, dims):
    """Reduction over Z/2 with the twist (clearing) optimisation of Chen and Kerber.

    Dimensions are processed from the highest to the lowest. When column j ends
    with pivot p, simplex p creates a class, so column p would reduce to zero:
    it is cleared directly instead of being reduced.
    Returns (pivots, number of column additions).
    """
    columns = [list(c) for c in columns]
    n = len(columns)
    column_with_pivot = [-1] * n
    pivots = [-1] * n
    additions = 0
    blocks = _blocks_by_dimension(dims)
    for d in sorted(blocks, reverse=True):
        if d == 0:
            continue
        start, end = blocks[d]
        for j in range(start, end):
            while columns[j] and column_with_pivot[columns[j][-1]] != -1:
                columns[j] = add_columns(columns[j], columns[column_with_pivot[columns[j][-1]]])
                additions += 1
            if columns[j]:
                p = columns[j][-1]
                column_with_pivot[p] = j
                pivots[j] = p
                columns[p] = []
    return pivots, additions


def reduce_zp(columns, dims, p):
    """Reduction over Z/p (p prime), with the twist.

    Columns are dicts {row: coefficient}. To cancel the pivot of column j with
    column k, we subtract (c_j / c_k) times column k, the division being taken
    modulo p.
    """
    columns = [dict(c) for c in columns]
    n = len(columns)
    column_with_pivot = [-1] * n
    pivots = [-1] * n
    blocks = _blocks_by_dimension(dims)
    for d in sorted(blocks, reverse=True):
        if d == 0:
            continue
        start, end = blocks[d]
        for j in range(start, end):
            col = columns[j]
            while col:
                low = max(col)
                k = column_with_pivot[low]
                if k == -1:
                    column_with_pivot[low] = j
                    pivots[j] = low
                    columns[low] = {}
                    break
                other = columns[k]
                factor = col[low] * pow(other[low], p - 2, p) % p
                for row, c in other.items():
                    value = (col.get(row, 0) - factor * c) % p
                    if value:
                        col[row] = value
                    else:
                        col.pop(row, None)
    return pivots
