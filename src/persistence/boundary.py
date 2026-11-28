"""Sparse boundary matrices."""


def _faces(vertices):
    """Codimension 1 faces of a simplex, the i-th one obtained by removing vertex i."""
    return [vertices[:i] + vertices[i + 1:] for i in range(len(vertices))]


def boundary_matrix(filtration):
    """Boundary matrix over Z/2.

    Column j is the sorted list of the row indices of the faces of simplex j.
    Since every entry is 1, only the positions are stored, and the pivot of a
    column (its lowest nonzero entry) is its last element.
    """
    index = {s.vertices: i for i, s in enumerate(filtration)}
    columns = []
    for s in filtration:
        if s.dim == 0:
            columns.append([])
        else:
            columns.append(sorted(index[f] for f in _faces(s.vertices)))
    return columns


def boundary_matrix_signed(filtration, p):
    """Boundary matrix over Z/p, with the usual signs.

    Column j is a dict {row: coefficient in 1..p-1}. The face obtained by
    removing the i-th vertex has coefficient (-1)^i.
    """
    index = {s.vertices: i for i, s in enumerate(filtration)}
    columns = []
    for s in filtration:
        column = {}
        if s.dim > 0:
            for i, f in enumerate(_faces(s.vertices)):
                column[index[f]] = 1 if i % 2 == 0 else p - 1
        columns.append(column)
    return columns
