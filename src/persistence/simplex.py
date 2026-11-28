"""Simplices and filtration files."""


class Simplex:
    """A simplex with its filtration value.

    `vertices` is a sorted tuple of vertex ids, so that a simplex has a single
    representation and can be used as a dictionary key.
    """

    __slots__ = ("dim", "val", "vertices")

    def __init__(self, dim, val, vertices):
        self.dim = dim
        self.val = val
        self.vertices = vertices

    def __repr__(self):
        return f"Simplex(dim={self.dim}, val={self.val}, vertices={self.vertices})"


def sort_filtration(simplices):
    """Sort by (dimension, value).

    Faces come before cofaces, and inside a dimension the order is the order of
    the filtration values. The boundary of a d-simplex only has rows among the
    (d-1)-simplices, so this order gives the same pairs as sorting by value.
    It is also what the twist optimisation needs.
    """
    return sorted(simplices, key=lambda s: (s.dim, s.val))


def read_filtration(file_name):
    """Read a filtration file, one simplex per line: `value dim v0 v1 ...`."""
    simplices = []
    with open(file_name) as file:
        for line in file:
            fields = line.split()
            if not fields:
                continue
            vertices = tuple(sorted(set(map(int, fields[2:]))))
            simplices.append(Simplex(int(fields[1]), float(fields[0]), vertices))
    return sort_filtration(simplices)
