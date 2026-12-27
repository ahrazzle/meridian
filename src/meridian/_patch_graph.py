"""Sorted edges shared by patch connectivity and geodesic distances.

The mutual graph is counted on the array device. Its keys are already
unique and lexicographically sorted, so no sparse-matrix construction is
needed for degree sums, connected components or adjacency lists.
"""
import numpy as np


def components(n, u, v):
    """Undirected components, numbered in order of first vertex."""
    root = np.arange(n)
    while len(u):
        a, b = root[u], root[v]
        active = a != b
        if not active.any():
            break
        u, v = u[active], v[active]
        a, b = a[active], b[active]
        np.minimum.at(root, np.maximum(a, b), np.minimum(a, b))
        while not np.array_equal(root, shorter := root[root]):
            root = shorter
    leaders, labels = np.unique(root, return_inverse=True)
    return len(leaders), labels


class Bridges:
    """One upper-triangular entry per pair, with its mutual count."""

    def __init__(self, n, key, weights):
        self.n = n
        self.row, self.col = np.divmod(key, n)
        self.data = weights

    def toarray(self):
        out = np.zeros((self.n, self.n), self.data.dtype)
        out[self.row, self.col] = self.data
        return out

    def degree(self, w):
        return (np.bincount(self.row, weights=w, minlength=self.n)
                + np.bincount(self.col, weights=w, minlength=self.n))


class Adjacency:
    """One component, with both directions in order, including zero lengths."""

    def __init__(self, n, u, v, w):
        self.shape = (n, n)
        self.nnz = 2 * len(w)
        row, col = np.concatenate((u, v)), np.concatenate((v, u))
        order = np.lexsort((col, row))
        self.indices = col[order]
        self.data = np.tile(w, 2)[order]
        self.indptr = np.empty(n + 1, np.int64)
        self.indptr[0] = 0
        self.indptr[1:] = np.cumsum(np.bincount(row, minlength=n))

    def nonzero(self):
        valid = self.data != 0
        rows = np.repeat(np.arange(len(self.indptr) - 1), np.diff(self.indptr))
        return rows[valid], self.indices[valid]

    def csr(self):
        from scipy.sparse import csr_matrix
        return csr_matrix((self.data, self.indices, self.indptr), self.shape)


def partition(n, labels, u, v, w, groups):
    """Visit selected connected components without repeated submatrix copies."""
    slot = np.empty(n, np.int64)
    order = np.argsort(labels[u], kind="stable")
    offsets = np.r_[0, np.cumsum(np.bincount(labels[u]))]
    for points in groups:
        group = labels[points[0]]
        slot[points] = np.arange(len(points))
        e = order[offsets[group]:offsets[group + 1]]
        yield points, Adjacency(len(points), slot[u[e]], slot[v[e]], w[e])
