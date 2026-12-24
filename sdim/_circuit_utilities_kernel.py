"""
The numba loops of sdim._circuit_utilities, apart so that importing that module does not load numba.

The operations arrive as the rows of a circuit's store: row r holds the operations ends[r - 1] to
ends[r] - 1, all of one gate.
"""

import numpy as np

from ._jit import _kernel

# What a row's flag says about its operations.
SKIP, MEASURE = 1, 2


@_kernel()
def schedule(ends, flags, kinds, qudits, targets, front, layer, records, start, stop, seen, depth):
    """
    Gives each operation of the rows start to stop - 1 the first layer after those of its qudits.

    front[a] is the first free layer of qudit a, records[k] the layer of measurement record k and
    `seen` the number of records so far.  `layer` is filled where it is not empty (-1 for a
    skipped operation).  Returns (seen, depth).
    """
    keep = len(layer) > 0
    first = ends[start - 1] if start else 0
    for r in range(start, stop):
        end = ends[r]
        flag = flags[r]
        if flag & SKIP:
            if keep:
                for i in range(first, end):
                    layer[i] = -1
            first = end
            continue
        pair = kinds[r] & 2
        for i in range(first, end):
            a = qudits[i]
            at = front[a]
            if pair:
                b = targets[i]
                if front[b] > at:
                    at = front[b]
                front[b] = at + 1
            front[a] = at + 1
            if keep:
                layer[i] = at
            if flag & MEASURE:
                records[seen] = at
                seen += 1
            if at >= depth:
                depth = at + 1
        first = end
    return seen, depth


@_kernel()
def group_layers(layer, starts, order):
    """A counting sort: order[starts[k]:starts[k + 1]] become the operations of layer k, in order."""
    for k in layer:
        if k >= 0:
            starts[k + 1] += 1
    for k in range(len(starts) - 1):
        starts[k + 1] += starts[k]
    at = starts.copy()
    for i in range(len(layer)):
        k = layer[i]
        if k >= 0:
            order[at[k]] = i
            at[k] += 1
    return np.int64(len(order))


@_kernel()
def join_pairs(ends, flags, kinds, qudits, targets, parent, start, stop):
    """Union-find over the two-qudit operations of the rows start to stop - 1."""
    first = ends[start - 1] if start else 0
    for r in range(start, stop):
        end = ends[r]
        if not flags[r] & SKIP and kinds[r] & 2:
            for i in range(first, end):
                a = qudits[i]
                b = targets[i]
                while parent[a] != a:
                    parent[a] = parent[parent[a]]
                    a = parent[a]
                while parent[b] != b:
                    parent[b] = parent[parent[b]]
                    b = parent[b]
                parent[a] = b
        first = end
    return np.int64(0)


@_kernel()
def roots(parent):
    """Points every qudit at the root of its set."""
    for i in range(len(parent)):
        a = i
        while parent[a] != a:
            a = parent[a]
        parent[i] = a
    return np.int64(0)
