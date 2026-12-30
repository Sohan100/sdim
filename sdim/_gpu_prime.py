"""Host preparation for a one-observable unweighted prime-field decoder."""

import operator

import numpy as np

from ._primes import isprime


def _prime_labels(q, n, ptr, ends, coef, obs):
    """Normalize each detector potential as p[t] = y[t] * (X + z[t]) mod q.

    For edge e, a*p[u] + b*p[v] must equal obs[e, 0]. Build a spanning
    forest, then flag every internal edge violating that identity. A wall
    sets the component's X. The device retries on a grown flagged edge or
    unequal walls in a grown cluster. The original CPU row stays intact.

    Return y and z by detector, bad by edge, and X by boundary in edge order.
    """
    q, n = operator.index(q), operator.index(n)
    if not 2 <= q < 1 << 31 or not isprime(q) or not 0 <= n <= 16384:
        raise ValueError("expected prime q below 2**31 and at most 16384 detectors")
    if any(not isinstance(a, np.ndarray) or a.dtype != np.int64 for a in (ptr, ends, coef, obs)):
        raise ValueError("expected int64 edge arrays")
    if (ptr.ndim != 1 or not len(ptr) or ends.ndim != 1 or coef.shape != ends.shape
            or obs.shape != (len(ptr) - 1, 1) or ptr[0] != 0 or ptr[-1] != len(ends)
            or (ptr < 0).any() or (ptr > len(ends)).any() or len(ends) >= 1 << 32):
        raise ValueError("inconsistent edge arrays")
    sizes = np.diff(ptr)
    if ((sizes < 1).any() or (sizes > 2).any() or (ends < 0).any() or (ends >= n).any()
            or (coef <= 0).any() or (coef >= q).any() or (obs < 0).any() or (obs >= q).any()):
        raise ValueError("expected one or two nonzero residues per edge and one observable label")
    inner = np.flatnonzero(sizes == 2)
    start = ptr[inner]
    u, v = ends[start], ends[start + 1]
    if (u == v).any():
        raise ValueError("a two-ended edge needs different detectors")

    lookup = None
    if q <= 257:
        lookup = np.array([0] + [pow(i, -1, q) for i in range(1, q)], dtype=np.int64)

    def inverse(values):
        if lookup is not None:
            return lookup[values]
        keys, index = np.unique(values, return_inverse=True)
        inv = np.fromiter((pow(int(k), -1, q) for k in keys), np.int64, len(keys))
        return inv[index.reshape(-1)]

    # For every node t maintain p[t] = y[t]*p[parent[t]] + offset[t].
    # All roots start with the identity. Hook roots to smaller roots in parallel.
    parent = np.arange(n, dtype=np.int64)
    y, offset = np.ones(n, np.int64), np.zeros(n, np.int64)
    labels = obs[:, 0]
    shifted = labels[inner].any()
    m = len(sizes)
    chosen = np.empty(n, np.int64)
    edges, left, right = inner, u, v
    while len(edges):
        x, w = parent[left], parent[right]
        live = x != w
        if not live.any():
            break
        edges, left, right = edges[live], left[live], right[live]
        # For each larger root choose the smallest adjacent root, then first edge.
        chosen.fill(n * m)
        np.minimum.at(chosen, np.maximum(x, w)[live], np.minimum(x, w)[live] * m + edges)
        child = np.flatnonzero(chosen < n * m)
        up, e = np.divmod(chosen[child], m)
        i = ptr[e]
        a = i + (parent[ends[i]] == child)
        b = 2 * i + 1 - a
        inv = inverse(coef[b] * y[ends[b]] % q)
        if shifted:
            d = (labels[e] - coef[a] * offset[ends[a]] - coef[b] * offset[ends[b]]) % q
            offset[child] = d * inv % q
        y[child] = (-coef[a] * y[ends[a]] % q) * inv % q
        parent[child] = up
        # Compose parent links until all nodes point directly at roots.
        while True:
            grand = parent[parent]
            changing = np.flatnonzero(parent != grand)
            if not len(changing):
                break
            via = parent[changing]
            if shifted:
                offset[changing] = (offset[changing] + y[changing] * offset[via]) % q
            y[changing] = y[changing] * y[via] % q
            parent = grand

    bad = np.zeros(m, dtype=np.bool_)
    a, b = coef[start], coef[start + 1]
    bad[inner] = (a * y[u] + b * y[v]) % q != 0
    if shifted:
        bad[inner] |= (a * offset[u] + b * offset[v]) % q != labels[inner]
    z = offset * inverse(y) % q if shifted else offset
    boundary = np.flatnonzero(sizes == 1)
    j = ptr[boundary]
    t = ends[j]
    walls = (labels[boundary] * inverse(coef[j] * y[t] % q) - z[t]) % q
    return y.astype(np.uint32), z.astype(np.uint32), bad, walls.astype(np.uint32)
