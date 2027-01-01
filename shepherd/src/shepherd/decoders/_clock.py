"""
What keeps a shot from running in PyMatching without an end.

PyMatching counts the time of its growth in 32 bits. Once a region has grown past 2**31 in its
integer weights, a call may never return. Its weights are scaled so that the heaviest edge has
nearly 2**25 of these units, so it takes a path of about 64 heavy edges. Long memories of codes
without a boundary have such paths, and so has any graph with a detector that far from the boundary.

`match_reach` in native/src/match_reach.cpp explains the bound on the time. On a graph where no
shot can pass the limit, `guard` gives None and nothing changes. On the others a `Guard` looks at
each set of events before PyMatching gets it, in the steps below. Where only an odd number of events
can pass the limit, it takes the first step alone.

1. An odd number of events in a component without a boundary has no matching. The shot is refused
   at once, as PyMatching would do after it has grown over the whole component.
2. A second graph has all weights divided by 64 and an additional boundary edge at every detector,
   as long as the limit. PyMatching grows the same regions there, but the first one that comes to
   the limit takes such an edge. A matching without any of them never comes there, and the shot goes
   to the decoder's own graph.
3. The other shots go to a third graph. Its weights are divided by the smallest power of two with
   which no region can pass the limit. The weights are rounded there, so the decoder may choose
   another one of two corrections of nearly the same weight.
"""

from __future__ import annotations

import sys
from types import SimpleNamespace

import numpy as np

from shepherd.decoders._certify import integer_weights

LIMIT = 2 ** 31                 # of the time, in PyMatching's integer weights
_STEPS = 6                      # the second graph has the weights divided by 2 ** _STEPS
_LONGEST = 2 ** 24 - 1          # the largest weight that PyMatching does not scale down

RETURNS, REFUSED, PAST = 0, 1, 2


def _timed_limit(n: int) -> int:
    """The length of the additional edges of the second graph of `Guard`, for n nodes."""
    # Rounding moves each edge by at most one step. A matching is a forest of fewer than n edges,
    # and the time that a shot needs is half the difference of the weights of two matchings, one of
    # them with two events left out. So the time is wrong by at most n steps. The limit is lower by
    # as much, and no shot can pass it unnoticed.
    return max(_LONGEST - n, _LONGEST // 2)


def least_past(n: int) -> int:
    """No part of a smaller weight, in PyMatching's integer weights, is PAST on a graph with n nodes."""
    return (_timed_limit(n) - n) << (_STEPS + 1)


def _reach(n: int, u: np.ndarray, v: np.ndarray, size: np.ndarray, limit: int) -> tuple:
    """`match_reach`, or the same from scipy without sdim's native module."""
    from shepherd.decoders.pymatching_binarized_qudit_syndromes import _sdim_native
    u, v, size = (np.ascontiguousarray(a, dtype=np.int64) for a in (u, v, size))
    native = getattr(_sdim_native(), "match_reach", None)
    if native is not None:
        return native(n, u, v, size, limit)
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components, dijkstra
    inner = v >= 0
    # An explicit zero is no edge for scipy's sparse graphs, so every length is one unit longer.
    graph = csr_matrix((size[inner] + 1.0, (u[inner], v[inner])), shape=(n, n))
    count, part = connected_components(graph, directed=False)
    closed = np.ones(count, dtype=np.uint8)
    closed[part[u[~inner]]] = 0
    roots = np.unique(part, return_index=True)[1][closed > 0]
    # No distance in a component is longer than all its edges together, so most need no search.
    total = np.bincount(part[u[inner]], weights=size[inner] + 1.0, minlength=count)[closed > 0]
    near = total <= limit / 2
    roots = roots[~near]
    reach, half = 0.0, float(total[near].max(initial=0.0))
    if not inner.all():
        rows = np.concatenate([u[inner], u[~inner]])
        cols = np.concatenate([v[inner], np.full(int((~inner).sum()), n)])
        whole = csr_matrix((np.concatenate([size[inner], size[~inner]]) + 1.0, (rows, cols)), shape=(n + 1, n + 1))
        dist = dijkstra(whole, directed=False, indices=n)
        reach = float(dist[np.isfinite(dist)].max())
    for root in roots.tolist():
        nodes = np.flatnonzero(part == part[root])
        one = dijkstra(graph, directed=False, indices=root)[nodes]
        bound = one.max()
        if bound > limit / 2:
            one = dijkstra(graph, directed=False, indices=nodes[one.argmax()])[nodes]
            other = dijkstra(graph, directed=False, indices=nodes[one.argmax()])[nodes]
            middle = nodes[np.maximum(one, other).argmin()]
            bound = min(bound, dijkstra(graph, directed=False, indices=middle)[nodes].max())
        half = max(half, float(bound))
    return int(reach), int(half), part.astype(np.int64), closed


def _stays_near(n, u, v, weight, limit):
    """The hop bound of match_stays_near, before importing SciPy.

    A retained edge costs at most 2 * (2**24 - 1) units. Crossing at
    most limit // 2**25 edges to the boundary is therefore safe.
    Each pass advances exactly one hop from the previous frontier.
    A disconnected component or an edge PyMatching might drop still
    needs the full check.
    """
    if (not 0 < n <= 1 << 20 or u.ndim != 1 or not 0 < len(u) <= 100_000 or u.shape != v.shape
            or u.shape != weight.shape or u.min() < 0 or v.min() < -1 or u.max() >= n or v.max() >= n
            or not (np.abs(np.asarray(weight, dtype=np.float64)) <= _LONGEST).all()):
        return False
    # Bare nodes have no event to match. Store the boundary in slot -1.
    seen = np.ones(n + 1, dtype=bool)
    seen[u] = seen[v] = False
    seen[-1] = True
    for _ in range(limit >> 25):
        crossing = seen[u] != seen[v]
        if not crossing.any():
            return False
        seen[u[crossing]] = seen[v[crossing]] = True
        if seen.all():
            return True
    return False


def guard(n: int, u: np.ndarray, v: np.ndarray, weight: np.ndarray):
    """
    The `Guard` of a PyMatching graph, or None when every shot stays below the limit.

    Args:
        n: The graph's nodes.
        u, v: The edges' nodes, v = -1 for the boundary. No two edges join the same nodes.
        weight: The edges' weights, as PyMatching got them.
    """
    if len(u) == 0:
        return None
    from shepherd.decoders.pymatching_binarized_qudit_syndromes import _sdim_native
    near = getattr(_sdim_native(), "match_stays_near", None)
    if near is None and "scipy.sparse.csgraph" not in sys.modules:
        near = _stays_near
    if near is not None and near(n, np.ascontiguousarray(u, dtype=np.int64), np.ascontiguousarray(v, dtype=np.int64),
                                 np.ascontiguousarray(weight, dtype=np.float64), LIMIT):
        return None
    size = integer_weights(np.asarray(weight, dtype=np.float64))[0]
    reach, half, part, closed = _reach(n, u, v, np.abs(size), LIMIT)
    return None if max(reach, 2 * half) <= LIMIT else Guard(n, u, v, size // 2, max(reach, half), part, closed)


class Guard:
    """
    The steps of the module docstring for one graph. The graphs are made when a shot first needs
    them. Threads may make one at the same time, and all of them then have the same edges.
    """

    def __init__(self, n, u, v, size, reach, part, closed):
        self._n, self._u, self._v, self._size = n, u, v, size
        self._reach, self._part, self._closed = reach, part, np.asarray(closed) > 0
        self.parity_only = reach <= LIMIT
        self._one = bool(len(self._closed) == 1 and self._closed[0])
        self._ends = np.zeros(n, dtype=bool)      # the nodes with a boundary edge of the graph
        self._ends[u[v < 0]] = True
        self._timed = self._far = self._keys = None

    def _graph(self, u, v, size):
        from shepherd.decoders import pymatching_binarized_qudit_syndromes as matching
        ones = np.ones(len(u), dtype=np.int64)
        edges = SimpleNamespace(dimension=3, num_detectors=self._n, num_observables=1, edge_u=u, edge_cu=ones, edge_v=v,
                                edge_cv=ones, edge_obs=np.zeros((len(u), 1), dtype=np.int64),
                                edge_weight=size.astype(np.float64), fast=False, _batch=False)
        return matching._edges_call(matching._matching_graph(edges))

    def _rounded(self, steps: int) -> np.ndarray:
        """The weights over 2**steps, as integers, and at least 1 where they were not 0."""
        size = np.abs(self._size)
        half = (1 << steps) >> 1
        return np.sign(self._size) * np.maximum((size + half) >> steps, size > 0)

    def _find_past(self, events) -> bool:
        if self._timed is None:
            nodes = np.zeros(self._n, dtype=bool)
            nodes[self._u] = True
            nodes[self._v[self._v >= 0]] = True
            nodes = np.flatnonzero(nodes & ~self._ends)
            size = np.concatenate([self._rounded(_STEPS), np.full(len(nodes), _timed_limit(self._n))])
            self._timed = self._graph(np.concatenate([self._u, nodes]),
                                      np.concatenate([self._v, np.full(len(nodes), -1)]), size)
        pairs = np.asarray(self._timed(events))
        ends = pairs[(pairs < 0).any(axis=1)].max(axis=1)
        return not self._ends[ends].all()

    def edges_past(self, events) -> np.ndarray:
        """The matched edges of a shot that may pass the limit, from the graph of step 3."""
        if self._far is None:
            steps = 1
            while True:
                size = self._rounded(steps)
                # Rounding makes some paths longer, so the bound is taken again.
                if (self._reach >> steps <= LIMIT
                        and max(_reach(self._n, self._u, self._v, 2 * np.abs(size), LIMIT)[:2]) <= LIMIT):
                    break
                steps += 1
            self._far = self._graph(self._u, self._v, size)
        return np.asarray(self._far(events))

    def kind(self, events) -> int:
        """What becomes of a shot with these events: RETURNS, REFUSED or PAST."""
        if self._odd(events):
            return REFUSED
        return PAST if not self.parity_only and self._find_past(events) else RETURNS

    def _odd(self, events) -> bool:
        """Whether a component without a boundary has an odd number of the events."""
        if self._one:
            return len(events) & 1 == 1
        parts = self._part[events]
        parts = parts[self._closed[parts]]
        return bool(len(parts) and (np.bincount(parts) & 1).any())

    def decode(self, events, own) -> np.ndarray:
        """The matched edges of a shot, from `own`, the decoder's own graph, unless it may pass the limit."""
        kind = self.kind(events)
        if kind == REFUSED:
            raise ValueError("an odd number of events in a component without a boundary")
        return own(events) if kind == RETURNS else self.edges_past(events)

    def rows(self, fired: np.ndarray) -> tuple:
        """The `kind` of each row of `fired`, and {row: the numbers of its matched edges} for the rows PAST."""
        kinds, found = np.zeros(len(fired), dtype=np.int64), {}
        if self._one and self.parity_only:
            return np.where(np.count_nonzero(fired, axis=1) & 1, REFUSED, RETURNS), found
        for i in np.flatnonzero(fired.any(axis=1)).tolist():
            events = np.flatnonzero(fired[i])
            kinds[i] = self.kind(events)
            if kinds[i] == PAST:
                found[i] = self._numbers(self.edges_past(events))
        return kinds, found

    def _numbers(self, pairs: np.ndarray) -> np.ndarray:
        def key(a, b):
            return (np.minimum(a, b) + 1) * (self._n + 1) + np.maximum(a, b)
        if self._keys is None:
            keys = key(np.asarray(self._u, dtype=np.int64), np.asarray(self._v, dtype=np.int64))
            order = np.argsort(keys, kind="stable")
            self._keys = keys[order], order
        keys, order = self._keys
        return order[np.searchsorted(keys, key(pairs[:, 0].astype(np.int64), pairs[:, 1].astype(np.int64)))]
