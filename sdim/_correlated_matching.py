"""
Matching in two passes that uses the correlation between edges, at q = 2.

One error often changes two parts of the matching graph at once. Plain matching takes the parts
as independent errors. Here a first matching says which edges probably fired, and a second matching
of the same detection events takes the edges that come together with them as more likely. The idea
is A. Fowler's, "Optimal complexity correction of correlated errors in the surface code",
arXiv:1310.0863. The names here are not public, and nothing in sdim calls them.

The graph. `_graphlike.split_circuit` writes every error as parts on at most two detectors. An edge
is a pair of detectors, or a detector and the boundary, together with the observables that the part
flips. Parts on the same detectors with other observables are parallel edges. An error counts for
every edge among its parts. A part without a detector is no edge, and a part on three or more is
left out. The edges are numbered by (lower detector, higher detector, observables), with the
boundary after all detectors and the observables as a binary number, observable 0 its lowest bit.

Probabilities. Errors are independent and flip with probability pi / 2. Errors with pi_1 and pi_2
that act on one edge merge to pi_1 + pi_2 - pi_1 pi_2, so edge e has the flip probability
P(e) = pi(e) / 2. For two edges e and f let a, b and c be the merged flip probabilities of the
errors on both, on e alone and on f alone. Then

    P(e | f)     = (a (1 - b) (1 - c) + (1 - a) b c) / P(f),
    P(e | not f) = ((1 - a) b (1 - c) + a (1 - b) c) / (1 - P(f)).

Two edges with a common error are partners. An edge that the first pass reports did not always fire.
So the second pass uses

    P'(e | f) = s P(e | f) + (1 - s) P(e | not f),    s = 0.85.

The number s is measured, not derived. It is the share of the reported edges that fired, in sampled
errors of the rotated surface code at distance 5 and 7 with noise of 0.005 per location.

P(e | none) is the probability of e when none of its partners fired. The errors on e are grouped by
the set S of their other edges. A group with the merged flip probability q has the odds

    q / (1 - q) * product over f in S of c_f / (1 - c_f),    c_f the c of the pair (e, f),

because something else has to flip each f in S back. The groups count as independent, which is exact
if their sets have no edge in common, and merge as above. Without partners P(e | none) is P(e).

Weights. The weight of a probability P is log((1 - P) / P) with P at most 1/2, times
(2**24 - 1) / (the largest weight of all P(e) and P(e | none)), rounded to an integer with halves
up, and at least 1. So no weight is zero or negative. The logarithm is correctly rounded, so every
platform has the same integers. All of this happens once, at set-up.

The two passes, integers only.

1. Find the correction F of the detection events with the weights w(e) of P(e).
2. If F holds partners of e, its weight is the larger of 1 and w(e) + sum of (w'(e | f) - w(e)) over
   these partners f. If it holds none, the weight is w(e | none). Whether e itself is in F does not
   matter.
3. Find the correction of the same events with these weights. Its observables are the prediction.

A correction is a set of edges that flips the detection events and no other detector. Each edge has
one integer length W(e) = w(e) * 2**16 + r(e), with a tie number r(e) in [0, 2**16), a fixed hash of
the edge's number, and w(e) the weight of the pass. Each pass takes the correction with the smallest
sum of W(e). If several have the same sum, it takes the one with the smallest sum of 2**e, which
differs for any two sets. So each pass has exactly one answer, whatever method finds it, and the
second sum is needed only where the tie numbers of two sets add up to the same. Without any correction the
prediction is zero. Events on a detector without an edge are ignored.
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass

import numpy as np

from . import _backend, _class_math

_WEIGHT_MAX = 2 ** 24 - 1     # the largest weight
_REPORTED = 0.85              # s of the module docstring
_TIE_BITS = 16
_MIN_P = 1e-300               # the matching decoder's lower clip of a flip probability


@dataclass(eq=False)
class _CorrelatedGraph:
    """
    The graph of the module docstring.

    Edge e joins detector u[e] to v[e], or to the boundary where v[e] is num_detectors. The entries
    ptr[f]:ptr[f + 1] of `partner` and `given` are the partners e of f and w'(e | f). `alone` is
    w(e | none).
    """
    num_detectors: int
    num_observables: int
    u: np.ndarray
    v: np.ndarray
    observables: np.ndarray      # (edges, num_observables) uint8
    weight: np.ndarray
    alone: np.ndarray
    tie: np.ndarray
    ptr: np.ndarray
    partner: np.ndarray
    given: np.ndarray
    num_left_out: int = 0        # parts on three or more detectors

    @property
    def num_edges(self) -> int:
        """Number of edges."""
        return len(self.u)


def _log_odds(p: np.ndarray) -> np.ndarray:
    """log((1 - p) / p) with the correctly rounded logarithm, for p clipped as in the module docstring."""
    p = np.clip(p, _MIN_P, 0.5)
    ratio, at = np.unique(p / (1 - p), return_inverse=True)
    # `log` takes at most 1/2, and x - 1 is exact above that.
    odds = [-_class_math.log(x) if x <= 0.5 else -_class_math.log1p(x - 1) if x < 1 else 0.0 for x in ratio.tolist()]
    return np.array(odds, dtype=np.float64)[at.reshape(-1)]


def _rounded(weight: np.ndarray, scale: float) -> np.ndarray:
    return np.maximum(np.floor(weight * scale + 0.5), 1).astype(np.int64)


def _merged(group: np.ndarray, pi: np.ndarray, n: int) -> np.ndarray:
    """1 - prod(1 - pi) over the entries of each group, from the smallest pi up."""
    order = np.lexsort((pi, group))
    pi = pi[order]
    size = np.bincount(group, minlength=n)
    start = np.cumsum(size) - size
    out = np.zeros(n)
    for k in range(int(size.max(initial=0))):
        at = np.flatnonzero(size > k)
        p = pi[start[at] + k]
        out[at] = out[at] + p - out[at] * p
    return out


def _tie_numbers(n: int) -> np.ndarray:
    """The top 16 bits of splitmix64's output function at (e + 1) * 0x9E3779B97F4A7C15."""
    x = np.arange(1, n + 1, dtype=np.uint64) * np.uint64(0x9E3779B97F4A7C15)
    x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return ((x ^ (x >> np.uint64(31))) >> np.uint64(64 - _TIE_BITS)).astype(np.int64)


def _probabilities(split) -> tuple:
    """
    (u, v, observables, pi(e) and P(e | none) of every edge, f, e, P'(e | f) of every ordered pair in one
    error, parts left out), the pairs sorted by (f, e). The extension gives the same bytes.
    """
    nd, no = split.num_detectors, split.num_observables
    native = getattr(_backend._native(), "correlated_probabilities", None)
    if native is not None and no <= 64:
        u, v, masks, *rest = native(nd, no, split.probability, split.error_ptr, split.part_ptr, split.target,
                                       _REPORTED)
        flips = (masks[:, None] >> np.arange(no, dtype=np.uint64)) & np.uint64(1)
        return u, v, flips.astype(np.uint8), *rest
    parts = len(split.part_ptr) - 1
    part = np.repeat(np.arange(parts), np.diff(split.part_ptr))
    error = np.repeat(np.arange(split.num_errors), np.diff(split.error_ptr))
    is_det = split.target < nd
    dets = np.bincount(part[is_det], minlength=parts)
    u, v = np.full(parts, nd, dtype=np.int64), np.full(parts, -1, dtype=np.int64)
    np.minimum.at(u, part[is_det], split.target[is_det])
    np.maximum.at(v, part[is_det], split.target[is_det])
    v[dets == 1] = nd
    flips = np.zeros((parts, no), dtype=np.uint8)
    flips[part[~is_det], split.target[~is_det] - nd] = 1
    keep = (dets >= 1) & (dets <= 2) & (split.probability[error] > 0)
    u, v, flips, error = u[keep], v[keep], flips[keep], error[keep]

    # Number the edges.
    order = np.lexsort((*flips.T, v, u))
    a, b, c = u[order], v[order], flips[order]
    new = np.ones(len(a), dtype=bool)
    new[1:] = (a[1:] != a[:-1]) | (b[1:] != b[:-1]) | (c[1:] != c[:-1]).any(axis=1)
    edge = np.empty(len(a), dtype=np.int64)
    edge[order] = np.cumsum(new) - 1
    n = int(new.sum())
    u, v, flips = a[new], b[new], c[new]

    # An edge twice in one error cancels. An edge that is left in no error gets no number.
    code, times = np.unique(error * max(n, 1) + edge, return_counts=True)
    code = code[times % 2 == 1]
    error = code // max(n, 1)
    used, edge = np.unique(code % max(n, 1), return_inverse=True)
    edge = edge.reshape(-1)
    n = len(used)
    u, v, flips = u[used], v[used], flips[used]
    pi = split.probability[error]
    total = _merged(edge, pi, n)

    # The ordered pairs (f, e) of edges in one error.
    size = np.bincount(error, minlength=split.num_errors)
    start = np.cumsum(size) - size
    codes, probs = [np.zeros(0, dtype=np.int64)], [np.zeros(0)]
    for k in np.unique(size[size > 1]).tolist():
        first = start[size == k]
        for i in range(k):
            for j in range(k):
                if i != j:
                    codes.append(edge[first + i] * n + edge[first + j])
                    probs.append(pi[first])
    pair, group = np.unique(np.concatenate(codes), return_inverse=True)
    both = _merged(group.reshape(-1), np.concatenate(probs), len(pair))
    f, e = pair // max(n, 1), pair % max(n, 1)
    rest = np.where(both < 1, 1 - both, 1.0)
    pa = both / 2
    pb = np.clip((total[e] - both) / rest, 0, 1) / 2
    pc = np.clip((total[f] - both) / rest, 0, 1) / 2
    given = (pa * (1 - pb) * (1 - pc) + (1 - pa) * pb * pc) / (total[f] / 2)
    other = ((1 - pa) * pb * (1 - pc) + pa * (1 - pb) * pc) / (1 - total[f] / 2)
    given = _REPORTED * given + (1 - _REPORTED) * other

    # P(e | none). The errors on the same set of edges are one group for each of them.
    edges, probs = [np.zeros(0, dtype=np.int64)], [np.zeros(0)]
    for k in np.unique(size[size > 0]).tolist():
        first = start[size == k]
        sets, group = np.unique(edge[first[:, None] + np.arange(k)], axis=0, return_inverse=True)
        half = _merged(group.reshape(-1), pi[first], len(sets)) / 2
        for i in range(k):
            odds = half / (1 - half)
            for j in range(k):
                if i != j:
                    c = pc[np.searchsorted(pair, sets[:, j] * n + sets[:, i])]
                    odds = odds * (c / (1 - c))
            edges.append(sets[:, i])
            probs.append(2 * odds / (1 + odds))
    alone = _merged(np.concatenate(edges), np.concatenate(probs), n) / 2
    alone = np.where(np.bincount(e, minlength=n) > 0, alone, total / 2)
    return u, v, flips, total, alone, f, e, given, int((dets > 2).sum())


def _correlated_graph(split) -> _CorrelatedGraph:
    """The graph and the weights of a `_graphlike.SplitModel` at q = 2."""
    if split.dimension != 2:
        raise ValueError(f"correlated matching needs q = 2, not {split.dimension}")
    u, v, flips, total, alone, f, e, given, left_out = _probabilities(split)
    n = len(u)
    odds, odds_alone = _log_odds(total / 2), _log_odds(alone)
    top = float(max(odds.max(initial=0.0), odds_alone.max(initial=0.0)))
    scale = _WEIGHT_MAX / top if top > 0 else 1.0
    ptr = np.zeros(n + 1, dtype=np.int64)
    np.cumsum(np.bincount(f, minlength=n), out=ptr[1:])
    return _CorrelatedGraph(split.num_detectors, split.num_observables, u, v, flips, _rounded(odds, scale),
                            _rounded(odds_alone, scale), _tie_numbers(n), ptr, e, _rounded(_log_odds(given), scale),
                            left_out)


def _second_weights(graph: _CorrelatedGraph, fired) -> np.ndarray:
    """The weights of the second pass when the first one reports the edges `fired`."""
    change = np.zeros(graph.num_edges, dtype=np.int64)
    partners = np.zeros(graph.num_edges, dtype=bool)
    for f in fired:
        at = slice(graph.ptr[f], graph.ptr[f + 1])
        e = graph.partner[at]
        change[e] += graph.given[at] - graph.weight[e]
        partners[e] = True
    return np.where(partners, np.maximum(graph.weight + change, 1), graph.alone)


def _lengths(graph: _CorrelatedGraph, weight: np.ndarray) -> np.ndarray:
    """W(e) of the module docstring for the weights of a pass."""
    return (weight << _TIE_BITS) + graph.tie


class _Corrections:
    """The correction of the module docstring, by exact integers of any size. For tests, not for speed."""

    def __init__(self, graph: _CorrelatedGraph):
        self.graph = graph
        self.around: list = [[] for _ in range(graph.num_detectors)]
        for e, (u, v) in enumerate(zip(graph.u.tolist(), graph.v.tolist())):
            self.around[u].append((v, e))
            if v < graph.num_detectors:
                self.around[v].append((u, e))

    def _paths(self, x: int, cost: list, targets: set):
        """The distances from x to `targets` and to the boundary, and the last edge of each path."""
        boundary = self.graph.num_detectors
        dist, last, done = {x: 0}, {}, set()
        heap, left = [(0, x)], len(targets) + 1
        while heap and left:
            d, y = heapq.heappop(heap)
            if y in done:
                continue
            done.add(y)
            left -= y == boundary or y in targets
            if y == boundary:
                continue
            for z, e in self.around[y]:
                if z not in dist or d + cost[e] < dist[z]:
                    dist[z] = d + cost[e]
                    last[z] = (y, e)
                    heapq.heappush(heap, (dist[z], z))
        return {y: dist[y] for y in done}, last

    def find(self, events, weight: np.ndarray):
        """The edges of the correction in increasing order, or None if there is none."""
        import networkx as nx

        boundary = self.graph.num_detectors
        events = [x for x in sorted(events) if self.around[x]]
        if not events:
            return []
        cost = [(x << self.graph.num_edges) + (1 << e) for e, x in enumerate(_lengths(self.graph, weight).tolist())]
        targets = set(events)
        found = {x: self._paths(x, cost, targets) for x in events}
        # An event matched to nothing goes to the boundary. `far` stands for a missing boundary.
        far = sum(cost) + 1
        out = {x: found[x][0].get(boundary, far) for x in events}
        pairs = nx.Graph()
        pairs.add_nodes_from(events)
        for i, x in enumerate(events):
            for y in events[i + 1:]:
                d = found[x][0].get(y)
                if d is not None and d < out[x] + out[y]:
                    pairs.add_edge(x, y, weight=out[x] + out[y] - d)
        matched = {tuple(sorted(pair)) for pair in nx.max_weight_matching(pairs)}
        single = targets - {x for pair in matched for x in pair}
        if any(out[x] == far for x in single):
            return None
        edges: set = set()
        for x, y in sorted(matched) + [(x, boundary) for x in sorted(single)]:
            last = found[x][1]
            while y != x:
                y, e = last[y]
                edges ^= {e}
        return sorted(edges)


def _decode_shot(corrections: _Corrections, events):
    """(prediction, edges of the first pass, edges of the second pass), edges None without a correction."""
    graph = corrections.graph
    first = corrections.find(events, graph.weight)
    if first is None:
        return np.zeros(graph.num_observables, dtype=np.uint8), None, None
    second = corrections.find(events, _second_weights(graph, first))
    return graph.observables[second].sum(axis=0, dtype=np.int64).astype(np.uint8) & 1, first, second


class _TwoPassMatching:
    """
    Both passes for many shots, exactly as `_decode_shot`.

    The kernel of sdim's C++ extension solves nearly all shots. It leaves a shot with two answers of the
    same length, and one that is too large for it, to `_decode_shot`, which also decodes everything
    without the extension.
    """

    def __init__(self, graph: _CorrelatedGraph):
        self.graph = graph
        self.corrections = None
        self.tables = None
        self.left = 0                    # shots of the last call that the kernel left
        self.seconds = np.zeros(5)       # of the last call: pass 1, its check, new lengths, pass 2, its check
        native = _backend._native()
        self.native = native if hasattr(native, "correlated_match") else None
        if self.native is not None and graph.num_observables <= 64 and graph.num_edges < 1 << 20:
            bits = np.uint64(1) << np.arange(graph.num_observables, dtype=np.uint64)
            masks = (graph.observables * bits).sum(axis=1, dtype=np.uint64)
            given = (graph.given << _TIE_BITS) + graph.tie[graph.partner]
            self.tables = self.native.correlated_tables(
                graph.num_detectors, graph.u, graph.v, _lengths(graph, graph.weight),
                _lengths(graph, graph.alone), masks, graph.ptr, graph.partner, given)

    def decode(self, detections: np.ndarray, *, timed: bool = False) -> np.ndarray:
        """(shots, num_observables) uint8 predictions for a (shots, num_detectors) array of 0 and 1."""
        if self.tables is None or timed:
            return self._decode(detections, False, timed)[0]
        detections = np.ascontiguousarray(detections, dtype=np.uint8)
        out = np.empty((len(detections), self.graph.num_observables), dtype=np.uint8)
        left = self.native.correlated_predict(self.tables, detections, out)
        self.left = len(left)
        if left:
            self._solve(detections, left, out)
        return out

    def _solve(self, detections: np.ndarray, shots: list, out: np.ndarray, first: list | None = None) -> None:
        """Decodes the given shots in Python."""
        if self.corrections is None:
            self.corrections = _Corrections(self.graph)
        for s in shots:
            out[s], edges, _ = _decode_shot(self.corrections, np.flatnonzero(detections[s]).tolist())
            if first is not None:
                first[s] = edges

    def _decode(self, detections: np.ndarray, with_edges: bool, timed: bool = False) -> tuple:
        """(predictions, the edges of the first pass per shot, None without a correction)."""
        graph = self.graph
        detections = np.ascontiguousarray(detections, dtype=np.uint8)
        out = np.zeros((len(detections), graph.num_observables), dtype=np.uint8)
        first: list = [None] * len(detections)
        if self.tables is None:
            left = np.arange(len(detections))
        else:
            masks, status, ptr, edges, self.seconds = self.native.correlated_match(
                self.tables, detections, with_edges, timed)
            for k in range(graph.num_observables):
                out[:, k] = (masks >> np.uint64(k)) & np.uint64(1)
            left = np.flatnonzero(status < 0)
            if with_edges:
                first = [edges[a:b].tolist() if s == 0 else None for a, b, s in zip(ptr, ptr[1:], status.tolist())]
        self.left = len(left)
        self._solve(detections, left.tolist(), out, first)
        return out, first


class _TwoPassPyMatching:
    """
    Both passes for many shots, with the matching left to PyMatching's public interface.

    The weights w(e) of both passes are those of the module docstring, but the answers are not always
    those of `_decode_shot`. This route differs in ties: PyMatching takes no tie numbers beside
    weights of 24 bits, so a shot with several corrections of the least weight, or nearly so, can get
    another one, in either pass. This class is there to
    measure logical error rates. Needs PyMatching and SciPy.
    """

    def __init__(self, graph: _CorrelatedGraph, block_edges: int = 1 << 13):
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components

        self.graph = graph
        n, nd = graph.num_edges, graph.num_detectors
        self.copies = max(1, block_edges // max(n, 1))
        # Parallel edges are neighbours in the numbering. PyMatching gets the best one of each pair.
        same = (graph.u[1:] == graph.u[:-1]) & (graph.v[1:] == graph.v[:-1])
        self.pair = np.cumsum(np.concatenate([[True], ~same]))[:n] - 1
        self.pairs = int(self.pair[-1]) + 1 if n else 0
        first = np.flatnonzero(np.concatenate([[True], ~same]))[:self.pairs]
        self.u, self.v = graph.u[first], graph.v[first]
        self.has_edge = np.zeros(nd, dtype=bool)
        self.has_edge[self.u] = True
        self.has_edge[self.v[self.v < nd]] = True
        # The rows of the check matrix, column by column. An edge to the boundary has one.
        ends = np.stack([self.u, self.v], axis=1)
        self.ends, self.size = ends[ends < nd], 1 + (self.v < nd)
        # The detectors by component, without those that the boundary reaches.
        links = coo_matrix((np.ones(self.pairs), (self.u, self.v)), shape=(nd + 1, nd + 1))
        _, label = connected_components(links, directed=False)
        self.closed = [np.flatnonzero(label[:nd] == k) for k in np.unique(label[:nd][self.has_edge]).tolist()
                       if k != label[nd]]
        self.best = self._best(graph.weight[None])[0]
        if n:
            self.first = self._matching(graph.weight[self.best][None], None)

    def _best(self, weight: np.ndarray) -> np.ndarray:
        """(shots, pairs) the edge of each pair of detectors with the smallest (length, number)."""
        n = self.graph.num_edges
        if self.pairs == n:
            return np.broadcast_to(np.arange(n), weight.shape)
        out = np.empty((len(weight), self.pairs), dtype=np.int64)
        for s, w in enumerate(weight):
            order = np.lexsort((_lengths(self.graph, w), self.pair))
            out[s] = order[np.unique(self.pair, return_index=True)[1]]
        return out

    def _matching(self, weight: np.ndarray, best):
        """One graph with a copy of the pairs per row of `weight`. The fault ids are pairs, or observables."""
        import pymatching
        from scipy.sparse import csc_matrix

        nd, no = self.graph.num_detectors, self.graph.num_observables
        copies, m = weight.shape
        rows = (np.arange(copies)[:, None] * nd + self.ends).reshape(-1)
        ptr = np.concatenate([[0], np.cumsum(np.tile(self.size, copies))])
        check = csc_matrix((np.ones(len(rows), dtype=np.uint8), rows, ptr), shape=(copies * nd, copies * m))
        if best is None:
            faults = csc_matrix((np.ones(m, dtype=np.uint8), np.arange(m), np.arange(m + 1)), shape=(m, m))
        else:
            flips = self.graph.observables[best.reshape(-1)]
            col, row = np.nonzero(flips)
            ptr = np.concatenate([[0], np.cumsum(flips.sum(axis=1, dtype=np.int64))])
            faults = csc_matrix((np.ones(len(row), dtype=np.uint8), row + col // m * no, ptr),
                                shape=(copies * no, copies * m))
        return pymatching.Matching.from_check_matrix(check, weights=weight.reshape(-1).astype(np.float64),
                                                     faults_matrix=faults)

    def decode(self, detections: np.ndarray) -> np.ndarray:
        """(shots, num_observables) uint8 predictions for a (shots, num_detectors) array of 0 and 1."""
        return self.decode_both(detections)[1]

    def decode_both(self, detections: np.ndarray) -> tuple:
        """(predictions of the first pass alone, predictions of both passes), as `decode`."""
        detections = np.asarray(detections, dtype=np.uint8)
        _, one, back = np.unique(np.packbits(detections, axis=1), axis=0, return_index=True, return_inverse=True)
        plain, out = self._decode(detections[one])
        return plain[back.reshape(-1)], out[back.reshape(-1)]

    def _decode(self, detections: np.ndarray) -> tuple:
        """`decode_both` for different syndromes."""
        graph = self.graph
        out = np.zeros((len(detections), graph.num_observables), dtype=np.uint8)
        plain = out.copy()
        if not graph.num_edges or not graph.num_observables:
            return plain, out
        for start in range(0, len(detections), self.copies):
            events = detections[start:start + self.copies] * self.has_edge
            for nodes in self.closed:
                events[events[:, nodes].sum(axis=1) % 2 == 1] = 0
            shot, pair = np.nonzero(self.first.decode_batch(events))
            fired = self.best[pair]
            here = slice(start, start + len(events))
            np.bitwise_xor.at(plain[here], shot, graph.observables[fired])
            out[here] = plain[here]
            if not len(shot):
                continue
            again, row = np.unique(shot, return_inverse=True)
            # The rows of all fired edges, one after the other.
            size = graph.ptr[fired + 1] - graph.ptr[fired]
            at = np.repeat(graph.ptr[fired] - np.cumsum(size) + size, size) + np.arange(size.sum())
            row, partner = np.repeat(row.reshape(-1), size), graph.partner[at]
            change = np.zeros((len(again), graph.num_edges), dtype=np.int64)
            partners = np.zeros(change.shape, dtype=bool)
            np.add.at(change, (row, partner), graph.given[at] - graph.weight[partner])
            partners[row, partner] = True
            weight = np.where(partners, np.maximum(graph.weight + change, 1), graph.alone)
            best = self._best(weight)
            second = self._matching(np.take_along_axis(weight, best, axis=1), best)
            out[start + again] = second.decode(events[again].reshape(-1)).reshape(len(again), -1)
        return plain, out
