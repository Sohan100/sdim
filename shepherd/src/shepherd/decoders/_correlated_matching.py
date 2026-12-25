"""
Matching in two passes that uses the correlation between edges, at q = 2.

One error often changes two parts of the matching graph at once. Plain matching takes the parts
as independent errors. Here a first matching says which edges probably fired, and a second matching
of the same detection events takes the edges that come together with them as more likely. The idea
is A. Fowler's, "Optimal complexity correction of correlated errors in the surface code",
arXiv:1310.0863. The names here are not public, and no decoder calls them yet.

The graph. `sdim._graphlike.split_circuit` writes every error as parts on at most two detectors. An edge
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
So there are two sets of weights,

    P'(e | f) = s P(e | f) + (1 - s) P(e | not f),

with s = 1 for the second pass and s = 0.7 for a third one that few shots need.

P(e | none) is the probability of e when none of its partners fired. The errors on e are grouped by
the set S of their other edges. A group with the merged flip probability q has the odds

    q / (1 - q) * product over f in S of c_f / (1 - c_f),    c_f the c of the pair (e, f),

because something else has to flip each f in S back. The groups count as independent, and merge as above.
That is exact if their sets have no edge in common and no error without e is on two partners of e.
Without partners P(e | none) is P(e).

Weights. The weight of a probability P is log((1 - P) / P) with P at most 1/2, times
(2**24 - 1) / (the largest weight of all P(e) and P(e | none)), rounded to an integer with halves
up, at least 1 and at most 2**24 - 1. So no weight is zero or negative. A logarithm below 2**-30 counts as
0, because P is then 1/2 up to rounding, and if all of them are 0 every weight is 1. The logarithm is
correctly rounded, so every platform has the same integers. All of this happens once, at set-up.

The errors of the model are used twice more. Errors with the same detectors and observables merge, and
so do errors with the same set of edges. Both get weights as above, up to 2**30 - 1, since an error can
be rarer than every edge. An error without a detector is left out of the first list.

The rule, integers only.

1. Find the correction F of the detection events with the weights w(e) of P(e).
2. If F holds partners of e, its weight is the larger of 1 and w(e) + sum of (w'(e | f) - w(e)) over
   these partners f, with s = 1. If it holds none, the weight is w(e | none). Whether e itself is in F does not
   matter. S is the correction of the same events with these weights.
3. If F and S flip the same observables, these are the prediction.
4. Otherwise the shot is cut into parts. Two edges of F or S are in one part if they share a detector, or
   if an error whose edges all lie in F, or all in S, holds both. A shot of at most 8 events is one part.
   A part where F and S flip the same observables keeps them.
5. In any other part let D be the detectors that F flips there. The cost of F is the smallest sum of
   weights of a set of errors that flips D and the observables that F flips in the part, or the split cost
   of F if that is smaller. The cost of S is the same with S. The part takes the observables of S if S
   costs less, else those of F.
6. The search for these costs reads states, which are sets of open detectors. It may read 512 of them in a
   part, or 2**14 in a shot of at most 8 events. If that is not enough in one part, the prediction for the
   whole shot is that of another pass as in step 2, with s = 0.7.

The split cost of a set of edges is the smallest sum of weights over the ways to cut it into edge sets of
errors, each edge covered once. An edge without an error of its own has the weight w(e | none). A group
of more than 12 edges that errors join is cut greedily. The split cost does not see two errors that
cancel on an edge, but the search does.

In the usual noise of a surface code an error flips up to 4 detectors. So a shot that two errors explain
is one part, and its search compares the true costs unless it reaches the limit. Then S wins only if a
set of errors with less weight explains the shot.

A correction is a set of edges that flips the detection events and no other detector. Each edge has
one integer length W(e) = w(e) * 2**16 + r(e), with a tie number r(e) in [0, 2**16), a fixed hash of
the edge's number, and w(e) the weight of the pass. Each pass takes the correction with the smallest
sum of W(e). If several have the same sum, it takes the one with the smallest sum of 2**e, which
differs for any two sets. So each pass has exactly one answer, whatever method finds it, and the
second sum is needed only where the tie numbers of two sets add up to the same. Without any correction the
prediction is zero. Events on a detector without an edge are ignored. The detections
are values mod 2. `_TwoPassMatching` counts the parts left out, and after a call the shots of the third pass and
the shots without a correction.

sdim's C++ extension solves every shot. Without it the same rule runs in Python with exact integers, which is
slow. A shot with so many events that these integers could take more than 1 GB raises a RuntimeError there.
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass

import numpy as np

from sdim import _backend, _class_math

_WEIGHT_MAX = 2 ** 24 - 1     # the largest weight
_ERROR_MAX = 2 ** 30 - 1      # the largest weight of an error, which can be rarer than every edge
_UNSURE = 0.7                 # s of the third pass
_LIMIT = 512                  # states of a search
_SMALL_LIMIT = 2 ** 14        # and of one in a shot of at most _WHOLE events
_WHOLE = 8                    # the kernel has its own copy of this and of _EXACT
_EXACT = 12                   # edges of a group that is cut in the cheapest way
_TIE_BITS = 16
_MOST_BYTES = 2 ** 30         # of the distances of a shot in Python
_LEAST_ODDS = 2.0 ** -30      # a log odds below it counts as 0
_MIN_P = 1e-300               # the matching decoder's lower clip of a flip probability


@dataclass(eq=False)
class _CorrelatedGraph:
    """
    The graph of the module docstring.

    Edge e joins detector u[e] to v[e], or to the boundary where v[e] is num_detectors. The entries
    ptr[f]:ptr[f + 1] of `partner`, `given` and `unsure` are the partners e of f and w'(e | f) for s = 1 and
    s = 0.7. `alone` is w(e | none). The entries set_ptr[k]:set_ptr[k + 1] of `set_edge` are the edges of the errors of
    weight set_weight[k], and those of error_ptr and `error_target` the detectors and observables, observable k as
    num_detectors + k.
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
    unsure: np.ndarray
    set_ptr: np.ndarray
    set_edge: np.ndarray
    set_weight: np.ndarray
    error_ptr: np.ndarray
    error_target: np.ndarray
    error_weight: np.ndarray
    num_left_out: int = 0        # parts on three or more detectors

    @property
    def num_edges(self) -> int:
        """Number of edges."""
        return len(self.u)


def _log_odds(p: np.ndarray) -> np.ndarray:
    """
    log((1 - p) / p) with the correctly rounded logarithm, for p clipped as in the module docstring, and 0 below
    `_LEAST_ODDS`, where only the rounding of p is left.
    """
    p = np.clip(p, _MIN_P, 0.5)
    ratio, at = np.unique(p / (1 - p), return_inverse=True)
    # `log` takes at most 1/2, and x - 1 is exact above that.
    odds = np.array([-_class_math.log(x) if x <= 0.5 else -_class_math.log1p(x - 1) if x < 1 else 0.0
                     for x in ratio.tolist()], dtype=np.float64)
    odds[odds < _LEAST_ODDS] = 0
    return odds[at.reshape(-1)]


def _rounded(odds: np.ndarray, scale: float, top: int) -> np.ndarray:
    # Clipped before the cast, since a float beyond int64 has no defined integer.
    return np.clip(np.floor(odds * scale + 0.5), 1, top).astype(np.int64)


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
    (u, v, observables, pi(e) and P(e | none) of every edge, f, e, P(e | f), P(e | not f) of every ordered pair in
    one error, starts, edges and probabilities of the errors by edges, starts, targets and probabilities of
    the errors by targets, parts left out). The pairs are sorted by (f, e), the edge sets by their edges and
    the others by their targets from the highest down. The extension gives the same bytes.
    """
    nd, no = split.num_detectors, split.num_observables
    native = getattr(_backend._native(), "correlated_probabilities", None)
    if native is not None and no <= 64:
        u, v, masks, *rest = native(nd, no, split.probability, split.error_ptr, split.part_ptr, split.target)
        flips = (masks[:, None] >> np.arange(no, dtype=np.uint64)) & np.uint64(1)
        return u, v, flips.astype(np.uint8), *rest
    parts = len(split.part_ptr) - 1
    part = np.repeat(np.arange(parts, dtype=np.int64), np.diff(split.part_ptr))
    error = np.repeat(np.arange(split.num_errors, dtype=np.int64), np.diff(split.error_ptr))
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
    pa = _merged(group.reshape(-1), np.concatenate(probs), len(pair)) / 2
    f, e = pair // max(n, 1), pair % max(n, 1)
    # c is merged from the errors on f without e. Taking a out of P(f) instead would lose them near 1/2.
    by_edge = np.argsort(edge, kind="stable")
    count = np.bincount(edge, minlength=n)
    size_f = count[f]
    entry = np.repeat(np.arange(len(f), dtype=np.int64), size_f)
    shift = np.arange(len(entry), dtype=np.int64) - np.repeat(np.cumsum(size_f) - size_f, size_f)
    at = by_edge[(np.cumsum(count) - count)[f[entry]] + shift]
    without = ~np.isin(error[at] * max(n, 1) + e[entry], error * max(n, 1) + edge)
    pc = _merged(entry[without], pi[at[without]], len(pair)) / 2
    pb = pc[np.searchsorted(pair, e * n + f)]
    given = (pa * (1 - pb) * (1 - pc) + (1 - pa) * pb * pc) / (total[f] / 2)
    other = ((1 - pa) * pb * (1 - pc) + pa * (1 - pb) * pc) / (1 - total[f] / 2)

    # P(e | none). The errors on the same set of edges are one group for each of them.
    edges, probs, by_edges = [np.zeros(0, dtype=np.int64)], [np.zeros(0)], []
    for k in np.unique(size[size > 0]).tolist():
        first = start[size == k]
        sets, group = np.unique(edge[first[:, None] + np.arange(k, dtype=np.int64)], axis=0, return_inverse=True)
        half = _merged(group.reshape(-1), pi[first], len(sets)) / 2
        by_edges += zip(map(tuple, sets.tolist()), half.tolist())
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
    return (u, v, flips, total, alone, f, e, given, other, *_rows(sorted(by_edges)), *_rows(_by_targets(split)),
            int((dets > 2).sum()))


def _by_targets(split) -> list:
    """[(targets, flip probability)] of the errors that flip a detector, as `_probabilities` has them."""
    found: dict = {}
    for i, p in enumerate(split.probability.tolist()):
        targets: set = set()
        for t in split.target[split.part_ptr[split.error_ptr[i]]:split.part_ptr[split.error_ptr[i + 1]]].tolist():
            targets ^= {t}
        if p > 0 and targets and min(targets) < split.num_detectors:
            found.setdefault(tuple(sorted(targets, reverse=True)), []).append(p)
    keys = sorted(found)
    group = np.repeat(np.arange(len(keys), dtype=np.int64), [len(found[k]) for k in keys])
    pi = np.array([p for k in keys for p in found[k]], dtype=np.float64)
    return [(k[::-1], p / 2) for k, p in zip(keys, _merged(group, pi, len(keys)).tolist())]


def _rows(rows: list) -> tuple:
    """(starts, entries, values) of a list of (entries, value)."""
    ptr = np.zeros(len(rows) + 1, dtype=np.int64)
    np.cumsum([len(a) for a, _ in rows], out=ptr[1:])
    entries = np.array([x for a, _ in rows for x in a], dtype=np.int64)
    return ptr, entries, np.array([p for _, p in rows], dtype=np.float64)


def _correlated_graph(split) -> _CorrelatedGraph:
    """The graph and the weights of a `_graphlike.SplitModel` at q = 2."""
    if split.dimension != 2:
        raise ValueError(f"correlated matching needs q = 2, not {split.dimension}")
    (u, v, flips, total, alone, f, e, given, other, set_ptr, set_edge, set_p, error_ptr, error_target, error_p,
     left_out) = _probabilities(split)
    n = len(u)
    odds, odds_alone = _log_odds(total / 2), _log_odds(alone)
    top = float(max(odds.max(initial=0.0), odds_alone.max(initial=0.0)))
    scale = _WEIGHT_MAX / top if top > 0 else 1.0
    ptr = np.zeros(n + 1, dtype=np.int64)
    np.cumsum(np.bincount(f, minlength=n), out=ptr[1:])

    def weights(p, most=_WEIGHT_MAX):
        return _rounded(_log_odds(p), scale, most)

    return _CorrelatedGraph(split.num_detectors, split.num_observables, u, v, flips,
                            _rounded(odds, scale, _WEIGHT_MAX), _rounded(odds_alone, scale, _WEIGHT_MAX),
                            _tie_numbers(n), ptr, e, weights(given),
                            weights(_UNSURE * given + (1 - _UNSURE) * other), set_ptr, set_edge,
                            weights(set_p, _ERROR_MAX), error_ptr, error_target, weights(error_p, _ERROR_MAX), left_out)


def _second_weights(graph: _CorrelatedGraph, fired, unsure: bool = False) -> np.ndarray:
    """The weights of the second pass when the first one reports the edges `fired`, or those with s = 0.7."""
    change = np.zeros(graph.num_edges, dtype=np.int64)
    partners = np.zeros(graph.num_edges, dtype=bool)
    given = graph.unsure if unsure else graph.given
    for f in fired:
        at = slice(graph.ptr[f], graph.ptr[f + 1])
        e = graph.partner[at]
        change[e] += given[at] - graph.weight[e]
        partners[e] = True
    return np.where(partners, np.maximum(graph.weight + change, 1), graph.alone)


def _lengths(graph: _CorrelatedGraph, weight: np.ndarray) -> np.ndarray:
    """W(e) of the module docstring for the weights of a pass."""
    return (weight << _TIE_BITS) + graph.tie


class _Group:
    """An event or a blossom of `_matching`."""

    def __init__(self, events: list, children: list, ring: list):
        self.events = events
        self.children = children
        self.ring = ring            # a pair (i, j) from each child to the next one
        self.radius = 0
        self.outer: bool | None = None    # None outside of the tree
        self.mate: tuple | None = None    # (i, j) with i inside, and j None at the boundary
        self.up: tuple = ()               # of an inner one: the pair (i, j) to the group above it, i inside

    def match(self, mate: tuple) -> None:
        """Matches the group along `mate`. The child with mate[0] takes it, the others pair up along the ring."""
        self.mate = mate
        m = len(self.children)
        if m:
            base = self.child(mate[0])
            self.children[base].match(mate)
            for q in range(base + 1, base + m, 2):
                i, j = self.ring[q % m]
                self.children[q % m].match((i, j))
                self.children[(q + 1) % m].match((j, i))

    def child(self, i: int) -> int:
        return next(q for q, c in enumerate(self.children) if i in c.events)


class _Matching:
    """
    The cheapest way to match every event i to another one j at the cost pairs[i][j], or to the boundary at the
    cost out[i]. The dict pairs[i] names only the pairs that are possible, and out[i] may be None. The costs are
    integers of any size.

    It is the primal-dual method of J. Edmonds, "Paths, trees, and flowers" (1965), as in the kernel, with one tree
    at a time and no attention to speed. `partner` has the pairs (i, j), with j None at the boundary, or is None if
    there is no way.
    """

    def __init__(self, pairs: list, out: list):
        # Doubled, so that half the slack of a pair in the tree is an integer.
        self.pairs = [{j: 2 * d for j, d in row.items()} for row in pairs]
        self.out = [None if d is None else 2 * d for d in out]
        self.dual = [0] * len(out)
        single = [_Group([i], [], []) for i in range(len(out))]
        self.top = list(single)
        self.tree: list = []
        self.partner: list | None = None
        if all(g.mate is not None or self._grow(g) for g in single):
            for g in self.top:
                g.match(g.mate)
            self.partner = [g.mate for g in single if g.mate[1] is None or g.mate[0] < g.mate[1]]

    def _grow(self, root: _Group) -> bool:
        """Grows a tree from a free event until something can take a new partner."""
        self.tree = [root]
        root.outer = True
        while True:
            step, i, j, inner = self._next()
            if step is None:
                return False
            for g in self.tree:
                g.radius += step if g.outer else -step
                for x in g.events:
                    self.dual[x] += step if g.outer else -step
            if inner is not None:
                self._expand(inner)
                continue
            other = None if j is None else self.top[j]
            if other is not None and other.outer:
                self._contract(i, j)
                continue
            if other is not None and other.mate is not None and other.mate[1] is not None:
                other.up, other.outer = (j, i), False
                partner = self.top[other.mate[1]]
                partner.outer = True
                self.tree += [other, partner]
                continue
            if other is not None:
                other.match((j, i))
            self._augment(i, j)
            for g in self.tree:
                g.outer = None
            return True

    def _next(self) -> tuple:
        """(how far the duals can go, i, j, None) for the pair that stops them, or (.., None, None, inner blossom)."""
        best: tuple = (None, None, None, None)
        for g in self.tree:
            if not g.outer:
                if g.children and (best[0] is None or g.radius < best[0]):
                    best = (g.radius, None, None, g)
                continue
            for i in g.events:
                if self.out[i] is not None and (best[0] is None or self.out[i] - self.dual[i] < best[0]):
                    best = (self.out[i] - self.dual[i], i, None, None)
                for j, d in self.pairs[i].items():
                    other = self.top[j]
                    if other is g or other.outer is False:
                        continue
                    slack = d - self.dual[i] - self.dual[j]
                    if other.outer:
                        slack //= 2
                    if best[0] is None or slack < best[0]:
                        best = (slack, i, j, None)
        return best

    def _augment(self, i: int, j: int | None) -> None:
        """Matches i to j and passes the partners on up to the root."""
        while True:
            g = self.top[i]
            old = g.mate
            g.match((i, j))
            if old is None:
                return
            inner = self.top[old[1]]
            inner.match(inner.up)
            j, i = inner.up

    def _above(self, g: _Group) -> list:
        """The outer groups from the outer one g up to the root."""
        out = [g]
        while out[-1].mate is not None:
            out.append(self.top[self.top[out[-1].mate[1]].up[1]])
        return out

    def _contract(self, i: int, j: int) -> None:
        """The odd cycle that (i, j) closes between two outer groups becomes a blossom."""
        left, right = self._above(self.top[i]), self._above(self.top[j])
        base = next(g for g in left if any(g is h for h in right))
        children, ring = [base], []
        for g in reversed(left[:next(q for q, h in enumerate(left) if h is base)]):
            inner = self.top[g.mate[1]]
            ring += [inner.up[::-1], g.mate[::-1]]
            children += [inner, g]
        ring.append((i, j))
        for g in right[:next(q for q, h in enumerate(right) if h is base)]:
            inner = self.top[g.mate[1]]
            ring += [g.mate, inner.up]
            children += [g, inner]
        new = _Group([x for g in children for x in g.events], children, ring)
        new.mate, new.outer = base.mate, True
        for x in new.events:
            self.top[x] = new
        self.tree = [g for g in self.tree if not any(g is h for h in children)] + [new]

    def _expand(self, g: _Group) -> None:
        """Puts the children of an inner blossom of radius 0 back in its place."""
        g.match(g.mate)
        for c in g.children:
            c.outer = None
            for x in c.events:
                self.top[x] = c
        self.tree = [h for h in self.tree if h is not g]
        m, base, q, up = len(g.children), g.child(g.mate[0]), g.child(g.up[0]), g.up
        # The even way from the entry to the base stays in the tree.
        forward = (base - q) % m % 2 == 0
        step = 1 if forward else -1
        while True:
            c = g.children[q]
            c.up, c.outer = up, False
            self.tree.append(c)
            if q == base:
                return
            q = (q + step) % m
            g.children[q].outer = True
            self.tree.append(g.children[q])
            up = g.ring[q][::-1] if forward else g.ring[(q - 1) % m]
            q = (q + step) % m


class _Corrections:
    """
    The correction of the module docstring, by exact integers of any size. For tests, not for speed.

    A distance has a bit for each edge, so many events in a large graph take a lot of memory. `find` raises an
    error before its distances take more than `_MOST_BYTES`.
    """

    def __init__(self, graph: _CorrelatedGraph):
        self.graph = graph
        self.errors = _Errors(graph)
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
        return {y: dist[y] for y in done if y == boundary or y in targets}, last

    def find(self, events, weight: np.ndarray):
        """The edges of the correction in increasing order, or None if there is none."""
        boundary = self.graph.num_detectors
        events = [x for x in sorted(events) if self.around[x]]
        if not events:
            return []
        # A distance has a bit for each edge, and a search notes a few numbers for each detector.
        size = len(events) * (len(events) * (self.graph.num_edges // 8 + 64) + 256 * boundary)
        if size > _MOST_BYTES:
            raise RuntimeError(
                f"a shot with {len(events)} detection events in a graph with {self.graph.num_edges} edges has too many "
                "events for correlated matching in Python, whose exact integers would take too much memory. sdim's C++ "
                "extension solves such a shot. Install sdim with it, and leave SDIM_NO_NATIVE unset")
        cost = [(x << self.graph.num_edges) + (1 << e) for e, x in enumerate(_lengths(self.graph, weight).tolist())]
        targets = set(events)
        found = [self._paths(x, cost, targets) for x in events]
        out = [dist.get(boundary) for dist, _ in found]
        pairs: list = [{} for _ in events]
        for i in range(len(events)):
            for j in range(i):
                d = found[i][0].get(events[j])
                if d is not None and (out[i] is None or out[j] is None or d < out[i] + out[j]):
                    pairs[i][j] = pairs[j][i] = d
        partner = _Matching(pairs, out).partner
        if partner is None:
            return None
        edges: set = set()
        for i, j in partner:
            x, y, last = events[i], boundary if j is None else events[j], found[i][1]
            while y != x:
                y, e = last[y]
                edges ^= {e}
        return sorted(edges)


class _Errors:
    """The errors of the model for steps 4 to 6 of the module docstring. For tests, not for speed."""

    def __init__(self, graph: _CorrelatedGraph):
        self.graph = graph
        self.single = graph.alone.tolist()
        self.sets: list = [[] for _ in range(graph.num_edges)]    # (edges, weight), by the lowest edge
        for a, b, w in zip(graph.set_ptr.tolist(), graph.set_ptr[1:].tolist(), graph.set_weight.tolist()):
            edges = tuple(graph.set_edge[a:b].tolist())
            if len(edges) == 1:
                self.single[edges[0]] = w
            else:
                self.sets[edges[0]].append((edges, w))
        self.on: list = [[] for _ in range(graph.num_detectors + graph.num_observables)]    # (targets, weight)
        for a, b, w in zip(graph.error_ptr.tolist(), graph.error_ptr[1:].tolist(), graph.error_weight.tolist()):
            targets = tuple(graph.error_target[a:b].tolist())
            for t in targets:
                self.on[t].append((targets, w))
        self.least = [0] * graph.num_observables
        for o in range(graph.num_observables):
            self.least[o] = min((w // self._flips(t) for t, w in self.on[graph.num_detectors + o]), default=2 ** 40)

    def _flips(self, targets) -> int:
        return sum(t >= self.graph.num_detectors for t in targets)

    def inside(self, edges) -> list:
        """The errors on two edges or more, all of them among `edges`."""
        have = set(edges)
        return [x for e in edges for x in self.sets[e] if have.issuperset(x[0])]

    def split_cost(self, edges) -> int:
        """The split cost of a set of edges."""
        inside = self.inside(sorted(edges))
        total = 0
        for group in _joined(edges, [x for x, _ in inside]):
            here = [(set(x), w) for x, w in inside if x[0] in group]
            if len(group) <= _EXACT:
                total += self._cheapest(frozenset(group), here, {})
                continue
            here.sort(key=lambda x: (x[1] - sum(self.single[e] for e in x[0]), sorted(x[0])))
            for x, w in here:
                if x <= group and w < sum(self.single[e] for e in x):
                    group = group - x
                    total += w
            total += sum(self.single[e] for e in group)
        return total

    def _cheapest(self, edges: frozenset, errors: list, known: dict) -> int:
        if not edges:
            return 0
        if edges not in known:
            first = min(edges)
            known[edges] = min([self.single[first] + self._cheapest(edges - {first}, errors, known)]
                               + [w + self._cheapest(edges - x, errors, known)
                                  for x, w in errors if first in x and x <= edges])
        return known[edges]

    def second_wins(self, detectors, a, b, costs, limit: int):
        """
        Whether the observables b have a cheaper set of errors that flips the detectors than a, None at the limit.
        `costs` are the split costs. The kernel reads the same states in the same order (class Search there).
        """
        nd = self.graph.num_detectors
        best = list(costs)
        seen: dict = {}      # state: (cost, class)
        heap: list = []      # (bound, class, number, cost, state)
        number = 0

        def matters(cost, c):
            return (cost, c) < min((best[0], 0), (best[1], 1))

        def expand(bound, cost, c, state):
            nonlocal number
            nodes = sorted(state)
            dets = [x for x in nodes if x < nd]
            left = {error: error[1] for x in dets for error in self.on[x]}
            least = cost
            for x in dets:
                y = min((left[error] for error in self.on[x]), default=None)
                if y is None:
                    return
                for error in self.on[x]:
                    left[error] -= y
                least += y
                if not matters(least, c):
                    return
            taken = [0] * self.graph.num_observables

            def slack(error):
                return left.get(error, error[1]) - sum(taken[t - nd] for t in error[0] if t >= nd)

            for x in nodes[len(dets):]:
                y = min([self.least[x - nd]] + [slack(error) for error in left if x in error[0]])
                taken[x - nd] = y
                least += y
            bound = max(bound, least)
            children = {x: [(max(bound, least + slack(error)), error) for error in self.on[x]]
                        for x in dets or nodes[:1]}
            pick = min(children, key=lambda x: (sum(matters(child, c) for child, _ in children[x]), x))
            for child, (targets, w) in children[pick]:
                if not matters(child, c):
                    continue
                if state == frozenset(targets):
                    best[c] = min(best[c], cost + w)
                    continue
                heapq.heappush(heap, (child, c, number, cost + w, state.symmetric_difference(targets)))
                number += 1

        for c, observables in enumerate((a, b)):
            state = frozenset(detectors) | {nd + o for o in observables}
            if not state:
                best[c] = 0
                continue
            seen[state] = (0, c)
            expand(0, 0, c, state)
        read = 0
        while heap:
            bound, c, _, cost, state = heapq.heappop(heap)
            if not matters(bound, c):
                break
            if state in seen and seen[state] <= (cost, c):
                continue
            seen[state] = (cost, c)
            if read == limit:
                return None
            read += 1
            expand(bound, cost, c, state)
        return best[1] < best[0]

    def settle(self, first: list, second: list, num_events: int):
        """The observables of steps 4 to 6 as a set, None if a search needs more states than its limit."""
        graph = self.graph
        nd = graph.num_detectors
        out = _odd(graph, first)[1]
        ends = {e: {int(graph.u[e]), int(graph.v[e])} - {nd} for e in {*first, *second}}
        links = [x for edges in (first, second) for x, _ in self.inside(edges)]
        at: dict = {}
        for e, nodes in ends.items():
            for x in nodes:
                links.append((at.setdefault(x, e), e))
        if num_events <= _WHOLE:
            links.append(tuple(ends))
        for part in _joined(ends, links):
            one, two = [e for e in first if e in part], [e for e in second if e in part]
            detectors, a = _odd(graph, one)
            _, b = _odd(graph, two)
            if a == b:
                continue
            wins = self.second_wins(detectors, a, b, (self.split_cost(one), self.split_cost(two)),
                                    _SMALL_LIMIT if num_events <= _WHOLE else _LIMIT)
            if wins is None:
                return None
            if wins:
                out = out ^ a ^ b
        return out


def _joined(items, links) -> list:
    """The items in groups, as the links (sequences of items) join them."""
    group = {x: {x} for x in items}
    for link in links:
        for x in link[1:]:
            if group[x] is not group[link[0]]:
                union = group[x] | group[link[0]]
                for y in union:
                    group[y] = union
    return list({id(g): g for g in group.values()}.values())


def _odd(graph: _CorrelatedGraph, edges) -> tuple:
    """(detectors, observables) that the edges flip."""
    detectors: set = set()
    observables: set = set()
    for e in edges:
        detectors ^= {int(graph.u[e]), int(graph.v[e])}
        observables ^= set(np.flatnonzero(graph.observables[e]).tolist())
    return detectors - {graph.num_detectors}, observables


def _decode_shot(corrections: _Corrections, events):
    """
    (prediction, edges of the first pass, edges of the second pass, how the shot was decided), edges None without
    a correction. The last is 0 if both agree, 1 after a search and 2 after a third pass.
    """
    graph = corrections.graph
    out = np.zeros(graph.num_observables, dtype=np.uint8)
    first = corrections.find(events, graph.weight)
    if first is None:
        return out, None, None, 0
    second = corrections.find(events, _second_weights(graph, first))
    observables, way = _odd(graph, first)[1], 0
    if observables != _odd(graph, second)[1]:
        count = sum(bool(corrections.around[x]) for x in events)
        observables, way = corrections.errors.settle(first, second, count), 1
        if observables is None:
            third = corrections.find(events, _second_weights(graph, first, unsure=True))
            observables, way = _odd(graph, third)[1], 2
    out[sorted(observables)] = 1
    return out, first, second, way


class _TwoPassMatching:
    """
    The rule for many shots, exactly as `_decode_shot`.

    The kernel of sdim's C++ extension solves all shots. Without the extension, or if the graph is too
    large for it, `_decode_shot` does.
    """

    def __init__(self, graph: _CorrelatedGraph):
        self.graph = graph
        self.corrections = None
        self.tables = None
        self.num_left_out = graph.num_left_out    # parts on three or more detectors
        # Of the last call: shots where a search reached its limit, and shots without a correction.
        self.num_limited = 0
        self.num_unmatched = 0
        # Of the last timed call: pass 1, its check, new lengths, later passes, their checks, searches, ties.
        self.seconds = np.zeros(7)
        native = _backend._native()
        self.native = native if hasattr(native, "correlated_match") else None
        if self.native is not None and graph.num_observables <= 64 and graph.num_edges < 1 << 20:
            bits = np.uint64(1) << np.arange(graph.num_observables, dtype=np.uint64)
            masks = (graph.observables * bits).sum(axis=1, dtype=np.uint64)
            tie = graph.tie[graph.partner]
            self.tables = self.native.correlated_tables(
                graph.num_detectors, graph.u, graph.v, _lengths(graph, graph.weight),
                _lengths(graph, graph.alone), masks, graph.ptr, graph.partner,
                (graph.given << _TIE_BITS) + tie, (graph.unsure << _TIE_BITS) + tie, graph.set_ptr, graph.set_edge,
                graph.set_weight, graph.num_observables, graph.error_ptr, graph.error_target, graph.error_weight,
                _LIMIT, _SMALL_LIMIT)

    def __reduce__(self):
        # The tables of the extension are made again.
        return type(self), (self.graph,)

    def _events(self, detections) -> np.ndarray:
        """
        The detections as uint8, 0 where there is no event. A value is an element of Z_2, as for the "pymatching"
        decoder: integers count mod 2, other types as int64 does after its cast, and a bool is true if its byte
        is not 0.
        """
        if not isinstance(detections, np.ndarray):
            detections = np.asarray(detections, dtype=np.int64)
        if detections.ndim != 2 or detections.shape[1] != self.graph.num_detectors:
            raise ValueError(f"detections must have shape (shots, {self.graph.num_detectors}), "
                             f"not {detections.shape}")
        if detections.dtype.kind == "b":
            return np.ascontiguousarray(detections).view(np.uint8)
        if detections.dtype.kind not in "iu":
            detections = detections.astype(np.int64)
        if detections.dtype != np.uint8 or detections.max(initial=0) > 1:
            detections = (detections & 1).astype(np.uint8)
        return np.ascontiguousarray(detections)

    def decode(self, detections: np.ndarray, *, timed: bool = False) -> np.ndarray:
        """(shots, num_observables) uint8 predictions for a (shots, num_detectors) array of values mod 2."""
        if self.tables is None or timed:
            return self._decode(detections, False, timed)[0]
        detections = self._events(detections)
        out = np.empty((len(detections), self.graph.num_observables), dtype=np.uint8)
        self.num_limited, self.num_unmatched = self.native.correlated_predict(self.tables, detections, out)
        return out

    def _decode(self, detections: np.ndarray, with_edges: bool, timed: bool = False) -> tuple:
        """(predictions, the edges of the first pass per shot, None without a correction)."""
        graph = self.graph
        detections = self._events(detections)
        out = np.zeros((len(detections), graph.num_observables), dtype=np.uint8)
        first: list = [None] * len(detections)
        if self.tables is None:
            if self.corrections is None:
                self.corrections = _Corrections(graph)
            ways = []
            for s, row in enumerate(detections):
                out[s], first[s], _, way = _decode_shot(self.corrections, np.flatnonzero(row).tolist())
                ways.append(way)
            self.num_limited, self.num_unmatched = ways.count(2), sum(edges is None for edges in first)
            return out, first
        masks, status, ptr, edges, self.seconds, ways, _ = self.native.correlated_match(
            self.tables, detections, with_edges, timed)
        self.num_limited, self.num_unmatched = int((ways == 2).sum()), int((status != 0).sum())
        for k in range(graph.num_observables):
            out[:, k] = (masks >> np.uint64(k)) & np.uint64(1)
        if with_edges:
            first = [edges[a:b].tolist() if s == 0 else None for a, b, s in zip(ptr, ptr[1:], status.tolist())]
        return out, first
