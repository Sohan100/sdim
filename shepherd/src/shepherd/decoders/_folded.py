"""
_folded.py -- decoding a model with many equal passes on the graph of a few of them.

Internal: `_from_circuit` calls it, and its names may change. The design and its measurements are in
native/folded-decoder-graph.md.

A long memory experiment repeats one period. We compile the model with a few passes and with one
more, check that they differ by exactly one period, and find the detectors whose edges are those of
every pass. A graph of some more passes is then written down from these edges. A shot of the whole
model is decoded on it: a window of events moves through it by whole passes, and clusters of two
windows that meet are decoded again together (`Slider` in native/src/decode_growth.cpp and
`MatchSlider` in native/src/decode_match_folded.cpp). A cluster longer than the graph is decoded on one with
twice the passes, up to the whole graph.
"""

from __future__ import annotations

from operator import index
from typing import NamedTuple

import numpy as np

from sdim._arrays import same_array
from shepherd.decoder import _aligned_contiguous, _reduce_uint64, checked_sparse_rows
from shepherd.decoders import _clock, _threads, union_find
from shepherd.decoders._certify import _INF, integer_weights
from shepherd.decoders._jit import sdim_native
from shepherd.decoders import pymatching_binarized_qudit_syndromes as matching
from shepherd.decoders.pymatching_binarized_qudit_syndromes import CompiledMatchingDecoder
from shepherd.decoders.union_find import CompiledUnionFind


class NotFolded(ValueError):
    """The model has no graph that one more pass extends by one period: use the whole graph."""


class TooLong(ValueError):
    """The model, or a shot of it, would take too long or too much memory."""


class Edges(NamedTuple):
    """The edges of a decoder in its order, as rows that can be compared and moved."""
    ptr: np.ndarray         # (edges + 1,)
    det: np.ndarray         # (ptr[-1],) detectors
    coef: np.ndarray        # (ptr[-1],) their coefficients
    obs: np.ndarray         # (edges, observables)
    value: np.ndarray       # (edges,) probabilities or weights
    num_detectors: int

    def __len__(self) -> int:
        return self.ptr.size - 1

    def part(self, begin: int, end: int, shift: int) -> tuple:
        """(sizes, det, coef, obs, value) of the edges [begin, end), moved by `shift` detectors."""
        a, b = self.ptr[begin], self.ptr[end]
        return (np.diff(self.ptr[begin:end + 1]), self.det[a:b] + shift, self.coef[a:b], self.obs[begin:end],
                self.value[begin:end])


def _joined(parts: list, num_detectors: int) -> Edges:
    sizes, det, coef, obs, value = (np.concatenate(column) for column in zip(*parts))
    ptr = np.zeros(sizes.size + 1, dtype=np.int64)
    np.cumsum(sizes, out=ptr[1:])
    return Edges(ptr, det, coef, obs, value, num_detectors)


def _same(a: Edges, b: Edges) -> bool:
    return a.num_detectors == b.num_detectors and all(same_array(x, y) for x, y in zip(a[:5], b[:5]))


def _runs(good: np.ndarray) -> list[tuple[int, int]]:
    """The stretches [begin, end) of True, the longest first."""
    change = np.flatnonzero(np.diff(np.concatenate([[False], good, [False]]).astype(np.int8)))
    order = np.argsort(change[::2] - change[1::2], kind="stable")
    return [(int(change[2 * k]), int(change[2 * k + 1])) for k in order]


class Period(NamedTuple):
    """
    Edges [first, first + edges) are one pass, and another pass adds `edges` edges and `detectors`
    detectors behind them.
    """
    first: int
    edges: int
    detectors: int


def _moved(edges: Edges, other: Edges, m: int, s: int) -> np.ndarray:
    """Whether edge e + m of `other` is edge e of `edges` moved by s detectors, for every e."""
    n = min(len(edges), len(other) - m)
    good = np.zeros(len(edges), dtype=bool)
    if n <= 0:
        return good
    sizes, to = np.diff(edges.ptr)[:n], slice(m, m + n)
    good[:n] = ((np.diff(other.ptr)[to] == sizes) & (other.obs[to] == edges.obs[:n]).all(axis=1)
                & (other.value[to] == edges.value[:n]))
    e = np.repeat(np.arange(n, dtype=np.int64), sizes)
    inside = good[e]
    e = e[inside]
    here = np.flatnonzero(inside)
    there = here - edges.ptr[e] + other.ptr[e + m]
    differs = (other.det[there] != edges.det[here] + s) | (other.coef[there] != edges.coef[here])
    good[e[differs]] = False
    return good


def _repeats(edges: Edges, m: int, s: int) -> np.ndarray:
    """Whether edge e + m is edge e moved by s detectors, for every e."""
    return _moved(edges, edges, m, s) if m > 0 else np.zeros(len(edges), dtype=bool)


def _added(short: Edges, longer: Edges) -> tuple[int, int]:
    """The edges and the detectors that one more pass adds."""
    m, s = len(longer) - len(short), longer.num_detectors - short.num_detectors
    if m < 0 or s <= 0:
        raise NotFolded("one more pass adds no edges or no detectors")
    return m, s


def _stretches(edges: Edges) -> list[Edges]:
    """
    The edges in parts that each go once through the passes.

    A union-find decoder has its edges in the order of the model's lines, and sdim writes the lines of rank 1
    first and those of higher rank behind them. So the edges of a pass are in two places. Where the lowest
    detector falls back by more than half of the model, the passes begin again. A wrong cut does no harm, since
    every part has to pass the checks alone.
    """
    if not len(edges) or (np.diff(edges.ptr) == 0).any():
        return [edges]
    low = np.minimum.reduceat(edges.det, edges.ptr[:-1])
    return _cut(edges, np.flatnonzero(2 * (low[:-1] - low[1:]) > edges.num_detectors) + 1)


def _cut(edges: Edges, at) -> list[Edges]:
    ends = [0, *(int(x) for x in at), len(edges)]
    return [edges] if len(ends) == 2 else [_joined([edges.part(a, b, 0)], edges.num_detectors)
                                           for a, b in zip(ends[:-1], ends[1:])]


def find_periods(short: Edges, longer: Edges) -> list[tuple[Edges, Period]]:
    """
    The stretches of `short` with the period of each. A period of 0 edges is that of a stretch with edges before
    and behind the passes only: `first` is the first edge that one more pass moves.

    Raises:
        NotFolded: `longer` is not `short` with one period repeated once more in each stretch, bit for bit.
    """
    _added(short, longer)
    parts, more = _stretches(short), _stretches(longer)
    if len(parts) != len(more):
        raise NotFolded("one more pass changes the order of the edges")
    found = []
    for a, b in zip(parts, more):
        m, s = _added(a, b)
        if m:
            found.append((a, find_period(a, b)))
            continue
        still = _moved(a, b, 0, 0)
        period = Period(len(a) if still.all() else int(np.argmin(still)), 0, s)
        if not _same(with_more_passes(a, period, 1), b):
            raise NotFolded("one more pass changes edges and adds none")
        found.append((a, period))
    return found


def with_more_in_all(parts: list[tuple[Edges, Period]], more: int) -> Edges:
    """`with_more_passes` of every stretch, one behind the other."""
    if len(parts) == 1:
        return with_more_passes(*parts[0], more)
    longer = [with_more_passes(*part, more) for part in parts]
    return _joined([edges.part(0, len(edges), 0) for edges in longer], longer[0].num_detectors)


def find_period(short: Edges, longer: Edges) -> Period:
    """
    The period that `longer`, the edges with one more pass, has more than `short`.

    Raises:
        NotFolded: `longer` is not `short` with one period repeated once more, bit for bit.
    """
    m, s = _added(short, longer)
    if m <= 0:
        raise NotFolded("one more pass adds no edges")
    # A loop with a fixed number of passes may repeat as well, and even for longer.
    periods = [Period(first, m, s) for first, end in _runs(_repeats(short, m, s)) if end - first >= m]
    if not periods:
        raise NotFolded("the passes of the short model do not repeat")
    for period in periods:
        if _same(with_more_passes(short, period, 1), longer):
            return period
    raise NotFolded("one more pass adds more than one period")


def with_more_passes(edges: Edges, period: Period, more: int) -> Edges:
    """The edges with `more` further passes."""
    first, m, s = period
    if more > 1:
        # Fill a column in one allocation. Each pass adds s to the detector numbers
        # and one pass of detector entries to the pointers. Other columns repeat.
        def expand(column, start, width, stride=0):
            shape = column.shape[1:]
            result = np.empty((len(column) + more * width, *shape), dtype=column.dtype)
            result[:start] = column[:start]
            end = start + more * width
            added = result[start:end].reshape(more, width, *shape)
            one = column[start:start + width]
            if stride:
                np.add(one, np.arange(more, dtype=np.int64)[:, None] * stride, out=added)
                np.add(column[start:], more * stride, out=result[end:])
            else:
                added[:] = one
                result[end:] = column[start:]
            return result

        a = int(edges.ptr[first])
        count = int(edges.ptr[first + m]) - a
        return Edges(expand(edges.ptr, first, m, count), expand(edges.det, a, count, s),
                     expand(edges.coef, a, count), expand(edges.obs, first, m),
                     expand(edges.value, first, m), edges.num_detectors + more * s)
    parts = [edges.part(0, first, 0)]
    parts += [edges.part(first, first + m, i * s) for i in range(more)]
    parts.append(edges.part(first, len(edges), more * s))
    return _joined(parts, edges.num_detectors + more * s)


def _alike(edges: Edges, period: Period, det_ptr: np.ndarray, det_edge: np.ndarray) -> np.ndarray:
    """For each detector, whether its list of edges is that of the detector one pass later, moved."""
    begin, m, s = period
    nd = edges.num_detectors
    good_edge = _repeats(edges, m, s)
    first, end = next((run for run in _runs(good_edge) if run[0] <= begin < run[1]), (0, 0))
    good_edge[:first] = good_edge[end:] = False
    sizes = np.diff(det_ptr)
    good = np.zeros(nd, dtype=bool)
    good[:-s] = sizes[s:] == sizes[:-s]
    t = np.repeat(np.arange(nd, dtype=np.int64), sizes)
    inside = good[t]
    t = t[inside]
    here = np.flatnonzero(inside)
    there = here - det_ptr[t] + det_ptr[t + s]
    bad = (det_edge[there] != det_edge[here] + m) | ~good_edge[det_edge[here]]
    good[t[bad]] = False
    return good


def repeated_detectors(edges: Edges, period: Period, det_ptr: np.ndarray, det_edge: np.ndarray) -> tuple[int, int]:
    """
    The detectors [lo, hi) whose lists of edges are those of the detectors of one pass, moved. In
    a model with more passes these lists are the same for every pass.
    """
    return _longest([(edges, period)], _alike(edges, period, det_ptr, det_edge), np.diff(det_ptr))


def repeated_in_all(parts: list[tuple[Edges, Period]]) -> tuple[int, int]:
    """
    `repeated_detectors` for edges in several stretches. The list of a detector is its edges of the first
    stretch, then those of the second and so on, so it repeats where all of them do.
    """
    lists = [_lines_by_detector(edges) for edges, _ in parts]
    good = np.logical_and.reduce([_alike(*part, *pair) for part, pair in zip(parts, lists)])
    return _longest(parts, good, sum(np.diff(ptr) for ptr, _ in lists))


def _longest(parts: list[tuple[Edges, Period]], good: np.ndarray, sizes: np.ndarray) -> tuple[int, int]:
    s = parts[0][1].detectors
    # Detectors without edges all have the same lists, so the longest stretch may be one of these.
    amount = np.concatenate([[0], np.cumsum(sizes, dtype=np.int64)])
    for lo, end in sorted(_runs(good), key=lambda run: amount[run[0]] - amount[run[1]]):
        if amount[lo] < amount[end] and all(certified(*part, lo, end + s) for part in parts):
            return lo, end + s
    return 0, 0


def _lines_by_detector(edges: Edges) -> tuple[np.ndarray, np.ndarray]:
    """(ptr, edge): the edges of detector t are edge[ptr[t]:ptr[t + 1]], in their order."""
    ptr = np.zeros(edges.num_detectors + 1, dtype=np.int64)
    np.cumsum(np.bincount(edges.det, minlength=edges.num_detectors), out=ptr[1:])
    return ptr, np.repeat(np.arange(len(edges), dtype=np.int64), np.diff(edges.ptr))[np.argsort(edges.det, kind="stable")]


def certified(edges: Edges, period: Period, lo: int, hi: int) -> bool:
    """
    Whether every detector of a longer model has its place on the graph of `edges`, with all of its edges.

    A shot is decoded on this graph moved by some passes. There [lo, hi) stands for the detectors of these
    passes, everything before for the start of the model, and everything behind for its end. This is right
    when the following holds for the model with one more pass:

    1. Each detector before `hi` has the edges that it has on this graph.
    2. Each detector from `lo` on has its edges again one pass later, moved by one pass.

    Then it holds for any number of passes. Another pass is put in at the same place, so 2 does not depend on
    how many there are, and 1 follows for the next pass from 1 and 2. It takes the time of one look at the edges.
    """
    _, m, s = period
    more = with_more_passes(edges, period, 1)
    n = edges.num_detectors
    if not 0 <= lo < hi <= n or s <= 0 or more.num_detectors != n + s or (more.det >= n + s).any():
        return False
    ptr, edge = _lines_by_detector(edges)
    more_ptr, more_edge = _lines_by_detector(more)

    def same(a: int, b: int, lines: int, detectors: int) -> bool:
        here, there = slice(ptr[a], ptr[b]), slice(more_ptr[a + detectors], more_ptr[b + detectors])
        return (same_array(np.diff(ptr[a:b + 1]), np.diff(more_ptr[a + detectors:b + detectors + 1]))
                and same_array(edge[here] + lines, more_edge[there])
                and bool(_moved(edges, more, lines, detectors)[edge[here]].all()))
    return same(0, hi, 0, 0) and same(lo, n, m, s)


# The passes of the graph of `fitted`. Three things ask for a longer window.
# Every window costs as much as decoding some 16 passes: the passes that two windows share, and the start
# of the kernel. No graph has fewer than `_shortest` passes, 64 for union-find, so that this is at most a
# quarter. Matching at q = 2 decodes a pass faster and gets 80. Longer graphs lose in the cache what they save.
# When more detectors fire the clusters reach further, and more of them meet the end of a window and are
# decoded again. The passes per share of the detectors that fire.
_PASSES_PER_SHARE = 1000
# A small code has few events per pass, and its tables fit in the cache at any length. So many edges.
_SMALLEST_GRAPH = 5000
# No cell got faster by more than a few per cent beyond this, and the set-up grows with it.
_LONGEST = 160
# The largest weights of the graphs with rounded weights, each for matchings 16 times as long.
_ROUNDED = 2 ** 18, 2 ** 14, 2 ** 10
# What PyMatching's clock holds, twice the weights: it does not return beyond that.
_CLOCK = np.iinfo(np.int32).max
# The bound of `_clock.least_past` falls with the detectors and is 0 from 2 ** 23 on. Below this value it is worth a
# look whether any shot of the whole graph can be rounded at all.
_LEAST_PAST = 2 ** 30
_FAR = ("a shot has an event without a partner, or one that is too far from the next one for PyMatching's integers. "
        "The union_find decoder has no such limit.")
# A graph for a single shot does not take more memory than this.
_GRAPH_MEMORY = 2 ** 32
# For union-find `fitted` leaves smaller graphs than this whole. A whole graph decodes faster while it fits in
# a core's cache, and the short one is behind up to ten times that size when more than this share of the detectors fire.
_FEWEST_EDGES = 100_000
_DENSE_SHARE = 0.11
# Matching is faster on the whole graph at nearly any size that was timed, by up to 40 % at q = 2 and up to ten
# times at q > 2. So `fitted` leaves a model to it while it takes less memory than this. At q = 2 that is for
# models that are written out only. PyMatching's graph and the decoder's arrays take about 1,000 bytes per edge.
_FLAT_MEMORY = 2 ** 30
_BYTES_PER_EDGE = 1000
# With `as_whole` at q = 2 both graphs give one prediction. The short one is ready sooner and takes up to 0.1 us
# more for each event, and the whole one with its tables takes about 1.5 us for each edge to make. So a decoder
# changes over after so many events per edge, but only below `_FLAT_MEMORY`. Events that the short one leaves out because no
# observable can see them cost it next to nothing, so they don't count. But each call also takes about 30 us more than on the
# whole graph. So up to 600 of them in a call do count, and small calls change over as if nothing was left out.
_EVENTS_PER_EDGE, _LEFT_OUT_PER_CALL = 15, 600
# With `as_whole` at q = 2, a shot that is too long for the graph after so many doublings goes to the whole one.
_DOUBLINGS = 1
# An event that lifting leaves over goes to the boundary, or as far to another one. sdim's kernel adds up to
# 32 edges, so 16 to the boundary leave room for both ends of a path. Beyond them a shot takes a time
# that grows faster than its rounds.
_MOST_HOPS = 16
# The passes before a window whose clusters it can still meet. A shot that needs more begins again.
_KEEP = 32
# A call takes a further thread for each of so many events, about 5 ms of decoding.
_EVENTS_PER_THREAD = 20_000
# Detector entries converted to sparse events together for a dense call to _LoopMatching.
_LIFT_VALUES = 1 << 22
# _LoopMatching takes 20 to 60 us longer than the whole graph for a call of so few shots with so few events, and less time
# for more of them. After this many such calls, and one more for each 64 detectors, it makes the whole graph. Eight calls
# without an event count as one.
_SHORT_SHOTS, _SHORT_EVENTS, _SHORT_CALLS = 64, 64, 256
# With the whole graph made, a call with fewer events than this is not worth the time to look for those to leave out.
_FEWEST_TO_LOOK = 16
_NO_COUNTS = (0, 0, 0, 0)


def union_find_edges(compiled: CompiledUnionFind) -> Edges:
    return Edges(compiled._edge_ptr, compiled._edge_det, compiled._edge_coef, compiled._edge_obs,
                 np.asarray(compiled.edge_prob, dtype=np.float64), compiled.num_detectors)


def matching_edges(compiled: CompiledMatchingDecoder) -> Edges:
    """The edges of a matching decoder, the boundary left out of their detectors."""
    inner = compiled.edge_v >= 0
    has = np.stack([np.ones(inner.size, dtype=bool), inner], axis=1)
    ptr = np.zeros(inner.size + 1, dtype=np.int64)
    np.cumsum(has.sum(axis=1), out=ptr[1:])
    return Edges(ptr, np.stack([compiled.edge_u, compiled.edge_v], axis=1)[has],
                 np.stack([compiled.edge_cu, compiled.edge_cv], axis=1)[has],
                 np.asarray(compiled.edge_obs), np.asarray(compiled.edge_weight), compiled.num_detectors)


def fired_share(dem, first: int, detectors: int) -> float:
    """
    The expected share of the detectors first .. first + detectors - 1 that fire. A mechanism draws the
    powers of its generators uniformly, so it leaves a detector that it touches alone in 1 / q of the draws.
    """
    probability, generators, sizes, target, _ = dem._flatten()
    mechanism = np.repeat(np.repeat(np.arange(probability.size, dtype=np.int64), generators), sizes)
    here = (target >= first) & (target < first + detectors)
    # Only the sorted keys are needed. np.unique can load numpy.ma on the first decode.
    pair = mechanism[here] * detectors + target[here] - first
    if pair.size > 1:
        pair.sort()
        pair = pair[np.concatenate(([True], pair[1:] != pair[:-1]))]
    quiet = np.zeros(detectors)
    np.add.at(quiet, pair % detectors, np.log1p(-np.minimum(probability[pair // detectors], 1 - 1e-12)))
    return float((1 - 1 / dem.dimension) * -np.expm1(quiet).mean())


class _Level(NamedTuple):
    compiled: CompiledUnionFind | CompiledMatchingDecoder
    passes: int
    lo: int
    hi: int


class _Folded:
    """What the two decoders below share: the checks, the graphs, and the ways to call them."""

    _kernel = ""                                # the function of sdim's native module
    _marks = ""                                 # and the one that finds what no observable can see
    _unread = None                              # the detectors that `_call` leaves out where only predictions are needed
    deduplicate_syndromes = True
    _passes_per_share = _PASSES_PER_SHARE

    # Whether many events make it decode on the whole graph (`_wants_whole`). Then it counts its events and shots.
    _goes_over = False

    def __init__(self, compile_passes, passes: int, short: int, length: int | None = None,
                 margin: int | None = None, always: bool = False, as_whole: bool = False,
                 fewest: tuple | None = None, most_memory: float | None = None, flat=None):
        """
        Args:
            compile_passes: compile_passes(k) gives the compiled decoder of the model with k passes.
            passes: The passes of the whole model.
            short: The passes of the model that is compiled, and compared with the one of short + 1.
            length: The passes of the graph that windows are decoded on, `short` by default. 0 for as many
                as the noise needs (`fitted`).
            margin: The passes before the first event of a window, for clusters that grow backwards. Two
                by default, or a fifth of the repeated part if that is less.
            always: With `length` 0, take the short graph where the whole one may be as fast too.
            as_whole: Give the predictions of the whole graph's decoder bit for bit. Matching then decodes a
                shot on the whole graph if it has a tie, or events so far apart that weights may be rounded. That
                graph is built for the first of them, and TooLong says when there is no memory for it.
            fewest: (edges, lengths): with `length` 0 and without `always`, take the short graph if the whole one has
                so many edges and so many times its passes. By default the numbers are those for a model that
                is written out already.
            most_memory: The most memory of a graph for a single shot, `_GRAPH_MEMORY` by default.
            flat: flat() compiles the written-out model. `decode_shots_with_lines` then asks that decoder, which
                names the lines in every case. A pickle does not keep it.

        Raises:
            NotFolded: The model does not repeat as it must, or a kernel that this needs is missing.
        """
        if not hasattr(sdim_native(), self._kernel):
            raise NotFolded("sdim's native module is needed")
        fits = length is not None and index(length) == 0
        passes, short, length = (index(x) for x in (passes, short, length or 0))
        if not 1 <= short < passes:
            raise NotFolded("the model has too few passes")
        self._pair = compile_passes(short), compile_passes(short + 1)
        self._flat = flat
        compiled = self._pair[0]
        self._edges = self._edges_of(compiled)
        self._stretched = find_periods(self._edges, self._edges_of(self._pair[1]))
        # Of all stretches together. Only with one of them the edges of a pass lie side by side.
        self.period = self._stretched[0][1]._replace(edges=sum(period.edges for _, period in self._stretched))
        if self.period.edges == 0:
            raise NotFolded("one more pass adds no edges")
        self.passes, self.short = passes, short
        self._always, self._as_whole = always, as_whole
        self._fewest, self._most_memory = fewest, most_memory
        self.dimension, self.num_observables = compiled.dimension, compiled.num_observables
        self.num_detectors = compiled.num_detectors + (passes - short) * self.period.detectors
        self._settle(compiled)
        ptr, det = self._edges.ptr, self._edges.det
        pairs = ptr[:-1][np.diff(ptr) == 2]
        self._reach = int(np.abs(det[pairs] - det[pairs + 1]).max(initial=0))
        if fits:
            length = self._fitting()
        length = min(max(short, length or short), passes)
        self._whole = None                      # the decoder of the whole graph, when a shot needs it
        self._whole_fails = False               # whether there was no memory for it where it only saves time
        self._seen = self._shots = 0            # events and shots so far, counted where the whole graph can save time
        self._levels = [self._level(compiled if length == short else self._compiled(length), length)]
        repeated = (self._levels[0].hi - self._levels[0].lo - self._reach) // self.period.detectors
        self.margin = min(max(repeated // 5, 0), 2) if margin is None else margin
        if length < passes and repeated < self.margin + 3:
            raise NotFolded("the passes of the short model do not repeat for long enough")
        self._ready()
        # Of the last call: clusters taken back, windows, events decoded again, and shots begun again.
        self.last_counts = (0, 0, 0, 0)

    @classmethod
    def fitted(cls, compile_passes, passes: int, short: int = 12, always: bool = False, as_whole: bool = False,
               fewest: tuple | None = None, most_memory: float | None = None, flat=None):
        """
        The decoder with a graph as long as the noise needs. One detector in a hundred that fires asks
        for ten passes, and no graph has fewer than `_shortest` (native/folded-decoder-graph.md has the runs). It
        depends on the model only, so equal rows get equal predictions in every batch.

        Raises:
            NotFolded: As the constructor, and when the whole graph is so small that it decodes as fast. For
                matching that is while it fits in 1 GiB, at q > 2 with `always` too.
            TooLong: Matching at q > 2 with `always`, when neither graph will do.
        """
        return cls(compile_passes, passes, short, 0, always=always, as_whole=as_whole, fewest=fewest,
                   most_memory=most_memory, flat=flat)

    def _fitting(self) -> int:
        compiled = self._pair[0]
        dem = compiled.__dict__.get("_lines_model")
        if dem is None:
            raise NotFolded("the decoder does not hold its model")
        first, _ = self._repeated(compiled, self.short)
        share = fired_share(dem, first, self.period.detectors)
        # Rounded first, so that the last digits of a platform's logarithm do not choose the length.
        length = int(min(max(self._room(), np.ceil(round(self._passes_per_share * share, 6))), _LONGEST))
        self._check_size()
        dense = share > _DENSE_SHARE
        few, lengths = (self._fewest_edges(dense), 3) if self._fewest is None else self._fewest
        if not self._always and (lengths * length > self.passes or self.passes * self.period.edges < few):
            raise NotFolded("the whole graph is small enough to decode as fast")
        return length

    def _fewest_edges(self, dense: bool) -> int:
        return _FEWEST_EDGES * (10 if dense else 1)

    def _check_size(self) -> None:
        """Raises where the short graph is not for this model, `always` or not."""

    def _room(self) -> int:
        """The fewest passes, however little noise there is."""
        return max(self._shortest, -(-_SMALLEST_GRAPH // self.period.edges))

    def _repeated(self, compiled, passes: int) -> tuple[int, int]:
        """The detectors of `compiled`, a model with so many passes, that stand for those of every pass."""
        edges = self._edges_of(compiled)
        if len(self._stretched) == 1:
            return repeated_detectors(edges, self.period, *self._lists(compiled))
        sizes = [len(part) + (passes - self.short) * period.edges for part, period in self._stretched]
        return repeated_in_all(list(zip(_cut(edges, np.cumsum(sizes)[:-1]), (period for _, period in self._stretched))))

    def _with(self, passes: int) -> Edges:
        """The edges of the model with so many passes."""
        # With one stretch `_edges` counts, whose weights `_round` may have changed.
        parts = [(self._edges, self.period)] if len(self._stretched) == 1 else self._stretched
        return with_more_in_all(parts, passes - self.short)

    def _level(self, compiled, passes: int) -> _Level:
        lo, hi = 0, compiled.num_detectors
        if passes < self.passes:
            lo, hi = self._repeated(compiled, passes)
            if hi - lo < 2 * self.period.detectors:
                raise NotFolded("the detectors of the short model do not repeat")
        return _Level(compiled, passes, lo, hi)

    def _longer(self, levels: list) -> bool:
        """
        Adds a graph with twice the passes of the longest one, or the whole graph, unless another thread
        added one to `levels` already. False when there is none.
        """
        # Two threads may both make it, and the results are equal. No lock is held, as a process that is
        # forked meanwhile would wait for it for ever.
        if self._levels is levels:
            if levels[-1].passes == self.passes:
                return False
            passes = min(2 * levels[-1].passes, self.passes)
            self._afford(passes)
            longer = [*levels, self._level(self._compiled(passes), passes)]
            if self._levels is levels:
                self._levels = longer
        return True

    def _size(self, passes: int) -> tuple[int, float]:
        """The memory of a graph with so many passes, and the most that is allowed."""
        return passes * self.period.edges * _BYTES_PER_EDGE, _GRAPH_MEMORY if self._most_memory is None else self._most_memory

    def _afford(self, passes: int) -> None:
        """Raises where a graph with so many passes would take more memory than `_GRAPH_MEMORY`."""
        size, most = self._size(passes)
        if size > most:
            raise TooLong(f"a shot has a cluster that needs the graph of {passes} rounds, which would take about "
                          f"{size / 2 ** 30:.1f} GiB. The limit is {most / 2 ** 30:.1f} GiB.")

    def _find_unread(self, *graph) -> None:
        """
        Sets `_unread`: the parts of the whole graph that no observable can see, as native/src/folded_unread.hpp finds them on
        the first graph. None where there are none, and where a shot could need its events there for more than a prediction: a
        cluster too long for the memory is an error, wherever it is.
        """
        level = self._levels[0]
        size, most = self._size(self.passes)
        make = getattr(sdim_native(), self._marks, None)
        self._unread = None
        if make is not None and size <= most and self.num_observables:
            self._unread = make(*graph, np.array([level.lo, level.hi, self.period.detectors, self.passes - level.passes],
                                                 dtype=np.int64))

    def _left_out(self, every: bool) -> tuple:
        """The last argument of a kernel's call, none for one that gives back `every` cluster."""
        return () if every or self._unread is None else (self._unread,)

    def _decode_whole(self, rows, ptr, det, val) -> np.ndarray:
        return self._whole_graph().decode_shots_sparse(*union_find._take_shots(rows, ptr, det, val))

    def _has_whole(self) -> bool:
        """Makes the whole graph where it only saves time. Without the memory for it the decoder goes on without it."""
        if self._whole_fails:
            return False
        try:
            self._whole_graph()
        except MemoryError:
            self._whole_fails = True
            return False
        return True

    def _whole_graph(self):
        if self._whole is None:
            last = self._levels[-1]
            if last.passes < self.passes:
                self._afford(self.passes)
            self._whole = last.compiled if last.passes == self.passes else self._compiled(self.passes)
        return self._whole

    def _fired(self, detections) -> tuple:
        detections = np.asarray(detections)
        if detections.ndim != 2 or detections.shape[1] != self.num_detectors:
            raise ValueError(f"detections must have shape (shots, {self.num_detectors}), not {detections.shape}")
        # As the whole model's decoder reads them: other values than integers are cut to int64.
        detections = _reduce_uint64(detections, self.dimension)
        if detections.dtype.kind not in "biu" or not detections.dtype.isnative:
            detections = detections.astype(np.int64)
        return sdim_native().fired_detectors(_aligned_contiguous(detections), self.dimension)

    def decode_shots(self, detections: np.ndarray) -> np.ndarray:
        """`decode_shots` of the whole model's decoder, as the class says."""
        return self._decode_shots_threads(detections, 1)

    def decode_shots_sparse(self, shot_ptr, detectors, values) -> np.ndarray:
        """`decode_shots_sparse` of the whole model's decoder, as the class says."""
        return self._decode_shots_sparse_threads(shot_ptr, detectors, values, 1)

    def _decode_shots_threads(self, detections, threads: int) -> np.ndarray:
        return self._run(self._fired(detections), _threads.check_threads(threads))

    def _decode_shots_sparse_threads(self, shot_ptr, detectors, values, threads: int) -> np.ndarray:
        rows = checked_sparse_rows(shot_ptr, detectors, values, self.num_detectors, self.dimension)
        return self._run(rows, _threads.check_threads(threads))

    def _run(self, rows: tuple, threads: int) -> np.ndarray:
        """The predictions of the shots of `rows`, in parts of about as many events on several threads."""
        ptr, det, val = rows
        if self._whole_pays(int(ptr[-1])) and self._has_whole():
            return self._whole_graph()._decode_shots_sparse_threads(ptr, det, val, threads)
        ptr, det, val = self._events(ptr, det, val)
        shots = ptr.size - 1
        threads = min(threads, shots, 1 + int(ptr[-1]) // _EVENTS_PER_THREAD)
        if threads <= 1 or not self._releases:
            out, counts = self._decode(ptr, det, val)
        else:
            cuts = np.searchsorted(ptr, np.linspace(0, ptr[-1], 4 * threads + 1)[1:-1])
            cuts = np.unique(np.concatenate([[0], cuts, [shots]]))

            def part(first: int, past: int) -> tuple:
                low, high = ptr[first], ptr[past]
                return self._decode(ptr[first:past + 1] - low, det[low:high], val[low:high])

            found = _threads._run(part, list(zip(cuts[:-1].tolist(), cuts[1:].tolist())), threads)
            out = np.concatenate([o for o, _ in found])
            counts = sum(c for _, c in found)
        self.last_counts = tuple(counts.tolist())
        return out

    def _events(self, ptr, det, val) -> tuple:
        """The rows of a caller for `_decode`. Most kernels take any values and reduce them."""
        return ptr, det, val

    def _whole_pays(self, events: int, to_come: float = 0) -> bool:
        """
        Whether a call with so many events is for the whole graph, where that gives the same predictions sooner. `to_come` are the
        events that are expected after it.
        """
        return False

    def _wants_whole(self, to_come: int = 0) -> bool:
        """
        Whether the next shots are for the whole graph, and there is memory for it as far as is known. `to_come` is how many shots
        are left. They are expected to have as many events as those before, and if that is enough for the whole graph there is no
        reason to wait.
        """
        done = self._shots
        return not self._whole_fails and self._whole_pays(0, self._seen / done * max(0, to_come) if done else 0)

    def _decode_piece(self, ptr, det, val) -> np.ndarray:
        """The predictions of rows of sdim's own sampler, on the calling thread and on the short graph."""
        out = self._decode(ptr, det, val)[0]
        self._whole_pays(int(ptr[-1]))          # counts the events, after `_decode` counted the shots
        return out

    def _parts(self, ptr, det, val, every: bool) -> tuple:
        """
        (out, whole, far, parts, counts): the predictions of what the kernel decodes, the shots that it
        refuses and whether that is for their distances, and (compiled, heavy, shots, offsets, ptr,
        detectors of the level, values) of the clusters that are left. With `every`, all of them are.
        """
        shots = ptr.size - 1
        out = np.zeros((shots, self.num_observables), dtype=np.int64)
        whole, far = np.zeros(0, dtype=np.int64), np.zeros(shots, dtype=bool)
        parts, counts = [], np.zeros(4, dtype=np.int64)
        rows = np.arange(shots, dtype=np.int64)
        while rows.size:
            levels = self._levels
            part = (ptr, det, val) if rows.size == shots else union_find._take_shots(rows, ptr, det, val)
            found = np.zeros((rows.size, out.shape[1]), dtype=np.int64)
            status = np.zeros(rows.size, dtype=np.int64)
            try:
                shot, at, offset, *left, moved = self._call(levels, part, every, found, status)
            except NotFolded:                  # a longer graph that the kernel does not take
                whole = np.concatenate([whole, rows])
                break
            counts[:len(moved)] += moved
            for k in np.unique(at).tolist():
                these = np.flatnonzero(at == k)
                parts.append((levels[k % len(levels)].compiled, k >= len(levels), rows[shot[these]], offset[these],
                              *union_find._take_shots(these, *left)))
            # 0 is decoded, 1 asks for a longer graph, and no graph helps with the others. 3 is a distance
            # past the kernel's integers (`MatchSlider::Status`).
            out[rows[status == 0]] = found[status == 0]
            whole = np.concatenate([whole, rows[status > 1]])
            far[rows[status == 3]] = True
            rows = rows[status == 1]
            if rows.size and (self._leaps(levels) or not self._longer(levels)):
                whole = np.concatenate([whole, rows])
                break
        return out, whole, far[whole], parts, counts

    def _leaps(self, levels: list) -> bool:
        """Whether shots that need a longer graph than `levels` go to the whole one, where that gives the same predictions."""
        return False

    def _layout(self) -> np.ndarray:
        return np.array([self.passes, self.period.detectors, self.num_detectors, self._reach, self.margin, _KEEP],
                        dtype=np.int64)

    # -- the lines behind a correction ---------------------------------------------------------

    def _find_lines(self) -> None:
        """
        Sets `_lines`: the lines of the short model's edges with their scales, and the number of lines
        that a pass adds. None when the decoder does not know them, and False when the lines of one
        more pass are not those of a pass moved.
        """
        pair = self._pair                       # another thread may set it to None
        if pair is None:
            return
        for compiled in pair:
            compiled._find_edge_lines()
        (line, scale), (more, more_scale) = ((c.edge_line, c.edge_line_scale) for c in pair)
        if line is None or more is None:
            self._lines = None
        elif len(self._stretched) > 1:
            self._lines = False
        else:
            line, more = np.asarray(line, dtype=np.int64), np.asarray(more, dtype=np.int64)
            first, m, _ = self.period
            known = line[first:] >= 0
            step = int((more[first + m:] - line[first:])[known][0]) if known.any() else 0
            lines = line, np.asarray(scale, dtype=np.int64), step
            moved, scales = self._lines_of(np.arange(more.size, dtype=np.int64), self.short + 1, lines)
            same = same_array(moved, more) and same_array(scales, more_scale)
            if not same and self._as_whole and known.any():
                # A prefix can repeat the edges of a pass in a different source order.
                # The suffix shows how far one pass moves its lines. Insert a period
                # after the last exception and verify the whole longer column again.
                step = int((more[first + m:] - line[first:])[known][-1])
                shifted = np.where(line >= 0, line + step, -1)
                exceptions = np.flatnonzero((shifted != more[m:]) | (lines[1] != more_scale[m:]))
                start = max(first, int(exceptions[-1]) + 1) if exceptions.size else first
                if start + m <= line.size:
                    lines = line, lines[1], step, start
                    moved, scales = self._lines_of(np.arange(more.size, dtype=np.int64), self.short + 1, lines)
                    same = same_array(moved, more) and same_array(scales, more_scale)
            self._lines = lines if same else False
        self._pair = None

    def _lines_of(self, edge: np.ndarray, passes: int, lines: tuple | None = None) -> tuple:
        """(line, scale) of edges of the model with so many passes, laid out as in `with_more_passes`."""
        names = lines or self._lines
        line, scale, step = names[:3]
        if step is None:
            return line[edge], scale[edge]
        first, m, _ = self.period
        if len(names) == 4:
            first = names[3]
        more = np.clip((edge - first) // m, 0, passes - self.short)
        here = edge - more * m
        return np.where(line[here] >= 0, line[here] + more * step, -1), scale[here]

    def _named(self, shots: int, record: list) -> tuple:
        """(shot_ptr, line, power) from rows (shot, edge of the whole graph, power)."""
        shot, edge, power = (np.concatenate(column) for column in zip(*record))
        order = np.lexsort((edge, shot))
        shot, edge, power = shot[order], edge[order], power[order]
        ptr = np.zeros(shots + 1, dtype=np.int64)
        np.cumsum(np.bincount(shot, minlength=shots), out=ptr[1:])
        line, scale = self._lines_of(edge, self.passes)
        return ptr, line, power % self.dimension * scale % self.dimension

    def decode_shots_with_lines(self, detections: np.ndarray) -> tuple:
        """
        (predictions, shot_ptr, line, power) as `decode_shots_with_lines` of the whole model's decoder
        gives them, with the entries of a shot in the order of the edges.

        Raises:
            ValueError: The decoder does not know its lines, or those of a pass do not repeat.
        """
        if self._flat is not None:
            return self._flat().decode_shots_with_lines(detections)
        self._find_lines()
        if self._lines is None:
            raise ValueError("this decoder does not know the lines behind its edges: compile it with "
                             "compile_decoder_for_dem")
        if self._lines is False:
            raise ValueError("the lines of the model do not repeat with its passes")
        ptr, det, val = self._fired(detections)
        nothing = np.zeros(0, dtype=np.int64)
        record = [(nothing, nothing, nothing)]
        return self._decode(ptr, det, val, record)[0], *self._named(ptr.size - 1, record)

    def __getstate__(self) -> dict:
        self._find_lines()
        state = dict(self.__dict__)
        for name in ("_whole", "_names", "_tables", "_twins", "_tie_ways", "_short_calls", "_unread"):
            state.pop(name, None)
        state["_flat"] = None
        state["_levels"] = self._levels[:1]
        return state

    def __setstate__(self, state: dict) -> None:
        self.__dict__.update(state)
        self._whole = None
        self._ready()


class FoldedUnionFind(_Folded):
    """
    The union-find decoder of a model with many equal passes, with the predictions of the decoder
    of the whole graph.
    """

    _kernel = "decode_growth_folded"
    _marks = "growth_folded_unread"
    _shortest = 64
    _releases = True

    _edges_of = staticmethod(union_find_edges)

    @staticmethod
    def _lists(compiled) -> tuple:
        return compiled._det_ptr, compiled._det_edge

    def _settle(self, compiled) -> None:
        if compiled._native_growth() is None:
            raise NotFolded("an edge has more than two detectors, and only the whole graph's decoder takes it: write "
                            "the circuit out, or leave such lines out of the model")
        self.max_cluster_cells = compiled.max_cluster_cells

    def _ready(self) -> None:
        self._find_unread(self._levels[0].compiled._native_growth())

    def _compiled(self, passes: int) -> CompiledUnionFind:
        edges = self._with(passes)
        det_ptr = np.zeros(edges.num_detectors + 1, dtype=np.int64)
        np.cumsum(np.bincount(edges.det, minlength=edges.num_detectors), out=det_ptr[1:])
        owner = np.repeat(np.arange(len(edges), dtype=np.int64), np.diff(edges.ptr))
        det_edge = owner[np.argsort(edges.det, kind="stable")]
        ints = np.concatenate([edges.ptr, edges.det, edges.coef, edges.obs.reshape(-1), det_ptr, det_edge])
        return CompiledUnionFind._from_arrays(
            (ints, edges.value, len(edges), edges.det.size, 0, 0), dimension=self.dimension,
            num_detectors=edges.num_detectors, num_observables=self.num_observables,
            max_cluster_cells=self.max_cluster_cells)

    def _call(self, levels, part, every, found, status) -> tuple:
        shot, at, offset, ptr, det, val, *moved = sdim_native().decode_growth_folded(
            [level.compiled._native_growth() for level in levels],
            np.array([level[1:] for level in levels], dtype=np.int64), self._layout(), *part, self.max_cluster_cells,
            union_find.DENSE_FALLBACK_MAX_CELLS, union_find.ENUM_CAP, every, found, status, *self._left_out(every))
        return shot, at, offset, ptr, det, val, moved

    def _decode(self, ptr, det, val, record: list | None = None) -> tuple:
        out, whole, _, parts, counts = self._parts(ptr, det, val, record is not None)
        for compiled, _, shot, offset, *rows in parts:
            peeled = None if record is None else []
            np.add.at(out, shot, _solve(compiled, rows, peeled))
            if record is not None:
                for part, edge, power in peeled:
                    record.append((shot[part], edge + offset[part] * self.period.edges, power))
        if whole.size:                         # a cluster that only the kernels of the whole graph may refuse
            if record is None:
                out[whole] = self._decode_whole(whole, ptr, det, val)
            else:
                self._decode_whole(whole[:0], ptr, det, val)
                peeled = []
                out[whole] = _solve(self._whole, union_find._take_shots(whole, ptr, det, val), peeled)
                record += [(whole[part], edge, power) for part, edge, power in peeled]
        return out % self.dimension, counts


def _solve(compiled: CompiledUnionFind, rows, record: list | None) -> np.ndarray:
    """`_decode_sparse`, with rows (shot, edge, power) of the corrections added to `record`."""
    if record is None:
        return compiled._decode_sparse(*rows)
    room = 2 * rows[1].size + 16
    while True:
        found, count = np.zeros((room, 3), dtype=np.int64), np.zeros(1, dtype=np.int64)
        out = compiled._decode_sparse(*rows, (found, count))
        if count[0] <= room:
            record.append(tuple(found[:count[0]].T))
            return out
        room = int(count[0])


class FoldedMatching(_Folded):
    """
    The matching decoder of a model with many equal passes.

    At q = 2 a prediction is that of a correction of least weight, and it is the one of the whole
    graph's decoder wherever all corrections of least weight move the same observables. Where they do
    not, PyMatching chooses on the short graph, for the events that the tie is about. At q > 2 every
    matching pass cuts the residuals into parts whose matchings of least weight are one of the whole
    shot together, and PyMatching matches and lifts each part on the short graph. The same row
    always gets the same prediction, whatever rows come with it.
    """

    _kernel = "decode_match_folded"
    _marks = "match_folded_unread"
    _keeps_lifts = False
    _shortest = 80
    _goes_over = True

    _edges_of = staticmethod(matching_edges)

    @staticmethod
    def _lists(compiled) -> tuple:
        return compiled._adj_start, compiled._adj_edge

    @property
    def _releases(self) -> bool:
        return not self._lifts

    def _settle(self, compiled) -> None:
        self._settings = {"matching_passes": compiled.matching_passes, "fast": compiled.fast}
        self._seen = self._shots = self._ties = 0       # events, shots, and shots that needed the whole graph
        self._rounded = False
        if (self._edges.value <= 0).any():
            compiled._find_edge_lines()
            edge = int(np.argmax(self._edges.value <= 0))
            line = -1 if compiled.edge_line is None else int(compiled.edge_line[edge])
            name = f"edge {edge}" if line < 0 else f"line {line}"
            raise NotFolded(f"{name} of the model with {self.short} rounds is as likely to fire as not, or more, and "
                            "matching on a short graph has no weight for it. The union_find decoder takes this model.")
        if not (compiled.edge_v >= 0).any():
            raise NotFolded("no line joins two detectors, so there is nothing to match")
        self._lifts = not compiled._batch or compiled.num_observables > 64
        if self._lifts:                         # a longer graph saves less, as PyMatching is called for each cluster
            if self._as_whole and not self._keeps_lifts:
                raise NotFolded("PyMatching's choice in a tie at q > 2 depends on the graph")
            self._passes_per_share = _PASSES_PER_SHARE * 0.4

    def _events(self, ptr, det, val) -> tuple:
        # `decode_match_folded` reads no values and takes every detector in the list for an event.
        if not val.size or self.dimension == 2 and np.bitwise_and.reduce(val) & 1:          # all of them are odd
            return ptr, det, val
        fired = val % self.dimension != 0
        return np.concatenate([[0], np.cumsum(fired, dtype=np.int64)])[ptr], det[fired], val[fired]

    def _whole_pays(self, events: int, to_come: float = 0) -> bool:
        if not self._as_whole:
            return False
        if self._unread is not None:            # their share is taken from the detectors
            events -= max(0, events * self._unread.marked // self.num_detectors - _LEFT_OUT_PER_CALL)
        self._seen += events
        edges = self.passes * self.period.edges
        return (self._seen + to_come > _EVENTS_PER_EDGE * edges and edges * _BYTES_PER_EDGE < _FLAT_MEMORY
                or self._whole is not None and 2 * self._ties > self._shots)

    def _leaps(self, levels: list) -> bool:
        # Without a boundary a dense shot can be one part from end to end, and every longer graph solves it again.
        return (self._as_whole and len(levels) > _DOUBLINGS and levels[-1].passes < self.passes
                and self.passes * self.period.edges * _BYTES_PER_EDGE < _FLAT_MEMORY and self._has_whole())

    def _room(self) -> int:
        """Where parts are lifted alone, twelve passes for each edge between a detector and the boundary."""
        return max(20, 12 * (self._hops() or 1)) if self._lifts else super()._room()

    def _fewest_edges(self, dense: bool) -> int:
        return _FLAT_MEMORY // _BYTES_PER_EDGE

    def _hops(self) -> int | None:
        """The most edges between a detector and the boundary, or None when one cannot reach it."""
        u, v = self._pair[0].edge_u, self._pair[0].edge_v
        inner = v >= 0
        near = np.zeros(self._edges.num_detectors, dtype=bool)
        near[u[~inner]] = True
        u, v, hops = u[inner], v[inner], 1
        while True:
            more = near.copy()
            more[u[near[v]]] = True
            more[v[near[u]]] = True
            if same_array(more, near):
                return hops if near[u].all() and near[v].all() else None
            near, hops = more, hops + 1

    def _check_size(self) -> None:
        if not self._lifts:
            return
        size = self.passes * self.period.edges * _BYTES_PER_EDGE
        if size < _FLAT_MEMORY:
            raise NotFolded("at q > 2 matching is faster on the whole graph, which fits in memory")
        hops = self._hops()
        if hops is not None and hops <= _MOST_HOPS:
            return
        if not self._always:
            raise NotFolded("at q > 2 matching on a short graph is too slow for this model")
        why = "has detectors without a path to the boundary" if hops is None else (
            f"has detectors {hops} edges from the boundary, and {_MOST_HOPS} are the most that it takes here")
        raise TooLong(f"matching at q > 2 is not for this model: it {why}, and the graph of all {self.passes} "
                      f"rounds would take about {size / 2 ** 30:.1f} GiB. Use the union_find decoder, or write "
                      "the circuit out if you have that memory.")

    def _ready(self) -> None:
        self._tables = {}                       # sdim's tables, by the number of graphs
        self._tie_ways = {}                     # what the search around a tie needs, by graph
        self._exact = self.__dict__.get("_exact", self._edges)
        self._twins = {}                        # this decoder with rounded weights, by the largest one
        try:
            self._folded(self._levels)
        except NotFolded:
            if self._rounded or self._as_whole:
                raise
            self._round(_ROUNDED[0])
        # 64 edges of the largest weight are just below it, and a graph of all passes takes as many.
        self._heaviest = _CLOCK
        self._find_unread()

    def _find_unread(self) -> None:
        """
        As in the class above, for a decoder with the predictions of the whole graph. Otherwise a part that no observable can see
        may send the whole shot to another graph, where a tie elsewhere can end differently. With `as_whole` only the weights
        depend on the graph: a shot with a region that grows too far has them rounded. So each marked detector has to be near
        enough to the boundary, which ends the growth. A coefficient without an inverse, which no prime q has, is an error when a
        correction needs it, so then every detector stays too.
        """
        compiled = self._levels[0].compiled
        self._unread = None
        if self._as_whole and compiled._inv_u.all() and compiled._inv_v[compiled.edge_v >= 0].all():
            super()._find_unread(*(np.ascontiguousarray(a, dtype=np.int64) for a in (
                compiled._adj_start, compiled._adj_other, compiled._adj_edge, compiled.edge_obs)))
        if self._unread is not None:
            heaviest = int(np.abs(integer_weights(compiled.edge_weight)[0]).max())
            if 2 * self._unread.farthest * heaviest > _clock.LIMIT:
                self._unread = None

    def _round(self, largest: int) -> None:
        """
        Rounds the weights to so many steps, and to one at least. PyMatching keeps the time of its growth in 32
        bits, and does not return beyond them. All events grow at once, and one that has no partner yet stops at
        the boundary, so the time is at most the longest way there, and at most the weight of a part. It
        scales the largest weight to 2 ** 24 - 1, so that 64 such edges are the most, but takes whole numbers as
        they are: with 2 ** 18 the limit is 4,096 edges.
        """
        ptr, det, coef, obs, value, detectors = tuple(self._exact)
        size = np.abs(value)
        rounded = np.copysign(np.maximum(np.round(size * (largest / size.max())), size > 0), value)
        self._edges = Edges(ptr, det, coef, obs, rounded, detectors)
        self._rounded = largest
        first = self._levels[0].passes
        self._levels = [self._level(self._compiled(first), first)]
        self._whole = None
        self._folded(self._levels)

    def _twin(self, largest: int) -> FoldedMatching:
        """This decoder with weights up to `largest`. Two threads may both make it, and the results are equal."""
        found = self._twins.get(largest)
        if found is None:
            twin = object.__new__(type(self))
            twin.__dict__.update(self.__dict__)
            twin._pair, twin._as_whole = None, False
            twin._tables = {}
            twin._round(largest)
            twin._heaviest = _CLOCK - 8 * largest
            found = self._twins.setdefault(largest, twin)
        return found

    def _coarser(self) -> tuple:
        """The largest weights that are left to try, after those of this decoder."""
        return tuple(x for x in _ROUNDED if not self._rounded or x < self._rounded)

    def _folded(self, levels: list):
        found = self._tables.get(len(levels))
        if found is None:
            tables = [_match_tables(level.compiled, not self._lifts) for level in levels]
            found = self._tables.setdefault(len(levels), sdim_native().folded_match(
                tables, np.array([level[1:] for level in levels], dtype=np.int64), self._layout()[:5]))
        return found

    def decode_shots_with_lines(self, detections: np.ndarray) -> tuple:
        """Preserve both the order of peeled edges and the full decoder's bounded blocks."""
        if not self._as_whole:
            return super().decode_shots_with_lines(detections)
        # Use the same graph before and after a pickle. Its matcher peels in the order
        # of the full search. Sorting the edges of each shot can change that order.
        self._find_lines()
        if self._flat is not None and (self._lines is None or self._lines is False):
            if self._keeps_lifts:
                self._levels = self._levels[:1]
            compiled = self._flat()
            compiled._find_edge_lines()
            if compiled.edge_line is not None:
                self._lines = (np.asarray(compiled.edge_line, dtype=np.int64),
                               np.asarray(compiled.edge_line_scale, dtype=np.int64), None)
                self._whole = compiled
                if self._keeps_lifts:     # another caller may have built a larger window in the meantime
                    self._levels = self._levels[:1]
            return compiled.decode_shots_with_lines(detections)
        if not self.num_observables and self._lines is not None:
            # The full decoder peels no edges in this case, even for nonempty rows.
            # The line offsets can be irregular without affecting the empty records.
            matching._check_shape(detections, self.num_detectors)
            shots = detections.shape[0]
            return (np.empty((shots, 0), dtype=np.int64), np.zeros(shots + 1, dtype=np.int64),
                    np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64))
        if self._lines is None or self._lines is False:
            return super().decode_shots_with_lines(detections)
        whole = self._whole_graph()
        if whole.edge_line is None:
            line, scale = self._lines_of(np.arange(len(whole.edge_u), dtype=np.int64), self.passes)
            whole.edge_line_scale = scale
            whole.edge_line = line
        return whole.decode_shots_with_lines(detections)

    def __getstate__(self) -> dict:
        state = super().__getstate__()
        if self._as_whole and self.num_observables and self._flat is not None and state["_lines"] is False:
            # Several stretches can have different line offsets. The function that builds
            # the whole graph cannot be pickled. Keep only the two columns needed to name
            # its edges if a single repeated offset cannot describe them.
            compiled = self._flat()
            compiled._find_edge_lines()
            if compiled.edge_line is not None:
                state["_lines"] = (np.asarray(compiled.edge_line, dtype=np.int64),
                                   np.asarray(compiled.edge_line_scale, dtype=np.int64), None)
        return state

    def _compiled(self, passes: int) -> CompiledMatchingDecoder:
        edges = self._with(passes)
        first, second = edges.ptr[:-1], edges.ptr[1:] - 1
        inner = second > first
        return CompiledMatchingDecoder(
            dimension=self.dimension, num_detectors=edges.num_detectors, num_observables=self.num_observables,
            edge_u=edges.det[first], edge_cu=edges.coef[first], edge_v=np.where(inner, edges.det[second], -1),
            edge_cv=np.where(inner, edges.coef[second], 0), edge_obs=edges.obs, edge_weight=edges.value,
            **self._settings)

    def _most_alike(self) -> int:
        """The weight from which on the guard of the whole graph may round, so that `as_whole` needs that graph."""
        least = max(0, _clock.least_past(self.num_detectors))
        if least >= _LEAST_PAST:
            return least
        return np.iinfo(np.int64).max if self._is_near() else least

    def _is_near(self) -> bool:
        near = self.__dict__.get("_near")
        if near is None:
            near = self._near = self._stays_near()
        return near and "_farthest" in self.__dict__        # not in a pickle of an older version

    def _stays_near(self) -> bool:
        """
        Whether every detector of the whole graph is so near to the boundary that no shot can pass PyMatching's
        limit there. Then the whole graph has no guard (`_clock.guard`) and never rounds.
        """
        if self._levels[0].passes == self.passes:
            return False                        # its own guard decides
        most = self._to_boundary(self._levels[0])[1]
        if most > _clock.LIMIT:
            return False
        self._farthest = int(most)
        return True

    def _ways(self, k: int) -> tuple:
        """The edges of graph k by detector with their lengths, and `_to_boundary` in whole numbers, for `tie_events`."""
        found = self._tie_ways.get(k)
        if found is None:
            level = self._levels[k]
            compiled = level.compiled
            near = self._to_boundary(level)[0]
            near = np.where(np.isfinite(near), near, -1).astype(np.int64)
            length = np.abs(integer_weights(compiled.edge_weight)[0])[compiled._adj_edge]
            found = self._tie_ways.setdefault(k, (compiled._adj_start, compiled._adj_other, length, near, self._farthest))
        return found

    def _to_boundary(self, level: _Level, *, few_steps: bool = False) -> tuple:
        """
        ((3, detectors) distances, most): bounds of how far the detectors of `level` are from the boundary in the whole
        graph, where `level` stands for its beginning, for passes between and for its end, and the largest that a detector
        of the whole graph has. They are in PyMatching's integer weights, and infinite without a path.

        Take a pass in the middle of the short graph. A path to the boundary that stays inside [lo, hi) is there
        for this pass at every place that the graph is moved to. The detectors before it need a path that stays
        before `hi`, at the first place, and those behind it one that stays behind `lo`, at the last.
        """
        compiled, _, lo, hi = level
        n, s = compiled.num_detectors, self.period.detectors
        u, v = compiled.edge_u, np.where(compiled.edge_v < 0, n, compiled.edge_v)
        # An explicit zero is no edge for scipy, so every length is one unit longer.
        size = np.abs(integer_weights(compiled.edge_weight)[0]) + 1.0
        used = np.zeros(n + 1, dtype=bool)
        used[u] = used[v] = True
        middle = lo + (hi - lo) // s // 2 * s
        found, most = np.full((3, n), np.inf), 0.0
        for k, (first, end, a, b) in enumerate(((0, hi, 0, middle), (lo, hi, middle, middle + s), (lo, n, middle, n))):
            keep = (u >= first) & (u < end) & ((v == n) | (v >= first) & (v < end))
            if few_steps:
                # Lifting needs only an upper bound. At first use a few relaxations cost less than
                # loading scipy. A detector with no path in that many steps keeps an infinite bound.
                x, y, w = u[keep], v[keep], size[keep]
                near = np.full(n + 1, np.inf)
                near[n] = 0
                for _ in range(_MOST_HOPS):
                    np.minimum.at(near, x, near[y] + w)
                    np.minimum.at(near, y, near[x] + w)
                    if np.isfinite(near[a:b][used[a:b]]).all():
                        break
                found[k] = near[:n]
            else:
                from scipy.sparse import csr_matrix
                from scipy.sparse.csgraph import dijkstra
                graph = csr_matrix((size[keep], (u[keep], v[keep])), shape=(n + 1, n + 1))
                found[k] = dijkstra(graph, directed=False, indices=n)[:n]
            most = max(most, float(found[k, a:b][used[a:b]].max(initial=0.0)))
        return found, most

    def _call(self, levels, part, every, found, status) -> tuple:
        ptr, det, val = part
        masks = found[:, :0] if self._lifts else found
        leaves = 0 if every else self._most_alike() if self._as_whole else np.iinfo(np.int64).max
        shot, at, offset, weight, mask, left_ptr, left_det, *moved = sdim_native().decode_match_folded(
            self._folded(levels), ptr, det, leaves, np.ascontiguousarray(masks), status, *self._left_out(every))
        for row in np.flatnonzero(status == 5):
            # An event without a boundary found no partner on the whole graph. If there is none, the whole graph's
            # decoder predicts no shift. Otherwise it is too far away.
            name = self._components(levels[-1].compiled)[det[ptr[row]:ptr[row + 1]]]
            _, count = np.unique(name[name >= 0], return_counts=True)
            status[row] = 2 if (count % 2).any() else 3
        if not (self._lifts or every or self._as_whole):
            # A tie that is too heavy for PyMatching keeps the matching that sdim's kernel found.
            heavy = weight >= self._heaviest
            if heavy.any():
                bits = mask.astype(np.uint64)[heavy, None] >> np.arange(found.shape[1], dtype=np.uint64) & np.uint64(1)
                np.bitwise_xor.at(found, shot[heavy], bits.astype(np.int64))
                rest = np.flatnonzero(~heavy)
                left_ptr, left_det, _ = union_find._take_shots(rest, left_ptr, left_det, left_det)
                shot, at, offset, weight = shot[rest], at[rest], offset[rest], weight[rest]
        # The values of the clusters that are left, whose events are named by shot and detector.
        size = np.diff(left_ptr)
        shift = offset * self.period.detectors
        key = np.repeat(np.arange(ptr.size - 1, dtype=np.int64), np.diff(ptr)) * self.num_detectors + det
        want = np.repeat(shot * self.num_detectors + shift, size) + left_det
        # The weight is a bound of PyMatching's time. The parts above the limit are the levels after `levels`.
        at = at + len(levels) * (weight >= self._heaviest)
        return shot, at, offset, left_ptr, left_det, val[np.searchsorted(key, want)], moved

    def _decode(self, ptr, det, val, record: list | None = None) -> tuple:
        if self._lifts or record is not None:
            return self._decode_lifted(ptr, det, val, record)
        out, whole, far, parts, counts = self._parts(ptr, det, val, False)
        if self._as_whole and parts:           # a tie or a heavy part: today's answer is that of the whole graph
            ties = np.setdiff1d(np.concatenate([shot for _, _, shot, *_ in parts]), whole)
            ties = self._decode_ties(ties, parts, ptr, det, val, out)
            whole, far = np.concatenate([whole, ties]), np.concatenate([far, np.zeros(ties.size, dtype=bool)])
            parts = []
        for compiled, _, shot, _, *rows in parts:
            np.add.at(out, shot, compiled.decode_shots_sparse(*rows))
        out %= 2
        self._shots += out.shape[0]
        self._ties += whole.size
        if whole.size:
            out[whole] = self._decode_refused(whole, far, ptr, det, val, None)
        return out, counts

    def _decode_ties(self, ties, parts, ptr, det, val, out) -> np.ndarray:
        """
        Adds what PyMatching chooses for the clusters `parts` of the shots `ties` to `out`, which has what the kernel found for
        the others, and gives the shots back that need the whole graph for it.

        PyMatching's choice depends on the events whose regions can come to the same detector as those of the tie, or to the two
        ends of one edge, and on the events that have as much to do with these. sdim finds them
        (tie_events.cpp), and PyMatching decodes them on the shortest graph that has everything within their reach. Where
        there are more of them than the cluster has, the kernel decodes the rest of the shot once more.
        """
        native = getattr(sdim_native(), "tie_events", None)
        if native is None or not self._is_near():
            return ties
        s, size = self.period.detectors, self.num_detectors
        wanted = np.zeros(ptr.size - 1, dtype=bool)
        wanted[ties] = True
        shot, tie_ptr, tie_det = [], [np.zeros(1, dtype=np.int64)], []
        for _, _, row, offset, at, left, _ in parts:
            use = np.flatnonzero(wanted[row])
            sizes = np.diff(at)
            shot.append(row[use])
            tie_ptr.append(sizes[use])
            tie_det.append((left + np.repeat(offset * s, sizes))[np.repeat(wanted[row], sizes)])
        shot, tie_det = np.concatenate(shot), np.concatenate(tie_det)
        tie_ptr = np.cumsum(np.concatenate(tie_ptr))
        found, k = [], 0                        # (shots, passes to move, compiled, ptr, detectors) of each graph
        while shot.size:
            levels = self._levels
            if k == len(levels) and (self._leaps(levels) or not self._longer(levels)):
                break
            level = self._levels[k]
            if level.passes == self.passes:
                break
            moved, at, near = native(*self._ways(k), np.array([s, self.passes - level.passes, level.lo, level.hi]), ptr, det, shot,
                                     tie_ptr, tie_det)
            done = np.flatnonzero(moved >= 0)
            found.append((shot[done], moved[done], level.compiled, *union_find._take_shots(done, at, near, near)[:2]))
            rest = np.flatnonzero(moved < 0)
            shot = shot[rest]
            tie_ptr, tie_det, _ = union_find._take_shots(rest, tie_ptr, tie_det, tie_det)
            k += 1
        wanted[shot] = False                    # these have a tie that needs the whole graph
        chosen, events = [], np.zeros(0, dtype=np.int64)
        for row, moved, compiled, at, near in found:
            sizes = np.diff(at)
            key = np.repeat(row * size + moved * s, sizes) + near
            use = np.flatnonzero(wanted[row] & ~np.isin(key[at[:-1]], events))
            # Two ties with a common event have all of them in common.
            use = use[np.unique(key[at[use]], return_index=True)[1]]
            at, near, key = union_find._take_shots(use, at, near, key)
            chosen.append((row[use], compiled.decode_shots_sparse(at, near, np.ones_like(near))))
            events = np.concatenate([events, key])
        # Of the shots with further events around a tie, `out` still misses the clusters of the others.
        count = np.bincount(events // size, minlength=wanted.size)
        for _, _, row, _, at, *_ in parts:
            count -= np.bincount(row, np.diff(at), wanted.size).astype(np.int64)
        more = np.flatnonzero(wanted & (count != 0))
        if more.size:
            at, left, one = union_find._take_shots(more, ptr, det, val)
            key = np.repeat(more * size, np.diff(at)) + left
            keep = ~np.isin(key, events)
            at = np.concatenate([[0], np.cumsum(keep, dtype=np.int64)])[at]
            found, whole, _, tied, _ = self._parts(at, left[keep], one[keep], False)
            again = np.unique(np.concatenate([whole, *(row for _, _, row, *_ in tied)]))
            wanted[more[again]] = False
            out[more] = found
        for row, prediction in chosen:
            np.add.at(out, row, prediction)
        return ties[~wanted[ties]]

    def _decode_refused(self, whole, far, ptr, det, val, record: list | None) -> np.ndarray:
        """
        The shots that sdim's kernel refuses. Those `far` have a distance past its integers, and past those of
        PyMatching, and are decoded with rounded weights. The others are decoded on the whole graph, and
        with `as_whole` all of them.
        """
        if self._as_whole:
            far = np.zeros_like(far)
        out = np.zeros((whole.size, self.num_observables), dtype=np.int64)
        for these, decode in ((np.flatnonzero(far), self._decode_far), (np.flatnonzero(~far), self._decode_whole)):
            if these.size:
                found = None if record is None else []
                out[these] = decode(whole[these], ptr, det, val, found)
                if record is not None:
                    record += [(whole[these[shot]], edge, power) for shot, edge, power in found]
        return out

    def _decode_far(self, rows, ptr, det, val, record: list | None) -> np.ndarray:
        try:
            return self._decode_coarser(rows, ptr, det, val, record)
        except TooLong:
            if self._rounded:
                raise
            # Maybe no correction explains a shot. The whole graph tells, if there is memory for it.
            try:
                return self._decode_whole(rows, ptr, det, val, record)
            except TooLong:
                pass
            raise

    def _decode_coarser(self, rows, ptr, det, val, record: list | None) -> np.ndarray:
        for largest in self._coarser():
            try:
                twin = self._twin(largest)
            except NotFolded:
                continue
            return twin._decode(*union_find._take_shots(rows, ptr, det, val), record)[0]
        raise TooLong(_FAR)

    def _decode_whole(self, rows, ptr, det, val, record: list | None = None) -> np.ndarray:
        rows = union_find._take_shots(rows, ptr, det, val)
        whole = self._whole_graph()
        if record is None:
            return whole.decode_shots_sparse(*rows)
        ptr, det, val = rows
        shots = ptr.size - 1
        residuals = np.zeros((shots, self.num_detectors), dtype=np.int64)
        residuals[np.repeat(np.arange(shots, dtype=np.int64), np.diff(ptr)), det] = val
        out, edges = np.zeros((shots, self.num_observables), dtype=np.int64), []
        whole._match_and_lift(residuals, out, self._settings["matching_passes"], edges)
        record += [tuple(e.T) for e in edges]
        return out

    def _components(self, whole: CompiledMatchingDecoder) -> np.ndarray:
        """The component of each detector of the whole graph, -1 for all of those with a boundary."""
        found = self.__dict__.get("_names")
        if found is None:
            from scipy.sparse import csr_matrix
            from scipy.sparse.csgraph import connected_components
            u, n = whole.edge_u, self.num_detectors
            v = np.where(whole.edge_v < 0, n, whole.edge_v)
            name = connected_components(csr_matrix((np.ones(u.size), (u, v)), shape=(n + 1, n + 1)), directed=False)[1]
            found = self.__dict__.setdefault("_names", np.where(name == name[n], -1, name)[:n])
        return found

    def _decode_lifted(self, ptr, det, val, record: list | None) -> tuple:
        """The matching passes of `CompiledMatchingDecoder._match_and_lift`, each on the parts of a shot."""
        shots, s, size = ptr.size - 1, self.period.detectors, self.num_detectors
        out = np.zeros((shots, self.num_observables), dtype=np.int64)
        done, far = np.zeros(shots, dtype=bool), np.zeros(shots, dtype=bool)
        given = ptr, det, val
        counts = np.zeros(4, dtype=np.int64)
        peeled = []
        for _ in range(self._settings["matching_passes"]):
            if det.size == 0:
                break
            _, whole, too_far, parts, moved = self._parts(ptr, det, val, True)
            counts += moved
            done[whole], far[whole] = True, too_far
            left = []
            for compiled, heavy, row, offset, *rows in parts:
                found, part, at, value, peeled_now = _lift_parts(compiled, heavy, *rows, record is not None)
                np.add.at(out, row, found)
                left.append((row[part] * size + at + offset[part] * s, value))
                if record is not None:
                    part, edge, power = peeled_now.T
                    peeled.append((row[part], edge + offset[part] * self.period.edges, power))
            if not left:
                break
            key, back = np.unique(np.concatenate([k for k, _ in left]), return_inverse=True)
            total = np.zeros(key.size, dtype=np.int64)
            np.add.at(total, back, np.concatenate([v for _, v in left]))
            total %= self.dimension
            keep = (total != 0) & ~done[key // size]
            key, val = key[keep], total[keep]
            det = key % size
            ptr = np.zeros(shots + 1, dtype=np.int64)
            np.cumsum(np.bincount(key // size, minlength=shots), out=ptr[1:])
        out %= self.dimension
        whole = np.flatnonzero(done)
        if record is not None:
            record += [tuple(x[~done[shot]] for x in (shot, edge, power)) for shot, edge, power in peeled]
        if whole.size:
            out[whole] = self._decode_refused(whole, far[whole], *given, record)
        return out, counts


class _LoopMatching(FoldedMatching):
    """Matching above two with the predictions of the whole graph, including ties."""

    _keeps_lifts = True
    _shortest = 96
    _short_calls = 0        # calls of a few shots with a few events so far, and an eighth of those without

    def _events(self, ptr, det, val) -> tuple:
        return ptr, det, val                    # the lift reduces the values

    def _room(self) -> int:
        # A study keeps using its graph over many batches. Give its regions more room.
        return max(128, super()._room())

    def _check_size(self) -> None:
        # A study gets sparse rows from the loop. The ordinary size rule counts the cost of reading dense rows.
        pass

    def _ready(self) -> None:
        # Every path from an event ends within its distance to the boundary. In one matching pass
        # that many steps can lead to a new residual. Leave another edge at each end for a neighbour
        # PyMatching can see even when the edge between their two reaches is too long to cross.
        level = self._levels[0]
        lengths = integer_weights(level.compiled.edge_weight)[0]
        least = int(lengths.min())
        self._short_edges = lengths < 2 * least
        most = self._to_boundary(level, few_steps=True)[1]
        if least <= 0 or most > _clock.LIMIT or level.passes == self.passes:
            raise NotFolded("the matching regions need a finite bound in steps to the boundary")
        self._radius = self._reach * (1 + self._settings["matching_passes"] * (int(most) // least))
        if self._radius >= self.num_detectors:
            raise NotFolded("no room for the matching regions")
        self._find_unread()

    def _regions(self, ptr, det, val) -> tuple:
        """
        (offsets, shot, first detector, last detector) of sets of events that can be decoded one by one, and the detectors and
        values of their events, without those that no observable can see.
        """
        # Split only between disjoint reaches, including those of every later lifting pass.
        # Keep each region's detector order. In a tie even the order of edges of one tree matters.
        native = getattr(sdim_native(), "match_regions", None)
        if native is not None:
            return native(ptr, det, val, 2 * self._radius, self._unread)
        cut = np.empty(det.size + 1, dtype=bool)
        np.greater(np.diff(det), 2 * self._radius, out=cut[1:-1])
        cut[ptr] = True
        at = np.flatnonzero(cut).astype(np.int64, copy=False)
        return at, np.searchsorted(ptr, at[:-1], side="right") - 1, det[at[:-1]], det[at[1:] - 1], det, val

    def _whole_pays(self, events: int, to_come: float = 0) -> bool:
        # A switch here would write out the sampler too.
        return False

    def _place_regions(self, first, last):
        """A short graph and the number of passes to move each region, or None for the whole graph."""
        levels = self._levels
        level = levels[-1]
        s = self.period.detectors
        while True:
            further = self.passes - level.passes
            move = np.clip((first - self._radius - level.lo) // s, 0, further)
            stop = last - move * s + self._radius
            if ((stop < level.hi) | (move == further)).all():
                return level, move
            if level is not levels[0]:
                return None
            # Each extra pass moves the upper end by s or brings the true tail into
            # view. Leave room for later shots, but build at most one larger window.
            extra = np.minimum((stop - level.hi) // s + 1, further - move)
            needed = level.passes + int(extra.max())
            passes = min(2 * needed, 8 * level.passes, self.passes // 3)
            if passes < needed:
                return None
            try:
                self._afford(passes)
            except TooLong:
                passes = needed
            try:
                if passes == needed:
                    self._afford(passes)
                level = self._level(self._compiled(passes), passes)
            except (NotFolded, TooLong):
                return None
            if self._levels is levels and self._whole is None:
                self._levels = [*levels, level]
                if self._whole is not None:          # a full graph was published at the same time
                    self._levels = levels

    def _whole_graph(self):
        # Release our larger window before allocating the whole graph. A reader that
        # is using it keeps its own reference. Pickles only keep the first graph.
        if self._whole is None:
            self._levels = self._levels[:1]
            super()._whole_graph()
            self._levels = self._levels[:1]
        return self._whole

    def _decode(self, ptr, det, val, record: list | None = None) -> tuple:
        shots = ptr.size - 1
        self._shots += shots
        counts = np.zeros(4, dtype=np.int64)
        out = np.zeros((shots, self.num_observables), dtype=np.int64)
        if not det.size or not self.num_observables:
            return out, counts
        if record is not None:
            return self._decode_whole(np.arange(shots), ptr, det, val, record), counts
        if self._whole is None and det.size < 1 << 31:
            at, row, first, last, det, val = self._regions(ptr, det, val)
            if not det.size:
                return out, counts
            placed = self._place_regions(first, last)
            if placed is not None:
                level, move = placed
                here = det - np.repeat(move * self.period.detectors, np.diff(at))
                if level is self._levels[0]:
                    found = None if matching._is_loaded() else self._first_lift(at, here, val)
                elif "_matching" not in level.compiled.__dict__ and level.compiled._can_start():
                    found = level.compiled._first_edges(at, here, val)
                else:
                    found = None
                if found is None:
                    found = level.compiled._lift_sparse(at, here, val)
                np.add.at(out, row, found)
                out %= self.dimension
                counts[1] = row.size
                return out, counts
            # The offsets of the shots, without the events that were left out.
            ptr = at[np.searchsorted(row, np.arange(shots + 1))]
        elif self._unread is not None and det.size >= _FEWEST_TO_LOOK:
            ptr, det, val = sdim_native().match_read_events(ptr, det, val, self._unread)
        return self._whole_graph()._lift_sparse(ptr, det, val), counts

    def decode_shots(self, detections: np.ndarray) -> np.ndarray:
        """`decode_shots` of the whole model's decoder, as the class says."""
        # A loop of short calls ends up here, where each further step of Python is a few percent of a call without an event.
        whole = self._whole
        if whole is not None and type(detections) is np.ndarray and detections.ndim == 2 and len(detections) <= _SHORT_SHOTS:
            self.last_counts = _NO_COUNTS
            return whole.decode_shots(detections)
        return self._decode_shots_threads(detections, 1)

    def _decode_shots_threads(self, detections: np.ndarray, threads: int) -> np.ndarray:
        # Long records can have more events than fit comfortably in one pair of sparse
        # arrays. Feed the same decoder consecutive rows, as the full graph does.
        if type(detections) is not np.ndarray:
            detections = np.asarray(detections)
        if not self.num_observables:
            # Like the whole decoder, check the shape but never read the detector values.
            _threads.check_threads(threads)
            matching._check_shape(detections, self.num_detectors)
            self._shots += len(detections)
            self.last_counts = (0, 0, 0, 0)
            return np.empty((len(detections), 0), dtype=np.int64)
        whole = self._whole
        if (whole is not None and detections.ndim == 2 and len(detections) <= _SHORT_SHOTS
                and detections.shape[1] == self.num_detectors):
            _threads.check_threads(threads)
            out = whole.decode_shots(detections)
            self._shots += len(detections)
            self.last_counts = (0, 0, 0, 0)
            return out
        if detections.ndim != 2 or detections.shape[1] != self.num_detectors or detections.size <= _LIFT_VALUES:
            return super()._decode_shots_threads(detections, threads)
        _threads.check_threads(threads)
        step = max(1, _LIFT_VALUES // self.num_detectors)
        out = np.empty((len(detections), self.num_observables), dtype=np.int64)
        counts = np.zeros(4, dtype=np.int64)
        for start in range(0, len(detections), step):
            rows = self._fired(detections[start:start + step])
            out[start:start + step], part = self._decode(*rows)
            counts += part
        self.last_counts = tuple(counts.tolist())
        return out

    def _run(self, rows: tuple, threads: int) -> np.ndarray:
        shots, events = rows[0].size - 1, rows[1].size
        if self._whole is None and shots <= _SHORT_SHOTS and events <= _SHORT_EVENTS:
            self._short_calls += 1 if events else .125
            if (self._short_calls > _SHORT_CALLS + self.num_detectors // 64
                    and self.passes * self.period.edges * _BYTES_PER_EDGE < _FLAT_MEMORY):
                self._has_whole()
        return super()._run(rows, threads)

    def _first_lift(self, ptr, det, val):
        """Try the same forced edges as on a graph without a loop."""
        graph = self._levels[0].compiled
        return graph._disjoint_lift(ptr, det, val, self._short_edges, self._reach)


@matching._mends_graphs
def _lift_parts(compiled: CompiledMatchingDecoder, heavy: bool, ptr, det, val, records: bool) -> tuple:
    """
    One pass of `_match_and_lift` over many small sets of events on one graph, in time that grows with the
    events. That method reads the whole row of a shot, which is long next to a cluster. The sets of `heavy`
    may be too long for PyMatching, and the guard of the graph decides about each (`_clock`).

    Returns:
        tuple: (predictions, part, detector, value, edges): the prediction of every part, the residuals that
            are left, and the peeled edges as rows (part, edge, power), none without `records`.
    """
    decode = matching._edges_call(compiled._matching)
    guard = heavy and compiled._guard()
    lift = getattr(sdim_native(), "decode_lift_pass", None) or matching._lift_pass
    matchable = np.zeros(compiled.num_detectors, dtype=bool)
    matchable[:compiled._matchable.size] = compiled._matchable
    count, nd, no = ptr.size - 1, compiled.num_detectors, compiled.num_observables
    out = np.zeros((count, no), dtype=np.int64)
    known: dict[bytes, np.ndarray] = {}        # PyMatching gives equal events equal edges
    step = max(1, matching._BLOCK_ENTRIES // nd)
    left, edges = [], []
    for a in range(0, count, step):
        b = min(a + step, count)
        bounds = ptr[a:b + 1] - ptr[a]
        events, values = det[ptr[a]:ptr[b]], val[ptr[a]:ptr[b]]
        part = np.repeat(np.arange(b - a, dtype=np.int64), np.diff(bounds))
        use = matchable[events]
        fired, ends = events, bounds.tolist()
        if not use.all():
            fired = events[use]
            ends = np.concatenate([[0], np.cumsum(use, dtype=np.int64)])[bounds].tolist()
        found = []
        for low, high in zip(ends[:-1], ends[1:]):
            these = fired[low:high]
            key = these.tobytes()
            pairs = known.get(key)
            if pairs is None:
                try:
                    pairs = (matching._NO_PAIRS if high == low else guard.decode(these, decode) if guard
                             else decode(these))
                except ValueError:             # odd parity in a component without a boundary
                    pairs = matching._NO_PAIRS
                known[key] = pairs
            found.append(pairs)
        starts = np.zeros(b - a + 1, dtype=np.int64)
        np.cumsum(np.fromiter(map(len, found), dtype=np.int64, count=b - a), out=starts[1:])
        pairs = np.concatenate(found)
        residuals = np.zeros((b - a, nd), dtype=np.int64)
        residuals[part, events] = values
        extra = (np.zeros((len(pairs), 3), dtype=np.int64), np.zeros(1, dtype=np.int64)) if records else ()
        status, x, y = lift(
            residuals, out[a:b], np.arange(b - a, dtype=np.int64), pairs, starts, compiled._adj_start, compiled._adj_other,
            compiled._adj_edge, compiled._edge_u, compiled._edge_v, compiled._coef_u, compiled._coef_v,
            compiled._inv_u, compiled._inv_v, compiled._obs, compiled.dimension, *extra)
        if status == matching._NO_EDGE:
            raise KeyError(compiled._key(int(x), int(y)))
        if status == matching._NOT_INVERTIBLE:
            raise ValueError(f"the coefficient of edge {x} at detector {y} has no inverse mod {compiled.dimension}")
        if records:
            edges.append(extra[0][:extra[1][0]] + [a, 0, 0])
        # What is left is at the events and the ends of the matched edges.
        inner = (pairs >= 0) & (pairs < nd)
        at = np.repeat(np.arange(b - a, dtype=np.int64), np.diff(starts))
        place = np.concatenate([part * nd + events, (at[:, None] * nd + pairs)[inner]])
        value = residuals.reshape(-1)[place]
        place = np.unique(place[value != 0])
        left.append((place // nd + a, place % nd, residuals.reshape(-1)[place]))
    part, at, value = (np.concatenate(column) for column in zip(*left)) if left else [np.zeros(0, dtype=np.int64)] * 3
    return out, part, at, value, np.concatenate(edges) if edges else np.zeros((0, 3), dtype=np.int64)


def _half(x: np.ndarray) -> np.ndarray:
    """Half of the distances x, rounded up, but for those that stand for infinity."""
    return np.where(x >= _INF, x, (x + 1) // 2)


def _match_tables(compiled: CompiledMatchingDecoder, predicts: bool = True):
    """The tables of sdim's exact matching for a graph, with the observables if it `predicts` them."""
    no = compiled.num_observables if predicts else 0
    obs = compiled.edge_obs[:, :no]
    found = matching.tables(
        compiled._num_nodes, compiled._edge_u, compiled._edge_v, compiled.edge_weight, obs, no,
        compiled._adj_start, compiled._adj_other, compiled._adj_edge)
    if found is None:
        raise NotFolded("the exact matching does not take this graph")
    n, _, _, wide, _, ball_ptr, ball_node, ball_dist, radius, cycle, p, to_boundary, _ = found
    # These weights are even, and the kernel doubles them again to have whole numbers for its duals. Halved
    # first, its distances reach as far as PyMatching's clock, twice as far as they would.
    cycle = int(_half(np.int64(cycle)))
    tables = sdim_native().match_tables(
        n, _half(wide), ball_ptr, ball_node, _half(ball_dist), _half(radius), cycle, p, to_boundary,
        matching.integer_weights(compiled.edge_weight)[0] // 2, matching._masks(obs, len(obs), no),
        compiled._adj_start, compiled._adj_other, compiled._adj_edge)
    if not tables.usable:
        raise NotFolded("the exact matching does not take this graph")
    return tables
