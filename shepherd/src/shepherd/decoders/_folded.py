"""
_folded.py -- decoding a model with many equal passes on the graph of a few of them.

Internal: nothing in shepherd calls it yet, and its names may change. The design and its
measurements are in native/folded-decoder-graph.md.

A long memory experiment repeats one period. `fold` builds the graph of the same model with few
passes, checks that one more pass adds exactly one period to it, and finds the detectors whose
edges are those of every pass. `FoldedUnionFind` decodes a shot of the whole model on that short
graph: a window of events moves through it by whole passes, and clusters of two windows that meet
are decoded again together (`Slider` in native/src/decode_growth.cpp). A cluster longer than the
short graph is decoded on one with twice the passes, up to the whole graph. The predictions are
those of the decoder of the whole graph.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

from shepherd.decoder import checked_sparse_rows
from shepherd.decoders import union_find
from shepherd.decoders._jit import sdim_native
from shepherd.decoders import pymatching_binarized_qudit_syndromes as matching
from shepherd.decoders.pymatching_binarized_qudit_syndromes import CompiledMatchingDecoder
from shepherd.decoders.union_find import CompiledUnionFind


class NotFolded(ValueError):
    """The model has no graph that one more pass extends by one period: use the whole graph."""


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
    return a.num_detectors == b.num_detectors and all(np.array_equal(x, y) for x, y in zip(a[:5], b[:5]))


def _longest_run(good: np.ndarray) -> tuple[int, int]:
    """The longest stretch [begin, end) of True."""
    change = np.flatnonzero(np.diff(np.concatenate([[False], good, [False]]).astype(np.int8)))
    if change.size == 0:
        return 0, 0
    longest = np.argmax(change[1::2] - change[::2])
    return int(change[2 * longest]), int(change[2 * longest + 1])


class Period(NamedTuple):
    """
    Edges [first, first + edges) are one pass, and another pass adds `edges` edges and `detectors`
    detectors behind them.
    """
    first: int
    edges: int
    detectors: int


def _repeats(edges: Edges, m: int, s: int) -> np.ndarray:
    """Whether edge e + m is edge e moved by s detectors, for every e."""
    n = len(edges)
    sizes = np.diff(edges.ptr)
    good = np.zeros(n, dtype=bool)
    if not 0 < m < n:
        return good
    good[:-m] = ((sizes[m:] == sizes[:-m]) & (edges.obs[m:] == edges.obs[:-m]).all(axis=1)
                 & (edges.value[m:] == edges.value[:-m]))
    e = np.repeat(np.arange(n), sizes)
    inside = good[e]
    e = e[inside]
    here = np.flatnonzero(inside)
    there = here - edges.ptr[e] + edges.ptr[e + m]
    differs = (edges.det[there] != edges.det[here] + s) | (edges.coef[there] != edges.coef[here])
    good[e[differs]] = False
    return good


def find_period(short: Edges, longer: Edges) -> Period:
    """
    The period that `longer`, the edges with one more pass, has more than `short`.

    Raises:
        NotFolded: `longer` is not `short` with one period repeated once more, bit for bit.
    """
    m, s = len(longer) - len(short), longer.num_detectors - short.num_detectors
    if m <= 0 or s <= 0:
        raise NotFolded("one more pass adds no edges or no detectors")
    first, end = _longest_run(_repeats(short, m, s))
    if end - first < m:
        raise NotFolded("the passes of the short model do not repeat")
    period = Period(first, m, s)
    if not _same(with_more_passes(short, period, 1), longer):
        raise NotFolded("one more pass adds more than one period")
    return period


def with_more_passes(edges: Edges, period: Period, more: int) -> Edges:
    """The edges with `more` further passes."""
    first, m, s = period
    parts = [edges.part(0, first, 0)]
    parts += [edges.part(first, first + m, i * s) for i in range(more)]
    parts.append(edges.part(first, len(edges), more * s))
    return _joined(parts, edges.num_detectors + more * s)


def repeated_detectors(edges: Edges, period: Period, det_ptr: np.ndarray, det_edge: np.ndarray) -> tuple[int, int]:
    """
    The detectors [lo, hi) whose lists of edges are those of the detectors of one pass, moved. In
    a model with more passes these lists are the same for every pass.
    """
    _, m, s = period
    nd = edges.num_detectors
    good_edge = _repeats(edges, m, s)
    first, end = _longest_run(good_edge)       # the stretch that `find_period` repeats
    good_edge[:first] = good_edge[end:] = False
    sizes = np.diff(det_ptr)
    good = np.zeros(nd, dtype=bool)
    good[:-s] = sizes[s:] == sizes[:-s]
    t = np.repeat(np.arange(nd), sizes)
    inside = good[t]
    t = t[inside]
    here = np.flatnonzero(inside)
    there = here - det_ptr[t] + det_ptr[t + s]
    bad = (det_edge[there] != det_edge[here] + m) | ~good_edge[det_edge[here]]
    good[t[bad]] = False
    lo, end = _longest_run(good)
    return lo, end + s


def union_find_edges(compiled: CompiledUnionFind) -> Edges:
    return Edges(compiled._edge_ptr, compiled._edge_det, compiled._edge_coef, compiled._edge_obs,
                 np.asarray(compiled.edge_prob, dtype=np.float64), compiled.num_detectors)


class _Level(NamedTuple):
    compiled: CompiledUnionFind
    passes: int
    lo: int
    hi: int


class FoldedUnionFind:
    """
    The union-find decoder of a model with many equal passes, with the predictions of the decoder
    of the whole graph.

    Args:
        compile_passes: compile_passes(k) gives the `CompiledUnionFind` of the model with k passes.
        passes: The passes of the whole model.
        short: The passes of the short graph.
        margin: The passes before the first event of a window, for clusters that grow backwards. A
            fifth of the repeated part by default.

    Raises:
        NotFolded: The model does not repeat as it must, or a kernel that this needs is missing.
    """

    def __init__(self, compile_passes, passes: int, short: int, margin: int | None = None):
        if not hasattr(sdim_native(), "decode_growth_folded"):
            raise NotFolded("sdim's native module is needed")
        if not 1 <= short < passes:
            raise NotFolded("the model has too few passes")
        compiled = compile_passes(short)
        if compiled._native_growth() is None:
            raise NotFolded("an edge has more than two detectors")
        self._edges = union_find_edges(compiled)
        self.period = find_period(self._edges, union_find_edges(compile_passes(short + 1)))
        self.passes = passes
        self.short = short
        self.dimension, self.num_observables = compiled.dimension, compiled.num_observables
        self.max_cluster_cells = compiled.max_cluster_cells
        self.num_detectors = compiled.num_detectors + (passes - short) * self.period.detectors
        self._levels = [self._level(compiled, short)]
        ptr, det = self._edges.ptr, self._edges.det
        pairs = ptr[:-1][np.diff(ptr) == 2]
        self._reach = int(np.abs(det[pairs] - det[pairs + 1]).max(initial=0))
        repeated = (self._levels[0].hi - self._levels[0].lo - self._reach) // self.period.detectors
        self.margin = repeated // 5 if margin is None else margin
        if repeated < self.margin + 3:
            raise NotFolded("the passes of the short model do not repeat for long enough")
        # Of the last call: clusters taken back, windows, and events decoded again.
        self.last_counts = (0, 0, 0)

    def _level(self, compiled: CompiledUnionFind, passes: int) -> _Level:
        lo, hi = 0, compiled.num_detectors
        if passes < self.passes:
            lo, hi = repeated_detectors(union_find_edges(compiled), self.period, compiled._det_ptr, compiled._det_edge)
            if hi - lo < 2 * self.period.detectors:
                raise NotFolded("the detectors of the short model do not repeat")
        return _Level(compiled, passes, lo, hi)

    def _longer(self) -> None:
        """Adds a graph with twice the passes of the longest one, or the whole graph."""
        passes = min(2 * self._levels[-1].passes, self.passes)
        self._levels.append(self._level(self._compiled(passes), passes))

    def _compiled(self, passes: int) -> CompiledUnionFind:
        edges = with_more_passes(self._edges, self.period, passes - self.short)
        det_ptr = np.zeros(edges.num_detectors + 1, dtype=np.int64)
        np.cumsum(np.bincount(edges.det, minlength=edges.num_detectors), out=det_ptr[1:])
        owner = np.repeat(np.arange(len(edges)), np.diff(edges.ptr))
        det_edge = owner[np.argsort(edges.det, kind="stable")]
        ints = np.concatenate([edges.ptr, edges.det, edges.coef, edges.obs.reshape(-1), det_ptr, det_edge])
        return CompiledUnionFind._from_arrays(
            (ints, edges.value, len(edges), edges.det.size, 0, 0), dimension=self.dimension,
            num_detectors=edges.num_detectors, num_observables=self.num_observables,
            max_cluster_cells=self.max_cluster_cells)

    def decode_shots(self, detections: np.ndarray) -> np.ndarray:
        """`CompiledUnionFind.decode_shots` of the whole model."""
        detections = np.asarray(detections)
        if detections.ndim != 2 or detections.shape[1] != self.num_detectors:
            raise ValueError(f"detections must have shape (shots, {self.num_detectors}), not {detections.shape}")
        return self._decode(*sdim_native().fired_detectors(np.ascontiguousarray(detections), self.dimension))

    def decode_shots_sparse(self, shot_ptr, detectors, values) -> np.ndarray:
        """`CompiledUnionFind.decode_shots_sparse` of the whole model."""
        return self._decode(*checked_sparse_rows(shot_ptr, detectors, values, self.num_detectors, self.dimension))

    def _decode(self, ptr, det, val) -> np.ndarray:
        shots = ptr.size - 1
        out = np.zeros((shots, self.num_observables), dtype=np.int64)
        rows = np.arange(shots)
        counts = np.zeros(3, dtype=np.int64)
        while rows.size:
            levels = self._levels
            part = (ptr, det, val) if rows.size == shots else union_find._take_shots(rows, ptr, det, val)
            found = np.zeros((rows.size, self.num_observables), dtype=np.int64)
            status = np.zeros(rows.size, dtype=np.int64)
            layout = np.array([self.passes, self.period.detectors, self.num_detectors,
                               self._reach, self.margin], dtype=np.int64)
            *left, back, moved, again = sdim_native().decode_growth_folded(
                [level.compiled._native_growth() for level in levels],
                np.array([level[1:] for level in levels], dtype=np.int64), layout, *part, self.max_cluster_cells,
                union_find.DENSE_FALLBACK_MAX_CELLS, union_find.ENUM_CAP, found, status)
            counts += back, moved, again
            self._decode_left(levels, left, status, found)
            out[rows[status == 0]] = found[status == 0]
            other = rows[status == 2]
            if other.size:                     # a cluster that only the kernels of the whole graph may refuse
                if levels[-1].passes < self.passes:
                    levels = [*levels, _Level(self._compiled(self.passes), self.passes, 0, self.num_detectors)]
                    self._levels = levels
                out[other] = levels[-1].compiled.decode_shots_sparse(*union_find._take_shots(other, ptr, det, val))
            rows = rows[status == 1]
            if rows.size and self._levels is levels:
                self._longer()
        self.last_counts = tuple(counts.tolist())
        return out

    def _decode_left(self, levels, left, status, found) -> None:
        """Adds the clusters that the native kernel leaves to the numba kernel."""
        shot, at, ptr, det, val = left
        for k in np.unique(at).tolist():
            rows = np.flatnonzero(at == k)
            moves = levels[k].compiled._decode_sparse(*union_find._take_shots(rows, ptr, det, val))
            np.add.at(found, shot[rows], moves)
        if shot.size:
            found %= self.dimension


def matching_edges(compiled: CompiledMatchingDecoder) -> Edges:
    """The edges of a matching decoder, the boundary left out of their detectors."""
    inner = compiled.edge_v >= 0
    has = np.stack([np.ones(inner.size, dtype=bool), inner], axis=1)
    ptr = np.zeros(inner.size + 1, dtype=np.int64)
    np.cumsum(has.sum(axis=1), out=ptr[1:])
    return Edges(ptr, np.stack([compiled.edge_u, compiled.edge_v], axis=1)[has],
                 np.stack([compiled.edge_cu, compiled.edge_cv], axis=1)[has],
                 np.asarray(compiled.edge_obs), np.asarray(compiled.edge_weight), compiled.num_detectors)


class FoldedMatching:
    """
    The matching decoder of a model with many equal passes at q = 2.

    A prediction is that of a correction of least weight, and it is the one of the whole graph's
    decoder wherever all corrections of least weight move the same observables. Where they do not,
    PyMatching chooses on the short graph, for the events that the tie is about. The same row always
    gets the same prediction, whatever rows come with it.

    Args and Raises: as `FoldedUnionFind`, with a `CompiledMatchingDecoder` from compile_passes.
    """

    def __init__(self, compile_passes, passes: int, short: int, margin: int | None = None):
        if not hasattr(sdim_native(), "decode_match_folded"):
            raise NotFolded("sdim's native module is needed")
        if not 1 <= short < passes:
            raise NotFolded("the model has too few passes")
        compiled = compile_passes(short)
        if compiled.dimension != 2 or compiled.num_observables > 64:
            raise NotFolded("only for q = 2 and up to 64 observables")
        self._edges = matching_edges(compiled)
        self.period = find_period(self._edges, matching_edges(compile_passes(short + 1)))
        self.passes, self.short = passes, short
        self.dimension, self.num_observables = 2, compiled.num_observables
        self.num_detectors = compiled.num_detectors + (passes - short) * self.period.detectors
        self._settings = {"matching_passes": compiled.matching_passes, "fast": compiled.fast}
        ptr, det = self._edges.ptr, self._edges.det
        pairs = ptr[:-1][np.diff(ptr) == 2]
        self._reach = int(np.abs(det[pairs] - det[pairs + 1]).max(initial=0))
        self._levels = [self._level(compiled, short)]
        repeated = (self._levels[0].hi - self._levels[0].lo - self._reach) // self.period.detectors
        self.margin = repeated // 5 if margin is None else margin
        if repeated < self.margin + 3:
            raise NotFolded("the passes of the short model do not repeat for long enough")
        self._folded = self._fold(self._levels)
        self._whole = None                     # the decoder of the whole graph, when a shot needs it
        # Of the last call: parts taken back, windows, and events solved again.
        self.last_counts = (0, 0, 0)

    def _level(self, compiled: CompiledMatchingDecoder, passes: int) -> _Level:
        lo, hi = 0, compiled.num_detectors
        if passes < self.passes:
            lo, hi = repeated_detectors(matching_edges(compiled), self.period, compiled._adj_start, compiled._adj_edge)
            if hi - lo < 2 * self.period.detectors:
                raise NotFolded("the detectors of the short model do not repeat")
        return _Level(compiled, passes, lo, hi)

    def _fold(self, levels: list):
        tables = [_match_tables(level.compiled) for level in levels]
        layout = np.array([self.passes, self.period.detectors, self.num_detectors, self._reach, self.margin],
                          dtype=np.int64)
        return sdim_native().folded_match(tables, np.array([level[1:] for level in levels], dtype=np.int64), layout)

    def _longer(self) -> bool:
        """Adds a graph with twice the passes of the longest one, or the whole graph, if it has tables."""
        passes = min(2 * self._levels[-1].passes, self.passes)
        levels = [*self._levels, self._level(self._compiled(passes), passes)]
        try:
            self._folded = self._fold(levels)
        except NotFolded:
            return False
        self._levels = levels
        return True

    def _decode_whole(self, rows, ptr, det) -> np.ndarray:
        if self._whole is None:
            self._whole = self._compiled(self.passes)
        return self._whole.decode_shots_sparse(*union_find._take_shots(rows, ptr, det, np.ones_like(det)))

    def _compiled(self, passes: int) -> CompiledMatchingDecoder:
        edges = with_more_passes(self._edges, self.period, passes - self.short)
        first, second = edges.ptr[:-1], edges.ptr[1:] - 1
        inner = second > first
        return CompiledMatchingDecoder(
            dimension=2, num_detectors=edges.num_detectors, num_observables=self.num_observables,
            edge_u=edges.det[first], edge_cu=edges.coef[first], edge_v=np.where(inner, edges.det[second], -1),
            edge_cv=np.where(inner, edges.coef[second], 0), edge_obs=edges.obs, edge_weight=edges.value,
            **self._settings)

    def decode_shots(self, detections: np.ndarray) -> np.ndarray:
        """`CompiledMatchingDecoder.decode_shots` of the whole model, but for ties."""
        detections = np.asarray(detections)
        if detections.ndim != 2 or detections.shape[1] != self.num_detectors:
            raise ValueError(f"detections must have shape (shots, {self.num_detectors}), not {detections.shape}")
        ptr, det, _ = sdim_native().fired_detectors(np.ascontiguousarray(detections), 2)
        return self._decode(ptr, det)

    def decode_shots_sparse(self, shot_ptr, detectors, values) -> np.ndarray:
        """`CompiledMatchingDecoder.decode_shots_sparse` of the whole model, but for ties."""
        ptr, det, _ = checked_sparse_rows(shot_ptr, detectors, values, self.num_detectors, 2)
        return self._decode(ptr, det)

    def _decode(self, ptr, det) -> np.ndarray:
        shots = ptr.size - 1
        out = np.zeros((shots, self.num_observables), dtype=np.int64)
        rows = np.arange(shots)
        counts = np.zeros(3, dtype=np.int64)
        while rows.size:
            levels, folded = self._levels, self._folded
            part = (ptr, det) if rows.size == shots else union_find._take_shots(rows, ptr, det, det)[:2]
            found = np.zeros((rows.size, self.num_observables), dtype=np.int64)
            status = np.zeros(rows.size, dtype=np.int64)
            shot, at, left_ptr, left_det, *moved = sdim_native().decode_match_folded(folded, *part, found, status)
            counts += moved
            for k in np.unique(at).tolist():
                these = np.flatnonzero(at == k)
                tied, events, _ = union_find._take_shots(these, left_ptr, left_det, left_det)
                found_here = levels[k].compiled.decode_shots_sparse(tied, events, np.ones_like(events))
                np.add.at(found, shot[these], found_here)
            out[rows[status == 0]] = found[status == 0] % 2
            other = rows[status == 2]
            if other.size:                     # duals that the native kernel does not find
                out[other] = self._decode_whole(other, ptr, det)
            rows = rows[status == 1]
            if rows.size and self._levels is levels and not self._longer():
                out[rows] = self._decode_whole(rows, ptr, det)
                break
        self.last_counts = tuple(counts.tolist())
        return out


def _match_tables(compiled: CompiledMatchingDecoder):
    """The tables of sdim's exact matching for a graph."""
    found = matching.tables(
        compiled._num_nodes, compiled._edge_u, compiled._edge_v, compiled.edge_weight, compiled.edge_obs,
        compiled.num_observables, compiled._adj_start, compiled._adj_other, compiled._adj_edge)
    tables = None if found is None else matching._match_tables(compiled, found)
    if tables is None:
        raise NotFolded("the exact matching does not take this graph")
    return tables
