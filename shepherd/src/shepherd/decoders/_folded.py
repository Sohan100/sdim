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
    The matching decoder of a model with many equal passes.

    At q = 2 a prediction is that of a correction of least weight, and it is the one of the whole
    graph's decoder wherever all corrections of least weight move the same observables. Where they do
    not, PyMatching chooses on the short graph, for the events that the tie is about. At q > 2 every
    matching pass cuts the residuals into parts whose matchings of least weight are one of the whole
    shot together, and PyMatching matches and lifts each part on the short graph. The same row
    always gets the same prediction, whatever rows come with it.

    Args and Raises: as `FoldedUnionFind`, with a `CompiledMatchingDecoder` from compile_passes.
    """

    def __init__(self, compile_passes, passes: int, short: int, margin: int | None = None):
        if not hasattr(sdim_native(), "decode_match_folded"):
            raise NotFolded("sdim's native module is needed")
        if not 1 <= short < passes:
            raise NotFolded("the model has too few passes")
        compiled = compile_passes(short)
        self._edges = matching_edges(compiled)
        self.period = find_period(self._edges, matching_edges(compile_passes(short + 1)))
        self.passes, self.short = passes, short
        self.dimension, self.num_observables = compiled.dimension, compiled.num_observables
        self._lifts = not compiled._batch or compiled.num_observables > 64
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
        tables = [_match_tables(level.compiled, not self._lifts) for level in levels]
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

    def _decode_whole(self, rows, ptr, det, val) -> np.ndarray:
        if self._whole is None:
            self._whole = self._compiled(self.passes)
        return self._whole.decode_shots_sparse(*union_find._take_shots(rows, ptr, det, val))

    def _compiled(self, passes: int) -> CompiledMatchingDecoder:
        edges = with_more_passes(self._edges, self.period, passes - self.short)
        first, second = edges.ptr[:-1], edges.ptr[1:] - 1
        inner = second > first
        return CompiledMatchingDecoder(
            dimension=self.dimension, num_detectors=edges.num_detectors, num_observables=self.num_observables,
            edge_u=edges.det[first], edge_cu=edges.coef[first], edge_v=np.where(inner, edges.det[second], -1),
            edge_cv=np.where(inner, edges.coef[second], 0), edge_obs=edges.obs, edge_weight=edges.value,
            **self._settings)

    def decode_shots(self, detections: np.ndarray) -> np.ndarray:
        """`CompiledMatchingDecoder.decode_shots` of the whole model, but for ties."""
        detections = np.asarray(detections)
        if detections.ndim != 2 or detections.shape[1] != self.num_detectors:
            raise ValueError(f"detections must have shape (shots, {self.num_detectors}), not {detections.shape}")
        return self._decode(*sdim_native().fired_detectors(np.ascontiguousarray(detections), self.dimension))

    def decode_shots_sparse(self, shot_ptr, detectors, values) -> np.ndarray:
        """`CompiledMatchingDecoder.decode_shots_sparse` of the whole model, but for ties."""
        return self._decode(*checked_sparse_rows(shot_ptr, detectors, values, self.num_detectors, self.dimension))

    def _decode(self, ptr, det, val) -> np.ndarray:
        self.last_counts = (0, 0, 0)
        if self._lifts:
            return self._decode_lifted(ptr, det, val)
        out, whole, parts = self._parts(ptr, det)
        for k, shot, _, part_ptr, part_det in parts:
            np.add.at(out, shot, self._levels[k].compiled.decode_shots_sparse(part_ptr, part_det,
                                                                              np.ones_like(part_det)))
        out %= 2
        if whole.size:
            out[whole] = self._decode_whole(whole, ptr, det, val)
        return out

    def _parts(self, ptr, det) -> tuple:
        """
        (out, whole, parts): the predictions of the parts that the kernel decodes, the shots that need the
        whole graph's decoder, and (level, shots, offsets, ptr, detectors of the level) of the other parts.
        """
        shots = ptr.size - 1
        out = np.zeros((shots, 0 if self._lifts else self.num_observables), dtype=np.int64)
        whole, parts = np.zeros(0, dtype=np.int64), []
        rows = np.arange(shots)
        while rows.size:
            levels, folded = self._levels, self._folded
            part = (ptr, det) if rows.size == shots else union_find._take_shots(rows, ptr, det, det)[:2]
            found = np.zeros((rows.size, out.shape[1]), dtype=np.int64)
            status = np.zeros(rows.size, dtype=np.int64)
            shot, at, offset, left_ptr, left_det, *moved = sdim_native().decode_match_folded(
                folded, *part, self._lifts, found, status)
            self.last_counts = tuple(a + b for a, b in zip(self.last_counts, moved))
            for k in np.unique(at).tolist():
                these = np.flatnonzero(at == k)
                parts.append((k, rows[shot[these]], offset[these],
                              *union_find._take_shots(these, left_ptr, left_det, left_det)[:2]))
            out[rows[status == 0]] = found[status == 0]
            whole = np.concatenate([whole, rows[status == 2]])      # duals that the kernel does not find
            rows = rows[status == 1]
            if rows.size and self._levels is levels and not self._longer():
                whole = np.concatenate([whole, rows])
                break
        return out, whole, parts

    def _decode_lifted(self, ptr, det, val) -> np.ndarray:
        """The matching passes of `CompiledMatchingDecoder._match_and_lift`, each on the parts of a shot."""
        shots, q, s, size = ptr.size - 1, self.dimension, self.period.detectors, self.num_detectors
        out = np.zeros((shots, self.num_observables), dtype=np.int64)
        done = np.zeros(shots, dtype=bool)
        given = ptr, det, val
        shot = np.repeat(np.arange(shots), np.diff(ptr))
        for _ in range(self._settings["matching_passes"]):
            if det.size == 0:
                break
            _, whole, parts = self._parts(ptr, det)
            if whole.size:
                out[whole] = self._decode_whole(whole, *given)
                done[whole] = True
            key = shot * size + det                          # in order, as the shots and their events are
            left = []
            for k, row, offset, part_ptr, part_det in parts:
                compiled = self._levels[k].compiled
                step = max(1, matching._BLOCK_ENTRIES // compiled.num_detectors)
                for a in range(0, row.size, step):
                    b = min(a + step, row.size)
                    part = np.repeat(np.arange(b - a), np.diff(part_ptr[a:b + 1]))
                    at = part_det[part_ptr[a]:part_ptr[b]]
                    here, moved = row[a:b], offset[a:b] * s
                    residuals = np.zeros((b - a, compiled.num_detectors), dtype=np.int64)
                    residuals[part, at] = val[np.searchsorted(key, here[part] * size + at + moved[part])]
                    found = np.zeros((b - a, self.num_observables), dtype=np.int64)
                    compiled._match_and_lift(residuals, found, 1)
                    np.add.at(out, here, found)
                    part, at = np.nonzero(residuals)
                    left.append((here[part] * size + at + moved[part], residuals[part, at]))
            if not left:
                break
            key, back = np.unique(np.concatenate([k for k, _ in left]), return_inverse=True)
            total = np.zeros(key.size, dtype=np.int64)
            np.add.at(total, back, np.concatenate([v for _, v in left]))
            total %= q
            keep = (total != 0) & ~done[key // size]
            key, val = key[keep], total[keep]
            shot, det = key // size, key % size
            ptr = np.zeros(shots + 1, dtype=np.int64)
            np.cumsum(np.bincount(shot, minlength=shots), out=ptr[1:])
        out[~done] %= q
        return out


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
    tables = sdim_native().match_tables(
        n, wide, ball_ptr, ball_node, ball_dist, radius, int(cycle), p, to_boundary,
        matching.integer_weights(compiled.edge_weight)[0], matching._masks(obs, len(obs), no),
        compiled._adj_start, compiled._adj_other, compiled._adj_edge)
    if not tables.usable:
        raise NotFolded("the exact matching does not take this graph")
    return tables
