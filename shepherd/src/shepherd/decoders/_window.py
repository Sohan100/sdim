"""
_window.py -- a prototype of decoding a long memory experiment in windows of rounds.

Not a registered decoder and not public: nothing in shepherd calls it, and its names may change.
`benchmarks/bench_window_decoding.py` measures its time per round and its logical error rate
against decoding all rounds at once.

A memory experiment repeats one round, so its decoder graph repeats too. `Rounds` reads the graph
of a short experiment, checks that its middle rounds hold the same edges, and then gives the edges
of an experiment of any length without building it.

`WindowDecoder` decodes with the usual sliding window (E. Dennis et al., "Topological quantum
memory", 2002, section VI.B). A window is `commit` rounds followed by `buffer` rounds:

  1. Its graph holds the edges whose first detector is in the window. An edge that reaches past
     the end of the window keeps the detectors inside, so it leads to the boundary there.
  2. The window's syndrome is decoded with that graph.
  3. The edges of the correction whose first detector is in the `commit` rounds are kept. Their
     observables count towards the prediction, and what they add to later detectors is taken off
     the syndrome. The other edges are dropped.
  4. The window moves on by `commit` rounds. The last window ends with the experiment and keeps
     its whole correction.

Identical windows share one decoder. For a fixed layout, window size and shot count, the
forward pass needs bounded working storage. A dense input still grows with the number of rounds.
Retrying an unmatched shot can require the entire graph. The prediction can differ from that of
the whole graph where a correction of a window depends on rounds after its buffer. A buffer
shorter than the code distance can change many predictions even when every match succeeds.
Check logical error rates on the same shots as a decoder compiled from the full circuit.

For binary matching on byte arrays, the native solver can handle a run of identical interior
graphs together once its tables are ready. The first and last windows still use their own graphs.
Each shot advances with its own correction. Ambiguous rows go to the original matching graph in
batches, and the next step resumes from the answer for that shot.

For union-find, the optional graph from `edge_rounds(..., preserve_order=True)` retains the
growth order of the edges incident to each detector when that order repeats. This restores
the full graph's tie breaking on an uncut graph with those orders. It cannot restore paths
excluded by a cut. Without this option the prototype orders edges by their detector tuples.
"""

from __future__ import annotations

import math
from collections import defaultdict
from graphlib import CycleError, TopologicalSorter

import numpy as np

from shepherd.decoders._jit import sdim_native
from shepherd.decoders.pymatching_binarized_qudit_syndromes import (
    CompiledMatchingDecoder, _MAX_EDGE_WEIGHT, _residuals,
)
from shepherd.decoders.union_find import CompiledUnionFind


class Rounds:
    """
    Things that touch detectors (edges, error mechanisms), by the round of their first detector,
    read from a short experiment and repeated for a longer one.

    Args:
        items: (value, vectors) for each thing. A vector is a dict {target: coefficient}, where
            the targets from num_detectors on are observables.
        layout: The number of detectors in the first round, in each round between, and in the last.
        num_detectors: Of the short experiment. It fixes its number of rounds.

    Raises:
        ValueError: the layout does not fit num_detectors, or the middle rounds differ.
    """

    def __init__(self, items, layout: tuple[int, int, int], num_detectors: int):
        self.incident = None
        self.layout = first, middle, last = layout
        if middle < 1 or min(first, last) < 0:
            raise ValueError("the middle round must be nonempty and detector counts nonnegative")
        between, odd = divmod(num_detectors - first - last, middle)
        if odd or between < 1:
            raise ValueError(f"{num_detectors} detectors are not rounds of {first}, {middle}, ..., {last}")
        self.short = between + 2
        groups = [[] for _ in range(self.short)]
        self.span = 0                          # the most rounds from an item's first detector to its last
        for value, vectors in items:
            places = [[(*self.place(t, self.short), c) if t < num_detectors else (None, t - num_detectors, c)
                       for t, c in sorted(vector.items())] for vector in vectors]
            rounds = [r for vector in places for r, _, _ in vector if r is not None]
            if not rounds:
                continue                       # it touches no detector
            begin = min(rounds)
            self.span = max(self.span, max(rounds) - begin)
            groups[begin].append((value, tuple(tuple((None if r is None else r - begin, at, c)
                                                     for r, at, c in vector) for vector in places)))
        self.groups = [sorted(group, key=repr) for group in groups]
        middle_round = self.short // 2
        repeated = self.groups[middle_round]
        self.head = middle_round
        while self.head > 0 and self.groups[self.head - 1] == repeated:
            self.head -= 1
        end = middle_round + 1
        while end < self.short and self.groups[end] == repeated:
            end += 1
        self.tail = self.short - end
        if end - self.head < 3:
            raise ValueError(f"the {self.short} rounds do not repeat in the middle: use a longer experiment")

    def place(self, target: int, rounds: int) -> tuple[int, int]:
        """The round of a detector of an experiment of `rounds` rounds, and its place in it."""
        first, middle, _ = self.layout
        if target < first:
            return 0, target
        at, place = divmod(target - first, middle)
        if at + 1 >= rounds:                   # a last round larger than the ones between
            at, place = rounds - 2, target - first - (rounds - 2) * middle
        return at + 1, place

    def start(self, r: int, rounds: int) -> int:
        """The first detector of round r, or the number of detectors for r = rounds."""
        first, middle, last = self.layout
        if r == 0:
            return 0
        return first + (r - 1) * middle if r < rounds else first + (rounds - 2) * middle + last

    def kind(self, r: int, rounds: int) -> int:
        """The round of the short experiment that round r of one of `rounds` rounds repeats."""
        if r < self.head:
            return r
        if r >= rounds - self.tail:
            return self.short - (rounds - r)
        return self.head

    def items(self, begin: int, end: int, rounds: int):
        """(round, value, vectors) of the items that start in rounds [begin, end), as `groups` holds them."""
        if rounds < self.head + self.tail + 1:
            raise ValueError(f"at least {self.head + self.tail + 1} rounds are needed, not {rounds}")
        for r in range(begin, end):
            for value, vectors in self.groups[self.kind(r, rounds)]:
                yield r, value, vectors


def edge_rounds(compiled, layout: tuple[int, int, int], *, preserve_order: bool = False) -> Rounds:
    """
    The repeated graph of a compiled decoder. For union-find, `preserve_order` also
    repeats the incident edge order at each detector, which decides growth ties.
    """
    nd = compiled.num_detectors
    if isinstance(compiled, CompiledUnionFind):
        ends = [dict(zip(dets, coefs)) for dets, coefs in zip(compiled.edge_dets, compiled.edge_coefs)]
        values = compiled.edge_prob.tolist()
    else:
        columns = (compiled.edge_u, compiled.edge_cu, compiled.edge_v, compiled.edge_cv)
        ends = [{u: cu, v: cv} if v >= 0 else {u: cu}
                for u, cu, v, cv in zip(*(np.asarray(c).tolist() for c in columns))]
        values = compiled.edge_weight.tolist()
    rows = np.asarray(compiled.edge_obs, dtype=np.int64)
    observables = rows.reshape(len(ends), compiled.num_observables).tolist()
    graph = Rounds(((value, [{**end, **{nd + o: c for o, c in enumerate(row) if c}}])
                    for value, end, row in zip(values, ends, observables)), layout, nd)
    if preserve_order and isinstance(compiled, CompiledUnionFind):
        # At a detector, describe each incident edge relative to that detector.
        # The first and last rounds can have different orders even if the edges repeat.
        ranks = [{tuple((t - i, c) for t, c in sorted(ends[e].items())): k
                  for k, e in enumerate(incident)} for i, incident in enumerate(compiled._det_edges)]
        n = graph.short
        graph.incident = [ranks[graph.start(r, n):graph.start(r + 1, n)] for r in range(n)]
        mid = n // 2
        for r, order in enumerate(graph.incident):
            if order != graph.incident[mid]:
                if r < mid:
                    graph.head = max(graph.head, r + 1)
                else:
                    graph.tail = max(graph.tail, n - r)
        if n - graph.head - graph.tail < 3:
            raise ValueError("incident edge order does not repeat, use a longer experiment")
    return graph


def _in_growth_order(edges, kept, begin, end, rounds):
    """Restore the order of edges that can compete at a detector, including at a cut."""
    ranks = [row for r in range(begin, end) for row in edges.incident[edges.kind(r, rounds)]]
    incident = [[] for _ in ranks]
    for k, (_, _, inside, full, _) in enumerate(kept):
        for t, _ in inside:
            # Identify an edge by its uncut endpoints, even at the right boundary.
            key = tuple((u - t, c) for u, c in full)
            incident[t].append((ranks[t][key], k))
    order = TopologicalSorter()
    for row in incident:
        previous = ()
        for _, k in sorted(row):
            order.add(k, *previous)
            previous = (k,)
    try:
        return [kept[k] for k in order.static_order()]
    except CycleError as exc:
        raise ValueError("inconsistent incident edge orders in repeated graph") from exc


def _all_reach_boundary(kept, width):
    """Whether every detector has a path to a real or a cut boundary."""
    neighbours = [[] for _ in range(width)]
    stack = []
    for _, _, inside, _, _ in kept:
        u = inside[0][0]
        if len(inside) == 1:
            stack.append(u)
        else:
            v = inside[1][0]
            neighbours[u].append(v)
            neighbours[v].append(u)
    reached = bytearray(width)
    while stack:
        u = stack.pop()
        if not reached[u]:
            reached[u] = 1
            stack.extend(neighbours[u])
    return all(reached)


class _Window:
    """The decoder of rounds [begin, end), and what its edges do outside the window."""

    def __init__(self, like, edges: Rounds, begin: int, end: int, rounds: int, keep: int | None = None):
        offset, stop = edges.start(begin, rounds), edges.start(end, rounds)
        self.width = stop - offset
        # The original line-by-line decoder always uses the default tie breaking.
        whole = keep is None
        if whole:
            keep = end - begin
        self.cut = edges.start(begin + keep, rounds) - offset
        no = like.num_observables
        matching = isinstance(like, CompiledMatchingDecoder)
        found = defaultdict(list)
        for r, value, (vector,) in edges.items(begin, end, rounds):
            full = [(edges.start(r + dt, rounds) + at - offset, c) for dt, at, c in vector if dt is not None]
            if matching and len(full) > 2:
                raise ValueError("matching requires edges with at most two detectors")
            inside = [(t, c) for t, c in full if t < self.width]
            row = [0] * no
            for dt, o, c in vector:
                if dt is None:
                    if not 0 <= o < no:
                        raise ValueError("the graph refers to an unknown observable")
                    row[o] = c
            found[tuple(t for t, _ in inside)].append((value, r - begin, inside, full, row))
        # Edges that the end of the window cut to the same detectors become one.
        kept, values = [], []
        if not matching and edges.incident is not None:
            # Merge equal cut edges in growth order. Replacing an edge by a
            # likelier one must keep the first edge's position at each detector.
            candidates = [edge for group in found.values() for edge in group]
            ordered = _in_growth_order(edges, candidates, begin, end, rounds)
            unique = {}
            for edge in ordered:
                key = tuple(edge[2])  # the first coefficient is normalized to one
                previous = unique.get(key)
                if previous is None or (previous[4] != edge[4] and edge[0] > previous[0]):
                    unique[key] = edge
            kept = list(unique.values())
            values = [edge[0] for edge in kept]
            found.clear()
        for _, same in sorted(found.items()):
            if matching:                       # the values are weights, log((1 - t) / t)
                kept.append(min(same, key=lambda edge: edge[0]))
                miss = math.prod(1.0 / (1.0 + math.exp(-edge[0])) for edge in same) if len(same) > 1 else None
                if miss == 1.0:
                    # Very rare faults can round every factor above to one.
                    log_miss = -sum(math.log1p(math.exp(-edge[0])) for edge in same)
                    values.append(log_miss - math.log(-math.expm1(log_miss)) if log_miss else kept[-1][0])
                else:
                    values.append(same[0][0] if miss is None else max(0.0, math.log(miss / (1.0 - miss))))
            else:
                best = {}
                for edge in same:              # the same detectors may keep several ratios of coefficients
                    scale = pow(edge[2][0][1], -1, like.dimension)
                    ratio = tuple(c * scale % like.dimension for _, c in edge[2])
                    if ratio not in best or edge[0] > best[ratio][0]:
                        best[ratio] = edge
                kept.extend(best.values())
                values.extend(edge[0] for edge in best.values())
        # The contributions of the committed edges are linear in their powers. Make
        # each detector they can change beyond the cut an extra observable. The ordinary
        # batch decoder now gives both the prediction and the next window's corrections,
        # without reconstructing the list of chosen edges for each shot.
        crossing = sorted({t for _, r, _, full, _ in kept if r < keep for t, _ in full if t >= self.cut})
        self.carry = np.asarray(crossing, dtype=np.int64) - self.cut
        self.carry_width = crossing[-1] + 1 - self.cut if crossing else 0
        column = {t: no + k for k, t in enumerate(crossing)}
        projected = np.zeros((len(kept), no + len(crossing)), dtype=np.int64)
        for k, (_, r, _, full, row) in enumerate(kept):
            if r < keep:
                projected[k, :no] = row
                for t, c in full:
                    if t >= self.cut:
                        projected[k, column[t]] = c
        common = {"dimension": like.dimension, "num_detectors": self.width,
                  "num_observables": projected.shape[1], "edge_obs": projected}
        self.check_cut = False
        if matching:
            def side(k, default, part):
                return np.array([edge[2][k][part] if len(edge[2]) > k else default for edge in kept], dtype=np.int64)
            self.decoder = CompiledMatchingDecoder(
                **common, edge_u=side(0, -1, 0), edge_cu=side(0, 0, 1), edge_v=side(1, -1, 0),
                edge_cv=side(1, 0, 1), edge_weight=np.array(values, dtype=np.float64),
                matching_passes=like.matching_passes, fast=whole and like.fast)
            # Binary matching clears every event if each component reaches a boundary.
            # At odd q a later lifting pass can leave a residual even after a match.
            self.check_cut = not whole and (like.dimension != 2 or not self.decoder._batch
                                            or not _all_reach_boundary(kept, self.width))
            self.repeated_binary = (not whole and not self.check_cut and 0 < self.width <= 8192
                                    and self.carry_width == len(self.carry) <= self.cut
                                    and self.decoder._num_nodes == self.width and self.decoder._matchable.all())
        else:
            self.decoder = CompiledUnionFind(
                **common, edge_dets=[tuple(t for t, _ in edge[2]) for edge in kept],
                edge_coefs=[tuple(c for _, c in edge[2]) for edge in kept],
                edge_prob=np.array(values, dtype=np.float64), max_cluster_cells=like.max_cluster_cells)

    def advance(self, run, detections, offset, count, out, carry) -> np.ndarray | None:
        """Fuse identical interior windows when their entire projection fits in a word."""
        decoder = self.decoder
        shots, no = out.shape
        nc = len(self.carry)
        # Every incoming correction must expire in this step. A dense
        # carry prefix lets its observable bits index the next row directly.
        if (not self.repeated_binary or not no or no + nc > 64 or carry.shape[1] != nc
                or decoder._certified is False or (decoder._near is None and decoder._certified is not None)
                or not decoder._certifies(count * shots, True, probe=False) or decoder._near is None):
            return None

        def fallback(packed):
            # The native solver leaves ambiguous paths to the very same graph
            # that resolves ties for a single window.
            return np.ascontiguousarray(decoder._predict_packed(packed), dtype=np.uint8)

        # Keep at most two MiB of packed fallback rows per tile.
        tile = min(16384, (2 << 20) // ((self.width + 7) // 8))
        following = np.empty((shots, nc), dtype=np.uint8)
        for start in range(0, shots, tile):
            part = slice(start, start + tile)
            first = np.ascontiguousarray(carry[part], dtype=np.uint8)
            state = run(decoder._near, detections[part], offset, self.cut, count, first, no, fallback)
            out[part] += state[:, :no]
            following[part] = state[:, no:]
        return following

    def checked_matching(self, block, retry):
        """Keep track of residuals the matching passes have not explained before the cut."""
        decoder = self.decoder
        rows = _residuals(block, decoder.dimension)
        result = np.zeros((len(block), decoder.num_observables), dtype=np.int64)
        if decoder._num_nodes and decoder.num_observables and len(block):
            decoder._match_and_lift(rows, result, decoder.matching_passes, refused=retry)
        retry |= rows[:, :self.cut].any(axis=1)
        return result


class WindowDecoder:
    """
    Decodes a memory experiment of any number of rounds in windows (see the module docstring).

    Args:
        compiled: The compiled matching or union-find decoder of a short experiment.
        layout: The number of detectors in its first round, in each round between, and in the last.
        commit: The rounds a window keeps, at least 1.
        buffer: The rounds a window looks ahead, at least one and at least the span of any edge.
        graph: Optional repeated edge graph with this layout. When supplied, only the decoder
            type, dimension, observables and settings are read from `compiled`.
        retry_unmatched: For matching, keep any shot with an unresolved event at a cut open
            until the end. True retries the whole graph. For pairs on closed forests, "left"
            first reopens one, two, four, ... preceding windows. Both can require the full
            graph. `last_retries` counts affected shots and `last_whole_retries` counts those
            needing the entire graph.
    """

    def __init__(self, compiled, layout: tuple[int, int, int], commit: int, buffer: int, *,
                 graph: Rounds | None = None, retry_unmatched: bool | str = False):
        self.like = compiled
        self.edges = edge_rounds(compiled, layout) if graph is None else graph
        if self.edges.layout != layout:
            raise ValueError("the graph and detector layout must agree")
        if commit < 1 or buffer < max(1, self.edges.span):
            raise ValueError(f"commit must be at least 1 and buffer at least {max(1, self.edges.span)}")
        self.commit, self.buffer = commit, buffer
        if retry_unmatched not in (False, True, "left"):
            raise ValueError('retry_unmatched must be False, True or "left"')
        self.retry_unmatched = retry_unmatched
        self.last_whole_retries = 0
        self.last_retries = 0
        self._windows = {}
        self._last_retry = None

    def rounds_of(self, num_detectors: int) -> int:
        first, middle, last = self.edges.layout
        between, odd = divmod(num_detectors - first - last, middle)
        if odd or between < 1:
            raise ValueError(f"{num_detectors} detectors are not rounds of {first}, {middle}, ..., {last}")
        return between + 2

    def whole(self, rounds: int):
        """The decoder of all rounds at once."""
        return _Window(self.like, self.edges, 0, rounds, rounds).decoder

    def window(self, begin: int, end: int, rounds: int) -> _Window:
        edges = self.edges
        key = (tuple(edges.kind(r, rounds) for r in range(begin, end)), min(rounds - end, edges.span + 1), begin == 0)
        found = self._windows.get(key)
        if found is None:
            keep = self.commit if end < rounds else end - begin
            found = self._windows[key] = _Window(self.like, edges, begin, end, rounds, keep)
        return found

    def decode_shots(self, detections: np.ndarray) -> np.ndarray:
        """Predictions for a (shots, num_detectors) batch, as the decoders' `decode_shots` gives them."""
        if detections.ndim != 2:
            raise ValueError("detections must have shape (shots, num_detectors)")
        rounds = self.rounds_of(detections.shape[1])
        q, edges = self.like.dimension, self.edges
        shots, no = detections.shape[0], self.like.num_observables
        out = np.zeros((shots, no), dtype=np.int64)
        carry = np.zeros((shots, 0), dtype=np.int64)
        retry = np.zeros(shots, dtype=bool) if self.retry_unmatched else None
        self.last_retries = self.last_whole_retries = 0
        scratch = None
        advance = None
        if (q == 2 and isinstance(self.like, CompiledMatchingDecoder) and shots
                and isinstance(detections, np.ndarray) and detections.dtype == np.uint8
                and detections.flags.c_contiguous):
            advance = getattr(sdim_native(), "_decode_match_windows", None)
        begin = 0
        while begin < rounds:
            end = min(begin + self.commit + self.buffer, rounds)
            window = self.window(begin, end, rounds)
            offset = edges.start(begin, rounds)
            if advance is not None and begin >= max(1, edges.head):
                # Only group equal window cache keys. Neither a different
                # endpoint layout nor a change in the right cut may enter.
                last = rounds - max(edges.tail, edges.span + 1)
                count = (last - end) // self.commit + 1
                if count >= 2:
                    following = window.advance(advance, detections, offset, count, out, carry)
                    if following is not None:
                        carry = following
                        begin += count * self.commit
                        continue
            block = detections[:, offset:offset + window.width]
            n = carry.shape[1]
            if q == 2 and block.dtype.kind in "biu":
                # Only the low bit matters. Never modify a slice of the caller's array.
                if n:
                    if scratch is None or scratch.shape != block.shape:
                        scratch = np.empty(block.shape, dtype=np.uint8)
                    np.bitwise_xor(block[:, :n], carry, out=scratch[:, :n], dtype=np.uint8, casting="unsafe")
                    scratch[:, n:] = block[:, n:]
                    block = scratch
            elif n or (block.dtype.kind == "u" and block.dtype.itemsize == 8):
                if block.dtype.kind == "u" and block.dtype.itemsize == 8:
                    block = np.remainder(block, np.uint64(q), order="C").view(np.int64)
                else:
                    block = np.array(block, dtype=np.int64, order="C")
                    block[:, :n] %= q
                block[:, :n] -= carry
            if retry is not None and window.check_cut and (begin or end < rounds):
                result = window.checked_matching(block, retry)
            else:
                result = window.decoder.decode_shots(block)
            out += result[:, :no]
            if end == rounds:
                break
            # An earlier correction can survive several cuts when commit < span.
            left = carry[:, window.cut:]
            width = window.carry_width
            if not left.shape[1] and width == window.carry.size:
                carry = result[:, no:]
            else:
                carry = np.zeros((shots, max(width, left.shape[1])), dtype=np.int64)
                carry[:, :left.shape[1]] = left
                carry[:, window.carry] += result[:, no:]
                if left.shape[1]:
                    carry %= q
            begin += self.commit

        self._last_retry = retry.copy() if retry is not None else None
        if retry is not None and retry.any():
            self.last_retries = int(retry.sum())
            if self.retry_unmatched == "left" and _closed_forest(edges, rounds, q):
                self._reopen(detections, rounds, begin, out, retry)
            if retry.any():
                self.last_whole_retries = int(retry.sum())
                original = detections[retry]
                if original.dtype.kind == "u" and original.dtype.itemsize == 8:
                    original = np.remainder(original, np.uint64(q)).view(np.int64)
                out[retry] = self.whole(rounds).decode_shots(original)
        return out % q

    def _reopen(self, detections, rounds, begin, out, retry):
        """Try successively larger suffixes, discarding their graphs after each attempt."""
        # On a closed forest a pair has at most one path. Once both original
        # events are present and cleared, no earlier cut can change that path.
        # A second bridge, a boundary or more events invalidate this argument.
        candidates = np.array([i for i in np.flatnonzero(retry)
                               if np.count_nonzero(detections[i]) == 2], dtype=np.intp)
        span = self.commit
        while len(candidates) and begin > span:
            left = begin - span
            offset = self.edges.start(left, rounds)
            rows = np.array([i for i in candidates if not detections[i, :offset].any()], dtype=np.intp)
            if len(rows):
                block = detections[rows, offset:]
                if block.dtype.kind == "u" and block.dtype.itemsize == 8:
                    block = np.remainder(block, np.uint64(self.like.dimension)).view(np.int64)
                window = _Window(self.like, self.edges, left, rounds, rounds, rounds - left)
                unresolved = np.zeros(len(rows), dtype=bool)
                result = window.checked_matching(block, unresolved)
                out[rows[~unresolved]] = result[~unresolved]
                retry[rows] = unresolved
                candidates = candidates[retry[candidates]]
            span *= 2


def _closed_forest(edges: Rounds, rounds: int, q: int) -> bool:
    """Check for acyclic, boundary-free graphs using space only for the active cut."""
    parent = {}

    def root(v):
        while v != parent[v]:
            parent[v] = parent[parent[v]]
            v = parent[v]
        return v

    for r in range(rounds):
        for weight, (vector,) in edges.groups[edges.kind(r, rounds)]:
            pair = [(edges.start(r + dt, rounds) + at, c)
                    for dt, at, c in vector if dt is not None]
            if len(pair) != 2 or not 0 < weight <= _MAX_EDGE_WEIGHT:
                return False
            (u, cu), (v, cv) = pair
            if cu != 1 or cv != q - 1:
                return False
            parent.setdefault(u, u)
            parent.setdefault(v, v)
            a, b = root(u), root(v)
            if a == b:
                return False
            parent[b] = a
        # Contract forgotten vertices. Keep only the equivalence classes of
        # vertices that later rounds can touch, with new roots inside the cut.
        cut = edges.start(r + 1, rounds)
        seen = {}
        parent = {v: seen.setdefault(root(v), v) for v in parent if v >= cut}
    return True
