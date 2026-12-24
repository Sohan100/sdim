"""
Matching on the graph of a few passes (`FoldedMatching`) against the decoder of the whole
graph: equal predictions wherever the least weight belongs to one class of corrections, and
otherwise the prediction of some correction of least weight. At q > 2, where the matched edges matter
themselves, the matchings of the parts of a shot have the weight of the whole graph's matching together.
"""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("sdim.dem")
from shepherd.decoders import pymatching_binarized_qudit_syndromes as matching  # noqa: E402
from shepherd.decoders._folded import FoldedMatching, NotFolded, _match_tables  # noqa: E402
from shepherd.decoders._jit import sdim_native  # noqa: E402

pytestmark = pytest.mark.skipif(not hasattr(sdim_native(), "decode_match_folded"),
                                reason="sdim._native without decode_match_folded")


class Periods:
    """
    A random graph of a head, equal passes and a tail. An edge reaches over at most `span` passes.
    `weights`: "any", or the number of different weights, which gives ties.
    """

    def __init__(self, rng, detectors, span=1, boundary=0.3, weights="any", crossing=True, edges=6, q=2):
        self.q = q
        self.s, self.head, self.tail = detectors, int(rng.integers(0, 5)), int(rng.integers(0, 5))
        self.crossing = crossing
        ends = {((0, a), (1, a)) for a in range(detectors)}
        for _ in range(edges):
            a, b, far = int(rng.integers(detectors)), int(rng.integers(detectors)), int(rng.integers(0, span + 1))
            if (0, a) != (far, b) and not (far == 0 and ((0, b), (0, a)) in ends):
                ends.add(((0, a), (far, b)))
        ends = sorted(ends) + [((0, a),) for a in range(detectors) if rng.random() < boundary]
        self.body = [(ends[i], self.weight(rng, weights), self.row(rng)) for i in rng.permutation(len(ends))]
        self.ends = [(self.weight(rng, weights), self.row(rng)) for _ in range(self.head + self.tail + 2)]

    @staticmethod
    def weight(rng, weights):
        return float(rng.uniform(2, 9)) if weights == "any" else float(rng.integers(1, weights + 1))

    def row(self, rng):
        """The two coefficients of an edge, then its two observables, which cross every pass or are 0."""
        top = self.q if self.crossing else 1
        return np.concatenate([rng.integers(1, self.q, size=2), rng.integers(0, top, size=2)])

    def compiled(self, passes, nudge=None):
        head, s = self.head, self.s
        size = head + passes * s + self.tail
        rows = [((i, head + i % s), *self.ends[i]) for i in range(head)] + [((0,), *self.ends[-2])]
        for r in range(passes):
            for ends, w, o in self.body:
                at = [head + (r + dr) * s + a for dr, a in ends]
                if at[-1] < head + passes * s:
                    rows.append((tuple(at), w, o))
        rows += [((size - self.tail + i, size - self.tail - 1 - i % s), *self.ends[head + i]) for i in range(self.tail)]
        rows += [((size - 1,), *self.ends[-1])]
        merged = {}
        for ends, w, o in rows:
            merged.setdefault(tuple(sorted(ends)), (w, o))
        u = np.array([ends[0] for ends in merged], dtype=np.int64)
        v = np.array([ends[1] if len(ends) > 1 else -1 for ends in merged], dtype=np.int64)
        w = np.array([row[0] for row in merged.values()])
        if nudge is not None:
            w = w + nudge.uniform(0, 1e-3, size=w.size)
        rest = np.array([row[1] for row in merged.values()])
        return matching.CompiledMatchingDecoder(
            dimension=self.q, num_detectors=size, num_observables=2, edge_u=u, edge_cu=rest[:, 0], edge_v=v,
            edge_cv=np.where(v >= 0, rest[:, 1], 0), edge_obs=rest[:, 2:], edge_weight=w)


def syndromes(rng, compiled, shots, rate, spots=3):
    """Edges that fire at `rate`, and ten times as often in some dense spots."""
    nd, u, v = compiled.num_detectors, compiled.edge_u, compiled.edge_v
    det = np.zeros((shots, nd + 1), dtype=np.int64)
    for s in range(shots):
        p = np.full(u.size, rate)
        for _ in range(spots):
            p[np.abs(u - rng.integers(nd)) < max(4, nd // 20)] = min(0.5, 10 * rate)
        fired = np.flatnonzero(rng.random(u.size) < p)
        power = rng.integers(1, compiled.dimension, size=fired.size)
        np.add.at(det[s], u[fired], power * compiled.edge_cu[fired] % compiled.dimension)
        np.add.at(det[s], v[fired], power * compiled.edge_cv[fired] % compiled.dimension)
    return det[:, :nd] % compiled.dimension


def proven(compiled, det):
    """The shots where the exact kernel proves on the whole graph that one class has the least weight."""
    tables = _match_tables(compiled)
    n = compiled._num_nodes
    ptr, idx, _ = sdim_native().fired_detectors(np.ascontiguousarray(det[:, :n] * compiled._matchable), 2)
    rest = np.empty(len(det), dtype=np.int64)
    left = sdim_native().decode_match_sparse(tables, ptr, idx, np.empty((len(det), (n + 7) // 8), dtype=np.uint8),
                                             np.zeros((len(det), 2), dtype=np.int64), rest)
    out = np.ones(len(det), dtype=bool)
    out[rest[:left]] = False
    return out


def random_case(rng, weights, q=2):
    while True:
        model = Periods(rng, int(rng.integers(1, 9)), span=int(rng.integers(1, 4)), weights=weights,
                        boundary=float(rng.choice([0, 0.1, 0.4, 1, 1])), edges=int(rng.integers(0, 12)), q=q)
        # PyMatching does not return when an event is more than about 64 of the heaviest edges away
        # from every partner, so only a model with a boundary everywhere may be long.
        bounded = sum(len(ends) == 1 for ends, _, _ in model.body) == model.s
        passes = int(rng.integers(30, 90 if bounded else 45))
        try:
            folded = FoldedMatching(model.compiled, passes, int(rng.integers(20, 28)), margin=int(rng.integers(0, 4)))
        except NotFolded:              # the kernel's tables do not take distances above 2**30
            continue
        whole = model.compiled(passes)
        return model, passes, whole, folded, syndromes(rng, whole, 12, float(rng.choice([0.003, 0.01, 0.03])))


@pytest.mark.parametrize("seed", range(6))
def test_random_periods(seed):
    rng = np.random.default_rng([7, seed])
    back = 0
    for case in range(16):
        _, _, whole, folded, det = random_case(rng, "any")
        np.testing.assert_array_equal(folded.decode_shots(det), whole.decode_shots(det), err_msg=f"case {case}")
        back += folded.last_counts[0]
    assert back > 0                    # parts of two windows did meet


@pytest.mark.parametrize("seed", range(6))
def test_ties(seed):
    rng = np.random.default_rng([8, seed])
    ties = 0
    for case in range(8):
        model, passes, whole, folded, det = random_case(rng, int(rng.integers(1, 5)))
        got, want, one = folded.decode_shots(det), whole.decode_shots(det), proven(whole, det)
        np.testing.assert_array_equal(got[one], want[one], err_msg=f"case {case}")
        ties += np.count_nonzero(~one)
        left = np.flatnonzero((got != want).any(axis=1))
        for _ in range(200):           # a tie broken at random gives a correction of least weight
            if not left.size:
                break
            left = left[(model.compiled(passes, nudge=rng).decode_shots(det[left]) != got[left]).any(axis=1)]
        assert not left.size, f"case {case}: {left}"
        # Alone, in another order or among others, a row keeps its prediction.
        order = rng.permutation(len(det))
        np.testing.assert_array_equal(folded.decode_shots(det[order]), got[order])
        np.testing.assert_array_equal(np.concatenate([folded.decode_shots(row[None]) for row in det]), got)
    assert ties > 0


def matched_weight(weights, events, call) -> float:
    pairs = np.sort(np.asarray(call(events)).reshape(-1, 2), axis=1)
    return sum(weights[u, v] for u, v in pairs.tolist())


def weight_of_pairs(compiled) -> dict:
    ends = np.sort(np.stack([compiled.edge_u, compiled.edge_v], axis=1), axis=1)
    return {(u, v): w for (u, v), w in zip(ends.tolist(), compiled.edge_weight.tolist())}


@pytest.mark.parametrize("q", (3, 5, 2147483629))
def test_lifted(q):
    """
    Edges of the same kind in other passes have one weight, so even random weights leave ties, and the
    order in which PyMatching lists the edges of a tree decides which detector keeps its residual.
    """
    rng = np.random.default_rng([9, q])
    shots = differ = 0
    for case in range(24):
        _, _, whole, folded, det = random_case(rng, "any", q)
        got, want = folded.decode_shots(det), whole.decode_shots(det)
        order = rng.permutation(len(det))
        np.testing.assert_array_equal(folded.decode_shots(det[order]), got[order])
        shots += len(det)
        differ += np.count_nonzero((got != want).any(axis=1))
        rows = sdim_native().fired_detectors(det, q)
        _, left, _, parts, _ = folded._parts(*rows, True)
        total = np.zeros(len(det))
        for compiled, passes, row, _, part_ptr, part_det, _ in parts:
            # Heavy parts are matched with rounded weights. These are the true ones of the same edges.
            true = next((level.compiled for level in folded._levels if level.passes == passes), compiled)
            weights, call = weight_of_pairs(true), matching._edges_call(compiled._matching)
            for i, s in enumerate(row.tolist()):
                total[s] += matched_weight(weights, part_det[part_ptr[i]:part_ptr[i + 1]], call)
        weights, call = weight_of_pairs(whole), matching._edges_call(whole._matching)
        for s in np.setdiff1d(np.arange(len(det)), left).tolist():
            events = np.flatnonzero(det[s, :whole._num_nodes] * whole._matchable)
            if events.size:
                assert total[s] == pytest.approx(matched_weight(weights, events, call), abs=1e-4), (case, s)
    assert differ < 0.1 * shots
