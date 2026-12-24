"""
Matching at q = 2 on the graph of a few passes (`FoldedMatching`) against the decoder of the whole
graph: equal predictions wherever the least weight belongs to one class of corrections, and
otherwise the prediction of some correction of least weight.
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

    def __init__(self, rng, detectors, span=1, boundary=0.3, weights="any", crossing=True, edges=6):
        self.s, self.head, self.tail = detectors, int(rng.integers(0, 5)), int(rng.integers(0, 5))
        self.crossing = crossing
        ends = {((0, a), (1, a)) for a in range(detectors)}
        for _ in range(edges):
            a, b, far = int(rng.integers(detectors)), int(rng.integers(detectors)), int(rng.integers(0, span + 1))
            if (0, a) != (far, b) and not (far == 0 and ((0, b), (0, a)) in ends):
                ends.add(((0, a), (far, b)))
        ends = sorted(ends) + [((0, a),) for a in range(detectors) if rng.random() < boundary]
        self.body = [(ends[i], self.weight(rng, weights), self.masks(rng)) for i in rng.permutation(len(ends))]
        self.ends = [(self.weight(rng, weights), self.masks(rng)) for _ in range(self.head + self.tail + 2)]

    @staticmethod
    def weight(rng, weights):
        return float(rng.uniform(2, 9)) if weights == "any" else float(rng.integers(1, weights + 1))

    def masks(self, rng):
        # With `crossing` an observable is the parity of edges in every pass.
        return rng.integers(0, 2, size=2) if self.crossing else np.zeros(2, dtype=np.int64)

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
        return matching.CompiledMatchingDecoder(
            dimension=2, num_detectors=size, num_observables=2, edge_u=u, edge_cu=np.ones_like(u), edge_v=v,
            edge_cv=(v >= 0).astype(np.int64), edge_obs=np.array([row[1] for row in merged.values()]), edge_weight=w)


def syndromes(rng, compiled, shots, rate, spots=3):
    """Edges that fire at `rate`, and ten times as often in some dense spots."""
    nd, u, v = compiled.num_detectors, compiled.edge_u, compiled.edge_v
    det = np.zeros((shots, nd + 1), dtype=np.int64)
    for s in range(shots):
        p = np.full(u.size, rate)
        for _ in range(spots):
            p[np.abs(u - rng.integers(nd)) < max(4, nd // 20)] = min(0.5, 10 * rate)
        fired = np.flatnonzero(rng.random(u.size) < p)
        np.add.at(det[s], u[fired], 1)
        np.add.at(det[s], v[fired], 1)
    return det[:, :nd] % 2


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


def random_case(rng, weights):
    while True:
        model = Periods(rng, int(rng.integers(1, 9)), span=int(rng.integers(1, 4)), weights=weights,
                        boundary=float(rng.choice([0, 0.1, 0.4])), edges=int(rng.integers(0, 12)))
        passes = int(rng.integers(30, 90))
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
