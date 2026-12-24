"""
Decoding on the graph of a few passes (`shepherd.decoders._folded`) against the decoder of the whole
graph: the same predictions on codes and on random periodic graphs, with dense spots across the
windows, clusters longer than the short graph, and observables that cross every pass.
"""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("sdim.dem")
import shepherd.decoders.union_find as uf  # noqa: E402
from shepherd.decoders import _folded  # noqa: E402
from shepherd.decoders._folded import FoldedUnionFind, NotFolded, find_period, union_find_edges  # noqa: E402
from shepherd.decoders._jit import sdim_native  # noqa: E402
from shepherd.decoders.union_find import CompiledUnionFind  # noqa: E402

pytestmark = pytest.mark.skipif(not hasattr(sdim_native(), "decode_growth_folded"),
                                reason="sdim._native without decode_growth_folded")

PRIMES = (2, 3, 5, 7, 65537, 2147483629)


class RandomPeriods:
    """
    A random graph of a head, equal passes and a tail. `span` is the most passes that an edge reaches
    over. The boundary is in the head and the tail only, or at some detectors of every pass.
    """

    def __init__(self, rng, q, detectors, span=1, boundary=0.0, balanced=True, observables=2, edges=None):
        self.q, self.s, self.span, self.observables = q, detectors, span, observables
        self.head, self.tail = int(rng.integers(0, 5)), int(rng.integers(0, 5))
        self.factor = rng.integers(1, q, size=detectors) if balanced else None
        count = 2 * detectors + 1 if edges is None else edges
        # Every detector joins the same one of the next pass, so that a pass is connected to the next.
        ends = [((0, a), (1, a)) for a in range(detectors)]
        for _ in range(count):
            a, b = int(rng.integers(detectors)), int(rng.integers(detectors))
            far = int(rng.integers(0, span + 1))
            if (0, a) != (far, b):
                ends.append(((0, a), (far, b)))
        ends = [ends[i] for i in rng.permutation(len(ends))]
        self.body = [(e, self._coefficients(rng, e), rng.integers(0, q, size=observables)) for e in ends]
        for a in range(detectors):
            if rng.random() < boundary:
                e = ((0, a),)
                self.body.append((e, (int(rng.integers(1, q)),), rng.integers(0, q, size=observables)))
        self.rng_ends = [(int(rng.integers(1, q)), int(rng.integers(1, q)), rng.integers(0, q, size=observables))
                         for _ in range(self.head + self.tail + 2)]

    def _coefficients(self, rng, ends):
        a = int(rng.integers(1, self.q))
        if self.factor is None:
            return a, int(rng.integers(1, self.q))
        u, v = ends[0][1], ends[1][1]
        return a, -a * int(self.factor[u]) * pow(int(self.factor[v]), -1, self.q) % self.q

    def compiled(self, passes):
        dets, coefs, obs = [], [], []
        size = self.head + passes * self.s + self.tail

        def add(ends, c, o):
            order = np.argsort(ends)
            dets.append(tuple(ends[i] for i in order))
            coefs.append(tuple(c[i] for i in order))
            obs.append(o)

        for i in range(self.head):
            c, d, o = self.rng_ends[i]
            add((i, self.head + i % self.s), (c, d), o)
        c, _, o = self.rng_ends[-2]
        add((0,), (c,), o)
        for r in range(passes):
            for ends, c, o in self.body:
                at = [self.head + (r + dr) * self.s + a for dr, a in ends]
                if at[-1] < self.head + passes * self.s:
                    add(tuple(at), c, o)
        for i in range(self.tail):
            c, d, o = self.rng_ends[self.head + i]
            add((size - self.tail + i, size - self.tail - 1 - i % self.s), (c, d), o)
        c, _, o = self.rng_ends[-1]
        add((size - 1,), (c,), o)
        return CompiledUnionFind(dimension=self.q, num_detectors=size, num_observables=self.observables,
                                 edge_dets=dets, edge_coefs=coefs, edge_obs=np.array(obs).reshape(-1, self.observables),
                                 edge_prob=np.full(len(dets), 0.01))


def syndromes(rng, compiled, shots, rate, spots=3):
    """Edges that fire at `rate`, and ten times as often in some dense spots."""
    q, nd, m = compiled.dimension, compiled.num_detectors, compiled.num_edges
    first = np.array([d[0] for d in compiled.edge_dets])
    det = np.zeros((shots, nd), dtype=np.int64)
    for s in range(shots):
        p = np.full(m, rate)
        for _ in range(spots):
            at = rng.integers(nd)
            p[np.abs(first - at) < max(4, nd // 20)] = min(0.5, 10 * rate)
        for e in np.flatnonzero(rng.random(m) < p):
            for t, c in zip(compiled.edge_dets[e], compiled.edge_coefs[e]):
                det[s, t] = (det[s, t] + int(rng.integers(1, q)) * c) % q
    return det


@pytest.mark.parametrize("q", PRIMES)
@pytest.mark.parametrize("balanced", [True, False])
def test_random_periods(q, balanced):
    rng = np.random.default_rng([q, balanced])
    back = 0
    for case in range(24):
        model = RandomPeriods(rng, q, int(rng.integers(1, 9)), span=int(rng.integers(1, 4)),
                              boundary=float(rng.choice([0, 0.3])), balanced=balanced,
                              edges=int(rng.integers(0, 12)))
        passes = int(rng.integers(30, 90))
        short = int(rng.integers(18, 26))
        whole = model.compiled(passes)
        folded = FoldedUnionFind(model.compiled, passes, short, margin=int(rng.integers(0, 3)))
        det = syndromes(rng, whole, 12, float(rng.choice([0.003, 0.01, 0.03])))
        np.testing.assert_array_equal(folded.decode_shots(det), whole.decode_shots(det), err_msg=f"case {case}")
        back += folded.last_counts[0]
    assert back > 0                    # clusters of two windows did meet


@pytest.mark.parametrize("q, case, size", [(5, 5, (6, 59, 17, 1)), (7, 4, (8, 89, 17, 2))])
def test_a_cluster_over_an_event_of_another(q, case, size):
    """
    Two models on which early versions of the kernel were wrong. At q = 7 it took a cluster for an old one
    because it had as many events and held all of their detectors. One of these events was not in it,
    the cluster had only grown over its detector.
    """
    rng = np.random.default_rng([q, True])
    for _ in range(case + 1):
        model = RandomPeriods(rng, q, int(rng.integers(1, 9)), span=int(rng.integers(1, 4)),
                              boundary=float(rng.choice([0, 0.3])), balanced=True, edges=int(rng.integers(0, 12)))
        passes, short = int(rng.integers(20, 90)), int(rng.integers(12, 18))
        whole = model.compiled(passes)
        margin = int(rng.integers(0, 3))
        det = syndromes(rng, whole, 12, float(rng.choice([0.003, 0.01, 0.03])))
    assert (model.s, passes, short, margin) == size
    folded = FoldedUnionFind(model.compiled, passes, short, margin=margin)
    np.testing.assert_array_equal(folded.decode_shots(det), whole.decode_shots(det))


def test_the_edges_of_more_passes():
    rng = np.random.default_rng(5)
    model = RandomPeriods(rng, 5, 6, span=2, boundary=0.3)
    short, longer = union_find_edges(model.compiled(9)), union_find_edges(model.compiled(10))
    period = find_period(short, longer)
    assert _folded._same(_folded.with_more_passes(short, period, 31), union_find_edges(model.compiled(40)))


def test_a_cluster_longer_than_the_short_graph():
    """A chain of events through every pass, which only the whole graph can hold, and one of half of them."""
    rng = np.random.default_rng(1)
    model = RandomPeriods(rng, 3, 4)
    whole = model.compiled(100)
    folded = FoldedUnionFind(model.compiled, 100, 10)
    det = np.zeros((4, whole.num_detectors), dtype=np.int64)
    det[0] = rng.integers(0, 3, size=det.shape[1])
    det[1, 100:300] = rng.integers(0, 3, size=200)
    det[2, 7], det[2, -9] = 1, 1
    det[3, 150] = 1
    np.testing.assert_array_equal(folded.decode_shots(det), whole.decode_shots(det))
    assert folded._levels[-1].passes == 100


@pytest.mark.parametrize("margin", [0, 1, 3, 5])
def test_predictions_do_not_depend_on_the_batch_or_the_windows(margin):
    rng = np.random.default_rng(3)
    model = RandomPeriods(rng, 3, 5, span=2)
    whole = model.compiled(80)
    det = syndromes(rng, whole, 40, 0.01)
    folded = FoldedUnionFind(model.compiled, 80, 16, margin=margin)
    expected = whole.decode_shots(det)
    np.testing.assert_array_equal(folded.decode_shots(det), expected)
    np.testing.assert_array_equal(folded.decode_shots(det), expected)
    np.testing.assert_array_equal(np.concatenate([folded.decode_shots(row[None]) for row in det]), expected)
    ptr, idx, val = sdim_native().fired_detectors(det, 3)
    np.testing.assert_array_equal(folded.decode_shots_sparse(ptr, idx, val), expected)


def test_a_model_that_does_not_repeat_is_refused():
    rng = np.random.default_rng(2)
    model = RandomPeriods(rng, 3, 4)

    def other(passes):
        found = model.compiled(passes)
        found.edge_prob = found.edge_prob * (1 + 1e-15 * passes)
        return found

    with pytest.raises(NotFolded):
        FoldedUnionFind(other, 50, 10)
    with pytest.raises(NotFolded):
        FoldedUnionFind(model.compiled, 10, 10)
    with pytest.raises(NotFolded):
        FoldedUnionFind(model.compiled, 50, 2)
