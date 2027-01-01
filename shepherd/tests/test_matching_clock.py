"""Shots on which a region of PyMatching would grow past the limit of its 32-bit times (`_clock`)."""

import os
import signal
import subprocess
import sys

import numpy as np
import pytest

pytest.importorskip("pymatching")

from sdim.dem import DetectorErrorModel, ErrorMechanism

from sdim import _backend
from shepherd.decoder import Decoder
from shepherd.decoders import _clock, _threads
from shepherd.decoders import pymatching_binarized_qudit_syndromes as matching

NAMES = ("pymatching", "pymatching_keppens")


@pytest.fixture(autouse=True)
def no_hang():
    """A call that does not return ends the process, since PyMatching does not listen to signals."""
    if not hasattr(signal, "SIGALRM"):
        yield
        return
    before = signal.signal(signal.SIGALRM, signal.SIG_DFL)
    signal.alarm(100)
    yield
    signal.alarm(0)
    signal.signal(signal.SIGALRM, before)


def chain(n, ends, weight=1.1, q=2, ring=False, passes=4):
    """
    A chain of n detectors, with a boundary edge at the first `ends` of its two ends, or a closed one.
    Observable k is moved by edge k of the first three, observable 3 by the boundary edges.
    """
    w = np.broadcast_to(np.asarray(weight, dtype=float), (n + 2,))
    u, v, size = list(range(n - 1)), list(range(1, n)), list(w[:n - 1])
    if ring:
        u, v, size = u + [n - 1], v + [0], size + [w[n - 1]]
    for x in (0, n - 1)[:ends]:
        u, v, size = u + [x], v + [-1], size + [w[n]]
    obs = np.zeros((len(u), 4), dtype=np.int64)
    obs[np.arange(3), np.arange(3)] = 1
    obs[np.array(v) < 0, 3] = 1
    one = np.ones(len(u), dtype=np.int64)
    return matching.CompiledMatchingDecoder(
        dimension=q, num_detectors=n, num_observables=4, edge_u=np.array(u, dtype=np.int64), edge_cu=one,
        edge_v=np.array(v, dtype=np.int64), edge_cv=(q - 1) * one, edge_obs=obs, edge_weight=np.array(size),
        matching_passes=passes)


def shot(n, events, values=None):
    det = np.zeros((1, n), dtype=np.int64)
    det[0, list(events)] = 1 if values is None else values
    return det


def test_ordinary_graphs_have_no_guard():
    for made in (chain(60, 1), chain(120, 2), chain(60, 0), chain(60, 0, ring=True), chain(5000, 1, weight=2.0)):
        made.decode_shots(np.ones((2, made.num_detectors), dtype=np.int64))
        assert made._guard() is False


@pytest.mark.parametrize("q", (2, 3))
@pytest.mark.parametrize("weight", (1.1, 5.7, 4.59511985013459, 0.1, 1.0, 6.0))
def test_an_event_far_from_the_boundary(q, weight):
    """An event k edges from the boundary, on both sides of PyMatching's last returning case at 65."""
    made = chain(400, 1, weight, q)
    for k in (1, 2, 50, 64, 65, 66, 68, 100, 170, 400):
        got = made.decode_shots(shot(400, [k - 1]))
        want = np.array([[k > 1, k > 2, k > 3, True]])
        assert np.array_equal(got % q > 0, want), (k, got)


@pytest.mark.parametrize("sizes", ("equal", "one lower", "low and high"))
@pytest.mark.parametrize("q", (2, 3))
def test_chains_around_the_limit(q, sizes):
    """The cases of the last returning and the first hanging sizes, and longer ones."""
    for n in (64, 65, 66, 67, 87, 88, 129, 131, 171, 173, 400):
        weight = np.full(n + 2, 1.1)
        if sizes == "one lower":
            weight[n // 2] -= 1.1 / 2 ** 24
        elif sizes == "low and high":
            weight[::2] = 0.5
        for ends in (1, 2):
            made = chain(n, ends, weight, q)
            # One event in the middle, whose shorter way ends at the first detector.
            x = n // 2 - 1 if ends == 2 else n - 1
            got = made.decode_shots(shot(n, [x]))
            assert got[0, 3] % q != 0 and got[0, 0] % q != 0, (n, ends)


@pytest.mark.parametrize("q", (2, 3))
def test_closed_chains(q):
    for n in (100, 130, 131, 135, 145, 262, 264, 300, 1000):
        made = chain(n, 0, q=q, ring=True)
        # Two events with an opposite value. The shorter way holds the first three edges.
        a, b = 0, n // 2 - 1
        got = made.decode_shots(shot(n, [a, b], [1, q - 1]))
        assert (got[0, :3] % q != 0).all(), n
        # An odd number of events has no matching, which predicts no shift.
        for events in ([5], [n // 2 - 1, n // 2, n // 2 + 1]):
            assert not made.decode_shots(shot(n, events)).any()


def test_a_refused_shot_leaves_the_others_of_its_block():
    n = 400
    made, short = chain(n, 0, ring=True), chain(60, 0, ring=True)
    det = np.concatenate([shot(n, [5]), shot(n, [0, 1]), shot(n, [0, 199]), shot(n, [])])
    want = np.array([[0, 0, 0, 0], [1, 0, 0, 0], [1, 1, 1, 0], [0, 0, 0, 0]])
    assert np.array_equal(made.decode_shots(det), want)
    small = np.concatenate([shot(60, [5]), shot(60, [0, 1]), shot(60, [0, 29]), shot(60, [])])
    assert np.array_equal(short.decode_shots(small), want)


def grid(length, q, equal=False, width=6, closed=False):
    """A strip with random weights, with boundaries at its two narrow sides or without any."""
    rng = np.random.default_rng(3)
    at = np.arange(length * width, dtype=np.int64).reshape(length, width)
    u, v = [at[:, :-1].ravel(), at[:-1].ravel()], [at[:, 1:].ravel(), at[1:].ravel()]
    if not closed:
        u, v = u + [at[0], at[-1]], v + [np.full(2 * width, -1)]
    u, v = np.concatenate(u), np.concatenate(v)
    one = np.ones(len(u), dtype=np.int64)
    weight = np.full(len(u), 1.1) if equal else rng.uniform(3, 7, len(u))
    obs = rng.integers(0, q, (len(u), 2)) * (rng.random((len(u), 1)) < 0.3)
    return matching.CompiledMatchingDecoder(
        dimension=q, num_detectors=length * width, num_observables=2, edge_u=u, edge_cu=one, edge_v=v,
        edge_cv=(q - 1) * one, edge_obs=obs, edge_weight=weight)


def noise(made, shots, rate, seed):
    rng = np.random.default_rng(seed)
    power = (rng.random((shots, len(made.edge_u))) < rate) * rng.integers(1, made.dimension, (shots, len(made.edge_u)))
    out = np.zeros((shots, made.num_detectors + 1), dtype=np.int64)
    for i in range(shots):
        np.add.at(out[i], made.edge_u, power[i] * made.edge_cu)
        np.add.at(out[i], np.where(made.edge_v < 0, made.num_detectors, made.edge_v), power[i] * made.edge_cv)
    return out[:, :-1] % made.dimension


@pytest.mark.parametrize("closed", (False, True))
@pytest.mark.parametrize("equal", (False, True))
@pytest.mark.parametrize("q", (2, 3, 5))
def test_predictions_below_the_limit_do_not_change(q, equal, closed):
    """Shots with a guard against the same decoder without one, where every call stays below the limit."""
    made, plain = grid(300, q, equal, closed=closed), grid(300, q, equal, closed=closed)
    guard = made._guard()
    assert guard and not guard.parity_only
    plain._clock = False
    det = noise(made, 300, 0.01, 7)
    kinds = guard.rows(det != 0)[0]
    # q > 2 has later passes, whose events need not stay below the limit.
    det = det[kinds == _clock.RETURNS]
    assert len(det) > 100
    if q > 2:
        made.matching_passes = plain.matching_passes = 1
    want = plain.decode_shots(det)
    assert np.array_equal(made.decode_shots(det), want)
    for i in range(0, 60, 7):
        assert np.array_equal(made.decode_shots(det[i:i + 1]), want[i:i + 1])


@pytest.mark.parametrize("q", (2, 3))
def test_the_second_and_third_graph(q):
    """A shot past the limit gets a matching of the least weight up to the rounding."""
    made = grid(400, q)
    guard, weight = made._guard(), made.edge_weight
    rng = np.random.default_rng(1)
    import networkx as nx
    graph = nx.Graph()
    graph.add_weighted_edges_from((u, v, w) for u, v, w in
                                  zip(made.edge_u.tolist(), made.edge_v.tolist(), weight.tolist()))
    seen = 0
    for _ in range(12):
        x = np.sort(rng.choice(np.arange(900, 1500), 2, replace=False))
        assert guard.kind(x) in (_clock.RETURNS, _clock.PAST)
        if guard.kind(x) == _clock.PAST:
            seen += 1
        far = nx.single_source_dijkstra_path_length(graph, -1)
        both = nx.dijkstra_path_length(nx.subgraph_view(graph, filter_node=lambda a: a != -1), int(x[0]), int(x[1]))
        least = min(far[int(x[0])] + far[int(x[1])], both)
        got = weight[guard._numbers(guard.edges_past(x))].sum()
        assert abs(got - least) < 1e-3
    far = [int(a) for a in (6 * 200 + 2,)]
    assert guard.kind(np.array(far)) == _clock.PAST


@pytest.mark.parametrize("edges", (3000, 40000))
def test_many_short_edges_around_the_limit(edges):
    """A path of short edges, whose rounding in the second graph adds up, next to one heavy edge."""
    for share, kind in ((0.985, _clock.RETURNS), (0.99, _clock.RETURNS), (1.0001, _clock.PAST), (1.003, _clock.PAST),
                        (1.01, _clock.PAST), (1.2, _clock.PAST)):
        # The integer weights are twice these, so the path is `share` times the limit long.
        short = np.round(share * 2 ** 30 / edges) if share < 1 else np.ceil(share * 2 ** 30 / edges)
        weight = np.full(edges + 3, short / (2 ** 24 - 1))
        weight[edges - 1] = 1.0                       # beyond the event, at the last node
        made = chain(edges + 1, 1, weight)
        x = edges - 1                                 # `edges` short edges from the boundary
        size = matching.integer_weights(made.edge_weight)[0]
        assert (size == 2 * short).sum() == edges
        guard = made._guard()
        assert guard and guard.kind(np.array([x])) == kind, share
        assert made.decode_shots(shot(edges + 1, [x])).tolist() == [[1, 1, 1, 1]]


def test_the_quick_check_clears_no_graph_with_a_guard(monkeypatch):
    """`match_stays_near` against the distances, on graphs around the limit and on others."""
    near = getattr(_backend._native(), "match_stays_near", None)
    if near is None:
        pytest.skip("sdim._native has no match_stays_near")
    rng = np.random.default_rng(5)
    graphs = [chain(n, ends, weight) for n in (5, 30, 62, 63, 64, 65, 66, 126, 127, 128, 129, 200) for ends in (0, 1, 2)
              for weight in (1.1, 1.0, 3e8, rng.uniform(0.1, 5, n + 2))]
    graphs += [chain(60, 0, ring=True), chain(300, 0, ring=True)]
    graphs += [grid(length, 2, equal, closed=closed) for length in (10, 100, 130, 300) for equal in (False, True)
               for closed in (False, True)]
    seen = set()
    for made in graphs:
        args = made.num_detectors, made.edge_u, made.edge_v, made.edge_weight
        quick = near(*args, _clock.LIMIT)
        assert _clock._stays_near(*args, _clock.LIMIT) == quick
        with monkeypatch.context() as without:
            without.setattr(matching, "_sdim_native", lambda: None)
            without.setattr(_clock, "_stays_near", lambda *a: False)
            exact = _clock.guard(*args) is None
        assert exact or not quick
        assert (_clock.guard(*args) is None) == exact
        seen.add((quick, exact))
    assert seen == {(True, True), (False, True), (False, False)}
    # A node without an edge is no way past the limit, and a part without a boundary is not decided here.
    # The arrays have the type that `_clock.guard` gives them, since NumPy 1 makes int32 on Windows.
    u, v, w = np.array([0], dtype=np.int64), np.array([-1], dtype=np.int64), np.array([1.5])
    assert near(3, u, v, w, _clock.LIMIT)
    assert not near(3, np.array([0, 1], dtype=np.int64), np.array([-1, 2], dtype=np.int64), np.array([1.5, 1.5]), _clock.LIMIT)
    # PyMatching leaves out an edge with a larger weight than 2**24 - 1, so it is no way to the boundary.
    for weight, clear in ((2.0 ** 24 - 1, True), (-2.0 ** 24 + 1, True), (2.0 ** 24, False), (-3e8, False), (np.inf, False),
                          (np.nan, False)):
        assert near(1, u, v, np.array([weight]), _clock.LIMIT) == clear


@pytest.mark.parametrize("long", (0, 200))
def test_many_separate_parts_without_the_native_module(long, monkeypatch):
    """Each part of 3 detectors is shorter than the limit, so the search looks only at the long one."""
    from scipy.sparse import csgraph
    u = np.arange(3 * 5000).reshape(-1, 3)[:, :2].ravel()
    rest = 3 * 5000 + np.arange(max(long - 1, 0))
    n, u = 3 * 5000 + long, np.concatenate([u, rest])
    size = np.full(len(u), 2 ** 25)
    native, searches, search = _clock._reach(n, u, u + 1, size, _clock.LIMIT), [], csgraph.dijkstra
    monkeypatch.setattr(csgraph, "dijkstra", lambda *a, **k: searches.append(1) or search(*a, **k))
    monkeypatch.setattr(matching, "_sdim_native", lambda: None)
    reach, half, part, closed = _clock._reach(n, u, u + 1, size, _clock.LIMIT)
    assert len(searches) == (4 if long else 0)
    assert len(closed) == len(native[3]) == 5000 + (long > 0) and np.all(closed)
    assert (2 * half > _clock.LIMIT) == (2 * native[1] > _clock.LIMIT) == (long > 0)


def test_the_bound_without_the_native_kernel():
    for made in (grid(100, 2), grid(300, 2), grid(200, 2, closed=True), chain(300, 0), chain(300, 0, ring=True),
                 chain(90, 1), chain(90, 2)):
        size = np.abs(matching.integer_weights(made.edge_weight)[0])
        args = (made.num_detectors, made.edge_u, made.edge_v, size, 1)     # the limit 1 asks for the distances
        reach, half, part, closed = _clock._reach(*args)
        with _backend._without_native():
            other = _clock._reach(*args)
        assert abs(reach - other[0]) <= made.num_detectors and abs(half - other[1]) <= 0.01 * max(half, 1)
        assert np.array_equal(part, other[2]) and np.array_equal(closed, other[3])
        limited = _clock._reach(*args[:4], _clock.LIMIT)
        assert limited[0] >= reach and limited[1] >= half - 1


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("q", (2, 3))
@pytest.mark.parametrize("native", (True, False))
def test_registered_decoders(name, q, native):
    """The model on which `pymatching_keppens` first hung: 400 detectors with one boundary line."""
    lines = [ErrorMechanism(0.01, [{0: 1, 400: 1}])]
    lines += [ErrorMechanism(0.01, [{t: 1, t + 1: q - 1}]) for t in range(399)]
    model = DetectorErrorModel(q, 400, 1, lines)

    def decode():
        made = Decoder.create(name).compile_decoder_for_dem(model)
        det = np.concatenate([shot(400, [k], [q - 1]) for k in (0, 10, 169, 399)])
        single = [made.decode_shots(row[None]) for row in det]
        assert np.array_equal(made.decode_shots(det), np.concatenate(single))
        return np.concatenate(single)
    if native:
        got = decode()
    else:
        with _backend._without_native():
            got = decode()
    assert (got % q != 0).all()


def test_sparse_and_first_shots():
    """The first shots of a large decoder and shots given by their events take the same way."""
    n = 6000
    lines = [ErrorMechanism(0.01, [{0: 1, n: 1}])] + [ErrorMechanism(0.01, [{t: 1, t + 1: 1}]) for t in range(n - 1)]
    model = DetectorErrorModel(2, n, 1, lines)
    for k in (67, 1000, 5999):
        made = Decoder.create("pymatching").compile_decoder_for_dem(model)
        assert made.decode_shots(shot(n, [k])).item() == 1
        made = Decoder.create("pymatching").compile_decoder_for_dem(model)
        got = made.decode_shots_sparse(np.array([0, 1, 3]), np.array([k, 5, k]), np.array([1, 1, 1]))
        assert got.tolist() == [[1], [0]]


@pytest.mark.parametrize("local", (True, False))
@pytest.mark.parametrize("q", (2, 3))
def test_the_first_ten_calls_of_a_new_decoder(q, local, monkeypatch):
    """Calls with one shot or a few, with shots past the limit, refused ones and others, in every place."""
    if not local:
        # Every shot goes to PyMatching.
        monkeypatch.setattr(matching.CompiledMatchingDecoder, "_few_local", lambda self: None)
    cases = [(lambda: chain(400, 1, q=q), [[170], [0, 1], [399], [], [66], [50], [3, 200, 390]]),
             (lambda: chain(400, 0, q=q, ring=True), [[0, 199], [5], [0, 1], [7, 8, 9], [], [100, 290]])]
    for make, events in cases:
        general, n = make(), 400
        det = np.concatenate([shot(n, x, [1 if k % 2 else q - 1 for k in range(len(x))]) for x in events]).astype(np.uint8)
        with monkeypatch.context() as other:
            for name in ("_FEW_SHOTS", "_MORE_SHOTS", "_LIFT_SHOTS"):
                other.setattr(matching, name, 0)
            want = general.decode_shots(det)
        assert want.any()
        for first in range(len(det)):
            made = make()
            for call in range(10):
                i = (first + call) % len(det)
                assert np.array_equal(made.decode_shots(det[i:i + 1]), want[i:i + 1]), (events[i], call)
            assert np.array_equal(made.decode_shots(det), want)
        assert np.array_equal(make().decode_shots(det), want)


def test_a_very_long_chain():
    made = chain(100_000, 1)
    for x in ([99_999], [40_000, 99_000], [3, 50_000, 99_999]):
        got = made.decode_shots(shot(100_000, x))
        assert got[0, 3] == len(x) % 2


def test_pickle_and_threads():
    import pickle
    from concurrent.futures import ThreadPoolExecutor
    made = chain(400, 1, q=3)
    det = np.concatenate([shot(400, [k]) for k in range(60, 80)])
    want = made.decode_shots(det)
    assert np.array_equal(pickle.loads(pickle.dumps(made)).decode_shots(det), want)
    for _ in range(5):
        fresh = chain(400, 1, q=3)
        with ThreadPoolExecutor(4) as pool:
            for got in pool.map(lambda _: fresh.decode_shots(det), range(8)):
                assert np.array_equal(got, want)


def far_ring(seed, passes=130, checks=4, p=0.02):
    """
    A ring with `passes` layers and one end, whose ways round differ by 1e-7 of a weight. The rounded weights
    of the guard give another class than the full ones for some single events far from the end.
    """
    off = 1 + np.random.default_rng(seed).uniform(-1e-7, 1e-7, 2 * checks)
    n, lines = passes * checks, [(p, {0: 1})]
    for t in range(passes):
        for a in range(checks):
            here = t * checks + a
            lines.append((p * off[a], {here: 1, t * checks + (a + 1) % checks: 1, **({n: 1} if a == 0 else {})}))
            if t + 1 < passes:
                lines.append((p * off[checks + a], {here: 1, here + checks: 1}))
    return Decoder.create("pymatching").compile_decoder_for_dem(
        DetectorErrorModel(2, n, 1, [ErrorMechanism(p, [line]) for p, line in lines]))


def by_every_way(make, rows, others):
    """
    The predictions of `rows` alone, in tens, after as many `others`, with the tables made, reversed, and on
    threads. The others are single events near the end.
    """
    def tables(decoder):
        decoder._costs[5] = 1e6         # as if decoding had taken long
        return decoder

    def loaded(decoder):
        decoder._matching
        return decoder

    def parts(decoder, size):
        return np.concatenate([decoder.decode_shots(rows[i:i + size]) for i in range(0, len(rows), size)])
    many = np.concatenate([np.eye(rows.shape[1], dtype=np.int64)[np.arange(others) % 40], rows])
    yield "one call", make().decode_shots(rows)
    yield "graph first", loaded(make()).decode_shots(rows)
    for size in (1, 10):
        yield f"by {size}", parts(make(), size)
        yield f"by {size}, graph first", parts(loaded(make()), size)
        yield f"by {size}, tables", parts(tables(make()), size)
    decoder = make()
    yield "after others in a call", decoder.decode_shots(many)[others:]
    yield "after others", decoder.decode_shots(rows)
    yield "reversed", make().decode_shots(rows[::-1])[::-1]
    yield "reversed, tables", tables(make()).decode_shots(rows[::-1])[::-1]
    for threads in (1, 4):
        yield f"{threads} threads", _threads.decode_matching(tables(make()), many, threads)[others:]
    shots, events = np.nonzero(rows)
    ptr = np.concatenate([[0], np.cumsum(np.bincount(shots, minlength=len(rows)))])
    yield "sparse", make().decode_shots_sparse(ptr, events, np.ones(len(events), dtype=np.int64))
    yield "sparse, tables", tables(make()).decode_shots_sparse(ptr, events, np.ones(len(events), dtype=np.int64))
    for name, start in (("", lambda decoder: decoder), (", tables", tables), (", graph first", loaded)):
        yield "floats" + name, start(make()).decode_shots(rows.astype(float))
        yield "with lines" + name, start(make()).decode_shots_with_lines(rows)[0]
        dense = np.concatenate([np.ones((1, rows.shape[1]), dtype=np.int64), rows])
        yield "beside a dense shot" + name, start(make()).decode_shots(dense)[1:]


@pytest.mark.parametrize("seed", (2, 10))
def test_a_shot_past_the_limit_has_one_answer(seed, monkeypatch):
    """The answer depends on the graph and the shot, and not on the shots before it or on what is made already."""
    made = far_ring(seed)
    rows = np.eye(made.num_detectors, dtype=np.int64)[56 * 4:69 * 4]
    kinds = made._guard().rows(rows)[0]
    assert set(kinds.tolist()) == {_clock.RETURNS, _clock.PAST}
    numbers = made._guard().rows(rows)[1]
    want = np.zeros((len(rows), 1), dtype=np.int64)
    want[kinds == _clock.RETURNS] = made._matching.decode_batch(rows[kinds == _clock.RETURNS])[:, :1]
    for row, edges in numbers.items():
        want[row] = np.asarray(made.edge_obs)[edges].sum(axis=0) % 2
    monkeypatch.setattr(_threads, "_MIN_ENTRIES", 0)
    monkeypatch.setattr(_threads, "_SECONDS_PER_THREAD", 0.0)
    for name, got in by_every_way(lambda: far_ring(seed), rows, 20800):
        assert np.array_equal(got, want), name
    monkeypatch.setattr(matching, "_sdim_native", lambda: None)
    for name, got in by_every_way(lambda: far_ring(seed), rows, 2080):
        assert np.array_equal(got, want), "without the extension, " + name


@pytest.mark.parametrize("native", (True, False))
def test_a_shot_keeps_its_answer_over_many_calls(native, monkeypatch):
    """A chain whose two ends are as far but for 3e-7 of an edge, with other shots between the calls."""
    if not native:
        monkeypatch.setattr(matching, "_sdim_native", lambda: None)
    n = 2999

    def line(weight, generator):
        return ErrorMechanism(1 / (1 + np.exp(weight)), [generator])
    lines = [line(4.6 * (1 - 3e-7 * (t == 20)), {t: 1, t + 1: 1}) for t in range(n - 1)]
    made = Decoder.create("pymatching").compile_decoder_for_dem(
        DetectorErrorModel(2, n, 1, [line(4.6, {0: 1, n: 1}), *lines, line(4.6, {n - 1: 1})]))
    far, pair = shot(n, [1499]), shot(n, [700, 2200])
    assert made._guard().kind(np.array([1499])) == _clock.PAST
    want = made.decode_shots_with_lines(far)[0].tolist()
    answers = [made.decode_shots(far).tolist() for _ in range(10)]
    for _ in range(4):
        made.decode_shots(pair)
    answers += [made.decode_shots(far).tolist() for _ in range(70)]
    made._costs[5] = 1e6
    answers += [made.decode_shots(far).tolist() for _ in range(5)]
    assert all(got == want for got in answers)


def test_the_kernel_predicts_no_shot_past_the_limit():
    """`clock_bound`: the guard finds that PyMatching returns from every shot that the kernel solves."""
    native = _backend._native()
    if not hasattr(native, "match_tables_local"):
        pytest.skip("sdim._native has no match_tables_local")
    rng, seen = np.random.default_rng(11), set()
    for made in (chain(200, 1), chain(200, 1, weight=rng.uniform(1, 5, 202)), chain(400, 0, ring=True), grid(300, 2),
                 grid(300, 2, equal=True), grid(400, 2, closed=True), far_ring(2, 200)):
        guard, n = made._guard(), made.num_detectors
        assert guard
        rows = np.zeros((400, n), dtype=np.uint8)
        for row in rows:
            row[rng.choice(n, rng.choice([1, 2, 2, 3, 4, 6, 12, 30]), replace=False)] = 1
        shots, events = map(np.ascontiguousarray, np.nonzero(rows))
        ptr = np.concatenate([[0], np.cumsum(np.bincount(shots, minlength=len(rows)))])
        kinds = guard.rows(rows)[0]
        full = matching._masks_and_tables(made)
        for tables in (made._local_tables(), full and matching._match_tables(made, full[1])):
            if not tables:
                continue
            rest = np.empty(len(rows), dtype=np.int64)
            left = native.decode_match_sparse(tables, ptr, events, np.empty((len(rows), (n + 7) // 8), dtype=np.uint8),
                                              np.zeros((len(rows), made.num_observables), dtype=np.int64), rest)
            solved = np.setdiff1d(np.arange(len(rows)), rest[:left])
            assert np.all(kinds[solved] == _clock.RETURNS)
            seen.add((len(solved) > 0, bool((kinds == _clock.PAST).any())))
    assert (True, True) in seen


@pytest.mark.parametrize("hops", [1, 2, 31, 63, 64, 65, 66])
def test_hop_bound_before_scipy(hops):
    u = np.arange(hops, dtype=np.int64)
    v = u - 1
    weight = np.ones(hops)
    # Reversed edge order and bare nodes must not change the distance.
    checks = [_clock._stays_near]
    native = getattr(matching._sdim_native(), "match_stays_near", None)
    if native is not None:
        checks.append(native)
    for check in checks:
        for order in (slice(None), slice(None, None, -1)):
            assert check(hops + 3, u[order].copy(), v[order].copy(), weight, _clock.LIMIT) == (hops <= 64)
        assert not check(hops, u, v, weight, (hops << 25) - 1)
        assert check(hops, u, v, weight, hops << 25)
        assert not check(hops, u, v, weight * (2 ** 24), _clock.LIMIT)
        assert not check(hops + 2, np.r_[u, hops], np.r_[v, hops + 1], np.r_[weight, 1.], _clock.LIMIT)
