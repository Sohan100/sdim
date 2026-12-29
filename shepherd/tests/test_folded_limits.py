"""
The short graph of `shepherd.decoders._folded` where something ends: PyMatching's integers, the memory, a
model that it does not take, and threads or processes that meet while it is made.
"""

from __future__ import annotations

import os
import shutil
import signal
import subprocess
import sys
import threading

import numpy as np
import pytest

pytest.importorskip("sdim.dem")
from sdim.dem import DetectorErrorModel, ErrorMechanism  # noqa: E402

from shepherd.decoder import Decoder  # noqa: E402
from shepherd.decoders import _folded  # noqa: E402
from shepherd.decoders import pymatching_binarized_qudit_syndromes as matching  # noqa: E402
from shepherd.decoders._folded import FoldedMatching, FoldedUnionFind, NotFolded, TooLong  # noqa: E402
from shepherd.decoders._jit import sdim_native  # noqa: E402

pytestmark = pytest.mark.skipif(not hasattr(sdim_native(), "decode_match_folded"),
                                reason="sdim._native without decode_match_folded")


def chain(passes, p=0.01, start=0.01, q=2):
    """One detector a pass, joined to the next one. The only boundary is before the first and moves L0."""
    lines = [(start, {0: 1, passes: 1})] + [(p, {i: 1, i + 1: q - 1}) for i in range(passes - 1)]
    return DetectorErrorModel(q, passes, 1, [ErrorMechanism(x, [line]) for x, line in lines])


def ladder(passes, seed=None, width=6, p=0.01):
    """`width` detectors a pass in a row, with a boundary in the first pass only, and near ties with a `seed`."""
    n, lines = width * passes, []
    rng = np.random.default_rng(seed)
    a, b = p * (1 + 1e-5 * rng.random((2, width))) if seed is not None else np.full((2, width), p)
    lines += [(p, {x: 1, **({n: 1} if x < width // 2 else {})}) for x in range(width)]
    for t in range(passes):
        lines += [(b[x], {t * width + x: 1, t * width + x + 1: 1}) for x in range(width - 1)]
        if t + 1 < passes:
            lines += [(a[x], {t * width + x: 1, (t + 1) * width + x: 1}) for x in range(width)]
    return DetectorErrorModel(2, n, 1, [ErrorMechanism(x, [line]) for x, line in lines])


def make(model, passes, short=12, length=40, name="pymatching", **settings):
    decoder = Decoder.create(name)
    cls = FoldedMatching if name == "pymatching" else FoldedUnionFind
    return cls(lambda k: decoder.compile_decoder_for_dem(model(k)), passes, short, length, **settings)


def fired(size, *events):
    row = np.zeros((1, size), dtype=np.int64)
    row[0, list(events)] = 1
    return row


FAR = """
import sys
sys.path.insert(0, sys.argv[1])
from test_folded_limits import chain, fired, make
short = make(lambda k: chain(k, q=int(sys.argv[2])), 30000)
for at in 62, 64, 100, 4000, 5000, 29000:
    assert short.decode_shots(fired(30000, at)).tolist() == [[1]], at
print("done")
"""


@pytest.mark.parametrize("q", (2, 3))
def test_an_event_at_any_distance_returns(q):
    """PyMatching does not return beyond 64 edges of the largest weight, nor beyond 4,096 with rounded weights."""
    run = subprocess.run([sys.executable, "-c", FAR, os.path.dirname(__file__), str(q)], capture_output=True, text=True,
                         timeout=60)
    assert run.stdout == "done\n", run.stderr


def two_ways(passes, q):
    """In every pass two ways of two edges, whose weights differ in the sixth digit. One of them moves L0."""
    n, lines = 3 * passes + 3, [(0.01, {0: 1})]
    for a in range(0, 3 * passes, 3):
        lines += [(0.01 * (1 + 3e-6), {a: 1, a + 1: q - 1}), (0.01, {a + 1: 1, a + 3: q - 1}),
                  (0.01, {a: 1, a + 2: q - 1, **({n: 1} if a == 0 else {})}), (0.01, {a + 2: 1, a + 3: q - 1})]
    return DetectorErrorModel(q, n, 1, [ErrorMechanism(x, [line]) for x, line in lines])


@pytest.mark.parametrize("q", (2, 3, 5))
def test_near_ties_of_lifted_matching(q):
    """Up to 64 edges from the boundary, as far as PyMatching itself takes full weights."""
    short = make(lambda k: two_ways(k, q), 60, 12, 24)
    whole = Decoder.create("pymatching").compile_decoder_for_dem(two_ways(60, q))
    rows = np.zeros((93, short.num_detectors), dtype=np.int64)
    rows[np.arange(93), np.arange(3, 96)] = 1
    np.testing.assert_array_equal(short.decode_shots(rows), whole.decode_shots(rows))
    assert not short._twins


@pytest.mark.parametrize("seed", range(4))
def test_near_ties_at_all_distances_where_the_whole_graph_works(seed):
    """Paths whose weights differ by a few millionths, up to 60 edges from the boundary, are not rounded."""
    passes, width = 70, 6
    short = make(lambda k: ladder(k, seed), passes, 12, 24)
    whole = Decoder.create("pymatching").compile_decoder_for_dem(ladder(passes, seed))
    rng = np.random.default_rng(seed)
    rows = np.zeros((300, width * passes), dtype=np.int64)
    for row in rows:
        row[rng.integers(0, 58 * width, size=rng.integers(1, 5))] = 1
    sure = proven(whole, rows)
    got, want = short.decode_shots(rows), whole.decode_shots(rows)
    np.testing.assert_array_equal(got[sure], want[sure])
    assert sure.mean() > 0.9 and not short._twins


def proven(whole, rows):
    """The rows where the exact kernel proves on the whole graph that one class has the least weight."""
    ptr, idx, _ = sdim_native().fired_detectors(rows, 2)
    left = np.empty(len(rows), dtype=np.int64)
    count = sdim_native().decode_match_sparse(
        _folded._match_tables(whole), ptr, idx, np.empty((len(rows), (whole._num_nodes + 7) // 8), dtype=np.uint8),
        np.zeros((len(rows), 1), dtype=np.int64), left)
    sure = np.ones(len(rows), dtype=bool)
    sure[left[:count]] = False
    return sure


def test_a_heavy_tie_gets_a_matching_of_least_weight():
    """Three events 100 edges out, where the two classes differ by nothing or by one edge."""
    width, passes = 6, 200
    short = make(ladder, passes)
    for events in ([100 * width], [100 * width + 5], [100 * width + 1, 140 * width + 4, 141 * width + 4]):
        rows = fired(width * passes, *events)
        got = short.decode_shots(rows)[0, 0]
        first = events[0] % width                    # columns 0 to 2 are on the side that moves L0
        assert got == int(first < width // 2)
        np.testing.assert_array_equal(short.decode_shots(np.repeat(rows, 3, axis=0))[:, 0], [got] * 3)


def test_tiny_weights_do_not_round_to_nothing():
    """A line that nearly always draws its power has a weight far below one step of the rounded ones."""
    short = make(lambda k: chain(k, 0.99999, 1e-9), 3000)
    twin = short._twin(2 ** 10)
    assert np.abs(twin._edges.value).min() == 1
    assert short.decode_shots(fired(3000, 2000)).tolist() == [[1]]


def test_a_graph_for_one_shot_has_a_limit(monkeypatch):
    monkeypatch.setattr(_folded, "_GRAPH_MEMORY", 2 ** 20)
    for name in "pymatching", "union_find":
        short = make(chain, 10 ** 6, name=name)
        assert short.decode_shots_sparse(np.array([0, 2]), np.array([5000, 5001]), np.array([1, 1])).tolist() == [[0]]
        with pytest.raises(TooLong, match=r"graph of \d+ rounds, which would take about \d+\.\d GiB"):
            short.decode_shots_sparse(np.array([0, 1]), np.array([500_000]), np.array([1]))


def test_models_that_matching_does_not_take():
    def certain(k):
        return chain(k, p=1.0)

    def alone(k):
        return DetectorErrorModel(2, k, 1, [ErrorMechanism(0.01, [{i: 1, k: 1}]) for i in range(k)])

    with pytest.raises(NotFolded, match="line 1 of the model.*union_find"):
        make(certain, 100)
    with pytest.raises(NotFolded, match="no line joins two detectors"):
        make(alone, 100)


@pytest.mark.parametrize("name", ("pymatching", "union_find"))
def test_first_calls_by_many_threads(name):
    """The lines and the longer graphs are made once or more, and every thread sees whole ones."""
    want = None
    old = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)
    try:
        for _ in range(6):
            short = make(chain, 400, name=name)
            rows, start = fired(400, 5, 6, 180, 200), threading.Barrier(8)
            found = [None] * 8

            def call(i):
                start.wait()
                found[i] = [np.asarray(x).tolist() for x in short.decode_shots_with_lines(rows)]

            threads = [threading.Thread(target=call, args=(i,)) for i in range(8)]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()
            want = want or found[0]
            assert want is not None and all(x == want for x in found)
    finally:
        sys.setswitchinterval(old)


@pytest.mark.skipif(not hasattr(os, "fork"), reason="no fork")
@pytest.mark.filterwarnings("ignore:.*fork.*:DeprecationWarning")
@pytest.mark.parametrize("name", ("pymatching", "union_find"))
def test_a_fork_while_a_graph_is_made(name):
    """The child decodes at once, though another thread of its parent was making a longer graph."""
    rows = fired(400, 55)                        # within the integers of PyMatching, and past the first graph
    short = make(chain, 400, name=name)
    compiled, begun, go = short._compiled, threading.Event(), threading.Event()

    def slow(passes):
        begun.set()
        go.wait(30)
        return compiled(passes)

    short._compiled = slow
    thread = threading.Thread(target=short.decode_shots, args=(rows,))
    thread.start()
    assert begun.wait(30)
    child = os.fork()
    if child == 0:
        signal.alarm(20)
        code = 1
        try:
            short._compiled = compiled
            code = 0 if short.decode_shots(rows).tolist() == [[1]] else 1
        finally:
            os._exit(code)
    go.set()
    thread.join()
    assert os.waitstatus_to_exitcode(os.waitpid(child, 0)[1]) == 0


TORIC = """
import resource, sys
import numpy as np
sys.path.insert(0, sys.argv[1])
from test_folded_limits import make, torus
short = make(torus, 3000, 12, 80)
det = torus(3000).compile_sampler(3).sample(1)[0]
before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
short.decode_shots(det)
print((det != 0).sum(), [level.passes for level in short._levels], resource.getrusage(resource.RUSAGE_SELF).ru_maxrss - before)
"""


def torus(passes, d=6, p=0.02):
    """The checks of a toric code with noise on its qubits and on its measurements, without a boundary."""
    lines, n = [], d * d * passes
    for t in range(passes):
        for x in range(d):
            for y in range(d):
                a = t * d * d + x * d + y
                lines.append({a: 1, t * d * d + (x + 1) % d * d + y: 1, **({n: 1} if x == 0 else {})})
                lines.append({a: 1, t * d * d + x * d + (y + 1) % d: 1, **({n + 1: 1} if y == 0 else {})})
                if t + 1 < passes:
                    lines.append({a: 1, a + d * d: 1})
    return DetectorErrorModel(2, n, 2, [ErrorMechanism(p, [line]) for line in lines])


@pytest.mark.skipif(sys.platform != "linux", reason="ru_maxrss is in KiB on Linux only")
def test_memory_without_a_boundary():
    """An odd event once made graphs up to the whole one, with gigabytes of lists."""
    run = subprocess.run([sys.executable, "-c", TORIC, os.path.dirname(__file__)], capture_output=True, text=True,
                         timeout=100)
    assert run.returncode == 0, run.stderr
    events, levels, grown = run.stdout.replace("[", "").replace("]", "").split()
    assert int(events) > 5000 and levels == "80" and int(grown) < 200 * 1024


def grid(passes, width=60, p=0.01):
    lines, n = [], width * passes
    for r in range(passes):
        for a in range(width):
            i = width * r + a
            if r + 1 < passes:
                lines.append({i: 1, i + width: 1})
            if a + 1 < width:
                lines.append({i: 1, i + 1: 1})
        lines.append({width * r: 1, n: 1})
    return DetectorErrorModel(2, n, 1, [ErrorMechanism(p, [line]) for line in lines])


@pytest.mark.parametrize("rate", (0.2, 0.5))
def test_a_dense_spot_does_not_build_the_whole_graph(rate):
    """Thirty passes that fire at random. The search for them once ended early, and longer graphs do not help."""
    short = make(grid, 2000)
    row = np.zeros((1, short.num_detectors), dtype=np.int64)
    row[0, 30_000:31_800] = np.random.default_rng(1).random(1800) < rate
    short.decode_shots(row)
    assert short._whole is None and short._levels[-1].passes <= 320


def swapping_chains(q, step, ends):
    """`step` chains, each from a detector to the one `step` passes on, with a boundary at some of the two ends."""
    def model(k):
        lines = [ErrorMechanism(0.01, [{0: 1, k: 1}])] * (0 in ends)
        lines += [ErrorMechanism(0.01, [{t: 1, t + step: q - 1}]) for t in range(k - step)]
        lines += [ErrorMechanism(0.01, [{k - 1: 1, k: 1}])] * (-1 in ends)
        return DetectorErrorModel(q, k, 1, lines)
    return model


@pytest.mark.parametrize("name", ("pymatching", "union_find"))
@pytest.mark.parametrize("ends", ((), (0,), (-1,), (0, -1)))
@pytest.mark.parametrize("step", (2, 3))
@pytest.mark.parametrize("q", (2, 3))
def test_chains_whose_boundary_is_at_another_place_in_the_short_graph(name, q, step, ends):
    """Which chain ends at the boundary depends on the number of passes, so the short graph can't tell."""
    model = swapping_chains(q, step, ends)
    for passes in (59, 60):
        a, b = np.tril_indices(passes)
        det = np.zeros((a.size, passes), dtype=np.int64)
        det[np.arange(a.size), a] = 1
        det[np.arange(a.size)[a != b], b[a != b]] = q - 1
        flat = Decoder.create(name).compile_decoder_for_dem(model(passes))
        short = make(model, passes, length=20, name=name)
        assert np.array_equal(short.decode_shots(det), flat.decode_shots(det))


@pytest.mark.parametrize("name", ("pymatching", "union_find"))
@pytest.mark.parametrize("fixed_first", (True, False))
def test_a_second_loop_of_constant_length(name, fixed_first):
    """The model has another loop with as many lines and detectors a pass, and more passes than the short one."""
    def model(k):
        n, lines = k + 40, []
        for start, passes in ((0, 40), (40, k)) if fixed_first else ((k, 40), (0, k)):
            part = [ErrorMechanism(0.01, [{start: 1, n: 1}])]
            part += [ErrorMechanism(0.01 if passes == k else 0.02, [{start + t: 1, start + t + 1: 1}])
                     for t in range(passes - 1)]
            lines = lines + part if fixed_first else part + lines
        return DetectorErrorModel(2, n, 1, lines)
    short, flat = make(model, 200, length=20, name=name), Decoder.create(name).compile_decoder_for_dem(model(200))
    det = (np.random.default_rng(1).random((300, 240)) < 0.03).astype(np.int64)
    assert np.array_equal(short.decode_shots(det), flat.decode_shots(det))


def ring(checks, q, seed=None):
    """`checks` detectors a pass in a ring, without a boundary. Slightly different weights with a `seed`."""
    p = np.full((2, checks), 0.01)
    if seed is not None:
        p *= 1 + 1e-3 * np.random.default_rng(seed).random(p.shape)

    def model(k):
        n, lines = k * checks, []
        for t in range(k):
            lines += [(p[0, x], {t * checks + x: 1, t * checks + (x + 1) % checks: q - 1, **({} if x else {n: 1})})
                      for x in range(checks)]
            if t + 1 < k:
                lines += [(p[1, x], {t * checks + x: 1, (t + 1) * checks + x: q - 1}) for x in range(checks)]
        return DetectorErrorModel(q, n, 1, [ErrorMechanism(x, [line]) for x, line in lines])
    return model


FAR_PAIRS = """
import sys
import numpy as np
sys.path.insert(0, sys.argv[1])
from test_folded_limits import make
from sdim.dem import DetectorErrorModel, ErrorMechanism
from shepherd.decoder import Decoder

q, short, passes = (int(x) for x in sys.argv[2:])
probability = 0.01, 0.022, 0.016, 0.01

def model(k):
    lines = [(probability[x], {4 * t + x: 1, 4 * t + (x + 1) % 4: q - 1, **({} if x else {4 * k: 1})})
             for t in range(k) for x in range(4)]
    lines += [(0.012, {4 * t + x: 1, 4 * t + 4 + x: q - 1}) for t in range(k - 1) for x in range(4)]
    return DetectorErrorModel(q, 4 * k, 1, [ErrorMechanism(p, [line]) for p, line in lines])

pairs = [(160, 334)] + [(first, first + apart) for first in (100, 160) for apart in range(1, 235, 6)]
rows = [([4 * a, 4 * b], [1, q - 1]) for a, b in pairs]
rows += [([4 * a, 4 * b + 1, 4 * b + 12, 4 * b + 13], [1, q - 1, 1, q - 1]) for a, b in pairs]
det = np.zeros((len(rows), 1600), dtype=np.int64)
for row, (at, values) in zip(det, rows):
    row[at] = values
want = Decoder.create("pymatching").compile_decoder_for_dem(model(400)).decode_shots(det)
decoder = make(model, passes, short=short, length=short)
move = 4 * (passes // 2 - 200)                   # the same events in the middle of the model
for (at, values), best in zip(rows, want):
    at = np.array(at, dtype=np.int64) + move
    assert np.array_equal(decoder.decode_shots_sparse(np.array([0, at.size]), at, np.array(values))[0], best), at
"""


@pytest.mark.parametrize("q", (2, 3, 5))
@pytest.mark.parametrize("short, passes", ((60, 400), (200, 400), (200, 10 ** 6), (200, 2 ** 40)))
def test_two_events_further_apart_than_the_lists_reach(short, passes, q):
    """One of them waits for the next window, and the other never reaches it. This once ran without an end."""
    subprocess.run([sys.executable, "-c", FAR_PAIRS, os.path.dirname(__file__), str(q), str(short), str(passes)],
                   check=True, timeout=60)


def test_an_even_part_with_two_events_left_over():
    """Four events, one in the middle of the others. The way round the ring is part of the best matching."""
    det = np.zeros((1, 60 * 25), dtype=np.int64)
    det[0, [33 * 25 + 16, 41 * 25 + 8, 41 * 25 + 16, 41 * 25 + 24]] = 1
    flat = Decoder.create("pymatching").compile_decoder_for_dem(ring(25, 2)(60))
    assert flat.decode_shots(det).tolist() == make(ring(25, 2), 60, length=30).decode_shots(det).tolist() == [[1]]


@pytest.mark.parametrize("q", (2, 3))
@pytest.mark.parametrize("checks", (14, 25))
def test_events_around_one_in_the_middle(checks, q):
    model, rng, rows = ring(checks, q, 5), np.random.default_rng(checks + q), []
    while len(rows) < 1500:
        t, x, steps = rng.integers(15, 45), rng.integers(checks), rng.integers(3, 15)
        det = np.zeros((60, checks), dtype=np.int64)
        det[t, x] = 1
        for i in range(rng.choice([3, 5])):
            a = rng.choice([0, steps, rng.integers(steps + 1)])
            det[t + a * rng.choice([-1, 1]), (x + (steps - a) * rng.choice([-1, 1])) % checks] = 1 if i % 2 else q - 1
        rows.append(det.ravel())
    flat = Decoder.create("pymatching").compile_decoder_for_dem(model(60))
    assert np.array_equal(make(model, 60, length=30).decode_shots(np.array(rows)), flat.decode_shots(np.array(rows)))


@pytest.mark.parametrize("q", (2, 3))
@pytest.mark.parametrize("size", (14, 20))
def test_events_around_one_in_the_middle_of_a_torus(size, q):
    """As on the ring, with `size` x `size` detectors a pass."""
    checks, rng = size * size, np.random.default_rng(size + q)
    p = 0.01 * (1 + 1e-2 * rng.random((3, checks)))

    def model(k):
        n, lines = k * checks, []
        for t in range(k):
            for x in range(checks):
                here, right = t * checks + x, t * checks + x - x % size + (x + 1) % size
                lines.append((p[0, x], {here: 1, right: q - 1, **({} if x % size else {n: 1})}))
                lines.append((p[1, x], {here: 1, t * checks + (x + size) % checks: q - 1}))
                if t + 1 < k:
                    lines.append((p[2, x], {here: 1, here + checks: q - 1}))
        return DetectorErrorModel(q, n, 1, [ErrorMechanism(w, [line]) for w, line in lines])
    det = np.zeros((300, 40, size, size), dtype=np.int64)
    for row in det:
        middle, steps = np.array([rng.integers(14, 26), *rng.integers(0, size, 2)]), rng.integers(3, 14)
        row[tuple(middle)] = 1
        for i in range(rng.choice([3, 5])):
            t, x, y = middle + rng.multinomial(steps, rng.dirichlet([0.4] * 3)) * rng.choice([-1, 1], 3)
            row[t, x % size, y % size] = 1 if i % 2 else q - 1
    det = det.reshape(300, -1)
    det = det[(np.count_nonzero(det, axis=1) % 2 == 0) & (det.sum(axis=1) % q == 0)]
    flat = Decoder.create("pymatching").compile_decoder_for_dem(model(40))
    assert np.array_equal(make(model, 40, length=30).decode_shots(det), flat.decode_shots(det))


@pytest.mark.parametrize("checks", (14, 24, 40))
def test_clusters_with_a_loose_bound_get_the_least_weight(checks):
    """The bound of the kernel allows more than PyMatching's times hold, but the matchings are far shorter."""
    model, rng = ring(checks, 3, 5), np.random.default_rng(checks)
    rows = np.zeros((300, 60, checks), dtype=np.int64)
    for row in rows:
        row[rng.integers(16, 44, 10), rng.integers(0, checks, 10)] = rng.integers(1, 3, 10)
    rows = rows.reshape(300, -1)
    rows = rows[np.count_nonzero(rows, axis=1) % 2 == 0]
    short, flat = make(model, 60, length=40), Decoder.create("pymatching").compile_decoder_for_dem(model(60))
    name = {(min(a, b), max(a, b)): i for i, (a, b) in enumerate(zip(flat.edge_u.tolist(), flat.edge_v.tolist()))}

    def weight(pairs, shift=0):
        return sum(flat.edge_weight[name[min(a, b) + shift, max(a, b) + shift]] for a, b in np.asarray(pairs).tolist())
    ptr, det, val = short._fired(rows)
    found, heavies = np.zeros(len(rows)), 0
    _, whole, _, parts, _ = short._parts(ptr, det, val, True)
    for compiled, heavy, shot, offset, at, events, _ in parts:
        own = matching._edges_call(compiled._matching)
        guard = compiled._guard()
        heavies += heavy * len(shot)
        for i, row in enumerate(shot):
            these = events[at[i]:at[i + 1]]
            pairs = guard.decode(these, own) if heavy and guard else own(these)
            found[row] += weight(pairs, offset[i] * checks)
    assert heavies and not whole.size and not short._twins
    best = [weight(matching._edges_call(flat._matching)(det[ptr[i]:ptr[i + 1]])) for i in range(len(rows))]
    assert np.allclose(found, best, rtol=1e-9)


def test_the_passes_are_integers():
    model = lambda k: grid(k, 4, 0.02)
    for passes, short, length in ((200.5, 12, 40), (200.0, 12, 40), (200, 12.0, 40), (200, 12, 40.5), ("200", 12, 40)):
        with pytest.raises(TypeError):
            make(model, passes, short, length)
    assert make(model, np.int32(200), np.int64(12), np.uint8(40)).passes == 200


@pytest.mark.parametrize("name", ("pymatching", "union_find"))
@pytest.mark.parametrize("q", (2, 3))
def test_rows_of_other_types(name, q):
    """Every type of row gives what it gives on the whole graph, or the same type of error."""
    model = swapping_chains(q, 1, (0,))
    short, flat = make(model, 100, length=20, name=name), Decoder.create(name).compile_decoder_for_dem(model(100))
    det = np.random.default_rng(2).integers(0, 2 * q, (20, 100)) * (np.random.default_rng(3).random((20, 100)) < 0.1)
    rows = [det.astype(t) for t in (np.float32, np.float64, object, np.uint64, np.int16, bool, ">i4")]
    rows += [-det, det + 0.7, (det + 0.5).astype(object), np.asfortranarray(det), det + 2 ** 40 * q]
    for row in rows:
        assert np.array_equal(short.decode_shots(row), flat.decode_shots(row))
    for row in (det.astype(str)[:, :50], np.full((2, 100), "a"), np.full((2, 100), None), det[0], det[:, 1:]):
        errors = []
        for decoder in (short, flat):
            with pytest.raises((ValueError, TypeError)) as error:
                decoder.decode_shots(row)
            errors.append(error.type)
        assert errors[0] is errors[1]


PYMATCHING_REQUEST = """
import ctypes, os, sys
import numpy as np
sys.path.insert(0, sys.argv[1])
from test_folded_limits import grid, make
from sdim.dem import DetectorErrorModel, ErrorMechanism
from shepherd.decoder import Decoder

kind, q, all_later = sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
new = ctypes.PyDLL(os.environ["LD_PRELOAD"])
new.arm.argtypes, new.disarm.restype = (ctypes.c_long, ctypes.c_int), ctypes.c_long
model = lambda k: DetectorErrorModel(q, 4 * k, 1, [ErrorMechanism(m.probability, m.generators) for m in
                                                  grid(k, 4, 0.02).mechanisms])
det = model(60).compile_sampler(1).sample(30)[0]
if kind == "pymatching":
    # PyMatching gets every shot of the small calls too.
    from shepherd.decoders import pymatching_binarized_qudit_syndromes as matching
    matching.CompiledMatchingDecoder._few_local = lambda self: None
    if q == 2:
        # A slow sweep can pay for the other tables even without the local ones.
        # Test PyMatching on every call, including the calls that rebuild its graph.
        matching._BUILD_SCALE = float("inf")
make_one = lambda: (make(model, 60, length=30) if kind == "folded" else
                    Decoder.create(kind).compile_decoder_for_dem(model(60)))
want = make_one().decode_shots(det)
failed = at = 0
decoder = make_one()
decoder.decode_shots(det[:2])
while at < 4000:
    new.arm(at, all_later)
    try:
        decoder.decode_shots(det)
        done = True
    except MemoryError:
        failed += 1
        done = False
    finally:
        seen = new.disarm()
    if kind == "pymatching" and q == 2 and not done:
        assert "_matching" not in decoder.__dict__, at
    assert np.array_equal(decoder.decode_shots(det), want), at
    if kind == "pymatching" and q == 2:
        assert "_matching" in decoder.__dict__ and not decoder._certified, at
    if done and seen <= at:
        break
    at += 1 if at < 100 else 13
print(failed)
"""


@pytest.mark.skipif(sys.platform != "linux" or shutil.which("g++") is None, reason="needs LD_PRELOAD and g++")
@pytest.mark.parametrize("all_later", (0, 1))
@pytest.mark.parametrize("q", (2, 3))
@pytest.mark.parametrize("kind", ("pymatching", "pymatching_keppens", "folded"))
def test_later_shots_after_pymatching_ran_out_of_memory(kind, q, all_later, tmp_path):
    """PyMatching's graph gives wrong matchings after a request of it failed, so the decoder makes a new one."""
    from test_one_pass_edges import _FAILING_NEW
    source, library = tmp_path / "new.cpp", tmp_path / "new.so"
    source.write_text(_FAILING_NEW)
    subprocess.run(["g++", "-O1", "-shared", "-fPIC", "-o", str(library), str(source)], check=True)
    run = subprocess.run([sys.executable, "-c", PYMATCHING_REQUEST, os.path.dirname(__file__), kind, str(q),
                          str(all_later)], capture_output=True, text=True, timeout=110,
                         env={**os.environ, "LD_PRELOAD": str(library)})
    assert run.returncode == 0, run.stderr[-2000:]
    assert int(run.stdout) > 5


ONE_REQUEST = """
import ctypes, os, sys
import numpy as np
sys.path.insert(0, sys.argv[1])
from sdim import _native
from test_folded_limits import grid, make
from shepherd.decoders import _folded

name, all_later = sys.argv[2], int(sys.argv[3])
new = ctypes.PyDLL(os.environ["LD_PRELOAD"])
new.arm.argtypes, new.disarm.restype = (ctypes.c_long, ctypes.c_int), ctypes.c_long
model = lambda k: grid(k, 8, 0.02)
det = model(120).compile_sampler(1).sample(6)[0]
kernel = "decode_match_folded" if name == "pymatching" else "decode_growth_folded"
real, armed = getattr(_native, kernel), None

def call(*args):
    # Only the kernel's own requests are counted, and not those of numpy or of the set-up.
    if armed is None:
        return real(*args)
    new.arm(armed, all_later)
    try:
        return real(*args)
    finally:
        counts.append(new.disarm())

setattr(_native, kernel, call)
want = make(model, 120, length=40, name=name).decode_shots(det)
counts, failed, at = [], 0, 0
while at < 3000:
    short = make(model, 120, length=40, name=name)      # its longer lists are not made yet
    armed = at
    try:
        short.decode_shots(det)
    except MemoryError:
        failed += 1
        done = False
    else:
        done = max(counts) <= at
    armed = None
    counts.clear()
    for _ in range(2):
        assert np.array_equal(short.decode_shots(det), want), at
    if done:
        break
    at += 1 if at < 150 else 7
print(failed)
"""


@pytest.mark.skipif(sys.platform != "linux" or shutil.which("g++") is None, reason="needs LD_PRELOAD and g++")
@pytest.mark.parametrize("all_later", (0, 1))
@pytest.mark.parametrize("name", ("pymatching", "union_find"))
def test_later_shots_after_a_memory_error(name, all_later, tmp_path):
    """One request of the kernel fails, each in turn, and the decoder's later calls give the same predictions."""
    from test_one_pass_edges import _FAILING_NEW
    source, library = tmp_path / "new.cpp", tmp_path / "new.so"
    source.write_text(_FAILING_NEW)
    subprocess.run(["g++", "-O1", "-shared", "-fPIC", "-o", str(library), str(source)], check=True)
    run = subprocess.run([sys.executable, "-c", ONE_REQUEST, os.path.dirname(__file__), name, str(all_later)],
                         capture_output=True, text=True, timeout=110, env={**os.environ, "LD_PRELOAD": str(library)})
    assert run.returncode == 0, run.stderr[-2000:]
    assert int(run.stdout) > 20
