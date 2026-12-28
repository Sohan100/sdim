"""
The edges of large models are merged in one pass over the mechanisms, and the first shots of a large
"pymatching" decoder are decoded without PyMatching's graph. The edges are compared with the loops
in Python and the predictions with PyMatching's.
"""

import ast
import os
import pickle
import random
import shutil
import subprocess
import sys

import numpy as np
import pytest

pytest.importorskip("pymatching")
from sdim import Circuit, _backend  # noqa: E402
from sdim.dem import DetectorErrorModel, ErrorMechanism, PauliTable  # noqa: E402
from shepherd import Decoder  # noqa: E402
from shepherd.decoders import _matching_edges, union_find  # noqa: E402
from shepherd.decoders import pymatching_binarized_qudit_syndromes as matching  # noqa: E402
from shepherd.decoders.pymatching_binarized_qudit_syndromes import MatchingDecoder  # noqa: E402

pytestmark = pytest.mark.skipif(_backend._native() is None, reason="needs the C++ extension")

EDGES = ("edge_u", "edge_cu", "edge_v", "edge_cv", "edge_obs", "edge_weight")
UNION_FIND = ("edge_obs", "edge_prob", "_det_ptr", "_det_edge", "_edge_ptr", "_edge_det", "_edge_coef", "_edge_obs",
              "num_edges", "num_ambiguous", "num_invisible")
PROBABILITIES = (0.0, 1e-3, 1e-3, 0.01, 0.25, 0.4999999, 0.5, 1.0)


@pytest.fixture(autouse=True)
def every_model_is_large(monkeypatch):
    monkeypatch.setattr(_matching_edges, "_FEWEST_ONE_PASS", 0)
    monkeypatch.setattr(_matching_edges, "_MOST_COLUMNS", 0)
    monkeypatch.setattr(union_find, "_FEWEST_ONE_PASS", 0)
    monkeypatch.setattr(matching, "_DENSEST_FIRST", 1)
    monkeypatch.setattr(matching, "_DENSEST_TIED", 1)


def _model(rng, q):
    """A random model with hyperedges, parallel edges, empty detectors and equal mechanisms."""
    nd, no = rng.randint(1, 12), rng.randint(0, 3)

    def generator():
        targets = rng.sample(range(nd + no), min(nd + no, rng.choice([1, 2, 2, 2, 3, 5])))
        return {t: rng.choice([0, 1, q - 1, rng.randint(-q, 2 * q), rng.randint(-q, 2 * q)]) for t in targets}

    pool = [generator() for _ in range(5)]
    mechanisms = [
        ErrorMechanism(rng.choice([*PROBABILITIES, rng.random() * 0.1]),
                       [dict(rng.choice(pool)) if rng.random() < 0.5 else generator()
                        for _ in range(rng.choice([1, 1, 1, 2, 2, 3, 4]))], "m")
        for _ in range(rng.choice([0, 1, 10, 40]))]
    return DetectorErrorModel(q, nd, no, mechanisms)


def _outcome(call):
    try:
        return call()
    except Exception as error:
        return type(error), str(error)


def _numbers(values, names):
    return [(np.asarray(v).dtype, np.asarray(v).shape, np.asarray(v).tobytes())
            for v in (getattr(values, name) for name in names)]


@pytest.mark.parametrize("q", (2, 3, 5, 7))
def test_edges_and_errors_are_those_of_the_loops_in_python(q, monkeypatch):
    rng = random.Random(q)
    ok = raised = 0
    for _ in range(60):
        dem = _model(rng, q)
        for decoder, names in [(MatchingDecoder(hyperedges=h, edges=e), EDGES)
                               for h in ("decompose", "drop", "raise") for e in ("auto", "generators")] \
                + [(MatchingDecoder(edges="lines"), EDGES)] * (q == 2) \
                + [(Decoder.create("union_find", edges=e), UNION_FIND) for e in ("auto", "generators")]:
            got = _outcome(lambda: decoder.compile_decoder_for_dem(dem))
            with monkeypatch.context() as m:
                m.setattr(matching, "native_matching_edges", lambda *args: None)
                m.setattr(matching, "matching_edge_arrays", lambda *args: None)
                m.setattr(union_find, "_native_edges", lambda *args: None)
                want = _outcome(lambda: decoder.compile_decoder_for_dem(dem))
            if isinstance(want, tuple):
                assert got == want
                raised += 1
                continue
            assert _numbers(got, names) == _numbers(want, names)
            if names is EDGES:
                assert got.num_dropped_hyperedges == want.num_dropped_hyperedges and got.edges == want.edges
                assert (got._batch, got._num_nodes) == (want._batch, want._num_nodes)
                assert got._matchable.tobytes() == want._matchable.tobytes()
            shots = np.array([[rng.randrange(q) if rng.random() < 0.3 else 0 for _ in range(dem.num_detectors)]
                              for _ in range(5)])
            assert np.array_equal(got.decode_shots(shots), want.decode_shots(shots))
            ok += 1
    assert ok > 100 and raised > 10


@pytest.mark.parametrize("q", (2, 3))
def test_more_patterns_than_are_kept_leave_the_model_to_the_other_route(q, monkeypatch):
    # Every mechanism has its own observables, so none repeats.
    mechanisms = [ErrorMechanism(0.01, [{i % 50: 1, 50 + i % 7: 1, 60 + i: 1}]) for i in range(1500)]
    dem = DetectorErrorModel(q, 60, 1500, mechanisms)
    got = [_numbers(Decoder.create(name).compile_decoder_for_dem(dem), names)
           for name, names in (("pymatching", EDGES), ("union_find", UNION_FIND))]
    monkeypatch.setattr(_matching_edges, "_FEWEST_ONE_PASS", 10 ** 6)
    monkeypatch.setattr(union_find, "_FEWEST_ONE_PASS", 10 ** 6)
    assert got == [_numbers(Decoder.create(name).compile_decoder_for_dem(dem), names)
                   for name, names in (("pymatching", EDGES), ("union_find", UNION_FIND))]


def test_a_detector_with_many_neighbours():
    dem = DetectorErrorModel(2, 700, 1, [ErrorMechanism(0.01, [{0: 1, i: 1}]) for i in range(1, 700)] * 2)
    got = Decoder.create("pymatching").compile_decoder_for_dem(dem)
    assert np.array_equal(got.edge_v, np.arange(1, 700)) and not got.edge_u.any()
    assert Decoder.create("union_find").compile_decoder_for_dem(dem).num_edges == 699


def test_a_model_with_a_table():
    table = PauliTable(2, np.array([[1, 0], [0, 1]]), np.array([0.25, 0.25]))
    dem = DetectorErrorModel(3, 2, 1, [ErrorMechanism(0.1, [{0: 1, 1: 1, 2: 1}]),
                                       ErrorMechanism(0.5, [{0: 1}, {1: 1}], "t", table)])
    for name in ("pymatching", "union_find"):
        got = _outcome(lambda: Decoder.create(name).compile_decoder_for_dem(dem).decode_shots(np.eye(2, dtype=int)))
        with _backend._without_native():
            want = _outcome(lambda: Decoder.create(name).compile_decoder_for_dem(dem).decode_shots(np.eye(2, dtype=int)))
        assert np.array_equal(got, want)


def _repetition(n, rounds, q=2, p=0.02):
    """A repetition code memory, whose graph has a boundary at both ends."""
    c, prev = Circuit(2 * n - 1, q), False
    for _ in range(rounds):
        c.add_gates("N1", list(range(n)), prob=p)
        c.add_gates("RESET", list(range(n, 2 * n - 1)))
        for i in range(n - 1):
            c.add_gate("CNOT", i, n + i)
            c.add_gate("CNOT_INV", i + 1, n + i)
        c.add_gates("N1", list(range(n, 2 * n - 1)), prob=p)
        c.add_gates("M", list(range(n, 2 * n - 1)))
        for i in range(n - 1):
            now = f"rec[{i - n + 1}]"
            c.add_gate("DETECTOR", expr=f"{now} - rec[{i - 2 * (n - 1)}]" if prev else now)
        prev = True
    c.add_gates("M", list(range(n)))
    c.add_gate("LOGICAL_OBSERVABLE", expr="rec[-1]")
    return DetectorErrorModel.from_circuit(c)


def _both(dem, monkeypatch, **settings):
    """The decoder that starts without PyMatching's graph, and the one that has it at once."""
    lazy = MatchingDecoder(**settings).compile_decoder_for_dem(dem)
    with monkeypatch.context() as m:
        m.setattr(_matching_edges, "_MOST_COLUMNS", 10 ** 9)
        ready = MatchingDecoder(**settings).compile_decoder_for_dem(dem)
    assert "_matching" not in lazy.__dict__ and "_matching" in ready.__dict__
    return lazy, ready


@pytest.mark.parametrize("fast", (False, True))
@pytest.mark.parametrize("n, p", ((3, 0.02), (4, 0.1), (7, 0.05)))
def test_first_shots_are_those_of_pymatching(n, p, fast, monkeypatch):
    # With equal weights and an even distance, many shots are ties, which are PyMatching's.
    monkeypatch.setattr(matching, "_GRAPH_SECONDS_PER_EDGE", 1e9)
    dem = _repetition(n, 12, p=p)
    shots = np.asarray(dem.compile_sampler(n).sample(400)[0])
    lazy, ready = _both(dem, monkeypatch, fast=fast)
    want = ready.decode_shots(shots)
    assert np.array_equal(lazy.decode_shots(shots[:0]), want[:0])
    for kind in (np.int64, np.uint8, bool):
        assert np.array_equal(_both(dem, monkeypatch, fast=fast)[0].decode_shots(shots.astype(kind)), want)
    one = np.concatenate([lazy.decode_shots(row[None]) for row in shots])
    assert np.array_equal(one, want)
    lazy = _both(dem, monkeypatch, fast=fast)[0]
    rows, columns = np.nonzero(shots)
    offsets = np.concatenate([[0], np.cumsum(np.bincount(rows, minlength=len(shots)))])
    assert np.array_equal(lazy.decode_shots_sparse(offsets, columns, shots[rows, columns]),
                          ready.decode_shots_sparse(offsets, columns, shots[rows, columns]))


def test_no_graph_is_made_while_the_answers_are_certain(monkeypatch):
    # By blocks of shots. Small calls keep their tables until better ones pay (test_few_shots.py).
    monkeypatch.setattr(matching, "_FEW_SHOTS", 0)
    monkeypatch.setattr(matching, "_MORE_SHOTS", 0)
    dem = _repetition(5, 40, p=0.001)
    shots = np.zeros((3, dem.num_detectors), dtype=np.uint8)
    shots[1, 7] = shots[2, 20] = shots[2, 24] = 1
    lazy, ready = _both(dem, monkeypatch)
    assert np.array_equal(lazy.decode_shots(shots), ready.decode_shots(shots))
    assert "_matching" not in lazy.__dict__
    again = pickle.loads(pickle.dumps(lazy))
    assert np.array_equal(again.decode_shots(shots), ready.decode_shots(shots))
    # A `fast` decoder makes no tables. Once its shots have taken as long as the graph would, PyMatching decodes them.
    lazy, ready = _both(dem, monkeypatch, fast=True)
    assert np.array_equal(lazy.decode_shots(shots), ready.decode_shots(shots))
    assert "_matching" not in lazy.__dict__
    monkeypatch.setattr(matching, "_GRAPH_SECONDS_PER_EDGE", 0.0)
    assert np.array_equal(lazy.decode_shots(shots), ready.decode_shots(shots))
    assert "_matching" in lazy.__dict__ and lazy._first[0] is False


def test_shots_that_pymatching_refuses(monkeypatch):
    # Detectors 0 to 2 have no boundary, so an odd number of events there has no correction.
    mechanisms = [ErrorMechanism(0.01, [g]) for g in ({0: 1, 1: 1, 5: 1}, {1: 1, 2: 1}, {3: 1, 4: 1}, {4: 1, 5: 1})]
    dem = DetectorErrorModel(2, 5, 1, mechanisms)
    shots = np.array([[(s >> i) & 1 for i in range(5)] for s in range(32)])
    for fast in (False, True):
        lazy, ready = _both(dem, monkeypatch, fast=fast)
        assert np.array_equal(lazy.decode_shots(shots), ready.decode_shots(shots))
        for shot in shots:
            lazy = _both(dem, monkeypatch, fast=fast)[0]
            assert np.array_equal(lazy.decode_shots(shot[None]), ready.decode_shots(shot[None]))


def test_another_thread_ends_the_first_shots(monkeypatch):
    monkeypatch.setattr(matching, "_FEW_SHOTS", 0)       # by blocks of shots
    monkeypatch.setattr(matching, "_MORE_SHOTS", 0)
    dem = _repetition(5, 40, p=0.001)
    shots = np.asarray(dem.compile_sampler(4).sample(200)[0])
    rows, columns = np.nonzero(shots)
    offsets = np.concatenate([[0], np.cumsum(np.bincount(rows, minlength=len(shots)))])
    lazy, ready = _both(dem, monkeypatch)
    tables = matching.CompiledMatchingDecoder._first_tables
    ended = []

    def ends(self):
        """What a thread sees when another one makes PyMatching's graph right after its check."""
        found = tables(self)
        if found is not None:
            self._matching
            assert tables(self) is None and self._first[0] is False
            ended.append(self)
        return found

    monkeypatch.setattr(matching.CompiledMatchingDecoder, "_first_tables", ends)
    want = ready.decode_shots(shots)
    assert np.array_equal(lazy.decode_shots(shots), want)
    lazy = _both(dem, monkeypatch)[0]
    assert np.array_equal(lazy.decode_shots_sparse(offsets, columns, shots[rows, columns]), want)
    assert len(ended) == 2


@pytest.mark.parametrize("weights, share", ((1, 50), (2, 50), (3, 8), (7, 8)))
def test_dense_first_shots_go_to_pymatching(weights, share, monkeypatch):
    monkeypatch.setattr(matching, "_FEW_SHOTS", 0)       # by blocks of shots
    monkeypatch.setattr(matching, "_MORE_SHOTS", 0)
    monkeypatch.setattr(matching, "_DENSEST_FIRST", 1 / 8)
    monkeypatch.setattr(matching, "_DENSEST_TIED", 1 / 50)
    n = 400
    dem = DetectorErrorModel(2, n, 1, [ErrorMechanism(0.01 + 0.003 * (i % weights), [{i: 1, n: i % 2}])
                                       for i in range(n)])
    for fired, first in ((n // share, True), (n // share + 1, False)):
        shots = np.zeros((2, n), dtype=np.uint8)
        shots[1, :fired] = 1
        lazy, ready = _both(dem, monkeypatch)
        assert np.array_equal(lazy.decode_shots(shots), ready.decode_shots(shots))
        assert ("_matching" not in lazy.__dict__) == (lazy._first[1] > 0) == first


@pytest.mark.parametrize("sparse", (False, True))
def test_a_long_call_makes_the_tables_and_no_graph(sparse, monkeypatch):
    monkeypatch.setattr(matching, "jit_enabled", lambda: True)    # the native tables need no numba
    dem = _repetition(5, 20, 2, p=0.003)
    lazy, ready = _both(dem, monkeypatch)
    shots = np.asarray(dem.compile_sampler(1).sample(2000)[0])
    # The shots with events and without a tie.
    shots = shots[shots.any(axis=1)][:400]
    shots = shots[[r for r in range(len(shots)) if "_matching" not in _after(dem, shots[r:r + 1], monkeypatch).__dict__]]
    want = ready.decode_shots(shots)
    assert len(shots) > 300

    def decode(decoder, rows):
        if not sparse:
            return decoder.decode_shots(rows)
        shot, detector = np.nonzero(rows)
        offsets = np.r_[0, np.cumsum(np.bincount(shot, minlength=len(rows)))]
        return decoder.decode_shots_sparse(offsets, detector, rows[shot, detector])

    # Calls of up to 4096 shots have a way of their own.
    monkeypatch.setattr(matching, "_FEW_SHOTS", 0)
    monkeypatch.setattr(matching, "_MORE_SHOTS", 0)
    monkeypatch.setattr(matching, "_BLOCK_ENTRIES", 64 * lazy._num_nodes)
    monkeypatch.setattr(matching, "_NATIVE_BUILD_SECONDS_PER_EDGE", (0.0, 0.0))
    # Known before the first shot, from the least time per shot.
    monkeypatch.setattr(matching, "_NATIVE_BUILD_SECONDS", 1e-9)
    assert np.array_equal(decode(lazy, shots), want)
    assert lazy._certified and lazy._first == [False, 0.0, 0] and "_matching" not in lazy.__dict__
    # Known from the time of the first block, in the middle of a call.
    lazy = _both(dem, monkeypatch)[0]
    monkeypatch.setattr(matching, "_FIRST_SECONDS_PER_EDGE", 0.0)
    assert np.array_equal(decode(lazy, shots), want)
    assert lazy._certified and lazy._first[0] is False and lazy._first[2] == 1 and "_matching" not in lazy.__dict__
    # Known from the calls before this one.
    lazy = _both(dem, monkeypatch)[0]
    monkeypatch.setattr(matching, "_NATIVE_BUILD_SECONDS", 1.0)
    assert np.array_equal(decode(lazy, shots[:1]), want[:1]) and lazy._certified is None
    lazy._first[1] = 1.0
    assert np.array_equal(decode(lazy, shots[1:2]), want[1:2]) and lazy._certified
    assert "_matching" not in lazy.__dict__


def _after(dem, shots, monkeypatch):
    decoder = _both(dem, monkeypatch)[0]
    decoder.decode_shots(shots)
    return decoder


def _chain(n, ends):
    # Detector n has no edge, which does not count.
    return DetectorErrorModel(2, n + 1, 1, [ErrorMechanism(0.01, [{i: 1, i + 1: 1}]) for i in range(n - 1)]
                              + [ErrorMechanism(0.01, [{i: 1, **({n + 1: 1} if i else {})}]) for i in ends])


@pytest.mark.parametrize("n, ends, depth", ((81, (0, 80), 41), (81, (0,), 81), (81, (), np.inf), (1201, (0, 1200), 601),
                                            (1201, (0,), 1201)))
def test_deep_graphs_start_without_pymatching(n, ends, depth, monkeypatch):
    dem = _chain(n, ends)
    shots = np.zeros((1, n + 1), dtype=np.uint8)
    shots[0, 5:7] = shots[0, n // 2:n // 2 + 2] = 1
    lazy, ready = _both(dem, monkeypatch)
    tables = _backend._native().match_tables_local(n, lazy.edge_u, lazy.edge_v, lazy.edge_weight, lazy.edge_obs)
    assert tables.depth == pytest.approx(depth) and tables.weights == 1
    assert np.array_equal(lazy.decode_shots(shots), ready.decode_shots(shots))
    assert ("_matching" in lazy.__dict__) == (depth == np.inf)


def test_a_shot_that_takes_too_much_work_goes_to_pymatching(monkeypatch):
    # Two events in the middle of a wide grid are far from each other and from the boundary.
    W = 120
    at = np.arange(W * W).reshape(W, W)
    rng = np.random.default_rng(1)
    pairs = [*zip(at[:, :-1].ravel(), at[:, 1:].ravel()), *zip(at[:-1].ravel(), at[1:].ravel())]
    dem = DetectorErrorModel(2, W * W, 1, [ErrorMechanism(float(rng.uniform(0.001, 0.02)), [{int(a): 1, int(b): 1}]) for a, b in pairs]
                             + [ErrorMechanism(0.01, [{int(a): 1, W * W: 1}]) for a in at[:, 0]]
                             + [ErrorMechanism(0.01, [{int(a): 1}]) for a in at[:, -1]])
    shots = np.zeros((2, W * W), dtype=np.uint8)
    shots[0, [at[60, 60], at[60, 61]]] = 1
    shots[1, [at[30, 45], at[90, 75], at[60, 60]]] = 1
    lazy, ready = _both(dem, monkeypatch)
    for shot, graph in zip(shots, (False, True)):
        assert np.array_equal(lazy.decode_shots(shot[None]), ready.decode_shots(shot[None]))
        assert ("_matching" in lazy.__dict__) == graph


@pytest.mark.parametrize("q", (2, 3))
def test_first_shots_on_threads(q, monkeypatch):
    from shepherd.decoders import _threads

    monkeypatch.setattr(_threads, "_SECONDS_PER_THREAD", 0)
    dem = _repetition(5, 20, q, p=0.03)
    shots = np.asarray(dem.compile_sampler(1).sample(3000)[0])
    lazy, ready = _both(dem, monkeypatch)
    want = ready.decode_shots(shots)
    assert np.array_equal(lazy._decode_shots_threads(shots, 3), want)
    from concurrent.futures import ThreadPoolExecutor

    lazy = _both(dem, monkeypatch)[0]
    with ThreadPoolExecutor(4) as pool:
        parts = list(pool.map(lazy.decode_shots, np.array_split(shots, 12)))
    assert np.array_equal(np.concatenate(parts), want)


def test_local_tables_refuse_what_they_cannot_hold():
    make = _backend._native().match_tables_local
    # int64 as the decoder passes them, since NumPy 1 makes int32 on Windows.
    u, v, far, obs = (np.array(a, dtype=np.int64) for a in ([0, 0], [1, -1], [1, -2], [[1], [0]]))
    w = np.array([1.5, 2.5])
    assert make(2, u, v, w, obs).usable
    for bad in (0.0, -1.0, np.nan, np.inf):
        assert not make(2, u, v, np.array([1.0, bad]), obs).usable
    for args in ((1, u, v, w, obs), (2, u, v[:1], w, obs), (2, u, far, w, obs), (2, u, v, w, obs[:1]),
                 (2, u, v, w, np.zeros((2, 65), dtype=np.int64))):
        with pytest.raises(ValueError):
            make(*args)


_LITTLE_MEMORY = """
import resource, sys
import numpy as np
from sdim.dem import DetectorErrorModel, ErrorMechanism
from shepherd import Decoder

def used():
    with open("/proc/self/status") as status:
        return next(int(line.split()[1]) for line in status if line.startswith("VmSize:")) * 1024

n = 30000
dem = DetectorErrorModel(2, n, 1, [ErrorMechanism(0.01, [{i: 1, i + 1: 1}]) for i in range(n - 1)]
                         + [ErrorMechanism(0.004, [{i: 1, n: i % 2}]) for i in range(n)])
shot = np.zeros((1, n), dtype=np.uint8)
shot[0, [3, 700, 701, 9000]] = 1
name = sys.argv[1]
def run():
    return Decoder.create(name).compile_decoder_for_dem(dem).decode_shots(shot)
# Keep the first decoder alive. If its storage is freed before measuring VmSize,
# the next decoder can fit in the same arena even with no room to grow.
reference = Decoder.create(name).compile_decoder_for_dem(dem)
want = reference.decode_shots(shot)
hard = resource.getrlimit(resource.RLIMIT_AS)[1]
failed = 0
for room in range(0, 24 << 20, 1 << 19):
    resource.setrlimit(resource.RLIMIT_AS, (used() + room, hard))
    try:
        got = run()
    except MemoryError:
        failed += 1
        continue
    finally:
        resource.setrlimit(resource.RLIMIT_AS, (hard, hard))
    assert np.array_equal(got, want)
assert np.array_equal(run(), want)
assert np.array_equal(reference.decode_shots(shot), want)
print("failed" if failed else "none")
"""


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="reads /proc and sets RLIMIT_AS")
@pytest.mark.parametrize("name", ("pymatching", "union_find"))
def test_too_little_memory_is_a_memory_error(name):
    done = subprocess.run([sys.executable, "-P", "-c", _LITTLE_MEMORY, name], capture_output=True, text=True, timeout=120)
    assert (done.returncode, done.stdout.strip()) == (0, "failed"), done.stderr


_LITTLE_MEMORY_IN_A_SHOT = """
import resource
import numpy as np
from sdim import _native

def used():
    with open("/proc/self/status") as status:
        return next(int(line.split()[1]) for line in status if line.startswith("VmSize:")) * 1024

n = 200000                     # malloc then maps each array over the nodes anew
rng = np.random.default_rng(1)
u = np.concatenate([np.arange(n - 1), np.arange(n)])
v = np.concatenate([np.arange(1, n), np.full(n, -1)])
weight = np.concatenate([np.full(n - 1, 1.0), rng.integers(3, 6, n).astype(float)])
obs = np.zeros((len(u), 1), dtype=np.int64)
obs[n - 1:, 0] = rng.integers(0, 2, n)
def decode(tables, events):
    out, rest = np.zeros((1, 1), dtype=np.int64), np.empty(1, dtype=np.int64)
    left = _native.decode_match_sparse(tables, np.array([0, len(events)]), events, packed, out, rest)
    return -1 if left else int(out[0, 0])
packed = np.empty((1, (n + 7) // 8), dtype=np.uint8)
shots = [np.sort(rng.choice(2000, 60, replace=False)) for _ in range(8)]
fresh = lambda: _native.match_tables_local(n, u, v, weight, obs)
want = [decode(fresh(), events) for events in shots]
hard = resource.getrlimit(resource.RLIMIT_AS)[1]
failed = 0
for room in range(0, 20 << 20, 1 << 18):
    tables = fresh()
    resource.setrlimit(resource.RLIMIT_AS, (used() + room, hard))
    try:
        decode(tables, shots[0])
    except MemoryError:
        failed += 1
    finally:
        resource.setrlimit(resource.RLIMIT_AS, (hard, hard))
    assert [decode(tables, events) for events in shots] == want, room
print("failed" if failed > 5 else failed)
"""


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="reads /proc and sets RLIMIT_AS")
def test_a_decoder_still_works_after_too_little_memory():
    done = subprocess.run([sys.executable, "-P", "-c", _LITTLE_MEMORY_IN_A_SHOT], capture_output=True, text=True,
                          timeout=120, env={**os.environ, "MALLOC_MMAP_THRESHOLD_": "65536"})
    assert (done.returncode, done.stdout.strip()) == (0, "failed"), done.stderr


# operator new for the whole process. After arm(n, all) request n of this thread fails, with `all` also every later one.
_FAILING_NEW = """
#include <cstdlib>
#include <new>
static thread_local long left_ = -1, seen_ = 0;
static thread_local bool all_ = false;
extern "C" void arm(long n, int all) { left_ = n; all_ = all; seen_ = 0; }
extern "C" long disarm() { left_ = -1; return seen_; }
static void* get(std::size_t n) {
    if (left_ >= 0) {
        const long now = seen_++;
        if (now == left_ || (all_ && now > left_)) throw std::bad_alloc();
    }
    if (void* p = std::malloc(n ? n : 1)) return p;
    throw std::bad_alloc();
}
void* operator new(std::size_t n) { return get(n); }
void* operator new[](std::size_t n) { return get(n); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
"""

_ONE_REQUEST_FAILS = """
import collections, ctypes, os, sys
import numpy as np
from sdim import _native
from shepherd.decoders import pymatching_binarized_qudit_syndromes as matching

matching.jit_enabled = lambda: True    # the native tables need no numba
new = ctypes.PyDLL(os.environ["LD_PRELOAD"])
new.arm.argtypes, new.disarm.restype = (ctypes.c_long, ctypes.c_int), ctypes.c_long
rng = np.random.default_rng(5)
certified = sys.argv[1] == "certified"
W = 40 if certified else 20
n = W * W
at = np.arange(n).reshape(W, W)
u = np.concatenate([at[:, :-1].ravel(), at[:-1].ravel(), at[:, 0], at[:, -1]])
v = np.concatenate([at[:, 1:].ravel(), at[1:].ravel(), np.full(2 * W, -1)])
weight = rng.integers(1, 60, len(u)).astype(float)
obs = np.zeros((len(u), 1), dtype=np.int64)
obs[-2 * W:-W] = 1

def fresh():
    if not certified:
        return _native.match_tables_local(n, u, v, weight, obs)
    ones = np.ones(len(u), dtype=np.int64)
    decoder = matching.CompiledMatchingDecoder(dimension=2, num_detectors=n, num_observables=1, edge_u=u, edge_cu=ones,
                                               edge_v=v, edge_cv=ones, edge_obs=obs, edge_weight=weight)
    decoder._build_lift()
    return matching._match_tables(decoder, matching._masks_and_tables(decoder)[1])

def decode(tables, events):
    out, rest, packed = np.zeros((1, 1), np.int64), np.empty(1, np.int64), np.empty((1, (n + 7) // 8), np.uint8)
    left = _native.decode_match_sparse(tables, np.array([0, len(events)]), events, packed, out, rest)
    return -1 if left else int(out[0, 0])

def drawn():
    if certified:
        # Few events far apart need the longer lists.
        return np.sort(rng.choice(n, int(rng.integers(5, 12)), replace=False))
    fired = np.zeros(n + 1, dtype=np.int64)
    edges = rng.random(len(u)) < 0.06
    np.add.at(fired, u[edges], 1)
    np.add.at(fired, v[edges], 1)
    return np.flatnonzero(fired[:n] & 1)

shots = [drawn() for _ in range(31)]
want = [decode(fresh(), events) for events in shots]
assert sum(w >= 0 for w in want) > 20

def agree(a, b):
    # Tables that have lists already may solve a shot that new ones leave to PyMatching.
    return a == b or a < 0 or b < 0

seen = collections.Counter()
for first in range(2):
    new.arm(10 ** 9, 0)
    tables = fresh()
    new.disarm()
    new.arm(10 ** 9, 0)
    decode(tables, shots[first])
    for k in range(new.disarm()):
        for every in (0, 1):
            tables = fresh()
            pid = os.fork()
            if pid == 0:
                os.close(2)
                failed = got = None
                new.arm(k, every)
                try:
                    got = decode(tables, shots[first])
                except MemoryError:
                    failed = True
                new.disarm()
                right = ((failed or agree(got, want[first]))
                         and all(agree(decode(tables, events), w) for events, w in zip(shots, want)))
                os._exit(1 if not right else 0 if failed else 2)
            status = os.waitpid(pid, 0)[1]
            seen["signal" if os.WIFSIGNALED(status) else ("failed", "WRONG", "no failure")[os.WEXITSTATUS(status)]] += 1
print(dict(seen))
"""


@pytest.mark.skipif(not sys.platform.startswith("linux") or shutil.which("c++") is None,
                    reason="needs LD_PRELOAD and a compiler")
@pytest.mark.parametrize("tables", ("local", "certified"))
def test_every_failing_request_of_a_shot_leaves_the_tables_usable(tables, tmp_path):
    source, library = tmp_path / "new.cpp", tmp_path / "new.so"
    source.write_text(_FAILING_NEW)
    subprocess.run(["c++", "-O1", "-shared", "-fPIC", "-o", str(library), str(source)], check=True, timeout=60)
    done = subprocess.run([sys.executable, "-P", "-c", _ONE_REQUEST_FAILS, tables], capture_output=True, text=True,
                          timeout=200, env={**os.environ, "LD_PRELOAD": str(library)})
    assert done.returncode == 0, done.stderr
    seen = ast.literal_eval(done.stdout)
    assert set(seen) == {"failed"} and seen["failed"] > 50, seen


@pytest.mark.parametrize("q", (2, 3))
def test_models_without_detectors_or_errors(q):
    generator = {0: 1}
    for dem, shape in ((DetectorErrorModel(q, 0, 0, []), (2, 0)), (DetectorErrorModel(q, 3, 1, []), (2, 3)),
                       (DetectorErrorModel(q, 0, 1, [ErrorMechanism(0.1, [generator])]), (2, 0)),
                       (DetectorErrorModel(q, 3, 0, [ErrorMechanism(0.1, [generator])]), (2, 3)),
                       (DetectorErrorModel(q, 3, 1, [ErrorMechanism(0.0, [generator])]), (2, 3))):
        for name in ("pymatching", "union_find"):
            got = Decoder.create(name).compile_decoder_for_dem(dem).decode_shots(np.ones(shape, dtype=np.uint8))
            with _backend._without_native():
                want = Decoder.create(name).compile_decoder_for_dem(dem).decode_shots(np.ones(shape, dtype=np.uint8))
            assert got.dtype == want.dtype and np.array_equal(got, want)


_INTERRUPTS = """
import signal, sys
import numpy as np
from sdim import dem as models
from sdim.dem import DetectorErrorModel, ErrorMechanism
from shepherd import Decoder

def stop(*args):
    raise KeyboardInterrupt

name, path, n = sys.argv[1], sys.argv[2], 30000
models._LARGE_FILE = 0
DetectorErrorModel(2, n, 1, [ErrorMechanism(0.01, [{i: 1, i + 1: 1}]) for i in range(n - 1)]
                   + [ErrorMechanism(0.004, [{i: 1, n: i % 2}]) for i in range(n)]).write_to_file(path)
shot = np.zeros((1, n), dtype=np.uint8)
shot[0, [3, 700, 701, 9000]] = 1
def run(kept):
    kept.append(Decoder.create(name).compile_decoder_for_dem(DetectorErrorModel.read_from_file(path)))
    return kept[0].decode_shots(shot)
want = run([])
signal.signal(signal.SIGALRM, stop)
stopped = 0
for k in range(150):
    kept, got = [], None
    try:
        signal.setitimer(signal.ITIMER_REAL, 1e-4 * (k + 1))
        got = run(kept)
        signal.setitimer(signal.ITIMER_REAL, 0)
    except KeyboardInterrupt:
        stopped += 1
    assert got is None or np.array_equal(got, want)
    if kept:                              # a decoder whose first shot was stopped still decodes
        assert np.array_equal(kept[0].decode_shots(shot), want)
assert np.array_equal(run([]), want)
print("stopped" if stopped > 10 else stopped)
"""


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="uses setitimer")
@pytest.mark.parametrize("name", ("pymatching", "union_find"))
def test_an_interrupt_leaves_everything_usable(name, tmp_path):
    done = subprocess.run([sys.executable, "-P", "-c", _INTERRUPTS, name, str(tmp_path / "model.qdem")],
                          capture_output=True, text=True, timeout=120)
    assert (done.returncode, done.stdout.strip()) == (0, "stopped"), done.stderr
