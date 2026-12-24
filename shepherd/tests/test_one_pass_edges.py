"""
The edges of large models are merged in one pass over the mechanisms, and the first shots of a large
"pymatching" decoder are decoded without PyMatching's graph. The edges are compared with the loops
in Python and the predictions with PyMatching's.
"""

import pickle
import random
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
    # Once the shots have taken as long as the graph would, PyMatching decodes them.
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
    u, v, w, obs = np.array([0, 0]), np.array([1, -1]), np.array([1.5, 2.5]), np.array([[1], [0]])
    assert make(2, u, v, w, obs).usable
    for bad in (0.0, -1.0, np.nan, np.inf):
        assert not make(2, u, v, np.array([1.0, bad]), obs).usable
    for args in ((1, u, v, w, obs), (2, u, v[:1], w, obs), (2, u, np.array([1, -2]), w, obs), (2, u, v, w, obs[:1]),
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
want = run()
hard = resource.getrlimit(resource.RLIMIT_AS)[1]
failed = 0
for room in range(0, 24 << 20, 1 << 19):
    got = None
    resource.setrlimit(resource.RLIMIT_AS, (used() + room, hard))
    try:
        got = run()
    except MemoryError:
        failed += 1
    finally:
        resource.setrlimit(resource.RLIMIT_AS, (hard, hard))
    assert got is None or np.array_equal(got, want)
assert np.array_equal(run(), want)
print("failed" if failed else "none")
"""


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="reads /proc and sets RLIMIT_AS")
@pytest.mark.parametrize("name", ("pymatching", "union_find"))
def test_too_little_memory_is_a_memory_error(name):
    done = subprocess.run([sys.executable, "-P", "-c", _LITTLE_MEMORY, name], capture_output=True, text=True, timeout=120)
    assert (done.returncode, done.stdout.strip()) == (0, "failed"), done.stderr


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
