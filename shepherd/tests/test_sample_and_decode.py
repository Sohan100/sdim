"""
The loop that samples and decodes (docs/design/sample-and-decode.md) against two separate calls: the same predictions, counts and
place of the sampler, bit for bit.
"""

import multiprocessing
import os
import subprocess
import sys
import threading

import numpy as np
import pytest
from sdim import _backend
from sdim.dem import DetectorErrorModel, ErrorMechanism

from shepherd.decoder import Decoder
from shepherd import worker
from shepherd.decoders import _sample_decode as loop, union_find

pytestmark = pytest.mark.skipif(not hasattr(_backend._native(), "sample_decode"), reason="needs sdim's C++ extension")

PRIMES = (2, 3, 5, 65537)


@pytest.fixture(autouse=True, params=(0, 1), ids=("loop", "short runs apart"))
def fewest(request, monkeypatch):
    """With 0 a run of a few shots goes through the loop too."""
    monkeypatch.setattr(loop, "_FEWEST_TILES", request.param)


def chain(q, detectors=40, p=0.02, observables=2, sure=False):
    """Two rows of detectors with errors between neighbours, ends at a boundary, and observables that some errors move."""
    rng = np.random.default_rng(q * 1000 + detectors)
    half = detectors // 2

    def error(at, rate):
        moved = {detectors + o: int(rng.integers(1, q)) for o in range(observables) if rng.random() < 0.3}
        return ErrorMechanism(rate, [{**at, **moved}])

    errors = []
    for row in range(2):
        first = row * half
        errors += [error({first: 1}, p), error({first + half - 1: q - 1}, p)]
        errors += [error({first + a: q - 1, first + a + 1: 1}, p * rng.uniform(0.5, 1.5)) for a in range(half - 1)]
    errors += [error({a: q - 1, a + half: 1}, p / 2) for a in range(half)]
    if sure:    # a uniform multiple in every shot
        errors.append(error({3: 1}, 1 - 1 / q))
    return DetectorErrorModel(q, detectors, observables, errors)


def compiled(name, dem, **options):
    return Decoder.lookup(name)(**options).compile_decoder_for_dem(dem)


def sampler_of(dem, before=0, seed=7):
    sampler = dem.compile_sampler(seed, dtype="auto")
    if before:
        sampler.sample(before)
    return sampler


def apart(dem, decoder, shots, before=0, postselect=None):
    """What the loop has to give, from `sample_sparse` and the decoder's own call, and the rows after it."""
    sampler = sampler_of(dem, before)
    if postselect is None:
        rows, obs = sampler.sample_sparse(shots)
        discards = 0
    else:
        rows, obs, discards = sampler.sample_sparse(shots, postselect=postselect)
    found, large = loop._decoded(decoder, rows.offsets, rows.detector_index, rows.value, dem.num_observables)
    wrong = int((found != obs).any(axis=1).sum())
    return (shots, wrong, discards, int(np.count_nonzero(large))), found, sampler.sample(5)


def check(dem, decoder, shots, before=0, postselect=None, threads=1):
    counts, found, after = apart(dem, decoder, shots, before, postselect)
    sampler = sampler_of(dem, before)
    made = loop.count_errors(sampler, decoder, shots, postselect=postselect, predictions=postselect is None, threads=threads)
    assert made[:4] == counts
    if postselect is None:
        assert made.predictions.dtype == np.int64 and np.array_equal(made.predictions, found)
    for a, b in zip(sampler.sample(5), after):
        assert np.array_equal(a, b)
    return made


@pytest.mark.parametrize("threads", (1, 4))
@pytest.mark.parametrize("weighting", (None, "both"))
@pytest.mark.parametrize("q", PRIMES)
def test_union_find(q, weighting, threads):
    dem = chain(q)
    decoder = compiled("union_find", dem, _weighting=weighting)
    size = sampler_of(dem)._events.plan.shots
    assert size == 1024
    made = check(dem, decoder, 9 * size + 17, threads=threads)
    assert made.errors > 0
    for before, shots in ((0, 1), (0, size - 1), (0, size), (0, size + 1), (size - 1, 1), (size - 1, 2), (size, size), (5, 20),
                          (5, size - 5), (3, 3 * size), (0, 0), (7, 0)):
        check(dem, decoder, shots, before, threads=threads)


@pytest.mark.parametrize("threads", (1, 4))
@pytest.mark.parametrize("q", (2, 4, 6, 65537))
def test_no_decoder(q, threads):
    dem = chain(q, sure=q < 7)
    decoder = compiled("none", dem)
    for before, shots in ((0, 5000), (1000, 48), (1023, 2), (1024, 1024)):
        check(dem, decoder, shots, before, threads=threads)


@pytest.mark.parametrize("q", PRIMES)
def test_postselection(q):
    dem = chain(q)
    decoder = compiled("union_find", dem)
    for chosen in ([], [0, 5, 39], list(range(40)), np.arange(40) % 3 == 0):
        for threads in (1, 4):
            made = check(dem, decoder, 5000, 100, postselect=np.asarray(chosen, dtype=bool if len(chosen) and type(chosen) is
                                                                        np.ndarray else np.int64), threads=threads)
        assert (made.discards > 0) == (len(chosen) > 0)


@pytest.mark.parametrize("q", (2, 3, 65537))
def test_shots_that_the_kernel_leaves(q):
    """With a lower limit it leaves some or all of the shots, and Python decodes them with the same limits."""
    dem = chain(q, p=0.05)
    decoder = compiled("union_find", dem, max_cluster_cells=1)
    left = []
    decoded = loop._decoded
    for limit in (1, 6, 40):
        want = apart(dem, decoder, 3000, 50)
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(union_find, "DENSE_FALLBACK_MAX_CELLS", limit)
            patch.setattr(loop, "_decoded", lambda *args: left.append(len(args[1]) - 1) or decoded(*args))
            for threads in (1, 4):
                sampler = sampler_of(dem, 50)
                made = loop.count_errors(sampler, decoder, 3000, predictions=True, threads=threads)
                assert made[:4] == want[0] and np.array_equal(made.predictions, want[1])
    assert max(left) > 1000 > min(left) > 0


def test_large_clusters_are_counted():
    dem = chain(3, p=0.05)
    decoder = compiled("union_find", dem, max_cluster_cells=8)
    made = check(dem, decoder, 4000, threads=4)
    assert 0 < made.sparse_path_shots < 4000


@pytest.mark.parametrize("q", (2, 3, 65537))
def test_many_native_calls_and_several_runs(q, monkeypatch):
    dem = chain(q)
    decoder = compiled("union_find", dem)
    monkeypatch.setattr(loop, "_LEFT_BYTES", 1)
    for threads in (1, 3):
        check(dem, decoder, 8000, 500, threads=threads)
    sampler, whole = sampler_of(dem), apart(dem, decoder, 6000)
    parts = [loop.count_errors(sampler, decoder, n, predictions=True) for n in (1, 1022, 2, 3000, 1975)]
    assert np.array_equal(np.concatenate([part.predictions for part in parts]), whole[1])
    assert sum(part.errors for part in parts) == whole[0][1]


@pytest.mark.parametrize("q", (2, 3, 65537))
@pytest.mark.parametrize("p", (1e-4, 0.2))
def test_rows_from_the_events_and_through_dense_tiles(q, p):
    dem = chain(q, 200, p)
    check(dem, compiled("none", dem), 4000, 10, threads=4)
    check(dem, compiled("union_find", dem), 1500, 10, threads=4)


@pytest.mark.parametrize("isa", ("avx512", "avx2", "neon", "scalar"))
def test_instruction_sets(isa):
    for q in (2, 3):
        dem = chain(q)
        decoder = compiled("union_find", dem)
        want = apart(dem, decoder, 3000)
        sampler = sampler_of(dem)
        sampler._events._isa = isa
        try:
            made = loop.count_errors(sampler, decoder, 3000, predictions=True)
        except ValueError:
            pytest.skip("not on this machine")
        assert made[:4] == want[0] and np.array_equal(made.predictions, want[1])


def test_small_models():
    for detectors, observables, errors in ((3, 0, [ErrorMechanism(0.1, [{0: 1, 1: 1}])]), (0, 2, [ErrorMechanism(0.1, [{0: 1}])]),
                                           (3, 1, []), (1, 1, [ErrorMechanism(0.3, [{0: 1, 1: 1}])])):
        dem = DetectorErrorModel(2, detectors, observables, errors)
        for name in ("none", "union_find"):
            decoder = compiled(name, dem)
            if loop.count_errors(sampler_of(dem), decoder, 10) is not None:
                check(dem, decoder, 3000, 3, threads=2)


def test_a_call_that_raises_leaves_the_place(monkeypatch):
    dem = chain(2, p=0.05)
    decoder = compiled("union_find", dem, max_cluster_cells=1)
    sampler = sampler_of(dem, 10)

    def broken(*args):
        raise RuntimeError("stop")

    monkeypatch.setattr(union_find, "DENSE_FALLBACK_MAX_CELLS", 0)
    monkeypatch.setattr(loop, "_decoded", broken)
    with pytest.raises(RuntimeError, match="stop"):
        loop.count_errors(sampler, decoder, 5000)
    assert np.array_equal(sampler.sample(9)[0], sampler_of(dem, 10).sample(9)[0])


def test_what_the_loop_refuses():
    dem = chain(2)
    sampler, decoder = sampler_of(dem), compiled("union_find", dem)
    with pytest.raises(ValueError, match="negative number|cannot draw"):
        loop.count_errors(sampler, decoder, -1)
    with pytest.raises(ValueError, match="no predictions"):
        loop.count_errors(sampler, decoder, 5, postselect=[1], predictions=True)
    with pytest.raises(ValueError, match="different models"):
        loop.count_errors(sampler, compiled("union_find", chain(2, 30)), 5)
    assert loop.count_errors(sampler, object(), 5) is None
    assert loop.count_errors(object(), decoder, 5) is None


def batch(dem, name, shots, seed, chosen=()):
    """`run_batch` of a task with a seeded sampler."""
    state = worker.WorkerState({"t": worker.WorkerTask("t", dem.dimension, dem, name, tuple(chosen))}, {})
    compiled_task = worker._get_compiled("t", state)
    compiled_task.sampler = dem.compile_sampler(seed, dtype=compiled_task.sampler.dtype)
    stats = [worker.run_batch("t", n, state)[1] for n in shots]
    return [(s.shots, s.errors, s.discards, s.sparse_path_shots) for s in stats], compiled_task.sampler.sample(4)[0]


@pytest.mark.parametrize("name, q", [("union_find", 2), ("union_find", 3), ("union_find", 65537), ("none", 2), ("none", 6)])
@pytest.mark.parametrize("chosen", ((), (0, 7)))
def test_run_batch_counts_the_same_through_the_loop(name, q, chosen, monkeypatch):
    dem, shots = chain(q), (1, 1023, 1024, 5000, 7, 2048)
    calls = []
    count = loop.count_errors
    monkeypatch.setattr(loop, "count_errors", lambda *args, **options: calls.append(args[2]) or count(*args, **options))
    made = batch(dem, name, shots, 11, chosen)
    taken = [1024, 5000, 2048] if name == "union_find" else []
    assert calls == taken
    monkeypatch.setattr(worker, "_LOOP_SHOTS", 1 << 60)
    want = batch(dem, name, shots, 11, chosen)
    assert calls == taken
    assert made[0] == want[0] and np.array_equal(made[1], want[1])


@pytest.mark.parametrize("q", (2, 3, 65537))
@pytest.mark.parametrize("calls", ("b2048 b3000", "s100 b2048 s5000 b1500 s3", "b2048 s2000 p1024 b1024", "e2048 b2048 s7"))
def test_the_first_loop_of_a_process(q, calls):
    """
    A sampler that still has the stream of its first rows gives the loop the same shots, before and after calls of its own.
    In `calls` b is a batch, s and p are `sample`, dense and with post-selection, and e is a batch that raises.
    """
    code = f"""
import numpy as np
from sdim.dem import DetectorErrorModel, ErrorMechanism
from shepherd import worker
from shepherd.decoders import _sample_decode as loop
q, found = {q}, []
for shots in (1024, 1 << 60):
    dem = DetectorErrorModel(q, 40, 1, [ErrorMechanism(0.03, [{{i: 1, i + 1: q - 1}}]) for i in range(40)])
    state = worker.WorkerState({{"t": worker.WorkerTask("t", q, dem, "union_find", ())}}, {{}})
    task = worker._get_compiled("t", state)
    task.sampler = dem.compile_sampler(5, dtype="auto")
    worker._LOOP_SHOTS = shots
    found.append([])
    for call in {calls!r}.split():
        kind, n = call[0], int(call[1:])
        if kind == "b":
            stats = worker.run_batch("t", n, state)[1]
            found[-1].append((stats.shots, stats.errors, stats.discards, stats.sparse_path_shots))
        elif kind != "e":
            rows = task.sampler.sample(n, postselect=[0] if kind == "p" else None)
            found[-1].append([np.asarray(a).tobytes() for a in rows])
        elif shots == 1024:
            original, loop.Counts = loop.Counts, None       # raises after the last tile
            try:
                worker.run_batch("t", n, state)
            except TypeError:
                loop.Counts = original
            assert loop.Counts is original
assert found[0] == found[1]
"""
    subprocess.run([sys.executable, "-c", code], check=True, timeout=300)


def test_a_subclass_of_a_decoder_is_asked_itself():
    class Other(union_find.CompiledUnionFind):
        pass

    dem = chain(2)
    decoder = compiled("union_find", dem)
    decoder.__class__ = Other
    assert loop.count_errors(sampler_of(dem), decoder, 3000) is None


def test_decoder_subclass_receives_the_whole_batch(monkeypatch):
    """A decoder subclass has its own calls even if its parent can join sampling and decoding."""
    calls = []

    class Other(union_find.CompiledUnionFind):
        deduplicate_syndromes = False
        prefers_dense_samples = False

        def decode_shots_sparse(self, shot_ptr, detectors, values):
            calls.append(len(shot_ptr) - 1)
            return super().decode_shots_sparse(shot_ptr, detectors, values)

    # At 2,048 detectors the normal batch limit is 4,096 shots.
    dem = chain(2, detectors=2048, p=0.0001)
    state = worker.WorkerState({"t": worker.WorkerTask("t", 2, dem, "union_find", ())}, {})
    task = worker._get_compiled("t", state)
    task.sampler = dem.compile_sampler(31415, dtype=task.sampler.dtype)
    task.decoder.__class__ = Other
    attempted = []
    count = loop.count_errors
    with monkeypatch.context() as m:
        m.setattr(loop, "count_errors", lambda *a, **kw: attempted.append(a[2]) or count(*a, **kw))
        stats = worker.run_batch("t", 9001, state)[1]
    assert calls == [9001]
    assert attempted == []
    continuation = task.sampler.sample(4)[0]
    expected, remaining = batch(dem, "union_find", (9001,), 31415)
    assert [(stats.shots, stats.errors, stats.discards, stats.sparse_path_shots)] == expected
    np.testing.assert_array_equal(continuation, remaining)


def _team_in_child(queue):
    queue.put(loop._team())


def test_a_worker_process_has_one_thread():
    from sdim._lazy_jit import thread_count
    assert loop._team() == thread_count()
    context = multiprocessing.get_context("spawn")
    queue = context.Queue()
    child = context.Process(target=_team_in_child, args=(queue,))
    child.start()
    assert queue.get(timeout=120) == 1
    child.join()


def test_two_threads_on_one_sampler_draw_different_shots():
    dem = chain(3)
    decoder = compiled("union_find", dem)
    sampler = sampler_of(dem)
    made = [[], []]

    def draw(which):
        for _ in range(10):
            made[which].append(loop.count_errors(sampler, decoder, 1500, predictions=True, threads=2).predictions)

    threads = [threading.Thread(target=draw, args=(i,)) for i in range(2)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    whole = loop.count_errors(sampler_of(dem), decoder, 30000, predictions=True).predictions
    parts = {whole[at:at + 1500].tobytes() for at in range(0, 30000, 1500)}
    assert {part.tobytes() for part in made[0] + made[1]} == parts
    assert np.array_equal(sampler.sample(5)[0], sampler_of(dem, 30000).sample(5)[0])


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs fork")
@pytest.mark.filterwarnings("ignore:.*fork.*:DeprecationWarning")
def test_a_forked_child_counts_the_same():
    dem = chain(2)
    decoder = compiled("union_find", dem)
    sampler = sampler_of(dem)
    loop.count_errors(sampler, decoder, 5000, threads=4)
    child = os.fork()
    if child == 0:
        errors = loop.count_errors(sampler, decoder, 50000, threads=4).errors
        os._exit(errors % 251)
    status = os.waitpid(child, 0)[1]
    assert os.waitstatus_to_exitcode(status) == loop.count_errors(sampler, decoder, 50000, threads=4).errors % 251


STOPPED = """
import os, signal, sys, threading, time
sys.path[:0] = {path!r}
from test_sample_and_decode import chain, compiled, loop, np, sampler_of
dem = chain(2, 400, 0.05)
decoder, sampler = compiled("union_find", dem), sampler_of(dem, 10)
loop.count_errors(sampler_of(dem), decoder, 2000)
threading.Timer(0.4, lambda: os.kill(os.getpid(), signal.SIGINT)).start()
start = time.perf_counter()
try:
    loop.count_errors(sampler, decoder, 1 << 40, threads={threads})
except KeyboardInterrupt:
    assert time.perf_counter() - start < 20
    assert np.array_equal(sampler.sample(9)[0], sampler_of(dem, 10).sample(9)[0])
    assert loop.count_errors(sampler, decoder, 2000).shots == 2000
    print("stopped")
"""


@pytest.mark.skipif(os.name == "nt", reason="sends a signal")
@pytest.mark.parametrize("threads", (1, 4))
def test_ctrl_c_leaves_the_sampler_as_it_was(threads):
    text = STOPPED.format(path=[os.path.dirname(__file__), *sys.path], threads=threads)
    done = subprocess.run([sys.executable, "-c", text], capture_output=True, text=True, timeout=300)
    assert done.stdout.strip() == "stopped", done.stderr[-2000:]


@pytest.fixture
def matching(monkeypatch):
    """The matching decoder of a model, with its solver's tables, and with the shots that the loop left to PyMatching."""
    pytest.importorskip("pymatching")
    from shepherd.decoders import pymatching_binarized_qudit_syndromes as module

    monkeypatch.setattr(module, "_BUILD_SCALE", 0)      # the tables are made at once
    monkeypatch.setattr(module, "_RETRY_FRACTION", 1)   # and used however many shots they leave
    left = []
    ask = module.CompiledMatchingDecoder._loop_left
    monkeypatch.setattr(module.CompiledMatchingDecoder, "_loop_left",
                        lambda self, ptr, *rest: left.append(len(ptr) - 1) or ask(self, ptr, *rest))

    def make(dem, **options):
        decoder = compiled("pymatching", dem, **options)
        assert decoder._loop_tables(5000)
        return decoder

    make.left = left
    return make


@pytest.mark.parametrize("threads", (1, 4))
@pytest.mark.parametrize("p", (0.02, 0.1))
def test_matching(matching, p, threads):
    dem = chain(2, p=p)
    decoder = matching(dem)
    assert check(dem, decoder, 9 * 1024 + 17, threads=threads).errors > 0
    for before, shots in ((0, 1), (0, 1023), (0, 1024), (0, 1025), (1023, 2), (5, 1019), (3, 3072), (7, 0)):
        check(dem, decoder, shots, before, threads=threads)
    for chosen in ([0, 5, 39], list(range(40))):
        check(dem, decoder, 5000, 100, postselect=np.array(chosen), threads=threads)


@pytest.mark.parametrize("threads", (1, 4))
def test_matching_with_ties(matching, threads, monkeypatch):
    """Equal weights on a square with an observable on some edges: many shots have two corrections of least weight."""
    side = 6
    def at(x, y):
        return x * side + y
    errors = [ErrorMechanism(0.06, [{at(x, y): 1, at(x + 1, y): 1, **({36: 1} if y == 2 and x == 3 else {})}])
              for x in range(side - 1) for y in range(side)]
    errors += [ErrorMechanism(0.06, [{at(x, y): 1, at(x, y + 1): 1, **({37: 1} if x == y else {})}])
               for x in range(side) for y in range(side - 1)]
    errors += [ErrorMechanism(0.06, [{at(x, 0): 1, 36: 1}]) for x in range(side)]
    errors += [ErrorMechanism(0.06, [{at(x, side - 1): 1}]) for x in range(side)]
    dem = DetectorErrorModel(2, 36, 2, errors)
    decoder = matching(dem)
    for shots in (3000, 9000):
        check(dem, decoder, shots, 40, threads=threads)
    assert sum(matching.left) > 50
    monkeypatch.setattr(loop, "_LEFT_BYTES", 1)     # many native calls
    check(dem, decoder, 9000, 40, threads=threads)


@pytest.mark.parametrize("q", (2, 3, 5))
def test_unread_clusters_are_counted(q):
    """All four paths end at a boundary. Their clusters still contribute to the counter."""
    errors = [ErrorMechanism(0.05, [{k: 1} if k % 6 == 5 else {k: 1, k + 1: q - 1}]) for k in range(24)]
    dem = DetectorErrorModel(q, 24, 1, errors)
    decoder = compiled("union_find", dem, max_cluster_cells=1)
    made = check(dem, decoder, 3099, 1007, threads=4)
    assert 0 < made.sparse_path_shots < made.shots and not made.predictions.any()
    selected = check(dem, decoder, 3099, 1007, postselect=np.array([23]), threads=4)
    assert 0 < selected.discards < made.shots
    assert 0 < selected.sparse_path_shots <= made.sparse_path_shots


def test_matching_unread_events(matching):
    """A square with ties beside a path that moves no observable. Python gets every fired detector."""
    errors = []
    for i in range(36):
        x, y = divmod(i, 6)
        if x < 5:
            errors.append(ErrorMechanism(0.06, [{i: 1, i + 6: 1, **({44: 1} if (x, y) == (3, 2) else {})}]))
        if y < 5:
            errors.append(ErrorMechanism(0.06, [{i: 1, i + 1: 1, **({45: 1} if x == y else {})}]))
        if y in (0, 5):
            errors.append(ErrorMechanism(0.06, [{i: 1, 44: 1} if y == 0 else {i: 1}]))
    errors.extend(ErrorMechanism(0.11, [{i: 1} if i == 43 else {i: 1, i + 1: 1}]) for i in range(36, 44))
    dem = DetectorErrorModel(2, 44, 2, errors)
    decoder = matching(dem)
    original = decoder._matchable.copy()
    start, shots = 31, 5003
    det, obs = sampler_of(dem, start).sample(shots)
    mask = np.arange(44) == 43
    stream = sampler_of(dem)._events
    _, dropped, _, left, offsets, detectors, values, logical = loop.sdim_native().sample_decode(
        stream._rows, *decoder._loop_tables(shots), start, shots, 2, 44, 2, mask, None, 4, stream._isa)
    assert dropped == np.count_nonzero(det[:, 43]) and 0 < dropped < shots
    assert not det[left, 43].any() and det[left, 36:].any()
    rows, cols = np.nonzero(det[left])
    assert np.array_equal(offsets, np.r_[0, np.cumsum(np.count_nonzero(det[left], axis=1))])
    assert np.array_equal(detectors, cols) and np.array_equal(values, det[left[rows], cols])
    assert np.array_equal(logical, obs[left].ravel())
    check(dem, decoder, shots, start, threads=4)
    assert check(dem, decoder, shots, start, postselect=mask, threads=4).discards == dropped
    assert np.array_equal(decoder._matchable, original)


def test_matching_leaves_out_detectors_without_an_edge(matching):
    dem = chain(2, 40)
    wider = DetectorErrorModel(2, 45, 2, [ErrorMechanism(m.probability, [{(k if k < 40 else k + 5): v for k, v in g.items()} for g in
                                                                  m.generators]) for m in dem.mechanisms]
                               + [ErrorMechanism(0.05, [{41: 1, 42: 1, 43: 1}])])
    decoder = matching(wider, hyperedges="drop")
    check(wider, decoder, 4000, 10, threads=2)


@pytest.mark.parametrize("chosen", ((), (0, 7)))
def test_run_batch_with_matching(chosen, monkeypatch):
    """Ready or not, and in pieces or not, the counts are those of the ordinary calls."""
    pytest.importorskip("pymatching")
    from shepherd.decoders import pymatching_binarized_qudit_syndromes as module
    dem, shots = chain(2), (1, 5000, 1024, 20000, 3000)
    monkeypatch.setattr(worker, "_LOOP_SHOTS", 1 << 60)
    want = batch(dem, "pymatching", shots, 11, chosen)
    monkeypatch.setattr(worker, "_LOOP_SHOTS", 1024)
    monkeypatch.setattr(worker, "_APART_VALUES", 1)
    taken = []
    native = loop.sdim_native().sample_decode
    for scale in (0, 1, 1e9):
        monkeypatch.setattr(module, "_BUILD_SCALE", scale)
        with monkeypatch.context() as patch:
            patch.setattr(loop.sdim_native(), "sample_decode", lambda *args: taken.append(scale) or native(*args))
            made = batch(dem, "pymatching", shots, 11, chosen)
        assert made[0] == want[0] and np.array_equal(made[1], want[1])
    assert 0 in taken and 1e9 not in taken


@pytest.mark.parametrize("q, options", ((2, {"fast": True}), (3, {})))
def test_matching_that_the_loop_does_not_take(q, options):
    pytest.importorskip("pymatching")
    dem = chain(q)
    decoder = compiled("pymatching", dem, **options)
    assert loop.count_errors(sampler_of(dem), decoder, 5000) is None


def test_a_run_whose_shots_are_nearly_all_left(monkeypatch):
    """After a native call that leaves more than half of its shots the rest of the run takes the ordinary calls."""
    dem = chain(3, p=0.2)
    decoder = compiled("union_find", dem, max_cluster_cells=1)
    monkeypatch.setattr(union_find, "DENSE_FALLBACK_MAX_CELLS", 1)
    monkeypatch.setattr(loop, "_LEFT_BYTES", 1)
    monkeypatch.setattr(loop, "_APART", 1500)
    calls = []
    two = loop._two_calls
    monkeypatch.setattr(loop, "_two_calls", lambda *args: calls.append(args[2]) or two(*args))
    check(dem, decoder, 5000, 30)
    assert sum(calls) == 5000 - (1024 - 30)


@pytest.mark.parametrize("q", (2, 3))
def test_threads_share_the_tiles_of_a_short_run(q):
    """Shots that take long to decode, in fewer tiles than threads: each tile is decoded in parts, and drawn once."""
    dem = chain(q, 400, 0.05)
    decoder = compiled("union_find", dem)
    for before, shots in ((0, 1024), (0, 1500), (1000, 30), (1000, 1100), (500, 3000), (960, 64), (1023, 1026)):
        check(dem, decoder, shots, before, threads=8)
    check(dem, decoder, 1500, 700, postselect=np.arange(20), threads=8)
    made = compiled("union_find", dem, max_cluster_cells=1)
    with pytest.MonkeyPatch.context() as patch:
        want = apart(dem, made, 1500, 700)
        patch.setattr(union_find, "DENSE_FALLBACK_MAX_CELLS", 60)
        got = loop.count_errors(sampler_of(dem, 700), made, 1500, predictions=True, threads=8)
    assert got[:4] == want[0] and np.array_equal(got.predictions, want[1])
