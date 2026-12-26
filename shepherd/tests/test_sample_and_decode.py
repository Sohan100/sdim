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


def test_a_subclass_of_a_decoder_is_asked_itself():
    class Other(union_find.CompiledUnionFind):
        pass

    dem = chain(2)
    decoder = compiled("union_find", dem)
    decoder.__class__ = Other
    assert loop.count_errors(sampler_of(dem), decoder, 3000) is None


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
