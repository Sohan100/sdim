"""
Small calls of `sdim.magic.MagicSampler`: threads that the C++ walk starts itself, and the last block drawn with the others.

No row may depend on either. Every test compares with the rows of one thread and whole blocks.
"""

import os
import random
import signal
import subprocess
import sys
import threading

import numpy as np
import pytest

from sdim import _backend, _magic_sample, dem, magic
from sdim.stim_io import from_stim

from .test_magic_blocks import MODELS, cultivation
from .test_magic_model import noisy_memory
from .test_magic_postselect import XDEM
from .test_magic_sampler_options import PythonWalk, noisy_protocol

native = _backend._native()


@pytest.fixture(scope="module", params=["four words", "cultivation_d5", "distillation", "no axes", "q = 3"])
def model(request):
    if request.param == "distillation":  # no observables
        return magic.model(cultivation("distillation_15_1_3_gatenoise"))
    return magic.model(noisy_protocol(3)) if request.param == "q = 3" else MODELS[request.param]()


def whole(model, seed, shots, dtype=np.int64):
    """The first `shots` rows of a seed: blocks of 256 shots, one call each, on one thread, without the extension."""
    sampler = PythonWalk(model, seed=seed, dtype=dtype)
    parts = [sampler.sample(256, threads=1) for _ in range(-(-shots // 256))]
    return tuple(np.concatenate([p[k] for p in parts])[:shots] for k in (0, 1))


@pytest.fixture(params=["as it is", "always a team", "never a team"])
def team(request, monkeypatch):
    if request.param != "as it is":
        monkeypatch.setattr(_magic_sample, "_TEAM_NS", (0.0, 1e30) if "always" in request.param else (1e30, 1e30))
        monkeypatch.setattr(_magic_sample, "thread_count", lambda: 4)
    return request.param


@pytest.mark.parametrize("dtype", [np.int64, "auto"])
@pytest.mark.parametrize("lanes", [False, True])
def test_rows_do_not_depend_on_the_calls(model, team, lanes, dtype, monkeypatch):
    monkeypatch.setattr(magic, "_LANE_BUILD", (0.0 if lanes else np.inf, 0.0, 0.0))
    want = whole(model, 5, 40_000, dtype)
    assert want[0].any() and not want[0].all()
    rng = np.random.default_rng(3)
    for trial in range(2):
        sampler, at = magic.MagicSampler(model, seed=5, dtype=dtype), 0
        while at < 30_000:
            n = int(rng.choice([1, 24, 232, 255, 256, 257, 511, 512, 513, 1000, 1024, 2048, 5000]))
            threads = [None, 1, 2, 7][int(rng.integers(4))]
            det, obs = sampler.sample(n, threads=threads)
            assert det.dtype == want[0].dtype and det.shape == (n, want[0].shape[1])
            assert np.array_equal(det, want[0][at:at + n]) and np.array_equal(obs, want[1][at:at + n]), (trial, at, n)
            assert det.flags.c_contiguous and det.flags.writeable and det.flags.aligned
            det[...], obs[...] = 1, 1  # the caller's own arrays
            at += n


def test_rows_do_not_depend_on_what_the_calls_return(model, team):
    want = whole(model, 8, 30_000)
    mask = np.arange(0, want[0].shape[1], 3)
    rng = np.random.default_rng(4)
    sampler, at = magic.MagicSampler(model, seed=8), 0
    while at < 25_000:
        n, kind = int(rng.choice([3, 255, 300, 1000, 1024, 2000])), int(rng.integers(4))
        det, obs = want[0][at:at + n], want[1][at:at + n]
        if kind == 0:
            got = sampler.sample(n)
        elif kind == 1:
            got = sampler.sample(n, return_fired=True)
        elif kind == 2:
            got = sampler.sample(n, postselect=mask)
            keep = ~det[:, mask].any(1)
            det, obs = det[keep], obs[keep]
        elif model.dimension == 2:
            got = sampler.sample(n, bit_packed=True)
            det, obs = (np.packbits(x != 0, axis=1, bitorder="little") for x in (det, obs))
        else:
            got = sampler.sample(n, threads=2)
        assert np.array_equal(got[0], det) and np.array_equal(got[1], obs), (at, n, kind)
        at += n


def test_a_sampler_shared_by_threads_gives_each_row_once(model, team):
    want = whole(model, 9, 24 * 700)
    sampler, parts = magic.MagicSampler(model, seed=9), []

    def work():
        for _ in range(4):
            parts.append(sampler.sample(700)[0])
    workers = [threading.Thread(target=work) for _ in range(6)]
    for w in workers:
        w.start()
    for w in workers:
        w.join()
    # A call takes a run of consecutive shots.
    left = {i: want[0][700 * i:700 * (i + 1)].tobytes() for i in range(24)}
    for part in parts:
        left.pop(next(i for i, rows in left.items() if rows == part.tobytes()))
    assert not left


@pytest.mark.skipif(native is None, reason="needs the C++ extension")
def test_a_call_with_a_partial_block_draws_it_with_the_others(monkeypatch):
    made = MODELS["cultivation_d5"]()
    calls = []

    class Counted:
        def __getattr__(self, name):
            return getattr(native, name)

        def magic_walk(self, *args):
            calls.append((args[2] - args[1], args[15] if len(args) > 15 else 1))
            return native.magic_walk(*args)
    dem._native_walk()          # gives the extension its tables
    monkeypatch.setattr("sdim.dem._native_walk", lambda: Counted())
    monkeypatch.setattr(_magic_sample, "_TEAM_NS", (0.0, 1e30))
    sampler = magic.MagicSampler(made, seed=1)
    sampler.sample(1000, threads=3)
    assert calls == [(4, 3)]
    sampler.sample(1000, threads=3)  # 24 shots of the last block first
    assert calls[1:] == [(4, 3)]
    sampler.sample(200, threads=3)
    assert calls[2:] == [(1, 1)]


@pytest.mark.skipif(native is None, reason="needs the C++ extension")
@pytest.mark.parametrize("dtype", [np.uint8, np.int64])
@pytest.mark.parametrize("isa", [i for i in ("scalar", "avx2", "avx512") if i in _backend.native_supported_isas()])
@pytest.mark.parametrize("name", ["cultivation_d5", "distillation"])
def test_the_rows_of_one_call_of_the_extension(name, isa, dtype, monkeypatch):
    monkeypatch.setattr(magic, "_LANE_BUILD", (0.0, 0.0, 0.0))
    monkeypatch.setenv("SDIM_NATIVE_ISA", "avx512")
    made = MODELS[name]() if name in MODELS else magic.model(cultivation("distillation_15_1_3_gatenoise"))
    sampler = magic.MagicSampler(made, seed=6, dtype=dtype)
    plan, nd = sampler._lane_plan(1000), sampler.num_detectors
    if plan is None:
        pytest.skip("no plan on this machine")
    want = whole(made, 6, 40 * 256, dtype)
    item, states = np.dtype(dtype).itemsize, sampler._stream.states(0, 40)
    for threads in (1, 3):
        at, rest, block = 0, None, 0
        for shots in (1, 254, 2, 255, 256, 300, 212, 512, 1000, 1024, 24, 5000, 1):
            used = at % 256
            det, obs, more = native.magic_lane_call(plan, states[block:], shots, rest, used, nd, item, isa, threads)
            assert det.dtype == dtype and np.array_equal(det[:shots], want[0][at:at + shots])
            assert (obs is None) == (sampler.num_observables == 0)
            assert obs is None or np.array_equal(obs[:shots], want[1][at:at + shots])
            new = max(0, -(-(at + shots) // 256) - block)
            at, block = at + shots, block + new
            assert (more is not None) == (new > 0 and at % 256 > 0)
            if new:
                rest = more
            elif at % 256 == 0:
                rest = None
            if more is not None:
                assert np.array_equal(more[0], want[0][256 * (block - 1):256 * block])


@pytest.mark.skipif(native is None, reason="needs the C++ extension")
def test_one_call_of_the_extension_refuses_wrong_sizes(monkeypatch):
    monkeypatch.setattr(magic, "_LANE_BUILD", (0.0, 0.0, 0.0))
    sampler = magic.MagicSampler(MODELS["cultivation_d5"](), seed=6, dtype=np.uint8)
    plan, nd = sampler._lane_plan(1000), sampler.num_detectors
    if plan is None:
        pytest.skip("no plan on this machine")
    states, no = sampler._stream.states(0, 4), sampler.num_observables
    good = dict(states=states, shots=1024, rest=None, used=0, nd=nd, item=1, isa="scalar", threads=1)
    native.magic_lane_call(plan, **good)
    short = np.zeros((9, nd), np.uint8), np.zeros((9, no), np.uint8)
    for wrong in (dict(shots=0), dict(shots=1025), dict(states=states[:, :3].copy()), dict(used=257), dict(used=-1),
                  dict(nd=0), dict(nd=nd + no + 1), dict(item=2), dict(rest=short, used=8), dict(rest=(), used=8),
                  dict(rest=short[:1], used=8), dict(shots=2 ** 63 - 1)):
        with pytest.raises(ValueError):
            native.magic_lane_call(plan, **{**good, **wrong})


@pytest.mark.parametrize("dense", [False, True])
def test_kept_shots_do_not_depend_on_the_calls(model, team, dense):
    """The rows and the number of dropped shots of calls that begin and end inside blocks, with other calls between."""
    want = whole(model, 12, 60_000)
    n_det = want[0].shape[1]
    masks = [np.arange(n_det) if dense else np.arange(0, n_det, 3), np.arange(min(2, n_det))]
    rng = np.random.default_rng(7)
    sampler, at = magic.MagicSampler(model, seed=12), 0
    while at < 55_000:
        n = int(rng.choice([1, 100, 255, 256, 257, 300, 511, 512, 700, 1000, 1024, 3000]))
        det, obs = want[0][at:at + n], want[1][at:at + n]
        if rng.integers(5) == 0:
            got = sampler.sample(n, threads=[None, 2][int(rng.integers(2))])
            assert np.array_equal(got[0], det) and np.array_equal(got[1], obs), (at, n)
        else:
            mask = masks[int(rng.integers(5) == 0)]
            keep = ~(det[:, mask] != 0).any(1)
            got = sampler.sample(n, postselect=mask, threads=[None, 1, 3][int(rng.integers(3))])
            assert got[2] == n - keep.sum(), (at, n)
            assert np.array_equal(got[0], det[keep]) and np.array_equal(got[1], obs[keep]), (at, n)
        at += n


def test_a_rest_that_was_not_drawn_can_give_its_fired_mechanisms(model):
    """`return_fired` after a call with a mask reads the other shots of a block that no call has made."""
    mask = np.arange(1)
    one, two = magic.MagicSampler(model, seed=13), magic.MagicSampler(model, seed=13)
    one.sample(1000, postselect=mask)
    two.sample(1000)
    a, b = one.sample(700, return_fired=True), two.sample(700, return_fired=True)
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])
    assert all(np.array_equal(getattr(a[2], k), getattr(b[2], k)) for k in ("offsets", "mechanism_index", "coefficient_offsets", "coefficients"))


@pytest.mark.skipif(native is None, reason="needs the C++ extension")
@pytest.mark.parametrize("threads", [1, 2, 4, 9])
@pytest.mark.parametrize("fail_start", [0, 1, 2, 3])
def test_a_team_does_its_work_when_a_thread_does_not_start(threads, fail_start):
    for n in (0, 1, 3, 40):
        assert native.team_test(n, threads, fail_start, -1) == [1] * n
        if n:
            with pytest.raises(RuntimeError, match="the task fails"):
                native.team_test(n, threads, fail_start, n // 2)


@pytest.mark.skipif(native is None, reason="needs the C++ extension")
def test_the_error_of_the_calling_thread_comes_out_of_a_team():
    """Another thread can end because of the caller's signal before the caller has noted what its handler raised."""
    for _ in range(20):
        with pytest.raises(ValueError, match="the caller's"):
            native.team_test(8, 4, 0, -1, True)


def test_a_cache_without_memory_for_one_table_works_later():
    """A cache whose second table finds no memory has none of the two, and the next call makes both."""
    native = _backend._native()
    if native is None:
        pytest.skip("needs the extension")
    assert native.turn_cache_test() == (True, True)


CALLS = [dict(), dict(threads=2), dict(bit_packed=True), dict(return_fired=True), dict(return_coins=True),
         dict(append_observables=True), dict(postselect=[0]), dict(postselect=[0], counts=True, threads=1)]


def same(a, b):
    """Whether two results of a call hold the same rows, before the lists and counts."""
    return all(np.array_equal(x, y) for x, y in zip(a, b) if isinstance(x, np.ndarray))


@pytest.mark.parametrize("name", ["_first_rows", "_postselected", "_pack_magic_rows", "_fired_rows"])
def test_a_call_that_raises_after_its_draws_leaves_the_stream(model, name, monkeypatch):
    def fail(*args):
        raise MemoryError(name)
    for call in CALLS:
        if model.dimension != 2 and call.get("bit_packed"):
            continue
        a, b = magic.MagicSampler(model, seed=3), magic.MagicSampler(model, seed=3)
        assert same(a.sample(300), b.sample(300))
        with monkeypatch.context() as patch:
            patch.setattr(magic, name, fail)
            try:
                got = a.sample(1000, **call)
            except MemoryError:
                got = a.counters()
                assert got == magic.MagicSampler(model, seed=3).counters()
                got = None
        if got is None:
            got = a.sample(1000, **call)
        assert same(got, b.sample(1000, **call)), call
        assert same(a.sample(700), b.sample(700)), call


class _LockWithoutMemory:
    """An RLock whose `with` statements have no memory for the arguments of `__exit__` and so leave it held."""

    def __init__(self):
        self.lock = threading.RLock()
        self.acquire, self.release, self._is_owned = self.lock.acquire, self.lock.release, self.lock._is_owned

    def __enter__(self):
        return self.lock.__enter__()

    def __exit__(self, *error):
        raise MemoryError


def _free(lock) -> bool:
    """Whether another thread gets the lock."""
    got = []

    def take():
        got.append(lock.acquire(blocking=False))
        if got[0]:
            lock.release()

    thread = threading.Thread(target=take)
    thread.start()
    thread.join()
    return got[0]


def _distillation():
    text = (XDEM / "distillation_15_1_3_gatenoise.stim").read_text().splitlines(keepends=True)
    return magic.model(from_stim("".join(line for line in text if not line.startswith("OUTPUT_QUBITS"))))


@pytest.mark.parametrize("lanes", [False, True])
@pytest.mark.parametrize("name", [None, "threads", "postselect", "bit_packed", "counts", "return_fired", "both"])
def test_a_call_gives_the_lock_back_without_memory(name, lanes, monkeypatch):
    """`with lock:` leaves the lock held when it has no memory to call `__exit__`, so no call uses it. A call that raises
    gives the lock back too, with the stream where it was."""
    monkeypatch.setattr(magic, "_LANE_BUILD", (0.0 if lanes else float(1 << 40), 0.0, 0.0))
    model = _distillation()
    mask = np.arange(magic.MagicSampler(model).num_detectors) == 0
    call = {None: {}, "threads": {"threads": 1}, "postselect": {"postselect": mask}, "both": {"postselect": mask, "threads": 1}}.get(
        name, {name: True})
    a, b = magic.MagicSampler(model, seed=3), magic.MagicSampler(model, seed=3)
    a._lock = lock = _LockWithoutMemory()
    rows = type(a)._draw_rows, type(a)._draw_kept

    def fail_after(draw):
        def failing(self, *args):
            draw(self, *args)
            raise ValueError("after the draw")
        return failing

    for shots in (1000, 700, 1000):
        with monkeypatch.context() as patch:
            for method in rows:
                patch.setattr(magic.MagicSampler, method.__name__, fail_after(method))
            with pytest.raises(ValueError, match="after the draw"):
                a.sample(shots, **call)
        assert _free(lock)
        assert all(map(np.array_equal, a.sample(shots, **call)[:2], b.sample(shots, **call)[:2]))
        assert _free(lock)
        assert a.counters() == b.counters() and _free(lock)


@pytest.mark.skipif(not hasattr(signal, "setitimer"), reason="needs setitimer")
@pytest.mark.parametrize("name", [None, "postselect", "threads"])
def test_a_call_gives_the_lock_back_after_an_interrupt(name):
    """Wherever in a call a signal handler raises."""
    sampler = magic.MagicSampler(_distillation(), seed=3)
    call = {None: {}, "postselect": {"postselect": np.arange(sampler.num_detectors) == 0}, "threads": {"threads": 1}}[name]
    sampler.sample(300, **call)
    calls = []

    def interrupt(*args):
        calls.append(None)
        raise KeyboardInterrupt

    def draw_until(count):
        while len(calls) < count:
            sampler.sample(300, **call)
            sampler.counters()

    old = signal.signal(signal.SIGALRM, interrupt)
    try:
        for k in range(1000):
            try:
                signal.setitimer(signal.ITIMER_REAL, 2e-5 + k % 100 * 1e-6)
                draw_until(k + 1)
            except KeyboardInterrupt:
                pass
            assert not sampler._lock._is_owned(), k
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old)
    assert len(calls) == 1000 and _free(sampler._lock)


NO_MEMORY = """
import faulthandler, gc, linecache, os, re, resource, signal, sys, tempfile, threading, types
import _testcapi
import numpy as np
from sdim import _backend, magic
from sdim.stim_io import from_stim

resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
# An argument that finds no memory makes nanobind refuse the call. It then names the types of the arguments in its error
# and does not check that it got the names, so with no memory left at all it reads a null pointer. The same happens to
# this call with a wrong argument, which runs no code of sdim. Once nanobind checks it, the case below is a failure again.
refusal_dies = False
if _backend.native_available():
    child = os.fork()
    if child == 0:
        _testcapi.set_nomemory(0, 0)
        try:
            _backend._native().magic_walk(None)
        except BaseException:
            pass
        os._exit(0)
    status = os.waitpid(child, 0)[1]
    refusal_dies = os.WIFSIGNALED(status) and os.WTERMSIG(status) == signal.SIGSEGV

magic._LANE_BUILD = float(sys.argv[1]), 0.0, 0.0
made = magic.model(from_stim("".join(x for x in sys.stdin.readlines() if not x.startswith("OUTPUT_QUBITS"))))
raised = 0
# Python 3.13 gives back a code object twice when a `def` finds no memory for its function. The next call then crashes.
codes = [f.__code__ for f in gc.get_objects() if isinstance(f, types.FunctionType)]
codes = [c for code in codes for c in code.co_consts if isinstance(c, types.CodeType)] * 100
mask = np.arange(magic.MagicSampler(made).num_detectors) == 0
for call in (dict(), dict(threads=1), dict(postselect=mask), dict(bit_packed=True)):
    a, b = magic.MagicSampler(made, seed=3), magic.MagicSampler(made, seed=3)
    a.sample(1000, **call)
    b.sample(1000, **call)
    want = b.sample(1000, **call)
    for k, stop in [(k, k + 1) for k in range(1, 260)] + [(k, 0) for k in range(1, 260, 5)]:     # 0: all from k on
        said = tempfile.TemporaryFile()
        child = os.fork()
        if child == 0:
            os.dup2(said.fileno(), 2)
            faulthandler.enable(said.fileno(), all_threads=False)
            signal.signal(signal.SIGALRM, signal.SIG_DFL)
            signal.alarm(60)        # ends a child that waits for a lock
            # The end of a `with` makes a tuple of three. Without spare ones it allocates.
            spare = [(i, i, i) for i in range(5000)]
            _testcapi.set_nomemory(k, stop)
            try:
                a.sample(1000, **call)
                code = 0
            except MemoryError:
                code = 1
            _testcapi.remove_mem_hooks()
            free = []
            other = threading.Thread(target=lambda: free.append(a._lock.acquire(blocking=False)))
            other.start()
            other.join()
            if free != [True]:
                code = 3  # another thread would wait for ever
            elif code:
                a._lock = threading.RLock()  # the thread above holds the old one
                got = a.sample(1000, **call)
                code = 1 if all(np.array_equal(x, y) for x, y in zip(got[:2], want)) else 2
            os._exit(code)
        status = os.waitpid(child, 0)[1]
        if os.WIFSIGNALED(status):
            assert os.WTERMSIG(status) != signal.SIGALRM, (call, k, stop)
            # nanobind ends the process, with a message, when it has no memory for the arguments of a call, and NumPy
            # 1.23 does not check every allocation of its own. For `refusal_dies` see above. Every other signal would be a
            # fault of sdim.
            said.seek(0)
            said = said.read().decode(errors="replace")
            top = re.search('File "([^"]*)", line ([0-9]+)', said)
            if os.WTERMSIG(status) == signal.SIGABRT:
                known = "Critical nanobind error" in said or "could not allocate" in said
            else:
                known = top is not None and "/numpy/" in top[1]
                if top is not None and stop == 0 and refusal_dies:      # a call of the extension that was refused
                    known = known or " native." in linecache.getline(top[1], int(top[2]))
            assert known, (call, k, stop, status, said[-1500:])
            continue
        code = os.WEXITSTATUS(status)
        assert code < 2, (call, k, stop, code)
        raised += code
print(raised)
"""


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs fork")
@pytest.mark.parametrize("lanes", [False, True])
def test_a_call_without_memory_leaves_the_stream(lanes):
    """
    A call that finds no memory raises MemoryError and leaves the stream where it was, whichever allocation fails.

    Each allocation fails in a process of its own. One that a signal ends must have ended in nanobind or NumPy.
    """
    testcapi = pytest.importorskip("_testcapi")
    if not hasattr(testcapi, "set_nomemory"):
        pytest.skip("this Python has no set_nomemory")
    done = subprocess.run([sys.executable, "-c", NO_MEMORY, "0" if lanes else str(1 << 40)], capture_output=True,
                          input=(XDEM / "distillation_15_1_3_gatenoise.stim").read_text(), text=True, env={**os.environ, "NUMBA_NUM_THREADS": "1"})
    assert done.returncode == 0, done.stderr[-2000:]
    assert int(done.stdout) > 20


LITTLE_MEMORY = """
import ctypes
import resource
import numpy as np
from sdim import magic
from sdim.stim_io import from_stim

lines = ["R 0 1"] + ["H 0", "T 0", "DEPOLARIZE1(0.0001) 0", "T_DAG 0", "H 0", "MR 1", "DETECTOR rec[-1]"] * 1500
circuit = from_stim("\\n".join(lines + ["M 0", "DETECTOR rec[-1]"]))


def rows():
    sampler = magic.compile_sampler(circuit, seed=4)
    return [a.copy() for shots in (1, 300) for a in sampler.sample(shots)[:2]]


want, raised, page = rows(), 0, resource.getpagesize()
soft, hard = resource.getrlimit(resource.RLIMIT_AS)
# Memory that malloc keeps from the call before needs none of the spare. How much it keeps depends on the memory layout.
give_back = getattr(ctypes.CDLL(None), "malloc_trim", lambda pad: 0)
for spare in (*range(0, 2 << 20, 1 << 15), *range(0, 9 << 20, 9 << 14)):
    give_back(0)
    with open("/proc/self/statm") as f:
        size = int(f.read().split()[0]) * page
    resource.setrlimit(resource.RLIMIT_AS, (size + spare, hard))
    try:
        got = rows()
    except MemoryError:
        got = None
    finally:
        resource.setrlimit(resource.RLIMIT_AS, (soft, hard))
    raised += got is None
    for made in (got, rows()):
        assert made is None or all(np.array_equal(a, b) for a, b in zip(made, want, strict=True)), spare
print(raised)
"""


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="needs /proc")
@pytest.mark.skipif(native is None, reason="needs the C++ extension")
def test_a_compile_without_memory_raises_and_the_next_one_is_right():
    """A circuit of 3,000 T gates compiles, or raises MemoryError, with each of 128 amounts of free memory."""
    done = subprocess.run([sys.executable, "-c", LITTLE_MEMORY], capture_output=True, text=True,
                          env={**os.environ, "NUMBA_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"})
    assert done.returncode == 0, done.stderr[-2000:]
    assert int(done.stdout) > 5


@pytest.mark.parametrize("threads", (1, 3))
@pytest.mark.parametrize("name", ("cultivation_d5", "distillation_15_1_3", "memory", "memory_q3"))
def test_kept_shots_of_a_block_shared_by_two_calls(name, threads):
    """Post-selected calls that end inside a block leave it to the next one, and no kept row depends on that."""
    from .test_magic_dem import noisy_memory
    if name.startswith("memory"):
        model = magic.model(noisy_memory(3 if name.endswith("q3") else 2, 5, 3))
    elif name == "cultivation_d5":
        model = magic.model(cultivation(name))
    else:
        text = (XDEM / f"{name}.stim").read_text()
        model = magic.model(from_stim("".join(x for x in text.splitlines(True) if not x.startswith("OUTPUT_QUBITS"))))
    sampler = magic.compile_sampler(model, seed=8, dtype="auto")
    every, some = np.arange(sampler.num_detectors), np.arange(0, sampler.num_detectors, 3)
    sizes = (1000, 1000, 300, 257, 511, 1000, 24, 1000, 9000, 1000)
    det, obs = magic.compile_sampler(model, seed=8, dtype="auto").sample(2 * sum(sizes) + 300)
    at = 0
    for i, shots in enumerate(2 * sizes):
        mask = every if i < 5 or i % 4 else some  # a call with another mask must not take the block left behind
        if i == 7:
            got = sampler.sample(300)
            assert np.array_equal(got[0], det[at:at + 300]) and np.array_equal(got[1], obs[at:at + 300])
            at += 300
        got = sampler.sample(shots, postselect=mask, threads=threads)
        keep = ~det[at:at + shots, mask].any(axis=1)
        assert np.array_equal(got[0], det[at:at + shots][keep]) and np.array_equal(got[1], obs[at:at + shots][keep])
        assert got[2] == shots - keep.sum()
        at += shots
    assert at == len(det)


@pytest.mark.parametrize("d", (2, 3, 65537))
def test_calls_served_from_the_drawn_block(d):
    """A call whose rows are all in the block drawn last returns copies of them, and an own list of the faults later."""
    from .test_magic_dem import noisy_memory
    circuit = noisy_memory(d, 3, 2)
    det, obs, fired = magic.compile_sampler(circuit, seed=5, dtype="auto").sample(512, return_fired=True)
    sampler = magic.compile_sampler(circuit, seed=5, dtype="auto")
    done = 0
    for shots in (1, 1, 0, 60, 194, 1, 100, 155):  # ends on the end of a block twice
        got_det, got_obs = sampler.sample(shots)
        assert np.array_equal(got_det, det[done:done + shots]) and np.array_equal(got_obs, obs[done:done + shots])
        assert got_det.dtype == det.dtype and got_det.flags.owndata and got_obs.flags.owndata
        got_det[...] = 1  # the array belongs to the caller
        got_obs[...] = 1
        done += shots
    assert done == 512
    sampler = magic.compile_sampler(circuit, seed=5, dtype="auto")
    sampler.sample(1)
    sampler.sample(3)
    again = sampler.sample(20, return_fired=True)
    start, end = fired.offsets[4], fired.offsets[24]
    assert np.array_equal(again[0], det[4:24]) and np.array_equal(again[2].mechanism_index, fired.mechanism_index[start:end])


@pytest.mark.parametrize("blocks, tasks", [(3, 1), (17, 2), (40, 4), (100, 6), (4000, 32)])
def test_tasks_in_lanes_have_enough_blocks(blocks, tasks):
    bounds, threads = _magic_sample._lane_tasks(blocks, 1e6, 4, True)
    assert threads == 4 and len(bounds) == tasks + 1 and bounds[0] == 0 and bounds[-1] == blocks
    assert min(np.diff(bounds)) >= min(blocks, 8)


@pytest.mark.parametrize("d", [2, 3, 5, 7, 65537, 2147483629])
@pytest.mark.parametrize("magic_layer", [True, False])
def test_the_first_calls_of_a_circuit_are_those_of_its_model(d, magic_layer):
    """A sampler made from a circuit draws without the arrays of the model until something needs them."""
    circuit = noisy_memory(d, 3, 2, magic_layer)
    rng = random.Random(d)
    options = [{}, {}, {}, {}, {"return_fired": True}, {"threads": 1}, {"threads": 3}] + [{"bit_packed": True}] * (d == 2)
    for dtype in ("auto", np.int64, np.int32 if d < 2 ** 31 else np.int64):
        for seed in (0, 7, 2 ** 70, (1, 2)):
            got = magic.compile_sampler(circuit, seed=seed, dtype=dtype)
            want = magic.MagicSampler(magic.model(circuit), seed, dtype)
            assert (got.num_detectors, got.num_observables, got.dtype, got.dimension) == (
                want.num_detectors, want.num_observables, want.dtype, want.dimension)
            for _ in range(12):
                shots, kw = rng.choice([0, 1, 5, 200, 255, 256, 257, 700, 3000]), rng.choice(options)
                if rng.random() < 0.1:
                    assert got.num_lines == want.num_lines and got.num_axes == want.num_axes
                a, b = got.sample(shots, **kw), want.sample(shots, **kw)
                for x, y in zip(a[:2], b[:2]):
                    assert x.dtype == y.dtype and np.array_equal(x, y) and x.flags.writeable
                assert np.array_equal(got._stream.states(got._next_block, 1), want._stream.states(want._next_block, 1))


def test_the_first_calls_make_no_array_of_the_model():
    if not _backend.native_available():
        pytest.skip("needs sdim._native")
    circuit = noisy_memory(2, 3, 2)
    sampler = magic.compile_sampler(circuit, seed=1)
    first = sampler.sample(1)
    assert "_model" not in vars(sampler) and "_arrays" not in vars(sampler)
    first[0][...] = 9       # the caller's own
    rest = sampler.sample(255)
    want = magic.MagicSampler(magic.model(circuit), 1).sample(256)
    assert np.array_equal(rest[0], want[0][1:]) and np.array_equal(rest[1], want[1][1:])
    fired = sampler.sample(300, return_fired=True)
    assert len(fired[2].offsets) == 301 and "_arrays" in vars(sampler)


def test_the_arrays_outlive_their_sampler():
    circuit = noisy_memory(2, 5, 40)
    sampler = magic.compile_sampler(circuit, seed=1)
    model, arrays = sampler._model, sampler._arrays
    want = [a.copy() for a in (model.f_ptr, model.f_target, model.probability, arrays.row_tgt, arrays.walk[0])]
    del sampler
    others = [magic.compile_sampler(circuit, seed=s).sample(100) for s in range(20)]
    assert len(others) == 20
    for a, b in zip((model.f_ptr, model.f_target, model.probability, arrays.row_tgt, arrays.walk[0]), want):
        assert np.array_equal(a, b)


def test_threads_that_share_a_new_sampler_get_each_row_once():
    circuit = noisy_memory(2, 3, 2)
    want = magic.MagicSampler(magic.model(circuit), 4, "auto").sample(8 * 40 * 16)
    whole = np.concatenate(want, axis=1)
    sampler = magic.compile_sampler(circuit, seed=4, dtype="auto")
    parts, gate = [], threading.Barrier(8)

    def work():
        gate.wait()
        for _ in range(40):
            parts.append(sampler.sample(16))

    team = [threading.Thread(target=work) for _ in range(8)]
    for t in team:
        t.start()
    for t in team:
        t.join()
    got = np.concatenate([np.concatenate(p, axis=1) for p in parts])
    assert np.array_equal(got[np.lexsort(got.T)], whole[np.lexsort(whole.T)])


def test_the_model_and_arrays_of_a_compiled_circuit_are_made_once():
    """`_model` and `_arrays` are made at the first read, and no `__getattr__` slows the other attributes down."""
    circuit = from_stim("H 0\nT 0\nDEPOLARIZE1(0.1) 0\nT_DAG 0\nH 0\nM 0\nDETECTOR rec[-1]\n")
    assert not hasattr(magic.MagicSampler, "__getattr__")
    sampler = magic.compile_sampler(circuit, seed=1)
    if sampler._compiled is not None:
        assert "_model" not in sampler.__dict__ and "_arrays" not in sampler.__dict__
    assert sampler._model is sampler._model and sampler._arrays is sampler._arrays
    assert "_model" in sampler.__dict__ and "_arrays" in sampler.__dict__
    with pytest.raises(AttributeError):
        sampler._no_such_name


@pytest.mark.parametrize("dtype", [np.int64, "auto"])
@pytest.mark.parametrize("isa", [i for i in ("scalar", "avx2", "avx512") if i in _backend.native_supported_isas()])
def test_blocks_drawn_ahead_give_the_rows_of_their_calls(isa, dtype, monkeypatch):
    """Small calls in a row draw eight blocks at once. Longer calls, other samplers and other layouts come between them."""
    monkeypatch.setattr(_backend, "_default_isa", isa)
    monkeypatch.setattr(magic, "_LANE_BUILD", (0.0, 0.0, 0.0))
    model = MODELS["cultivation_d5"]()
    want = whole(model, 5, 60_000, dtype)
    rng = np.random.default_rng(8)
    for sizes in ([256], [1024], [100], [256, 768, 1024, 1025, 2048, 1], [1024, 5000]):
        sampler, at = magic.MagicSampler(model, seed=5, dtype=dtype), 0
        for _ in range(40):
            n = int(rng.choice(sizes))
            if at + n > 60_000:
                break
            det, obs = sampler.sample(n, threads=1)
            assert bool(sampler._lanes) == (isa != "scalar")
            assert np.array_equal(det, want[0][at:at + n]) and np.array_equal(obs, want[1][at:at + n]), (sizes, at, n)
            det[...], obs[...] = 1, 1       # not the rows that are kept
            at += n


@pytest.mark.skipif(native is None, reason="needs the C++ extension")
def test_kept_blocks_are_known_by_state_and_layout(monkeypatch):
    """Calls of one plan with other states, integers or numbers of detectors get their own rows."""
    monkeypatch.setattr(magic, "_LANE_BUILD", (0.0, 0.0, 0.0))
    samplers = [magic.MagicSampler(MODELS["cultivation_d5"](), seed=seed, dtype="auto") for seed in (5, 6)]
    plan, isa = samplers[0]._lane_plan(1000), _backend.native_isa()
    if plan is None:
        pytest.skip("no plan on this machine")
    states = [sampler._stream.states(0, 40) for sampler in samplers]
    nd, width = samplers[0]._num_detectors, samplers[0]._num_detectors + samplers[0]._num_observables
    assert width > 1

    def call(which, at, item, detectors, ahead):
        det, obs, _ = native.magic_lane_call(plan, states[which][at:at + 1 + ahead], 256, None, 0, detectors, item, isa, 1)
        return np.hstack([det] if obs is None else [det, obs]).astype(np.int64)

    want = {(w, at): call(w, at, 8, nd, 0) for w in (0, 1) for at in range(24)}
    rng = np.random.default_rng(4)
    at = 0
    for _ in range(400):
        which, item, detectors = int(rng.random() < 0.1), int(rng.choice([1, 8], p=[0.9, 0.1])), nd
        if rng.random() < 0.1:
            detectors = nd - 1 if nd > 1 else width
        at = (at + 1) % 24 if rng.random() < 0.9 else int(rng.integers(24))
        np.testing.assert_array_equal(call(which, at, item, detectors, 8), want[which, at])


@pytest.mark.skipif(native is None, reason="needs the C++ extension")
def test_the_calls_of_a_sampler_refuse_arrays_of_another_type(monkeypatch):
    """They read their arrays themselves, so this is one short error without a list of all arguments."""
    monkeypatch.setattr(magic, "_LANE_BUILD", (0.0, 0.0, 0.0))
    sampler = magic.MagicSampler(MODELS["cultivation_d5"](), seed=5, dtype="auto")
    plan = sampler._lane_plan(1000)
    if plan is None:
        pytest.skip("no plan on this machine")
    states = sampler._stream.states(0, 1)
    args = (256, None, 0, sampler._num_detectors, 1, _backend.native_isa(), 1)
    assert len(native.magic_lane_call(plan, states, *args)) == 3
    for wrong in (states.astype(np.int64), states.astype(states.dtype.newbyteorder("S")), states[0], states.tolist(),
                  np.asfortranarray(np.ones((3, 4), np.uint64))):
        with pytest.raises(TypeError, match="wrong type, size or order"):
            native.magic_lane_call(plan, wrong, *args)
