"""One run of a circuit gives the same bytes with any number of threads (native/threads-in-one-run.md)."""
import os
import signal
import subprocess
import sys
import textwrap
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from sdim import Circuit, _backend, _clifford_tableau, _symbol_run
from sdim._clifford_tableau import CliffordTableau
from sdim._symbol_run import SymbolRun, one_shot
from tests.test_symbol_run import dropping_circuit, random_circuit

NATIVE = _backend._native() is not None
needs_native = pytest.mark.skipif(not NATIVE, reason="needs the extension")
THREADS = (1, 2, 3, 4, 7)
PRIMES = (2, 3, 5, 131, 65537)


@pytest.fixture
def share_all():
    """Threads share every layer and every pass, also those of small circuits."""
    before = _backend._native().symbol_shared_work(0.0)
    yield
    _backend._native().symbol_shared_work(before)


def with_threads(monkeypatch, threads, call):
    monkeypatch.setattr(_symbol_run, "thread_count", lambda: threads)
    monkeypatch.setattr(_symbol_run, "_THREADS_FROM", 0)
    monkeypatch.setattr(_clifford_tableau, "thread_count", lambda: threads)
    monkeypatch.setattr(_clifford_tableau, "_SHARED_TIME", 0)
    return call()


def results(circuit):
    run = SymbolRun(circuit)
    forms = [run.constant, run.start, run.symbol, run.coef, run.random]
    return [a.tobytes() for a in (*forms, one_shot(circuit, 5), one_shot(circuit, 5, resets=False))]


def layers(q, n, depth, seed, measured=0.1):
    """Layers of H, P and CNOT of random pairs, some measurements after each, and all qudits at the end."""
    rng = np.random.default_rng(seed)
    c = Circuit(n, q)
    for _ in range(depth):
        kind = rng.integers(0, 3, n)
        c.add_gate("H", np.flatnonzero(kind == 1).tolist())
        c.add_gate("P", np.flatnonzero(kind == 2).tolist())
        order = rng.permutation(n).tolist()
        for a, b in zip(order[::2], order[1::2]):
            c.add_gate("CNOT", a, b)
        for a in np.flatnonzero(rng.random(n) < measured).tolist():
            c.add_gate(str(rng.choice(["M", "M_X", "RESET"])), a)
    c.add_gate("M", list(range(n)))
    return c


@needs_native
@pytest.mark.parametrize("q", PRIMES)
def test_random_circuits_with_every_gate(q, share_all, monkeypatch):
    rng = np.random.default_rng(q)
    for _ in range(25):
        n = int(rng.integers(2, 40))
        c = random_circuit(q, n, int(rng.integers(20, 12 * n + 20)), rng)
        expected = with_threads(monkeypatch, 1, lambda: results(c))
        for threads in THREADS[1:]:
            assert with_threads(monkeypatch, threads, lambda: results(c)) == expected


@needs_native
@pytest.mark.parametrize("q, n", [(2, 700), (3, 300), (5, 150), (131, 70), (65537, 40)])
def test_columns_with_many_lines(q, n, share_all, monkeypatch):
    """So that columns start with few lines, get more of them on all threads, and become flat."""
    for depth, measured in ((2, 0.3), (9, 0.1)):
        c = layers(q, n, depth, q + depth, measured)
        expected = with_threads(monkeypatch, 1, lambda: results(c))
        for threads in THREADS[1:]:
            assert with_threads(monkeypatch, threads, lambda: results(c)) == expected


@needs_native
@pytest.mark.parametrize("q", (2, 3, 7))
def test_repeated_rounds(q, share_all, monkeypatch):
    rng = np.random.default_rng(q)
    for k in range(30):
        c = dropping_circuit(q, rng)
        expected = with_threads(monkeypatch, 1, lambda: one_shot(c, k))
        assert all(np.array_equal(with_threads(monkeypatch, t, lambda: one_shot(c, k)), expected) for t in THREADS[1:])


@needs_native
@pytest.mark.parametrize("q", (2, 5))
def test_as_many_rounds_are_left_out(q, share_all):
    """A repetition code, whose rounds begin with gates, so that a layer could go on into the next round."""
    c = Circuit(9, q)
    for _ in range(30):
        for a in (0, 2, 4, 6):
            c.add_gate("CNOT", a, a + 1)
            c.add_gate("CNOT_INV", a + 2, a + 1)
        c.add_gate("M", [1, 3, 5, 7])
        c.add_gate("RESET", [1, 3, 5, 7])
        c.add_gate("X", 8)
        c.add_gate("X_INV", 8)
    fields, native = _symbol_run.circuit_arrays(c), _backend._native()
    fields = [np.ascontiguousarray(a, dtype=np.int64) for a in fields]
    left = {native.symbol_values(9, q, *fields, False, _backend.native_isa(), 1, 0, t)[3] for t in THREADS}
    assert len(left) == 1 and left.pop() > 0


@needs_native
@pytest.mark.parametrize("isa", _backend.native_supported_isas())
def test_every_instruction_set(isa, share_all, monkeypatch):
    monkeypatch.setattr(_backend, "native_isa", lambda: isa)
    for q, n in ((2, 600), (3, 270), (5, 130), (65537, 40)):
        c = layers(q, n, 6, q)
        assert with_threads(monkeypatch, 3, lambda: results(c)) == with_threads(monkeypatch, 1, lambda: results(c))


@needs_native
@pytest.mark.parametrize("q, n", [(2, 3100), (3, 800), (5, 800), (65537, 800)])
def test_large_circuits_with_the_usual_limits(q, n, monkeypatch):
    c = layers(q, n, 6, q)
    expected = with_threads(monkeypatch, 1, lambda: results(c))
    for threads in (2, 4):
        assert with_threads(monkeypatch, threads, lambda: results(c)) == expected


@pytest.mark.parametrize("q", (2, 5))
def test_threads_and_the_python_kernels(q, monkeypatch):
    c = layers(q, 24, 5, q)
    run = SymbolRun(c, backend="numba")
    if NATIVE:
        _backend._native().symbol_shared_work(0.0)
    try:
        for threads in THREADS:
            other = with_threads(monkeypatch, threads, lambda: SymbolRun(c))
            for name in ("constant", "start", "symbol", "coef", "random"):
                assert np.array_equal(getattr(run, name), getattr(other, name))
    finally:
        if NATIVE:
            _backend._native().symbol_shared_work(15000.0)


@needs_native
@pytest.mark.parametrize("wrong", [("CNOT", 3, 3), ("H", 900), ("FEEDBACK", 3)])
def test_a_wrong_operation_has_the_same_message(wrong, share_all):
    """The arrays are changed below, since a circuit does not take such an operation."""
    n, q = 60, 5
    fields = [np.array(a, dtype=np.int64) for a in _symbol_run.circuit_arrays(layers(q, n, 4, 1))]
    ends, gates, qudits, targets = fields[:4]
    row = int(np.flatnonzero(gates == 9)[-1])
    at = int(ends[row]) - 1
    if wrong[0] == "CNOT":
        targets[at] = qudits[at]
    elif wrong[0] == "H":
        qudits[at] = 900
    else:
        gates[row], targets[at] = 33, 10 ** 6
    native, isa = _backend._native(), _backend.native_isa()
    found = {native.symbol_values(n, q, *fields, True, isa, 3, 0, threads)[:2] for threads in THREADS}
    assert len(found) == 1 and found.pop() == ({"CNOT": 2, "H": 1, "FEEDBACK": 3}[wrong[0]], at)


@needs_native
def test_threads_must_be_positive():
    with pytest.raises(ValueError, match="threads"):
        _backend._native().symbol_values(1, 2, *_symbol_run.circuit_arrays(Circuit(1, 2)), True, _backend.native_isa(),
                                         0, 0, 0)


@pytest.mark.parametrize("q", (2, 3, 5, 65537))
def test_from_circuit(q, monkeypatch):
    c = Circuit(1100 if NATIVE else 20, q)
    rng = np.random.default_rng(q)
    for _ in range(3):
        c.add_gate("H", rng.permutation(c.num_qudits)[:15].tolist())
        order = rng.permutation(c.num_qudits).tolist()
        for a, b in zip(order[::2], order[1::2]):
            c.add_gate("CNOT", a, b)
    expected = with_threads(monkeypatch, 1, lambda: CliffordTableau.from_circuit(c))
    for threads in THREADS[1:]:
        assert with_threads(monkeypatch, threads, lambda: CliffordTableau.from_circuit(c)) == expected


START = """
import os, resource, signal, sys
import numpy as np
from sdim import _backend, _symbol_run
from sdim._symbol_run import SymbolRun, one_shot
from tests.test_threads_in_one_run import layers
_symbol_run._THREADS_FROM = 0
if _backend._native():
    _backend._native().symbol_shared_work(1000.0)
def threads(k):
    _symbol_run.thread_count = lambda: k
def runs():
    return _backend._native().symbol_counted_runs()
"""


def in_new_process(code, **options):
    # The sdim that this process has comes first. The folder that holds tests comes last, so its sdim never replaces it.
    installed, here = (os.path.dirname(os.path.dirname(os.path.abspath(file))) for file in (_backend.__file__, __file__))
    paths = f"import sys\nsys.path.insert(0, {installed!r})\nsys.path.append({here!r})\n"
    done = subprocess.run([sys.executable, "-c", paths + START + textwrap.dedent(code)], capture_output=True, text=True,
                          timeout=300, **options)
    assert done.returncode == 0, done.stderr
    return done.stdout.split()


@needs_native
@pytest.mark.skipif(sys.platform != "linux", reason="sets limits of the process")
def test_threads_that_do_not_start():
    import resource

    if resource.getrlimit(resource.RLIMIT_STACK)[1] != resource.RLIM_INFINITY:
        pytest.skip("the stack has a hard limit")
    stack = 1 << 40
    out = in_new_process("""
        import threading
        c = layers(5, 450, 4, 1)
        threads(1)
        expected = one_shot(c, 3)
        threads(4)
        try:
            threading.Thread(target=int).start()
            print("started")
        except RuntimeError:
            print("none")
        assert np.array_equal(one_shot(c, 3), expected) and runs() == 0
        print("same")
        """, preexec_fn=lambda: resource.setrlimit(resource.RLIMIT_STACK, (stack, resource.RLIM_INFINITY)),
        env={**os.environ, "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"})
    if out[0] == "started":
        pytest.skip("this system starts threads with any stack")
    assert out == ["none", "same"]


@needs_native
@pytest.mark.skipif(sys.platform != "linux", reason="sets limits of the process")
@pytest.mark.parametrize("q, n", [(2, 3100), (5, 450)])
def test_no_memory(q, n):
    """A run without enough memory raises MemoryError, and the next one is right."""
    out = in_new_process(f"""
        c = layers({q}, {n}, 4, 1)
        threads(1)
        expected = one_shot(c, 3)
        threads(3)
        limits = resource.getrlimit(resource.RLIMIT_AS)
        def limit(more):
            with open("/proc/self/statm") as f:
                size = int(f.read().split()[0]) * resource.getpagesize()
            resource.setrlimit(resource.RLIMIT_AS, (size + more, limits[1]))

        # RLIMIT_AS limits new mappings. Hold spare blocks already in the heap
        # after the reference run, up to 8 MiB. Only failures of one_shot count.
        held = []
        limit(0)
        try:
            for _ in range(128):
                held.append(np.empty(65536, dtype=np.uint8))
        except MemoryError:
            pass
        finally:
            resource.setrlimit(resource.RLIMIT_AS, limits)

        for more in range(60):
            # Later shots can use saved forms and skip the threaded run.
            _symbol_run.operations_of(c).shot_forms = None
            limit(more << 18)
            try:
                got = one_shot(c, 3)
            except MemoryError:
                failed = True
            else:
                failed = False
            finally:
                resource.setrlimit(resource.RLIMIT_AS, limits)
            assert runs() == 0
            if not failed:
                assert np.array_equal(got, expected)
            print("none" if failed else "same")
        assert np.array_equal(one_shot(c, 3), expected)
        assert runs() == 0
        """, env={**os.environ, "MALLOC_MMAP_THRESHOLD_": "65536"})        # so that freed memory goes back
    assert len(out) == 60 and set(out) == {"same", "none"}


@needs_native
@pytest.mark.skipif(not hasattr(signal, "setitimer"), reason="needs a timer")
@pytest.mark.parametrize("threads", (1, 3))
def test_ctrl_c_ends_a_long_run(threads):
    out = in_new_process(f"""
        import time
        c = layers(3, 5000, 8, 1)
        small = layers(3, 450, 4, 1)
        threads({threads})
        expected = one_shot(small, 3)
        start = time.perf_counter()
        one_shot(c, 3)
        whole = time.perf_counter() - start
        signal.signal(signal.SIGALRM, signal.default_int_handler)
        signal.setitimer(signal.ITIMER_REAL, whole / 4)
        try:
            one_shot(c, 3)
            print("finished")
        except KeyboardInterrupt:
            print("stopped")
        assert runs() == 0
        assert np.array_equal(one_shot(small, 3), expected)
        """)
    assert out == ["stopped"]


@needs_native
@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs fork")
def test_a_forked_process_runs_with_threads_of_its_own():
    out = in_new_process("""
        import threading, time, warnings
        warnings.simplefilter("ignore")
        c = layers(5, 450, 4, 1)
        large = layers(3, 2000, 8, 1)
        threads(3)
        expected, whole = one_shot(c, 3), []
        other = threading.Thread(target=lambda: whole.append(one_shot(large, 3)))
        other.start()
        time.sleep(0.05)
        for _ in range(3):
            child = os.fork()
            if child == 0:
                os._exit(0 if runs() == 0 and np.array_equal(one_shot(c, 3), expected) and runs() == 0 else 1)
            assert os.waitstatus_to_exitcode(os.waitpid(child, 0)[1]) == 0
        other.join()
        assert np.array_equal(whole[0], one_shot(large, 3))
        print("same")
        """)
    assert out == ["same"]


@needs_native
@pytest.mark.skipif(not hasattr(os, "fork") or not hasattr(signal, "setitimer"), reason="needs fork and a timer")
@pytest.mark.parametrize("raises", (False, True))
def test_a_signal_handler_forks(raises):
    """The new process goes on in the middle of the run, without the threads that the run had."""
    out = in_new_process(f"""
        import time, warnings
        warnings.simplefilter("ignore")
        threads(3)
        # The run looks for signals at most once every 100 ms. Give it several chances on a fast machine.
        for depth in (8, 16, 32):
            c = layers(3, 5000, depth, 1)
            start = time.perf_counter()
            expected = one_shot(c, 3)
            whole = time.perf_counter() - start
            if whole >= 0.3:
                break
        child = []
        def handler(*_):
            assert runs() == 1        # before the fork, while the parent still has its threads
            child.append(os.fork())
            if child[0] == 0:
                signal.signal(signal.SIGALRM, signal.SIG_DFL)
                signal.alarm(60)        # ends a process that hangs
                if {raises}:
                    raise KeyboardInterrupt
        signal.signal(signal.SIGALRM, handler)
        signal.setitimer(signal.ITIMER_REAL, whole / 4)
        code = 1
        try:
            got = one_shot(c, 3)
        except KeyboardInterrupt:
            if child == [0] and {raises}:
                code = 0 if np.array_equal(one_shot(c, 3), expected) else 1
        else:
            if child != [0] or not {raises}:
                code = 0 if np.array_equal(got, expected) else 1
        finally:
            code += runs() != 0
            if child == [0]:
                os._exit(code)
            signal.setitimer(signal.ITIMER_REAL, 0)
        assert len(child) == 1
        assert os.waitstatus_to_exitcode(os.waitpid(child[0], 0)[1]) == 0
        print("same" if code == 0 else "other")
        """)
    assert out == ["same"]


@needs_native
def test_several_callers_at_once(share_all, monkeypatch):
    """They divide the threads, and the count of the runs is 0 again at the end."""
    circuits = [layers(q, n, 6, q) for q, n in ((2, 700), (3, 300), (5, 150), (2, 500))]
    expected = with_threads(monkeypatch, 1, lambda: [one_shot(c, 5).tobytes() for c in circuits])

    def call(k):
        return [one_shot(circuits[k], 5).tobytes() == expected[k] for _ in range(20)]

    with ThreadPoolExecutor(len(circuits)) as pool:
        assert all(map(all, with_threads(monkeypatch, 4, lambda: list(pool.map(call, range(len(circuits)))))))
    assert _backend._native().symbol_counted_runs() == 0
