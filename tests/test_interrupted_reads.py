"""A reference shot that waits, after its read was interrupted or refused memory: the next read gives what the first one would have given."""
import gc
import linecache
import os
import random
import signal
import sys
import threading
import weakref

import numpy as np
import pytest

import sdim
from sdim import Circuit, Program, _backend, program
from sdim.circuit_io import read_circuit, write_circuit
from sdim.tableau import _draws

HERE = os.path.dirname(os.path.abspath(sdim.__file__))
needs_native = pytest.mark.skipif(not _backend.native_available(), reason="needs the extension")


def circuit(q, n=3, layers=2, expr=False):
    rng = random.Random(5)
    c = Circuit(n, q)
    for _ in range(layers):
        c.add_gate("H", list(range(n)))
        c.add_gate("P", rng.sample(range(n), n // 2))
        at = rng.sample(range(n), n)
        for a, b in zip(at[::2], at[1::2]):
            c.add_gate("CNOT", a, b)
        c.add_gate("N1", 0, prob=.2)
        c.add_gate("M", 0)
    c.add_gate("M", list(range(n)))
    c.add_gate("DETECTOR", **({"expr": "rec[-1] - rec[-2]"} if expr else {"dits": [-1]}))
    return c


def twice(p):
    p.sample_detectors(4)
    p.sample_detectors(4)


# What leaves a shot that waits, and the events of the frame sampler.
CALLS = {
    "nothing": (lambda p: None, "0"),
    "detectors": (lambda p: p.sample_detectors(4), "1"),
    "detectors again": (twice, "0"),
    "records": (lambda p: p.sample_measurements(4), "0"),
    "simulate": (lambda p: p.simulate(), "0"),
    "phase space": (lambda p: p.sample_measurements(4, method="phase_space"), "0"),
}


def ready(q, call, monkeypatch, fixed, make=circuit):
    run, events = CALLS[call]
    monkeypatch.setattr("sdim._streams.EVENTS", events == "1")
    monkeypatch.setattr("sdim._streams.COMPOSITE", fixed)
    random.seed(3)
    np.random.seed(4)
    p = Program(make(q))
    run(p)
    return p


def left(p, names):
    out = []
    for name in names:
        value = getattr(p, name)
        assert value is not None
        if name == "measurement_results":
            out.append([[(m.measurement_value, m.deterministic) for m in one] if type(one) is list else one.measurement_value
                        for own in value for one in own])
        else:
            out.append([np.array(x) for x in (value.z_block, value.x_block, value.phase_vector)])
    return out


def equal(one, two):
    return all(np.array_equal(a, b) if isinstance(a, np.ndarray) else a == b for x, y in zip(one, two) for a, b in zip(x, y))


def read_until(p, name, stop, error):
    """
    Reads p.name, with `error` raised at the line number `stop` that runs in sdim, or at the next one if that line gives a
    thread its generator back, where Python handles no signal. False if the read ends before. Not where kernels load, since a
    trace function can raise there before a `with` gives back the lock of numba, and other threads wait then.
    """
    lines = 0

    def trace(frame, event, arg):
        nonlocal lines
        if not frame.f_code.co_filename.startswith(HERE) or frame.f_code.co_filename.endswith(("_jit.py", "_lazy_jit.py")):
            return None
        if event == "line":
            lines += 1
            if lines >= stop and not linecache.getline(frame.f_code.co_filename, frame.f_lineno).endswith("= previous\n"):
                raise error
        return trace

    before = sys.gettrace()
    sys.settrace(trace)
    try:
        getattr(p, name)
    except error:
        assert _draws.outcome_generator() is random and _draws.outcome_chooser() is None
        return True
    finally:
        sys.settrace(before)
    return False


# The phase space sampler takes an odd q.
@pytest.mark.parametrize("q, fixed, call", [
    (q, fixed, call) for q, fixed in ((2, False), (3, False), (6, False), (6, True), (4, True), (9, False), (9, True)) for call in CALLS
    if q % 2 or call != "phase space"])
def test_a_read_after_an_error_at_any_line(q, fixed, call, monkeypatch):
    names = ["stabilizer_tableau", "measurement_results"]
    want = left(ready(q, call, monkeypatch, fixed), names)
    left(ready(q, call, monkeypatch, fixed), names)          # what is imported or compiled once
    for name in names:
        stop, step = 1, 1
        while True:
            p = ready(q, call, monkeypatch, fixed)
            if not read_until(p, name, stop, KeyboardInterrupt if stop % 2 else MemoryError):
                break
            assert equal(left(p, names), want), stop
            # Each of the first lines, then fewer. The last ones, which set the state, come below.
            step = 1 if stop < 60 else stop // 12
            stop += step
        for back in range(1, 40):
            p = ready(q, call, monkeypatch, fixed)
            if stop - back > 0 and read_until(p, name, stop - back, MemoryError):
                assert equal(left(p, names), want), stop - back


@needs_native
@pytest.mark.skipif(not hasattr(signal, "setitimer"), reason="needs a timer signal")
@pytest.mark.parametrize("q", [3, 6])
@pytest.mark.parametrize("fixed", [False, True])
def test_a_read_after_a_signal_in_the_shot(q, fixed, monkeypatch):
    if threading.current_thread() is not threading.main_thread():
        pytest.skip("signals need the main thread")

    def make(q):
        return circuit(q, 60, 6)

    def ring(number, frame):
        raise KeyboardInterrupt

    names = ["stabilizer_tableau", "measurement_results"]
    want = left(ready(q, "detectors", monkeypatch, fixed, make), names)
    old = signal.signal(signal.SIGALRM, ring)
    try:
        for after in (.0002, .001, .003, .01, .03):
            p = ready(q, "detectors", monkeypatch, fixed, make)
            try:
                signal.setitimer(signal.ITIMER_REAL, after)
                p.stabilizer_tableau
                signal.setitimer(signal.ITIMER_REAL, 0)
            except KeyboardInterrupt:
                pass
            finally:
                signal.setitimer(signal.ITIMER_REAL, 0)
            assert equal(left(p, names), want)
    finally:
        signal.signal(signal.SIGALRM, old)


def test_a_handler_that_uses_the_program(monkeypatch):
    """What is set or run in the middle of a read is newer than the shot, so it stays."""
    p = ready(5, "detectors", monkeypatch, False)
    kept = p._pending_reference
    mine = object()
    shot = type(kept).shot

    def during(self):
        made = shot(self)
        p.stabilizer_tableau = mine
        return made

    monkeypatch.setattr(type(kept), "shot", during)
    assert p.measurement_results is not None
    assert p.stabilizer_tableau is mine


@pytest.mark.parametrize("fixed", [False, True])
@pytest.mark.parametrize("events", ["0", "1"])
@pytest.mark.parametrize("q", [2, 3, 4, 6])
def test_a_circuit_goes_with_its_program(q, events, fixed, monkeypatch, tmp_path):
    """After one call on a small circuit nobody else keeps it."""
    monkeypatch.setattr("sdim._streams.EVENTS", events == "1")
    monkeypatch.setattr("sdim._streams.COMPOSITE", fixed)
    write_circuit(circuit(q), "c.chp", directory=str(tmp_path))
    calls = [lambda p: p.sample_detectors(1), lambda p: p.sample_measurements(3), lambda p: p.simulate(),
             lambda p: (p.sample_detectors(2), p.stabilizer_tableau, p.measurement_results)]
    for make in (lambda: circuit(q), lambda: read_circuit(str(tmp_path / "c.chp"))):
        for call in calls:
            c = make()
            p = Program(c)
            gc.collect()
            gc.disable()
            try:
                call(p)
                ends = weakref.ref(c), weakref.ref(p)
                del c, p
                assert [end() for end in ends] == [None, None]
            finally:
                gc.enable()


@needs_native
@pytest.mark.parametrize("q", [4, 6, 9])
def test_the_fixed_reference_of_a_circuit_from_text(q, monkeypatch, tmp_path):
    """A circuit that has only been read as an object leaves the shot that its instructions leave."""
    monkeypatch.setattr("sdim._streams.EVENTS", True)
    monkeypatch.setattr("sdim._streams.COMPOSITE", True)
    write_circuit(circuit(q, 4, 5, expr=True), "c.chp", directory=str(tmp_path))
    names = ["stabilizer_tableau", "measurement_results"]
    seen = []
    for listed in (False, True):
        c = read_circuit(str(tmp_path / "c.chp"))
        assert c.__dict__["operations"].unread is not None
        if listed:
            c.operations[0]
        p = Program(c)
        random.seed(1)
        np.random.seed(1)
        rows = p.sample_detectors(3)
        seen.append((rows[0].tolist(), left(p, names), random.random(), np.random.random()))
    assert seen[0][0] == seen[1][0] and equal(seen[0][1], seen[1][1]) and seen[0][2:] == seen[1][2:]
