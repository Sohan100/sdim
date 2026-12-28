"""
What a signal handler raises reaches the caller, also where a fallback catches errors.

The handler runs at chosen Python lines of a call, so also inside the functions that sdim._native
calls back into, without depending on timing.
"""
import ctypes
import dis
import enum
import gc
import linecache
import os
import pathlib
import signal
import subprocess
import sys
import time

import numpy as np
import pytest

import sdim._backend
import sdim._gc
from sdim import Circuit, Program
from sdim._arrays import same_array
from sdim._signals import call_for_tuple, interrupt_behind, raised_by_signal_handler, whole_tuple
from sdim.dem import DetectorErrorModel
from sdim.stim_io import from_stim, to_stim
from tests._stop_lines import GIVING_BACK

SIGNAL = signal.SIGINT


class Timeout(TimeoutError):
    """An Exception, as an alarm's: `except Exception` catches it."""


@pytest.fixture
def handler():
    raises = [Timeout]

    def raising(signum, frame):
        raise raises[0]

    old = signal.signal(SIGNAL, raising)
    yield raises
    signal.signal(SIGNAL, old)


def _lets_go(frame):
    """
    Whether the frame is about to let a caught exception go, as at the line of `pass` in `except KeyError: pass`.  CPython
    runs no signal handler there, and an exception raised there would leave the caught one in sys.exception() for good.
    """
    code = frame.f_code
    if code not in _CODE:
        _CODE[code] = code.co_code                  # made anew by each read
    return dis.opname[_CODE[code][frame.f_lasti]] == "POP_EXCEPT"


_CODE = {}


def _at_line(call, k):
    """Runs call() with the signal at the k-th line it reaches. Returns (reached it, lines seen)."""
    seen, sent = [0], [False]

    def trace(frame, event, arg):
        # Not at a `with` line. The event there also comes on the way out of the block, before the lock is given
        # back, where no signal handler runs.
        giving_back = (frame.f_code.co_filename, frame.f_lineno) in GIVING_BACK
        if event == "call" or event == "line" and not giving_back and not _lets_go(frame) and not linecache.getline(
                frame.f_code.co_filename, frame.f_lineno).lstrip().startswith("with "):
            seen[0] += 1
            if seen[0] == k:
                sent[0] = True
                signal.raise_signal(SIGNAL)
        return trace

    old, collecting = sys.gettrace(), gc.isenabled()
    sys.settrace(trace)
    try:
        call()
    finally:
        sys.settrace(old)
        if collecting:
            gc.enable()                             # a signal at the start of the exit of a pause leaves it paused
    return sent[0], seen[0]


def _lost(make, raised, points=250):
    """
    The line numbers, of `points` spread over the call, at which the signal did not reach the caller.  The lines that
    _lets_go leaves out are not among them: 0, 4, 4 and 0 of 195, 2995, 3617 and 1921 in the four calls below on 3.11,
    and 0, 0, 4 and 0 on 3.13.
    """
    make()()                                        # what a process does once
    _, total = _at_line(make(), 0)
    lost = []
    for k in sorted({1 + i * total // points for i in range(points)}):
        try:
            sent, _ = _at_line(make(), k)
        except raised:
            continue
        if sent:
            lost.append(k)
    return lost


def _circuit(q):
    circuit = Circuit(4, q)
    for round_ in range(2):
        circuit.add_gate("H", 0)
        circuit.add_gate("SUM", 0, 1)
        circuit.add_gate("N1", 0, prob=0.02, noise_channel="f")
        circuit.add_gate("N1", 2, pauli_probs={"X": 0.01, "Z": 0.02})
        circuit.add_gate("MR", 0)
        circuit.add_gate("M", 2)
        circuit.add_gate("DETECTOR", records=[-2], coefficients=[1], coords=[round_, 0])
    circuit.add_gate("LOGICAL_OBSERVABLE", records=[-1], coefficients=[1], observable_index=0)
    return circuit


def _reads_stim():
    text = to_stim(_circuit(2))
    return lambda: from_stim(text)


def _builds_a_model():
    circuit = _circuit(3)                           # its pauli_probs go through a call from C++
    return lambda: DetectorErrorModel.from_circuit(circuit)


def _samples_again():
    program = Program(_circuit(3))
    program.sample_detectors(3)
    program.sample_measurements(3)
    return lambda: (program.sample_detectors(8), program.sample_measurements(8))


def _samples_first():
    circuit = _circuit(2)
    return lambda: Program(circuit).sample_detectors(8)


@pytest.mark.parametrize("raised", [Timeout, KeyboardInterrupt])
@pytest.mark.parametrize("make", [_reads_stim, _builds_a_model, _samples_again, _samples_first])
def test_a_signal_at_any_line_reaches_the_caller(handler, make, raised):
    handler[0] = raised
    assert _lost(make, raised) == []
    assert not sdim._gc._lock._is_owned()           # this thread would not notice, the next one would wait forever
    assert getattr(sdim._backend._FIELDS, "memo", None) is None
    assert sys.exception() is None


@pytest.mark.parametrize("raised", [Timeout, KeyboardInterrupt])
def test_a_signal_while_grouping_frames_reaches_the_caller(handler, raised):
    from sdim._magic_decisions import DecisionSampler

    # Every frame is already known to have no model. Only the grouping of the rows runs.
    sampler = object.__new__(DecisionSampler)
    sampler._dimension = 3
    sampler._axes = (np.array([[1, 1], [1, 0]], dtype=np.int64),)
    sampler._unserved = {(0,): {(0,), (1,)}}
    frames = np.array([[1, 2], [1, 0], [2, 2], [1, 2]], dtype=np.int64)
    lost, found = sampler._look_up(frames)
    assert lost.tolist() == [True] * len(frames) and found is None
    handler[0] = raised
    assert _lost(lambda: lambda: sampler._look_up(frames), raised, points=500) == []


@pytest.mark.parametrize("raised", [Timeout, KeyboardInterrupt])
def test_a_signal_while_grouping_inputs_reaches_the_caller(handler, raised):
    from sdim._magic_branches import PartitionedSampler
    from threading import RLock
    from types import SimpleNamespace

    class Grouped(Exception):
        pass

    def grouped(pattern):
        raise Grouped

    # Stop at the first group, before compiling or drawing any shots.
    sampler = object.__new__(PartitionedSampler)
    sampler._lock = RLock()
    sampler._own = lambda: SimpleNamespace(num_inputs=2, dimension=3, driving_inputs=[0, 1], num_detectors=0,
                                          num_observables=0)
    sampler.sampler_for_pattern = grouped
    inputs = np.array([[1, 2], [1, 0], [2, 2], [1, 2]], dtype=np.int64)

    def run():
        try:
            sampler.sample(inputs)
        except Grouped:
            pass
    handler[0] = raised
    assert _lost(lambda: run, raised, points=500) == []
    assert not sampler._lock._is_owned()


def test_raised_by_signal_handler(handler):
    try:
        signal.raise_signal(SIGNAL)
    except Timeout as error:
        assert raised_by_signal_handler(error)
    try:
        raise Timeout
    except Timeout as error:
        assert not raised_by_signal_handler(error)
    assert not raised_by_signal_handler(Timeout())


def test_raised_by_signal_handler_of_a_method(handler):
    class Alarm:
        def __call__(self, signum, frame):
            raise Timeout

        def method(self, signum, frame):
            raise Timeout

    for function in (Alarm(), Alarm().method):
        signal.signal(SIGNAL, function)
        with pytest.raises(Timeout) as caught:
            signal.raise_signal(SIGNAL)
        assert raised_by_signal_handler(caught.value)


def test_same_array():
    a = np.arange(6).reshape(2, 3)
    assert same_array(a, a.copy()) and same_array([1, 2], np.array([1, 2], dtype=np.uint8))
    assert not same_array(a, a.T) and not same_array(a, a + 1) and not same_array([1], [1, 1])
    assert same_array([], [])


# A timer interrupts a small T gate call, whose kernel takes writeable and read-only arrays. The timer
# and the loop are in a function of their own, with the `try` around its call: in one function some
# interrupts come out past the `except`.
_INTERRUPTS = """
import random, signal, sys
from sdim import magic
from sdim.stim_io import from_stim

made = magic.model(from_stim("".join(x for x in sys.stdin.readlines() if not x.startswith("OUTPUT_QUBITS"))))
magic._LANE_SHOTS = 0
sampler = magic.MagicSampler(made, seed=3, dtype="auto")
sampler.sample(1000)
came = 0

def raising(*_):
    global came
    came += 1
    raise KeyboardInterrupt

def calls():
    signal.setitimer(signal.ITIMER_REAL, random.uniform(5e-6, 60e-6))
    before = came
    while came == before:
        sampler.sample(300)

def reported():
    try:
        calls()
    except KeyboardInterrupt:
        return True
    return False

random.seed(1)
signal.signal(signal.SIGALRM, raising)
print(sum(not reported() for _ in range(1500)))
"""


@pytest.mark.skipif(not hasattr(signal, "setitimer"), reason="needs setitimer")
def test_no_interrupt_is_lost_while_a_kernel_takes_its_arrays():
    """With NumPy before 2.1 and Python 3.13 or older nanobind's own loading of an array dropped some."""
    circuit = pathlib.Path(__file__).parent / "testdata" / "xtim" / "xdem" / "distillation_15_1_3_gatenoise.stim"
    done = subprocess.run([sys.executable, "-c", _INTERRUPTS], capture_output=True, text=True,
                          env={**os.environ, "NUMBA_NUM_THREADS": "1"}, input=circuit.read_text())
    assert done.returncode == 0, done.stderr[-2000:]
    assert int(done.stdout) == 0


def test_a_handler_is_found_through_the_cause_of_an_error():
    def handler(number, frame):
        raise TimeoutError

    old = signal.signal(signal.SIGINT, handler)
    try:
        try:
            try:
                signal.raise_signal(signal.SIGINT)
                time.sleep(0.01)
            except TimeoutError as timeout:
                raise SystemError("as numba makes it") from timeout
        except SystemError as error:
            assert raised_by_signal_handler(error)
            assert type(interrupt_behind(error)) is TimeoutError
    finally:
        signal.signal(signal.SIGINT, old)


def test_an_error_raised_while_the_caller_handles_a_handlers_error_is_not_one():
    def handler(number, frame):
        raise TimeoutError

    old = signal.signal(signal.SIGINT, handler)
    try:
        try:
            signal.raise_signal(signal.SIGINT)
            time.sleep(0.01)
        except TimeoutError:
            try:
                raise OSError("expected")
            except OSError as error:
                assert not raised_by_signal_handler(error)
    finally:
        signal.signal(signal.SIGINT, old)


# The first use of sdim inside an except clause for what a handler raised, where every error that sdim expects
# carries that exception as its context.
_FIRST_USE_IN_AN_EXCEPT_CLAUSE = """
import signal, sys, time

if sys.argv[1] == "missing":
    sys.modules["sdim._native"] = None      # its import raises ImportError, as when it was not built

def handler(number, frame):
    raise TimeoutError

signal.signal(signal.SIGINT, handler)
try:
    signal.raise_signal(signal.SIGINT)
    time.sleep(0.01)
except TimeoutError:
    from sdim.stim_io import from_stim
    circuit = from_stim("X_ERROR(0.1) 0\\nM 0\\nDETECTOR rec[-1]")
    from sdim.dem import DetectorErrorModel
    rows = DetectorErrorModel.from_circuit(circuit).compile_sampler(seed=1).sample(10)[0]
    assert rows.shape == (10, 1)
    print("sampled")
"""


@pytest.mark.parametrize("extension", ["as it is", "switched off", "missing"])
def test_the_first_use_while_a_handlers_error_is_handled(extension):
    env = {**os.environ, "SDIM_NO_NATIVE": "1"} if extension == "switched off" else None
    done = subprocess.run([sys.executable, "-c", _FIRST_USE_IN_AN_EXCEPT_CLAUSE, extension], capture_output=True,
                          text=True, env=env, timeout=600)
    assert done.stdout.strip() == "sampled", done.stderr


def test_an_error_of_an_enum_is_not_from_a_handler():
    """signal.getsignal gives enum members for the default handlers, whose class has a __call__ in Python."""
    class Kind(enum.Enum):
        ONE = 1

    with pytest.raises(ValueError) as caught:
        Kind(5)
    assert not raised_by_signal_handler(caught.value)


def test_an_interrupt_behind_two_errors_of_numba_is_found():
    interrupted = KeyboardInterrupt()
    inner, outer = SystemError("unpickle"), SystemError("dispatcher")
    inner.__cause__, outer.__cause__ = interrupted, inner
    assert interrupt_behind(outer) is interrupted
    assert interrupt_behind(inner) is interrupted
    inner.__cause__ = None
    assert interrupt_behind(outer) is None


def test_a_tuple_with_a_missing_item_is_an_interrupt():
    """What numba leaves when a signal handler raises while it builds a result. To read the item would end the process."""
    new = ctypes.pythonapi.PyTuple_New
    new.restype, new.argtypes = ctypes.py_object, [ctypes.c_ssize_t]
    assert whole_tuple((1, None, [])) == (1, None, [])
    assert whole_tuple(()) == ()
    assert whole_tuple(None) is None
    with pytest.raises(KeyboardInterrupt):
        whole_tuple(new(3))


def test_a_call_of_numba_that_was_interrupted_raises_the_interrupt():
    def interrupted():
        error = SystemError("as numba makes it")
        error.__cause__ = KeyboardInterrupt()
        raise error

    def broken():
        raise SystemError("another one")

    with pytest.raises(KeyboardInterrupt):
        call_for_tuple(interrupted)
    with pytest.raises(SystemError, match="another one"):
        call_for_tuple(broken)
    assert call_for_tuple(divmod, 7, 2) == (3, 1)
