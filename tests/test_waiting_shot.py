"""A shot that waits to be read is still there after an exception in its run, and gives the same values then."""
import os
import pathlib
import pickle
import random
import signal
import sys

import numpy as np
import pytest

import sdim
from sdim import Circuit, Program, _backend, _frame_forward, _streams, circuit as circuit_module, program as program_module
from sdim.tableau import _draws

SDIM = str(pathlib.Path(sdim.__file__).parent) + os.sep
READS = {
    "results": lambda p: repr(p.measurement_results),
    "tableau": lambda p: _arrays(p.stabilizer_tableau),
    "pickle": lambda p: _both(pickle.loads(pickle.dumps(p))),
}
# A call, its options, how often it is made, and whether the forward frame sampler is on.
CALLS = {
    "frames again": ("sample_detectors", 5000, {}, 3, "0"),
    "few detectors": ("sample_detectors", 2, {}, 1, "1"),
    "many detectors": ("sample_detectors", 5000, {}, 1, "1"),
    "few records": ("sample_measurements", 2, {}, 2, "1"),
    "many records": ("sample_measurements", 5000, {}, 1, "1"),
    "phase space": ("sample_measurements", 3, {"method": "phase_space"}, 2, "0"),
}


def _arrays(tableau):
    return {name: np.asarray(value).tolist() for name, value in vars(tableau).items() if isinstance(value, np.ndarray)}


def _both(program):
    return repr(program.measurement_results), _arrays(program.stabilizer_tableau)


def _circuit(q, loops):
    circuit = Circuit(3, q)
    circuit.add_gate("H", 0)
    circuit.add_gate("CNOT", 0, 1)
    circuit.add_gate("N1", 1, prob=0.25, noise_channel="d")
    circuit.add_gate("M", [0, 1])
    circuit.add_gate("H", 2)
    circuit.add_gate("M_X", 0)
    circuit.add_gate("RESET", 2)
    circuit.add_gate("DETECTOR", expr="rec[-1]")
    return circuit * 5 if loops else circuit


def _waiting(call, q, loops):
    """A Program after a call that leaves its shot without noise for later."""
    method, shots, options, times, _ = CALLS[call]
    random.seed(7)
    np.random.seed(7)
    program = Program(_circuit(q, loops))
    for _ in range(times):
        getattr(program, method)(shots, **options)
    if program.__dict__["_pending_reference"] is None and not _backend.native_available():
        pytest.skip("without the extension this call runs its shot at once")
    return program


def _interrupted(work, number, error) -> bool:
    """Whether work() reached the line `number` of the package, where it raises `error`."""
    seen = 0

    def trace(frame, event, _):
        nonlocal seen
        # Not in the locks of the circuits and not where the private generator or the shared fields are taken away: a trace function can raise in a
        # `finally` before its first line, where no signal handler runs. Nor where kernels load, since it can raise there before a
        # `with` gives back the lock of numba, and other threads wait then.
        if not frame.f_code.co_filename.startswith(SDIM) or frame.f_code.co_filename in (circuit_module.__file__, _draws.__file__) \
                or frame.f_code.co_filename.endswith(("_jit.py", "_lazy_jit.py")) or frame.f_code is _backend.with_shared_fields.__code__:
            return None
        if event == "line":
            seen += 1
            if seen == number:
                sys.settrace(None)
                raise error
        return trace
    old = sys.gettrace()
    sys.settrace(trace)
    try:
        work()
    except error:
        return True
    finally:
        sys.settrace(old)
    return False


@pytest.mark.parametrize("read", READS)
@pytest.mark.parametrize("loops", [False, True])
@pytest.mark.parametrize("q", [2, 3])
@pytest.mark.parametrize("call", CALLS)
def test_an_exception_at_any_line_of_the_shot(call, q, loops, read, monkeypatch):
    if call == "phase space" and q == 2:
        pytest.skip("it needs an odd dimension")
    monkeypatch.setattr(_streams, "EVENTS", CALLS[call][-1] == "1")
    program = _waiting(call, q, loops)
    assert program.__dict__["_pending_reference"] is not None
    want = _both(program)
    assert program.__dict__["_pending_reference"] is None
    number, step, hits = 1, 1, 0
    while True:
        program = _waiting(call, q, loops)
        if not _interrupted(lambda: READS[read](program), number, (KeyboardInterrupt, MemoryError)[number % 2]):
            break
        hits += 1
        state = program.__dict__
        # Both or neither.
        if (pending := state["_pending_reference"]) is not None:
            assert pending.results and pending.tableau
        assert _both(program) == want, number
        # Every line at first, and then fewer of them.
        step += hits % 20 == 0
        number += step
    assert hits > 10
    READS[read](program)
    assert _both(program) == want


@pytest.mark.parametrize("read", READS)
@pytest.mark.parametrize("call", ["frames again", "few detectors", "many detectors"])
@pytest.mark.parametrize("q", [4, 6])
def test_an_exception_in_a_shot_with_fixed_outcomes(call, q, read, monkeypatch):
    """At composite q the results can be there before the tableau, and what is missing still comes."""
    monkeypatch.setattr(_streams, "COMPOSITE", True)
    monkeypatch.setattr(_streams, "EVENTS", CALLS[call][-1] == "1")
    program = _waiting(call, q, False)
    assert program.__dict__["_pending_reference"] is not None
    want = _both(program)
    number = 1
    while _interrupted(lambda: READS[read](_waiting(call, q, False)), number, KeyboardInterrupt):
        number += 1
        program = _waiting(call, q, False)
        _interrupted(lambda: READS[read](program), number, KeyboardInterrupt)
        assert _both(program) == want, number
        number += number // 20
    assert number > 10


@pytest.mark.parametrize("call", CALLS)
def test_the_next_call_after_an_exception(call, monkeypatch):
    monkeypatch.setattr(_streams, "EVENTS", CALLS[call][-1] == "1")
    program = _waiting(call, 3, False)
    assert program.__dict__["_pending_reference"] is not None
    with monkeypatch.context() as patch:
        def stop(*args, **kwargs):
            raise KeyboardInterrupt
        patch.setattr(Program, "_simulate_tableau", stop)
        for read in READS.values():
            with pytest.raises(KeyboardInterrupt):
                read(program)
    assert program.sample_measurements(4).shape == (4, 4)
    assert program.sample_detectors(4)[0].shape == (4, 1)
    assert len(program.measurement_results) == 3


@pytest.mark.parametrize("name", ["results", "tableau"])
def test_a_value_that_was_set_stays_after_an_exception(name, monkeypatch):
    program = _waiting("phase space", 3, False)
    results, tableau = _both(_waiting("phase space", 3, False))
    if name == "results":
        program.measurement_results = own = [["mine"]]
    else:
        program.stabilizer_tableau = own = Program(Circuit(3, 3)).stabilizer_tableau
    other = "tableau" if name == "results" else "results"
    assert _interrupted(lambda: READS[other](program), 12, KeyboardInterrupt)
    assert READS[other](program) == (tableau if other == "tableau" else results)
    assert (program.measurement_results if name == "results" else program.stabilizer_tableau) is own


def test_the_private_generator_goes_after_an_exception():
    def stop():
        assert _draws.outcome_generator() is rng
        raise KeyboardInterrupt
    rng = random.Random(1)
    with pytest.raises(KeyboardInterrupt) as kept:
        _draws.with_private_draws(rng, stop)
    assert _draws.outcome_generator() is random and kept.value is not None
    assert _draws.with_private_draws(rng, lambda: _draws.with_private_draws(random, _draws.outcome_generator)) is random
    assert _draws.with_private_draws(rng, _draws.outcome_generator) is rng


@pytest.mark.parametrize("loops", [False, True])
@pytest.mark.parametrize("q", [2, 3])
@pytest.mark.parametrize("shots", [0, 1, 40])
def test_an_exception_at_any_line_of_a_call(shots, q, loops, monkeypatch):
    # The tableau of the call before, of this call, or of the start of its shot: there is always one.
    monkeypatch.setattr("sdim._streams.EVENTS", False)
    number, hits = 1, 0
    while True:
        random.seed(7)
        np.random.seed(7)
        program = Program(_circuit(q, loops))
        program.sample_detectors(5)

        def call():
            if shots:
                program.circuits[0].add_gate("X", 0)
                program.sample_measurements(shots)
            else:
                program.simulate(1)
        if not _interrupted(call, number, KeyboardInterrupt):
            break
        hits += 1
        assert program.stabilizer_tableau.num_qudits == 3 and len(program.measurement_results) == 3, number
        assert program.sample_measurements(4).shape[0] == 4
        number += 1 + hits // 150
    assert hits > 20


@pytest.mark.parametrize("nested", [False, True])
def test_the_shared_fields_go_after_an_exception(nested):
    """A list of instructions that somebody changes in place later is read again."""
    circuit = Circuit(1, 5)
    circuit.add_gate("X", 0)
    circuit.add_gate("M", 0)
    circuit.operations = list(circuit.operations)

    def read():
        return Program(circuit).sample_measurements(1).tolist()

    def stop():
        assert read() == [[1]]
        assert _backend._FIELDS.memo or _backend._FIELDS.memo == {} and not _backend.native_available()
        raise KeyboardInterrupt
    with pytest.raises(KeyboardInterrupt) as kept:
        _backend.with_shared_fields((lambda: _backend.with_shared_fields(stop)) if nested else stop)
    assert _backend._FIELDS.memo is None and kept.value is not None
    other = Circuit(1, 5)
    other.add_gate("X_INV", 0)
    circuit.operations[0] = other.operations[0]
    assert read() == [[4]]


@pytest.mark.skipif(not hasattr(signal, "setitimer") or not hasattr(signal, "SIGALRM"), reason="needs a timer")
def test_a_signal_at_any_moment_leaves_no_shared_fields():
    """A handler can run as a `with` ends, and before 2.1 the fields stayed then."""
    def stop(*_):
        raise KeyboardInterrupt
    before, left, kept = signal.signal(signal.SIGALRM, stop), 0, []
    rng = random.Random(3)
    try:
        for _ in range(3000):
            try:
                signal.setitimer(signal.ITIMER_REAL, rng.uniform(2e-6, 6e-5))
                while True:
                    _backend.with_shared_fields(int)
            except KeyboardInterrupt as error:
                kept.append(error)
            left += _backend._FIELDS.memo is not None
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, before)
        _backend._FIELDS.memo = None
    assert left == 0 and len(kept) == 3000


class NoCopy(float):
    """A probability that can't be copied."""

    def __deepcopy__(self, memo):
        raise TypeError("no copies")


CHANGES = {
    "a gate more": lambda p: p.circuits[0].add_gate("X", 0),
    "another circuit": lambda p: p.circuits.__setitem__(0, _circuit(3, True)),
    "a gate that no shot takes": lambda p: p.circuits[0].add_gate("T", 0),
    "no circuit": lambda p: p.circuits.clear(),
    "None for a circuit": lambda p: p.circuits.__setitem__(0, None),
    "the tableau": lambda p: p.initial_tableau.phase_vector.__setitem__(0, 1),
}


@pytest.mark.parametrize("start", ["zero", "tableau"])
@pytest.mark.parametrize("change", [None, *CHANGES])
def test_what_cannot_be_copied_and_changes_after_an_exception(change, start, monkeypatch):
    def call(program):
        random.seed(3)
        np.random.seed(3)
        return program.sample_measurements(3, method="phase_space")

    def made():
        circuit = _circuit(3, False)
        circuit.add_gate("N1", 0, prob=NoCopy(0.25), noise_channel="f")
        circuit.add_gate("M", 0)
        tableau = None
        if start == "tableau":
            first = Circuit(3, 3)
            first.add_gate("H", 1)
            first.add_gate("X", 0)
            tableau = Program(first)
            tableau.simulate(1)
            tableau = tableau.stabilizer_tableau
        return Program(circuit, tableau)

    if change == "the tableau" and start == "zero":
        pytest.skip("the call makes this one itself")
    program = made()
    call(program)
    assert program.__dict__["_pending_reference"] is None
    want = _both(program)
    program = made()
    with monkeypatch.context() as patch:
        def stop(*args, **kwargs):
            raise KeyboardInterrupt
        patch.setattr(Program, "_simulate_tableau", stop)
        with pytest.raises(KeyboardInterrupt):
            call(program)
    assert program.__dict__["_pending_reference"] is not None
    if change is None:
        assert _both(program) == want
        return
    CHANGES[change](program)
    for read in READS.values():
        with pytest.raises(RuntimeError, match="have changed since"):
            read(program)
    if change not in ("a gate that no shot takes", "no circuit", "None for a circuit"):
        call(program)
        assert len(program.measurement_results) == 3


def test_sdim_sets_the_private_generator_with_the_function():
    # `with private_draws(...)` can leave it set after a Ctrl+C, see with_private_draws.
    for path in pathlib.Path(SDIM).rglob("*.py"):
        assert "with private_draws(" not in path.read_text(encoding="utf-8"), path


def test_a_handler_that_adds_a_detector_while_the_plan_is_made(monkeypatch):
    monkeypatch.setattr(_streams, "EVENTS", True)
    made, program = _frame_forward.plan_of, Program(_circuit(2, False))

    def interrupted(circuits, *args, **kwargs):
        plan = made(circuits, *args, **kwargs)
        monkeypatch.setattr(_frame_forward, "plan_of", made)
        circuits[0].add_gate("DETECTOR", expr="rec[-2]")
        return plan
    monkeypatch.setattr(_frame_forward, "plan_of", interrupted)
    program.sample_detectors(300)
    assert _frame_forward.plan_of is made and program.sample_detectors(300)[0].shape == (300, 2)
