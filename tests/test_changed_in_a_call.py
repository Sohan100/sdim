"""A signal handler that changes a circuit during a call. Nothing that the call keeps may stand for the changed circuit later."""
import copy
import os
import pathlib
import sys

import numpy as np
import pytest

import sdim
import sdim.magic
from sdim import Circuit, Program, _backend, program as program_module
from sdim.dem import DetectorErrorModel

# The lines of a call before which the circuit changes, about.
LINES = 10 ** 9 if os.environ.get("SDIM_STORE_CHANGES_FULL", "0") != "0" else 60 if _backend.native_available() else 12
SDIM = str(pathlib.Path(sdim.__file__).parent) + os.sep


def _circuit(q, listed, table=None):
    circuit = Circuit(3, q)
    circuit.add_gate("H", 0)
    circuit.add_gate("CNOT", 0, 1)
    if table is None:
        circuit.add_gate("N1", 1, prob=0.25, noise_channel="d")
    else:
        circuit.add_gate("N1", 1, pauli_probs=table)
    circuit.add_gate("RESET", 2)
    circuit.add_gate("M", [0, 1, 2])
    circuit.add_gate("DETECTOR", expr="rec[-1]")
    if listed:
        circuit.operations
    return circuit


def _add_detector(circuit):
    circuit.add_gate("DETECTOR", expr="2*rec[-1]")


def _add_measurement(circuit):
    circuit.add_gate("M", 2)


def _set_noise(circuit):
    circuit.operations[2].params["prob"] = 0.0


def _new_noise(circuit):
    circuit.operations[2].params = {"prob": 0.0, "noise_channel": "d"}


def _detectors(program, **options):
    return program.sample_detectors(40, **options)[0]



def _simulated(program):
    """A row for each shot, with a column for each measurement."""
    return np.array([[shot.measurement_value for shot in shots] for qudit in program.simulate(40)[0] for shots in qudit]).T


CALLS = {
    "detectors": _detectors,
    "records": lambda p: p.sample_measurements(40),
    "dem": lambda p: _detectors(p, method="dem"),
    "phase space": lambda p: p.sample_measurements(40, method="phase_space"),
    "simulate": _simulated,
    "sampler": lambda p: sdim.magic.compile_sampler(p.circuits[0], seed=3).sample(40)[0],
    "model": lambda p: str(DetectorErrorModel.from_circuit(p.circuits[0])),
}


def _run(work, act=None, at=None):
    """work(), with act() before the first run of the line `at` of sdim. Without `at`, the lines that it runs."""
    lines = {}

    def trace(frame, event, _):
        if not frame.f_code.co_filename.startswith(SDIM):
            return None
        if event == "line":
            place = frame.f_code.co_filename, frame.f_lineno
            if place not in lines:
                lines[place] = None
                if place == at:
                    sys.settrace(None)
                    act()
        return trace if at is None or at not in lines else None
    old = sys.gettrace()
    sys.settrace(trace)
    try:
        work()
    except (ValueError, IndexError, KeyError):
        # A call may refuse what is half old and half new.
        if at is None:
            raise
    finally:
        sys.settrace(old)
    return list(lines)


@pytest.mark.parametrize("change, listed", [(_add_detector, False), (_add_measurement, False), (_add_detector, True), (_set_noise, True), (_set_noise, False),
                                            (_new_noise, True), (_new_noise, False)])
@pytest.mark.parametrize("q", [2, 3, 6])
@pytest.mark.parametrize("name", CALLS)
def test_later_calls_see_the_change(name, q, change, listed, monkeypatch):
    if name == "phase space" and q % 2 == 0:
        pytest.skip("only for odd q")
    if name in ("dem", "model", "sampler") and q == 6:
        pytest.skip("only for prime q")
    if name in ("records", "simulate") and change is _add_detector or name in ("dem", "model", "sampler") and change is _add_measurement:
        pytest.skip("the call doesn't read this")
    monkeypatch.setattr(program_module, "_FIRST_CALL_CACHE_MIN_PLAN_BYTES", 0)
    call = CALLS[name]

    def changed(value):
        """Whether the rows or the model are those of the changed circuit."""
        if name == "model":
            return value == want
        if change in (_add_detector, _add_measurement):
            return value.shape == want.shape
        if name == "simulate":      # its rows have the reset too, sorted by qudit
            return (value[:, 0] == value[:, 1]).all()
        return not np.asarray(value).any() if name in ("detectors", "dem", "sampler") else (value[:, 1] == value[:, 2]).all()
    after = _circuit(q, listed)
    if change in (_set_noise, _new_noise):
        after.add_gate("DETECTOR", expr="rec[-2] - rec[-3]")
    change(after)
    want = call(Program(after))
    assert changed(want)

    def made():
        circuit = _circuit(q, listed)
        if change in (_set_noise, _new_noise):
            circuit.add_gate("DETECTOR", expr="rec[-2] - rec[-3]")
        program = Program(circuit)
        call(program)       # so that the next call of a program with this circuit keeps what it builds
        return circuit, program
    for again in (False, True):
        circuit, program = made()
        lines = _run(lambda: call(program if again else Program(circuit)))
        wrong = []
        for at in lines[::1 + len(lines) // LINES]:
            circuit, program = made()
            if again:
                program_module._SHARED_FRAME_CACHE[0] = program._frame_cache = program._dem_cache = None
                program.__dict__.pop("_point_cache", None)
            now = program if again else Program(circuit)
            # The line can be one that only the first run of all comes to.
            if at not in _run(lambda: call(now), lambda: change(circuit), at):
                continue
            if not all(changed(call(p)) for p in (now, Program(circuit), now)):
                wrong.append(at)
        assert not wrong


@pytest.mark.parametrize("listed", [False, True])
@pytest.mark.parametrize("q", [2, 3, 6])
@pytest.mark.parametrize("name", ["detectors", "dem", "phase space", "sampler"])
def test_later_calls_see_a_changed_table(name, q, listed, monkeypatch):
    """The dict of pauli_probs changes in place, which leaves the store and its size as they are."""
    if name == "phase space" and q % 2 == 0 or name in ("dem", "sampler") and q == 6:
        pytest.skip("not for this q")
    monkeypatch.setattr(program_module, "_FIRST_CALL_CACHE_MIN_PLAN_BYTES", 0)

    def made():
        table = {(1, 0): 0.5}
        circuit = _circuit(q, listed, table)
        circuit.add_gate("DETECTOR", expr="rec[-2] - rec[-3]")
        return table, circuit

    def quiet(program):
        rows = CALLS[name](program)
        return (rows[:, 1] == rows[:, 2]).all() if name == "phase space" else not np.asarray(rows).any()
    assert not quiet(Program(made()[1]))
    lines = _run(lambda: CALLS[name](Program(made()[1])))
    wrong = []
    for at in lines[::1 + len(lines) // LINES]:
        table, circuit = made()
        program = Program(circuit)
        if at in _run(lambda: CALLS[name](program), lambda: table.update({(1, 0): 1e-12}), at):
            wrong += [at] * (not all(map(quiet, (program, Program(circuit), program))))
    assert not wrong


@pytest.mark.skipif(not _backend.native_available(), reason="only the extension leaves a tableau for later")
@pytest.mark.parametrize("act", ["read", "shot", "copy", "sampler"])
@pytest.mark.parametrize("q", [2, 3])
def test_the_tableau_is_read_while_it_is_made(q, act):
    """An outer read gives the tableau of the last shot, also where that one was run or read inside of it."""
    def arrays(tableau):
        return [np.asarray(x).tolist() for x in (tableau.x_block, tableau.z_block, tableau.phase_vector)]

    def made():
        circuit = _circuit(q, False)
        for _ in range(3 * (act == "sampler")):
            Program(circuit).sample_measurements(2)
        program = Program(circuit)
        program.simulate(1)
        assert "_lazy_tableau" in program.__dict__
        return program
    lines = _run(lambda program=made(): program.stabilizer_tableau)
    assert lines
    for at in lines:
        program, inner = made(), []

        def handler():
            if act == "shot":
                program.simulate(1)
            if act == "sampler":        # its reference shot waits until somebody reads the tableau
                program.sample_measurements(2)
                return
            inner.append(copy.deepcopy(program).stabilizer_tableau if act == "copy" else program.stabilizer_tableau)
        outer = []
        _run(lambda: outer.append(program.stabilizer_tableau), handler, at)
        assert outer[0] is not None
        if act == "sampler":
            assert program.stabilizer_tableau is not None
            continue
        assert inner and arrays(inner[0]) == arrays(program.stabilizer_tableau)
        # A shot at the last lines comes after the outer read has its tableau.
        assert act == "shot" or arrays(outer[0]) == arrays(inner[0])
        assert act == "copy" or program.stabilizer_tableau is inner[0]
        assert "_lazy_tableau" not in program.__dict__


@pytest.mark.parametrize("q", [2, 3])
def test_a_sampler_runs_while_the_results_are_read(q):
    def made():
        program = Program(_circuit(q, False))
        program.simulate(1)
        return program
    for at in _run(lambda program=made(): program.measurement_results):
        program, outer = made(), []
        _run(lambda: outer.append(program.measurement_results), lambda: program.sample_measurements(2), at)
        # The next read gives those of the later shot, also where the outer read had its own by then.
        want = [[shot.measurement_value for shots in qudit for shot in shots] for qudit in program.measurement_results]
        assert outer[0] is not None and [len(qudit) for qudit in outer[0]] == [len(values) for values in want]
        assert "_reference_records" not in program.__dict__ or program._reference_records is None


@pytest.mark.parametrize("circuits", [1, 2])
def test_dense_is_kept_only_for_the_circuit_that_was_looked_at(circuits, monkeypatch):
    if not _backend.native_available():
        pytest.skip("needs the extension")
    from sdim import _form_shots
    program = Program(_circuit(3, False))
    if circuits == 2:
        program.append_circuit(_circuit(3, False))
    look = [True]

    def is_dense(held, n, q):
        if look.pop():
            held[0].add_gate("CNOT", 0, 1)
        look.append(False)
        return len(held[0].operations if circuits == 2 else held[0].__dict__["operations"]) > 6 and not look[0] and len(calls) > 0
    calls = []
    monkeypatch.setattr(_form_shots, "is_dense", is_dense)
    assert not _form_shots._known_dense(program, program.circuits, 3, 3)
    calls.append(1)
    assert _form_shots._known_dense(program, program.circuits, 3, 3)
