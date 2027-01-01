"""A signal handler that changes a circuit during a call. Nothing that the call keeps may stand for the changed circuit later."""
import copy
import os
import pathlib
import sys

import numpy as np
import pytest

import sdim
import sdim.magic
from sdim import Circuit, Program, _backend, _frame_forward, _measurement_records, _streams, program as program_module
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
@pytest.mark.parametrize("q, events, composite", [(2, False, False), (3, False, False), (6, False, False), (6, False, True),
                                                  (2, True, False), (3, True, False), (6, True, True), (4, True, True)])
@pytest.mark.parametrize("name", CALLS)
def test_later_calls_see_the_change(name, q, events, composite, change, listed, monkeypatch):
    if name == "phase space" and q % 2 == 0:
        pytest.skip("only for odd q")
    if name in ("dem", "model", "sampler") and q in (4, 6):
        pytest.skip("only for prime q")
    if name in ("records", "simulate") and change is _add_detector or name in ("dem", "model", "sampler") and change is _add_measurement:
        pytest.skip("the call doesn't read this")
    if events and name in ("phase space", "model", "sampler"):
        pytest.skip("EVENTS changes nothing in the call")
    monkeypatch.setattr(_streams, "EVENTS", events)
    monkeypatch.setattr(_streams, "COMPOSITE", composite)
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


@pytest.mark.parametrize("q", [2, 3, 6])
def test_sums_of_the_records_see_the_change(q, monkeypatch):
    """Detectors that the forward run refuses are added up from the records, by a program that stays for the next call."""
    monkeypatch.setattr(_streams, "EVENTS", True)
    monkeypatch.setattr(_streams, "COMPOSITE", True)
    monkeypatch.setattr(_frame_forward, "plan_of", lambda *args, **options: None)

    def made():
        circuit = _circuit(q, False)
        circuit.add_gate("DETECTOR", expr="rec[-2]*rec[-3]")
        return circuit, Program(circuit)
    program = made()[1]
    lines = _run(lambda: _detectors(program))
    assert program.__dict__.get("_event_sums") is not None or not _backend.native_available()
    wrong = []
    for at in lines[::1 + len(lines) // (3 * LINES)]:
        circuit, program = made()
        if at in _run(lambda: _detectors(program), lambda: _add_detector(circuit), at):
            wrong += [at for _ in range(2) if _detectors(program).shape != (40, 3)]
    assert not wrong


@pytest.mark.parametrize("listed", [False, True])
@pytest.mark.parametrize("start", [False, True])
@pytest.mark.parametrize("q", [2, 3, 6])
@pytest.mark.parametrize("circuits", [1, 2])
def test_a_refusal_is_of_the_circuit_before_the_search(circuits, q, start, listed, monkeypatch):
    """The note that a circuit has no record plan doesn't stand for one that changed during the search."""
    monkeypatch.setattr(_streams, "EVENTS", True)
    monkeypatch.setattr(_streams, "COMPOSITE", True)
    initial = None
    if start:
        first = Circuit(3, q)
        first.add_gate("H", 1)
        first = Program(first)
        first.simulate(1)
        initial = first.stabilizer_tableau

    def refused(act):
        circuit = _circuit(q, listed)
        program = Program(circuit)
        if circuits == 2:
            program.append_circuit(_circuit(q, listed))

        def search(*args, **options):
            act(circuit)
            return _measurement_records.STOPPED
        with monkeypatch.context() as patch:
            for name in ("_first_plan", "plan_of"):
                patch.setattr(_measurement_records, name, search)
            patch.setattr(_measurement_records, "_core_plan", lambda *args: None)     # test_core_record_plan has its search
            patch.setattr(_measurement_records, "_store_plan", lambda *args: None)
            patch.setattr("sdim._form_shots.form_plan", lambda *args, **options: None)
            assert _measurement_records._kept_plan(program, program.circuits, 3, q, initial) is None
        return _measurement_records.is_refused(program, program.circuits, 3, q)
    assert refused(lambda circuit: None)
    assert not refused(_add_measurement)


@pytest.mark.parametrize("listed", [False, True])
@pytest.mark.parametrize("q, switches", [(2, False), (3, False), (6, False), (2, True), (3, True), (6, True)])
@pytest.mark.parametrize("name", ["detectors", "dem", "phase space", "sampler"])
def test_later_calls_see_a_changed_table(name, q, switches, listed, monkeypatch):
    """The dict of pauli_probs changes in place, which leaves the store and its size as they are."""
    if name == "phase space" and q % 2 == 0 or name in ("dem", "sampler") and q == 6:
        pytest.skip("not for this q")
    if switches and name != "detectors":
        pytest.skip("EVENTS changes nothing in the call")
    monkeypatch.setattr(_streams, "EVENTS", switches)
    monkeypatch.setattr(_streams, "COMPOSITE", switches)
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
@pytest.mark.parametrize("q", [2, 3, 6])
def test_the_tableau_is_read_while_it_is_made(q, act, monkeypatch):
    """An outer read gives the tableau of the last shot, also where that one was run or read inside of it."""
    monkeypatch.setattr(_streams, "COMPOSITE", q == 6)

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


@pytest.mark.parametrize("q", [2, 3, 6])
def test_a_sampler_runs_while_the_results_are_read(q, monkeypatch):
    monkeypatch.setattr(_streams, "COMPOSITE", q == 6)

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
