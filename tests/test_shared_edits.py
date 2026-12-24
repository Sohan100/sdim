"""
An instruction that is changed after its circuit was copied or joined counts in every circuit that shares it, in
every way sdim compiles a circuit.
"""
import os
import random
import tempfile

import numpy as np
import pytest

import sdim.circuit as module
from sdim import Circuit, Program, _backend, _circuit_core, _frame_forward, _streams, magic, read_circuit, write_circuit
from sdim._clifford_tableau import CliffordTableau
from sdim._diagrams import circuit_text
from sdim._feedback_rewrite import rewrite
from sdim._loop_text import to_stim_loops
from sdim._observables import has_parts
from sdim._pauli_run import _operations
from sdim._pauli_string import PauliString
from sdim._periods import find_periods
from sdim._symbol_run import SymbolRun, one_shot
from sdim.dem import DetectorErrorModel
from sdim.program import _sample_row
from sdim.stim_io import from_stim, to_stim


@pytest.fixture(autouse=True)
def short_texts_too(monkeypatch):
    """Files of any length are read into an object, as long ones are."""
    monkeypatch.setattr("sdim.circuit_io._SMALL_TEXT", 0)


NATIVE = _backend._native() is not None
NOISE, FLIP = 1, 2      # the places of the N1 and the X in _body


@pytest.fixture(autouse=True)
def joins_of_small_circuits(monkeypatch):
    """Circuits of a few calls share their arrays too."""
    monkeypatch.setattr(module, "_SMALL_CALLS", -1)


def _body(q, t_gate=False):
    circuit = Circuit(2, q)
    circuit.add_gate("T" if t_gate else "I", 1)
    circuit.add_gate("N1", 0, prob=0.1, noise_channel="f")
    circuit.add_gate("X", 0)
    circuit.add_gate("M", 0)
    circuit.add_gate("RESET", 0)
    circuit.add_gate("DETECTOR", expr="rec[-1]")
    return circuit


def _iadd(a):
    out = a.copy()
    out += a
    return out


# From a circuit: two circuits that share its instructions.
JOINS = {
    "copy": lambda a: (a, a.copy()),
    "copy of a product": lambda a: (lambda x: (x, x * 1))(a * 50),
    "add": lambda a: (a, a + a),
    "add other": lambda a: (a, _body(a.dimension) + a),
    "iadd": lambda a: (a, _iadd(a)),
    "mul": lambda a: (a, a * 3),
}


def _listed(circuit):
    """The same calls in a circuit that shares nothing."""
    plain = Circuit(circuit.num_qudits, circuit.dimension)
    for op in circuit.operations:
        targets = () if op.target_index is None else (op.target_index,)
        qudits = () if op.qudit_index is None else (op.qudit_index,)
        plain.add_gate(op.gate_name, *qudits, *targets, **(op.params or {}))
    return plain


def _seeded(call):
    random.seed(5)
    np.random.seed(5)
    found = call()
    return [np.asarray(x).tolist() for x in found] if type(found) is tuple else np.asarray(found).tolist()


def _model(circuit):
    model = magic.model(circuit)
    return ([np.asarray(getattr(model, name)).tolist() for name in ("probability", "f_target", "f_value", "noise_qudits")],
            [np.asarray(x).tolist() for x in model.compile_sampler(seed=7).sample(40)])


def _file(circuit):
    with tempfile.TemporaryDirectory() as folder:
        write_circuit(circuit, "c.chp", directory=folder)
        with open(os.path.join(folder, "c.chp")) as file:
            return file.read()


def _object(circuit):
    """Frames of the circuit object, for the extension."""
    held = _circuit_core.held_of(circuit) if NATIVE else None
    return held and [np.asarray(x).tolist() for x in _circuit_core.frame_shots(held.core, 30, 5, np.int64, held.objects)]


def _held(circuit):
    """Frames of the object that a store keeps, or of the list if it can't answer any more."""
    held = _circuit_core.held_core(circuit) if NATIVE else None
    if held is None:
        return _object(circuit)
    return [np.asarray(x).tolist() for x in _circuit_core.frame_shots(held[0], 30, 5, np.int64, held[1])]


PATHS = {
    "detectors": lambda c: _seeded(lambda: Program(c).sample_detectors(30)),
    "many detectors": lambda c: _seeded(lambda: Program(c).sample_detectors(700)),
    "measurements": lambda c: _seeded(lambda: Program(c).sample_measurements(30)),
    "one shot": lambda c: _seeded(lambda: Program(c).sample_measurements(1, method="tableau")),
    "tableau": lambda c: _seeded(lambda: Program(c).sample_measurements(3, method="tableau")),
    "phase space": lambda c: _seeded(lambda: Program(c).sample_measurements(30, method="phase_space")) if c.dimension > 2 else None,
    "error model": lambda c: str(DetectorErrorModel.from_circuit(c)),
    "magic": _model,
    "pauli run": lambda c: [x.tolist() for x in _operations(c)[1:4]],
    "text": lambda c: (str(c), to_stim(c) if c.dimension == 2 else None),
    "one detector shot": lambda c: _seeded(lambda: Program(c).sample_detectors(1)),
    "one record": lambda c: _seeded(lambda: Program(c).sample_measurements(1)),
    "diagram": lambda c: str(circuit_text(c)),
    "file": _file,
    "feedback": lambda c: str(rewrite(c).circuit),
    "observables": lambda c: has_parts(c),
    "object": lambda c: _object(c),
    "held object": lambda c: _held(c),
    "periods": lambda c: find_periods(c, 2, 1) and None,
}


def _bare(q, first="X", ends=()):
    """Without noise. The first gate decides the record of an M."""
    circuit = Circuit(2, q)
    for name in (first, *ends, *["H", "P"] * 7):
        circuit.add_gate(name, 0)
    return circuit


def _through(circuit):
    """What Pauli strings and a tableau become in a circuit."""
    q = circuit.dimension
    strings = [PauliString.weyl(x, z, q) for x, z in (([1, 0], [0, 0]), ([0, 0], [1, 0]), ([1, 1], [1, 1]))]
    tableau = CliffordTableau.from_circuit(circuit)
    return [str(s.after(circuit)) for s in strings], [str(s.before(circuit)) for s in strings], str(tableau)


# Noiseless shots. Each gets circuits of its own, since one that makes the instructions would hide the arrays from the next.
SHOTS = {
    "one shot": lambda c: one_shot(c, 1).tolist(),
    "symbols": lambda c: SymbolRun(c).sample(3, 1).tolist(),
    "records": lambda c: _seeded(lambda: Program(c).sample_measurements(5)),
    "record": lambda c: _seeded(lambda: Program(c).sample_measurements(1)),
    "tableau": lambda c: _seeded(lambda: Program(c).sample_measurements(1, method="tableau")),
    "simulate": lambda c: _seeded(lambda: [r.measurement_value for r in Program(c).simulate(1)]),
    # None from _sample_row leaves the shot to the Program, which gives the same row.
    "row": lambda c: _seeded(lambda: row if (row := _sample_row(c)) is not None else
                             Program(c).sample_measurements(1, method="tableau")),
    "loops": lambda c: to_stim_loops(c) if c.dimension == 2 else None,
}


@pytest.mark.parametrize("path", ("strings", *SHOTS))
@pytest.mark.parametrize("join", JOINS)
@pytest.mark.parametrize("q", (2, 3, 7))
def test_a_changed_gate_without_noise(q, join, path, monkeypatch):
    run, ends = (_through, ()) if path == "strings" else (SHOTS[path], ("M", "RESET"))
    # "add other" joins with a _body.
    monkeypatch.setitem(globals(), "_body", lambda q: _bare(q, "X", ends))
    names = _bare(q, "Z").operations[0]
    for compiled_before in (False, True):
        for first in (0, 1):
            pair = JOINS[join](_bare(q, "X", ends))
            before = run(pair[1 - first])
            if not compiled_before:
                pair = JOINS[join](_bare(q, "X", ends))
            op = pair[first].operations[0]
            op.gate_id, op.gate_name, op.name = names.gate_id, names.gate_name, names.name
            for circuit in (pair[1 - first], pair[first]):
                assert run(circuit) == run(_listed(circuit)), (compiled_before, first)
            assert run(pair[first]) != before or path == "loops" and q > 2


def _change(circuit, what, q):
    op = circuit.operations[NOISE if what == "prob" else FLIP]
    if what == "prob":
        op.params["prob"] = 0.4
    else:
        op.qudit_index = 1


@pytest.mark.parametrize("events", ("", "1"))
@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize("join", JOINS)
@pytest.mark.parametrize("q", (2, 3))
def test_a_change_counts_in_every_circuit(q, join, path, events, monkeypatch):
    if events:
        monkeypatch.setattr(_streams, "EVENTS", True)
    run = PATHS[path]
    for what in ("prob", "qudit"):
        for compiled_before in (False, True):
            for first in (0, 1):
                pair = JOINS[join](_body(q, t_gate=path == "magic"))
                if compiled_before:
                    for circuit in pair:
                        run(circuit)
                _change(pair[first], what, q)
                for circuit in (pair[1 - first], pair[first]):
                    got = run(circuit)
                    assert got == run(_listed(circuit)), (what, compiled_before, first)


@pytest.mark.parametrize("events", ("", "1"))
@pytest.mark.parametrize("q", (2, 3))
def test_a_kept_program_sees_the_change(q, events, monkeypatch):
    if events:
        monkeypatch.setattr(_streams, "EVENTS", True)
    for shots in (20, 700):
        x = _body(q) * 5
        y = x * 1
        program = Program(y)
        for _ in range(3):
            program.sample_detectors(shots)
        x.operations[NOISE].params["prob"] = 0.0
        x.operations[FLIP].qudit_index = 1
        assert not program.sample_detectors(shots)[0].any()


@pytest.mark.parametrize("events", ("", "1"))
@pytest.mark.parametrize("q", (2, 3))
def test_a_kept_program_sees_one_more_round(q, events, monkeypatch):
    """A round more changes a count in the arrays and no number of rows."""
    if events:
        monkeypatch.setattr(_streams, "EVENTS", True)
    one = Circuit(1, q)
    one.add_gate("M", 0)
    for shots in (20, 700):
        whole = Circuit(1, q)
        whole += one
        program = None
        for rounds in range(2, 7):
            whole += one
            program = program or Program(whole)
            assert program.sample_measurements(shots).shape == (shots, rounds)


@pytest.mark.parametrize("events", ("", "1"))
@pytest.mark.parametrize("noise", (False, True))
@pytest.mark.parametrize("q", (2, 3))
def test_a_kept_program_sees_a_repeated_circuit(q, noise, events, monkeypatch):
    """`*=` changes the count of a loop in place."""
    if events:
        monkeypatch.setattr(_streams, "EVENTS", True)
    one = Circuit(1, q)
    if noise:
        one.add_gate("N1", 0, prob=0.3, noise_channel="f")
    one.add_gate("M", 0)
    one.add_gate("DETECTOR", expr="rec[-1]")
    for shots in (1, 20, 700):
        for rounds in (1, 2, 5):
            whole = one * rounds
            program = Program(whole)
            for _ in range(3):
                assert program.sample_detectors(shots)[0].shape == (shots, rounds)
                whole *= 2
                rounds *= 2


@pytest.mark.parametrize("use_native", (False, True))
@pytest.mark.parametrize("q", (2, 3))
def test_a_forward_plan_sees_the_change(q, use_native):
    """`plan_of` by itself, since the callers in sdim have asked for the operations before it."""
    x = _body(q) * 5
    y = x * 1
    x.operations[NOISE].params["prob"] = 0.0
    x.operations[FLIP].qudit_index = 1
    found = _frame_forward.plan_of([y], 2, q, use_native=use_native)
    wanted = _frame_forward.plan_of([_listed(y)], 2, q, use_native=use_native)
    assert found.expected == wanted.expected


def test_the_magic_model_of_the_reviewer():
    b = Circuit(1, 3)
    b.add_gate("T", 0)
    b.add_gate("N1", 0, prob=0.1, noise_channel="d")
    b.add_gate("M", 0)
    x = b * 50
    y = x * 1
    before = magic.model(y).probability.sum()
    x.operations[1].params["prob"] = 0.3
    assert _model(y) == _model(_listed(y))
    assert magic.model(y).probability.sum() > 2 * before


def test_the_magic_arrays_of_a_shared_circuit():
    """By themselves, since `_native_model` looks at the circuit too."""
    x = _body(3, t_gate=True) * 5
    y = x * 1
    x.operations[NOISE].params["prob"] = 0.4
    gates = magic._store_arguments(y, 3, 2)[0]
    assert type(gates) is tuple and gates[0] is y.operations        # the list that has the change, not the arrays
    made, _, clash = magic._native_model(y, True, False)
    assert not clash and (made is not None) == NATIVE
    if NATIVE:
        with _backend._without_native():
            want = magic.model(_listed(y), merge=False)
            old = magic.model(_listed(_body(3, t_gate=True) * 5), merge=False)
        assert want.probability.tolist() != old.probability.tolist()
        names = [name for name, value in vars(want).items() if type(value) is np.ndarray]
        assert "probability" in names
        for name in names:
            assert np.array_equal(getattr(made, name), getattr(want, name)), name


def _state(circuit):
    return ([(op.gate_id, op.qudit_index, op.target_index, op.params) for op in circuit.operations], circuit.num_qudits,
            circuit.__dict__.get("_ancilla"))


def test_the_ancilla_of_circuits_that_could_share_their_arrays(monkeypatch):
    """The ancilla of a product measurement moves behind the qudits of the wider circuit in every join."""
    measured = "MPP X0*X1\nDETECTOR rec[-1]"
    for texts in ((measured, "H 3\nM 3"), ("H 3\nM 3", measured), (measured, "MPP Z0*Z1*Z3"), (measured, measured)):
        found = []
        for least in (-1, 10 ** 9):     # sharing, and the lists
            monkeypatch.setattr(module, "_SMALL_CALLS", least)
            a, b = (from_stim(text) for text in texts)
            joined = a + b
            grown = a.copy()
            grown += b
            repeated = b * 3
            repeated *= 2
            found.append([_state(c) for c in (joined, grown, repeated, joined * 2 + b)])
        assert found[0] == found[1]
        assert found[0][0] == found[0][1]
        assert found[0][0] == _state(from_stim("\n".join(texts)))


@pytest.mark.parametrize("used", (False, True))
@pytest.mark.parametrize("join", JOINS)
@pytest.mark.parametrize("q", (2, 3))
def test_a_circuit_from_a_file(q, join, used, monkeypatch, tmp_path):
    """Its detector shots run on the object of the store, which has read no gates before the change."""
    monkeypatch.setattr("sdim._streams.EVENTS", True)
    monkeypatch.setattr(_frame_forward, "takes_few", lambda store: True)
    write_circuit(_body(q), "c.chp", directory=str(tmp_path))
    for what in ("prob", "qudit"):
        for first in (0, 1):
            read = read_circuit(str(tmp_path / "c.chp"))
            assert read.__dict__["operations"].unread is not None or not NATIVE
            if used:
                PATHS["one detector shot"](read)
            pair = JOINS[join](read)
            if used:
                for circuit in pair:
                    PATHS["one detector shot"](circuit)
            _change(pair[first], what, q)
            for circuit in (pair[1 - first], pair[first]):
                plain = _listed(circuit)
                for name in ("one detector shot", "detectors", "held object"):
                    assert PATHS[name](circuit) == PATHS[name](plain), (what, first, name)
