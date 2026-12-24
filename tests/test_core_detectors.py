"""sample_detectors for few shots from the object of a circuit gives what the forward frame sampler gives without it."""
import os
import pathlib
import random
import subprocess
import sys

import numpy as np
import pytest

from sdim import Circuit, Program, _backend, _circuit_core, _core_reference, _frame_forward, write_circuit
from sdim.stim_io import from_stim

sys.path.insert(0, str(pathlib.Path(__file__).parent))

from test_core_of_store import add_sums, held_of, named  # noqa: E402
from test_noisy_core_shot import PRIMES, random_circuit  # noqa: E402

pytestmark = pytest.mark.skipif(not _backend.native_available(), reason="needs the extension")


@pytest.fixture(autouse=True)
def short_texts_too(monkeypatch):
    """Files of any length are read into an object, as long ones are."""
    monkeypatch.setattr("sdim.circuit_io._SMALL_TEXT", 0)


def told(program, calls):
    """What calls of a program give and leave behind."""
    out = []
    for shots, options in calls:
        random.seed(shots)
        np.random.seed(shots)
        rows = program.sample_detectors(shots, **options)
        out.append([(x.dtype, x.shape, x.tolist()) for x in rows])
        out.append((random.random(), np.random.random(), program._tableau_size()))
    out.append(repr(program.measurement_results))
    tableau = program.stabilizer_tableau
    out.append({name: np.asarray(value).tolist() for name, value in vars(tableau).items() if isinstance(value, np.ndarray)})
    return out


def both(make, calls, monkeypatch):
    """The calls on make() with the object and without it, and how many came from the object."""
    used, few = [], _circuit_core.few_detectors

    def counted(*args):
        rows = few(*args)
        used.append(rows is not None)
        return rows
    results = []
    for way in counted, lambda *args: None:
        with monkeypatch.context() as patch:
            patch.setattr("sdim._streams.EVENTS", True)
            patch.setattr(_circuit_core, "few_detectors", way)
            patch.setattr(_frame_forward, "takes_few", lambda store: True)
            results.append(told(Program(make()), calls))
    assert results[0] == results[1]
    return sum(used)


CALLS = [(1, {}), (1, {"dtype": "auto"}), (3, {}), (1, {})]


@pytest.mark.parametrize("tables", [False, True])
@pytest.mark.parametrize("q", PRIMES)
def test_random_circuits(q, tables, monkeypatch):
    rng = random.Random(q)
    used = 0
    for k in range(12):
        circuit = random_circuit(rng, q, rng.choice([2, 5]), rng.choice([10, 80]), tables and q < 100)
        add_sums(circuit, rng, q, held_of(circuit).core.totals()[1], k % 3 == 0)
        if k % 3 == 0:
            circuit = circuit * 4
        used += both(lambda circuit=circuit: named(circuit), CALLS + ([(2, {"bit_packed": True})] if q == 2 else []), monkeypatch)
    assert used >= 12 or tables


@pytest.mark.parametrize("q", [2, 3])
def test_loops(q, monkeypatch):
    text = ("R 0 1\nH 0\nREPEAT 5 {\nCX 0 1\nREPEAT 3 {\nDEPOLARIZE2(0.2) 0 1\nMR 1\n}\nDETECTOR rec[-1] rec[-2]\n}\n"
            "M 0\nOBSERVABLE_INCLUDE(0) rec[-1]\n")
    assert both(lambda: from_stim(text, q), CALLS, monkeypatch)


def test_a_circuit_that_the_object_leaves(monkeypatch):
    for expr in "rec[-1] * rec[-1]", "1":
        c = Circuit(2, 3)
        c.add_gate("N1", 0, prob=0.5, noise_channel="d")
        c.add_gate("M", 0)
        c.add_gate("DETECTOR", expr=expr)
        assert both(lambda c=c: named(c), CALLS, monkeypatch) == 0


def test_the_circuit_of_the_reference_shot():
    c = Circuit(3, 5)
    for gate in "X", "Z_INV", "H", "P", "M", "M_X", "RESET":
        c.add_gate(gate, 1)
    c.add_gate("MUL", 2, a=3)
    c.add_gate("CZ", 0, 2)
    core, *_ = _circuit_core.held_core(c)
    assert _core_reference.PendingShot(core, 0).circuit().operations == c.operations


def test_a_change_after_the_call(monkeypatch):
    monkeypatch.setattr(_frame_forward, "takes_few", lambda store: True)
    monkeypatch.setattr("sdim._streams.EVENTS", True)
    c = Circuit(1, 3)
    c.add_gate("X", 0)
    c.add_gate("M", 0)
    c.add_gate("DETECTOR", expr="rec[-1]")
    p = Program(c)
    p.sample_detectors(1)
    assert type(p._pending_reference) is _core_reference.PendingShot
    c.add_gate("X", 0)
    c.add_gate("M", 0)
    assert len(p.measurement_results[0]) == 1 and p.measurement_results[0][0][0].measurement_value == 1
    c.add_gate("DETECTOR", expr="rec[-1]")
    assert p.sample_detectors(1)[0].shape == (1, 2)


def test_tables_that_change(monkeypatch):
    monkeypatch.setattr(_frame_forward, "takes_few", lambda store: True)
    monkeypatch.setattr("sdim._streams.EVENTS", True)
    c = Circuit(1, 3)
    c.add_gate("N1", 0, pauli_probs={(1, 0): 1.0})
    c.add_gate("M", 0)
    c.add_gate("DETECTOR", expr="rec[-1]")
    p = Program(c)
    assert p.sample_detectors(1)[0].tolist() == [[1]]
    _, objects, _ = _circuit_core.held_core(c)
    table = objects[0]["pauli_probs"]
    del table[1, 0]
    table[2, 0] = 1.0
    assert p.sample_detectors(1)[0].tolist() == [[2]]


def test_the_first_shot_imports_no_error_model(tmp_path):
    path = tmp_path / "c.chp"
    circuit = Circuit(1, 3)
    circuit.add_gate("N1", 0, prob=0.1, noise_channel="d")
    circuit.add_gate("M", 0)
    circuit.add_gate("DETECTOR", expr="rec[-1]")
    write_circuit(circuit, str(path))
    code = ("import sys; import sdim._streams; sdim._streams.EVENTS = True; from sdim import Program, read_circuit; "
            f"circuit = read_circuit({str(path)!r}); assert 'sdim._frame_forward' not in sys.modules; "
            "Program(circuit).sample_detectors(1); "
            "assert 'sdim._circuit_core' in sys.modules; assert 'sdim.dem' not in sys.modules")
    root = str(pathlib.Path(_backend.__file__).parents[1])
    env = {**os.environ, "PYTHONPATH": root}
    subprocess.run([sys.executable, "-c", code], check=True, env=env)
