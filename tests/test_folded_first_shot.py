"""
The reference shot of a program whose circuit holds loops: the same outcomes, draws, results and tableau as
the run of every round, whether or not the rounds draw outcomes.
"""
import copy
import pickle
import random

import numpy as np
import pytest

from sdim import Circuit, Program
from sdim import _backend, _folded_reference
from sdim import circuit as circuit_module
from sdim.tableau import tableau_runner

DIMENSIONS = [2, 3, 5, 7, 65537, 2147483629]
NATIVE = _backend._native() is not None and hasattr(_backend._native(), "store_sums")
pytestmark = pytest.mark.skipif(not NATIVE, reason="needs the native extension")


@pytest.fixture(autouse=True)
def _every_loop(monkeypatch):
    """Loops of any size are kept, and the folded shot is tried for all of them."""
    monkeypatch.setattr(circuit_module, "_SMALL_CALLS", -1)
    monkeypatch.setattr(_folded_reference, "_MIN_OPERATIONS", 0)
    monkeypatch.setattr(_folded_reference, "_MIN_OPERATIONS_ODD", 0)
    monkeypatch.setattr(_folded_reference, "_FOLD", 1)
    monkeypatch.setattr(tableau_runner, "_MIN_WORK", 0)
    monkeypatch.setattr(tableau_runner, "_MIN_PER_SHOT", 0)


@pytest.fixture
def folded(monkeypatch):
    """Which reference shots were folded."""
    used = []
    run = Program._folded_shot

    def spy(*args):
        shot = run(*args)
        used.append(shot is not None)
        return shot
    monkeypatch.setattr(Program, "_folded_shot", staticmethod(spy))
    return used


def _code(d: int, rounds: int, reset: bool = True) -> Circuit:
    """Rounds that measure XX and ZZ on two qudits: random outcomes in the first one alone."""
    start, body = Circuit(4, d), Circuit(4, d)
    start.add_gate("H", 0)
    start.add_gate("N1", 0, prob=0.1, noise_channel="d")
    start.add_gate("M", [2, 3])
    body.add_gate("CNOT", 0, 2)
    body.add_gate("CNOT_INV", 1, 2)
    body.add_gate("H", 3)
    body.add_gate("CNOT", 3, 0)
    body.add_gate("CNOT", 3, 1)
    body.add_gate("H_INV", 3)
    body.add_gate("N1", [0, 1], prob=0.05, noise_channel="d")
    body.add_gate("M", [2, 3])
    if reset:
        body.add_gate("RESET", [2, 3])
        body.add_gate("DETECTOR", expr=f"rec[-1] + {d - 1}*rec[-3]")
    end = Circuit(4, d)
    end.add_gate("M", [0, 1])
    end.add_gate("LOGICAL_OBSERVABLE", expr="rec[-1] + rec[-2]")
    return start + body * rounds + end


def _random_circuit(rng, d: int) -> Circuit:
    def some(length):
        c = Circuit(3, d)
        for _ in range(length):
            name = rng.choice(["H", "P", "CNOT", "CZ", "X", "Z", "M", "RESET", "M_X", "N1"])
            qudits = rng.sample(range(3), 2)
            if name in ("CNOT", "CZ"):
                c.add_gate(name, *qudits)
            elif name == "N1":
                c.add_gate(name, qudits[0], prob=0.1, noise_channel="d")
            else:
                c.add_gate(name, qudits[0])
        return c
    whole = some(3) + (some(3) + some(rng.randint(1, 3)) * rng.randint(4, 6)) * rng.randint(4, 20) + some(2)
    whole.add_gate("M", [0, 1, 2])
    whole.add_gate("DETECTOR", expr="rec[-1] + rec[-2]")
    return whole


def _written_out(circuit) -> Circuit:
    out = Circuit(circuit.num_qudits, circuit.dimension)
    out.operations = list(copy.deepcopy(circuit).operations)
    return out


def _everything(circuit, calls: int, seed: int, tableau: bool = True) -> list:
    """What two seeded sampling calls and the program after them hold."""
    random.seed(seed)
    np.random.seed(seed)
    program = Program(circuit)
    out = []
    for call in range(calls):
        out += list(program.sample_detectors(5)) if call % 2 == 0 else [program.sample_measurements(5)]
        out.append(random.getstate())
        if tableau:
            t = program.stabilizer_tableau
            out += [t.x_block, t.z_block, t.phase_vector, t.destab_x_block, t.destab_z_block, t.destab_phase_vector]
            out.append(list(vars(t)))
        out.append([[[(r.qudit_index, r.deterministic, r.measurement_value) for r in shots] for shots in rounds]
                    for rounds in program.measurement_results])
    return out


def _assert_same(first, second):
    for a, b in zip(first, second, strict=True):
        if isinstance(a, np.ndarray):
            assert a.dtype == b.dtype
            np.testing.assert_array_equal(a, b)
        else:
            assert a == b


@pytest.mark.parametrize("dimension", DIMENSIONS)
@pytest.mark.parametrize("reset", [False, True])
@pytest.mark.parametrize("rounds", [4, 5, 37])
def test_rounds_without_draws(dimension, reset, rounds, folded):
    for calls in (1, 3):
        # Made anew: once the list of a circuit was read, those that share its instructions are read as lists.
        circuit = _code(dimension, rounds, reset)
        found = _everything(circuit, calls, rounds)
        assert folded and all(folded)
        _assert_same(found, _everything(_written_out(circuit), calls, rounds))
        folded.clear()


@pytest.mark.parametrize("dimension", DIMENSIONS)
def test_random_circuits(dimension, folded):
    for seed in range(60):
        circuit = _random_circuit(random.Random(seed), dimension)
        _assert_same(_everything(circuit, 2, seed), _everything(_written_out(circuit), 2, seed))
    assert True in folded and False in folded


@pytest.mark.parametrize("dimension", DIMENSIONS)
def test_the_tableau_is_run_when_it_is_read(dimension, folded, monkeypatch):
    circuit = _code(dimension, 30)
    reads = []
    store = _folded_reference._LateShot.store
    monkeypatch.setattr(_folded_reference._LateShot, "store", lambda self, *a: (reads.append(1), store(self, *a))[1])
    random.seed(1)
    program = Program(circuit)
    program.sample_detectors(3)
    assert folded == [True] and not reads
    # Not the circuit as it is by then, and no draw from the generator.
    state = random.getstate()
    circuit.add_gate("H", 0)
    copied = pickle.loads(pickle.dumps(program))
    assert reads == [1] and random.getstate() == state
    circuit = _written_out(_code(dimension, 30))
    random.seed(1)
    again = Program(circuit)
    again.sample_detectors(3)
    for made in (program, copied):
        for name in ("x_block", "z_block", "phase_vector", "destab_x_block", "destab_z_block", "destab_phase_vector"):
            np.testing.assert_array_equal(getattr(made.stabilizer_tableau, name),
                                          getattr(again.stabilizer_tableau, name))


def test_a_qudit_counted_from_the_end(folded):
    circuit = _code(3, 12)
    circuit.add_gate("M", -1)
    _assert_same(_everything(circuit, 1, 2), _everything(_written_out(circuit), 1, 2))
    assert not any(folded)


def test_a_short_circuit_is_run_as_before(folded, monkeypatch):
    monkeypatch.setattr(_folded_reference, "_MIN_OPERATIONS_ODD", 10_000)
    Program(_code(3, 12)).sample_detectors(1)
    assert folded == [False]
