"""
The noiseless reference of a circuit with loops: the same records as the circuit written out, at every prime
dimension, without running every round.
"""
import random

import numpy as np
import pytest

from sdim import Circuit, _backend
from sdim._folded_reference import _echelon, _Zero, folded_reference
from sdim.circuit import operations_of
from sdim.program import Program, _apply_pauli_powers
from sdim.stim_io import from_stim
from sdim.tableau import tableau_optimized
from sdim.tableau._draws import private_draws
from sdim.tableau.tableau_prime import ExtendedTableau

DIMENSIONS = (2, 3, 5, 7, 65537, 2147483629)


@pytest.fixture(autouse=True)
def loops_of_small_circuits(monkeypatch):
    """`*` keeps the loop of a circuit of a few calls too, and not a list."""
    monkeypatch.setattr("sdim.circuit._SMALL_CALLS", -1)


def written_out(circuit):
    """The outcomes and whether each was determined, one gate at a time on the exact tableau."""
    n, d = circuit.num_qudits, circuit.dimension
    plain = Circuit(n, d)
    plain.operations = list(circuit.copy().operations)
    values, determined = [], []
    with private_draws(_Zero):
        tableau = ExtendedTableau(n, d)
        program = Program(plain, tableau)
        for op in plain.operations:
            if op.gate_name in ("N1", "N2", "DETECTOR", "OBSERVABLE_INCLUDE"):
                continue
            result = program.apply_gate(op)
            if op.gate_name == "RESET":
                # The correction that Program.simulate makes after the measurement of a RESET.
                _apply_pauli_powers(tableau, op.qudit_index, -result.measurement_value % d, 0)
            if op.gate_name in ("M", "M_X"):
                values.append(result.measurement_value)
                determined.append(result.deterministic)
    return values, determined


def add_calls(rng, circuit, count):
    n, d = circuit.num_qudits, circuit.dimension
    for _ in range(count):
        a, b = rng.sample(range(n), 2)
        name = rng.choice(["H", "H_INV", "P", "P_INV", "X", "Z", "X_INV", "Z_INV", "CNOT", "CNOT_INV", "CZ",
                           "CZ_INV", "SWAP", "M", "M", "M_X", "RESET", "MUL", "N1"])
        if name in ("CNOT", "CNOT_INV", "CZ", "CZ_INV", "SWAP"):
            circuit.add_gate(name, a, b)
        elif name == "MUL":
            circuit.add_gate(name, a, a=rng.randrange(1, d))
        elif name == "N1":
            circuit.add_gate(name, a, prob=0.25)
        else:
            circuit.add_gate(name, a)


def random_loops(rng, n, d, depth, most):
    circuit = Circuit(n, d)
    add_calls(rng, circuit, rng.randint(0, 4))
    for _ in range(rng.randint(1, 2)):
        if depth:
            inner = random_loops(rng, n, d, depth - 1, most)
            # `+` of a new circuit keeps the loop, and so does `*` of a circuit that holds one.
            circuit = circuit + inner * rng.randint(1, most)
        add_calls(rng, circuit, rng.randint(0, 5))
    return circuit


needs_jit = pytest.mark.skipif(not tableau_optimized.JIT_ENABLED, reason="there is no rule without numba's JIT")


def test_without_the_jit_there_is_no_rule(monkeypatch):
    monkeypatch.setattr(tableau_optimized, "JIT_ENABLED", False)
    circuit = Circuit(2, 3)
    circuit.add_gate("M", 0)
    assert folded_reference(circuit) is None


def check(circuit, rng=None):
    folded = folded_reference(circuit)
    assert folded is not None
    values, determined = written_out(circuit)
    got = folded.read()
    assert got[0].tolist() == values
    assert got[1].tolist() == determined
    if rng is not None and values:
        for _ in range(5):
            start = rng.randint(0, len(values))
            stop = rng.randint(start, len(values))
            some = folded.read(start, stop)
            assert some[0].tolist() == values[start:stop]
            assert some[1].tolist() == determined[start:stop]
    return folded


@needs_jit
@pytest.mark.parametrize("d", DIMENSIONS)
@pytest.mark.parametrize("seed", range(25))
def test_random_loops(d, seed):
    rng = random.Random(1000 * seed + d % 997)
    depth = rng.randint(1, 3)
    check(random_loops(rng, rng.randint(2, 5), d, depth, (0, 150, 14, 6)[depth]), rng)


@needs_jit
@pytest.mark.parametrize("d", DIMENSIONS)
def test_a_phase_that_grows(d):
    """X on one qudit in each round: the outcomes are 0, 1, 2, ... mod q, which come back after q rounds only."""
    body = Circuit(2, d)
    body.add_gate("M", 0)
    body.add_gate("X", 0)
    body.add_gate("CNOT", 0, 1)
    body.add_gate("M", 1)
    circuit = body * 1_000_000
    folded = folded_reference(circuit)
    assert folded.rounds_run < 200
    rounds = np.arange(1_000_000, dtype=object)
    for start in (0, 7, 999_000):
        values, determined = folded.read(2 * start, 2 * start + 2000)
        j = rounds[start:start + 1000]
        assert values[::2].tolist() == (j % d).tolist()
        assert values[1::2].tolist() == ((j + 1) * (j + 2) // 2 % d).tolist()
        assert determined.all()


@needs_jit
def test_text_with_nested_loops():
    text = """
        H 0
        CX 0 1
        REPEAT 1000 {
            CX 0 2 1 2
            M 2
            R 2
            REPEAT 1000 {
                X 0
                M 0
            }
            H 1
        }
        M 0 1
    """
    circuit = from_stim(text, 2)
    folded = folded_reference(circuit)
    assert folded.num_records == 1000 * 1001 + 2
    assert folded.rounds_run < 200
    check(from_stim(text.replace("1000", "37"), 2), random.Random(1))


@needs_jit
def test_circuits_it_does_not_take():
    assert folded_reference(Circuit(2, 4) * 3) is None
    circuit = Circuit(2, 3)
    circuit.add_gate("M", 0)
    with pytest.raises(IndexError):
        folded_reference(circuit).read(0, 2)
    assert len(circuit.operations) == 1             # the list has been handed out now
    assert folded_reference(circuit) is None
    empty = folded_reference(Circuit(2, 3))
    assert empty.num_records == 0 and empty.read()[0].tolist() == []


@needs_jit
@pytest.mark.parametrize("d", DIMENSIONS)
def test_native_gives_the_same_form(d):
    native = _backend._native()
    if native is None:
        pytest.skip("needs the extension")
    for seed in range(20):
        rng = random.Random(seed)
        n = rng.choice([1, 2, 3, 7, 40, 65, 70]) if seed else 65
        circuit = Circuit(max(n, 2), d)
        add_calls(rng, circuit, 12 * n)
        tableau = ExtendedTableau(max(n, 2), d)
        program = Program(circuit, tableau)
        for op in operations_of(circuit):
            if op.gate_name != "N1":
                program.apply_gate(op)          # a RESET only measures here
        tableau.modulo()
        arrays = tableau.x_block, tableau.z_block, tableau.phase_vector, tableau.destab_x_block, tableau.destab_z_block
        numba, fast = [a.copy() for a in arrays], [a.copy() for a in arrays]
        _echelon(*numba, *tableau._fast_params())
        native.state_echelon(*fast, *tableau._fast_params())
        for one, two in zip(numba, fast):
            assert one.tobytes() == two.tobytes()
        # Each destabilizer still pairs with its stabilizer.
        x, z, _, dx, dz = [a.astype(object) for a in fast]
        assert ((x.T.dot(dz) - z.T.dot(dx)) % d == (arrays[0].astype(object).T.dot(arrays[4].astype(object))
                - arrays[1].astype(object).T.dot(arrays[3].astype(object))) % d).all()
