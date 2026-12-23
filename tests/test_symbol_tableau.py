"""sdim._symbol_tableau against runs of the tableau simulator with given outcomes, full states and Stim."""
import random

import numpy as np
import pytest

from sdim import Circuit, Program, _backend
from sdim._clifford_tableau import CliffordTableau
from sdim._pauli_string import PauliString
from sdim._symbol_run import SymbolRun
from sdim._symbol_run import circuit_arrays
from sdim._symbol_tableau import SymbolTableau, is_proper
from sdim._symbol_tableau import _without_feedback as without_feedback
from sdim.tableau._draws import private_draws
from tests.test_symbol_run import random_circuit

BACKENDS = ("numba",) if _backend._native() is None else ("numba", "native")


class Given(random.Random):
    """Gives these outcomes to the tableau simulator, one after the other."""

    def __init__(self, values):
        super().__init__(0)
        self.left = [int(v) for v in values]

    def choice(self, seq):
        return self.left.pop(0)


def state_after(circuit, values):
    """The tableau after a shot with these random outcomes."""
    rng = Given(values)
    program = Program(circuit)
    with private_draws(rng):
        program.simulate()
        state = program.stabilizer_tableau
        state.x_block
    assert not rng.left
    return CliffordTableau.from_state(state)


def same_state(one, other):
    """Whether the stabilizers of one state all have the value 1 in the other, and the other way round."""
    from sdim._expectation import expectation_phases

    return not expectation_phases(one.to_state(), other.zs).any() and not expectation_phases(other.to_state(), one.zs).any()


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("q", (2, 3, 5, 7, 65537, 2147483629))
def test_every_branch_is_the_state_of_the_simulator(q, backend):
    rng = np.random.default_rng(q)
    seen = 0
    for _ in range(12):
        n = int(rng.integers(1, 6))
        circuit = without_feedback(random_circuit(q, n, int(rng.integers(5, 60)), rng))
        made = SymbolTableau(circuit, backend=backend)
        assert made.num_symbols == SymbolRun(circuit).num_symbols
        assert is_proper(made.tableau.xs, made.tableau.zs)
        seen += len(made.symbol)
        for values in (np.zeros(made.num_symbols, dtype=np.int64), *rng.integers(q, size=(3, made.num_symbols))):
            branch, theirs = made.with_outcomes(values), state_after(circuit, values)
            assert is_proper(branch.xs, branch.zs)
            assert np.array_equal(branch.zs.x, theirs.zs.x) and np.array_equal(branch.zs.z, theirs.zs.z)
            # The stabilizers with their signs are those of the simulator, row by row.
            assert branch.zs == theirs.zs
            assert same_state(branch, theirs)
            for k in range(n):
                for part, rows in (("X", branch.xs), ("Z", branch.zs)):
                    assert made.row_with_outcomes(part, k, values) == rows.row(k)
    assert seen


def with_corrections(circuit, values):
    """The circuit with each FEEDBACK as the Pauli gates that these random outcomes give."""
    q, run = circuit.dimension, SymbolRun(circuit, resets=False)
    whole = SymbolRun(circuit)
    # Symbols count the random outcomes of RESET too, so the records come from the run that has them.
    records = [(int(whole.constant[r]) + sum(int(whole.coef[k]) * int(values[whole.symbol[k]])
                                             for k in range(whole.start[r], whole.start[r + 1]))) % q
               for r in range(whole.num_records)]
    order = [op.gate_name for op in circuit.operations if op.gate_name in ("M", "M_X", "RESET")]
    records = [record for record, name in zip(records, order) if name != "RESET"]
    assert len(records) == run.num_records
    _, gates, _, targets, first, second = circuit_arrays(circuit)
    made = Circuit(circuit.num_qudits, q)
    for i, op in enumerate(circuit.operations):
        if op.gate_name != "FEEDBACK":
            made.add_gate(op.gate_name, op.qudit_index, op.target_index, **(op.params or {}))
            continue
        for name, power in (("X", first[i]), ("Z", second[i])):
            for _ in range(int(power) * records[targets[i]] % q):
                made.add_gate(name, op.qudit_index)
    return made


@pytest.mark.parametrize("q", (2, 3, 5))
def test_feedback_moves_the_signs(q):
    rng = np.random.default_rng(q)
    seen = 0
    for _ in range(40):
        circuit = random_circuit(q, 4, 50, rng)
        if all(op.gate_name != "FEEDBACK" for op in circuit.operations):
            continue
        made, plain = SymbolTableau(circuit), SymbolTableau(without_feedback(circuit))
        for values in rng.integers(q, size=(3, made.num_symbols)):
            branch = made.with_outcomes(values)
            assert branch.zs == state_after(with_corrections(circuit, values), values).zs
            seen += branch.zs != plain.with_outcomes(values).zs
    assert seen


@pytest.mark.parametrize("q", (2, 3, 5))
def test_adjoint_rows_are_the_inverse_of_every_branch(q):
    rng = np.random.default_rng(q)
    unit = 2 if q == 2 else 1
    seen = 0
    for _ in range(15):
        n = int(rng.integers(1, 6))
        circuit = without_feedback(random_circuit(q, n, 50, rng))
        made = SymbolTableau(circuit)
        values = rng.integers(q, size=made.num_symbols)
        inverse = made.with_outcomes(values).inverse()
        for k in range(n):
            for part, rows in (("X", inverse.xs), ("Z", inverse.zs)):
                symbols = made.adjoint_symbols(part, k)
                seen += len(symbols)
                power = sum(c * int(values[f]) for f, c in symbols.items())
                assert made.adjoint_row(part, k).times_phase(unit * power) == rows.row(k)
    assert seen


@pytest.mark.parametrize("q", (2, 3, 5))
def test_a_circuit_without_measurements_gives_its_own_tableau(q):
    rng = np.random.default_rng(q)
    for _ in range(10):
        circuit = Circuit(4, q)
        for op in random_circuit(q, 4, 60, rng).operations:
            if op.gate_name not in ("M", "M_X", "RESET", "FEEDBACK"):
                circuit.add_gate(op.gate_name, op.qudit_index, op.target_index, **(op.params or {}))
        made = SymbolTableau(circuit)
        assert made.num_symbols == 0 and not len(made.symbol)
        assert made.tableau == CliffordTableau.from_circuit(circuit)


def test_the_signs_of_stim():
    stim = pytest.importorskip("stim")
    from tests.test_clifford_tableau import to_stim

    rng = np.random.default_rng(5)
    names = {"H": "H", "CNOT": "CX", "P": "S", "M": "M", "M_X": "MX", "RESET": "R", "X": "X", "Z": "Z", "CZ": "CZ"}
    for _ in range(20):
        n = 5
        circuit, text = Circuit(n, 2), []
        for _ in range(60):
            name = list(names)[rng.integers(len(names))]
            a, b = rng.choice(n, 2, replace=False).tolist()
            targets = (a, b) if name in ("CNOT", "CZ") else (a,)
            circuit.add_gate(name, *targets)
            text.append(f"{names[name]} {' '.join(map(str, targets))}")
        simulator = stim.TableauSimulator()
        records = []
        made = SymbolTableau(circuit)
        run = SymbolRun(circuit)
        # A RESET is a measurement and a correction here, so that Stim gives its outcome too.
        for line in text:
            if line.startswith("R "):
                a = int(line[2:])
                records.append(simulator.measure(a))
                if records[-1]:
                    simulator.x(a)
            else:
                before = len(simulator.current_measurement_record())
                simulator.do(stim.Circuit(line))
                records += simulator.current_measurement_record()[before:]
        values = np.array(records, dtype=np.int64)[np.flatnonzero(run.random >= 0)]
        for row in made.with_outcomes(values).zs:
            assert simulator.peek_observable_expectation(to_stim(row)) == 1


def test_symbols_of_a_small_circuit():
    # A Bell pair with one qudit measured: Z_0 and Z_1 have the outcome.
    for q in (2, 3):
        circuit = Circuit(2, q)
        circuit.add_gate("H", 0)
        circuit.add_gate("CNOT", 0, 1)
        circuit.add_gate("M", 0)
        made = SymbolTableau(circuit)
        for value in range(q):
            state = made.with_outcomes([value]).to_state()
            for a in (0, 1):
                from sdim._expectation import expectation_phases
                phase = int(expectation_phases(state, PauliString.from_factors({a: (0, 1)}, q, 2)))
                assert phase == value * (2 if q == 2 else 1)
        assert all(made.row_symbols("X", k) == {} for k in range(2))
        assert any(made.row_symbols("Z", k) for k in range(2))
        if q == 2:
            assert [made.symbol_mask("Z", k) for k in range(2)] == [len(made.row_symbols("Z", k)) for k in range(2)]
        else:
            with pytest.raises(ValueError):
                made.symbol_mask("Z", 0)
    for bad in ([], [0, 1], [0.5]):
        with pytest.raises(ValueError):
            made.with_outcomes(bad)
    with pytest.raises(ValueError):
        made.row("Y", 0)
    with pytest.raises(IndexError):
        made.row("X", 2)
    noisy = Circuit(1, 2)
    noisy.add_gate("N1", 0, prob=0.1)
    with pytest.raises(ValueError):
        SymbolTableau(noisy)


@pytest.mark.parametrize("q", (2, 3))
def test_is_proper(q):
    rng = np.random.default_rng(q)
    for _ in range(10):
        made = CliffordTableau.random(4, q, rng=rng)
        assert is_proper(made.xs, made.zs)
        assert not is_proper(made.zs, made.zs)
        assert is_proper(made.zs, made.xs) == (q == 2)
        assert is_proper(made.xs.times_phase(1), made.zs) == (q > 2)


def test_the_generators_of_the_caller_stay():
    circuit = Circuit(2, 2)
    circuit.add_gate("H", [0, 1])
    circuit.add_gate("M", [0, 1])
    random.seed(4)
    np.random.seed(4)
    before = random.getstate(), np.random.get_state()[1].tolist()
    SymbolTableau(circuit)
    assert (random.getstate(), np.random.get_state()[1].tolist()) == before
