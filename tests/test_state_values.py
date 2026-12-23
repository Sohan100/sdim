"""sdim._state_values against the simulator, full states and Stim, with gates between the values."""
import numpy as np
import pytest

from sdim import Circuit, Program, _backend, _clifford_tableau
from sdim._clifford_tableau import CliffordTableau
from sdim._expectation import expectation_phases, expectation_values
from sdim._pauli_string import PauliString
from sdim._state_values import StateValues
from tests.test_clifford_tableau import circuit_matrix, matrix, to_stim
from tests.test_expectation import BLOCKS, random_state
from tests.test_pauli_run import random_circuit

PRIMES = (2, 3, 5, 7, 31, 37, 127, 131, 32749, 32771, 65537, 2147483629)


@pytest.fixture(params=("auto", "numba"), autouse=True)
def backend(request, monkeypatch):
    monkeypatch.setattr(_clifford_tableau, "_BACKEND", request.param)


def random_paulis(rng, tableau, count):
    """Half of them products of stabilizers with a phase, the others anything."""
    q, n = tableau.dimension, tableau.num_qudits
    order = 4 if q == 2 else q
    powers = rng.integers(q, size=(count, n))
    moves = rng.integers(q, size=(count, n)) * (np.arange(count) % 2)[:, None]
    return tableau(PauliString(moves, powers, q)).times_phase(rng.integers(order, size=count))


@pytest.mark.parametrize("q,n", [(2, 1), (2, 3), (3, 1), (3, 2), (5, 2)])
def test_gates_between_values_on_full_states(q, n):
    rng = np.random.default_rng(10 * q + n)
    circuit, state = random_state(q, n, 6, rng)
    kept = StateValues(state)
    for _ in range(8):
        more = random_circuit(rng, n, q, 4)
        kept.do(more)
        circuit = circuit + more
        psi = circuit_matrix(circuit)[:, 0]
        paulis = random_paulis(rng, CliffordTableau.from_circuit(circuit), 12)
        assert np.allclose(kept.values(paulis), [psi.conj() @ matrix(p) @ psi for p in paulis], atol=1e-9)


@pytest.mark.parametrize("q", PRIMES)
@pytest.mark.parametrize("n", (1, 63, 64, 65, 130))
def test_the_kept_state_is_the_state_of_the_simulator(q, n):
    rng = np.random.default_rng(q + n)
    circuit = random_circuit(rng, n, q, 8 * n)
    more = random_circuit(rng, n, q, 5 * n)
    program = Program(circuit)
    program.simulate()
    kept = StateValues(program.stabilizer_tableau)
    kept.do(more)
    program = Program(circuit + more)
    program.simulate()
    state = program.stabilizer_tableau
    for name in BLOCKS:
        order = 4 if q == 2 and "phase" in name else q
        assert np.array_equal(getattr(kept.to_state(), name), getattr(state, name) % order), name
    tableau = CliffordTableau.from_state(state)
    paulis = random_paulis(rng, tableau, n // 4 + 6)
    back = tableau.inverse()(paulis)
    expected = np.where(back.x.any(axis=1), -1, back.phase)
    assert (expected >= 0).any()
    assert np.array_equal(kept.phases(paulis), expected)
    assert np.array_equal(StateValues(tableau).phases(paulis), expected)


@pytest.mark.parametrize("q", (2, 3))
def test_every_gate(q):
    rng = np.random.default_rng(q)
    names = ["I", "X", "X_INV", "Z", "Z_INV", "H", "H_INV", "P", "P_INV", "CNOT", "CNOT_INV", "CZ", "CZ_INV", "SWAP"]
    start = random_circuit(rng, 4, q, 60)
    for name in names + ["MUL"]:
        circuit = Circuit(4, q)
        circuit.add_gate(name, 2, *([1] if name[0] == "C" or name == "SWAP" else []), **({"a": q - 1} if name == "MUL" else {}))
        kept = StateValues(CliffordTableau.from_circuit(start))
        kept.do(circuit)
        assert CliffordTableau.from_state(kept.to_state()) == CliffordTableau.from_circuit(start + circuit), name


@pytest.mark.parametrize("q", (2, 3, 31, 37, 257, 65537))
def test_instruction_sets_agree(q, monkeypatch):
    module = _backend._native()
    if module is None:
        pytest.skip("sdim._native is not in use")
    rng = np.random.default_rng(q)
    start, more = (CliffordTableau.from_circuit(random_circuit(rng, 90, q, 600)), random_circuit(rng, 90, q, 300))
    paulis = random_paulis(rng, start.then(CliffordTableau.from_circuit(more)), 20)
    results = []
    for isa in ("scalar", "sse2", "avx2", "avx512", "neon"):
        if isa not in _supported(module):
            continue
        monkeypatch.setattr(_backend, "native_isa", lambda isa=isa: isa)
        kept = StateValues(start)
        kept.do(more)
        values = kept.phases(paulis)
        assert (values >= 0).any() and (values < 0).any()
        results.append((kept._rows.tobytes(), kept._phases.tobytes(), values.tolist()))
    assert results and all(r == results[0] for r in results)


def _supported(module):
    found = []
    blocks = [np.zeros((1, 1), dtype=np.int64), np.zeros((1, 1), dtype=np.int64), np.zeros(1, dtype=np.int64)] * 2
    for isa in ("scalar", "sse2", "avx2", "avx512", "neon"):
        try:
            module.state_pack_qubits(*blocks, np.zeros((4, 1), np.uint64), np.zeros((4, 1), np.uint64), isa)
        except ValueError:
            continue
        found.append(isa)
    assert "scalar" in found
    return found


@pytest.mark.parametrize("q", (2, 3, 65537))
def test_unreduced_blocks_of_other_types(q):
    rng = np.random.default_rng(q)
    _, state = random_state(q, 5, 60, rng)
    kept = StateValues(state)
    order = 4 if q == 2 else q
    for name in BLOCKS:
        block = getattr(state, name)
        block += (order if "phase" in name else q) * rng.integers(-3, 4, size=block.shape)
    for kind in (np.int64, object):
        for name in BLOCKS:
            setattr(state, name, getattr(state, name).astype(kind))
        other = StateValues(state)
        assert np.array_equal(other._rows, kept._rows) and np.array_equal(other._phases, kept._phases)


def test_the_values_of_stim_after_each_gate():
    stim = pytest.importorskip("stim")
    rng = np.random.default_rng(5)
    n = 70
    circuit = random_circuit(rng, n, 2, 900)
    kept, sim = StateValues(CliffordTableau.from_circuit(circuit)), stim.TableauSimulator()
    sim.set_state_from_stabilizers([to_stim(p) for p in CliffordTableau.from_circuit(circuit).zs])
    seen = set()
    for _ in range(40):
        a, b = rng.choice(n, 2, replace=False).tolist()
        gate = Circuit(n, 2)
        name = ("H", "P", "CNOT", "CZ")[rng.integers(4)]
        gate.add_gate(name, a, *([b] if name[0] == "C" else []))
        kept.do(gate)
        {"H": sim.h, "P": sim.s, "CNOT": sim.cnot, "CZ": sim.cz}[name](a, *([b] if name[0] == "C" else []))
        paulis = CliffordTableau.from_state(kept.to_state()).zs
        product = (paulis.row(int(rng.integers(n))) * paulis.row(int(rng.integers(n)))).times_phase(2 * int(rng.integers(2)))
        other = PauliString.weyl(*rng.integers(2, size=(2, n)), 2)
        for p in (product, other):
            value = int(kept.values(p))
            assert value == sim.peek_observable_expectation(to_stim(p))
            seen.add(value)
    assert seen == {-1, 0, 1}


@pytest.mark.parametrize("q", (2, 3))
def test_refusals_leave_the_state(q):
    rng = np.random.default_rng(q)
    kept = StateValues(CliffordTableau.from_circuit(random_circuit(rng, 3, q, 20)))
    before = kept._rows.copy(), kept._phases.copy()
    measured, wide, other = Circuit(3, q), Circuit(4, q), Circuit(3, 5)
    measured.add_gate("H", 0)
    measured.add_gate("M", 0)
    for circuit in (measured, wide, other):
        with pytest.raises(ValueError):
            kept.do(circuit)
    assert np.array_equal(before[0], kept._rows) and np.array_equal(before[1], kept._phases)
    for strings in (PauliString.identity(2, q), PauliString.identity(3, 5)):
        with pytest.raises(ValueError):
            kept.phases(strings)
    assert expectation_values(kept, PauliString.identity(3, q, (2, 0))).shape == (2, 0)
    small = Circuit(2, q)
    small.add_gate("CNOT", 1, 0)
    kept.do(small)
    kept.do(Circuit(3, q))


@pytest.mark.parametrize("q", (2, 3, 37))
def test_few_and_many_paulis_agree(q):
    rng = np.random.default_rng(q)
    n = 12
    tableau = CliffordTableau.from_circuit(random_circuit(rng, n, q, 150))
    paulis = random_paulis(rng, tableau, 10 * n)
    expected = StateValues(tableau).phases(paulis)
    for state in (tableau, tableau.to_state(), StateValues(tableau)):
        assert np.array_equal(expectation_phases(state, paulis), expected)
        for count in (1, n // 4, n // 4 + 1, n, n + 1, 8 * n, 8 * n + 1):
            part = PauliString(paulis.x[:count], paulis.z[:count], q, paulis.phase[:count])
            assert np.array_equal(expectation_phases(state, part), expected[:count])


@pytest.mark.parametrize("q", (2, 3, 65537))
def test_the_kept_state_and_its_tableau_do_not_follow_each_other(q):
    rng = np.random.default_rng(q)
    tableau = CliffordTableau.from_circuit(random_circuit(rng, 5, q, 60))
    paulis = random_paulis(rng, tableau, 40)
    gates = random_circuit(rng, 5, q, 60)
    for state in (tableau, tableau.to_state()):
        extended = not isinstance(state, CliffordTableau)
        before = StateValues(tableau).phases(paulis)
        kept = StateValues(state)
        if extended:
            for qudit in range(5):
                state.hadamard(qudit)
                state.phase(qudit)
            state.measure(0)
            assert np.array_equal(kept.phases(paulis), before)
            now = [getattr(state, name).copy() for name in BLOCKS]
            kept.do(gates)
            assert all(map(np.array_equal, now, (getattr(state, name) for name in BLOCKS)))
        else:
            kept.do(gates)
        assert not np.array_equal(kept.phases(paulis), before)
        assert np.array_equal(StateValues(tableau).phases(paulis), before)
