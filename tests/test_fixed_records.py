"""
sdim._fixed_records against a linear solve over sampled records, against the detectors that generators write, and
at q = 2 against Stim's missing_detectors.
"""
import random
import sys
from pathlib import Path

import numpy as np
import pytest

from sdim import Circuit, Program
from sdim._fixed_records import FixedRecords, declared_detectors, missing_detectors
from sdim._symbol_run import SymbolRun, circuit_arrays

sys.path[:0] = [str(Path(__file__).parents[1] / "benchmarks" / "compare"),
                str(Path(__file__).parents[1] / "benchmarks" / "compare" / "adapters")]
import circuits  # noqa: E402
import sdim_adapter  # noqa: E402

PRIMES = (2, 3, 5, 7)


def rank(rows, q):
    m, found = np.array(rows, dtype=np.int64) % q, 0
    for c in range(m.shape[1]):
        p = np.flatnonzero(m[found:, c])
        if not len(p):
            continue
        m[[found, found + p[0]]] = m[[found + p[0], found]]
        m[found] = m[found] * pow(int(m[found, c]), -1, q) % q
        others = np.arange(len(m)) != found
        m[others] = (m[others] - np.outer(m[others, c], m[found])) % q
        found += 1
        if found == len(m):
            break
    return found


def dense(terms, size):
    row = np.zeros(size, dtype=np.int64)
    for r, c in terms.items():
        row[r] = c
    return row


def shots_of(circuit, count, seed):
    """Records of M and M_X from sdim's simulator, which does not take FEEDBACK, or then from the forms."""
    if any(op.name == "FEEDBACK" for op in circuit.operations):
        return SymbolRun(circuit, resets=False).sample(count, seed).astype(np.int64)
    random.seed(seed)
    np.random.seed(seed)
    values = Program(circuit).sample_measurements(count, method="tableau")
    names = [op.name for op in circuit.operations if op.name in ("M", "M_X", "RESET")]
    return values[:, [name != "RESET" for name in names]]


def check_basis(circuit, seed=0):
    """The relations hold in all shots, there are as many as a linear solve finds, and all are as short as can be."""
    q, fixed = circuit.dimension, FixedRecords(circuit)
    size = fixed.num_records
    if size == 0:
        assert len(fixed) == 0
        return fixed
    rows = np.array([dense(fixed.terms(k), size) for k in range(len(fixed))], dtype=np.int64).reshape(-1, size)
    values = shots_of(circuit, size + 25, seed)
    assert ((values @ rows.T) % q == fixed.constant).all()
    # The differences of shots span all that can happen, but for a chance of 2^-25.
    free = rank(values[1:] - values[0], q)
    assert len(fixed) == size - free
    ends = [max(fixed.terms(k)) for k in range(len(fixed))]
    assert len(set(ends)) == len(ends) and len(set(fixed._begins.tolist())) == len(ends)
    assert all(fixed.terms(k)[end] == 1 for k, end in enumerate(ends))
    return fixed


def random_rounds(rng, n, q, rounds):
    """Random commuting checks, each measured with an ancilla that is reset or not, and sometimes twice."""
    from sdim._clifford_tableau import CliffordTableau
    checks = CliffordTableau.random(n, q, rng=rng).zs
    circuit = Circuit(n + 1, q)
    for _ in range(rounds):
        for k in range(n):
            if rng.random() < 0.3:
                continue
            check = checks.row(k)
            if rng.random() < 0.7:
                circuit.add_gate("RESET", n)
            circuit.add_gate("H", n)
            for a in check.pauli_indices():
                for name, power in (("CNOT", int(check.x[a])), ("CZ", int(check.z[a]))):
                    for _ in range(power):
                        circuit.add_gate(name, n, a)
            circuit.add_gate("H_INV" if q > 2 else "H", n)
            for _ in range(1 + (rng.random() < 0.2)):
                circuit.add_gate("M", n)
    return circuit


def random_circuit(rng, n, q, size):
    circuit, records = Circuit(n, q), 0
    for _ in range(size):
        name = str(rng.choice(["H", "P", "X", "MUL", "CNOT", "CZ", "SWAP", "M", "M_X", "RESET", "FEEDBACK"],
                              p=[.15, .1, .05, .03, .2, .1, .02, .15, .1, .05, .05]))
        a, b = rng.integers(n, size=2).tolist()
        if name in ("CNOT", "CZ", "SWAP"):
            if a != b:
                circuit.add_gate(name, a, b)
        elif name == "FEEDBACK":
            if records:
                circuit.add_gate(name, a, rec=int(rng.integers(-records, records)), pauli=str(rng.choice(["X", "Z"])))
        elif name == "MUL":
            circuit.add_gate(name, a, a=int(rng.integers(1, q)))
        else:
            circuit.add_gate(name, a)
            records += name in ("M", "M_X")
    return circuit


# A [[7, 1, 3]] color code.  The signs alternate around each face, so that the X and Z checks commute at every q.
FACES = (((0, 1), (1, -1), (2, 1), (3, -1)), ((1, -1), (2, 1), (4, 1), (5, -1)), ((2, 1), (3, -1), (5, -1), (6, 1)))


def color_code(q, rounds):
    """A memory in |0...0> with its detectors, one ancilla for each check."""
    circuit, n, record, last = Circuit(13, q), 7, {}, 0
    for t in range(rounds):
        for kind in ("Z", "X"):
            for f, face in enumerate(FACES):
                a = n + f + 3 * (kind == "X")
                circuit.add_gate("RESET", a)
                if kind == "X":
                    circuit.add_gate("H", a)
                for qudit, sign in face:
                    # The X checks have no signs, the Z checks have them.
                    if kind == "X":
                        circuit.add_gate("CNOT", a, qudit)
                    else:
                        circuit.add_gate("CNOT" if sign > 0 or q == 2 else "CNOT_INV", qudit, a)
                if kind == "X":
                    circuit.add_gate("H_INV" if q > 2 else "H", a)
                circuit.add_gate("M", a)
                if (kind, f, t - 1) in record:
                    circuit.add_gate("DETECTOR", expr=f"rec[{last}] - rec[{record[kind, f, t - 1]}]")
                elif kind == "Z":
                    circuit.add_gate("DETECTOR", expr=f"rec[{last}]")
                record[kind, f, t] = last
                last += 1
    data = last
    for a in range(n):
        circuit.add_gate("M", a)
    for f, face in enumerate(FACES):
        terms = " ".join(f"{'+' if sign > 0 else '-'} rec[{data + a}]" for a, sign in face)
        circuit.add_gate("DETECTOR", expr=f"0 {terms} - rec[{record['Z', f, rounds - 1]}]")
    return circuit


def code_circuits(q):
    for family, L, options in (("repetition", 3, {}), ("repetition", 5, {"fresh_ancillas": True}), ("surface", 3, {}),
                               ("surface", 2, {"rotated": False}), ("surface", 3, {"fresh_ancillas": True})):
        yield sdim_adapter.to_sdim(circuits.build(circuits.Spec(family, L, q, noise="none", **options)))
    yield color_code(q, 3)


@pytest.mark.parametrize("q", PRIMES)
def test_a_basis_on_codes(q):
    for circuit in code_circuits(q):
        fixed = check_basis(circuit)
        ours = {tuple(sorted(fixed.terms(k).items())) for k in range(len(fixed))}
        for name, terms in declared_detectors(circuit):
            if name.startswith("Detector"):
                unit = pow(terms[max(terms)], -1, q)
                assert tuple(sorted((r, c * unit % q) for r, c in terms.items())) in ours
        # Only the observable, if at all, is not declared.
        assert len(missing_detectors(circuit).operations) == len(fixed) - len(declared_detectors(circuit)) <= 1


@pytest.mark.parametrize("q", PRIMES)
def test_a_basis_on_random_circuits(q):
    rng = np.random.default_rng(q)
    for k in range(25):
        n = int(rng.integers(1, 6))
        check_basis(random_circuit(rng, n, q, int(rng.integers(0, 60))), k)
    for k in range(6):
        check_basis(random_rounds(rng, int(rng.integers(2, 5)), q, 4), k)


def test_large_primes():
    for q in (65537, 2147483629):
        rng = np.random.default_rng(q)
        for _ in range(20):
            circuit = random_circuit(rng, 4, q, 60)
            fixed, other = FixedRecords(circuit), FixedRecords(circuit, backend="numba")
            values = shots_of(circuit, 3, 0)
            for k in range(len(fixed)):
                assert all(sum(c * int(row[r]) for r, c in fixed.terms(k).items()) % q == fixed.constant[k]
                           for row in values)
                assert fixed.terms(k) == other.terms(k)


def test_the_time_of_a_relation():
    # Z of qubit 0 is fixed in each round, and only the first relation needs the input.
    circuit = Circuit(2, 2)
    for _ in range(3):
        circuit.add_gate("RESET", 1)
        circuit.add_gate("CNOT", 0, 1)
        circuit.add_gate("M", 1)
    fixed = FixedRecords(circuit)
    assert [fixed.terms(k) for k in range(3)] == [{0: 1}, {0: 1, 1: 1}, {1: 1, 2: 1}]
    assert fixed.from_input.tolist() == [True, False, False] and fixed.expression(1) == "rec[1] + rec[0]"
    # A reset of an entangled qudit must not make the other one look fixed.
    circuit = Circuit(2, 3)
    circuit.add_gate("H", 0)
    circuit.add_gate("CNOT", 0, 1)
    circuit.add_gate("RESET", 1)
    circuit.add_gate("M", 0)
    circuit.add_gate("M", 0)
    circuit.add_gate("M_X", 0)
    fixed = FixedRecords(circuit)
    assert len(fixed) == 1 and fixed.expression(0) == "rec[1] - rec[0]"


@pytest.mark.parametrize("q", PRIMES)
def test_missing_detectors_complete_the_declared_ones(q):
    rng = np.random.default_rng(q)
    for circuit in (*code_circuits(q), *(random_rounds(rng, 3, q, 3) for _ in range(4))):
        fixed = FixedRecords(circuit)
        kept = Circuit(circuit.num_qudits, q)
        for op in circuit.operations:
            if op.name in ("DETECTOR", "LOGICAL_OBSERVABLE"):
                if rng.random() < 0.6:
                    kept.add_gate(op.name, **op.params)
            elif op.target_index is None:
                kept.add_gate(op.name, op.qudit_index, **(op.params or {}))
            else:
                kept.add_gate(op.name, op.qudit_index, op.target_index)
        for unknown in (False, True):
            missing = missing_detectors(kept, unknown_input=unknown)
            whole = kept + missing
            size = fixed.num_records
            rows = [dense(terms, size) for _, terms in declared_detectors(whole)]
            wanted = [dense(fixed.terms(k), size) for k in range(len(fixed)) if not (unknown and fixed.from_input[k])]
            count = rank(rows, q) if rows else 0
            assert count == (rank(rows + wanted, q) if rows + wanted else 0)
            before = [dense(terms, size) for _, terms in declared_detectors(kept)]
            assert count == (rank(before, q) if before else 0) + len(missing.operations)
            assert not missing_detectors(whole, unknown_input=unknown).operations


def test_the_same_space_as_stim():
    stim = pytest.importorskip("stim")
    rng = np.random.default_rng(3)
    text = {"H": "H", "P": "S", "X": "X", "CNOT": "CX", "CZ": "CZ", "SWAP": "SWAP", "M": "M", "M_X": "MX", "RESET": "R",
            "MUL": "I"}
    sizes = set()
    for _ in range(60):
        circuit, theirs = random_circuit(rng, 4, 2, 50), stim.Circuit()
        records = 0
        for op in circuit.operations:
            if op.name == "FEEDBACK":
                k = op.params["rec"]
                theirs.append("C" + op.params["pauli"], [stim.target_rec(k if k < 0 else k - records), op.qudit_index])
                continue
            theirs.append(text[op.name], [op.qudit_index] + ([] if op.target_index is None else [op.target_index]))
            records += op.name in ("M", "M_X")
        for unknown in (False, True):
            ours = [dense(t, records) for _, t in declared_detectors(
                circuit + missing_detectors(circuit, unknown_input=unknown))]
            stims = [dense({records + t.value: 1 for t in line.targets_copy()}, records)
                     for line in theirs.missing_detectors(unknown_input=unknown)]
            assert len(ours) == len(stims)
            assert not ours or rank(ours, 2) == rank(ours + stims, 2) == len(ours)
            sizes.add(len(ours))
    assert len(sizes) > 5


def test_refusals_and_noise():
    circuit = Circuit(1, 3)
    circuit.add_gate("H", 0)
    circuit.add_gate("N1", 0, prob=0.1)
    circuit.add_gate("M", 0)
    circuit.add_gate("M", 0)
    assert FixedRecords(circuit).terms(0) == {0: 2, 1: 1}
    circuit.add_gate("DETECTOR", expr="rec[0]")
    with pytest.raises(ValueError, match="Detector 0 is random in a circuit without noise"):
        missing_detectors(circuit)
    circuit = Circuit(1, 3)
    circuit.add_gate("T", 0)
    with pytest.raises(ValueError, match="takes noiseless Clifford circuits, and this one has T"):
        FixedRecords(circuit)
    assert len(FixedRecords(Circuit(2, 5))) == 0


@pytest.mark.parametrize("q", (4, 6, 9))
def test_composite_dimensions_are_refused(q):
    circuit = Circuit(2, q)
    for name, *qudits in (("H", 0), ("M", 1), ("CNOT", 0, 1), ("CNOT", 0, 1), ("M", 1), ("M", 0), ("RESET", 0), ("M", 1)):
        circuit.add_gate(name, *qudits)
    # The elimination divides by entries that may have no inverse.  At q = 4 it gave rec[3] + 2 rec[1] = 0 here.
    for make in (FixedRecords, missing_detectors, SymbolRun):
        for backend in ("numba", "auto"):
            with pytest.raises(ValueError, match="prime"):
                make(circuit, backend=backend)
    with pytest.raises(ValueError, match="prime"):
        SymbolRun._of_arrays(2, q, circuit_arrays(circuit), circuit.gate_data)
