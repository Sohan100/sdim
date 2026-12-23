"""
sdim._pauli_run: a Pauli string through a circuit against the generators of sdim's tableau, against
matrices, against Stim at q = 2, and the native kernels against the numba ones, word for word.
"""

import numpy as np
import pytest

from sdim import Circuit, _backend, _pauli_run
from sdim._pauli_run import PADDING, PauliRun
from sdim.tableau import tableau_gates
from sdim.tableau.tableau_prime import default_extended_tableau
from tests import _statevector

DIMENSIONS = (2, 3, 5, 7, 65537, 2147483629)
ONE = ("I", "X", "X_INV", "Z", "Z_INV", "H", "H_INV", "P", "P_INV", "MUL")
TWO = ("CNOT", "CNOT_INV", "CZ", "CZ_INV", "SWAP")
APPLY = {"I": "I", "X": "X", "X_INV": "X_inv", "Z": "Z", "Z_INV": "Z_inv", "H": "H", "H_INV": "H_inv", "P": "P",
         "P_INV": "P_inv", "MUL": "multiplication", "CNOT": "CNOT", "CNOT_INV": "CNOT_inv", "CZ": "CZ",
         "CZ_INV": "CZ_inv", "SWAP": "SWAP"}

needs_native = pytest.mark.skipif(_backend._native() is None, reason="sdim._native is not in use")
BACKENDS = ("numba", pytest.param("native", marks=needs_native))


def random_circuit(rng, n, q, gates):
    c = Circuit(n, q)
    for _ in range(gates):
        a = int(rng.integers(n))
        if n > 1 and rng.random() < 0.5:
            b = int((a + rng.integers(1, n)) % n)
            c.add_gate(TWO[rng.integers(len(TWO))], a, b)
        else:
            name = ONE[rng.integers(len(ONE))]
            c.add_gate(name, a, **({"a": int(rng.integers(1, q))} if name == "MUL" else {}))
    return c


def product(terms, q, order):
    """The product of (x, z, phase) strings with exact integers, as (x, z, phase)."""
    unit = order // q
    n = len(terms[0][0])
    x, z, phase = [0] * n, [0] * n, 0
    for tx, tz, tp in terms:
        phase += tp + unit * sum(a * b for a, b in zip(z, tx))
        x = [a + b for a, b in zip(x, tx)]
        z = [a + b for a, b in zip(z, tz)]
    return [v % q for v in x], [v % q for v in z], phase % order


def power(term, m, q, order):
    x, z, p = term
    dot = sum(a * b for a, b in zip(x, z))
    return [m * a for a in x], [m * a for a in z], m * p + order // q * (m * (m - 1) // 2) * dot


def by_tableau(circuit, x, z, phase):
    """U P U^dagger from the generators that sdim's tableau makes of every X_i and Z_i."""
    n, q = circuit.num_qudits, circuit.dimension
    order = 4 if q == 2 else q
    t = default_extended_tableau(n, q)
    for op in circuit.operations:
        getattr(tableau_gates, "apply_" + APPLY[op.name])(t, op.qudit_index, op.target_index, op.params)
    t.modulo()
    terms = [([0] * n, [0] * n, phase)]
    for i in range(n):
        for m, block_x, block_z, phases in ((x[i], t.destab_x_block, t.destab_z_block, t.destab_phase_vector),
                                            (z[i], t.x_block, t.z_block, t.phase_vector)):
            generator = block_x[:, i].tolist(), block_z[:, i].tolist(), int(phases[i])
            terms.append(power(generator, int(m), q, order))
    return product(terms, q, order)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("q", DIMENSIONS)
def test_equals_the_conjugation_of_the_tableau(q, backend):
    rng = np.random.default_rng(q)
    order = 4 if q == 2 else q
    for trial in range(60):
        n = int(rng.integers(1, 9))
        c = random_circuit(rng, n, q, int(rng.integers(0, 80)))
        x, z, phase = rng.integers(q, size=n), rng.integers(q, size=n), int(rng.integers(order))
        run = PauliRun(c, backend=backend)
        got = run.after(x, z, phase)
        assert (got[0].tolist(), got[1].tolist(), got[2]) == by_tableau(c, x.tolist(), z.tolist(), phase)
        back = run.before(*got)
        assert (back[0].tolist(), back[1].tolist(), back[2]) == (x.tolist(), z.tolist(), phase)


@pytest.mark.parametrize("q", (2, 3, 5))
def test_equals_matrices(q):
    rng = np.random.default_rng(q)
    unit = 1j if q == 2 else np.exp(2j * np.pi / q)
    n = 2

    def string(x, z, phase):
        out = np.eye(1) * unit ** phase
        for a, b in zip(x, z):
            out = np.kron(out, np.linalg.matrix_power(_statevector.pauli_matrix(q, 1, 0), int(a))
                          @ np.linalg.matrix_power(_statevector.pauli_matrix(q, 0, 1), int(b)))
        return out

    for _ in range(20):
        c = random_circuit(rng, n, q, 25)
        u = np.zeros((q ** n, q ** n), dtype=complex)
        for k in range(q ** n):
            psi = np.zeros(q ** n, dtype=complex)
            psi[k] = 1
            sim = _statevector.Sim(q, n, psi.reshape((q,) * n))
            for op in c.operations:
                m = _statevector.gate_matrix(op.name, q, op.params)
                if op.name in TWO:
                    sim.two(m, op.qudit_index, op.target_index)
                else:
                    sim.one(m, op.qudit_index)
            u[:, k] = sim.psi.reshape(-1)
        x, z, phase = rng.integers(q, size=n), rng.integers(q, size=n), int(rng.integers(4 if q == 2 else q))
        run = PauliRun(c)
        np.testing.assert_allclose(string(*run.after(x, z, phase)), u @ string(x, z, phase) @ u.conj().T, atol=1e-9)
        np.testing.assert_allclose(string(*run.before(x, z, phase)), u.conj().T @ string(x, z, phase) @ u, atol=1e-9)


@needs_native
@pytest.mark.parametrize("q", DIMENSIONS)
def test_native_equals_numba(q):
    rng = np.random.default_rng(q + 1)
    for n, gates in ((1, 30), (40, 3000), (40000, 4000)):       # the last one prefetches at q > 2
        c = random_circuit(rng, n, q, gates)
        ours, twin = PauliRun(c, backend="native"), PauliRun(c, backend="numba")
        assert ours.count == twin.count and not ours.words[ours.count:].any() and len(ours.words) >= ours.count + PADDING
        for name in ("words", "last", "scalars"):
            a, b = getattr(ours, name), getattr(twin, name)
            assert (a is None and b is None) or (a.dtype == b.dtype and a.tobytes() == b.tobytes())
        x, z = rng.integers(q, size=n), rng.integers(q, size=n)
        for method in ("after", "before"):
            a, b = getattr(ours, method)(x, z), getattr(twin, method)(x, z)
            assert a[2] == b[2] and a[0].tobytes() == b[0].tobytes() and a[1].tobytes() == b[1].tobytes()


@needs_native
def test_native_equals_numba_with_two_bits_per_qubit():
    n = (1 << 21) + 3
    rng = np.random.default_rng(5)
    c = Circuit(n, 2)
    # Half of the pairs share a byte of the packed string.
    a = rng.permutation(n // 4)[:20000] * 4
    c.add_gates("H", a.tolist())
    c.add_gates("CNOT", a.tolist(), (a + rng.integers(1, 4, size=len(a))).tolist())
    c.add_gates("P", (a + 1).tolist())
    c.add_gates("CZ", (a + 1).tolist(), ((a * 7 + 2) % n).tolist())
    c.add_gates("SWAP", [n - 1, 5], [0, n - 2])
    x, z = rng.integers(2, size=n), rng.integers(2, size=n)
    ours, twin = PauliRun(c, backend="native"), PauliRun(c, backend="numba")
    for method in ("after", "before"):
        a, b = getattr(ours, method)(x, z, 1), getattr(twin, method)(x, z, 1)
        assert a[2] == b[2] and np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])


def test_equals_stim():
    stim = pytest.importorskip("stim")
    rng = np.random.default_rng(3)
    names = {"H": "H", "P": "S", "P_INV": "S_DAG", "X": "X", "Z": "Z", "CNOT": "CX", "CZ": "CZ", "SWAP": "SWAP"}
    n = 300
    c, theirs = Circuit(n, 2), stim.Circuit()
    for _ in range(20 * n):
        name = list(names)[rng.integers(len(names))]
        a, b = (int(v) for v in rng.choice(n, 2, replace=False))
        c.add_gate(name, a, *([b] if name in TWO else []))
        theirs.append(names[name], [a, b] if name in TWO else [a])
    run = PauliRun(c)
    for _ in range(5):
        p = stim.PauliString.random(n)
        for method, circuit in ((run.after, theirs), (run.before, theirs.inverse())):
            x, z = p.to_numpy()
            # Stim's Y is i X Z.
            got = method(x, z, int((x & z).sum()) + (0 if p.sign == 1 else 2))
            q = p.after(circuit)
            qx, qz = q.to_numpy()
            assert np.array_equal(got[0], qx) and np.array_equal(got[1], qz)
            assert got[2] == (int((qx & qz).sum()) + (0 if q.sign == 1 else 2)) % 4


@pytest.mark.parametrize("backend", BACKENDS)
def test_largest_values_of_the_phase_sums(backend):
    q = 2147483629
    c = Circuit(2, q)
    c.add_gates("CZ", [0] * 3000, [1] * 3000)
    x = q - 1
    # Every CZ adds x_a x_b = 1 mod q.
    assert PauliRun(c, backend=backend).after([x, x], [0, 0])[2] == 3000
    c = Circuit(1, q)
    c.add_gates("P", [0] * 3000)
    assert PauliRun(c, backend=backend).after([x], [0])[2] == 3000 * (x * (x - 1) // 2) % q


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("q", (2, 3))
def test_reads_every_form_of_a_circuit(q, backend):
    c = Circuit(4, q)
    c.add_gates("H", [0, -1, 2])
    c.add_gate("TICK")
    c.add_gates("CNOT", [0, 1], [1, -2])
    c.add_gate("MUL", 1, scalar=q + 1)
    plain = Circuit(4, q)               # the same gates, one by one and without negative indices
    for a in (0, 3, 2):
        plain.add_gate("H", a)
    plain.add_gate("CNOT", 0, 1)
    plain.add_gate("CNOT", 1, 2)
    want = by_tableau(plain, [1, 0, 1, 1], [0, 1, 1, 0], 1)
    before = PauliRun(c, backend=backend).after([1, 0, 1, 1], [0, 1, 1, 0], 1)
    assert len(list(c.operations)) == 7         # makes the instructions, and drops the arrays
    after = PauliRun(c, backend=backend).after([1 + q, -q, 1, 1], [0, 1, 1, 0], 1)
    for got in (before, after):
        assert (got[0].tolist(), got[1].tolist(), got[2]) == want


@pytest.mark.parametrize("backend", BACKENDS)
def test_refusals(backend):
    for q in (2, 3):
        for name in ("M", "M_X", "RESET", "N1"):
            c = Circuit(2, q)
            c.add_gate("H", 0)
            c.add_gate(name, 0)
            with pytest.raises(ValueError, match=f"the circuit has {name}"):
                PauliRun(c, backend=backend)
        run = PauliRun(Circuit(2, q), backend=backend)
        with pytest.raises(ValueError, match="x must hold 2 integers"):
            run.after([1, 0, 0], [0, 0])
        with pytest.raises(ValueError, match="z must hold 2 integers"):
            run.after([1, 0], [0.5, 0])
        with pytest.raises(ValueError, match="state must be"):
            run.run(np.zeros(2, dtype=np.int64))
    with pytest.raises(ValueError, match="prime dimension"):
        PauliRun(Circuit(2, 4), backend=backend)


def test_an_empty_circuit_changes_nothing():
    for q in (2, 5):
        x, z, phase = PauliRun(Circuit(3, q)).after([1, 0, 1], [1, 1, 0], 1)
        assert (x.tolist(), z.tolist(), phase) == ([1, 0, 1], [1, 1, 0], 1)


def test_the_qubit_classes():
    compose, table, table_inv, last, last_inv = _pauli_run._qubit_tables()
    assert compose.max() == 23          # the one-qubit Cliffords up to a phase
    for c in range(24):
        for s in range(4):
            t = int(last[4 * c + s])
            assert int(last_inv[4 * c + (t & 3)]) == s | (-(t >> 2) & 3) << 2
    for ca in range(24):
        for cb in range(24):
            row = (ca + 32 * cb) * 16
            t = table[row:row + 16].astype(int)
            assert sorted(t & 15) == list(range(16))
            assert (table_inv[row + (t & 15)] == np.arange(16) | (-(t >> 4) & 3) << 4).all()


@pytest.mark.parametrize("q", (2, 3))
def test_integers_beyond_64_bits(q):
    circuit = Circuit(3, q)
    circuit.add_gate("H", 0)
    circuit.add_gate("CNOT", 0, 1)
    run = PauliRun(circuit)
    for ours, theirs in zip(run.after([2 ** 70 + 1, 0, 0], [0, 1, 0]), run.after([(2 ** 70 + 1) % q, 0, 0], [0, 1, 0])):
        assert np.array_equal(ours, theirs)
    with pytest.raises(ValueError, match="must hold 3 integers"):
        run.after(np.array([1.5, 0, 0], dtype=object), [0, 1, 0])
