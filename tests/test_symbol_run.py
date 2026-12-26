"""
sdim._symbol_run: the records of a circuit as affine forms against all branches of small circuits on state
vectors, the numba twin against the extension, and shots against the forms.
"""
import itertools
import signal
import subprocess
import sys
import time

import numba
import numpy as np
import pytest

from sdim import Circuit, _backend, _circuit_core
from sdim._symbol_run import BLOCK, SymbolRun, TooManyTerms, _shot_dtype, circuit_arrays, one_shot
from tests import _statevector

BACKENDS = ["numba", "native"] if _backend._native() is not None else ["numba"]
PRIMES = [2, 3, 5, 7, 127, 131, 32749, 65537, 2147483629]
ONE = ["X", "X_INV", "Z", "Z_INV", "H", "H_INV", "P", "P_INV"]
TWO = ["CNOT", "CNOT_INV", "CZ", "CZ_INV", "SWAP"]
PAULIS = ["X", "X_INV", "Z", "Z_INV", "Y"]


def random_circuit(q, n, gates, rng, random_records=10 ** 9):
    """Every gate the run knows.  At most random_records of M, M_X and RESET."""
    c = Circuit(n, q)
    records = measured = 0
    for _ in range(gates):
        u, a = rng.random(), int(rng.integers(n))
        if u < 0.4:
            c.add_gate(str(rng.choice(ONE)), a)
        elif u < 0.68 and n > 1:
            c.add_gate(str(rng.choice(TWO)), a, int((a + rng.integers(1, n)) % n))
        elif u < 0.74:
            c.add_gate("MUL", a, a=int(rng.integers(1, q)))
        elif u < 0.80 and measured:
            record = int(rng.integers(-measured, measured))
            c.add_gate("FEEDBACK", a, rec=record, pauli=str(rng.choice(PAULIS)))
        elif records < random_records:
            gate = str(rng.choice(["M", "M", "M_X", "RESET"]))
            if gate == "M" and q == 2 and rng.random() < 0.4:       # a measurement of Y
                for g in ("P_INV", "H", "M", "H", "P"):
                    c.add_gate(g, a)
            else:
                c.add_gate(gate, a)
            records += 1
            measured += gate != "RESET"
    return c


def values(run, symbols):
    """The records for each row of symbol values, from the forms."""
    q = run.dimension
    out = np.zeros((len(symbols), run.num_records), dtype=np.int64)
    for r in range(run.num_records):
        terms = slice(run.start[r], run.start[r + 1])
        # The products are below 2**62, so each is reduced before the sum.
        out[:, r] = (run.constant[r] + (symbols[:, run.symbol[terms]] * run.coef[terms] % q).sum(axis=1)) % q
    return out


def assert_equal_runs(a, b):
    for name in ("constant", "start", "symbol", "coef", "random"):
        x, y = getattr(a, name), getattr(b, name)
        assert x.dtype == y.dtype and np.array_equal(x, y), name


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("q,circuits,records", [(2, 150, 6), (3, 80, 4), (5, 40, 3)])
def test_forms_are_the_law_of_the_records(q, circuits, records, backend):
    rng = np.random.default_rng(q)
    fixed = 0
    for _ in range(circuits):
        c = random_circuit(q, int(rng.integers(1, 4 if q < 5 else 3)), int(rng.integers(8, 40)), rng, records)
        run = SymbolRun(c, resets=False, backend=backend)
        law = {tuple(k): p for k, p in _statevector.record_law(c).items() if p > 1e-9}
        symbols = np.array(list(itertools.product(range(q), repeat=run.num_symbols)), dtype=np.int64)
        found = [tuple(int(v) for v in row) for row in values(run, symbols.reshape(q ** run.num_symbols, run.num_symbols))]
        assert set(found) == set(law) and len(set(found)) == len(found)
        assert np.allclose(list(law.values()), float(q) ** -run.num_symbols)
        fixed += run.num_records - run.num_symbols
    assert fixed > circuits / 4


@pytest.mark.parametrize("q", [2, 3, 5])
def test_the_record_of_a_reset_is_that_of_a_measurement(q):
    # RESET is M and then X^-m.
    rng = np.random.default_rng(10 + q)
    for _ in range(40):
        c = random_circuit(q, 3, 40, rng)
        written = Circuit(3, q)
        c, given = Circuit(3, q), c
        for op in given.operations:
            name, params = op.gate_name, op.params or {}
            if name == "FEEDBACK":
                continue
            qudits = (op.qudit_index,) if op.target_index is None else (op.qudit_index, op.target_index)
            c.add_gate(name, *qudits, **params)
            if name == "RESET":
                written.add_gate("M", *qudits)
                written.add_gate("FEEDBACK", *qudits, rec=-1, pauli="X_INV")
            else:
                written.add_gate(name, *qudits, **params)
        assert_equal_runs(SymbolRun(c), SymbolRun(written))


@pytest.mark.parametrize("q", PRIMES)
def test_every_random_record_is_its_own_symbol(q):
    rng = np.random.default_rng(q)
    for resets in (True, False):
        run = SymbolRun(random_circuit(q, 20, 600, rng), resets=resets)
        rows = np.flatnonzero(run.random >= 0)
        assert np.array_equal(run.random[rows], np.arange(run.num_symbols)) and len(rows) > 5
        assert np.array_equal(run.symbol[run.start[rows]], run.random[rows])
        assert (np.diff(run.start)[rows] == 1).all() and (run.constant[rows] == 0).all()
        # A record holds only symbols of earlier records, sorted.
        latest = np.maximum.accumulate(run.random)
        for r in range(run.num_records):
            terms = run.symbol[run.start[r]:run.start[r + 1]]
            assert (np.diff(terms) > 0).all() and (len(terms) == 0 or terms[-1] <= latest[r])
        assert ((run.coef >= 1) & (run.coef < q)).all() and ((run.constant >= 0) & (run.constant < q)).all()


@pytest.mark.skipif(len(BACKENDS) == 1, reason="needs the C++ extension")
@pytest.mark.parametrize("q", PRIMES)
def test_native_and_numba_agree(q):
    rng = np.random.default_rng(q + 1)
    for n, gates in ((1, 30), (2, 60), (9, 400), (70, 1500), (150, 4000)):
        for resets in (True, False):
            c = random_circuit(q, n, gates, rng)
            runs = [SymbolRun(c, resets=resets, backend=b) for b in BACKENDS]
            assert_equal_runs(*runs)
            seed = int(rng.integers(2 ** 63))
            for packed in (False, True) if q == 2 else (False,):
                a, b = (run.sample(BLOCK + 77, seed, first=300, bit_packed=packed) for run in runs)
                assert a.dtype == b.dtype and np.array_equal(a, b)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("q", PRIMES)
def test_shots_follow_the_forms(q, backend):
    run = SymbolRun(random_circuit(q, 12, 500, np.random.default_rng(q + 2)), backend=backend)
    shots = run.sample(2000, 11)
    rows = np.flatnonzero(run.random >= 0)
    assert shots.shape == (2000, run.num_records) and shots.dtype == run.dtype
    symbols = shots[:, rows].astype(np.int64)
    assert np.array_equal(values(run, symbols), shots)
    # Uniform and independent: means, and the products of neighbours, within five standard deviations.
    centred = symbols / q - (q - 1) / (2 * q)
    sigma = np.sqrt((1 - 1 / q ** 2) / 12)
    assert (abs(centred.mean(axis=0)) < 5 * sigma / np.sqrt(2000)).all()
    assert (abs((centred[:, 1:] * centred[:, :-1]).mean(axis=0)) < 5 * sigma ** 2 / np.sqrt(2000)).all()
    # Any part of the shots is that part of a longer run.
    assert np.array_equal(run.sample(900, 11, first=700), shots[700:1600])
    assert not np.array_equal(run.sample(2000, 12), shots)
    if q == 2:
        packed = run.sample(2000, 11, bit_packed=True)
        assert np.array_equal(np.unpackbits(packed, axis=1, count=run.num_records, bitorder="little"), shots)


def test_the_forms_of_a_bell_pair():
    for q in (2, 3, 7):
        c = Circuit(2, q)
        for gate in (("H", 0), ("CNOT", 0, 1), ("M", 0), ("X", 1), ("M", 1), ("M", 0)):
            c.add_gate(*gate)
        run = SymbolRun(c)
        assert run.random.tolist() == [0, -1, -1] and run.constant.tolist() == [0, 1, 0]
        assert run.symbol.tolist() == [0, 0, 0] and run.coef.tolist() == [1, 1, 1]


@pytest.mark.parametrize("backend", BACKENDS)
def test_empty_circuits_and_shots(backend):
    for q in (2, 3, 65537):
        run = SymbolRun(Circuit(2, q), backend=backend)
        assert run.num_records == run.num_symbols == 0 and run.start.tolist() == [0]
        assert run.sample(3, 0).shape == (3, 0)
        c = Circuit(2, q)
        c.add_gate("M", 0)
        run = SymbolRun(c, backend=backend)
        assert run.sample(0, 0).shape == (0, 1) and not run.sample(5, 0).any()


@pytest.mark.parametrize("backend", BACKENDS)
def test_what_it_refuses(backend):
    noisy = Circuit(1, 3)
    noisy.add_gate("N1", 0, prob=0.1)
    with pytest.raises(ValueError, match="noiseless Clifford circuits, and this one has N1"):
        SymbolRun(noisy, backend=backend)
    with pytest.raises(ValueError, match="prime dimension"):
        SymbolRun(Circuit(1, 9), backend=backend)
    early = Circuit(1, 3)
    early.add_gate("FEEDBACK", 0, rec=0, pauli="X")
    early.add_gate("M", 0)
    with pytest.raises(ValueError, match="record that is not there yet"):
        SymbolRun(early, backend=backend)
    run = SymbolRun(Circuit(1, 3), backend=backend)
    for arguments in ((-1, 0), (1, -1), (1, 2 ** 64)):
        with pytest.raises(ValueError):
            run.sample(*arguments)
    with pytest.raises(ValueError, match="dimension 2"):
        run.sample(1, 0, bit_packed=True)


@pytest.mark.parametrize("q", (2, 3, 65537))
def test_long_circuits_that_read_old_records(q):
    # Few symbols stay in use, and a feedback reads one that no form has any more.
    rng = np.random.default_rng(q)
    for resets in (True, False):
        circuit = Circuit(3, q)
        measured = 0
        for _ in range(400):
            circuit.add_gate("H", 0)
            circuit.add_gate("CNOT", 0, int(rng.integers(1, 3)))
            if rng.random() < 0.3:
                circuit.add_gate("RESET", int(rng.integers(3)))
            circuit.add_gate("M", 0)
            circuit.add_gate("M", 1)
            measured += 2
            if rng.random() < 0.3:
                circuit.add_gate("FEEDBACK", int(rng.integers(3)), rec=int(rng.integers(measured)), pauli="X")
        slow = SymbolRun(circuit, resets=resets, backend="numba")
        assert slow.num_symbols > 128
        if _backend._choose("auto") is not None:
            assert_equal_runs(slow, SymbolRun(circuit, resets=resets, backend="native"))


@pytest.mark.parametrize("backend", ("numba", "auto"))
@pytest.mark.parametrize("q", (2, 3, 257, 65537, 2147483629))
def test_any_part_of_the_shots(q, backend):
    circuit = random_circuit(q, 4, 80, np.random.default_rng(q))
    run = SymbolRun(circuit, backend=backend)
    whole = run.sample(1100, 5)
    for first, shots in ((0, 1), (511, 1), (511, 2), (700, 17), (3, 509), (500, 600), (1024, 9)):
        assert np.array_equal(run.sample(shots, 5, first=first), whole[first:first + shots])
    with pytest.raises(ValueError, match="below"):
        run.sample(2, 5, first=2 ** 63 - 2)


@pytest.mark.skipif(_backend._native() is None, reason="sdim._native is not in use")
@pytest.mark.skipif(numba.config.DISABLE_JIT, reason="the numba twin takes many minutes here without its JIT")
@pytest.mark.parametrize("n", (256, 300, 520))
def test_native_and_numba_agree_on_scrambled_circuits(n):
    # From 256 qubits on, the C++ kernel takes several random outcomes at once.
    rng = np.random.default_rng(n)
    circuit = Circuit(n, 2)
    for layer in range(3):
        for _ in range((12, 3, 1)[layer] * n):
            a = int(rng.integers(n))
            name = ("H", "P", "X", "Z", "CNOT", "CZ")[rng.integers(6)]
            circuit.add_gate(name, a, *([int((a + rng.integers(1, n)) % n)] if name[0] == "C" else []))
        for a in rng.permutation(n)[:n if layer == 2 else n // 2].tolist():
            circuit.add_gate(("M", "M_X", "RESET")[rng.integers(3)], a)
        circuit.add_gate("M", 0)
        circuit.add_gate("FEEDBACK", int(rng.integers(n)), rec=-1, pauli="Y")
    for resets in (True, False):
        assert_equal_runs(SymbolRun(circuit, resets=resets, backend="numba"),
                          SymbolRun(circuit, resets=resets, backend="native"))


@pytest.mark.skipif(numba.config.DISABLE_JIT, reason="the numba twin takes many minutes here without its JIT")
@pytest.mark.skipif(_backend._native() is None, reason="sdim._native is not in use")
@pytest.mark.parametrize("n", (3, 70, 513, 1030))
def test_flat_columns_on_every_instruction_set(n, monkeypatch):
    # Rounds of gates and measurements, so that later outcomes meet the pivot rows of earlier ones that still wait.
    # Above 512 qubits the run starts with sparse columns, and changes to flat ones on the way.
    rng = np.random.default_rng(n)
    for gates, measured, rounds in ((6 * n, 1.0, 2), (n // 2, 0.2, 6), (n // 8 + 1, 0.3, 8), (4 * n, 0.1, 5)):
        circuit = Circuit(n, 2)
        for _ in range(rounds):
            for _ in range(gates):
                a = int(rng.integers(n))
                name = ("H", "P", "P_INV", "Z", "CNOT", "CZ", "SWAP")[rng.integers(7)]
                circuit.add_gate(name, a, *([int((a + rng.integers(1, n)) % n)] if name in TWO else []))
            for a in rng.permutation(n)[:max(1, int(measured * n))].tolist():
                circuit.add_gate(("M", "M", "M_X", "RESET")[rng.integers(4)], a)
        expected = SymbolRun(circuit, backend="numba")
        for isa in _backend._native().supported_isas():
            monkeypatch.setattr(_backend, "native_isa", lambda isa=isa: isa)
            assert_equal_runs(expected, SymbolRun(circuit, backend="native"))


@pytest.mark.skipif(numba.config.DISABLE_JIT, reason="the numba twin takes many minutes here without its JIT")
@pytest.mark.skipif(_backend._native() is None, reason="sdim._native is not in use")
@pytest.mark.parametrize("q", (3, 5, 127, 131, 32749, 65537, 536870909, 536870923, 2147483629))
def test_flat_columns_of_digits_on_every_instruction_set(q, monkeypatch):
    # The products are added up in ways that depend on the size of q, and more than 60 outcomes wait for a panel.
    rng = np.random.default_rng(q)
    for n, gates, measured, rounds in ((9, 60, 0.7, 12), (70, 500, 1.0, 2), (150, 900, 0.4, 4), (150, 60, 0.3, 8)):
        circuit = Circuit(n, q)
        for _ in range(rounds):
            for _ in range(gates):
                a = int(rng.integers(n))
                name = ("H", "P", "P_INV", "Z", "MUL", "CNOT", "CNOT_INV", "CZ", "SWAP")[rng.integers(9)]
                if name == "MUL":
                    circuit.add_gate(name, a, a=int(rng.integers(1, q)))
                else:
                    circuit.add_gate(name, a, *([int((a + rng.integers(1, n)) % n)]
                                                if name in ("CNOT", "CNOT_INV", "CZ", "SWAP") else []))
            for a in rng.permutation(n)[:max(1, int(measured * n))].tolist():
                circuit.add_gate(("M", "M", "M_X", "RESET")[rng.integers(4)], a)
        expected = SymbolRun(circuit, backend="numba")
        for isa in _backend._native().supported_isas():
            monkeypatch.setattr(_backend, "native_isa", lambda isa=isa: isa)
            assert_equal_runs(expected, SymbolRun(circuit, backend="native"))


@pytest.mark.skipif(numba.config.DISABLE_JIT, reason="the numba twin takes many minutes here without its JIT")
@pytest.mark.skipif(_backend._native() is None, reason="sdim._native is not in use")
@pytest.mark.parametrize("n", (40, 600))
def test_records_with_many_terms(n):
    # The first outcomes are random, and the later records are sums of up to n of them.
    circuit = Circuit(n, 2)
    circuit.add_gates("H", list(range(n)))
    circuit.add_gates("CNOT", list(range(n - 1)), list(range(1, n)))
    circuit.add_gates("M", list(range(n)))
    for _ in range(2):
        circuit.add_gates("CNOT", list(range(n - 1)), list(range(1, n)))
        circuit.add_gates("M", list(range(n)))
        circuit.add_gates("CNOT", list(range(n - 1))[::-1], list(range(1, n))[::-1])
    circuit.add_gates("RESET", list(range(0, n, 3)))
    circuit.add_gates("M", list(range(n)))
    run = SymbolRun(circuit, backend="native")
    assert np.diff(run.start).max() > n // 2
    assert_equal_runs(SymbolRun(circuit, backend="numba"), run)
    assert np.array_equal(run.sample(70, 3), SymbolRun(circuit, backend="numba").sample(70, 3))


@pytest.mark.parametrize("q", (2, 3))
@pytest.mark.parametrize("backend", BACKENDS)
def test_a_run_stops_at_a_limit_of_terms(q, backend):
    circuit = Circuit(4, q)
    for a in range(4):
        circuit.add_gate("H", a)
        circuit.add_gate("M", a)
    fields = circuit_arrays(circuit)
    run = SymbolRun._of_arrays(4, q, fields, circuit.gate_data, backend=backend, most_terms=4)
    assert_equal_runs(run, SymbolRun(circuit, backend=backend))
    with pytest.raises(TooManyTerms, match="more than 3 terms"):
        SymbolRun._of_arrays(4, q, fields, circuit.gate_data, backend=backend, most_terms=3)


@pytest.mark.skipif("native" not in BACKENDS, reason="needs the extension")
@pytest.mark.skipif(numba.config.DISABLE_JIT, reason="the numba twin takes many minutes here without its JIT")
@pytest.mark.parametrize("q", (2, 5, 127, 131, 32749, 65537, 536870909, 536870923, 2147483629))
def test_records_after_the_way_back_on_every_instruction_set(q, monkeypatch):
    """
    Outcomes in a scrambled frame go into the columns by panels.  After the inverse gates most records are fixed
    combinations of them, so a wrong entry of a column shows, which it does not when all later records are random.
    """
    rng = np.random.default_rng(q + 2)       # a wrong pivot row of beta shows at every odd q here
    for n, count in ((70, 60), (70, 61), (130, 125), (70, 200)):
        gates = []
        for _ in range(6):
            gates += [(("H", "P", "X", "Z", "H_INV")[rng.integers(5)], a) for a in range(n)]
            pairs = rng.permutation(n).tolist()
            gates += [(("CNOT", "CZ", "CNOT_INV")[rng.integers(3)], a, b) for a, b in zip(pairs[::2], pairs[1::2])]
        circuit = Circuit(n, q)
        for name, *qudits in gates:
            circuit.add_gate(name, *qudits)
        for a in (rng.permutation(n)[:count] if count <= n else rng.integers(n, size=count)).tolist():
            if count > n:       # some pivot rows more than once in a panel
                circuit.add_gate("H", a)
                circuit.add_gate("CNOT", a, (a + 1) % n)
            circuit.add_gate(("M", "M_X", "RESET")[rng.integers(3)], a)
        for name, *qudits in reversed(gates):
            circuit.add_gate(name[:-4] if name.endswith("_INV") else name + "_INV", *qudits)
        circuit.add_gate("M", list(range(n)))
        expected = SymbolRun(circuit, backend="numba")
        assert np.count_nonzero((expected.random < 0) & (np.diff(expected.start) > 0)) > 5
        for isa in _backend._native().supported_isas():
            monkeypatch.setattr(_backend, "native_isa", lambda isa=isa: isa)
            assert_equal_runs(expected, SymbolRun(circuit, backend="native"))


def assert_same_shot(c, seed, shot=0, backend="native"):
    for resets in (True, False):
        run = SymbolRun(c, resets=resets, backend=backend)
        for packed in (False, True) if c.dimension == 2 else (False,):
            want = run.sample(1, seed, first=shot, bit_packed=packed)
            got = one_shot(c, seed, shot=shot, resets=resets, bit_packed=packed, backend=backend)
            assert got.dtype == want.dtype and np.array_equal(got, want)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("q", PRIMES)
def test_one_shot_is_the_first_of_many(q, backend):
    rng = np.random.default_rng(q + 7)
    for k in range(60 if backend == "native" else 6):
        c = random_circuit(q, int(rng.integers(1, 9)), int(rng.integers(0, 120)), rng)
        assert_same_shot(c, int(rng.integers(2 ** 63)), int(rng.choice([0, 1, 63, 64, 511, 512, 5000])), backend)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("q", (2, 3, 131))
def test_one_shot_with_more_symbols_than_a_block(q, backend):
    """From shot 64 on, the generators depend on the number of blocks of 1024 symbols."""
    c = Circuit(4, q)
    for k in range(2060):
        c.add_gate("H", k % 4)
        c.add_gate("M", k % 4)
        if k == 1023 or k == 1024:      # as many symbols as a block has, and one more
            for shot in (0, 63, 64, 700):
                assert_same_shot(c, 5, shot, backend)
    for shot in (0, 63, 64, 700):
        assert_same_shot(c, 5, shot, backend)


@pytest.mark.skipif("native" not in BACKENDS, reason="needs the extension")
@pytest.mark.parametrize("q,n", [(2, 700), (3, 300), (5, 90), (131, 70), (65537, 40)])
def test_one_shot_of_wide_circuits(q, n, monkeypatch):
    """Sparse columns that become flat, with hidden outcomes of resets on the way."""
    rng = np.random.default_rng(n)
    c = random_circuit(q, n, 12 * n, rng)
    for isa in _backend._native().supported_isas():
        monkeypatch.setattr(_backend, "native_isa", lambda isa=isa: isa)
        assert_same_shot(c, 11, 3)


def shot_of_store(c, seed=3, resets=True):
    """The records that the extension reads from the arrays of a circuit, or None."""
    store = c.__dict__["operations"]
    store._packed()
    made = _backend._native().symbol_values_of_store(store, c.num_qudits, c.dimension, resets, _backend.native_isa(),
                                                     seed, 0, 1)
    return made if made is None else np.frombuffer(made, dtype=_shot_dtype(c.dimension))


@pytest.mark.skipif("native" not in BACKENDS, reason="needs the extension")
@pytest.mark.parametrize("q", PRIMES)
def test_one_shot_from_the_store_of_a_circuit(q):
    """Circuits without a parameter, in rows of one operation and of many."""
    rng = np.random.default_rng(q + 17)
    for k in range(40):
        n = int(rng.integers(2, 9))
        c = Circuit(n, q)
        for _ in range(int(rng.integers(0, 60))):
            order, size = rng.permutation(n).tolist(), int(rng.integers(1, n // 2 + 1))
            gate = str(rng.choice(ONE + TWO + ["M", "M_X", "RESET", "I"] * 2))
            if gate in TWO:
                c.add_gates(gate, order[:size], order[size:2 * size])
            else:
                c.add_gates(gate, order[:size])
        for resets in (True, False):
            want = SymbolRun(c, resets=resets).sample(1, k)[0]
            got = shot_of_store(c, k, resets)
            assert got.dtype == want.dtype and np.array_equal(got, want)
        assert_same_shot(c, k, 70)


@pytest.mark.skipif("native" not in BACKENDS, reason="needs the extension")
def test_what_one_shot_does_not_read_from_the_store():
    def circuit(*gates):
        c = Circuit(3, 5)
        for name, qudits, params in (("H", (0,), {}), ("M", (0,), {}), *gates):
            c.add_gate(name, *qudits, **params)
        return c

    assert shot_of_store(circuit()) is not None
    for gate in (("MUL", (1,), {"a": 2}), ("FEEDBACK", (1,), {"rec": -1, "pauli": "X"}), ("M", (3,), {}),
                 ("N1", (0,), {"prob": 0.1})):
        assert shot_of_store(circuit(gate)) is None
    for gate, text in ((("M", (3,), {}), "acts on qudit 3"), (("N1", (0,), {"prob": 0.1}), "noiseless")):
        with pytest.raises(ValueError, match=text):
            one_shot(circuit(gate), 0)
    assert_same_shot(circuit(("MUL", (0,), {"a": 2}), ("FEEDBACK", (1,), {"rec": -1, "pauli": "X"}), ("M", (1,), {})), 4)
    # A loop that is still one, which the store itself writes out before any other code reads it.
    c = circuit()
    native, store = _backend._native(), c.__dict__["operations"]
    store._packed()
    native.store_open_loop(store, 3)
    c.add_gate("M", 1)
    native.store_close_loop(store)
    assert native.symbol_values_of_store(store, 3, 5, True, _backend.native_isa(), 0, 0, 1) is None


MEMORY = """
import resource, sys
import numpy as np
from sdim import Circuit
from sdim._symbol_run import SymbolRun
n, outcomes = 10000, 130
c = Circuit(n, 5)
for k in range(outcomes):
    c.add_gate("H", 0)
    c.add_gates("CNOT", [0] * (n - 1), list(range(1, n)))
    c.add_gate("M", 1 + k)
c.__dict__["operations"].block_arrays()
before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
SymbolRun(c)
print((resource.getrusage(resource.RUSAGE_SELF).ru_maxrss - before) * 1024 / (n * outcomes))
"""


@pytest.mark.skipif("native" not in BACKENDS, reason="needs the extension")
@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="the unit of ru_maxrss is that of Linux")
def test_nearly_empty_columns_stay_small():
    """Each outcome goes into every column and leaves a few entries there.  Flat columns take 400 MB here."""
    done = subprocess.run([sys.executable, "-c", MEMORY], capture_output=True, text=True, check=True)
    assert float(done.stdout) < 160         # bytes a gate


@pytest.mark.parametrize("q", (2, 3, 131))
def test_the_last_shots_and_the_numbers_behind_them(q):
    """The same shots and the same refusal from the extension, numba and one_shot."""
    c = Circuit(2, q)
    for _ in range(20):
        c.add_gate("H", [0, 1])
        c.add_gate("M", [0, 1])
    run, end = SymbolRun(c, backend=BACKENDS[0]), 2 ** 63 - 512
    ways = [lambda seed, shot, b=b: SymbolRun(c, backend=b).sample(1, seed, first=shot) for b in BACKENDS]
    ways += [lambda seed, shot, b=b: one_shot(c, seed, shot=shot, backend=b) for b in BACKENDS]
    held = _circuit_core.held_of(c)
    if held is not None:
        ways.append(lambda seed, shot: _circuit_core.noiseless_shot(held.core, seed, shot))
    many = run.sample(600, 5, first=end - 600)
    for back in (1, 64, 65, 513, 600):
        assert all(np.array_equal(way(5, end - back)[0], many[600 - back]) for way in ways)
    assert not np.array_equal(many, run.sample(600, 6, first=end - 600))
    for seed, shot in ((5, end), (5, 2 ** 63 - 2), (5, 2 ** 63), (5, 2 ** 64), (5, -1), (2 ** 64, 0)):
        texts = set()
        for way in ways:
            with pytest.raises(ValueError) as caught:
                way(seed, shot)
            texts.add(str(caught.value))
        assert len(texts) == 1
    with pytest.raises(ValueError):
        run.sample(2, 5, first=end - 1)


@pytest.mark.parametrize("backend", BACKENDS)
def test_one_shot_refuses_what_a_run_refuses(backend):
    c = Circuit(2, 2)
    c.add_gate("H", 0)
    for seed, shot in ((-1, 0), (2 ** 64, 0), (0, -1)):
        with pytest.raises(ValueError):
            one_shot(c, seed, shot=shot, backend=backend)
    with pytest.raises(ValueError):
        one_shot(Circuit(2, 3), 0, bit_packed=True, backend=backend)
    with pytest.raises(ValueError, match="prime"):
        one_shot(Circuit(2, 4), 0, backend=backend)
    c.add_gate("M", 5)
    with pytest.raises(ValueError, match="acts on qudit 5"):
        one_shot(c, 0, backend=backend)


INVERSE = {"X": "X_INV", "Z": "Z_INV", "H": "H_INV", "P": "P_INV", "CNOT": "CNOT_INV", "CZ": "CZ_INV", "SWAP": "SWAP"}


def repeated_operations(q, n, rounds, rng, feedback=0, change=None, resets=False):
    """
    A random start, then `rounds` times the same measurements of commuting products, then M everywhere.

    Operations are (gate, qudits, params).  feedback adds that many X^m to a round, for records m of the round before
    it.  change(operations) may put something else into the last round.
    """
    def gate():
        name = str(rng.choice(["X", "Z", "H", "H", "P", "CNOT", "CNOT", "CZ", "SWAP"]))
        a = int(rng.integers(n))
        on = (a, int((a + rng.integers(1, n)) % n)) if name in TWO else (a,)
        return (name, on, {})
    start = [gate() for _ in range(3 * n)]
    there = [gate() for _ in range(3 * n)]
    back = [(INVERSE.get(name) or name[:-4], on, {}) for name, on, _ in reversed(there)]
    middle = [("M", (a,), {}) for a in range(0, n, 2)]
    if resets:
        middle += [("RESET", (0,), {})]
    shifts = [("FEEDBACK", (int(rng.integers(n)),), {"rec": -int(rng.integers(1, len(range(0, n, 2)) + 1)), "pauli": "X"})
              for _ in range(feedback)]
    body = there + middle + shifts + back + [("TICK", (0,), {})]
    last = change(list(body)) if change else body
    return [start + there + [("M", (a,), {}) for a in range(0, n, 2)] + back] + [body] * (rounds - 1) + [last] + [
        [("M", (a,), {}) for a in range(n)]]


def circuit_of(q, n, parts):
    c = Circuit(n, q)
    for name, on, params in (op for part in parts for op in part):
        c.add_gate(name, *on, **params)
    return c


def left_out(c, seed=3, resets=True):
    fields = [np.ascontiguousarray(a, dtype=np.int64) for a in circuit_arrays(c)]
    return _backend._native().symbol_values(c.num_qudits, c.dimension, *fields, resets, _backend.native_isa(), seed, 0,
                                             1)[3]


@pytest.mark.skipif("native" not in BACKENDS, reason="needs the extension")
@pytest.mark.parametrize("q", [2, 3, 5, 131, 65537])
def test_repeated_rounds_are_left_out(q):
    rng = np.random.default_rng(q)
    for k in range(40):
        n, rounds = int(rng.integers(2, 12)), int(rng.integers(1, 12))
        c = circuit_of(q, n, repeated_operations(q, n, rounds, rng, resets=k % 4 == 3))
        assert_same_shot(c, k)
        # The first measurements are the random ones, and a comparison takes a round or two.
        if k % 4 != 3 and rounds >= 6:
            assert left_out(c) > 0


def _changes(rng):
    def another_gate(ops):
        k = next(i for i, op in enumerate(ops) if op[0] in ("H", "P", "X", "Z"))
        return ops[:k] + [({"H": "P", "P": "H", "X": "Z", "Z": "X"}[ops[k][0]], *ops[k][1:])] + ops[k + 1:]

    def another_target(ops):
        k = next(i for i, op in enumerate(ops) if len(op[1]) == 2)
        return ops[:k] + [(ops[k][0], ops[k][1][::-1], {})] + ops[k + 1:]

    def another_phase(ops):
        k = next(i for i, op in enumerate(ops) if op[0] == "M")
        return ops[:k] + [("X", ops[k][1], {})] + ops[k:]

    def one_less(ops):
        k = int(rng.integers(len(ops)))
        return ops[:k] + ops[k + 1:]
    return [another_gate, another_target, another_phase, one_less]


@pytest.mark.skipif("native" not in BACKENDS, reason="needs the extension")
@pytest.mark.parametrize("q", [2, 3, 5, 65537])
@pytest.mark.parametrize("change", range(4))
def test_a_last_round_that_differs_is_not_left_out(q, change):
    rng = np.random.default_rng(10 * q + change)
    found = 0
    for k in range(25):
        n = int(rng.integers(3, 10))
        parts = repeated_operations(q, n, 9, rng, change=_changes(rng)[change])
        c = circuit_of(q, n, parts)
        assert_same_shot(c, k)
        found += left_out(c) > 0
        # The same with a changed round in the middle, and two repeated parts one after the other.
        assert_same_shot(circuit_of(q, n, parts[:-1] + parts[1:-2]), k)
    assert found > 12


@pytest.mark.skipif("native" not in BACKENDS, reason="needs the extension")
@pytest.mark.parametrize("q", [2, 3, 5])
def test_rounds_that_read_earlier_records(q):
    rng = np.random.default_rng(q + 50)
    found = 0
    for k in range(60):
        n = int(rng.integers(2, 9))
        c = circuit_of(q, n, repeated_operations(q, n, 10, rng, feedback=int(rng.integers(1, 3))))
        assert_same_shot(c, k)
        found += left_out(c) > 0
    assert found > 5


@pytest.mark.skipif("native" not in BACKENDS, reason="needs the extension")
@pytest.mark.parametrize("q", [2, 3, 131])
def test_two_repeated_parts(q):
    rng = np.random.default_rng(q)
    for k in range(10):
        n = int(rng.integers(3, 9))
        first, second = (repeated_operations(q, n, 8, rng) for _ in range(2))
        c = circuit_of(q, n, first + second)
        assert_same_shot(c, k)
        assert left_out(c) > left_out(circuit_of(q, n, first)) > 0


@pytest.mark.skipif("native" not in BACKENDS, reason="needs the extension")
@pytest.mark.parametrize("q,n", [(2, 1100), (3, 300), (5, 150)])
def test_repeated_rounds_of_wide_circuits(q, n, monkeypatch):
    """Columns of several lines, sparse and flat, on every instruction set."""
    c = circuit_of(q, n, repeated_operations(q, n, 7, np.random.default_rng(q)))
    near = Circuit(n, q)
    for _ in range(8):
        for a in range(0, n - 2, 2):
            near.add_gate("CNOT", a, a + 1)
            near.add_gate("CNOT_INV", a + 2, a + 1)
        for a in range(1, n, 2):
            near.add_gate("M", a)
            near.add_gate("RESET", a)
    for isa in _backend._native().supported_isas():
        monkeypatch.setattr(_backend, "native_isa", lambda isa=isa: isa)
        for circuit in (c, near):
            assert_same_shot(circuit, 5)
        assert left_out(c) > 0


@pytest.mark.skipif("native" not in BACKENDS, reason="needs the extension")
@pytest.mark.parametrize("q", [2, 3, 5])
def test_rounds_that_differ_in_a_phase_or_a_record_only(q):
    """The columns are the same after each round.  A gate X moves a phase, and a FEEDBACK brings an old record back."""
    n = 2
    drift = Circuit(n, q)
    for _ in range(12):
        drift.add_gate("X", 0)
        drift.add_gate("M", 0)
    assert one_shot(drift, 1)[0].tolist() == [(k + 1) % q for k in range(12)]
    assert (left_out(drift) > 0) == (q == 2)
    for back in (1, 2, 3, 5):
        for bits in itertools.product((0, 1), repeat=back):
            line = Circuit(n, q)
            for bit in bits:
                line.add_gate("X" if bit else "Z", 1)
                line.add_gate("M", 1)
                line.add_gate("RESET", 1)
            for _ in range(20):
                line.add_gate("FEEDBACK", 1, rec=-back, pauli="X")
                line.add_gate("M", 1)
                line.add_gate("RESET", 1)
            shot = one_shot(line, 1, resets=False)[0]
            assert shot.tolist() == [bits[k % back] for k in range(back + 20)]
            assert_same_shot(line, 1)
            if back == 1:
                assert left_out(line) > 0


@pytest.mark.skipif("native" not in BACKENDS, reason="needs the extension")
@pytest.mark.parametrize("q", [2, 3, 5, 65537])
@pytest.mark.parametrize("change", ["label", "record", "scalar"])
def test_a_last_round_with_another_parameter_is_not_left_out(q, change):
    """The rows have the same gates and qudits, and only the label, the record or the scalar differs."""
    if q < 5 and change == "scalar":
        pytest.skip("needs a third scalar")
    c = Circuit(2, q)
    c.add_gate("X", 0)
    for r in range(12):
        last = r == 11
        c.add_gate("M", [0, 1])         # 1 and 0
        if change == "scalar":
            c.add_gate("MUL", 0, a=2 if last else 1)
        elif change == "label":
            c.add_gate("FEEDBACK", 1, rec=-2, pauli="X" if last else "Z")
        else:
            c.add_gate("FEEDBACK", 1, rec=-2 if last else -1, pauli="X")
    c.add_gate("M", [0, 1])
    assert left_out(c) > 0
    assert_same_shot(c, 1)
    assert one_shot(c, 1)[0][-2:].tolist() == {"label": [1, 1], "record": [1, 1], "scalar": [2, 0]}[change]


@pytest.mark.skipif("native" not in BACKENDS, reason="needs the extension")
@pytest.mark.parametrize("q", [2, 3, 5])
def test_rounds_that_differ_in_the_columns_only(q):
    """No outcome is random and no phase moves, but qudit 1 is entangled with qudit 0 except after every q rounds."""
    for rounds in range(8, 14):
        c = Circuit(3, q)
        c.add_gate("H", 0)
        for _ in range(rounds):
            c.add_gate("CNOT", 0, 1)
            c.add_gate("M", 2)
        c.add_gate("M", [0, 1])
        # The state is compared after one round and after two.
        assert (left_out(c) > 0) == (q == 2)
        for seed in range(8):
            shot = one_shot(c, seed)[0]
            assert shot[-1] == rounds * int(shot[-2]) % q
            assert_same_shot(c, seed)


@pytest.mark.skipif("native" not in BACKENDS, reason="needs the extension")
@pytest.mark.parametrize("q", [3, 5, 7, 131, 65537, 2147483629])
def test_rounds_whose_change_no_record_shows(q):
    """Every round has the same records.  What it does to qudits 2 and 3 shows in the last measurements only."""
    for rounds, (start, change, back, last, out) in itertools.product((8, 24), (
            ([], [("X", 2)], [], [("M", 2)], "rounds"),
            ([("H", 2)], [("Z", 2)], [], [("H_INV", 2), ("M", 2)], None),
            ([("H", 2)], [("P", 2)], [("P_INV", 2)], [("H_INV", 2), ("M", 2)], 0),
            ([("H", 3)], [("CNOT", 3, 2)], [("CNOT_INV", 3, 2)], [("H_INV", 3), ("M", 3)], 0))):
        def circuit(count):
            c = Circuit(4, q)
            body = [("CNOT", 1, 0), ("M", 0), ("RESET", 0)]
            for op in [("H", 1), *start, *(body + change) * count, *back * count, *last]:
                c.add_gate(*op)
            return c
        shot = one_shot(circuit(rounds), 5, resets=False)[0]
        assert len(set(shot[:rounds].tolist())) == 1
        assert out is None or shot[-1] == (rounds % q if out == "rounds" else out)
        assert_same_shot(circuit(rounds), 5)
        assert left_out(circuit(rounds), resets=False) == 0


@pytest.mark.skipif("native" not in BACKENDS, reason="needs the extension")
@pytest.mark.parametrize("q", [3, 5, 7, 131, 65537, 2147483629])
def test_rounds_with_other_columns_and_the_same_state(q):
    """MUL keeps |+> and changes the columns of its qudit in every round."""
    body = [("CNOT", 1, 0), ("M", 0), ("RESET", 0), ("MUL", 2)]
    for rounds, left in ((9, 4), (25, 21)):         # a short stretch has to show two equal rounds first
        c = Circuit(3, q)
        for op in [("H", 1), ("H", 2)] + body * rounds + [("M", 0), ("M", 1), ("M", 2)]:
            c.add_gate(*op, **({"a": 2} if op[0] == "MUL" else {}))
        assert_same_shot(c, 5)
        assert left_out(c, resets=False) == left * len(body)


@pytest.mark.parametrize("q", (3, 5, 7))
@pytest.mark.parametrize("rounds", (7, 25))
def test_rounds_after_a_qudit_that_nobody_uses_again(q, rounds):
    """Qudit 0 is entangled with qudit 2 and then left alone, and qudit 2 counts up without a record of it."""
    circuit = Circuit(3, q)
    circuit.add_gate("CNOT", 2, 0)
    circuit.add_gate("H", 2)
    circuit.add_gate("M", 2)
    for _ in range(rounds):
        circuit.add_gate("X", 2)
        circuit.add_gate("M", 1)
    circuit.add_gate("M", 2)
    run = SymbolRun(circuit)
    for seed in range(20):
        shown = one_shot(circuit, seed)[0]
        assert shown[-1] == (shown[0] + rounds) % q
        assert np.array_equal(shown, run.sample(1, seed)[0])


@pytest.mark.parametrize("q", (2, 3, 5))
@pytest.mark.parametrize("rounds", (24, 25))
def test_rounds_that_move_the_value_of_a_reset_that_no_record_shows(q, rounds):
    """Qudit 1 has the value that the RESET of qudit 0 did not record, and each round swaps it with qudit 2."""
    circuit = Circuit(4, q)
    circuit.add_gate("H", 0)
    circuit.add_gate("CNOT", 0, 1)
    circuit.add_gate("RESET", 0)
    for _ in range(rounds):
        circuit.add_gate("SWAP", 1, 2)
        circuit.add_gate("M", 3)
    circuit.add_gate("M", [1, 2])
    run = SymbolRun(circuit, resets=False)
    shots = np.array([one_shot(circuit, seed, resets=False)[0] for seed in range(20)])
    assert np.array_equal(shots, [run.sample(1, seed)[0] for seed in range(20)])
    still, moved = (-1, -2) if rounds % 2 == 0 else (-2, -1)
    assert not shots[:, still].any() and shots[:, moved].any()


def dropping_circuit(q, rng):
    """
    Some qudits are used for the last time just before a kept one is measured.  Then come quiet rounds that move the
    kept one, whose records are those of the last qudit, and a last measurement.
    """
    n = int(rng.integers(3, 8))
    kept, *dropped = rng.permutation(n - 1).tolist()
    c = Circuit(n, q)
    for _ in range(int(rng.integers(0, 2 * n))):
        a, b = rng.permutation(n - 1)[:2].tolist()
        c.add_gate(str(rng.choice(ONE)), a)
        c.add_gate(str(rng.choice(TWO)), a, b)
    for a in dropped:
        pair = (kept, a) if rng.random() < 0.5 else (a, kept)
        c.add_gate(str(rng.choice(["CNOT", "CNOT_INV", "CZ"])), *pair)
        if rng.random() < 0.4:
            c.add_gate(str(rng.choice(["M_X", "M", "H"])), a)
    c.add_gate(str(rng.choice(["H", "H", "P", "I"])), kept)
    along_x = rng.random() < 0.3
    c.add_gate("M_X" if along_x else "M", kept)
    moves = [str(rng.choice(["X", "X_INV", "Z", "P"])) for _ in range(int(rng.integers(1, 3)))]
    for _ in range(int(rng.choice([5, 8, 21, 24]))):
        for gate in moves:
            c.add_gate(gate, kept)
        c.add_gate("M", n - 1)
    c.add_gate("M_X" if along_x else "M", kept)
    return c


@pytest.mark.skipif("native" not in BACKENDS, reason="needs the extension")
@pytest.mark.parametrize("q", [2, 3, 5, 7, 131, 65537])
def test_rounds_after_random_qudits_drop_out(q):
    rng = np.random.default_rng(q)
    for k in range(150):
        c = dropping_circuit(q, rng)
        assert np.array_equal(one_shot(c, k), SymbolRun(c).sample(1, k))


@pytest.mark.skipif("native" not in BACKENDS, reason="needs the extension")
@pytest.mark.parametrize("q", [2, 3])
@pytest.mark.parametrize("reset", [True, False])
def test_random_rounds_are_not_left_out(q, reset):
    c = Circuit(2, q)
    for _ in range(12):
        c.add_gate("H", 0)
        c.add_gate("M", 0)
        if reset:
            c.add_gate("RESET", 0)
    for seed in range(40):
        assert left_out(c, seed) == 0
        assert_same_shot(c, seed)


@pytest.mark.parametrize("call", ["one_shot(c, 1)", "SymbolRun(c).sample(1, 1)"])
def test_a_circuit_without_gates_in_a_new_process(call):
    """Nothing has added a gate yet in that process, which is when the extension learns how a circuit is stored."""
    code = ("from sdim import Circuit\nfrom sdim._symbol_run import SymbolRun, one_shot\n"
            f"for q in (2, 3):\n    c = Circuit(2, q)\n    print({call}.shape)")
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert done.returncode == 0 and done.stdout == "(1, 0)\n(1, 0)\n", done.stderr
@pytest.mark.skipif(_backend._native() is None or not hasattr(signal, "setitimer"), reason="needs the run in C++ and a timer")
@pytest.mark.parametrize("q", (2, 3, 5))
def test_signals_are_handled_during_a_run(q):
    rng = np.random.default_rng(q)
    n = {2: 6000, 3: 1500, 5: 1500}[q]
    # The run looks for signals every tenth of a second, so the circuit grows until it takes several of them here.
    depth, took = 400, 0.0
    while took < 0.35:
        circuit = Circuit(n, q)
        for _ in range(depth):
            order = rng.permutation(n)
            circuit.add_gates("H", order[::2].tolist())
            circuit.add_gates("P", order[::3].tolist())
            circuit.add_gates("CNOT", order[:n // 2].tolist(), order[n // 2:].tolist())
        circuit.add_gate("M", list(range(n)))
        start = time.perf_counter()
        SymbolRun(circuit)
        took, depth = time.perf_counter() - start, 2 * depth

    def stop(*_):
        raise KeyboardInterrupt

    calls = []
    before = signal.signal(signal.SIGALRM, stop)
    try:
        signal.setitimer(signal.ITIMER_REAL, 0.1)
        with pytest.raises(KeyboardInterrupt):
            SymbolRun(circuit)
        # Signals that wait for the end of the run would make one call.
        signal.signal(signal.SIGALRM, lambda *_: calls.append(None))
        signal.setitimer(signal.ITIMER_REAL, 0.02, 0.02)
        made = SymbolRun(circuit)
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, before)
    assert len(calls) > 1
    again = SymbolRun(circuit)
    assert all(np.array_equal(getattr(made, name), getattr(again, name)) for name in ("constant", "start", "symbol", "coef"))
