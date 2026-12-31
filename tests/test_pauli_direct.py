"""
sdim._pauli_direct: the short ways through the C++ extension against the code they stand in for (sdim._pauli_run
and the tiles of native/src/pauli_rows.cpp), on every instruction set, and against small matrices.
"""
import copy
import pickle
import subprocess
import sys

import numpy as np
import pytest

from sdim import Circuit, _backend, _pauli_direct, _pauli_run
from sdim._clifford_tableau import CliffordTableau
from sdim._pauli_direct import string_through
from sdim._pauli_rows import _pack, _state_type, _unpack, generators, rows_after, run_rows
from sdim._pauli_run import PADDING, PauliRun, _qubit_tables
from sdim._pauli_string import PauliString
from tests.test_pauli_run import ONE, TWO, random_circuit

DIMENSIONS = (2, 3, 5, 65537, 2147483629)
needs_native = pytest.mark.skipif(_backend._native() is None, reason="sdim._native is not in use")


def layered_circuit(rng, n, q, layers):
    """Rows of one and of many operations, with annotations between them."""
    c = Circuit(n, q)
    for _ in range(layers):
        kind = rng.integers(4)
        if kind == 0 and n > 1:
            order = rng.permutation(n)[: n // 2 * 2].tolist()
            c.add_gates(TWO[rng.integers(len(TWO))], order[::2], order[1::2])
        elif kind == 1:
            qudits = rng.integers(n, size=rng.integers(1, 2 * n + 1)).tolist()
            c.add_gates(ONE[rng.integers(len(ONE) - 1)], qudits)
        elif kind == 2:
            c.add_gate("TICK")
        else:
            for _ in range(int(rng.integers(1, 20))):
                a = int(rng.integers(n))
                if n > 1 and rng.random() < 0.4:
                    c.add_gate(TWO[rng.integers(len(TWO))], a, int((a + rng.integers(1, n)) % n))
                elif rng.random() < 0.1:
                    c.add_gate("MUL", a, a=int(rng.integers(1, q)))
                else:
                    c.add_gate(ONE[rng.integers(len(ONE) - 1)], a)
    return c


def by_arrays(circuit, monkeypatch):
    """The PauliRun that the code before sdim._pauli_direct makes."""
    with monkeypatch.context() as patch:
        patch.setattr(_pauli_run, "store_words", lambda *args: None)
        return PauliRun(circuit)


def draw_state(rng, n, q):
    if q == 2:
        return rng.integers(4, size=n).astype(np.uint8)
    return rng.integers(q, size=(n, 2)).astype(np.uint32)


@needs_native
@pytest.mark.parametrize("q", DIMENSIONS)
def test_words_and_single_strings_equal_the_longer_way(q, monkeypatch):
    rng = np.random.default_rng(q)
    for trial in range(40):
        n = int(rng.choice([1, 2, 5, 70]))
        c = layered_circuit(rng, n, q, int(rng.integers(0, 30))) if trial % 2 else random_circuit(rng, n, q, 100)
        made = _pauli_direct.store_words(c, n, q)
        old, new = by_arrays(c, monkeypatch), PauliRun(c)
        assert made is not None and new.count == old.count
        assert np.array_equal(new.words[:new.count], old.words[:old.count])
        assert len(new.words) >= new.count + PADDING and not new.words[new.count:].any()
        for name in ("last", "scalars"):
            ours, theirs = getattr(new, name), getattr(old, name)
            assert (ours is None and theirs is None) or (ours.dtype == theirs.dtype and np.array_equal(ours, theirs))
        for inverse in (False, True):
            state = draw_state(rng, n, q)
            expected = state.copy()
            phase = old.run(expected, inverse=inverse)
            start = state.copy()
            assert string_through(c, state, inverse=inverse) == phase and np.array_equal(state, expected)
            if q == 2:
                # Y = i X Z, so each Y in front takes one i out of the phase.
                signs = (phase + np.count_nonzero(start == 3) - np.count_nonzero(expected == 3)) % 4
                assert string_through(c, start, inverse=inverse, letters=True) == signs
                assert signs % 2 == 0 and np.array_equal(start, expected)


@needs_native
@pytest.mark.parametrize("q", (2, 3, 65537))
def test_a_string_longer_than_the_cache(q, monkeypatch):
    # The prefetches start at 2^18 qubits and 2^15 qudits.  At q > 2 the words come in blocks of 2048.
    n = 300000 if q == 2 else 40000
    rng = np.random.default_rng(q)
    a = rng.integers(n, size=5000)
    b = (a + rng.integers(1, n, size=5000)) % n
    c = Circuit(n, q)
    c.add_gates("H", a.tolist())
    for i, j in zip(a.tolist(), b.tolist()):
        c.add_gate("CNOT", i, j)
        c.add_gate("P", j)
    old = by_arrays(c, monkeypatch)
    for inverse in (False, True):
        state = draw_state(rng, n, q)
        expected = state.copy()
        phase = old.run(expected, inverse=inverse)
        assert string_through(c, state, inverse=inverse) == phase and np.array_equal(state, expected)


def old_tiles(module, run, x, z, phase, inverse):
    """run_rows with the kernels of pauli_rows.cpp."""
    if run.dimension == 2:
        table = _qubit_tables()[4 if inverse else 3]
        module.pauli_rows_qubits(run.words, run.count, run.last, table, x, z, phase, 0, len(phase), inverse, "scalar")
    else:
        module.pauli_rows_qudits(run.words, run.count, run.scalars, x, z, phase, run.dimension, 0, len(phase), inverse,
                                 "scalar")


def draw_rows(rng, count, n, q):
    if q > 2:
        return (*rng.integers(q, size=(2, count, n), dtype=_state_type(q)), rng.integers(q, size=count))
    x, z = rng.integers(2 ** 64, size=(2, count, (n + 63) // 64), dtype=np.uint64)
    if n % 64:
        x[:, -1] &= np.uint64(2 ** (n % 64) - 1)
        z[:, -1] &= np.uint64(2 ** (n % 64) - 1)
    return x.copy(), z.copy(), rng.integers(4, size=count).astype(np.uint8)


def weyl_phases(x, z, phase, n, q):
    """The phases in front of the Weyl operators, from the definition."""
    if q == 2:
        return PauliString(*(_unpack(part, n) for part in (x, z)), 2, phase).weyl_phase
    sums = [sum(a * b for a, b in zip(*rows)) for rows in zip(x.tolist(), z.tolist())]
    return np.array([(k - s * (q + 1) // 2) % q for k, s in zip(phase.tolist(), sums)])


@needs_native
@pytest.mark.parametrize("q", (2, 3, 5, 127, 131, 32749, 32771, 2147483629))
def test_tiles_equal_the_older_kernel(q, monkeypatch):
    from sdim import _native

    rng = np.random.default_rng(q + 7)
    for n, gates, count in ((1, 30, 40), (7, 200, 33), (64, 900, 512), (511, 4000, 70), (513, 4000, 600),
                            (1100, 9000, 1030)):
        run = PauliRun(random_circuit(rng, n, q, gates) if n != 511 else layered_circuit(rng, n, q, 30))
        start = draw_rows(rng, count, n, q)
        for inverse in (False, True):
            expected = tuple(part.copy() for part in start)
            old_tiles(_native, run, *expected, inverse)
            for isa in _native.supported_isas():
                monkeypatch.setattr(_backend, "native_isa", lambda isa=isa: isa)
                found = tuple(part.copy() for part in start)
                letters = np.full(count, -1, dtype=np.int64)
                assert run_rows(run, *found, inverse=inverse, threads=1 + (isa == "scalar"), letters=letters)
                assert np.array_equal(letters, weyl_phases(*found, n, q))
                assert all(np.array_equal(a, b) for a, b in zip(found, expected)), (n, isa, inverse)


@needs_native
def test_rows_of_a_few_words_and_of_more(monkeypatch):
    # Rows of up to six words go through the tiles in another way than longer ones.
    from sdim import _native

    rng = np.random.default_rng(3)
    for n in (1, 63, 64, 65, 129, 320, 383, 384, 385, 449):
        run = PauliRun(random_circuit(rng, n, 2, 300))
        for count in (1, 2, 63, 64, 65, 128, 511, 512, 513, 577, 1100):
            start = draw_rows(rng, count, n, 2)
            inverse = bool(rng.integers(2))
            expected = tuple(part.copy() for part in start)
            old_tiles(_native, run, *expected, inverse)
            for isa in _native.supported_isas():
                found = tuple(part.copy() for part in start)
                letters = np.full(count, -1, dtype=np.int64)
                first = int(rng.integers(count))
                for part in ((first, count), (0, first)):
                    _native.pauli_tiles_qubits(run.words, run.count, run.last, *found, *part, inverse, 0, isa, letters)
                assert all(np.array_equal(a, b) for a, b in zip(found, expected)), (n, count, isa)
                assert np.array_equal(letters, weyl_phases(*found, n, 2))
        for kind in "XZ":
            for isa in _native.supported_isas():
                monkeypatch.setattr(_backend, "native_isa", lambda isa=isa: isa)
                unit = np.zeros((n, n), np.uint8)
                np.fill_diagonal(unit, 1)
                x, z = np.zeros((2, n, (n + 63) // 64), np.uint64)
                _pack(unit, x if kind == "X" else z)
                expected = x, z, np.zeros(n, np.uint8)
                old_tiles(_native, run, *expected, False)
                assert all(np.array_equal(a, b) for a, b in zip(generators(run, kind), expected)), (n, kind, isa)


@needs_native
def test_arguments_of_another_type_or_order_are_refused():
    from sdim import _native

    run = PauliRun(layered_circuit(np.random.default_rng(1), 70, 2, 4))
    x, z, phase = np.zeros((70, 2), np.uint64), np.zeros((70, 2), np.uint64), np.zeros(70, np.uint8)
    good = [run.words, run.count, run.last, x, z, phase, 0, 70, False, 0, "scalar", np.empty(0, np.int64)]
    fixed = x.copy()
    fixed.flags.writeable = False
    for at, value in ((0, run.words.astype(np.int64)), (0, run.words.astype(">u8")), (0, run.words.tolist()), (0, None),
                      (0, run.words[::2]), (0, run.words[None]), (2, run.last.astype(bool)), (3, fixed),
                      (3, np.asfortranarray(x)), (3, x.astype(np.float64)), (3, x[:, 0].copy()), (3, "x"),
                      (5, phase.astype(np.uint64))):
        with pytest.raises(TypeError, match="incompatible function arguments"):
            _native.pauli_tiles_qubits(*(value if k == at else part for k, part in enumerate(good)))
    run.words.flags.writeable = False           # only the arrays that a call writes have to be writable
    _native.pauli_tiles_qubits(*good)


@needs_native
def test_bits_and_letters_of_one_string():
    from sdim import _native

    rng = np.random.default_rng(8)
    for n in (*range(1, 20), 63, 64, 65, 127, 128, 129, 1000):
        state = rng.integers(4, size=n, dtype=np.uint8)
        made = np.full((2, (n + 63) // 64), 7, np.uint64)
        assert _native.pauli_bits_of_states(state, made) == np.count_nonzero(state == 3)
        expected = np.empty_like(made)
        _pack(state & 1, expected[0])
        _pack(state >> 1, expected[1])
        assert np.array_equal(made, expected)
        found = np.full(n, 9, np.uint8)
        _native.pauli_bits_states(made[0], made[1], found)
        assert np.array_equal(found, state)
        with pytest.raises(ValueError):
            _native.pauli_bits_states(made[0], np.zeros(len(made[1]) + 1, np.uint64), found)
        with pytest.raises(ValueError):
            _native.pauli_bits_of_states(state, np.zeros((3, made.shape[1]), np.uint64))


@needs_native
@pytest.mark.parametrize("q", (5, 127, 32749, 2147483629))
def test_sums_of_the_largest_digits(q, monkeypatch):
    # The products x z = (q - 1)^2 of more qudits than one block of a sum holds.
    from sdim import _native

    n = 2 ** 17 + 70
    c = Circuit(n, q)
    c.add_gates("P", list(range(n)))
    c.add_gates("H", list(range(0, n, 3)))
    run = PauliRun(c)
    x = np.full((3, n), q - 1, dtype=_state_type(q))
    z, phase = x.copy(), np.full(3, q - 1, dtype=np.int64)
    expected = x.copy(), z.copy(), phase.copy()
    old_tiles(_native, run, *expected, False)
    for isa in _native.supported_isas():
        monkeypatch.setattr(_backend, "native_isa", lambda isa=isa: isa)
        found = x.copy(), z.copy(), phase.copy()
        run_rows(run, *found)
        assert all(np.array_equal(a, b) for a, b in zip(found, expected)), isa


@pytest.mark.parametrize("native", (False, pytest.param(True, marks=needs_native)))
@pytest.mark.parametrize("q", DIMENSIONS)
def test_generators_are_the_strings_of_one_qudit(q, native, monkeypatch):
    rng = np.random.default_rng(q + 3)
    for n in (1, 5, 40, 600) if native else (1, 5, 40):
        run = PauliRun(random_circuit(rng, n, q, 8 * n), backend="auto" if native else "numba")
        for kind in "XZ":
            for inverse in (False, True):
                eye = np.eye(n, dtype=np.uint8)
                if q == 2:
                    eye = np.packbits(np.pad(eye, ((0, 0), (0, -n % 64))), axis=1, bitorder="little").view("<u8")
                eye = eye.astype(_state_type(q))
                x, z = (eye, 0 * eye) if kind == "X" else (0 * eye, eye)
                phase = np.zeros(n, dtype=np.uint8 if q == 2 else np.int64)
                run_rows(run, x, z, phase, inverse=inverse)
                for threads in (1, 2):
                    found = generators(run, kind, inverse=inverse, threads=threads)
                    for a, b in zip(found, (x, z, phase), strict=True):
                        assert a.dtype == b.dtype and np.array_equal(a, b)


@pytest.mark.parametrize("q", (2, 3, 5))
def test_strings_and_tableaus_equal_matrices(q):
    rng = np.random.default_rng(q)
    n = 2
    for _ in range(6):
        c = random_circuit(rng, n, q, 12)
        tableau = CliffordTableau.from_circuit(c)
        for _ in range(3):
            p = PauliString.random(n, q, rng=rng)
            image = p.after(c)
            assert image == tableau(p) == p.after(PauliRun(c)) and image.before(c) == p
            # The spectrum is that of the string, and products go to products.
            r = PauliString.random(n, q, rng=rng)
            assert (p * r).after(c) == image * r.after(c)
        for k in range(n):
            left = c_matrix(c, q) @ tableau_input(k, n, q).to_unitary_matrix(endian="big")
            right = tableau.z_output(k).to_unitary_matrix(endian="big") @ c_matrix(c, q)
            assert np.allclose(left, right)


def tableau_input(k, n, q):
    return PauliString.from_factors({k: (0, 1)}, q, n)


def c_matrix(circuit, q):
    """The unitary of a circuit on two qudits up to a phase, qudit 0 first."""
    w = np.exp(2j * np.pi / q)
    k = np.arange(q)
    x, z = np.roll(np.eye(q), 1, axis=0), np.diag(w ** k)
    h = w ** np.outer(k, k) / np.sqrt(q)
    p = np.diag(1j ** k if q == 2 else w ** (k * (k - 1) // 2))
    a, b = np.divmod(np.arange(q * q), q)
    cz = np.diag(w ** (a * b))

    def permutation(target):
        m = np.zeros((q * q, q * q))
        m[target, np.arange(q * q)] = 1
        return m
    one = {"I": np.eye(q), "X": x, "Z": z, "H": h, "P": p}
    two = {"CNOT": permutation(a * q + (a + b) % q), "CZ": cz, "SWAP": permutation(b * q + a)}
    total = np.eye(q * q, dtype=complex)
    swap = two["SWAP"]
    for op in circuit.operations:
        name = op.name.removesuffix("_INV")
        if name == "MUL":
            gate = np.zeros((q, q))
            gate[k * op.params["a"] % q, k] = 1
        else:
            gate = one[name] if name in one else two[name]
        if name in two:
            gate = gate if op.qudit_index == 0 else swap @ gate @ swap
        else:
            gate = np.kron(gate, np.eye(q)) if op.qudit_index == 0 else np.kron(np.eye(q), gate)
        total = (gate.conj().T if op.name.endswith("_INV") else gate) @ total
    return total


@pytest.mark.parametrize("q", (2, 3, 65537))
def test_what_the_extension_leaves_to_python(q):
    # Negative indices count from the end, as in the longer way.
    c = Circuit(4, q)
    c.add_gates("H", [0, 1])
    c.add_gate("CNOT", 1, 3)
    plain = PauliString.random(4, q, rng=1).after(c)
    odd = Circuit(4, q)
    odd.add_gates("H", [0, 1])
    odd.add_gate("CNOT", -3, -1)
    assert PauliString.random(4, q, rng=1).after(odd) == plain
    for name, operands, message in (("M", (0,), "only go through Clifford gates"), ("CNOT", (1, 1), "acts on qudit"),
                                    ("H", (4,), "acts on qudit")):
        bad = Circuit(4, q)
        bad.add_gate("H", 0)
        try:
            bad.add_gate(name, *operands)
        except (ValueError, IndexError):
            continue
        with pytest.raises(ValueError, match=message):
            PauliString.identity(4, q).after(bad)
        with pytest.raises(ValueError, match=message):
            PauliRun(bad)
    with pytest.raises(ValueError, match="does not act on strings"):
        PauliString.identity(3, q).after(c)
    with pytest.raises(ValueError, match="does not act on strings"):
        PauliString.identity(4, 7).after(c)


@needs_native
def test_arrays_that_do_not_belong_together_are_refused_before_any_write():
    from sdim import _native

    c = Circuit(3, 2)
    c.add_gate("H", 0)
    c.add_gate("CNOT", 0, 1)
    run = PauliRun(c)
    none = np.empty(0, np.int64)
    x, z, phase = np.ones((3, 1), np.uint64), np.ones((3, 1), np.uint64), np.ones(3, np.uint8)
    good = [run.words, run.count, run.last, x, z, phase, 0, 3, False, 0, "scalar", none]
    for at, value in ((1, run.count + 1), (1, -1), (3, x[:2]), (4, np.ones((3, 2), np.uint64)), (6, -1), (7, 4),
                      (9, 3), (10, "nothing"), (11, np.empty(2, np.int64))):
        with pytest.raises(ValueError):
            _native.pauli_tiles_qubits(*(value if k == at else part for k, part in enumerate(good)))
    four = np.ones((4, 1), np.uint64), np.ones((4, 1), np.uint64), np.ones(4, np.uint8)
    with pytest.raises(ValueError):         # four generators of three qubits
        _native.pauli_tiles_qubits(*good[:3], *four, 0, 4, False, 2, "scalar", none)
    assert all((part == 1).all() for part in (x, z, phase, *four))
    with pytest.raises(ValueError, match="0, 1, 2 or 3"):
        string_through(c, np.array([0, 4, 0], dtype=np.uint8))
    with pytest.raises(ValueError, match="reduced mod q"):
        string_through(Circuit(1, 3), np.array([[3, 0]], dtype=np.uint32))
    with pytest.raises(ValueError):         # a word that names qutrit 5 of 3
        _native.pauli_trit_words(np.array([5 << 4] + [0] * 16, dtype=np.uint64), 1, np.zeros((0, 2), np.int64),
                                 np.empty(17, np.uint64), np.empty(3, np.uint16), np.empty(3, np.int32))
    fives = PauliRun(Circuit(3, 5))
    x, z, phase = np.ones((3, 3), np.uint8), np.ones((3, 3), np.uint8), np.ones(3, np.int64)
    good = [fives.words, 0, fives.scalars, x, z, phase, 5, 0, 3, False, 0, "scalar", none]
    for at, value in ((1, 1), (1, -1), (3, x[:2]), (4, np.ones((3, 4), np.uint8)), (6, 2), (6, 128), (7, -1), (8, 4),
                      (10, 3), (11, "nothing"), (12, np.empty(2, np.int64))):
        with pytest.raises(ValueError):
            _native.pauli_tiles_digits(*(value if k == at else part for k, part in enumerate(good)))
    with pytest.raises(ValueError):         # four generators of three qudits
        _native.pauli_tiles_digits(*good[:3], *(np.ones((4, 3), np.uint8) for _ in "xz"), np.ones(4, np.int64), 5, 0, 4,
                                   False, 1, "scalar", none)
    assert all((part == 1).all() for part in (x, z, phase))
    with pytest.raises(ValueError, match="kind"):
        generators(run, "Y")


@pytest.mark.parametrize("q", (2, 3))
def test_an_array_of_strings_equals_its_strings(q):
    rng = np.random.default_rng(q)
    c = random_circuit(rng, 70, q, 900)
    many = PauliString.random(70, q, (5,), rng=rng)
    there = many.after(c)
    assert there == PauliString.stack([p.after(c) for p in many]) and there.before(c) == many
    square = PauliString.random(70, q, (2, 3), rng=rng)
    assert square.after(c).row((1, 2)) == square.row((1, 2)).after(c)


@needs_native
@pytest.mark.parametrize("q", (2, 3))
def test_appends_and_signals_during_a_long_read(q):
    # The store is read without the GIL.  Another thread's appends go elsewhere, and Ctrl-C ends the call.
    import signal
    import threading

    n, rows = 1000, 300000
    c = Circuit(n, q)
    a = (np.arange(8 * rows) * 7 % n).tolist()
    c.add_gates("H", a)
    c.add_gates("CNOT", a, [(v + 1) % n for v in a])
    state = draw_state(np.random.default_rng(1), n, q)
    expected = state.copy()
    phase = PauliRun(c).run(expected)
    stop = threading.Event()

    def append():
        while not stop.is_set():
            c.add_gate("I", 0)
    thread = threading.Thread(target=append)
    thread.start()
    try:
        for _ in range(20):
            found = state.copy()
            assert string_through(c, found) == phase and np.array_equal(found, expected)
            assert PauliRun(c).count > 0
    finally:
        stop.set()
        thread.join()
    if hasattr(signal, "setitimer"):
        def interrupt(*_):
            raise KeyboardInterrupt
        old = signal.signal(signal.SIGALRM, interrupt)
        try:
            signal.setitimer(signal.ITIMER_REAL, 0.02)
            with pytest.raises(KeyboardInterrupt):
                for _ in range(1000):
                    string_through(c, state)
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, old)


def plain_of(strings):
    return PauliString(strings.x, strings.z, strings.dimension, strings.phase)


@pytest.mark.parametrize("q", (2, 3, 5, 65537))
def test_tableaus_know_their_letter_signs(q):
    n = 40
    tableau = CliffordTableau.from_circuit(random_circuit(np.random.default_rng(q), n, q, 400))
    for part in (tableau.xs, tableau.zs):
        assert np.array_equal(part.weyl_phase, plain_of(part).weyl_phase)


@pytest.mark.parametrize("q", (2, 3, 5, 65537, 2147483629))
def test_strings_made_from_moved_ones_have_their_own_signs(q):
    n, rng = 9, np.random.default_rng(q)
    circuit = random_circuit(rng, n, q, 90)
    many = PauliString.random(n, q, (12,), rng=rng)
    tableau = CliffordTableau.from_circuit(circuit)
    order = 4 if q == 2 else q
    for moved in (many.after(circuit), many.row(3).after(circuit), many.before(circuit), tableau.xs, tableau.zs):
        shifts = np.arange(moved.shape[0]) % order if moved.shape else 1
        made = [moved, *(moved.times_phase(k) for k in (0, 1, 2, -1)), moved.times_phase(shifts),
                moved.times_phase(1).times_phase(-1), moved.times_phase(np.arange(3).reshape(3, *[1] * len(moved.shape))),
                moved ** 2, moved ** -1, moved.inverse(), moved * moved, moved + moved]
        if q == 2:
            made += [-moved, -(-moved)]
        if moved.shape:
            made += [moved.row(2), moved.row(slice(1, 7, 2)), moved.row(2).times_phase(1),
                     moved.times_phase(1).row(slice(2, 5)), *moved]
        for one in made:
            for same in (one, copy.copy(one), copy.deepcopy(one), pickle.loads(pickle.dumps(one))):
                plain = plain_of(same)
                assert np.array_equal(same.weyl_phase, plain.weyl_phase)
                assert np.array_equal(same.sign, plain.sign)
                assert str(same) == str(plain) and same == plain
    given = tableau.to_stabilizers().times_phase(2 if q == 2 else 1)
    for made in (CliffordTableau.from_stabilizers(given), tableau.inverse(), tableau.then(tableau)):
        for part in (made.xs, made.zs):
            assert np.array_equal(part.weyl_phase, plain_of(part).weyl_phase)


def test_minus_a_moved_string():
    circuit = Circuit(1, 2)
    circuit.add_gate("H", 0)
    moved = PauliString([0], [1]).after(circuit)
    assert (str(moved), str(-moved), (-moved).sign) == ("+X", "-X", -1)


@needs_native
def test_the_tables_of_the_extension_are_those_of_python():
    for a, b in zip(_qubit_tables(), _pauli_run._make_qubit_tables(), strict=True):
        assert a.dtype == b.dtype and np.array_equal(a, b) and not a.flags.writeable


@pytest.mark.parametrize("q", (2, 3, 5, 65537))
@pytest.mark.parametrize("shape", ((), (1,), (4,), (2, 3), (0,)))
def test_moved_strings_stay_packed_and_equal_int64_strings(q, shape):
    rng = np.random.default_rng(q)
    n = 70
    c = random_circuit(rng, n, q, 300)
    top = 4 if q == 2 else q
    strings = PauliString(rng.integers(0, q, (*shape, n)), rng.integers(0, q, (*shape, n)), q,
                          rng.integers(0, top, shape))
    run = PauliRun(c)
    for circuit in (c, run):
        for moved, back in ((strings.after(circuit), "before"), (strings.before(circuit), "after")):
            assert moved._ints is None and moved.shape == shape
            again = getattr(moved, back)(circuit)
            assert moved._ints is None and again._ints is None
            assert again == strings and strings == again
            plain = PauliString(moved.x.copy(), moved.z.copy(), q, moved.phase.copy())
            assert np.array_equal(moved.weyl_phase, plain.weyl_phase) and np.shape(moved.weyl_phase) == shape
            assert moved == plain and moved.x.dtype == moved.z.dtype == np.int64
            assert not moved.x.flags.writeable
            if shape:
                fresh = strings.after(circuit)
                for index in (slice(None, None, -2), slice(1)) + (((1, 2),) if shape == (2, 3) else ()):
                    part = fresh.row(index)
                    assert part._ints is None and part == strings.row(index).after(circuit)
                    assert np.array_equal(part.weyl_phase, plain_of(part).weyl_phase)
                    assert part.before(circuit) == strings.row(index)
    if q > 2:
        other = PauliString._of_words(*strings._as_words(), strings.phase, n, 7 if q == 5 else 5)
        assert other != strings


@pytest.mark.parametrize("q", (2, 3))
def test_circuits_that_do_not_fit_a_string_are_refused(q):
    single = PauliString(np.ones(4, dtype=np.int64), np.zeros(4, dtype=np.int64), q)
    for circuit in (Circuit(5, q), Circuit(4, 5), PauliRun(Circuit(3, q))):
        with pytest.raises(ValueError, match="does not act on strings"):
            single.after(circuit)


def test_first_generators_and_string_import_nothing():
    """An import inside a call holds a lock that a child of a fork at that moment never gets."""
    code = """
import builtins
from sdim._pauli_rows import generators, through_once
from sdim._pauli_run import PauliRun
from sdim._backend import backend
from sdim.stim_io import from_stim
import numpy as np
backend()
circuit, read = from_stim("H 0\\nCX 0 1"), from_stim("H 0\\nCX 0 1")
read.operations
row, asked, usual = np.zeros(1, np.uint64), [], builtins.__import__
builtins.__import__ = lambda name, *args: asked.append((name, args[2:])) or usual(name, *args)
for c in (circuit, read):
    generators(PauliRun(c))
    through_once(c, row, row, 0, False)
builtins.__import__ = usual
print([a for a in asked if "_pauli" in str(a)])
"""
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60)
    assert (done.returncode, done.stdout.strip()) == (0, "[]"), done.stderr


@needs_native
@pytest.mark.parametrize("n, q", [(40, 2), (600, 2), (130, 3), (300, 3), (70, 65537), (100, 65537)])
def test_a_tableau_in_one_piece_of_memory(n, q):
    """The arrays of both kinds are one block at some of these sizes."""
    run = PauliRun(layered_circuit(np.random.default_rng(n), n, q, 6))
    tableau, eye, none = CliffordTableau.from_circuit(run), np.eye(n, dtype=np.int64), np.zeros((n, n), dtype=np.int64)
    for images, start in ((tableau.xs, (eye, none)), (tableau.zs, (none, eye))):
        x, z, phase = rows_after(run, *start)
        assert np.array_equal(images.x, x) and np.array_equal(images.z, z) and np.array_equal(images.phase, phase)
    for kind in "XZ":
        x, z, _ = generators(run, kind)
        assert not np.shares_memory(x, z) and x.flags.c_contiguous and z.flags.writeable
    assert copy.deepcopy(tableau) == tableau == pickle.loads(pickle.dumps(tableau))
