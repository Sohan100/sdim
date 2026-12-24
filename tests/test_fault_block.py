"""
The fault blocks of native/src/fault_block.hpp against the walk in Python, a matrix product and the law of the noise.

Without the extension the walk in Python has to pass the same tests on its own.
"""

import itertools
import math

import numpy as np
import pytest

from sdim import Circuit, _backend, magic
from sdim._fault_block import fault_gates, matrix_columns, python_block, skip_tables
from sdim.dem import _BlockStream

native = _backend._native()
needs_extension = pytest.mark.skipif(native is None, reason="needs the C++ extension")

PRIMES = [2, 3, 5, 7, 65537, 2147483629]
SHOTS = 256
BLOCKS = 800 if native is not None else 150  # for the laws


def noisy(d, rng, gates=30, qudits=5):
    """A circuit with every channel, T gates between the noise and no order that makes them commute."""
    c = Circuit(qudits, d)
    probs = [0.0, 1e-4, 0.01, 0.013, 0.2, 0.45]
    for _ in range(gates):
        a, b = rng.choice(qudits, 2, replace=False).tolist()
        kind = int(rng.integers(8))
        if kind == 0:
            c.add_gate("H", a)
            c.add_gate("T", a)
        elif kind == 1:
            c.add_gate("N2", a, b, prob=float(rng.choice(probs)))
        elif kind == 2:
            c.add_gate("N1", a, pauli_probs={"X": 0.05, "Z": 0.02, "XZ": 0.11})
        elif kind == 3:
            c.add_gate("N2", a, b, pauli_probs={"X,Z": 0.2, "I,XZ": 0.03})
        elif kind == 7:
            c.add_gate("N1", a, pauli_probs={"X*": 0.02, "Z*": 0.01, "X*Z*": 0.004})
        else:
            c.add_gate("N1", a, noise_channel="dfp"[kind - 4], prob=float(rng.choice(probs)))
    c.add_gate("N1", 0, noise_channel="d", prob=1 - 1 / d ** 2)  # in every shot
    c.add_gate("M", 0)
    return c


def digits(rows, d):
    """Rows of `FaultWalk` with one int64 per shot."""
    if d != 2:
        return rows.astype(np.int64)
    bits = (rows[..., None] >> np.arange(64, dtype=np.uint64)) & np.uint64(1)
    return bits.reshape(rows.shape[:-1] + (SHOTS,)).astype(np.int64)


def draw(gates, matrix, states):
    """(rows as digits, the states after) of blocks, from the extension or from Python without it."""
    d = gates.dimension
    columns = matrix_columns(matrix, d)
    if native is None:
        blocks = [python_block(gates.walk, columns, state) for state in states]
        return digits(np.array([rows for rows, _ in blocks]), d), np.array([after for _, after in blocks])
    after = np.zeros_like(states)
    out = np.full((len(states), len(matrix), 4 if d == 2 else SHOTS), 7, dtype=np.uint64 if d == 2 else np.uint32)
    native.FaultWalk(gates.walk, columns, skip_tables()).blocks(states, out, after)
    return digits(out, d), after


def states_of(seed, count, first=0):
    return _BlockStream(seed).states(first, count)


def assert_same_gates(circuit, tables):
    """`fault_gates` from the extension and from Python, array by array, and whether the extension read it."""
    calls = []

    class Counted:
        def __getattr__(self, name):
            return getattr(native, name)

        def fault_gates(self, *args):
            calls.append(native.fault_gates(*args))
            return calls[-1]

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(_backend, "_native", lambda: Counted())
        fast = fault_gates(circuit)
        patch.setattr(_backend, "_native", lambda: None)
        slow = fault_gates(circuit)
    assert len(calls) == 1 and (calls[0] is None) == tables
    assert fast.dimension == slow.dimension and fast.walk[0] == slow.walk[0] and len(fast.walk) == len(slow.walk)
    for a, b in zip((fast.instruction, fast.qudit, fast.kind) + fast.walk[1:],
                    (slow.instruction, slow.qudit, slow.kind) + slow.walk[1:]):
        assert a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()


@needs_extension
@pytest.mark.parametrize("d", PRIMES)
def test_gates_from_the_extension_equal_those_from_python(d):
    for seed in range(12):
        rng = np.random.default_rng(seed)
        assert_same_gates(noisy(d, rng), True)
        plain = Circuit(4, d)
        for _ in range(int(rng.integers(1, 60))):
            a, b = rng.choice(4, 2, replace=False).tolist()
            p = float(rng.choice([0.0, 1e-300, 1e-4, 1.1e-4, 0.01, 0.0113, 0.3, 1.0, rng.random()]))
            kind = int(rng.integers(6))
            if kind == 0:
                plain.add_gate("N2", a, b, prob=min(p, 0.5))
            elif kind == 1:
                plain.add_gate("N1", a, pauli_probs={"X*": 0.02, "Z*": 0.01, "X*Z*": 0.004})
            elif kind == 2:
                plain.add_gate("N2", a, b, pauli_probs={"X*,I": 0.02, "I,Z*": 0.01, "X*,Z*": 0.004})
            else:
                plain.add_gate("N1", a, noise_channel="dfp"[kind - 3], prob=min(p, 0.5))
            plain.add_gate("T" if seed % 2 else "H", b)
        plain.add_gate("M", 0)
        assert_same_gates(plain, False)
    empty = Circuit(1, d)
    empty.add_gate("M", 0)
    assert_same_gates(empty, False)


@needs_extension
@pytest.mark.parametrize("d", PRIMES)
def test_blocks_equal_the_walk_in_python(d):
    for seed in range(6):
        rng = np.random.default_rng(seed)
        gates = fault_gates(noisy(d, rng))
        n = gates.num_unit_faults
        states = states_of(seed, 3)
        for matrix in (np.eye(n, dtype=np.int64), rng.integers(0, d, (9, n)) * (rng.random((9, n)) < 0.3)):
            columns = matrix_columns(matrix, d)
            out = np.zeros((3, len(matrix), 4 if d == 2 else SHOTS), dtype=np.uint64 if d == 2 else np.uint32)
            after = np.zeros_like(states)
            native.FaultWalk(gates.walk, columns, skip_tables()).blocks(states, out, after)
            for c in range(3):
                rows, end = python_block(gates.walk, columns, states[c])
                assert rows.dtype == out.dtype and end.dtype == after.dtype
                assert np.array_equal(out[c], rows) and np.array_equal(after[c], end)


@pytest.mark.parametrize("d", PRIMES)
def test_rows_are_the_matrix_times_the_unit_faults(d):
    rng = np.random.default_rng(d)
    for seed in range(4):
        gates = fault_gates(noisy(d, rng, gates=60))
        n = gates.num_unit_faults
        states = states_of(seed, 4)
        faults, end = draw(gates, np.eye(n, dtype=np.int64), states)
        assert faults.any()
        for density in (0.0, 0.1, 1.0):
            matrix = rng.integers(0, d, (40, n)) * (rng.random((40, n)) < density)
            matrix[:, rng.random(n) < 0.3] = 0  # unit faults that no row reads
            rows, after = draw(gates, matrix, states)
            product = np.array([[[sum(int(m) * int(a) for m, a in zip(line, shot)) % d for shot in block.T[:40]]
                                 for line in matrix[:6]] for block in faults[:2]])
            assert np.array_equal(rows[:2, :6, :40], product)
            if d < 1 << 16:
                assert np.array_equal(rows, matrix @ faults % d)
            assert np.array_equal(after, end)


def test_a_block_depends_on_its_number_alone():
    gates = fault_gates(noisy(3, np.random.default_rng(1)))
    unit = np.eye(gates.num_unit_faults, dtype=np.int64)
    whole, after = draw(gates, unit, states_of(9, 8))
    part, end = draw(gates, unit, states_of(9, 3, first=5))
    assert np.array_equal(whole[5:], part) and np.array_equal(after[5:], end)


@pytest.mark.parametrize("d", [2, 3, 5])
@pytest.mark.parametrize("gate, params, rank", [
    ("N1", {"noise_channel": "d", "prob": 0.3}, 2), ("N1", {"noise_channel": "f", "prob": 0.3}, 1),
    ("N1", {"noise_channel": "p", "prob": 0.02}, 1), ("N2", {"prob": 0.4}, 4)])
def test_law_of_a_channel(d, gate, params, rank):
    c = Circuit(2, d)
    where = (0, 1) if gate == "N2" else (0,)
    c.add_gate(gate, *where, **params)
    c.add_gate(gate, *where, **{**params, "prob": params["prob"] * 0.95})  # in the same bin, with a second draw
    gates = fault_gates(c)
    assert gates.num_unit_faults == 2 * rank
    faults, _ = draw(gates, np.eye(2 * rank, dtype=np.int64), states_of(4, BLOCKS))
    shots = BLOCKS * SHOTS
    first = faults.transpose(1, 0, 2).reshape(2 * rank, -1)
    count = {}
    for g, p in ((0, params["prob"]), (1, params["prob"] * 0.95)):
        key = np.ravel_multi_index(first[g * rank:(g + 1) * rank], (d,) * rank)
        count[g] = key
        # The error is one of the d**rank - 1 others with probability p in all.
        want = np.full(d ** rank, p / (d ** rank - 1))
        want[0] = 1 - p
        seen = np.bincount(key, minlength=d ** rank)
        assert (np.abs(seen - shots * want) < 5.5 * np.sqrt(shots * want) + 1).all()
    both = np.mean((count[0] != 0) & (count[1] != 0))
    want = params["prob"] ** 2 * 0.95
    assert abs(both - want) < 5 * math.sqrt(want / shots)
    # No shot of a block is special.
    per_shot = (faults[:, :rank] != 0).any(1).sum(0)
    p = params["prob"]
    assert (np.abs(per_shot - BLOCKS * p) < 5.5 * math.sqrt(BLOCKS * p) + 1).all()


@pytest.mark.parametrize("d", [2, 3])
def test_law_of_a_table_and_of_class_keys(d):
    table = {"X": 0.1, "XZ": 0.05}
    c = Circuit(1, d)
    c.add_gate("N1", 0, pauli_probs=table)
    gates = fault_gates(c)
    faults, _ = draw(gates, np.eye(2, dtype=np.int64), states_of(8, BLOCKS))
    shots = BLOCKS * SHOTS
    for x, z in itertools.product(range(d), repeat=2):
        want = {(0, 0): 0.85, (1, 0): 0.1, (1, 1): 0.05}.get((x, z), 0.0)
        seen = ((faults[:, 0] == x) & (faults[:, 1] == z)).sum()
        assert abs(seen - shots * want) < 5 * math.sqrt(shots * want) if want else seen == 0


def test_unit_faults_have_the_order_of_the_fault_table():
    c = Circuit(2, 3)
    c.add_gate("N1", 1, noise_channel="d", prob=0.1)
    c.add_gate("H", 0)
    c.add_gate("N2", 1, 0, prob=0.1)
    c.add_gate("H", 0)
    c.add_gate("N1", 0, noise_channel="p", prob=0.1)
    c.add_gate("M", 0)
    c.add_gate("M", 1)
    c.add_gate("DETECTOR", expr="rec[-1]")
    c.add_gate("DETECTOR", expr="rec[-2]")
    gates = fault_gates(c)
    assert gates.instruction.tolist() == [0, 0, 2, 2, 2, 2, 4]
    assert gates.qudit.tolist() == [1, 1, 1, 1, 0, 0, 0]
    assert gates.kind.tolist() == [0, 1, 0, 1, 0, 1, 1]
    model = magic.model(c, merge=False)
    seen = list(zip(model.noise_instruction[model.fault_gate], model.fault_qudit, model.fault_kind))
    here = list(zip(gates.instruction, gates.qudit, gates.kind))
    assert len(seen) == 3 and seen == [u for u in here if u in seen]


def test_circuits_that_the_model_refuses_and_circuits_without_noise():
    c = Circuit(1, 2)
    c.add_gate("N1", 0, noise_channel="d", prob=0.1)
    for name in ("H", "T", "H", "T", "H", "T"):
        c.add_gate(name, 0)
    c.add_gate("M", 0)
    with pytest.raises(ValueError):
        magic.model(c)
    assert fault_gates(c).num_unit_faults == 2
    empty = Circuit(1, 3)
    empty.add_gate("M", 0)
    gates = fault_gates(empty)
    states = states_of(1, 2)
    rows, after = draw(gates, np.zeros((3, 0), dtype=np.int64), states)
    assert not rows.any() and np.array_equal(after, states)
    c = noisy(2, np.random.default_rng(3))
    n = fault_gates(c).num_unit_faults
    assert draw(fault_gates(c), np.zeros((0, n), dtype=np.int64), states)[0].shape == (2, 0, SHOTS)


@needs_extension
def test_arrays_that_do_not_fit_are_refused():
    gates = fault_gates(noisy(3, np.random.default_rng(5)))
    n = gates.num_unit_faults
    rows, ptr, row, value = matrix_columns(np.ones((2, n), dtype=np.int64), 3)
    good = (rows, ptr, row, value)
    native.FaultWalk(gates.walk, good, skip_tables())
    for bad in ((1, ptr, row, value), (rows, ptr[:-1], row, value), (rows, ptr, row - 1, value),
                (rows, ptr, row, value + 2), (rows, ptr[:-1], row[:-2], value[:-2])):
        with pytest.raises(ValueError):
            native.FaultWalk(gates.walk, bad, skip_tables())
    for place, wrong in ((0, 4), (1, gates.walk[1] + 1), (2, gates.walk[2] + n), (3, gates.walk[3] + 4),
                         (4, gates.walk[4] + 50), (6, -gates.walk[6]), (9, gates.walk[9] + 1000),
                         (10, gates.walk[10] + 3)):
        walk = list(gates.walk)
        walk[place] = wrong
        with pytest.raises(ValueError):
            native.FaultWalk(tuple(walk), good, skip_tables())
