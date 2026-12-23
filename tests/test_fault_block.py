"""The fault blocks of native/src/fault_block.hpp against a walk in Python, a matrix product and the law of the noise."""

import itertools
import math

import numpy as np
import pytest

from sdim import Circuit, _backend, magic
from sdim._fault_block import fault_gates, matrix_columns, skip_tables
from sdim.dem import _BlockStream

native = _backend._native()
if native is None or not hasattr(native, "FaultWalk"):
    pytest.skip("needs the C++ extension", allow_module_level=True)

PRIMES = [2, 3, 5, 7, 65537, 2147483629]
SHOTS = 256
MASK = (1 << 64) - 1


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


def draw(gates, matrix, states):
    """(rows as digits, the states after) of blocks, from the extension."""
    d = gates.dimension
    walk = native.FaultWalk(gates.walk, matrix_columns(matrix, d), skip_tables())
    after = np.zeros_like(states)
    if d != 2:
        out = np.full((len(states), len(matrix), SHOTS), 7, dtype=np.uint32)
        walk.blocks(states, out, after)
        return out.astype(np.int64), after
    out = np.full((len(states), len(matrix), 4), 7, dtype=np.uint64)
    walk.blocks(states, out, after)
    bits = (out[..., None] >> np.arange(64, dtype=np.uint64)) & np.uint64(1)
    return bits.reshape(len(states), len(matrix), SHOTS).astype(np.int64), after


def states_of(seed, count, first=0):
    return _BlockStream(seed).states(first, count)


class Stream:
    """xoshiro256** in Python integers."""

    def __init__(self, state):
        self.s = [int(x) for x in state]

    def __call__(self):
        s = self.s
        x = s[1] * 5 & MASK
        out = ((x << 7 | x >> 57) & MASK) * 9 & MASK
        t = s[1] << 17 & MASK
        s[2] ^= s[0]
        s[3] ^= s[1]
        s[1] ^= s[2]
        s[0] ^= s[3]
        s[2] ^= t
        s[3] = (s[3] << 45 | s[3] >> 19) & MASK
        return out


def below(n, words):
    """A number below n from the next 32-bit word, by Lemire's method."""
    while True:
        prod = next(words) * n
        if prod % (1 << 32) >= (1 << 32) % n:
            return prod >> 32


def halves(stream):
    while True:
        r = stream()
        yield r >> 32
        yield r & 0xFFFFFFFF


def highs(stream):
    while True:
        yield stream() >> 32


def python_block(gates, state):
    """The coefficient of each unit fault in each shot, as fault_block.hpp describes the draws."""
    d, p, first, count, index, ends, log_keep, shape, keep, alias, coefficient = gates.walk
    stream = Stream(state)
    out = np.zeros((gates.num_unit_faults, SHOTS), dtype=np.int64)
    shape = shape.reshape(-1, 2)
    slots = np.r_[0, np.cumsum(shape[:, 0])]
    offsets = np.r_[0, np.cumsum(shape[:, 0] * shape[:, 1])]

    def skip(r, lk):
        t = r >> 11
        n = 2 * t + 1 if t < 1 << 52 else 2 * (t + (t & 1))
        # -ln(n / 2**54) / -lk. The tests below do not come near an integer, where the last bit would count.
        return 1 << 60 if n == 0 else math.floor(math.log(n / 2 ** 54) / lk)

    def fire(i, s, free):
        a, k = first[i], int(count[i])
        t = index[i]
        if t >= 0:
            n = int(shape[t, 0])
            row = 0
            if n > 1:
                row = below(n, highs(stream))
                if stream() >= int(keep[slots[t] + row]):
                    row = int(alias[slots[t] + row])
            out[a:a + k, s] += coefficient[offsets[t] + row * k:offsets[t] + (row + 1) * k]
        elif d == 2:
            out[a:a + k, s] += [free >> j & 1 for j in range(k)]
        else:
            words = halves(stream)
            out[a:a + k, s] += [below(d, words) for _ in range(k)]

    n_live = int(ends[-1]) if len(ends) else 0
    for i in range(n_live, len(p)):
        if index[i] < 0 and d == 2:
            for u in range(first[i], first[i] + count[i]):
                for w in range(4):
                    r = stream()
                    out[u, 64 * w:64 * w + 64] += [r >> j & 1 for j in range(64)]
        else:
            for s in range(SHOTS):
                fire(i, s, 0)
    start = 0
    for end, lk in zip(ends.tolist(), log_keep.tolist()):
        size, pmax = end - start, max(p[start:end])
        pos = skip(stream(), lk)
        while pos < size * SHOTS:
            s, i = pos // size, start + pos % size
            fires = p[i] >= pmax or ((stream() >> 11) + 0.5) / 2 ** 53 * pmax < p[i]
            r = stream()
            pos += 1 + skip(r, lk)
            if fires:
                fire(i, s, r)
        start = end
    return out % d, stream.s


@pytest.mark.parametrize("d", PRIMES)
def test_blocks_equal_the_walk_in_python(d):
    for seed in range(4):
        gates = fault_gates(noisy(d, np.random.default_rng(seed)))
        states = states_of(seed, 3)
        rows, after = draw(gates, np.eye(gates.num_unit_faults, dtype=np.int64), states)
        for c in range(3):
            want, end = python_block(gates, states[c])
            assert np.array_equal(rows[c], want)
            assert after[c].tolist() == end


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
    faults, _ = draw(gates, np.eye(2 * rank, dtype=np.int64), states_of(4, 800))
    shots = 800 * SHOTS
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
    assert (np.abs(per_shot - 800 * p) < 5.5 * math.sqrt(800 * p) + 1).all()


@pytest.mark.parametrize("d", [2, 3])
def test_law_of_a_table_and_of_class_keys(d):
    table = {"X": 0.1, "XZ": 0.05}
    c = Circuit(1, d)
    c.add_gate("N1", 0, pauli_probs=table)
    gates = fault_gates(c)
    faults, _ = draw(gates, np.eye(2, dtype=np.int64), states_of(8, 800))
    shots = 800 * SHOTS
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
