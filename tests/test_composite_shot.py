"""The shot of a circuit object by the prime powers of q, against the same shot on a WeylTableau, and its tableau, column by column."""
import random
import signal
import threading
import time
from math import gcd

import numpy as np
import pytest

from sdim import Circuit, _backend
from sdim._circuit_core import composite_records, core_of_text, counted_records, held_of
from sdim._composite_shot import composite_shot
from sdim._prime_powers import prime_powers

pytestmark = pytest.mark.skipif(not _backend.native_available(), reason="needs the extension")

DIMENSIONS = [4, 6, 8, 9, 12, 15, 30, 36, 1000006, 2147483646]
ONE = ["X", "X_INV", "Z", "Z_INV", "H", "H_INV", "P", "P_INV"]
TWO = ["CNOT", "CNOT_INV", "CZ", "CZ_INV", "SWAP"]


def random_circuit(q, n, gates, rng, noise=True, tables=False):
    c = Circuit(n, q)
    repeat = [1, 1, 1] + [k for p, e in prime_powers(q) for k in range(p, min(q, 28), p) if e > 1]
    names = ONE + 3 * ["one"] + 3 * TWO[:2] + TWO + ["MUL", "M", "M", "M_X", "RESET", "MR", "TICK"] + noise * ["N1", "N1", "N2"]
    for _ in range(gates):
        name, a = rng.choice(names), rng.randrange(n)
        some = rng.sample(range(n), rng.randint(1, n))
        if name == "one":
            c.add_gate(rng.choice("HP"), some)
        elif name in ONE or name in ("M", "M_X", "RESET"):
            c.add_gate(name, some if rng.random() < .3 else a)
        elif name == "MR":
            c.add_gate("M", a)
            c.add_gate("RESET", a)
        elif name == "TICK":
            c.add_gate(name)
        elif name == "MUL":
            c.add_gate(name, a, a=next(k for k in iter(lambda: rng.randrange(1, q), None) if gcd(k, q) == 1))
        elif name == "N1":
            if tables:
                c.add_gate(name, a, pauli_probs={(1, 0): .4, (q - 1, 1): .3})
            else:
                c.add_gate(name, some, prob=rng.choice((.05, .4)), noise_channel=rng.choice("dfp"))
        elif n > 1:
            b = rng.choice([i for i in range(n) if i != a])
            if name == "N2":
                c.add_gate(name, a, b, prob=rng.choice((.05, .4)))
            else:
                for _ in range(rng.choice(repeat) if name != "SWAP" else 1):
                    c.add_gate(name, a, b)
    c.add_gate("M", list(range(n)))
    return c


def compare(c, seed):
    """How many errors, random and fixed outcomes the shot has."""
    held = held_of(c)
    got = composite_records(held.core, seed, held.objects)
    qudits, values, fixed = got.arrays()
    errors = got.errors()
    want, flags, _ = composite_shot(c, seed, errors)
    assert values.tolist() == want and fixed.tolist() == flags
    assert qudits.tolist() == [op.qudit_index for op in c.operations if op.gate_id in (14, 15, 16)]
    return np.array([len(errors), len(flags) - sum(flags), sum(flags)])


@pytest.mark.parametrize("tables", [False, True])
@pytest.mark.parametrize("q", DIMENSIONS)
def test_the_shot_is_that_of_the_tableau(q, tables):
    rng, total = random.Random(q + tables), np.zeros(3)
    for k in range(25):
        total += compare(random_circuit(q, 1 + k % 6, 40, rng, tables=tables), rng.getrandbits(64))
    assert (total > 25).all()


@pytest.mark.parametrize("q", DIMENSIONS)
def test_wider_shots(q):
    rng = random.Random(q)
    compare(random_circuit(q, 40, 150 if q < 1e6 else 60, rng), 7)


@pytest.mark.parametrize("q", [4, 8, 9])
def test_an_error_before_an_outcome_that_is_random_in_part(q):
    """
    The control is uniform and its copy to the power p is a multiple of p, so with X^x before the measurement the outcome is x
    mod p and random above it.  A shift added to the outcome of a shot without the error would be another allowed value.
    """
    p = prime_powers(q)[0][0]
    c = Circuit(2, q)
    c.add_gate("H", 0)
    for _ in range(p):
        c.add_gate("CNOT", 0, 1)
    c.add_gate("N1", 1, prob=1.0, noise_channel="f")
    c.add_gate("M", 1)
    c.add_gate("M", 0)
    held, seen = held_of(c), set()
    for seed in range(200):
        got = composite_records(held.core, seed)
        (_, x, _, _, _), = got.errors()
        _, (first, second), fixed = got.arrays()
        assert first % p == x % p and (first - x - p * second) % q == 0 and not fixed.any()
        assert composite_shot(c, seed, got.errors())[0] == [first, second]
        seen.add((x, int(first)))
    assert len(seen) > (q - 1) * (q // p) / 2


def with_other_phase(c):
    """
    `c` with Z^k, k = (q + 1) / 2, after each P, for the counted shot at odd q, whose P has another phase.  Z^k is one Z
    between a multiplication by k and its inverse.
    """
    q, k = c.dimension, (c.dimension + 1) // 2
    other = Circuit(c.num_qudits, q)
    for op in c.operations:
        other.operations.append(op)
        if q > 2 and op.name in ("P", "P_INV"):
            other.add_gate("MUL", op.qudit_index, a=k)
            other.add_gate("Z" if op.name == "P" else "Z_INV", op.qudit_index)
            other.add_gate("MUL", op.qudit_index, a=pow(k, -1, q))
    return other


@pytest.mark.parametrize("q", [2, 3, 5, 7, 131, 65537, 2147483629])
def test_at_a_prime_it_is_the_counted_shot(q):
    for seed in range(20):
        c = random_circuit(q, 1 + seed % 6, 60, random.Random(seed))
        one, two = composite_records(held_of(c).core, seed), counted_records(held_of(with_other_phase(c)).core, seed)
        assert one.errors() == two.errors()
        assert all(np.array_equal(a, b) for a, b in zip(one.arrays(), two.arrays()))


@pytest.mark.parametrize("q", [3, 5, 7, 131, 65537, 2147483629])
def test_the_phase_of_p_at_every_prime(q):
    """
    H^2 takes k to -k.  So P H^2 P^-1 H^2 is 1 for P = tau^(k^2), and a power of Z for the P of the prime tableau.  Between
    a Clifford V and V^-1, with an X before it, that gives outcomes which are fixed at any q and depend on the phase of P, as few
    outcomes of a random circuit do.
    """
    changed = 0
    for seed in range(30):
        rng, n = random.Random(seed), 1 + seed % 4
        gates = []
        for _ in range(12):
            name, a = rng.choice(["H", "P", "P", "CNOT", "CZ"]), rng.randrange(n)
            if name in ("H", "P"):
                gates.append((name, a))
            elif n > 1:
                gates.append((name, a, rng.choice([i for i in range(n) if i != a])))
        c = Circuit(n, q)
        c.add_gate("X", 0)
        for gate in gates:
            c.add_gate(*gate)
        for name in ("P", "H", "H", "P_INV", "H", "H"):
            c.add_gate(name, 0)
        for name, *at in reversed(gates):
            c.add_gate(name + "_INV", *at)
        c.add_gate("M", list(range(n)))
        _, values, fixed = composite_records(held_of(c).core, seed).arrays()
        assert fixed.all() and values.tolist() == [1] + [0] * (n - 1) == composite_shot(c, seed)[0]
        assert np.array_equal(values, counted_records(held_of(with_other_phase(c)).core, seed).arrays()[1])
        changed += not np.array_equal(values, counted_records(held_of(c).core, seed).arrays()[1])
    assert changed >= 10


def dense_state(c):
    """The state of a circuit of gates from |0...0>, with P = tau^(k^2)."""
    n, q = c.num_qudits, c.dimension
    j = np.arange(q)
    fourier = np.exp(2j * np.pi / q * (np.outer(j, j) % q)) / np.sqrt(q)
    phases = {"P": np.exp(1j * np.pi * (q * q + 1) / q * (j * j % (2 * q))), "Z": np.exp(2j * np.pi / q * j)}
    v = np.zeros((q,) * n, complex)
    v[(0,) * n] = 1
    for op in c.operations:
        name, a, b, back = op.name.removesuffix("_INV"), op.qudit_index, op.target_index, op.name.endswith("_INV")
        v = np.moveaxis(v, (a,) if b is None else (a, b), range(1 if b is None else 2))
        if name == "H":
            v = np.tensordot(fourier.conj() if back else fourier, v, (1, 0))
        elif name in phases:
            d = phases[name].conj() if back else phases[name]
            v = v * d.reshape((q,) + (1,) * (n - 1))
        elif name == "X":
            v = np.roll(v, -1 if back else 1, 0)
        elif name == "MUL":
            v = v[pow(op.params["a"], -1, q) * j % q]
        elif name == "SWAP":
            v = np.swapaxes(v, 0, 1)
        elif name == "CNOT":
            v = np.stack([np.roll(v[k], -k if back else k, 0) for k in range(q)])
        else:
            assert name == "CZ"
            d = np.exp(2j * np.pi / q * (np.outer(j, j) % q))
            v = v * (d.conj() if back else d).reshape((q, q) + (1,) * (n - 2))
        v = np.moveaxis(v, range(1 if b is None else 2), (a,) if b is None else (a, b))
    return v


def stabilizers(v, rng, count):
    """(x, z, t) for some Paulis X^x Z^z with X^x Z^z v = exp(2 pi i t / q) v, t in halves at even q."""
    q, n, found = v.shape[0], v.ndim, []
    for x in np.ndindex(v.shape):
        # The sum over k of conj(v[k + x]) v[k] w^(z k), for all z.
        means = np.fft.ifftn(np.roll(v, [-s for s in x], range(n)).conj() * v) * v.size
        for z in np.argwhere(abs(means) > 1 - 1e-6).tolist():
            found.append((x, z, np.angle(means[tuple(z)]) * q / (2 * np.pi)))
    assert len(found) == q ** n         # a stabilizer state
    return rng.sample(found, min(count, len(found)))


@pytest.mark.parametrize("q", [2, 3, 5, 7, 4, 6, 8, 9, 12, 15])
def test_the_state_is_exact(q):
    """
    Paulis of the stabilizer group that the dense state gives, measured by an extra qudit in the Fourier basis.  Their
    outcomes are the phases of the state, which the support of a measurement of all qudits doesn't show.

    With the control at k the gates give X^(k x) Z^(k z), which is (X^x Z^z)^k without w^(s k (k - 1) / 2) for s = x z.  So the
    control gets w^(s k^2 / 2), from CZ with a copy of itself, and the outcome is t + s / 2.  At odd q no P does this, since a
    wrong one could hide the error that the test looks for.
    """
    rng, phased = random.Random(q), 0
    for trial in range(24):
        n = 1 + trial % (3 if q < 8 else 2)
        gates = Circuit(n, q)
        for _ in range(12):
            name, a = rng.choice(ONE + ["P", "H"] + TWO + ["MUL"]), rng.randrange(n)
            if name in ONE:
                gates.add_gate(name, a)
            elif name == "MUL":
                gates.add_gate(name, a, a=rng.choice([k for k in range(1, q) if gcd(k, q) == 1]))
            elif n > 1:
                gates.add_gate(name, a, rng.choice([i for i in range(n) if i != a]))
        for x, z, t in stabilizers(dense_state(gates), rng, 4 * n):
            s = sum(a * b for a, b in zip(x, z)) % (2 * q)
            c = Circuit(n + 2, q)
            for op in gates.operations:
                c.operations.append(op)
            c.add_gate("H", n)
            for name, powers in (("CZ", z), ("CNOT", x)):
                for a, k in enumerate(powers):
                    for _ in range(k):
                        c.add_gate(name, n, a)
            c.add_gate("CNOT", n, n + 1)
            for _ in range(s * (q + 1) // 2 % q if q % 2 else s // 2):
                c.add_gate("CZ", n, n + 1)
            c.add_gate("CNOT_INV", n, n + 1)
            if q % 2 == 0 and s % 2:
                c.add_gate("P", n)
            c.add_gate("H_INV", n)
            c.add_gate("M", n)
            t += s * (q + 1) // 2 if q % 2 else s / 2
            _, value, fixed = composite_records(held_of(c).core, trial).arrays()
            assert abs(t - round(t)) < 1e-6 and fixed.all() and value.tolist() == [round(t) % q]
            phased += round(t) % q != 0
    assert phased > 20


def test_a_loop_runs_its_rounds():
    round_ = Circuit(3, 12)
    for name, at in (("H", (0,)), ("CNOT", (0, 1)), ("CNOT", (0, 1)), ("N1", (1,)), ("M", (1,)), ("CNOT", (1, 2)), ("RESET", (0,))):
        round_.add_gate(name, *at, **({"prob": .3} if name == "N1" else {}))
    assert compare(round_ * 50, 1)[1] > 10


@pytest.mark.parametrize("q", [2, 3])
def test_a_measurement_with_a_reset(q):
    """Text has one row for both, and the RESET has a record too."""
    text = "H 0 1\nCX 0 2\nDEPOLARIZE1(0.4) 0 1 2\nMR 0 1 2\nREPEAT 9 {\n    H 1\n    CX 1 0 1 2\n    X_ERROR(0.3) 0 2\n    MR 2 0\n}\nM 0 1 2\n"
    core = core_of_text(text, q)
    for seed in range(30):
        one, two = composite_records(core, seed), counted_records(core, seed)
        assert one.errors() == two.errors() and np.any(one.arrays()[1])
        assert all(np.array_equal(a, b) for a, b in zip(one.arrays(), two.arrays()))


def compare_columns(c, seed):
    held = held_of(c)
    records = composite_records(held.core, seed, held.objects)
    want = composite_shot(c, seed, records.errors())[2]
    for got, block in zip(records.weyl_blocks(), (want.z_block, want.x_block, want.phase_vector)):
        assert got.dtype == np.int64 and np.array_equal(got, block)
    return want.z_block.shape[1]


@pytest.mark.parametrize("tables", [False, True])
@pytest.mark.parametrize("q", [*DIMENSIONS, 16, 27, 180, 182, 255, 258, 32766, 32768, 32769])
def test_the_columns_are_those_of_the_tableau(q, tables):
    rng, wide = random.Random(q + tables), 0
    for k in range(40):
        c = random_circuit(q, 1 + k % 6, 40, rng, tables=tables)
        wide += compare_columns(c, rng.getrandbits(64)) > c.num_qudits
    # A tableau has more than n generators only after an outcome that is random in part.  That needs p^2 in q, or two parts of
    # which one is fixed, and random circuits get there often only if q is small and has a prime power.
    assert wide > 2 or q not in (4, 8, 9, 12, 16, 27, 36)


@pytest.mark.parametrize("q", DIMENSIONS)
def test_the_columns_of_wider_shots(q):
    rng = random.Random(q)
    compare_columns(random_circuit(q, 25, 150, rng), 7)


def test_the_columns_after_every_gate():
    for name in ("X", "X_INV", "Z", "Z_INV", "H", "H_INV", "P", "P_INV", "CNOT", "CNOT_INV", "CZ", "CZ_INV", "SWAP"):
        for q in (6, 9, 2147483646):
            c = Circuit(3, q)
            for a in range(3):
                c.add_gate("H", a)
                c.add_gate("P", a)
            c.add_gate("CNOT", 1, 2)
            c.add_gate("M", 2)
            for _ in range(3):
                c.add_gate(name, 1, *([2] if name[0] in "CS" else []))
            compare_columns(c, 5)


@pytest.mark.skipif(not hasattr(signal, "setitimer"), reason="needs a timer signal")
@pytest.mark.parametrize("q", [4, 6])
def test_an_interrupt_ends_the_columns(q):
    """Reading a tableau may take long, so a signal handler runs in the middle and its exception ends the call."""
    if threading.current_thread() is not threading.main_thread():
        pytest.skip("signals need the main thread")
    n, rng = 300, random.Random(1)
    c = Circuit(n, q)
    for _ in range(12):
        c.add_gate("H", list(range(n)))
        c.add_gate("P", rng.sample(range(n), n // 2))
        at = rng.sample(range(n), n)
        for a, b in zip(at[::2], at[1::2]):
            c.add_gate("CNOT", a, b)
    c.add_gate("M", list(range(n)))
    held = held_of(c)
    records = composite_records(held.core, 1, held.objects)
    rung = []

    def ring(number, frame):
        rung.append(time.perf_counter())
        raise KeyboardInterrupt

    old = signal.signal(signal.SIGALRM, ring)
    try:
        start = time.perf_counter()
        signal.setitimer(signal.ITIMER_REAL, .1)
        with pytest.raises(KeyboardInterrupt):
            records.weyl_blocks()
        end = time.perf_counter()
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old)
    # The whole call takes several times as long.
    assert len(rung) == 1 and end - start < 1
    # The records are as before, and a later call can be made.
    assert np.array_equal(records.arrays()[1], composite_records(held.core, 1, held.objects).arrays()[1])
