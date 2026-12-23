"""The noisy shot of the circuit object: today's rows, and both generators left where today's shot leaves them."""
import random

import numpy as np
import pytest

from sdim import Circuit, Program, _backend
from sdim._circuit_core import core_of_text, held_of, new_core, noisy_shot
from sdim.stim_io import from_stim

pytestmark = pytest.mark.skipif(not _backend.native_available(), reason="needs the extension")

PRIMES = 2, 3, 5, 131, 32771, 2147483629


def states():
    key = np.random.get_state()
    return random.getstate(), key[1].tolist(), key[2:]


def seed(value):
    random.seed(value)
    np.random.seed(value)


def compare(circuit, core, seeds):
    for value in seeds:
        seed(value)
        want = Program(circuit).sample_measurements(1, method="tableau")
        after = states()
        seed(value)
        got = noisy_shot(core)
        assert got is not None
        np.testing.assert_array_equal(got, want)
        assert states() == after


def random_circuit(rng, q, n, size):
    """Gates, noise and measurements in any order, so that outcomes come behind errors and records depend on them."""
    c = Circuit(n, q)
    rates = 0.0, 0.03, 0.3, 0.75, 1.0
    for _ in range(size):
        a, b = rng.sample(range(n), 2)
        kind = rng.randrange(8)
        if kind < 2:
            c.add_gate(rng.choice(["H", "H_INV", "P", "P_INV", "X", "Z", "X_INV", "Z_INV"]), a)
        elif kind < 4:
            c.add_gate(rng.choice(["CNOT", "CNOT_INV", "CZ", "CZ_INV", "SWAP"]), a, b)
        elif kind == 4:
            c.add_gate("N1", a, prob=rng.choice(rates), noise_channel=rng.choice("dfp"))
        elif kind == 5:
            c.add_gate("N2", a, b, prob=rng.choice(rates))
        elif kind == 6 and q > 2 and rng.random() < 0.3:
            c.add_gate("MUL", a, scalar=rng.randrange(1, q))
        else:
            c.add_gate(rng.choice(["M", "M", "M_X", "RESET"]), a)
    for a in range(n):
        c.add_gate("M", a)
    return c


@pytest.mark.parametrize("q", PRIMES)
def test_random_circuits_give_the_rows_and_generators_of_today(q):
    rng = random.Random(q)
    for k in range(40):
        circuit = random_circuit(rng, q, rng.choice([2, 3, 6]), rng.choice([10, 60, 200]))
        compare(circuit, held_of(circuit).core, [k, k + 1000])


@pytest.mark.parametrize("q", PRIMES)
def test_a_record_that_depends_on_a_random_outcome_behind_an_error(q):
    circuit = Circuit(2, q)
    circuit.add_gate("H", 0)
    circuit.add_gate("N1", 0, prob=1.0, noise_channel="f")
    circuit.add_gate("M", 0)
    circuit.add_gate("CNOT", 0, 1)
    circuit.add_gate("N1", 1, prob=0.5, noise_channel="d")
    circuit.add_gate("M", 1)
    circuit.add_gate("M", 0)
    compare(circuit, held_of(circuit).core, range(20))


def test_surface_code():
    stim = pytest.importorskip("stim")
    for d in (3, 5):
        text = str(stim.Circuit.generated("surface_code:rotated_memory_x", distance=d, rounds=2 * d, after_clifford_depolarization=0.01,
                                          before_measure_flip_probability=0.02, after_reset_flip_probability=0.03))
        compare(from_stim(text), core_of_text(text), range(5))


LONG = "R 0 1 2 3\nREPEAT 2500 {\n    H 0\n    DEPOLARIZE1(0.001) 0 1\n    CX 0 1 2 3\n    DEPOLARIZE2(0.002) 0 1 2 3\n    M 1\n    R 1\n}\nM 0 1 2 3\n"


@pytest.mark.parametrize("q", [2, 3, 32771])
@pytest.mark.parametrize("long", [False, True])
def test_every_place_of_the_generators(q, long):
    """A short circuit draws only the words it needs, a long one works on a copy of the states."""
    circuit = from_stim(LONG, q) if long else random_circuit(random.Random(3), q, 5, 400)
    core = held_of(circuit).core
    for words in (0, 1, 311, 621, 622, 623):
        rows = []
        for shot in (lambda: Program(circuit).sample_measurements(1, method="tableau"), lambda: noisy_shot(core)):
            seed(5)
            random.gauss(0, 1)          # leaves a second number for the next call
            np.random.normal()
            for _ in range(words):
                random.getrandbits(32)
                np.random.randint(0, 2**32, dtype=np.uint32)
            rows.append((shot().tolist(), states()))
        assert rows[0] == rows[1]


def test_generators_that_somebody_replaced(monkeypatch):
    core = core_of_text("X_ERROR(0.5) 0\nDEPOLARIZE2(0.5) 0 1\nM 0 1\n")
    assert noisy_shot(core) is not None
    for module, name in ((random, "uniform"), (random, "choice"), (np.random, "uniform"), (np.random, "randint")):
        with monkeypatch.context() as patch:
            old = getattr(module, name)
            patch.setattr(module, name, lambda *a, **k: old(*a, **k))
            assert noisy_shot(core) is None
    if hasattr(np.random, "set_bit_generator"):
        own = np.random.get_bit_generator()
        np.random.set_bit_generator(np.random.PCG64(1))
        try:
            assert noisy_shot(core) is None
        finally:
            np.random.set_bit_generator(own)


def test_circuits_of_the_older_ways_draw_nothing():
    circuit = Circuit(2, 3)
    circuit.add_gate("N1", 0, pauli_probs={(1, 0): 0.5})
    circuit.add_gate("M", 0)
    seed(1)
    before = states()
    assert noisy_shot(held_of(circuit).core) is None
    assert noisy_shot(new_core(2, 6)) is None
    assert states() == before
