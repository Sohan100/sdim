"""generate_random_clifford_circuit: the circuit of a seed, in threads too, and the caller's random numbers."""
import hashlib
import random
import sys
from concurrent.futures import ThreadPoolExecutor

import pytest

from sdim import generate_random_clifford_circuit

# The arguments, and the start of the SHA-256 of the calls of the circuit in sdim 2.0.1.
CIRCUITS = [
    ((2, 30, 2, 0, 0), "ce7f3e95bc7b9340"),
    ((5, 200, 3, 1, 1), "2cfa17ff72b65ad3"),
    ((9, 400, 5, 2, 12345), "ddea2b4e2c99c4db"),
    ((3, 100, 2, 1, 2 ** 70 + 5), "eb0e3100bb01d9ec"),
    ((3, 100, 2, 1, "text"), "0c109bd76e5a7bc7"),
    ((4, 150, 7, 0, 8, ["SWAP", "h", "CX", "P"]), "2109313811244870"),
    ((1, 40, 3, 1, 6, ["H", "P", "X"]), "c480e3294ac62493"),
]


def _digest(circuit):
    calls = [(op.name, op.qudit_index, op.target_index) for op in circuit.operations]
    return hashlib.sha256(repr((circuit.num_qudits, circuit.dimension, calls)).encode()).hexdigest()[:16]


@pytest.mark.parametrize("args, digest", CIRCUITS)
def test_the_circuit_of_a_seed_stays(args, digest):
    assert _digest(generate_random_clifford_circuit(*args)) == digest


def test_threads_get_the_circuits_of_their_seeds():
    args = [(5, 300, 3, 1, seed) for seed in range(64)]
    want = [_digest(generate_random_clifford_circuit(*one)) for one in args]
    interval = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)
    try:
        with ThreadPoolExecutor(8) as pool:
            for _ in range(3):
                assert list(pool.map(lambda one: _digest(generate_random_clifford_circuit(*one)), args)) == want
    finally:
        sys.setswitchinterval(interval)


def test_a_seed_leaves_the_random_numbers_of_the_caller():
    random.seed(7)
    before = random.getstate()
    generate_random_clifford_circuit(4, 50, 3, seed=1)
    assert random.getstate() == before


def test_without_a_seed_it_draws_from_the_random_module():
    random.seed(1)
    drawn = generate_random_clifford_circuit(5, 200, 3, 1)
    assert _digest(drawn) == dict((args[:5], digest) for args, digest in CIRCUITS)[5, 200, 3, 1, 1]
    assert _digest(generate_random_clifford_circuit(5, 200, 3, 1)) != _digest(drawn)
