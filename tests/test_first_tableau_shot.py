"""The first noiseless tableau shot of a circuit does not write its operations out as arrays to look for noise."""

import random

import numpy as np
import pytest

from sdim import Circuit, Program, _backend
from sdim.circuit import _OperationStore
from sdim.program import _records_needed_cached
from sdim.stim_io import from_stim
from sdim.tableau.tableau_runner import _NOISE_BYTES, _has_noise_gate

pytestmark = pytest.mark.skipif(_backend._native() is None, reason="needs the extension")
TEXT = "R 0 1 2\nH 0\nCX 0 1 1 2\nM 0 1\nMR 2\nCX 0 2\nM 0 1 2\n"


def by_gates(q=2):
    c = Circuit(3, q)
    c.add_gate("H", 0)
    for _ in range(4):
        c.add_gate("CNOT", [0, 1], [1, 2])
        c.add_gate("M", [0, 1, 2])
        c.add_gate("RESET", 1)
    return c


def store_of(c):
    store = c.__dict__["operations"]
    assert type(store) is _OperationStore
    return store


@pytest.mark.parametrize("make", [by_gates, lambda: by_gates(3), lambda: from_stim(TEXT), lambda: by_gates() + by_gates()],
                         ids=["add_gate", "q3", "text", "joined"])
def test_the_first_shot_makes_no_arrays(monkeypatch, make):
    calls, block_arrays = [], _OperationStore.block_arrays
    monkeypatch.setattr(_OperationStore, "block_arrays", lambda self, *a, **k: calls.append(1) or block_arrays(self, *a, **k))
    c = make()
    for _ in range(2):
        random.seed(5)
        shot = Program(c).sample_measurements(1, method="tableau")
        assert shot.shape[0] == 1 and not calls


def test_the_check_looks_for_a_noise_gate_first():
    native = _backend._native()
    c = by_gates()
    store = store_of(c)
    assert native.flat_ops(store, 3, 2, _records_needed_cached, noiseless=True) is not None
    c.add_gate("N1", 0, prob=0.5)
    assert native.flat_ops(store_of(c), 3, 2, _records_needed_cached, noiseless=True) is None
    assert native.flat_ops(store_of(c), 3, 2, _records_needed_cached).noise


@pytest.mark.parametrize("n", [3, 40])
@pytest.mark.parametrize("q", [2, 3])
def test_noisy_and_noiseless_shots_on_the_same_circuit(n, q):
    # The same seed gives the same shot at the first call and later, before and after a noise gate comes in.
    c = Circuit(n, q)
    c.add_gate("H", list(range(0, n, 2)))
    c.add_gate("M", list(range(n)))
    for noisy in (False, True):
        if noisy:
            c.add_gate("N1", list(range(n)), prob=1.0, noise_channel="d")
            c.add_gate("M", list(range(n)))
        shots = []
        for made in (c, c, c.copy()):
            random.seed(8)
            shots.append(Program(made).sample_measurements(1, method="tableau"))
        assert np.array_equal(shots[0], shots[1]) and np.array_equal(shots[0], shots[2])
        if noisy:
            assert not np.array_equal(shots[0][0, :n], shots[0][0, n:])


def asked(store):
    """What the arrays say, whether or not the store can be asked by its rows."""
    return bool(np.isin(store.block_arrays()[1], (17, 18)).any())


@pytest.mark.parametrize("before", [0, 1, 6, 7, 8, 9, 15, 16, 17, 40])
@pytest.mark.parametrize("noise", ["N1", "N2"])
def test_a_noise_gate_is_seen_in_each_row(before, noise):
    native = _backend._native()
    c = Circuit(3, 2)
    for k in range(before):
        c.add_gate("H", k % 3)
    assert native.store_has_gate(store_of(c), _NOISE_BYTES) is False and not _has_noise_gate(store_of(c))
    c.add_gate(noise, 0, *([1] if noise == "N2" else []), prob=0.25)
    for after in range(10):
        assert native.store_has_gate(store_of(c), _NOISE_BYTES) is True and _has_noise_gate(store_of(c))
        c.add_gate("H", after % 3)
    assert asked(store_of(c))


def test_the_answer_follows_the_changes_of_a_circuit():
    clean, noisy = by_gates(), by_gates()
    noisy.add_gate("N1", 1, prob=0.5)
    c = by_gates()
    assert not _has_noise_gate(store_of(c))
    c += noisy
    assert _has_noise_gate(store_of(c)) and asked(store_of(c))
    for made, expected in ((clean * 3, False), (noisy * 3, True), (clean + noisy, True), (clean.copy(), False)):
        assert _has_noise_gate(store_of(made)) is expected and asked(store_of(made)) is expected
    many = clean * 500       # a loop, which is asked by its arrays
    assert _has_noise_gate(store_of(many)) is False
    many = noisy * 500
    assert _has_noise_gate(store_of(many)) is True
