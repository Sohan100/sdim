"""
sdim._pauli_rows: many Pauli strings at once against the same strings one by one (tests/test_pauli_run.py
checks those), on every instruction set, and the stabilizers of a state against sdim's tableau.
"""
import numpy as np
import pytest

from sdim import Circuit, _backend
from sdim._pauli_rows import rows_after, rows_before, run_rows
from sdim._pauli_run import PauliRun
from tests.test_pauli_run import random_circuit

DIMENSIONS = (2, 3, 5, 127, 131, 32749, 65537, 2147483629)

needs_native = pytest.mark.skipif(_backend._native() is None, reason="sdim._native is not in use")
BACKENDS = ("numba", pytest.param("native", marks=needs_native))


def assert_same(a, b):
    assert all(x.dtype == np.int64 and np.array_equal(x, y) for x, y in zip(a, b, strict=True))


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("q", DIMENSIONS)
def test_many_strings_are_the_strings_one_by_one(q, backend):
    rng = np.random.default_rng(q)
    for n, gates, count in ((1, 20, 5), (4, 60, 9), (65, 900, 40)):
        run = PauliRun(random_circuit(rng, n, q, gates), backend=backend)
        x, z = rng.integers(-q, q, (count, n)), rng.integers(q, size=(count, n))
        phase = rng.integers(run.phase_order, size=count)
        for many, one in ((rows_after, run.after), (rows_before, run.before)):
            found = many(run, x, z, phase)
            for k in range(count):
                expected = one(x[k], z[k], phase[k])
                assert np.array_equal(found[0][k], expected[0]) and np.array_equal(found[1][k], expected[1])
                assert found[2][k] == expected[2]


@needs_native
@pytest.mark.parametrize("q", DIMENSIONS)
def test_every_instruction_set_and_number_of_threads(q, monkeypatch):
    from sdim import _native

    rng = np.random.default_rng(q + 1)
    c = random_circuit(rng, 130, q, 1500)
    run, numba = PauliRun(c), PauliRun(c, backend="numba")
    # More than one tile, and a last one that is not full.
    x, z = rng.integers(q, size=(2, 1100, 130))
    phase = rng.integers(run.phase_order, size=1100)
    for many in (rows_after, rows_before):
        expected = many(numba, x, z, phase)
        for isa in _native.supported_isas():
            monkeypatch.setattr(_backend, "native_isa", lambda isa=isa: isa)
            assert_same(many(run, x, z, phase), expected)
        for threads in (2, 7):
            assert_same(many(run, x, z, phase, threads=threads), expected)


@needs_native
@pytest.mark.parametrize("q", (2, 3, 65537))
def test_a_state_that_is_larger_than_the_cache(q):
    # The prefetches start with a tile of 512 kB.
    n = 6000
    rng = np.random.default_rng(q)
    gates = [("H", "P", "CNOT", "CZ_INV")[g] for g in rng.integers(4, size=12000)]
    a = rng.integers(n, size=12000)
    b = (a + rng.integers(1, n, size=12000)) % n
    c = Circuit(n, q)
    for g, i, j in zip(gates, a.tolist(), b.tolist()):
        c.add_gate(g, *((i, j) if g.startswith("C") else (i,)))
    run = PauliRun(c)
    x, z = rng.integers(q, size=(2, 3, n))
    there = rows_after(run, x, z)
    for k in range(3):
        assert np.array_equal(there[0][k], run.after(x[k], z[k])[0]) and there[2][k] == run.after(x[k], z[k])[2]
    assert_same(rows_before(run, *there), (x, z, np.zeros(3, dtype=np.int64)))


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("q", (2, 3, 65537))
def test_input_types_and_refusals(q, backend):
    c = Circuit(3, q)
    c.add_gate("H", 0)
    c.add_gate("CNOT", 0, 1)
    run = PauliRun(c, backend=backend)
    # The stabilizers of a pair, and Z of the third qudit.
    z = np.eye(3, dtype=bool)
    x, found, phase = rows_after(run, np.zeros((3, 3), dtype=np.uint64), z)
    assert x.tolist() == [[q - 1, q - 1, 0], [0, 0, 0], [0, 0, 0]] and not phase.any()
    assert found.tolist() == [[0, 0, 0], [q - 1, 1, 0], [0, 0, 1]]
    empty = rows_after(run, np.zeros((0, 3), dtype=int), np.zeros((0, 3), dtype=int))
    assert [part.shape for part in empty] == [(0, 3), (0, 3), (0,)]
    with pytest.raises(ValueError, match="rows of 3 integers"):
        rows_after(run, np.zeros((2, 4), dtype=int), np.zeros((2, 3), dtype=int))
    with pytest.raises(ValueError, match="as many rows"):
        rows_after(run, np.zeros((2, 3), dtype=int), np.zeros((1, 3), dtype=int))
    with pytest.raises(ValueError, match="threads"):
        rows_after(run, z * 1, z * 1, threads=0)
    with pytest.raises(ValueError, match="x must be a writeable"):
        run_rows(run, np.zeros((1, 3), dtype=np.int8), np.zeros((1, 3), dtype=np.int8), np.zeros(1, dtype=np.int64))
