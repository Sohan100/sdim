"""sdim._matmul_mod against Python integers, with every instruction set and without the extension."""
import numpy as np
import pytest

from sdim import Circuit, _backend, _matmul_mod
from sdim._clifford_tableau import CliffordTableau
from sdim._matmul_mod import matmul
from tests.test_pauli_run import random_circuit

PRIMES = (2, 3, 257, 16381, 16411, 32749, 32771, 65537, 2147483629)
WAYS = [*_backend.native_supported_isas(), "plain"]


@pytest.fixture(params=WAYS)
def way(request, monkeypatch):
    if request.param == "plain":
        monkeypatch.setattr(_backend, "_native", lambda: None)
    else:
        monkeypatch.setattr(_backend, "_default_isa", request.param)
    return request.param


def exact(a, b, q):
    return (a.astype(object) @ b.astype(object) % q).astype(np.int64)


@pytest.mark.parametrize("q", PRIMES)
def test_products_are_those_of_python_integers(way, q):
    rng = np.random.default_rng(q)
    sizes = [(0, 3, 2), (3, 0, 2), (3, 2, 0), (1, 1, 1), (1, 7, 1), (9, 1, 9), (2, 3, 40), (40, 3, 2), (17, 33, 15), (49, 34, 17),
             (100, 60, 33)]
    sizes += [tuple(rng.integers(1, 60, 3)) for _ in range(10)]
    for m, n, p in sizes:
        a, b = rng.integers(0, q, (m, n)), rng.integers(0, q, (n, p))
        found = matmul(a, b, q)
        assert found.dtype == np.int64 and found.flags.c_contiguous and found.shape == (m, p)
        assert np.array_equal(found, exact(a, b, q) if n else np.zeros((m, p)))
    # Views with other strides, and one axis.
    a, b = rng.integers(0, q, (24, 60)), rng.integers(0, q, (22, 30))
    assert np.array_equal(matmul(a.T, a, q), exact(a.T, a, q))
    assert np.array_equal(matmul(a[::2, ::-2], b.T, q), exact(a[::2, ::-2], b.T, q))
    assert np.array_equal(matmul(a[0], a.T, q), exact(a[:1], a.T, q)[0])
    assert np.array_equal(matmul(a, a[0], q), exact(a, a[:1].T, q)[:, 0])


@pytest.mark.parametrize("q", PRIMES)
def test_products_of_the_largest_entries(way, q):
    for m, n, p in [(50, 300, 20), (13, 1100, 17), (3, 513, 9)]:
        found = matmul(np.full((m, n), q - 1), np.full((n, p), q - 1), q)
        assert (found == n % q).all()       # (-1) (-1) n


@pytest.mark.parametrize("q", PRIMES)
@pytest.mark.parametrize("m, p", [(1, 1), (2, 9), (9, 2)])
def test_long_rows(way, q, m, p):
    n = 200_000
    assert (matmul(np.full((m, n), q - 1), np.full((n, p), q - 1), q) == n % q).all()
    other = min(0x7FFEFFFF, q - 1)
    assert (matmul(np.full((m, n), q - 1), np.full((n, p), other), q) == -n * other % q).all()


@pytest.mark.parametrize("q,n", [(257, 32767), (257, 32768), (257, 40_000), (2147483629, 3)])
@pytest.mark.parametrize("left,right", [(np.int32, np.int32), (np.int32, np.int64), (np.int64, np.int32)])
def test_plain_int32_inputs_do_not_overflow(q, n, left, right, monkeypatch):
    monkeypatch.setattr(_backend, "_native", lambda: None)
    a = np.full((1, n), q - 1, dtype=left)
    b = np.full((n, 1), q - 1, dtype=right)

    found = matmul(a, b, q)

    assert found.dtype == np.int64 and found.flags.c_contiguous
    assert (found == n % q).all()


def test_the_ways_agree_on_larger_matrices(monkeypatch):
    # Python's integers would take too long here.  The product with a vector is another check.
    for q in (2, 257, 65537, 2147483629):
        rng = np.random.default_rng(q)
        a, b, v = rng.integers(0, q, (330, 700)), rng.integers(0, q, (700, 290)), rng.integers(0, q, 290)
        found = [_matmul_mod._matmul_plain(a, b, q)]
        assert np.array_equal(exact(found[0], v[:, None], q), exact(a, exact(b, v[:, None], q), q))
        if _backend._native() is not None:
            for isa in _backend.native_supported_isas():
                for threads in (1, 3):
                    out = np.empty((330, 290), dtype=np.int64)
                    _backend._native().matmul_mod(a, b, q, out, threads, isa)
                    found.append(out)
        assert all(np.array_equal(x, found[0]) for x in found)


@pytest.mark.parametrize("kind, q", [
    (np.int8, 127), (np.uint8, 251), (np.int16, 32749), (np.uint16, 65521), (np.int32, 65537),
    (np.int32, 2147483629), (np.uint32, 2147483629), (np.int64, 2147483629), (np.uint64, 2147483629),
])
def test_a_numpy_integer_as_q_gives_the_values_of_an_int(kind, q):
    rng = np.random.default_rng(q)
    a, b = rng.integers(0, q, (9, 40)), rng.integers(0, q, (40, 9))
    exact = (a.astype(object) @ b.astype(object) % q).astype(np.int64)
    with np.errstate(all="raise"):
        for product in (matmul, _matmul_mod._matmul_plain):
            found = product(a, b, kind(q))
            assert found.dtype == np.int64 and np.array_equal(found, exact)


@pytest.mark.skipif(_backend._native() is None, reason="needs the extension")
def test_the_kernel_refuses_wrong_arguments_and_writes_nothing():
    kernel, good = _backend._native().matmul_mod, np.ones((3, 3), dtype=np.int64)

    def refused(a=good, b=good, q=5, out=None, isa="scalar"):
        out = np.full((3, 3), 7, dtype=np.int64) if out is None else out
        with pytest.raises((ValueError, TypeError)):
            kernel(a, b, q, out, 2, isa)
        assert (out == 7).all()

    for bad in (-1, 5, 2 ** 40, -2 ** 63, 2 ** 63 - 1):
        wrong = good.copy()
        wrong[2, 1] = bad
        refused(a=wrong)
        refused(b=wrong)
    for q in (-3, 0, 1, 2 ** 31, 2 ** 40):
        refused(q=q)
    refused(isa="none")
    refused(a=np.ones((3, 4), dtype=np.int64))
    refused(out=np.full((3, 4), 7, dtype=np.int64))
    refused(a=good.astype(np.int32))
    refused(a=np.ones((3, 6), dtype=np.int64)[:, ::2])
    room = np.zeros(8 * 9 + 4, dtype=np.uint8)
    refused(a=np.frombuffer(room.data, dtype=np.int64, count=9, offset=4).reshape(3, 3))


def test_shapes_must_fit():
    with pytest.raises(ValueError, match="columns"):
        matmul(np.ones((2, 3), dtype=np.int64), np.ones((2, 3), dtype=np.int64), 5)


@pytest.mark.parametrize("q", [3, 32749, 65537, 2147483629])
def test_a_tableau_times_its_inverse(way, q):
    tableau = CliffordTableau.from_circuit(random_circuit(np.random.default_rng(q), 12, q, 200))
    assert tableau.then(tableau.inverse()) == CliffordTableau.from_circuit(Circuit(12, q))


@pytest.mark.parametrize("scalar", [np.int32, np.int64, np.uint32, np.uint64])
@pytest.mark.parametrize("q,n", [(257, 40_000), (65537, 2), (2147483629, 3)])
def test_dimension_as_a_numpy_integer(way, scalar, q, n):
    a = np.full((1, n), q - 1, dtype=np.int64)
    result = matmul(a, a.T, scalar(q))
    assert result.dtype == np.int64
    np.testing.assert_array_equal(result, [[n % q]])
