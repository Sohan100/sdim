"""sdim._pauli_items against matrices made in this file, and against Stim at q = 2."""
import numpy as np
import pytest

from sdim._pauli_string import PauliString

PRIMES = (2, 3, 5, 65537, 2147483629)


def matrix(string, endian="big"):
    """zeta^phase X^x Z^z, factor by factor."""
    q = string.dimension
    k = np.arange(q)
    made = np.ones((1, 1)) * np.exp(2j * np.pi * int(string.phase) / (4 if q == 2 else q))
    for x, z in zip(string.x.tolist(), string.z.tolist()):
        one = np.zeros((q, q), dtype=complex)
        one[(k + x) % q, k] = np.exp(2j * np.pi * z * k / q)
        made = np.kron(made, one) if endian == "big" else np.kron(one, made)
    return made


@pytest.mark.parametrize("q,n", [(2, 1), (2, 4), (3, 3), (5, 2), (7, 1), (2, 0)])
def test_from_unitary_matrix(q, n):
    rng = np.random.default_rng(q * 10 + n)
    order = 4 if q == 2 else q
    for _ in range(20):
        x, z = rng.integers(q, size=(2, n))
        p = PauliString(x, z, q, int(rng.integers(order)))
        for endian in ("big", "little"):
            assert PauliString.from_unitary_matrix(matrix(p, endian), dimension=q, endian=endian) == p
            unsigned = PauliString.from_unitary_matrix(np.exp(0.3j) * matrix(p, endian), dimension=q,
                                                       endian=endian, unsigned=True)
            assert unsigned == p.times_phase(-p.weyl_phase)
        wrong = [matrix(p) * np.exp(0.3j), matrix(p) * 2, matrix(p) + 0.001, np.zeros((q ** n, q ** n))]
        if q ** n > 2:
            swapped = matrix(p).copy()
            swapped[:, [0, 1]] = swapped[:, [1, 0]]
            wrong.append(swapped)
        for bad in wrong:
            with pytest.raises(ValueError):
                PauliString.from_unitary_matrix(bad, dimension=q, endian="big")
    with pytest.raises(ValueError):
        PauliString.from_unitary_matrix(np.eye(q + 1), dimension=q)


@pytest.mark.parametrize("q", PRIMES)
def test_qudits_phases_and_operators_in_place(q):
    rng = np.random.default_rng(q % 1000)
    order = 4 if q == 2 else q
    root = np.exp(2j * np.pi / order)
    p = PauliString.random(7, q, rng=rng)
    codes = [p[k] for k in range(7)]
    assert PauliString.from_codes(codes, q, p.weyl_phase) == p and p[-1] == p[6]
    for index in (slice(2, 5), slice(None, None, -2), slice(9, 12)):
        part = p[index]
        assert np.array_equal(part.x, p.x[index]) and np.array_equal(part.z, p.z[index]) and part.weyl_phase == 0
    for k in (1, order - 1, 3 % order):
        value = np.exp(2j * np.pi * k / order)
        assert p * value == value * p == p.times_phase(k) and p / value == p.times_phase(-k)
    assert 1 * p == p == p * 1 and p * 1.0 == p
    assert 3 * p == p + p + p == p * np.int64(3) and len(p * 0) == 0

    other = PauliString.random(7, q, rng=rng)
    alias, product = p, p * other
    before = p.times_phase(0)
    p *= other
    assert p is alias and p == product and before != p
    p /= root
    assert p is alias and p == product.times_phase(-1)
    p *= root
    p += other
    assert p is alias and p == product + other and len(p) == 14
    p *= 2
    assert alias == (product + other) * 2

    # Setting a qudit keeps the sign in front of the letters, and changes no string that shares the arrays.
    p = PauliString.random(7, q, rng=rng)
    shared = p.times_phase(1)
    text, letters = str(shared), p.weyl_phase
    p[2] = "Y"
    p[-1] = (3, q - 1)
    assert p.x[2] == p.z[2] == 1 and (p.x[6], p.z[6]) == (3 % q, (q - 1) % q)
    assert p.weyl_phase == letters and str(shared) == text
    p[1:4] = "Z"
    assert (p.x[1:4] == 0).all() and (p.z[1:4] == 1).all()
    p[::2] = other[:4]
    assert np.array_equal(p.x[::2], other.x[:4]) and np.array_equal(p.z[::2], other.z[:4])
    assert p.weyl_phase == letters and p == PauliString.weyl(p.x, p.z, q, letters)


def test_arrays_and_refusals():
    q = 3
    many = PauliString.random(4, q, (5,), rng=1)
    alias, kept = many, many.times_phase(0)
    many *= np.exp(2j * np.pi / 3)
    assert alias == kept and many == kept.times_phase(1)
    assert (2 * kept).shape == (5,) and len(2 * kept) == 8
    p = PauliString.random(3, q, rng=1)
    for bad in (lambda: kept[0], lambda: p * -1, lambda: p * 1j, lambda: p / 2, lambda: p[0.5],
                lambda: p.__setitem__(0, 1), lambda: p.__setitem__(0, "Q"), lambda: p.__setitem__(slice(2), p),
                lambda: p[3], lambda: PauliString.from_codes([1], q), lambda: PauliString.from_codes([4]),
                lambda: p * "a", lambda: p / p):
        with pytest.raises((ValueError, TypeError, IndexError)):
            bad()


def test_qubit_strings_are_those_of_stim():
    stim = pytest.importorskip("stim")
    rng = np.random.default_rng(3)
    signs = (1, -1, 1j, -1j)
    for _ in range(50):
        n = int(rng.integers(1, 80))
        ours = [PauliString.random(n, 2, rng=rng).times_phase(int(rng.integers(4))) for _ in range(2)]
        theirs = [stim.PauliString(str(p)) for p in ours]
        (a, b), (sa, sb) = ours, theirs
        assert [a[k] for k in range(n)] == [sa[k] for k in range(n)]
        index = slice(int(rng.integers(-n, n)), None, int(rng.integers(1, 4)) * (-1) ** int(rng.integers(2)))
        assert str(a[index]) == str(sa[index])
        for value in signs:
            assert str(value * a) == str(value * sa) and str(a * value) == str(sa * value)
            assert str(a / value) == str(sa / value)
        assert str(3 * a) == str(3 * sa)
        phase, product = a.extended_product(b)
        their_phase, their_product = sa.extended_product(sb)
        assert phase == their_phase and str(product) == str(their_product)
        k, code = int(rng.integers(n)), int(rng.integers(4))
        a[k], sa[k] = code, code
        assert str(a) == str(sa)
        a[k], sa[k] = "IXYZ"[code], "IXYZ"[code]
        assert str(a) == str(sa) and PauliString.from_codes([a[j] for j in range(n)]) == a[:]
        assert str(PauliString.from_unitary_matrix(np.kron([[0, -1j], [1j, 0]], [[1, 0], [0, -1]]) * 1j)) == \
            str(stim.PauliString.from_unitary_matrix(np.kron([[0, -1j], [1j, 0]], [[1, 0], [0, -1]]) * 1j))


@pytest.mark.parametrize("n", (1, 63, 64, 65, 255, 256, 700))
def test_qubit_strings_on_rows_of_bits(n, monkeypatch):
    """Products, commutators, weights and item assignment, with and without bits, against the int64 arithmetic."""
    rng = np.random.default_rng(n)
    for native in (True, False):
        if not native:
            monkeypatch.setattr("sdim._backend._native", lambda: None)
        xa, za, xb, zb = rng.integers(2, size=(4, n))
        phases = rng.integers(4, size=2)

        def make(packed):
            made = [PauliString(x, z, 2, p) for x, z, p in ((xa, za, phases[0]), (xb, zb, phases[1]))]
            if packed:
                for p in made:
                    p._as_words()
            return made

        for packed in (False, True):
            a, b = make(packed)
            c = a * b
            assert np.array_equal(c.x, xa ^ xb) and np.array_equal(c.z, za ^ zb)
            assert int(c.phase) == (phases.sum() + 2 * (za & xb).sum()) % 4
            assert a.commutator(b) == (za @ xb + xa @ zb) % 2 and c.weight == (((xa ^ xb) | (za ^ zb)) != 0).sum()
            many = PauliString.stack([a, b])
            many._as_words()
            assert (many * b).row(0) == c and list(many.commutator(b)) == [a.commutator(b), 0]
            assert (b * many).row(0) == b * a
            k = int(rng.integers(-n, n))
            d, shared = a * b, c.times_phase(0)
            letters = d.weyl_phase
            d[k] = 2
            assert d.x[k] == d.z[k] == 1 and d.weyl_phase == letters and shared == c
            assert np.array_equal(np.delete(d.x, k), np.delete(c.x, k))
            before, alias = d.times_phase(0), d
            d /= 1j
            assert d is alias and d == before.times_phase(-1) and before.weyl_phase == letters
    with pytest.raises(IndexError):
        d[n] = 1
