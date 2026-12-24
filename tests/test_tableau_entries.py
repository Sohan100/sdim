"""sdim._tableau_entries against the whole inverse, against vectors made in this file and against Stim at q = 2."""
import numpy as np
import pytest

from sdim._clifford_tableau import CliffordTableau
from sdim._pauli_string import PauliString
from sdim._tableau_entries import set_state_from_state_vector
from sdim.tableau.tableau_prime import default_extended_tableau


def apply(string, psi, endian="big"):
    """zeta^phase X^x Z^z on a vector, factor by factor."""
    q, n = string.dimension, len(string)
    tensor = psi.reshape((q,) * n)
    for k, (x, z) in enumerate(zip(string.x.tolist(), string.z.tolist())):
        axis = k if endian == "big" else n - 1 - k
        shape = [q if a == axis else 1 for a in range(n)]
        tensor = np.roll(tensor * np.exp(2j * np.pi * z * np.arange(q) / q).reshape(shape), x, axis)
    return np.exp(2j * np.pi * int(string.phase) / (4 if q == 2 else q)) * tensor.reshape(-1)


def state_of(tableau, endian="big"):
    """The state with the images of Z as stabilizers, by projection of a random vector."""
    q, n = tableau.dimension, len(tableau)
    rng = np.random.default_rng(0)
    psi = rng.normal(size=q ** n) + 1j * rng.normal(size=q ** n)
    for k in range(n):
        total, term = 0, psi
        for _ in range(q):
            term = apply(tableau.z_output(k), term, endian)
            total = total + term
        psi = total / q
    return psi / np.linalg.norm(psi)


@pytest.mark.parametrize("q", (2, 3, 5, 65537, 2147483629))
def test_entries_and_signs_are_those_of_the_whole_tableau(q):
    for n in (1, 3, 70):
        t = CliffordTableau.random(n, q, rng=n + q % 100)
        inverse = t.inverse()
        for made in (t, CliffordTableau.from_conjugated_generators(xs=t.xs, zs=t.zs)):
            for i, o in ((0, 0), (n - 1, 0), (0, n - 1), (-1, n // 2)):
                for images, name in ((inverse.xs, "x"), (inverse.zs, "z")):
                    assert getattr(made, f"inverse_{name}_output_pauli")(i, o) == images.row(i)[o]
                assert made.inverse_y_output_pauli(i, o) == (inverse.xs.row(i) * inverse.zs.row(i))[o]
        k = n - 1
        assert t.x_sign(k) == t.x_output(k).sign and t.z_sign(k) == t.z_output(k).sign
        y = np.zeros(n, dtype=int)
        y[k] = 1
        assert t.y_sign(k) == t(PauliString.weyl(y, y, q)).sign
    with pytest.raises(IndexError):
        t.inverse_x_output_pauli(n, 0)


@pytest.mark.parametrize("q,n", [(2, 1), (2, 3), (2, 6), (3, 1), (3, 3), (5, 2), (7, 1), (101, 1), (101, 2)])
def test_from_state_vector(q, n):
    rng = np.random.default_rng(q * 10 + n)
    for _ in range(15):
        t = CliffordTableau.random(n, q, rng=rng)
        for endian in ("big", "little"):
            psi = state_of(t, endian)
            made = CliffordTableau.from_state_vector((3 - 2j) * psi.astype(np.complex64), dimension=q, endian=endian)
            for k in range(n):
                assert np.allclose(apply(made.z_output(k), psi, endian), psi)
        if n:
            state = default_extended_tableau(1, q)
            set_state_from_state_vector(state, psi, endian="little")
            assert state.num_qudits == n
            stabilizers = CliffordTableau.from_state(state).zs
            assert all(np.allclose(apply(stabilizers.row(k), psi, "little"), psi) for k in range(n))


@pytest.mark.parametrize("q", (2, 3, 5))
def test_other_vectors_are_refused(q):
    rng = np.random.default_rng(q)
    psi = state_of(CliffordTableau.random(3, q, rng=1))
    twisted = psi.copy()
    twisted[np.flatnonzero(np.abs(psi) > 1e-6)[-1]] *= np.exp(0.2j)
    flat = np.exp(2j * np.pi * rng.random(q ** 3))
    wrong = [np.zeros(q ** 3), twisted, flat, rng.normal(size=q ** 3), psi[:-1], np.eye(q)]
    if q == 3:
        k = np.arange(3)
        wrong.append(np.exp(2j * np.pi * k ** 3 / 9))       # a T state
    for bad in wrong:
        with pytest.raises(ValueError):
            CliffordTableau.from_state_vector(bad, dimension=q, endian="big")
    state = default_extended_tableau(2, q)
    with pytest.raises(ValueError):
        set_state_from_state_vector(state, flat, endian="big")
    assert state.num_qudits == 2


def test_as_in_stim():
    stim = pytest.importorskip("stim")
    for n in (1, 2, 4, 7):
        for _ in range(5):
            st = stim.Tableau.random(n)
            t = CliffordTableau.from_conjugated_generators(
                xs=[PauliString.from_text(str(st.x_output(k))) for k in range(n)],
                zs=[PauliString.from_text(str(st.z_output(k))) for k in range(n)])
            for i in range(n):
                assert (t.x_sign(i), t.y_sign(i), t.z_sign(i)) == (st.x_sign(i), st.y_sign(i), st.z_sign(i))
                for o in range(n):
                    for name in ("inverse_x_output_pauli", "inverse_y_output_pauli", "inverse_z_output_pauli"):
                        assert getattr(t, name)(i, o) == getattr(st, name)(i, o)
            for endian in ("big", "little"):
                psi = st.to_state_vector(endian=endian)
                ours = CliffordTableau.from_state_vector(psi, endian=endian)
                theirs = stim.Tableau.from_state_vector(psi, endian=endian)
                assert ([str(s) for s in theirs.to_stabilizers(canonicalize=True)]
                        == [str(s) for s in stim.Tableau.from_stabilizers(
                            [stim.PauliString(str(s)) for s in ours.zs]).to_stabilizers(canonicalize=True)])


@pytest.mark.parametrize("q", (2, 3, 2147483629))
def test_direct_sum_in_place(q):
    a, b = CliffordTableau.random(3, q, rng=1), CliffordTableau.random(2, q, rng=2)
    kept, both = a.copy(), a + b
    alias = a
    a += b
    assert a is alias and a == both and len(a) == 5 and len(kept) == 3 and len(b) == 2
    a += a
    assert a is alias and a == both + both
    with pytest.raises((ValueError, TypeError)):
        a += 1


@pytest.mark.parametrize("vector, q", [
    ([1, 0.3], 2), ([1, 0.3, 0], 3),                        # a small amplitude
    ([1, 1, 1, 0], 2), ([1, 1, 0], 3),                      # not on a subspace
    ([1, 1, 1, 1, 1, 1, 1, -1], 2),                         # the phases of CCZ
    (np.exp(2j * np.pi * np.arange(5) ** 3 / 5), 5),        # cubic phases
])
def test_vectors_that_are_no_stabilizer_state(vector, q):
    with pytest.raises(ValueError, match="not a stabilizer state"):
        CliffordTableau.from_state_vector(vector, dimension=q, endian="big")
