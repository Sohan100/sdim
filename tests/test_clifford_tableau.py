"""
sdim._pauli_string and sdim._clifford_tableau against matrices at q = 2, 3 and 5, against Stim at q = 2 and
against their own algebra at large q.
"""
import itertools

import numpy as np
import pytest

from sdim import Circuit, _backend, _clifford_tableau
from sdim._clifford_tableau import (CliffordTableau, _square_root, postselect, postselect_observable,
                                    state_from_stabilizers)
from sdim._pauli_string import PauliString
from sdim.tableau.tableau_composite import WeylTableau
from sdim.tableau.tableau_prime import default_extended_tableau
from tests import _statevector
from tests.test_pauli_run import random_circuit

PRIMES = (2, 3, 5, 7, 65537, 2147483629)
SMALL = [(2, 1), (2, 2), (2, 4), (3, 1), (3, 2), (3, 4), (5, 1), (5, 2), (5, 3), (5, 4)]


def matrix(p):
    return p.to_unitary_matrix(endian="big")


def to_stim(p):
    stim = pytest.importorskip("stim")
    return stim.PauliString(str(p))


def circuit_matrix(circuit):
    """The matrix of a circuit, column by column."""
    q, n = circuit.dimension, circuit.num_qudits
    u = np.eye(q ** n, dtype=complex)
    for op in circuit.operations:
        qudits = [op.qudit_index] + ([] if op.target_index is None else [op.target_index])
        gate = _statevector.gate_matrix(op.name, q, op.params) if len(qudits) == 1 else \
            _statevector.gate_matrix(op.name, q)
        k = len(qudits)
        t = np.tensordot(gate.reshape([q] * 2 * k), u.reshape([q] * n + [-1]), (range(k, 2 * k), qudits))
        u = np.moveaxis(t, range(k), qudits).reshape(q ** n, -1)
    return u


# ------------------------------------------------------------------------------------------------
# Strings


@pytest.mark.parametrize("q,n", SMALL)
def test_string_algebra_is_that_of_the_matrices(q, n):
    rng = np.random.default_rng(q * 10 + n)
    w = np.exp(2j * np.pi / q)
    order = 4 if q == 2 else q
    for _ in range(12):
        x, z = rng.integers(-9, 9, size=(2, 2, n))
        pair = PauliString(x, z, q, rng.integers(order, size=2))
        a, b = pair
        ma, mb = matrix(a), matrix(b)
        assert np.allclose(matrix(a * b), ma @ mb)
        assert np.allclose(ma @ mb, w ** a.commutator(b) * mb @ ma)
        assert a.commutes(b) == np.allclose(ma @ mb, mb @ ma)
        assert np.allclose(matrix(a.inverse()), ma.conj().T)
        for m in range(-3, 6):
            assert np.allclose(matrix(a ** m), np.linalg.matrix_power(ma, m))
        assert a ** (a.phase_order + 3) == a ** 3
        assert np.allclose(matrix(pair.product()), ma @ mb)
        assert np.allclose(np.linalg.matrix_power(matrix(PauliString.weyl(a.x, a.z, q)), q), np.eye(q ** n))
        if n <= 2:
            assert np.allclose(matrix(a + b), np.kron(ma, mb))
        little = a.to_unitary_matrix(endian="little")
        backwards = PauliString(a.x[::-1], a.z[::-1], q, a.phase)
        assert np.allclose(little, matrix(backwards))


@pytest.mark.parametrize("q", PRIMES)
def test_arrays_of_strings_are_the_strings_one_by_one(q):
    rng = np.random.default_rng(q)
    a, b = (PauliString.random(6, q, (3, 4), rng=rng) for _ in range(2))
    powers = rng.integers(-q, q, size=(3, 4))
    one = b.row((0, 0))
    product, scaled, broadcast = a * b, a ** powers, a * one
    for i, j in itertools.product(range(3), range(4)):
        x, y = a.row((i, j)), b.row((i, j))
        assert product.row((i, j)) == x * y and scaled.row((i, j)) == x ** int(powers[i, j])
        assert broadcast.row((i, j)) == x * one and a.commutator(b)[i, j] == x.commutator(y)
        assert (x * y) * one == x * (y * one) and x * x.inverse() == PauliString.identity(6, q)
        assert x * y == (y * x).times_phase((2 if q == 2 else 1) * int(x.commutator(y)))
        assert x ** 5 == x * x * x * x * x and a.weight[i, j] == len(x.pauli_indices())
    rows, others = a.row(1), b.row(2)
    table = rows.commutators(others)
    assert all(table[i, j] == rows.row(i).commutator(others.row(j)) for i in range(4) for j in range(4))
    r = [rows.row(i) for i in range(4)]
    assert rows.product() == r[0] * r[1] * r[2] * r[3]


def test_strings_are_those_of_stim():
    rng = np.random.default_rng(0)
    for n in (0, 1, 3, 40):
        for _ in range(20):
            x, z = rng.integers(2, size=(2, 2, n))
            a, b = PauliString(x, z, 2, rng.integers(4, size=2))
            sa, sb = to_stim(a), to_stim(b)
            assert str(sa) == str(a) and str(sa * sb) == str(a * b) and sa.commutes(sb) == a.commutes(b)
            assert sa.sign == a.sign and sa.weight == a.weight and str(sa + sb) == str(a + b)
            assert str(-sa) == str(-a)
            assert sa.pauli_indices() == a.pauli_indices()
            if 0 < n < 5:
                assert np.allclose(sa.to_unitary_matrix(endian="little"), a.to_unitary_matrix(endian="little"))


@pytest.mark.parametrize("q", PRIMES)
def test_text_reads_back(q):
    rng = np.random.default_rng(q)
    order = 4 if q == 2 else q
    for n in (0, 1, 5):
        many = PauliString(*rng.integers(q, size=(2, 8, n)), q, rng.integers(order, size=8))
        assert PauliString.from_text(str(many).split("\n"), q, n) == many
        assert all(eval(repr(p), {"PauliString": PauliString}) == p for p in many)
        assert many.weyl(many.x, many.z, q, many.weyl_phase) == many


def test_text_forms():
    read = PauliString.from_text
    assert read("-iXYZ_") == read("-i*X0*Y1*Z2", num_qudits=4) and read("XX") == read(" + X_ ") * read("_X")
    assert read("i").phase == 1 and len(read("+")) == 0 and read("1", 3, 2) == PauliString.identity(2, 3)
    p = read("w^2 * X0*Z0^2*Y3^-1", 5)
    assert p.x.tolist() == [1, 0, 0, 4] and p.z.tolist() == [2, 0, 0, 4] and p.weyl_phase == 2
    assert str(p) == "w^2*X0*Z0^2*Y3^4" and str(read("w^-1", 5, 1)) == "w^4"
    assert np.allclose(p.sign, np.exp(4j * np.pi / 5))
    for bad, q in (("XQ", 2), ("w^2*X0*", 3), ("X0^3", 3), ("-X0", 3)):
        with pytest.raises(ValueError):
            read(bad, q)
    with pytest.raises(ValueError, match="more than 1"):
        read("XX", num_qudits=1)


@pytest.mark.parametrize("q", PRIMES)
def test_factors(q):
    rng = np.random.default_rng(q)
    for n in (0, 1, 6):
        p = PauliString.random(n, q, rng=rng)
        again = PauliString.from_factors(p.factors, q, n, p.exponent)
        assert again == p and hash(again) == hash(p) and len({p, again, p.times_phase(1)}) == 2
        assert list(p.factors) == p.pauli_indices()
    assert PauliString.from_factors({3: (-1, q)}, q) == PauliString.from_text("X3^-1", q)
    assert PauliString.from_factors({}, q) == PauliString.from_text("", q)
    assert PauliString.from_text("w^1*X0", q) == PauliString.from_factors({0: (1, 0)}, q, phase=1)
    with pytest.raises(ValueError, match="qudit 3 is not one of 2"):
        PauliString.from_factors({3: (1, 0)}, q, 2)
    with pytest.raises(ValueError, match="no exponent"):
        PauliString.from_text("iX").exponent


def test_string_refusals():
    with pytest.raises(ValueError, match="prime"):
        PauliString([1], [0], 4)
    with pytest.raises(ValueError, match="same shape"):
        PauliString([1, 0], [0], 3)
    with pytest.raises(ValueError, match="integers"):
        PauliString([0.5], [0], 3)
    with pytest.raises(ValueError, match="do not go together"):
        PauliString([1], [0], 3) * PauliString([1], [0], 5)
    with pytest.raises(ValueError, match="read-only"):
        PauliString([1], [0], 3).x[0] = 2


@pytest.mark.parametrize("q", PRIMES)
def test_through_a_circuit(q):
    rng = np.random.default_rng(q)
    c = random_circuit(rng, 7, q, 80)
    a, b = PauliString.random(7, q, (2, 5), rng=rng)
    assert (a * b).after(c) == a.after(c) * b.after(c) and a.after(c).before(c) == a
    assert a.row(0).after(c) == a.after(c).row(0)
    assert CliffordTableau.from_circuit(c)(a) == a.after(c)


# ------------------------------------------------------------------------------------------------
# Tableaus


@pytest.mark.parametrize("q,n", SMALL)
def test_tableaus_are_the_conjugation_by_matrices(q, n):
    rng = np.random.default_rng(q * 10 + n)
    for _ in range(3):
        c, e = (random_circuit(rng, n, q, 25) for _ in range(2))
        u, v = circuit_matrix(c), circuit_matrix(e)
        s, t = CliffordTableau.from_circuit(c), CliffordTableau.from_circuit(e)
        p = PauliString(*rng.integers(q, size=(2, n)), q, 1)
        m = matrix(p)
        assert np.allclose(matrix(s(p)), u @ m @ u.conj().T)
        assert np.allclose(matrix(s.then(t)(p)), v @ u @ m @ (v @ u).conj().T)
        assert np.allclose(matrix(s.inverse()(p)), u.conj().T @ m @ u)
        # The circuit of the tableau is U up to a phase.
        overlap = np.trace(circuit_matrix(s.to_circuit()).conj().T @ u) / q ** n
        assert abs(abs(overlap) - 1) < 1e-9


@pytest.mark.parametrize("q", PRIMES)
def test_tableau_algebra(q):
    rng = np.random.default_rng(q)
    for n in (1, 2, 9):
        c = random_circuit(rng, n, q, 15 * n)
        s, t = CliffordTableau.from_circuit(c), CliffordTableau.random(n, q, rng=rng)
        one = CliffordTableau(n, q)
        assert s.then(s.inverse()) == one == s.inverse().then(s) and one.then(s) == s == s.then(one)
        assert s.then(t).inverse() == t.inverse().then(s.inverse()) and t * s == s.then(t)
        assert CliffordTableau.from_conjugated_generators(xs=t.xs, zs=list(t.zs)) == t
        assert CliffordTableau.from_circuit(t.to_circuit()) == t and one.to_circuit().operations == []
        assert CliffordTableau.from_state(t.to_state()) == t
        assert t.x_output(n - 1) == t(PauliString(np.eye(n, dtype=int)[n - 1], np.zeros(n, dtype=int), q))


def test_tableaus_are_those_of_stim():
    stim = pytest.importorskip("stim")
    rng = np.random.default_rng(1)
    for n in (1, 2, 5, 30):
        for _ in range(5):
            pair = []
            for _ in range(2):
                st = stim.Tableau.random(n)
                xs, zs = ([PauliString.from_text(str(out(k))) for k in range(n)] for out in (st.x_output, st.z_output))
                pair.append((st, CliffordTableau.from_conjugated_generators(xs=xs, zs=zs)))
            (sa, a), (sb, b) = pair
            for theirs, ours in ((sa.then(sb), a.then(b)), (sa * sb, a * b), (sa.inverse(), a.inverse())):
                assert all(str(theirs.x_output(k)) == str(ours.x_output(k)) for k in range(n))
                assert all(str(theirs.z_output(k)) == str(ours.z_output(k)) for k in range(n))
            p = PauliString.random(n, 2, rng=rng)
            assert str(sa(to_stim(p))) == str(a(p))


def test_random_tableaus_are_uniform():
    # The 24 operations on a qubit and the 216 on a qutrit.
    for q, count in ((2, 24), (3, 216)):
        rng = np.random.default_rng(q)
        shots = 40 * count
        seen = {}
        for _ in range(shots):
            t = CliffordTableau.random(1, q, rng=rng)
            key = str(t.xs) + str(t.zs)
            seen[key] = seen.get(key, 0) + 1
        chi = sum((k - 40) ** 2 / 40 for k in seen.values())
        assert len(seen) == count and chi < count + 5 * np.sqrt(2 * count)


def test_square_roots():
    for q in (3, 5, 7, 17, 65537, 2147483629):
        rng = np.random.default_rng(q)
        for a in {0, 1, q - 1, *rng.integers(q, size=30).tolist()}:
            root = _square_root(a, q)
            assert root is None or root * root % q == a
            assert (root is None) == (a != 0 and pow(a, (q - 1) // 2, q) != 1)


def test_images_that_are_no_tableau():
    read = PauliString.from_text
    make = CliffordTableau.from_conjugated_generators
    with pytest.raises(ValueError, match="images of Z_0 and X_0, X0 and X0, do not commute as"):
        make(xs=[read("X0", 3)], zs=[read("X0", 3)])
    with pytest.raises(ValueError, match="images of X_0 and X_1"):
        make(xs=[read("X_"), read("Z_")], zs=[read("Z_"), read("_Z")])
    with pytest.raises(ValueError, match="the image of X_0, .iX, has an imaginary sign"):
        make(xs=[read("iX")], zs=[read("Z")])
    with pytest.raises(ValueError, match="need 2 images"):
        make(xs=[read("XX")], zs=[read("ZZ")])


# ------------------------------------------------------------------------------------------------
# Stabilizers and states


def projector(p):
    """Onto the space with P = 1."""
    m, q = matrix(p), p.dimension
    return sum(np.linalg.matrix_power(m, k) for k in range(q)) / q


def state_vector(state):
    """The projector onto a state of the simulator, the product of those of its stabilizers."""
    zs = CliffordTableau.from_state(state).zs
    out = np.eye(state.dimension ** state.num_qudits, dtype=complex)
    for p in zs:
        out = out @ projector(p)
    return out


@pytest.mark.parametrize("q", PRIMES)
def test_states_from_stabilizers(q):
    rng = np.random.default_rng(q)
    for n in (1, 3, 8):
        t = CliffordTableau.random(n, q, rng=rng)
        assert CliffordTableau.from_stabilizers(t.zs).zs == t.zs
        # Products of them in a random order, with some that follow from others.
        m = rng.integers(q, size=(n + 3, n))
        products = PauliString.stack([(t.zs ** m[k]).product() for k in range(n + 3)])
        made = CliffordTableau.from_stabilizers(products, allow_redundant=True, allow_underconstrained=True)
        # Every string is one of the state: its image under the inverse is a product of Z with no phase.
        back = made.inverse()(products)
        assert not back.x.any() and not back.phase.any()
        # The outputs start with the independent ones, in order.
        assert made.zs.row(0) == next(p for p in products if p.weight)
        part = CliffordTableau.from_stabilizers(t.zs.row(slice(0, 1)), allow_underconstrained=True)
        assert part.zs.row(0) == t.zs.row(0) and CliffordTableau.from_conjugated_generators(xs=part.xs, zs=part.zs)


def outcome(make):
    """What a call returns or raises, to compare."""
    try:
        made = make()
    except ValueError as error:
        return str(error)
    return made.xs, made.zs


@pytest.mark.parametrize("q", (*PRIMES, 32749, 32771))
def test_kernels_give_what_numpy_gives(q, monkeypatch):
    if not _backend.native_supported_isas():
        pytest.skip("needs the C++ extension")
    rng = np.random.default_rng(q)
    for n in (1, 2, 5, 31, 63, 64, 65, 130):
        t = CliffordTableau.from_circuit(random_circuit(rng, n, q, 12 * n))
        u = CliffordTableau.from_circuit(random_circuit(rng, n, q, 12 * n))
        strings = PauliString(*rng.integers(q, size=(2, 3, 2, n)), q, rng.integers(q, size=(3, 2)))
        powers = rng.integers(q, size=(n // 2 + 2, n)) * (rng.random((n // 2 + 2, n)) < 3 / n)
        some = PauliString(0 * powers, powers, q)
        some = t(some)
        wrong = some.times_phase((np.arange(len(powers)) == len(powers) - 1) * (2 if q == 2 else 1))
        lists = [t.zs, some, wrong, t.zs.row(slice(0, n // 2 + 1)), PauliString.stack([*t.zs, t.xs.row(n - 1)]),
                 PauliString.stack([some.row(0), *u.zs])]
        found = []
        for backend in ("native", "numba"):
            monkeypatch.setattr(_clifford_tableau, "_BACKEND", backend)
            both = {"allow_redundant": True, "allow_underconstrained": True}
            found.append([t(strings), t.then(u).xs, t.then(u).zs, t.inverse().xs, t.inverse().zs,
                          *(outcome(lambda given=given, options=options: CliffordTableau.from_stabilizers(given, **options))
                            for given in lists for options in ({}, both))])
        assert found[0] == found[1]
        assert any(isinstance(f, str) for f in found[0]) and any(isinstance(f, tuple) for f in found[0])


@pytest.mark.parametrize("isa", _backend.native_supported_isas())
def test_every_instruction_set(isa, monkeypatch):
    for q in PRIMES:
        rng = np.random.default_rng(q)
        t = CliffordTableau.from_circuit(random_circuit(rng, 70, q, 800))
        expected = t.then(t), CliffordTableau.from_stabilizers(t.zs)
        with monkeypatch.context() as patch:
            patch.setattr(_backend, "native_isa", lambda: isa)
            assert (t.then(t), CliffordTableau.from_stabilizers(t.zs)) == expected


def test_the_same_states_as_stim():
    stim = pytest.importorskip("stim")
    rng = np.random.default_rng(5)
    for n in (1, 2, 6, 20):
        for _ in range(8):
            st = stim.Tableau.random(n)
            given = st.to_stabilizers()
            order = rng.permutation(n)
            given = [given[k] for k in order]
            ours = state_from_stabilizers([PauliString.from_text(str(p)) for p in given])
            theirs = stim.Tableau.from_stabilizers(given).to_stabilizers(canonicalize=True)
            zs = CliffordTableau.from_state(ours).zs
            found = stim.Tableau.from_stabilizers([to_stim(p) for p in zs]).to_stabilizers(canonicalize=True)
            assert found == theirs


def test_clashing_stabilizers_are_named():
    read = PauliString.from_text
    make = CliffordTableau.from_stabilizers
    with pytest.raises(ValueError, match="stabilizers 0 and 2, .XX and .Z_, do not commute"):
        make([read("XX"), read("ZZ"), read("Z_")])
    with pytest.raises(ValueError, match="stabilizer 2 is .YY, and the product of stabilizers 0 . 1 is -YY"):
        make([read("XX"), read("ZZ"), read("YY")], allow_redundant=True)
    with pytest.raises(ValueError, match="stabilizer 2, -YY, is the product of stabilizers 0 . 1.  Pass allow_red"):
        make([read("XX"), read("ZZ"), read("-YY")])
    with pytest.raises(ValueError, match="1 independent stabilizers do not fix a state of 2 qudits"):
        make([read("XX")])
    with pytest.raises(ValueError, match="stabilizer 0 is -_, and the identity"):
        make([read("-_")], allow_redundant=True)
    with pytest.raises(ValueError, match="stabilizer 0, .iX, has an imaginary sign"):
        make([read("iX")])
    a, b = read("X0*X1^2", 3), read("Z0*Z1", 3)
    with pytest.raises(ValueError, match=r"the product of stabilizers 0 \* 1\^2 is"):
        make([a, b, (a * b ** 2).times_phase(1)], allow_redundant=True)
    assert make([a, b, a * b ** 2], allow_redundant=True).zs == PauliString.stack([a, b])
    assert len(make([], num_qudits=2, dimension=3, allow_underconstrained=True)) == 2


@pytest.mark.parametrize("q,n", [(2, 1), (2, 4), (3, 1), (3, 4), (5, 2), (5, 4)])
def test_postselection_is_the_projection(q, n):
    rng = np.random.default_rng(q * 10 + n)
    refused = 0
    for _ in range(25):
        state = CliffordTableau.random(n, q, rng=rng).to_state()
        if rng.random() < 0.5:
            zs = CliffordTableau.from_state(state).zs
            observable = (zs ** rng.integers(q, size=n)).product()
        else:
            observable = PauliString.random(n, q, rng=rng)
        value, before = int(rng.integers(q)), state_vector(state)
        target = projector(observable.times_phase(-value * (2 if q == 2 else 1)))
        weight = np.trace(target @ before).real
        if weight < 1e-9:
            refused += 1
            with pytest.raises(ValueError, match="for certain"):
                postselect_observable(state, observable, value)
            assert np.allclose(state_vector(state), before)
            continue
        postselect_observable(state, observable, value)
        assert np.allclose(state_vector(state), target @ before @ target / weight)
        t = CliffordTableau.from_state(state)
        assert CliffordTableau.from_conjugated_generators(xs=t.xs, zs=t.zs) == t
    assert refused


@pytest.mark.parametrize("q", PRIMES)
def test_postselected_qudits_measure_that_value(q):
    rng = np.random.default_rng(q)
    for _ in range(5):
        state = CliffordTableau.random(6, q, rng=rng).to_state()
        value = int(rng.integers(q))
        postselect(state, 2, value)
        result = state.measure(2)
        assert result.deterministic and result.measurement_value == value
        with pytest.raises(ValueError, match="for certain"):
            postselect(state, [0, 2], (value + 1) % q)
        # The simulator goes on from there.
        state.measure(0)
        assert state.measure(0).deterministic
    state = default_extended_tableau(2, q)
    postselect(state, [0, -1])
    assert not state.phase_vector.any()
    with pytest.raises(ValueError, match="value must be"):
        postselect(state, 0, q)
    with pytest.raises(IndexError):
        postselect(state, 2)


def test_postselection_as_in_stim():
    stim = pytest.importorskip("stim")
    rng = np.random.default_rng(3)
    for _ in range(40):
        n = int(rng.integers(1, 7))
        st = stim.Tableau.random(n)
        sim = stim.TableauSimulator()
        sim.set_inverse_tableau(st.inverse())
        ours = state_from_stabilizers([PauliString.from_text(str(p)) for p in st.to_stabilizers()])
        for _ in range(4):
            p, value = PauliString.random(n, 2, rng=rng), int(rng.integers(2))
            try:
                sim.postselect_observable(to_stim(p), desired_value=bool(value))
            except ValueError:
                with pytest.raises(ValueError):
                    postselect_observable(ours, p, value)
            else:
                postselect_observable(ours, p, value)
            for z in CliffordTableau.from_state(ours).zs:
                assert sim.peek_observable_expectation(to_stim(z)) == 1


@pytest.mark.parametrize("q", (2, 3))
def test_a_tableau_without_qudits(q, monkeypatch):
    for backend in ("auto", "numba"):
        monkeypatch.setattr(_clifford_tableau, "_BACKEND", backend)
        empty = CliffordTableau(0, q)
        assert empty.inverse() == empty == empty.then(empty)
        assert empty(PauliString.identity(0, q, (2, 3))).shape == (2, 3)
        assert empty(PauliString.identity(0, q)).shape == ()


def test_refusals_of_other_numbers_and_states():
    for dimension in (float("inf"), float("nan")):
        with pytest.raises(ValueError):
            PauliString([1], [1], dimension)
    for values in ([1.5], [1.0], [None]):
        with pytest.raises(ValueError, match="integers"):
            PauliString(np.array(values, dtype=object), [1], 3)
    with pytest.raises(ValueError, match="integers"):
        PauliString.from_factors({0: (1.5, 0.7)}, 3)
    with pytest.raises(ValueError, match="integer"):
        PauliString([1], [1], 2.7)
    assert PauliString(np.array([2 ** 70], dtype=object), [1], 3) == PauliString([2 ** 70 % 3], [1], 3)
    composite = WeylTableau(2, 4)
    with pytest.raises(ValueError, match="prime dimension"):
        postselect(composite, 0, 0)
    with pytest.raises(ValueError, match="prime dimension"):
        CliffordTableau.from_state(composite)
