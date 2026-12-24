"""Strings of one-qudit Clifford operations, tableau iterators, sums, powers and parts, against matrices and Stim."""
import itertools

import numpy as np
import pytest

from sdim import Circuit, Program
from sdim._clifford_string import _NAMES, CliffordString
from sdim._clifford_tableau import (CliffordTableau, current_inverse_tableau, do_tableau, measure_kickback,
                                    set_inverse_tableau)
from sdim._expectation import expectation_phases
from sdim._pauli_string import PauliString
from tests.test_clifford_tableau import circuit_matrix, matrix, to_stim

PRIMES = (2, 3, 5, 7, 65537, 2147483629)


def to_stim_tableau(tableau):
    import stim

    return stim.Tableau.from_conjugated_generators(xs=[to_stim(p) for p in tableau.xs], zs=[to_stim(p) for p in tableau.zs])


# --------------------------------------------------------------------------------------------
# Strings of operations


@pytest.mark.parametrize("q", PRIMES)
def test_string_algebra_is_that_of_the_tableaus(q):
    rng = np.random.default_rng(q)
    for n in (1, 2, 5):
        a, b, c = (CliffordString.random(n, q, rng=rng) for _ in range(3))
        assert CliffordTableau.from_conjugated_generators(xs=a.to_tableau().xs, zs=a.to_tableau().zs) == a.to_tableau()
        assert (a * b).to_tableau() == a.to_tableau() * b.to_tableau()
        assert a.then(b) == b * a and (a * b) * c == a * (b * c)
        assert a * a.inverse() == CliffordString(n, q) == a.inverse() * a
        assert (a + b).to_tableau() == a.to_tableau() + b.to_tableau()
        assert (a * 3)[n:2 * n] == a and len(0 * a) == 0 and 2 * a == a + a
        for power in (-3, -1, 0, 1, 2, 5, q, 10 ** 30):
            assert (a ** power).to_tableau() == a.to_tableau() ** power
        strings = PauliString.random(n, q, (2, 3), rng=rng)
        assert a(strings) == a.to_tableau()(strings)
        assert a(strings.row((1, 2))) == a.to_tableau()(strings.row((1, 2)))
        one = np.ones(n, dtype=np.int64)
        for (bare, powers), word in ((a.x_outputs(), (one, 0 * one)), (a.y_outputs(), (one, one)), (a.z_outputs(), (0 * one, one))):
            whole = a(PauliString.weyl(*word, q))
            assert not bare.weyl_phase.any() and bare.times_phase((2 if q == 2 else 1) * int(powers.sum() % q)) == whole


@pytest.mark.parametrize("q", (2, 3, 5))
def test_an_operation_is_the_conjugation_by_its_circuit(q):
    rng = np.random.default_rng(q)
    a = CliffordString.random(3, q, rng=rng)
    u = circuit_matrix(a.to_circuit())
    for p in (PauliString.random(3, q, rng=rng) for _ in range(5)):
        assert np.allclose(u @ matrix(p) @ u.conj().T, matrix(a(p)))


@pytest.mark.parametrize("q, count", ((2, 24), (3, 216), (5, 3000)))
def test_all_operations_and_their_names(q, count):
    every = CliffordString.all_cliffords_string(q)
    assert len(every) == count
    keys = {(*x, *z) for x, z in zip(np.column_stack((every.xs.x, every.xs.z, every.xs.phase)).tolist(),
                                     np.column_stack((every.zs.x, every.zs.z, every.zs.phase)).tolist())}
    assert len(keys) == count
    assert every * every.inverse() == CliffordString(count, q)
    if q == 2:
        assert str(every) == ",".join(_NAMES) and CliffordString(str(every)) == every
    names = "I,X,X_INV,Z,Z_INV,H,H_INV,P,P_INV"
    circuit = Circuit(9, q)
    for k, name in enumerate(names.split(",")[1:], 1):
        circuit.add_gate(name, k)
    assert CliffordString(circuit) == CliffordString(names, q)
    if q > 2:
        assert str(CliffordString(names, q)) == names
        assert str(CliffordString.random(4, q, rng=1)).count("->") > 0


@pytest.mark.parametrize("q", (2, 3))
def test_random_operations_are_uniform(q):
    every = CliffordString.all_cliffords_string(q)
    drawn = CliffordString.random(400 * len(every), q, rng=3)
    keys = [np.column_stack([part for rows in (s.xs, s.zs) for part in (rows.x, rows.z, rows.phase)]) for s in (every, drawn)]
    weights = 5 ** np.arange(6)
    index = np.searchsorted(np.sort(keys[0] @ weights), keys[1] @ weights)
    counts = np.bincount(index, minlength=len(every))
    assert len(counts) == len(every)
    assert ((counts - 400.0) ** 2 / 400).sum() < len(every) + 6 * np.sqrt(2 * len(every))


def test_strings_are_those_of_stim():
    stim = pytest.importorskip("stim")
    names = str(stim.CliffordString.all_cliffords_string())
    assert ",".join(_NAMES) == names
    ours, theirs = CliffordString(names), stim.CliffordString(names)
    for k, name in enumerate(names.split(",")):
        assert to_stim_tableau(ours[k]) == stim.gate_data(name).tableau
    rng = np.random.default_rng(1)
    for _ in range(5):
        order = rng.permutation(24).tolist()
        shuffled = ",".join(names.split(",")[k] for k in order)
        assert str(ours * CliffordString(shuffled)) == str(theirs * stim.CliffordString(shuffled))
    for power in (-5, -1, 0, 1, 2, 3, 12000001):
        assert str(ours ** power) == str(theirs ** power)
    for ours_out, theirs_out in ((ours.x_outputs(), theirs.x_outputs()), (ours.y_outputs(), theirs.y_outputs()),
                                 (ours.z_outputs(), theirs.z_outputs())):
        assert to_stim(ours_out[0]) == theirs_out[0] and ours_out[1].tolist() == theirs_out[1].astype(int).tolist()
    assert str(ours[3:20:4]) == str(theirs[3:20:4]) and str(ours + ours[:2]) == str(theirs + theirs[:2])
    assert str(CliffordString("S,X,X") * CliffordString("S,Z,H")) == "Z,Y,SQRT_Y"
    assert str(CliffordString(PauliString.from_text("-XYZ_"))) == str(stim.CliffordString(stim.PauliString("-XYZ_")))


def test_a_string_changes_in_place():
    a = CliffordString("I,I,I,I,I")
    same, copy = a, a.copy()
    a[1] = "H"
    a[2:] = "SQRT_X"
    a[-1] = CliffordString("S")[0]
    assert str(a) == "I,H,SQRT_X,SQRT_X,S" and str(copy) == "I,I,I,I,I"
    a[::2] = CliffordString("X,Y,Z")
    assert str(a) == "X,H,Y,SQRT_X,Z"
    a += CliffordString("H")
    a *= CliffordString("X,H,Y,SQRT_X,Z,S")
    assert a is same and str(a[:5]) == "I,I,I,X,I"
    a **= 0
    a *= 2
    assert a is same and a == CliffordString(12)
    assert [str(CliffordString([part])) for part in CliffordString("H,S")] == ["H", "S"]
    for wrong, error in ((lambda: CliffordString("H,CX"), ValueError), (lambda: CliffordString("S", 3), ValueError),
                         (lambda: CliffordString([1]), TypeError), (lambda: a[12], IndexError),
                         (lambda: a.__setitem__(slice(0, 2), CliffordString("H")), ValueError),
                         (lambda: a * CliffordString(3), ValueError), (lambda: a + CliffordString(1, 3), ValueError),
                         (lambda: a * -1, ValueError), (lambda: a.__setitem__(0, 1), TypeError)):
        with pytest.raises(error):
            wrong()
    circuit = Circuit(2, 2)
    circuit.add_gate("CNOT", 0, 1)
    with pytest.raises(ValueError):
        CliffordString(circuit)


# --------------------------------------------------------------------------------------------
# Tableaus


@pytest.mark.parametrize("q", PRIMES)
def test_parts_of_tableaus(q):
    rng = np.random.default_rng(q)
    for n in (1, 3, 4):
        u, v = CliffordTableau.random(n, q, rng=rng), CliffordTableau.random(2, q, rng=rng)
        inverse = u.inverse()
        for k in (*range(n), -1):
            assert u.inverse_x_output(k) == inverse.x_output(k) and u.inverse_z_output(k) == inverse.z_output(k)
            assert u.inverse_y_output(k) == inverse.y_output(k)
            assert u(u.inverse_y_output(k)) == PauliString.from_factors({k % n: (1, 1)}, q, n)
        both = u + v
        left, right = PauliString.random(n, q, rng=rng), PauliString.random(2, q, rng=rng)
        assert both(left + right) == u(left) + v(right)
        assert u ** 3 == u.then(u).then(u) and u ** -2 == (u ** 2).inverse() and u ** 0 == CliffordTableau(n, q)
        with pytest.raises(IndexError):
            u.inverse_x_output(n)
        p = PauliString.random(n, q, rng=rng)
        as_operation = CliffordTableau.from_pauli_string(p)
        other = PauliString.random(n, q, rng=rng)
        assert as_operation(other) == p * other * p.inverse()
        assert as_operation.to_pauli_string() == PauliString.weyl(p.x, p.z, q)
    with pytest.raises(ValueError):
        both.to_pauli_string()


@pytest.mark.parametrize("q", PRIMES)
def test_append_and_prepend(q):
    rng = np.random.default_rng(q)
    for _ in range(5):
        u, gate = CliffordTableau.random(4, q, rng=rng), CliffordTableau.random(2, q, rng=rng)
        targets = rng.permutation(4)[:2].tolist()
        # The gate on all qudits, with the targets first and the rest after them.
        order = np.argsort(targets + [k for k in range(4) if k not in targets])
        wide = gate + CliffordTableau(2, q)
        wide = CliffordTableau._of(*(PauliString(part.x[order][:, order], part.z[order][:, order], q, part.phase[order])
                                     for part in (wide.xs, wide.zs)))
        after, before = u.copy(), u.copy()
        after.append(gate, targets)
        before.prepend(gate, targets)
        assert after == u.then(wide) and before == wide.then(u)
    for wrong in ([0], [0, 0], [0, 4]):
        with pytest.raises((ValueError, IndexError)):
            u.append(gate, wrong)


def test_tableaus_are_those_of_stim():
    stim = pytest.importorskip("stim")
    rng = np.random.default_rng(2)
    for _ in range(5):
        u, gate = CliffordTableau.random(5, rng=rng), CliffordTableau.random(2, rng=rng)
        theirs = to_stim_tableau(u)
        for k in range(5):
            assert to_stim(u.y_output(k)) == theirs.y_output(k)
            assert to_stim(u.inverse_x_output(k)) == theirs.inverse_x_output(k)
            assert to_stim(u.inverse_y_output(k)) == theirs.inverse_y_output(k)
            assert to_stim(u.inverse_z_output(k)) == theirs.inverse_z_output(k)
        assert to_stim_tableau(u + gate) == theirs + to_stim_tableau(gate)
        assert to_stim_tableau(u ** -3) == theirs ** -3
        u.append(gate, [3, 1])
        theirs.append(to_stim_tableau(gate), [3, 1])
        assert to_stim_tableau(u) == theirs
        u.prepend(gate, [0, 4])
        theirs.prepend(to_stim_tableau(gate), [0, 4])
        assert to_stim_tableau(u) == theirs
        p = PauliString.random(5, rng=rng)
        assert to_stim_tableau(CliffordTableau.from_pauli_string(p)) == to_stim(PauliString.weyl(p.x, p.z)).to_tableau()
    for n, unsigned in ((1, False), (1, True), (2, True)):
        ours = [str(to_stim_tableau(t)) for t in CliffordTableau.iter_all(n, unsigned=unsigned)]
        assert sorted(ours) == sorted(map(str, stim.Tableau.iter_all(n, unsigned=unsigned)))


@pytest.mark.parametrize("n, q, unsigned, count", ((0, 2, False, 1), (1, 2, False, 24), (2, 2, False, 11520), (1, 3, False, 216),
                                                    (1, 5, True, 120), (1, 7, True, 336), (2, 3, True, 51840)))
def test_every_tableau_once(n, q, unsigned, count):
    seen = set()
    for k, tableau in enumerate(CliffordTableau.iter_all(n, q, unsigned=unsigned)):
        seen.add(b"".join(part.tobytes() for rows in (tableau.xs, tableau.zs) for part in (rows.x, rows.z, rows.phase)))
        if k % 97 == 0:
            CliffordTableau.from_conjugated_generators(xs=tableau.xs, zs=tableau.zs)
    assert len(seen) == k + 1 == count
    with pytest.raises(ValueError):
        CliffordTableau.iter_all(6, 7)


# --------------------------------------------------------------------------------------------
# Pauli strings


def test_every_pauli_string_as_in_stim():
    stim = pytest.importorskip("stim")
    for options in ({}, {"min_weight": 1, "max_weight": 2}, {"min_weight": 2}, {"max_weight": 0}, {"min_weight": 4},
                    {"max_weight": 9}):
        for n in (0, 1, 3):
            assert [to_stim(p) for p in PauliString.iter_all(n, **options)] == list(stim.PauliString.iter_all(n, **options))
    assert ([to_stim(p) for p in PauliString.iter_all(3, allowed="ZX")]
            == list(stim.PauliString.iter_all(3, allowed_paulis="ZX")))


def test_every_pauli_string_at_odd_q():
    every = list(PauliString.iter_all(2, 3))
    assert len({(*p.x.tolist(), *p.z.tolist()) for p in every}) == len(every) == 81
    assert [int(p.weight) for p in every] == sorted(int(p.weight) for p in every)
    # The strings of X alone, on a dimension where nobody could go through all of them.
    some = list(itertools.islice(PauliString.iter_all(3, 2147483629, min_weight=1, allowed=[(1, 0), (-1, 0)]), 7))
    assert [p.factors for p in some[:2]] == [{0: (1, 0)}, {0: (2147483628, 0)}] and some[6].weight == 2
    for wrong in ("X", [(0, 0)], [(1, 0), (4, 0)]):
        with pytest.raises(ValueError):
            PauliString.iter_all(2, 3, allowed=wrong)


@pytest.mark.parametrize("q", (2, 3))
def test_hermitian_strings(q):
    for p in PauliString.iter_all(2, q):
        for phase in range(p.phase_order):
            u = matrix(p.times_phase(phase))
            assert p.times_phase(phase).is_hermitian == np.allclose(u, u.conj().T)


# --------------------------------------------------------------------------------------------
# States


@pytest.mark.parametrize("q", PRIMES)
def test_states_take_and_give_tableaus(q):
    rng = np.random.default_rng(q)
    u, gate = CliffordTableau.random(4, q, rng=rng), CliffordTableau.random(2, q, rng=rng)
    state = CliffordTableau(4, q).to_state()
    set_inverse_tableau(state, u.inverse())
    assert current_inverse_tableau(state) == u.inverse()
    do_tableau(state, gate, [2, 0])
    u.append(gate, [2, 0])
    assert CliffordTableau.from_state(state) == u
    small = CliffordTableau.random(2, q, rng=rng)
    set_inverse_tableau(state, small.inverse())
    assert CliffordTableau.from_state(state) == small + CliffordTableau(2, q)
    assert [state.measure(k).measurement_value for k in (2, 3)] == [0, 0]
    with pytest.raises(ValueError):
        set_inverse_tableau(state, CliffordTableau(5, q))
    with pytest.raises(ValueError):
        do_tableau(state, CliffordTableau(1, 3 if q == 2 else 2), [0])


@pytest.mark.parametrize("q", PRIMES)
def test_kickback_goes_to_the_next_value(q):
    rng = np.random.default_rng(q)
    unit, random_ones = 2 if q == 2 else 1, 0
    for _ in range(12):
        state = CliffordTableau.random(4, q, rng=rng).to_state()
        for qudit in rng.permutation(4).tolist():
            before = CliffordTableau.from_state(state)
            value, kick = measure_kickback(state, qudit)
            z = PauliString.from_factors({qudit: (0, 1)}, q, 4)
            assert int(expectation_phases(state, z)) == unit * value
            if kick is None:
                assert int(expectation_phases(before.to_state(), z)) == unit * value
                continue
            random_ones += 1
            assert not kick.weyl_phase
            after = CliffordTableau.from_state(state)
            moved = after.then(CliffordTableau.from_pauli_string(kick)).to_state()
            assert int(expectation_phases(moved, z)) == unit * ((value + 1) % q)
            # It is the state that the other outcome leaves: all of the old stabilizers that commute with Z keep their value.
            from sdim._clifford_tableau import postselect
            other = before.to_state()
            postselect(other, qudit, (value + 1) % q)
            assert not expectation_phases(other, CliffordTableau.from_state(moved).zs).any()
    assert random_ones
    with pytest.raises(IndexError):
        measure_kickback(state, 4)


def test_kickback_of_a_program_state():
    circuit = Circuit(3, 2)
    circuit.add_gate("H", 0)
    circuit.add_gate("CNOT", 0, 1)
    program = Program(circuit)
    program.simulate()
    state = program.stabilizer_tableau
    assert measure_kickback(state, 2) == (0, None)
    assert str(measure_kickback(state, 1)[1]) in ("+XX_", "+XXZ")


@pytest.mark.parametrize("q", (2, 3, 5, 65537, 2147483629))
def test_the_forms_and_their_products_against_formulas_written_here(q, monkeypatch):
    """Every product, inverse and part, with and without the extension, at lengths around a word of 64."""
    def parts(s):
        return [(int(a.x[0]), int(b.x[0]), int(a.z[0]), int(b.z[0]), int(a.weyl_phase) // unit,
                 int(b.weyl_phase) // unit) for a, b in zip(s.xs, s.zs)]

    def image(p, x, z):
        a, b, c, d, r, s = p
        phase = r * x + s * z
        if q == 2 and x and z:
            phase += (1 + a * c + b * d + 2 * b * c - ((a + b) % 2) * ((c + d) % 2)) % 4 // 2
        return (a * x + b * z) % q, (c * x + d * z) % q, phase % q

    def product(first, second):
        a, b, c, d, r, s = second
        xa, xc, xr = image(first, a, c)
        zb, zd, zr = image(first, b, d)
        return xa, zb, xc, zd, (xr + r) % q, (zr + s) % q

    unit = 2 if q == 2 else 1
    for n in (0, 1, 63, 64, 65, 130):
        a, b = CliffordString.random(n, q, rng=n), CliffordString.random(n, q, rng=n + 1)
        expected = [product(*pair) for pair in zip(parts(a), parts(b))]
        identity = [(1, 0, 0, 1, 0, 0)] * n
        for native in (True, False):
            if not native:
                monkeypatch.setattr("sdim._backend._native", lambda: None)
            assert parts(a * b) == expected and parts(a * a.inverse()) == identity == parts(a.inverse() * a)
            assert parts(a ** 3) == parts(a * a * a) and parts(a ** -2) == parts(a.inverse() * a.inverse())
            monkeypatch.undo()
        assert eval(repr(a)) == a == CliffordString(str(a), q)
        assert parts(a + b) == parts(a) + parts(b) and parts(a[1:]) == parts(a)[1:] and parts(a * 2) == parts(a) * 2
        assert CliffordString(n, q) * a == a == a * CliffordString(n, q) == a.copy()
        if n:
            c = a.copy()
            c[-1] = b[0]
            assert parts(c) == parts(a)[:-1] + parts(b)[:1] and c[n - 1] == b[0]

        with pytest.raises(ValueError):
            CliffordString("(X -> X0; Z -> X0)", q)


# --------------------------------------------------------------------------------------------
# Integers outside 64 bits


@pytest.mark.parametrize("q", PRIMES)
@pytest.mark.parametrize("big", (10 ** 20, -10 ** 20, 2 ** 64 - 1, 3 ** 90 + 1))
def test_pauli_strings_take_any_integer(q, big):
    p = PauliString([1, q - 1, 2], [1, 1, q - 2], q, 1)
    order = p.phase_order
    moved = p.times_phase(big)
    assert int(moved.phase) == (1 + big) % order and np.array_equal(moved.x, p.x) and np.array_equal(moved.z, p.z)
    assert int(PauliString([1], [1], q, big).phase) == big % order
    assert PauliString([big, 1], [0, big], q) == PauliString([big % q, 1], [0, big % q], q)
    # The power by squaring, from products only.
    base, power, left = p if big > 0 else p.inverse(), PauliString([0] * 3, [0] * 3, q), abs(big)
    while left:
        if left & 1:
            power = power * base
        base, left = base * base, left >> 1
    assert p ** big == power
    # Arrays with such an integer.
    several = p.times_phase([big, 1])
    assert several.phase.tolist() == [(1 + big) % order, 2 % order]
    powers = p ** np.array([big, 1], dtype=object)
    assert np.array_equal(powers.x, [power.x, p.x]) and np.array_equal(powers.z, [power.z, p.z])
    assert powers.phase.tolist() == [int(power.phase), int(p.phase)]


@pytest.mark.parametrize("wrong", (1.0, [1.0, 2], [2 ** 64 - 1, 1.5], np.array([1.0]), np.float64(1), ["1"]))
def test_pauli_strings_refuse_what_is_no_integer(wrong):
    p = PauliString([1], [1], 3)
    with pytest.raises(ValueError, match="must hold integers"):
        p.times_phase(wrong)
    with pytest.raises(ValueError, match="must hold integers"):
        p ** wrong


@pytest.mark.parametrize("q", (2, 3, 5))
def test_powers_of_every_operation_are_repeated_products(q):
    string = CliffordString.random(100, q, rng=1) if q == 5 else CliffordString.all_cliffords_string(q)
    want = CliffordString(len(string), q)
    for exponent in range(80):
        assert string ** exponent == want
        want = want * string


@pytest.mark.parametrize("q", (2, 3, 5))
def test_a_string_made_from_another_has_its_own_operations(q):
    names = ["H", "X", "P", "Z"]
    string = CliffordString(names, q)
    for made in (CliffordString(string), string ** 1, string * 1, string[:], string.copy()):
        view = string[:]
        made[0] = "X"
        made[1:] = made[:-1]
        assert string == view == CliffordString(names, q)
        assert made == CliffordString(["X", "X", "X", "P"], q)


def test_an_operation_that_is_read_can_be_changed():
    string = CliffordString("H,H", 5)
    one = string[0]
    one.append(one, [0])
    assert string[0] == string[1] != one
