"""
sdim has two P gates at odd q: the ExtendedTableau applies w^(k (k - 1) / 2) and the WeylTableau,
the default at composite q, tau^(k^2).  The phase space engine takes the one of the initial
tableau.  Expected outcomes come from the statevector with the same matrix.
"""

import copy
import functools
import itertools
import random

import numpy as np
import pytest

from sdim import Circuit, Program, _backend, _phase_space as engine
from sdim.tableau.tableau_composite import WeylTableau
from sdim.tableau.tableau_prime import ExtendedTableau
from tests import _statevector

COMPOSITE = (9, 15, 21, 25, 27)
TWO_QUDIT = ("CNOT", "CNOT_INV", "CZ", "CZ_INV", "SWAP")


@pytest.fixture(params=("native", "numba"))
def backend(request, monkeypatch):
    if request.param == "numba":
        monkeypatch.setattr(_backend, "_native", lambda: None)
    elif _backend._native() is None:
        pytest.skip("no extension")


@functools.lru_cache(maxsize=None)
def matrix(q, name, weyl):
    return _statevector.gate_matrix(name, q, {"a": 2} if name == "MUL" else None, weyl)


def apply(state, q, weyl, name, qudits):
    """The state after one gate, with one axis of `state` for each qudit."""
    moved = np.moveaxis(state, qudits, range(len(qudits)))
    shape = moved.shape
    out = matrix(q, name, weyl) @ moved.reshape((q ** len(qudits), -1))
    return np.moveaxis(out.reshape(shape), range(len(qudits)), qudits)


def certain(state, q, qudit, basis):
    """The outcome of M or M_X if it is certain, else None."""
    if basis == "M_X":
        state = apply(state, q, False, "H_INV", [qudit])
    law = (np.abs(np.moveaxis(state, qudit, 0).reshape(q, -1)) ** 2).sum(axis=1)
    k = int(np.argmax(law))
    return k if law[k] > 1 - 1e-9 else None


def build(q, n, gates):
    c = Circuit(n, q)
    for name, *qudits in gates:
        if name == "MUL":
            c.add_gate(name, *qudits, a=2)
        else:
            c.add_gate(name, *qudits)
    return c


def program(c, tableau_type):
    return Program(c) if tableau_type is None else Program(c, tableau=tableau_type(c.num_qudits, c.dimension))


def assert_methods(c, expected, tableau_type=None):
    """Every method gives the expected records, and the phase space shot leaves the tableau's state."""
    tableau = program(c, tableau_type)
    assert tableau.sample_measurements(1, method="tableau")[0].tolist() == expected
    assert program(c, tableau_type).sample_measurements(2, method="frame").tolist() == [expected] * 2
    assert program(c, tableau_type).sample_measurements(2, reference="phase_space").tolist() == [expected] * 2
    points = program(c, tableau_type)
    assert points.sample_measurements(3, method="phase_space").tolist() == [expected] * 3
    for name in ("x_block", "z_block", "phase_vector"):
        assert np.array_equal(getattr(points.stabilizer_tableau, name), getattr(tableau.stabilizer_tableau, name)), name


@pytest.mark.parametrize("word", ("H P H H H P H", "H P H H P_INV H", "H P_INV H H P H"))
@pytest.mark.parametrize("q", COMPOSITE)
def test_named(q, word, backend):
    gates = [(name, 0) for name in word.split()]
    c = build(q, 1, gates + [("M", 0)])
    for tableau_type, weyl in ((None, True), (WeylTableau, True), (ExtendedTableau, False)):
        state = np.eye(q, dtype=complex)[0]
        for name, qudit in gates:
            state = apply(state, q, weyl, name, [qudit])
        expected = certain(state, q, 0, "M")
        if weyl:
            assert expected == 0
        assert_methods(c, [expected], tableau_type)


@pytest.mark.parametrize("tableau_type,weyl", ((None, None), (WeylTableau, True), (ExtendedTableau, False)))
@pytest.mark.parametrize("q", (3, 5) + COMPOSITE)
def test_every_short_word(q, tableau_type, weyl):
    """Every word over H, P and P_INV of up to 6 gates whose outcome is certain."""
    if weyl is None:        # the class that Program makes by default
        weyl = not _statevector._is_prime(q)
    found = 0
    for length in range(1, 7):
        for word in itertools.product(("H", "P", "P_INV"), repeat=length):
            state = np.eye(q, dtype=complex)[0]
            for name in word:
                state = apply(state, q, weyl, name, [0])
            expected = certain(state, q, 0, "M")
            if expected is None or "H" not in word or not {"P", "P_INV"} & set(word):
                continue
            found += 1
            c = build(q, 1, [(name, 0) for name in word] + [("M", 0)])
            p = program(c, tableau_type)
            assert p.sample_measurements(1, method="phase_space").tolist() == [[expected]], word
            assert program(c, tableau_type).sample_measurements(1, method="tableau").tolist() == [[expected]], word
    assert found > 20


def certain_circuit(rng, q, n):
    """A random circuit whose every record, mid-circuit ones and resets included, is certain."""
    weyl = True
    state = np.zeros((q,) * n, dtype=complex)
    state[(0,) * n] = 1
    one = ("H", "H", "H_INV", "P", "P", "P_INV", "P_INV", "X", "Z", "MUL")
    gates, records, measurements = [], [], rng.randrange(1, 5)
    for _ in range(200):
        if len(records) == measurements:
            break
        segment, after = [], state
        for _ in range(rng.randrange(1, 9)):
            if n > 1 and rng.random() < 0.15:
                gate = (rng.choice(TWO_QUDIT), *rng.sample(range(n), 2))
            else:
                gate = (rng.choice(one), rng.randrange(n))
            segment.append(gate)
            after = apply(after, q, weyl, gate[0], list(gate[1:]))
        a = rng.randrange(n)
        name = rng.choice(("M", "M", "M_X", "RESET"))
        value = certain(after, q, a, "M_X" if name == "M_X" else "M")
        if value is None:
            continue
        gates += segment + [(name, a)]
        records.append(value)
        state = after
        if name == "RESET":
            state = np.moveaxis(state, a, 0)
            state = np.roll(state, -value, axis=0)
            state = np.moveaxis(state, 0, a)
    return build(q, n, gates), records


@pytest.mark.parametrize("q", COMPOSITE)
def test_random_certain_circuits(q):
    rng = random.Random(q)
    done = 0
    while done < 2000:
        c, records = certain_circuit(rng, q, 1 if done % 4 else 2)
        if records:
            assert_methods(c, records)
            done += 1


@pytest.mark.parametrize("q", (3, 5) + COMPOSITE)
def test_the_state_left_behind(q, backend):
    """The tableau of a shot, with its random outcome m, takes P_INV H_INV back to |m>."""
    first = Program(build(q, 1, [("H", 0), ("M", 0), ("H", 0), ("P", 0)]))
    for _ in range(5):
        m = first.sample_measurements(1, method="phase_space")[0, 0]
        back = Program(build(q, 1, [("P_INV", 0), ("H_INV", 0), ("M", 0)]),
                       tableau=copy.deepcopy(first.stabilizer_tableau))
        assert back.sample_measurements(1, method="tableau")[0, 0] == m


def test_a_new_initial_tableau_of_another_class():
    c = build(9, 1, [(name, 0) for name in "H P H H H P H".split()] + [("M", 0)])
    p = Program(c, tableau=ExtendedTableau(1, 9))
    for tableau_type, expected in ((ExtendedTableau, 1), (WeylTableau, 0), (ExtendedTableau, 1)):
        p.initial_tableau = tableau_type(1, 9)
        assert p.sample_measurements(1, method="phase_space").tolist() == [[expected]]


@pytest.mark.skipif(_backend._native() is None, reason="no extension")
@pytest.mark.parametrize("weyl", (None, False, True))
@pytest.mark.parametrize("q", (5, 9, 2147483645))
def test_both_compilers(q, weyl, monkeypatch):
    rng = random.Random(q)
    gates = [(rng.choice(("H", "P", "P_INV")), 0) for _ in range(40)] + [("M", 0)]
    ir = Program._build_ir([build(q, 1, gates)], 1, sample_noise=False)[0]
    native = engine.compile_ir(ir, 1, q, weyl=weyl)
    monkeypatch.setattr(_backend, "_native", lambda: None)
    plain = engine.compile_ir(ir, 1, q, weyl=weyl)
    assert np.array_equal(native.steps, plain.steps) and np.array_equal(native.records, plain.records)
