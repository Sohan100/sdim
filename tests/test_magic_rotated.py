"""
Columns of `PAULI_EXPECTATION` declarations that read a rotated axis (section 24.6 of sdim/tableau/MAGIC.md).

Each column is checked against the state vector, for every single fault with every combination of the detectors, and
for sets of faults. A refusal is checked to be true. The columns at q = 2 are compared with xtim's.
"""
from __future__ import annotations

import itertools
import os
import re
import warnings
from collections import Counter

import numpy as np
import pytest

from sdim import Circuit, magic
from sdim._magic_columns import expectation_columns
from sdim._magic_decisions import _absolute
from sdim._magic_expectations import _commute, expectation_model
from sdim._magic_lines import _alternative_laws
from sdim.stim_io import to_stim

from . import _statevector as sv
from .test_magic_expectations import _frame_fn, _weyl

MagicCircuitError, pattern_lines = magic.MagicCircuitError, magic.pattern_lines
LARGE = (65537, 1000003, 2147483629)


def _circuit(q, seed):
    """A small circuit with T gates, noise, measurements and deterministic detectors, and three declarations."""
    r = np.random.default_rng([q, seed])
    n = int(r.integers(1, {2: 4}.get(q, 3)))
    c = Circuit(n + 1, q)
    records = places = 0
    for a in range(n):
        if r.random() < 0.7:
            c.add_gate("H", a)
    for _ in range(int(r.integers(4, 12))):
        x, a = r.random(), int(r.integers(n))
        b = (a + 1 + int(r.integers(max(n - 1, 1)))) % n
        if x < 0.4:
            c.add_gate(("T", "T_INV")[int(r.integers(2))], a)
        elif x < 0.65:
            if places < (4 if q < 5 else 3):
                places += 1
                if r.random() < 0.8:
                    c.add_gate("N1", a, prob=0.01, noise_channel="dfp"[int(r.integers(3))])
                else:
                    c.add_gate("N1", a, pauli_probs={(1, 1): 0.01})
        elif x < 0.8 and n > 1:
            c.add_gate(("CNOT", "CZ")[int(r.integers(2))], a, b)
        elif x < 0.9:
            c.add_gate(("H", "P")[int(r.integers(2))], a)
        else:
            c.add_gate(("M", "M_X")[int(r.integers(2))], a)
            records += 1
    c.add_gate("N1", n, prob=0.01)
    c.add_gate("M", n)
    c.add_gate("DETECTOR", expr="rec[-1]")
    if records:
        leaves = [rec for p, rec, _ in sv.branches(c, with_noise=False) if p > 1e-12]
        found = 0
        for f in itertools.product(range(q), repeat=records):
            if found < 2 and any(f) and next(v for v in f if v) == 1 \
                    and len({sum(a * b for a, b in zip(f, rec)) % q for rec in leaves}) == 1:
                c.add_gate("DETECTOR", expr=" + ".join(f"{v}*rec[{i}]" for i, v in enumerate(f) if v))
                found += 1
    declared = []
    for _ in range(3):
        on = sorted(r.choice(n, size=int(r.integers(1, n + 1)), replace=False).tolist())
        text = "*".join("XYZ"[int(r.integers(3))] + str(a) for a in on)
        frame = f"{int(r.integers(1, q))}*rec[{int(r.integers(records))}]" if records and r.random() < 0.3 else ""
        declared.append((text, frame))
    return c, declared


def _with(c, pauli, frame):
    out = Circuit(c.num_qudits, c.dimension)
    out.operations.extend(c.operations)
    out.add_gate("PAULI_EXPECTATION", index=0, pauli=pauli, **({"expr": frame} if frame else {}))
    return out


def _detectors(c):
    out, seen = [], 0
    for op in c.operations:
        seen += op.name in ("M", "M_X")
        if op.name == "DETECTOR":
            out.append(_frame_fn(_absolute(op.params["expr"], seen, "D"), c.dimension))
    return out


def _truth(c, faults, operator, frame, detectors):
    """E[P w^frame w^(J . D)] for every J, as an array over J."""
    q = c.dimension
    w = np.exp(2j * np.pi / q)
    out = np.zeros((q,) * len(detectors), complex)
    for p, rec, psi in sv.branches(c, faults, with_noise=False):
        v = psi.reshape(-1)
        x = [f(rec) for f in detectors]
        value = p * np.vdot(v, operator @ v) * w ** frame(rec)
        for J in np.ndindex(*out.shape):
            out[J] += value * w ** (sum(a * b for a, b in zip(J, x)) % q)
    return out


def _faults(model, chosen):
    return [sv.Fault(int(model.noise_instruction[model.fault_gate[r]]), int(model.fault_qudit[r]),
                     v * (int(model.fault_kind[r]) == 0), v * (int(model.fault_kind[r]) == 1))
            for m, coefficients in chosen for r, v in zip(model.rows(m), coefficients)]


def _true_refusal(em, k, seed) -> bool:
    """Whether some faults give a value to an expectation that is 0 without noise."""
    model = em.mechanisms()
    q = em.dimension
    for m in range(model.num_mechanisms):
        for coefficients in itertools.product(range(q), repeat=len(model.rows(m))):
            if not em.value(k, [(m, coefficients)]).zero:
                return True
    r = np.random.default_rng(seed)
    for _ in range(2000):
        chosen = r.choice(model.num_mechanisms, size=int(r.integers(1, model.num_mechanisms + 1)), replace=False)
        if not em.value(k, [(int(m), tuple(int(v) for v in r.integers(q, size=len(model.rows(int(m))))))
                            for m in chosen]).zero:
            return True
    return False


def _check(c, declared, em, i, seed, seen):
    q, w = c.dimension, np.exp(2j * np.pi / c.dimension)
    pauli, frame = declared[i]
    detectors = _detectors(c)
    operator, read = _weyl(q, em.paulis[i], c.num_qudits), _frame_fn(frame, q)
    clean = _truth(c, [], operator, read, detectors)
    start = clean.flat[0]
    try:
        columns = expectation_columns(_with(c, pauli, frame))
    except MagicCircuitError as error:
        assert error.code == "ROTATED_EXPECTATION"
        if "is 0 without noise" in str(error):
            assert abs(start) < 1e-9 and _true_refusal(em, i, seed), (seed, i)
            seen["refused, from 0"] += 1
        else:
            assert "do not add up" in str(error) and abs(start) > 1e-9, (seed, i, str(error))
            seen["refused, phases"] += 1
        return
    if columns.dropped:
        # The mean is 0, or the records that the reason names fix the value in every shot.
        assert abs(start) < 1e-9 or "it is the same in every shot" in columns.dropped[0][1], (seed, i)
        seen["dropped"] += 1
        return
    model = columns.model
    target = int(model._axes.num_targets) - 1
    laws: dict = {}
    for m in range(model.num_mechanisms):
        for alternative, law in _alternative_laws(model, m, model.rows(m)):
            if columns.records is not None and m in columns.records.mechanisms:
                law = columns.records.extend(m, alternative, law)
            laws[m, alternative.coefficients] = law
            truth = _truth(c, _faults(model, [(m, alternative.coefficients)]), operator, read, detectors)
            if abs(start) < 1e-9:
                assert abs(truth.flat[0]) < 1e-9, (seed, i)
            elif any(target in row for row in law.basis):
                for J in np.ndindex(*truth.shape):
                    def dot(row):
                        return (row.get(target, 0) + sum(j * row.get(t, 0) for t, j in enumerate(J))) % q
                    factor = 0 if any(dot(row) for row in law.basis) else w ** dot(law.offset)
                    assert abs(truth[J] - factor * clean[J]) < 1e-9, (seed, i, J)
                seen["record, tied" if all(set(row) != {target} for row in law.basis) else "record, coin"] += 1
            else:
                assert abs(truth.flat[0] - w ** law.offset.get(target, 0) * start) < 1e-9, (seed, i)
                seen["phase"] += 1
    seen["always 0" if abs(start) < 1e-9 else "not 0"] += 1
    r = np.random.default_rng(seed)
    for _ in range(6 if model.num_mechanisms > 1 else 0):
        size = int(r.integers(2, min(model.num_mechanisms, 4) + 1))
        chosen = []
        for m in r.choice(model.num_mechanisms, size=size, replace=False).tolist():
            of = [key for key in laws if key[0] == m]
            chosen.append(of[int(r.integers(len(of)))])
        value = _truth(c, _faults(model, chosen), operator, read, []).flat[0]
        if abs(start) < 1e-9:
            assert abs(value) < 1e-9, (seed, i)
        elif not any(target in row for key in chosen for row in laws[key].basis):
            shift = sum(laws[key].offset.get(target, 0) for key in chosen) % q
            assert abs(value - w ** shift * start) < 1e-9, (seed, i, chosen)
            seen["sets of phases"] += 1


@pytest.mark.parametrize("q, seeds", ((2, 400), (3, 160), (5, 40)))
def test_columns_match_the_state_vector(q, seeds):
    """Phases, records and zeros of random declarations, for single faults and for sets of up to four."""
    seen: Counter = Counter()
    # The last seeds of each list have records or faults that a refusal names.
    more = {2: [678, 1201, 658, 805], 3: [7, 415, 2148, 46], 5: [136, 104]}[q]
    for seed in [*range(seeds), *(s for s in more if s >= seeds)]:
        c, declared = _circuit(q, seed)
        try:
            em = expectation_model(c, [(p, f) if f else p for p, f in declared])
        except MagicCircuitError:
            continue
        for i in range(len(declared)):
            if em.classes[i] in ("rotated", "born"):
                _check(c, declared, em, i, seed, seen)
    assert seen["phase"] > 50 and seen["sets of phases"] > 50 and seen["always 0"] > 10 and seen["dropped"] > 1, seen
    assert seen["refused, from 0"] and seen["refused, phases"], seen
    if q < 5:
        assert seen["record, coin"] + seen["record, tied"] > 1, seen


def _pairs(q, seed):
    """A circuit with faults between T gates and their inverses, and three declarations that are often related."""
    r = np.random.default_rng([q, seed, 77])
    n = int(r.integers(1, 4 if q == 2 else 3))
    c = Circuit(n + 1, q)
    records = places = 0
    for a in range(n):
        if r.random() < 0.9:
            c.add_gate("H", a)
    for _ in range(int(r.integers(2, 7))):
        x, a = r.random(), int(r.integers(n))
        b = (a + 1 + int(r.integers(max(n - 1, 1)))) % n
        if x < 0.5 and places < 3:
            c.add_gate("T", a)
            if n > 1 and r.random() < 0.3:
                c.add_gate(*(("CNOT", b, a) if r.random() < 0.5 else ("CZ", a, b)))
            c.add_gate("N1", a, prob=0.01, noise_channel="df"[int(r.integers(2))])
            places += 1
            c.add_gate("T_INV", a)
        elif x < 0.7 and n > 1:
            c.add_gate(("CNOT", "CZ")[int(r.integers(2))], a, b)
        elif x < 0.85:
            c.add_gate(("P", "T")[x > 0.8], a)
        elif records < 2:
            c.add_gate(("M", "M_X")[int(r.integers(4)) > 0], a)
            records += 1
    declared = []
    for _ in range(3):
        on = sorted(r.choice(n, size=int(r.integers(1, n + 1)), replace=False).tolist())
        frame = f"{int(r.integers(1, q))}*rec[{int(r.integers(records))}]" if records and r.random() < 0.3 else ""
        declared.append(("*".join("XYXXZ"[int(r.integers(5))] + str(a) for a in on), frame))
    if records and r.random() < 0.5:
        declared[2] = (declared[0][0], f"rec[{int(r.integers(records))}]")
    return c, declared


def _some_law_holds(q, factors) -> bool:
    """Whether an offset and a coin space of two columns give the factors {(a, b): k, or None for 0} of P^a R^b."""
    lines = [(1, x) for x in range(q)] + [(0, 1)]
    for space in [[], *([v] for v in lines), [(1, 0), (0, 1)]]:
        for x, y in itertools.product(range(q), repeat=2):
            if all((k is None) == any((a * u + b * v) % q for u, v in space) and (k is None or (a * x + b * y) % q == k)
                   for (a, b), k in factors.items()):
                return True
    return False


@pytest.mark.parametrize("q, seeds", ((2, 600), (3, 1500), (5, 100)))
def test_two_columns_share_their_coins(q, seeds):
    """
    After every single fault, the products of two commuting declarations have the factor that their columns
    give, unless no law of two columns gives them all. That happens at q = 3 here, and `Columns.unheld` then names
    the two, and only then.
    """
    seen: Counter = Counter()
    w = np.exp(2j * np.pi / q)
    for seed in range(seeds):
        c, declared = _pairs(q, seed)
        full = Circuit(c.num_qudits, q)
        full.operations.extend(c.operations)
        for i, (p, f) in enumerate(declared):
            full.add_gate("PAULI_EXPECTATION", index=i, pauli=p, **({"expr": f} if f else {}))
        try:
            em = expectation_model(c, [(p, f) if f else p for p, f in declared])
            columns = expectation_columns(full)
        except MagicCircuitError:
            continue
        model = columns.model
        first = int(model._axes.num_targets) - 3
        dropped = {i for i, _ in columns.dropped}
        kept = [i for i in range(3) if i not in dropped and not em.value(i).zero]
        named = {tuple(int(k) for k in re.findall(r"PAULI_EXPECTATION (\d+)", text)) for text in columns.unheld}
        wrong = set()
        for i, j in itertools.combinations(kept, 2):
            if not _commute(em.paulis[i], em.paulis[j], q):
                continue
            U, V = (_weyl(q, em.paulis[k], c.num_qudits) for k in (i, j))
            f, g = (_frame_fn(declared[k][1], q) for k in (i, j))
            products = {(a, b): (np.linalg.matrix_power(U, a) @ np.linalg.matrix_power(V, b),
                                 lambda rec, a=a, b=b: (a * f(rec) + b * g(rec)) % q)
                        for a, b in [(1, 0), (0, 1), *((1, b) for b in range(1, q))]}
            clean = {key: _truth(c, [], *product, []).flat[0] for key, product in products.items()}
            for m in range(model.num_mechanisms):
                for alternative, law in _alternative_laws(model, m, model.rows(m)):
                    if columns.records is not None and m in columns.records.mechanisms:
                        law = columns.records.extend(m, alternative, law)
                    fault = _faults(model, [(m, alternative.coefficients)])
                    true, mine = {}, {}
                    for (a, b), product in products.items():
                        if abs(clean[a, b]) < 1e-9:
                            continue
                        ratio = _truth(c, fault, *product, []).flat[0] / clean[a, b]
                        k = int(round(np.angle(ratio) * q / (2 * np.pi))) % q
                        true[a, b] = None if abs(ratio) < 1e-9 else k if abs(ratio - w ** k) < 1e-9 else "no power of w"

                        def dot(row, a=a, b=b):
                            return (a * row.get(first + i, 0) + b * row.get(first + j, 0)) % q
                        mine[a, b] = None if any(dot(row) for row in law.basis) else dot(law.offset)
                    assert all(true[key] == mine[key] for key in ((1, 0), (0, 1))), (seed, i, j)
                    if mine != true:
                        assert not _some_law_holds(q, true), (seed, i, j, true, mine)
                        seen["no law"] += 1
                        wrong.add((i, j))
                    elif true[1, 0] is None and true[0, 1] is None:
                        seen["one coin" if any(k is not None for k in true.values()) else "two coins"] += 1
                    seen["one is 0"] += (true[1, 0] is None) != (true[0, 1] is None)
        assert named == wrong, (seed, columns.unheld)
    assert seen["one coin"] > 10 and seen["one is 0"] > 10, seen
    assert (seen["no law"] > 0) == (q == 3), seen


@pytest.mark.parametrize("q", (2, 3, 5) + LARGE)
def test_a_fault_on_two_axes_gives_two_coins(q):
    """X on two qudits turns two axes. X0*X2 and X1*X2 get a coin each, and X0*X2 declared again shares the first."""
    c = Circuit(3, q)
    for a in range(3):
        c.add_gate("H", a)
        c.add_gate("T", a)
    c.add_gate("N2", 0, 1, pauli_probs={(1, 0, 1, 0): 0.01})
    for a in (0, 1):
        c.add_gate("T_INV", a)
    declared = ("X0*X2", "X1*X2", "X0*X2")
    em, apart = expectation_model(c, declared), expectation_model(c, ["X0*X1^-1" if q > 2 else "X0*X1"])
    assert all(not em.value(k).zero for k in range(3)) and not apart.value(0).zero
    for k, pauli in enumerate(declared):
        c.add_gate("PAULI_EXPECTATION", index=k, pauli=pauli)
    columns = expectation_columns(c)
    model = columns.model
    ((alternative, law),) = _alternative_laws(model, 0, model.rows(0))
    law = columns.records.extend(0, alternative, law)
    assert law.offset.get(0, 0) == law.offset.get(2, 0)
    assert sorted(law.basis, key=min) == [{0: 1, 2: 1}, {1: 1}]
    model = apart.mechanisms()
    assert apart.value(0, [(0, model.table(0).coefficients[0].tolist())]).zero


def _related(extra=()):
    """X0*X1 and X0 at q = 3, where one fault turns X0^2*X1 and keeps the other two."""
    c = Circuit(2, 3)
    for name, *on in (("H", 0), ("H", 1), ("T", 0), ("CNOT", 1, 0), ("N1", 0), ("T_INV", 0), ("P", 0), ("T", 1), ("CZ", 1, 0),
                      ("T_INV", 1), ("CZ", 1, 0), ("T", 1)):
        c.add_gate(name, *on, **({"prob": 0.01} if name == "N1" else {}))
    for k, pauli in enumerate(("X0*X1", "X0", *extra)):
        c.add_gate("PAULI_EXPECTATION", index=k, pauli=pauli)
    return c


def test_a_product_that_two_columns_do_not_hold_is_named():
    """The line models warn once, with the pair and the product. With every product declared nothing is left to say."""
    with pytest.warns(magic.DemWarning, match=r"PAULI_EXPECTATION 0 \(X0\*X1\) and PAULI_EXPECTATION 1 \(X0\): .* changes the "
                                              r"expectation of X0\^2\*X1 .* declare this product") as seen:
        form = magic.pattern_lines(_related())
    assert len(seen) == 1 and form.expectation_columns == [0, 1] and seen[0].filename == __file__
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        magic.pattern_lines(_related(["X0^2*X1", "X1"]))
        magic.pattern_lines(_related(), include_expectations=False)


def test_a_product_that_no_column_holds_points_to_the_exact_value():
    c = Circuit(2, 3)
    for name, *on in (("H", 0), ("H", 1), ("CNOT", 1, 0), ("CZ", 0, 1), ("T", 1), ("N1", 1), ("T_INV", 1), ("T", 0), ("CNOT", 1, 0),
                      ("N1", 0), ("T_INV", 0), ("CZ", 1, 0)):
        c.add_gate(name, *on, **({"prob": 0.01} if name == "N1" else {}))
    for k, pauli in enumerate(("X1", "X0*X1")):
        c.add_gate("PAULI_EXPECTATION", index=k, pauli=pauli)
    with pytest.warns(magic.DemWarning, match=r"two faults together change the expectation of X0\*X1\^2 .*ExpectationModel.value"):
        magic.pattern_lines(c)
    c.add_gate("PAULI_EXPECTATION", index=2, pauli="X0*X1^2")
    with pytest.raises(MagicCircuitError, match="ROTATED_EXPECTATION"):
        magic.pattern_lines(c)


def _cubic(c, a, b, e, inverse=False):
    """The diagonal gate with the phase of the product of three coins, up to a factor, from T gates on their sums."""
    q = c.dimension
    terms = [(1, 1, 1, 1), (1, 1, -1, -1), (1, -1, 1, -1), (1, -1, -1, 1)] if q > 2 else \
        [(1, 1, 1, 1), (1, 1, 0, -1), (1, 0, 1, -1), (0, 1, 1, -1), (1, 0, 0, 1), (0, 1, 0, 1), (0, 0, 1, 1)]
    for x, y, z, sign in terms:
        on = [(v, k) for v, k in zip((a, b, e), (x, y, z)) if k]
        (target, scale), rest = on[0], on[1:]
        assert scale == 1
        for v, k in rest:
            c.add_gate("CNOT" if k == 1 else "CNOT_INV", v, target)
        c.add_gate("T" if (sign == 1) != inverse else "T_INV", target)
        for v, k in rest:
            c.add_gate("CNOT_INV" if k == 1 else "CNOT", v, target)


@pytest.mark.parametrize("q", (2, 3, 5) + LARGE)
def test_a_size_that_depends_on_the_detectors_is_refused(q):
    """After X on qudit 3, P D^J is not 0 for two J that differ by a detector with a coin. No record holds that."""
    c = Circuit(7, q)
    for a in range(7):
        c.add_gate("H", a)
    first = ((1, 4, 3), (0, 5, 3), (2, 5, 3))
    for x in first:
        _cubic(c, *x)
    c.add_gate("N1", 3, pauli_probs={(1, 0): 0.01})
    for x in first[::-1]:
        _cubic(c, *x, inverse=True)
    _cubic(c, 0, 4, 6)
    for a in (1, 2):
        c.add_gate("M_X", a)
        c.add_gate("DETECTOR", expr="rec[-1]")
    model = expectation_model(c, ["X0"]).mechanisms()
    fault = [(0, model.table(0).coefficients[0].tolist())]
    sizes = []
    for a, b in itertools.product(range(min(q, 3)), repeat=2):
        for s in {1, q - 1}:
            em = expectation_model(c, [("X0", f"{a}*rec[0] + {s * b % q}*rec[1]")])
            assert not em.value(0).zero
            sizes.append((a, s * b % q, em.value(0, fault).zero))
    kept = {(a, b) for a, b, zero in sizes if not zero}
    assert {a for a, _ in kept} == set(range(min(q, 3))) and len({b for _, b in kept}) == 1 and 0 not in {b for _, b in kept}
    with pytest.raises(MagicCircuitError, match="changes the size of its expectation") as error:
        pattern_lines(_with(c, "X0", ""), clifford_cutoff=None)
    assert error.value.code == "ROTATED_EXPECTATION"


@pytest.mark.parametrize("q, before, probabilities, after, pauli", (
    (5, "T_INV", {(3, 1): 0.01}, "T", "X0^2*Z0^3"),
    (3, "T", {(0, 2): 0.01, (1, 2): 0.01}, "T_INV", "X0^2*Z0"),
))
def test_a_pauli_that_the_table_does_not_have_refuses_nothing(q, before, probabilities, after, pauli):
    """A multiple or a sum of the Paulis of a table gives these expectations a value, and no fault of the table does."""
    c = Circuit(1, q)
    c.add_gate("H", 0)
    c.add_gate(before, 0)
    c.add_gate("N1", 0, pauli_probs=probabilities)
    c.add_gate(after, 0)
    em = expectation_model(c, [pauli])
    model = em.mechanisms()
    assert em.value(0).zero
    for m in range(model.num_mechanisms):
        for alternative, _ in _alternative_laws(model, m, model.rows(m)):
            assert em.value(0, [(m, alternative.coefficients)]).zero
    assert not expectation_columns(_with(c, pauli, "")).dropped
    # The same table twice applies the sums, and they give a value.
    c = Circuit(1, q)
    c.add_gate("H", 0)
    c.add_gate(before, 0)
    for _ in range(q):
        c.add_gate("N1", 0, pauli_probs=probabilities)
    c.add_gate(after, 0)
    with pytest.raises(MagicCircuitError, match="is 0 without noise and has the size"):
        expectation_columns(_with(c, pauli, ""))


@pytest.mark.parametrize("q", (2, 3, 5))
def test_two_faults_on_one_axis_are_first_order(q):
    """X^a and X^-a on one axis give the value back. The lines miss this, a difference of second order."""
    p = 0.01
    c = Circuit(1, q)
    for gate in ("H", "T", "N1", "N1", "T_INV"):
        c.add_gate(gate, 0, **({"prob": p, "noise_channel": "f"} if gate == "N1" else {}))
    em = expectation_model(c, ["X0"])
    model = em.mechanisms()
    size = [abs(em.value(0, [(0, (a,)), (1, (b,))]).value) for a in range(q) for b in range(q)]
    assert [round(v, 12) for v in size] == [float((a + b) % q == 0) for a in range(q) for b in range(q)]
    form = pattern_lines(_with(c, "X0", ""), clifford_cutoff=None)
    column = form.expectation_columns[0] + form.dem.num_detectors
    lines = np.prod([1 - form.line_probability[k] for k in range(form.num_lines) if form.line(k).get(column)])
    assert model.num_mechanisms == 2
    # The lines keep the value when no fault fires. It also comes back when two opposite ones fire.
    assert lines == pytest.approx((1 - p) ** 2, abs=1e-12)
    exact = (1 - p) ** 2 + p ** 2 / (q - 1)
    chances = {0: 1 - p, **{a: p / (q - 1) for a in range(1, q)}}
    assert sum(chances[a] * chances[b] * size[a * q + b] for a in range(q) for b in range(q)) == pytest.approx(exact)


@pytest.mark.parametrize("q", (2, 3, 5) + LARGE)
def test_the_phase_of_a_t_state_at_every_q(q):
    """X on T|+> is a Gauss sum of size q^(-1/2). A Z fault multiplies it by w^-1, an X fault moves the coins."""
    c = Circuit(2, q)
    c.add_gate("H", 0)
    c.add_gate("T", 0)
    c.add_gate("N1", 0, pauli_probs={(0, 1): 0.01})
    c.add_gate("N1", 1, prob=0.01)
    c.add_gate("M", 1)
    c.add_gate("DETECTOR", expr="rec[-1]")
    columns = expectation_columns(_with(c, "X0", ""))
    assert columns.records is None and not columns.dropped
    model = columns.model
    assert [model.f(r) for r in model.rows(0)][1] in ({1: 1}, {1: q - 1})


def test_a_fault_that_makes_the_expectation_0_is_a_record():
    """The line forms write the record, and with a cutoff of 0 the line is left out with its mass."""
    c, declared = _circuit(3, 7)
    em = expectation_model(c, [(p, f) if f else p for p, f in declared])
    found = 0
    for i, (pauli, frame) in enumerate(declared):
        if em.classes[i] != "born":
            continue
        form = pattern_lines(_with(c, pauli, frame), clifford_cutoff=None)
        target = form.dem.num_detectors + form.expectation_columns[0]
        found += any(target in row for record in form.records for row in record.basis)
    assert found


@pytest.mark.skipif("SDIM_XTIM_PYTHON" not in os.environ, reason="needs xtim")
def test_live_columns_of_rotated_declarations_are_xtims():
    """
    The factor of each expectation under all noise is xtim's where both write a phase, a refusal for a size that
    grows from 0 is a refusal there, and what sdim drops xtim drops.
    """
    from ._xtim import run_xtim
    rows = []
    for seed in range(10000, 10700):
        c, declared = _circuit(2, seed)
        try:
            em = expectation_model(c, [(p, f) if f else p for p, f in declared])
        except MagicCircuitError:
            continue
        for i, (pauli, frame) in enumerate(declared):
            if em.classes[i] != "rotated":
                continue
            one = _with(c, pauli, frame)
            kind, factor = "refused", 1.0
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    form = pattern_lines(one, clifford_cutoff=None)
            except MagicCircuitError as error:
                kind = "refused" if "is 0 without noise" in str(error) else "phases"
            else:
                target = form.dem.num_detectors + form.expectation_columns[0]
                kind = "dropped" if form.dropped_expectation_columns else "zero" if em.value(i).zero else "phase"
                if any(target in row for record in form.records for row in record.basis):
                    kind = "record"
                for k in range(form.num_lines):
                    if form.line(k).get(target):
                        factor *= 1 - form.line_probability[k]
            rows.append((kind, factor, to_stim(one)))
    theirs = run_xtim("""
        import warnings
        warnings.simplefilter('ignore')
        out = []
        for text in _args['texts']:
            try:
                c = xtim.Circuit(text)
                r = c.detector_error_model_with_reject(clifford_cutoff=9)
                out.append(['dropped' if r.dropped_expectation_columns else 'served', c.detector_error_model_text(clifford_cutoff=9)])
            except Exception as e:
                out.append([str(e), ''])
        _out(out)
    """, texts=[text for _, _, text in rows])
    seen: Counter = Counter()
    for (kind, factor, text), (status, model) in zip(rows, theirs):
        if "outside the simulable class" in status or "approximate_disjoint_errors" in status:
            continue
        if kind == "dropped":
            assert status == "dropped", text
        elif kind == "refused":
            assert "magnitude" in status or status == "dropped", text
        elif kind == "phase" and status == "served":
            product = 1.0
            for line in model.splitlines():
                m = re.match(r"error(?:\[.*?\])?\((.*?)\) (.*)", line)
                if m and "L0" in m[2].split():
                    product *= 1 - 2 * float(m[1])
            assert abs(product - factor) < 1e-9, text
        else:
            assert kind != "phase" or status == "dropped", (text, status)
            continue
        seen[kind] += 1
    assert seen["phase"] > 150 and seen["dropped"] > 40 and seen["refused"] > 5, seen
