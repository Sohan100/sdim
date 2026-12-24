"""
Theorem 24.6 at odd q: decisions that fail (D1) and are coins all the same. Their laws and samples against the state
vector for every single fault and some pairs, the refusals that are left, and the names of their coins.
"""
from __future__ import annotations

import numpy as np
import pytest

from sdim import Circuit
from sdim import _magic_decisions as decisions
from sdim.magic import MagicCircuitError, compile_decision_sampler, decision_model
from sdim.port import Consume, compile_segment

from . import _statevector as sv
from .test_magic_decisions import (_all_records, _circuit, _fault_sets, _places, _random_circuit, _same_law, _statevector_law,
                                   _totals, _unit_rows)
from .test_port_decisions import _p_value


def _coins_of_forms(dm):
    """The decisions that have a coin of `_free_columns`."""
    first = dm.model.analysis.num_gauge_columns
    return [k for k, row in enumerate(dm.coin_rows) if any(c >= first for c in row)]


@pytest.mark.parametrize("d, count", ((3, 260), (5, 90), (7, 70)))
def test_laws_match_the_statevector_and_refusals_are_born(d, count):
    served = refused = kept = 0
    for seed in range(count):
        c = _random_circuit(d, seed)
        records = _all_records(c)
        places = _places(c)
        if not records or len(records) > (5 if d < 7 else 4):
            continue
        sets = _fault_sets(c, d, len(places), seed, pairs=3)
        sets = sets if len(sets) <= 30 else [sets[0], *(sets[i] for i in np.random.default_rng(seed).permutation(len(sets))[:29])]
        try:
            dm = decision_model(c, records)
        except MagicCircuitError as error:
            if error.code == "BORN_DECISION":
                exprs = [f"rec[{k}]" for k in records]
                refused += 1
                kept += all(sv.flat_on_coset(_statevector_law(c, d, exprs, [sv.Fault(*places[p], x, z) for p, x, z in fs]), d)[0]
                            for fs in sets)
            continue
        if not _coins_of_forms(dm):
            continue
        served += 1
        rows = _unit_rows(c, records)
        for fs in sets:
            F, chain = _totals(rows, fs, d, dm.num_targets)
            law = _statevector_law(c, d, dm.expressions, [sv.Fault(*places[p], x, z) for p, x, z in fs])
            _same_law(law, dm._law(F, chain), d, dm.num_targets)
    assert served > (2 if d == 7 else 10) and refused > 2, (served, refused)
    # The test asks for every set of faults, so it can refuse a circuit whose own noise never shows the Born law.
    assert kept <= 0.1 * refused, (kept, refused)


@pytest.mark.parametrize("d", (3, 5))
def test_samples_follow_the_statevector(d):
    seen = 0
    for seed in range(200):
        c = _random_circuit(d, seed)
        records = _all_records(c)
        if not 1 < len(records) <= 4 or len(_places(c)) > (2 if d == 3 else 1):
            continue
        noisy = Circuit(c.num_qudits, d)
        for op in c.operations:
            noisy.add_gate("N1", op.qudit_index, prob=0.3) if op.name == "N1" else noisy.operations.append(op)
        try:
            dm = decision_model(noisy, records)
        except MagicCircuitError:
            continue
        if not _coins_of_forms(dm):
            continue
        law: dict = {}
        for rec, p in sv.record_law(noisy, max_branches=1_000_000).items():
            key = tuple(int(v) % d for v in rec)
            law[key] = law.get(key, 0) + p
        sampler = dm.compile_sampler(seed)
        rows = np.concatenate([sampler.sample(n)[2] for n in (1, 7_999, 12_000)])
        np.testing.assert_array_equal(rows, dm.compile_sampler(seed).sample(20_000)[2])
        assert _p_value(rows, law) > 1e-7 if len(law) > 1 else (rows == next(iter(law))).all(), seed
        seen += 1
        if seen == 12:
            break
    assert seen > 4


@pytest.mark.parametrize("d", (3, 5, 7, 65537, 2147483629))
def test_a_closed_form_at_every_q(d):
    """H T, a uniform shift by an open pair, and M_X: the record is the sum of a Born value and a coin."""
    c = _circuit(d, 2, [("H", 0), ("T", 0), ("H_INV", 0), ("H", 1), ("CNOT", 1, 0), ("N1", 0), ("M", 0), ("M", 1)])
    dm = decision_model(c, [0])
    assert dm.classes == ["coin"] and _coins_of_forms(dm) == [0]
    law = dm.law()
    assert len(law.basis) == 1 and law.basis[0] == {0: 1}
    x = dm.compile_sampler(3).sample(4_000)[2][:, 0]
    assert 0 <= x.min() and x.max() < d and abs((x / d).mean() - 0.5 * (d - 1) / d) < 0.05
    # With the shift as a decision too, the difference shows the Born law.
    with pytest.raises(MagicCircuitError) as error:
        decision_model(c, [0, 1])
    assert error.value.code == "BORN_DECISION" and error.value.targets == ("C0",)


@pytest.mark.parametrize("d", (3, 5))
def test_the_coins_do_not_depend_on_later_gates(d):
    """The prefix contract of section 24.5, for decisions whose coins come from the forms."""
    head = [("H", 0), ("T", 0), ("H_INV", 0), ("H", 1), ("CNOT", 1, 0), ("M", 0), ("H", 2), ("M", 2)]
    rows = []
    for tail in ([], [("H", 3), ("M", 3)], [("H", 3), ("T", 3), ("H_INV", 3), ("H", 4), ("CNOT", 4, 3), ("M", 3)],
                 [("RESET", 0), ("H", 0), ("T", 0), ("T_INV", 0), ("M_X", 0)]):
        c = _circuit(d, 5, head + tail)
        records = _all_records(c)
        sampler = compile_decision_sampler(c, records, seed=9, compress=False)
        assert 0 in _coins_of_forms(sampler._model)
        rows.append(sampler.sample(300)[2])
    for r in rows[1:]:
        np.testing.assert_array_equal(r[:, :2], rows[0])
    assert not np.array_equal(rows[0][:, 0], rows[0][:, 1]) and not np.array_equal(rows[2][:, 2], rows[2][:, 0])


def test_many_combinations_are_refused_without_the_look(monkeypatch):
    c = _circuit(3, 2, [("H", 0), ("T", 0), ("H_INV", 0), ("M", 0)])
    monkeypatch.setattr(decisions, "MAX_SEARCH", 0)
    with pytest.raises(MagicCircuitError) as error:
        decision_model(c, [0])
    assert error.value.targets == ("C0",)


@pytest.mark.parametrize("d", (2, 3, 5, 7, 2147483629))
def test_the_rows_of_the_forms_keep_every_relation(d):
    """A combination of the rows of `_free_columns` is 0 exactly when the same combination of the forms is."""
    rng = np.random.default_rng(d)
    later = 0
    for _ in range(300):
        n = int(rng.integers(2, 7))
        basis = [{int(k): int(rng.integers(1, d)) for k in rng.choice(6, rng.integers(1, 4), replace=False)} for _ in range(3)]
        forms = []
        for _ in range(n):
            form: dict = {}
            for vector in basis:
                decisions._add_row(form, vector, int(rng.integers(d)) if rng.random() < 0.6 else 0, d)
            forms.append(form)
        rows = decisions._free_columns(forms, 6, d)
        assert all(max(row, default=6) <= 6 + k for k, row in enumerate(rows))
        assert rows[:n - 1] == decisions._free_columns(forms[:-1], 6, d)
        rank = [len(decisions._row_reduce(part, d)) for part in (forms, rows, [{**f, **r} for f, r in zip(forms, rows)])]
        assert rank[0] == rank[1] == rank[2]
        later += rank[0] > 1
    assert later > 100


@pytest.mark.parametrize("d", (3, 5, 7, 11))
def test_a_measurement_made_twice_gives_one_value(d):
    """The decision between the two readings adds a coin whose entry the form of the first reading holds too."""
    c = _circuit(d, 1, [(g, 0) for g in ("H", "M", "T", "M_X", "T", "M", "M_X", "M_X")])
    for order in ((3, 1, 4), (1, 3, 4), (3, 4, 1), (4, 1, 3)):
        dm = decision_model(c, list(order))
        _same_law(_statevector_law(c, d, dm.expressions, []), dm.law(), d, 3)
        x = dm.compile_sampler(1).sample(3_000)[2]
        np.testing.assert_array_equal(x[:, order.index(3)], x[:, order.index(4)])
        port = Circuit(1, d)
        port.operations.extend(c.operations)
        for k, r in enumerate(order):
            port.add_gate("DECISION", index=k, rec=r - 5)
        x = compile_segment(port, Consume(decisions=True)).run(3_000, seed=1).decisions
        np.testing.assert_array_equal(x[:, order.index(3)], x[:, order.index(4)])


@pytest.mark.parametrize("d, count", ((3, 2500), (5, 2500), (7, 1500)))
def test_decisions_that_share_their_coins(d, count):
    """Short circuits that measure again and again, with the decisions in any order and a combination of two."""
    several = 0
    for seed in range(count):
        rng = np.random.default_rng((d, seed))
        n = 1 + seed % 2
        names = ["T", "T", "M", "M", "M_X", "M_X", "N1", *["CNOT"] * (n - 1)]
        ops = [("H", a) for a in range(n)]
        for _ in range(8 + 2 * n):
            name = str(rng.choice(names))
            ops.append((name, *(int(a) for a in rng.permutation(n)[:2 if name == "CNOT" else 1])))
        c = _circuit(d, n, ops)
        records = _all_records(c)
        if len(records) < 2 or d ** len(records) > 3200:
            continue
        exprs = [f"rec[{k}]" for k in rng.permutation(records)[:4]]
        a, b = (int(k) for k in rng.choice(records, 2, replace=False))
        exprs.insert(int(rng.integers(len(exprs) + 1)), f"rec[{a}] + {int(rng.integers(1, d))}*rec[{b}]")
        try:
            dm = decision_model(c, exprs)
        except MagicCircuitError:
            continue
        first = dm.model.analysis.num_gauge_columns
        if len({k for row in dm.coin_rows for k in row if k >= first}) < 2:
            continue
        several += 1
        places, rows = _places(c), _unit_rows(c, exprs)
        for fs in [[], *_fault_sets(c, d, len(places), seed, pairs=2)[:4]]:
            F, chain = _totals(rows, fs, d, dm.num_targets)
            law = _statevector_law(c, d, dm.expressions, [sv.Fault(*places[p], x, z) for p, x, z in fs])
            _same_law(law, dm._law(F, chain), d, dm.num_targets)
        if several == 25:
            break
    assert several > 5, several
