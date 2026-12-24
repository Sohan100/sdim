"""
Random decisions on T axes at q = 2 (section 24.9 of sdim/tableau/MAGIC.md, `sdim._magic_qubit_decisions`).

The joint law is checked against the state vector with every Pauli at every noise place, the samples
against the law of their own faults, and the refused circuits against a law that is not flat. With
`SDIM_XTIM_PYTHON` set, the joint counts are compared with xtim's on random circuits.
"""
from __future__ import annotations

from collections import Counter

import numpy as np
import pytest

from sdim._magic_decisions import compile_decision_sampler, decision_model
from sdim._magic_qubit_decisions import find_ties
from sdim.magic import MagicCircuitError, _add_row
from sdim.stim_io import to_stim

from . import _statevector as sv
from .test_magic_decisions import (_circuit, _fault_sets, _places, _same_law, _shot_in_law, _statevector_law, _totals,
                                   _unit_rows)


def _random(seed):
    """A random circuit on 2 to 4 qubits with T gates, up to 4 noise gates and up to 6 records."""
    rng = np.random.default_rng(seed)
    n = int(rng.integers(2, 5))
    ops = []
    records = places = 0
    for _ in range(int(rng.integers(8, 22))):
        k, q = int(rng.integers(14)), int(rng.integers(n))
        t = (q + 1 + int(rng.integers(n - 1))) % n
        if k < 3:
            ops.append(("H", q))
        elif k < 6:
            ops.append((("T", "T_INV")[int(rng.integers(2))], q))
        elif k < 8:
            ops.append(("CNOT", q, t))
        elif k == 8:
            ops.append(("CZ", q, t))
        elif k == 9:
            ops.append((("P", "X", "Z", "P_INV")[int(rng.integers(4))], q))
        elif k == 10 and records < 2:
            ops.append((("M", "M_X")[int(rng.integers(2))], q))
            records += 1
        elif k in (11, 12) and places < 4:
            ops.append(("N1", q, 0.3))
            places += 1
        elif k == 13 and rng.random() < 0.4:
            ops.append(("RESET", q))
    for q in rng.permutation(n)[:int(rng.integers(1, n + 1))].tolist():
        ops.append((("M", "M_X")[int(rng.integers(2))], q))
        records += 1
    return n, ops, records


def _with_detectors(n, ops, dm):
    """The same circuit with its deterministic records as detectors, and one of them in a decision too."""
    fixed = [k for k, name in enumerate(dm.classes) if name == "deterministic"]
    coins = [k for k, name in enumerate(dm.classes) if name == "coin"]
    c = _circuit(2, n, ops + [("DETECTOR", f"rec[{k}]") for k in fixed])
    return c, coins + ([f"rec[{fixed[0]}] + rec[{coins[0]}]", fixed[0]] if fixed and coins else [])


def _check_laws(c, decisions, seed, pairs=5):
    dm = decision_model(c, decisions)
    rows, places = _unit_rows(c, decisions), _places(c)
    sets = _fault_sets(c, 2, len(places), seed, pairs=pairs)
    for fs in sets:
        F, chain = _totals(rows, fs, 2, dm.num_targets)
        law = _statevector_law(c, 2, dm.expressions, [sv.Fault(places[i][0], places[i][1], x, z) for i, x, z in fs])
        _same_law(law, dm._law(F, chain), 2, dm.num_targets)
    return dm, len(sets)


@pytest.mark.parametrize("part", range(4))
def test_random_circuits_match_the_statevector(part):
    """Every accepted circuit, with all its records as decisions and with the deterministic ones as detectors."""
    laws = tied = refused = flat = 0
    for seed in range(1000 * part, 1000 * part + 110):
        n, ops, records = _random(seed)
        if records > 5:
            continue
        c = _circuit(2, n, ops)
        try:
            dm, count = _check_laws(c, list(range(records)), seed)
        except MagicCircuitError as error:
            if error.code == "QUBIT_ROTATED_DECISION":
                refused += 1
                places = _places(c)
                exprs = [f"rec[{k}]" for k in range(records)]
                flat += all(sv.flat_on_coset(_statevector_law(
                    c, 2, exprs, [sv.Fault(places[i][0], places[i][1], x, z) for i, x, z in fs]), 2)[0]
                    for fs in _fault_sets(c, 2, len(places), seed, pairs=12))
            continue
        laws += count
        tied += dm._ties is not None
        other, decisions = _with_detectors(n, ops, dm)
        if other.operations != c.operations:
            laws += _check_laws(other, decisions, seed)[1]
    # A refusal can be of a circuit whose law is flat for the faults it has (section 24.9), which is rare.
    assert laws > 700 and tied > 25 and refused > 2 and flat <= 1


def test_samples_follow_the_law_of_their_faults():
    """Each shot lies in the law of its fired faults, the points are uniform, and a split call gives the same rows."""
    from scipy.stats import chi2
    shots, groups, values = 4000, 0, []
    for seed in range(60):
        n, ops, records = _random(seed)
        try:
            first = decision_model(_circuit(2, n, ops), list(range(records)))
        except MagicCircuitError:
            continue
        if first._ties is None:
            continue
        c, decisions = _with_detectors(n, ops, first)
        dm = decision_model(c, decisions)
        det, obs, dec, hyp, coins = dm.compile_sampler(seed=seed).sample(shots, return_fired=True, return_coins=True)
        split = dm.compile_sampler(seed=seed)
        parts = [split.sample(k) for k in (1, 999, 0, 3000)]
        for i, whole in enumerate((det, obs, dec)):
            np.testing.assert_array_equal(np.concatenate([p[i] for p in parts]), whole)
        assert coins.offsets[-1] == len(coins.column) == len(coins.value)
        rows = np.concatenate([det, obs, dec], axis=1)
        for s in range(25):
            assert _shot_in_law(dm, hyp, s, rows[s])
        by_faults: dict = {}
        for s in range(shots):
            a, b = int(hyp.shot_ptr[s]), int(hyp.shot_ptr[s + 1])
            by_faults.setdefault(tuple(zip(hyp.row[a:b].tolist(), hyp.coefficient[a:b].tolist())), []).append(s)
        for fired, members in by_faults.items():
            F, chain = {}, {}
            for r, v in fired:
                _add_row(F, dm.model.f(r), v, 2)
                _add_row(chain, dm.model._chain_row(r), v, 2)
            points = 2 ** len(dm._law(F, chain).basis)
            if points == 1 or len(members) < 10 * points:
                continue
            counts = np.unique(rows[members], axis=0, return_counts=True)[1]
            assert len(counts) <= points
            want = len(members) / points
            stat = ((counts - want) ** 2).sum() / want + (points - len(counts)) * want
            values.append(chi2.sf(stat, points - 1))
            groups += 1
    assert groups > 50 and min(values) > 1e-6 / groups


def test_the_coins_of_a_noiseless_prefix():
    """Without noise a decision keeps its bits when a suffix adds T gates and decisions on their axes."""
    first = [("H", 0), ("CNOT", 0, 1), ("M", 0), ("H", 2), ("T", 2), ("CNOT", 2, 3), ("M", 3)]
    suffix = [("H", 0), ("T", 0), ("T", 0), ("H", 0), ("M", 0), ("T", 1), ("M", 1)]
    short, long = _circuit(2, 4, first), _circuit(2, 4, first + suffix)
    a = compile_decision_sampler(short, [0, 1], seed=9, compress=False).sample(2000)[2]
    sampler = compile_decision_sampler(long, [0, 1, 2, 3], seed=9, compress=False)
    b = sampler.sample(2000)[2]
    assert sampler._ties is not None
    np.testing.assert_array_equal(a, b[:, :2])
    assert 0.45 < b.mean() < 0.55 and len(np.unique(b, axis=0)) == 8


def test_a_failing_quadratic_form_with_a_vanishing_sum():
    """Without noise this record fails (D1) and is still a fair coin. With noise a fault can change that."""
    ops = [("CNOT", 0, 1), ("H", 0), ("T", 0), ("H", 0), ("H", 1), ("H", 0), ("T", 0), ("CNOT", 1, 0), ("T", 1),
           ("M_X", 1)]
    c = _circuit(2, 2, ops)
    dm, _ = _check_laws(c, [0], 0)
    assert dm.classes == ["coin"] and 0.45 < dm.compile_sampler(seed=1).sample(4000)[2].mean() < 0.55
    noisy = [("N1", q) for q in range(2)]
    with pytest.raises(MagicCircuitError) as info:
        decision_model(_circuit(2, 2, noisy + ops[:7] + noisy + ops[7:9] + noisy + ops[9:]), [0])
    assert info.value.code == "QUBIT_ROTATED_DECISION"


def test_a_born_decision_is_refused_by_name():
    c = _circuit(2, 2, [("H", 1), ("M", 1), ("H", 0), ("T", 0), ("H", 0), ("M", 0)])
    with pytest.raises(MagicCircuitError, match="BORN") as info:
        decision_model(c, [0, 1])
    assert info.value.code == "QUBIT_ROTATED_DECISION" and info.value.targets == ("C1",) and info.value.gates == (3,)


def test_many_coins_on_one_axis():
    """40 records that read one T axis through independent qubits: linear work, and every record is a fair coin."""
    ops = [("H", 0), ("T", 0)]
    for q in range(1, 41):
        ops += [("CNOT", 0, q), ("N1", q, 0.1), ("H", q), ("M", q)]
    dm = decision_model(_circuit(2, 41, ops), list(range(40)))
    assert dm.classes == ["coin"] * 40
    dec = dm.compile_sampler(seed=2).sample(4000)[2]
    assert abs(dec.mean(axis=0) - 0.5).max() < 0.05 and len(np.unique(dec, axis=0)) > 3990


def test_find_ties_names_the_combination():
    """Two records that are plain coins alone and have a product that is not flat are refused together."""
    # M_X on both halves of a Bell pair with a T on one: each record is a coin, their sum reads the T.
    c = _circuit(2, 2, [("H", 0), ("CNOT", 0, 1), ("T", 0), ("M_X", 0), ("M_X", 1)])
    decision_model(c, [0])
    decision_model(c, [1])
    with pytest.raises(MagicCircuitError) as info:
        decision_model(c, [0, 1])
    assert info.value.code == "QUBIT_ROTATED_DECISION" and info.value.targets == ("C0", "C1")
    assert find_ties.__doc__


@pytest.mark.parametrize("part", range(2))
def test_live_joint_counts_against_xtim(part):
    """The joint counts of all records on random circuits, xtim's against sdim's, and which of them xtim calls BORN."""
    from ._xtim import run_xtim
    texts, circuits = [], []
    for seed in range(5000 + 1000 * part, 5060 + 1000 * part):
        n, ops, records = _random(seed)
        c = _circuit(2, n, ops)
        for k in range(records):
            c.add_gate("DECISION", index=k, rec=k - records)
        circuits.append(c)
        texts.append(to_stim(c))
    theirs = run_xtim("""
        out = []
        for t in _args['texts']:
            try:
                s = xtim.compile_twirl_sampler(t, selfcheck=0)
            except Exception as e:
                out.append(None)
                continue
            b = s.sample(20000, seed=3)
            d = np.unpackbits(np.asarray(b.decisions, dtype=np.uint8), axis=1, bitorder='little')[:, :s.num_decisions]
            keys, counts = np.unique(d, axis=0, return_counts=True)
            out.append([sorted(set(s.record_report()['classes']['decisions'].values())),
                        {''.join(map(str, k)): int(n) for k, n in zip(keys.tolist(), counts)}])
        _out(out)
    """, texts=texts)
    from .test_magic_columns_xtim import _two_sample_chi2
    seen: Counter = Counter()
    for c, found in zip(circuits, theirs):
        try:
            sampler = compile_decision_sampler(c, seed=5)
        except MagicCircuitError as error:
            seen[error.code] += 1
            # xtim calls every circuit BORN that sdim refuses for its decisions.
            if error.code == "QUBIT_ROTATED_DECISION":
                assert found is not None and "born" in found[0]
            continue
        if found is None:
            seen["xtim refuses"] += 1
            continue
        keys, counts = np.unique(sampler.sample(20000)[2], axis=0, return_counts=True)
        mine = {"".join(map(str, k)): int(n) for k, n in zip(keys.tolist(), counts)}
        assert set(mine) == set(found[1]), to_stim(c)
        assert len(mine) == 1 or _two_sample_chi2(mine, found[1]) > 1e-7, to_stim(c)
        seen["tied" if sampler._ties is not None else "plain"] += 1
    assert seen["tied"] > 10 and seen["plain"] > 5, seen
