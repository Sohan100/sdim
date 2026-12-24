"""
`DECISION` records in `sdim.port` and `sdim.attempts`: exact joint laws from the state vector, and xtim at q = 2.
"""
from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import chi2

from sdim import Circuit
from sdim.attempts import compile_attempts, sample_until_accept
from sdim.magic import MagicCircuitError, decision_model
from sdim.port import Consume, DecisionRow, compile_segment
from sdim.stim_io import to_stim

from . import _statevector as sv


def _circuit(d, decisions=True, p=0.2):
    """A checked T state (record 0), a coin on its axis (1), its copy (2), and a coin that reads no axis (3)."""
    c = Circuit(4, d)
    places = 0
    for op in (("H", 0), ("T", 0), ("N1", 0), ("H", 1), ("T_INV", 0), ("CNOT", 1, 0), ("T", 0), ("N1", 1),
               ("M_X", 1), ("H", 2), ("CZ", 2, 0), ("N1", 0), ("M_X", 2), ("T_INV", 0), ("M_X", 2), ("H", 3), ("N1", 3),
               ("M", 3)):
        if op[0] == "N1":
            places += 1
            # At q = 5 only the noise after the first T gate, so that the state vector has few branches.
            if d != 5 or places == 1:
                c.add_gate(*op, prob=p)
            continue
        c.add_gate(*op)
    c.add_gate("DETECTOR", expr="rec[0]")
    if decisions:
        for k, rec in enumerate((-3, -2, -1)):
            c.add_gate("DECISION", index=k, rec=rec)
    return c


def _law(c):
    """The exact law of (record 0, records 1 to 3) with the noise of the circuit, from the state vector."""
    out: dict = {}
    for rec, p in sv.record_law(_plain(c), max_branches=1_000_000).items():
        key = tuple(int(v) % c.dimension for v in rec)
        out[key] = out.get(key, 0.0) + p
    return out


def _plain(c):
    out = Circuit(c.num_qudits, c.dimension)
    out.operations.extend(op for op in c.operations if op.name != "DECISION")
    return out


def _p_value(rows, law):
    keys, counts = np.unique(rows, axis=0, return_counts=True)
    seen = {tuple(k): n for k, n in zip(keys.tolist(), counts.tolist())}
    assert all(law.get(k, 0) > 1e-12 for k in seen)
    points = [(p * len(rows), seen.get(k, 0)) for k, p in law.items() if p > 1e-12]
    big = [(e, n) for e, n in points if e >= 5]
    rest = [(e, n) for e, n in points if e < 5]
    if rest:
        big.append((sum(e for e, _ in rest), sum(n for _, n in rest)))
    return chi2.sf(sum((n - e) ** 2 / e for e, n in big), len(big) - 1)


@pytest.mark.parametrize("d", (2, 3, 5))
def test_both_routes_follow_the_state_vector(d):
    c = _circuit(d)
    law = _law(c)
    assert abs(sum(law.values()) - 1) < 1e-9
    for groups in (False, True):
        segment = compile_segment(c, Consume(detectors=True, decisions=True, groups=groups))
        r = segment.run(30_000, seed=d)
        assert r.decisions.shape == (30_000, 3) and r.decisions.dtype == np.int64 and segment.num_decisions == 3
        assert _p_value(np.concatenate([r.detectors, r.decisions], axis=1), law) > 1e-6
        again = segment.run(30_000, seed=d)
        np.testing.assert_array_equal(again.decisions, r.decisions)
    np.testing.assert_array_equal(r.group_decisions, r.decisions[r.group_first_shot])
    # Every shot lies in the law of its group.
    x = np.concatenate([r.detectors, r.decisions], axis=1)
    for g in range(min(r.num_groups, 40)):
        found = r.group_law(g)
        rows = [[row.get(t, 0) for t in range(4)] for row in found.basis]
        for shot in np.flatnonzero(r.group_id == g)[:5].tolist():
            diff = [(int(v) - found.offset.get(t, 0)) % d for t, v in enumerate(x[shot])]
            assert len(sv._row_reduce(rows + [diff], d, 4)) == len(rows)


@pytest.mark.parametrize("d", (2, 3, 5, 65537))
def test_the_decision_table(d):
    segment = compile_segment(_circuit(d), Consume(decisions=True))
    table = segment.decision_table
    assert all(isinstance(row, DecisionRow) for row in table)
    assert [row.kind for row in table] == decision_model(_circuit(d)).classes == ["coin"] * 3
    assert [row.expression for row in table] == ["rec[1]", "rec[2]", "rec[3]"]
    # The copy shares the coin of the record it repeats, and the last record has a coin of its own.
    assert table[0].coin_row == table[1].coin_row and not set(table[0].coin_row) & set(table[2].coin_row)
    quiet = compile_segment(_circuit(d, p=0.0), Consume(decisions=True)).run(500, seed=1).decisions
    assert (quiet[:, 0] == quiet[:, 1]).all() and len(np.unique(quiet[:, 2])) > 1


def test_what_is_not_declared_is_refused_and_stays_as_it_was():
    c = _circuit(3)
    base = Consume(detectors=True, groups=True)
    r = compile_segment(c, base).run(300, seed=4)
    for read in (lambda: r.decisions, lambda: r.group_decisions):
        with pytest.raises(AttributeError, match="decisions=True"):
            read()
    with pytest.raises(AttributeError, match="decisions=True"):
        compile_segment(c, base).decision_table
    plain = compile_segment(_plain(c), base).run(300, seed=4)
    np.testing.assert_array_equal(plain.detectors, r.detectors)
    assert plain.group_keys == r.group_keys
    with pytest.raises(TypeError, match="DECISION records of a Circuit"):
        compile_segment(decision_model(c).model, Consume(decisions=True))
    assert compile_segment(_plain(c), Consume(decisions=True)).run(7, seed=0).decisions.shape == (7, 0)
    # Only a circuit with a random detector is refused for its law, and there the decision does not help.
    bad = Circuit(1, 2)
    for name in ("H", "T", "H", "M"):
        bad.add_gate(name, 0)
    bad.add_gate("DETECTOR", expr="rec[-1]")
    bad.add_gate("DECISION", index=0, rec=-1)
    with pytest.raises(MagicCircuitError, match="NONDETERMINISTIC_DETECTOR"):
        compile_segment(bad, Consume(decisions=True))


@pytest.mark.parametrize("d", (2, 3, 5))
def test_attempts_with_decisions(d):
    c = _circuit(d)
    law = _law(c)
    accept = sum(p for k, p in law.items() if k[0] == 0)
    program = compile_attempts(c, [0], decisions=True)
    det, obs, dec = program.compile_sampler(3).sample(30_000)
    assert obs.shape == (30_000, 0) and dec.dtype == det.dtype == np.uint8
    assert _p_value(np.concatenate([det, dec], axis=1).astype(np.int64), law) > 1e-6
    assert program.accept_lower_bound <= accept + 1e-12
    result = sample_until_accept(program, 4000, seed=3, min_round="auto")
    assert abs(4000 / result.attempts.sum() - accept) < 5 * (accept * (1 - accept) / result.attempts.sum()) ** 0.5 + 1e-3
    # The first accepted shot of row 0 in the stream of the call.
    one = sample_until_accept(program, 1, seed=3)
    assert int(np.flatnonzero(det[:, 0] == 0)[0]) + 1 == int(one.attempts[0])
    # Without decisions the program is the one it was.
    old, new = compile_attempts(_plain(c), [0]), compile_attempts(c, [0])
    assert new.decisions is None and program.decisions.num_decisions == 3
    a, b = sample_until_accept(old, 200, seed=5), sample_until_accept(new, 200, seed=5)
    np.testing.assert_array_equal(a.attempts, b.attempts)
    with pytest.raises(TypeError, match="DECISION records of a Circuit"):
        compile_attempts(program.model, [0], decisions=True)


def test_live_against_the_xtim_port():
    from ._xtim import run_xtim
    text = to_stim(_circuit(2))
    theirs = run_xtim("""
        import xtim.port as port
        r = port.compile(_args['text'], port.Consume(dets=True, decisions=True)).run(40000, seed=5)
        x = np.concatenate([np.asarray(r.dets), np.asarray(r.decisions)], axis=1).astype(int)
        keys, counts = np.unique(x, axis=0, return_counts=True)
        _out([[k, int(n)] for k, n in zip(keys.tolist(), counts)])
    """, text=text)
    law = _law(_circuit(2))
    rows = np.repeat(np.array([k for k, _ in theirs]), [n for _, n in theirs], axis=0)
    assert _p_value(rows, law) > 1e-6
