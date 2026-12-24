"""
The tables behind xtim's `born_dec`, `group_plan_content` and `segment_seed` at every prime q: the operators that
random decisions measure against the state vector, the rotations of a group, and the seeds of the pieces of a run.
"""
from __future__ import annotations

import itertools

import numpy as np
import pytest

from sdim import Circuit
from sdim._magic_decisions import _decision_expressions, _with_targets
from sdim._port_axes import decision_operators
from sdim.attempts import AttemptRefusal, _segment_seed
from sdim.magic import MagicCircuitError, _analyze
from sdim.port import Consume, compile_segment
from sdim.stim_io import to_stim

from . import _statevector as sv


def _random(d, seed, most_records, fault=True):
    """A random circuit with measurements in the middle, resets and Paulis controlled by records, all records decisions."""
    rng = np.random.default_rng([d, seed, 23])
    n = int(rng.integers(1, 3))
    c = Circuit(n, d)
    for q in range(n):
        if rng.random() < 0.85:
            c.add_gate("H", q)
    records = places = 0
    for _ in range(int(rng.integers(4, 13))):
        k, q = rng.random(), int(rng.integers(n))
        if k < 0.35:
            c.add_gate(("T", "T_INV")[int(rng.integers(2))], q)
        elif k < 0.6:
            c.add_gate(("H", "P", "X", "Z", "H_INV", "X_INV")[int(rng.integers(6))], q)
        elif k < 0.75 and n > 1:
            c.add_gate(("CNOT", "CZ", "CNOT_INV", "SWAP")[int(rng.integers(4))], q, 1 - q)
        elif k < 0.85 and fault and places < 2:
            c.add_gate("N1", q, pauli_probs={(int(rng.integers(1, d)), int(rng.integers(d))): 1.0})
            places += 1
        elif k < 0.95 and records < most_records - 1:
            c.add_gate(("M", "M_X")[int(rng.integers(2))], q)
            records += 1
            if rng.random() < 0.4:
                c.add_gate("RESET", q)
        elif records:
            c.add_gate("FEEDBACK", q, rec=-1, pauli=("X", "Z", "X_INV")[int(rng.integers(3))])
    c.add_gate(("M", "M_X")[int(rng.integers(2))], int(rng.integers(n)))
    records += 1
    return c, records


def _apply(psi, label, phase, d):
    """w^phase W(label) on a state with one array index per wire."""
    n = psi.ndim
    for v in range(n):
        x, z = int(label[v]), int(label[n + v])
        if x or z:
            psi = np.moveaxis(np.tensordot(sv.weyl(d, x, z), psi, axes=(1, v)), 0, v)
    return psi * np.exp(2j * np.pi * int(phase) / d)


def _parts(psi, label, phase, d):
    """The part of the state on each eigenspace w^y of w^phase W(label)."""
    powers = [psi]
    for _ in range(d - 1):
        powers.append(_apply(powers[-1], label, phase, d))
    return [sum(np.exp(-2j * np.pi * (y * m % d) / d) * p for m, p in enumerate(powers)) / d for y in range(d)]


def _law_of(table, weights, totals, shifts, d):
    """{values of the random decisions: probability}, from the table alone."""
    size = table.axes.shape[1] // 2
    psi = np.zeros((d,) * size, dtype=complex)
    psi[(0,) * size] = 1
    for g, label in enumerate(table.axes):
        parts = _parts(psi, label, int(table.axis_phases[g]) + totals.get(g, 0), d)
        psi = sum(t * part for t, part in zip(sv.t_phases(d) ** int(weights[g]), parts))
    leaves = {(): psi}
    for k, label, phase in zip(table.decisions, table.operators, table.phases):
        leaves = {(*key, (y + shifts.get(int(k), 0)) % d): part for key, state in leaves.items()
                  for y, part in enumerate(_parts(state, label, phase, d)) if np.linalg.norm(part) > 1e-9}
    return {key: float(np.linalg.norm(part) ** 2) for key, part in leaves.items()}


def _record_law(c, chosen, noise):
    faults = [sv.Fault(i, op.qudit_index, *next(iter(op.params["pauli_probs"])))
              for i, op in enumerate(c.operations) if op.name == "N1"]
    out: dict = {}
    for weight, record, _ in sv.branches(c, faults if noise else [], with_noise=False):
        key = tuple(int(record[k]) for k in chosen)
        out[key] = out.get(key, 0) + weight
    return {key: p for key, p in out.items() if p > 1e-12}


def _same(a, b):
    assert a.keys() == b.keys()
    for key in a:
        assert abs(a[key] - b[key]) < 1e-9


@pytest.mark.parametrize("d", (2, 3, 5))
def test_operators_give_the_law_of_the_decisions(d):
    """Without noise, for every circuit whose T gates commute, those included whose decisions the state engine draws."""
    born = coset = axes = 0
    for seed in range({2: 500, 3: 250, 5: 120}[d]):
        c, records = _random(d, seed, 4 if d == 2 else 3 if d == 3 else 2, fault=False)
        plain, exprs = _decision_expressions(c, list(range(records)))
        try:
            an = _analyze(_with_targets(plain, exprs), True, check=False)
        except MagicCircuitError as error:
            assert error.code == "NONCOMMUTING_T_GATES"
            continue
        single = [len({key[k] for key in _record_law(c, range(records), False)}) == 1 for k in range(records)]
        table = decision_operators(an._sweep, 0, ["deterministic" if one else "coin" for one in single])
        if table.axes.shape[1] // 2 > {2: 9, 3: 6, 5: 4}[d]:
            continue
        assert table.decisions.tolist() == [k for k in range(records) if not single[k]]
        _same(_law_of(table, an.axis_weight, {}, {}, d), _record_law(c, table.decisions, False))
        axes += len(table.axes) > 0 and len(table.decisions) > 0
        segment = compile_segment(_declared(c, records), Consume(decisions=True))
        kinds = [row.kind for row in segment.decision_table]
        assert [kind == "deterministic" for kind in kinds] == single
        born += "born" in kinds
        coset += "born" not in kinds
    assert coset > 20 and born > 10 and axes > 20, (coset, born, axes)


def _declared(c, records):
    out = Circuit(c.num_qudits, c.dimension)
    out.operations.extend(c.operations)
    for k in range(records):
        out.add_gate("DECISION", index=k, rec=k - records)
    return out


@pytest.mark.parametrize("d", (2, 3, 5))
def test_operators_and_totals_give_the_law_of_a_group(d):
    """With sure faults: the totals of the group turn the axes and shift the values."""
    seen = turned = born = 0
    for seed in range({2: 700, 3: 400, 5: 250}[d]):
        c, records = _random(d, seed, 4 if d == 2 else 3 if d == 3 else 2)
        try:
            segment = compile_segment(_declared(c, records), Consume(decisions=True, groups=True))
        except MagicCircuitError:
            continue
        table = segment._decision_operators
        assert table is segment._decision_operators
        kinds = [row.kind for row in segment.decision_table]
        assert table.decisions.tolist() == [k for k, kind in enumerate(kinds) if kind != "deterministic"]
        if table.axes.shape[1] // 2 > {2: 9, 3: 6, 5: 4}[d] or not len(table.decisions):
            continue
        r = segment.run(3, seed=1)
        assert r.num_groups == 1
        F, T = r.group_totals(0)
        _same(_law_of(table, segment._model._axes.axis_weight, T, F, d), _record_law(c, table.decisions, True))
        seen += 1
        turned += bool(T)
        born += "born" in kinds
    assert seen > 40 and turned > 10 and born > 10, (seen, turned, born)


@pytest.mark.parametrize("d", (2, 3, 65537, 2147483629))
def test_operators_at_large_q(d):
    """A pair whose halves are measured: both decisions read the same X of the first wire, whatever q is."""
    c = Circuit(2, d)
    for op in (("H", 0), ("T", 0), ("CNOT", 0, 1), ("X", 1), ("M", 0), ("M", 1)):
        c.add_gate(*op)
    table = compile_segment(_declared(c, 2), Consume(decisions=True))._decision_operators
    # The wires are the two qudits and the two records. V^-1 Z V of a |0...0> start: H turns Z into X^(+-1).
    assert table.decisions.tolist() == [0, 1]
    first, second = table.operators.tolist()
    assert first[0] == second[0] != 0 and not any(first[1:4]) and not any(second[1:4])
    assert (int(table.phases[1]) - int(table.phases[0])) % d == 1
    assert table.axes[0][0] in (1, d - 1) and int(table.axis_phases[0]) == 0
    with pytest.raises(AttributeError, match="decisions=True"):
        compile_segment(_declared(c, 2), Consume(groups=True))._decision_operators


@pytest.mark.parametrize("d", (2, 3, 5, 65537))
def test_group_plans_are_the_rotations_of_a_group(d):
    """Equal contents are equal rotations with equal coins, and the digest is one of the content."""
    c = Circuit(2, d)
    for op in (("H", 0), ("N1", 0), ("T", 0), ("N1", 0), ("T_INV", 0), ("H_INV", 0), ("N1", 0), ("M", 0)):
        c.add_gate(*op, **({"prob": 0.4} if op[0] == "N1" else {}))
    c.add_gate("DETECTOR", expr="rec[-1]")
    segment = compile_segment(c, Consume(detectors=True, groups=True))
    r = segment.run(300, seed=5)
    plans = r._group_plans
    assert len(plans) == r.num_groups and plans is r._group_plans
    contents = {}
    for g, (content, digest) in enumerate(plans):
        assert isinstance(content, bytes) and len(digest) == 16 and r.group_keys[g].endswith(content)
        F, T = r.group_totals(g)
        assert (content == b"") == (not T)
        same = contents.setdefault(content, (digest, T, r.group_law(g).basis))
        assert same == (digest, T, r.group_law(g).basis)
    assert len({digest for digest, _, _ in contents.values()}) == len(contents) > 1
    assert len({tuple(sorted(T.items())) for _, T, _ in contents.values()}) == len(contents)
    with pytest.raises(AttributeError, match="groups=True"):
        compile_segment(c, Consume(detectors=True)).run(1, seed=0)._group_plans


def test_segment_seeds():
    """The values of splitmix64 (Steele, Lea, Flood 2014) that the rule reads, and its limits."""
    from sdim.attempts import _splitmix64
    # The first outputs of the published generator that starts at state 0.
    assert [_splitmix64(k * 0x9E3779B97F4A7C15) for k in range(3)] == [
        0xE220A8397B1DCDAF, 0x6E789E6AA1B965F4, 0x06C45D188009454F]
    assert _segment_seed(7, 0) == 7
    seeds = {_segment_seed(s, k) for s in range(20) for k in range(200)}
    assert len(seeds) == 20 * 200 and all(0 <= s < 1 << 64 for s in seeds)
    for bad in (-1, 1 << 64, None, True, 1.5):
        with pytest.raises(AttemptRefusal) as error:
            _segment_seed(bad, 1)
        assert error.value.code == "ATTEMPT_SEED"
        with pytest.raises(AttemptRefusal) as error:
            _segment_seed(1, bad)
        assert error.value.code == "ATTEMPT_ARGUMENT"


def test_live_segment_seeds_are_xtims():
    from ._xtim import run_xtim
    pairs = [[s, k] for s in (0, 1, 7, 2 ** 40 + 3, 2 ** 64 - 1) for k in (0, 1, 2, 63, 2 ** 40)]
    theirs = run_xtim("""
        from xtim.attempts import segment_seed
        _out([str(segment_seed(s, k)) for s, k in _args['pairs']])
    """, pairs=pairs)
    assert [str(_segment_seed(s, k)) for s, k in pairs] == theirs


def test_live_random_decisions_and_contents_are_xtims():
    """
    The same decisions are random, and the contents of the fault sets of a circuit differ in both tools when
    the coins of the decisions do. xtim also tells apart fault sets that sdim's rows merge.
    """
    from ._xtim import run_xtim
    texts, mine = [], []
    for seed in range(400):
        c, records = _random(2, seed, 4)
        noise = [i for i, op in enumerate(c.operations) if op.name == "N1"]
        copies = []
        for on in itertools.product((0.0, 1.0), repeat=len(noise)):
            copy = Circuit(c.num_qudits, 2)
            for i, op in enumerate(c.operations):
                if i in noise:
                    (fault,) = op.params["pauli_probs"]
                    copy.add_gate("N1", op.qudit_index, pauli_probs={fault: on[noise.index(i)]})
                else:
                    copy.operations.append(op)
            copies.append(_declared(copy, records))
        try:
            segments = [compile_segment(copy, Consume(decisions=True, groups=True)) for copy in copies]
        except MagicCircuitError:
            continue
        runs = [s.run(1, seed=1) for s in segments]
        # A coset has one coin space for a set of faults. A Born decision has none, and there only the operators count.
        coset = all(row.kind != "born" for row in segments[0].decision_table)
        mine.append((segments[0]._decision_operators.decisions.tolist(),
                     [str(sorted(r.group_law(0).basis, key=str)) for r in runs] if coset else None,
                     [r._group_plans[0][0] for r in runs]))
        texts.append([to_stim(copy) for copy in copies])
    theirs = run_xtim("""
        import xtim.port as port
        out = []
        for copies in _args['texts']:
            contents = []
            try:
                for text in copies:
                    s = port.compile(text, port.Consume(decisions=True, groups=True, residual_law=True))
                    found = {(int(kind), bytes(c).hex()) for kind, c, _ in s.run(20, seed=1).group_plan_content}
                    assert len(found) == 1
                    contents.append(list(found)[0])
                out.append([s.born_dec['dec_index'].tolist(), contents])
            except Exception as e:
                assert 'law limitation' in str(e), e
                out.append(None)
        _out(out)
    """, texts=texts)
    served = equal = split = born = 0
    for (random, laws, contents), found in zip(mine, theirs):
        if found is None:
            continue
        served += 1
        assert random == found[0]
        if laws is None:
            born += 1
            continue
        pairs = list(itertools.combinations(range(len(laws)), 2))
        for a, b in pairs:
            if laws[a] != laws[b]:
                split += 1
                assert contents[a] != contents[b] and found[1][a] != found[1][b]
        equal += all((contents[a] == contents[b]) == (found[1][a] == found[1][b]) for a, b in pairs)
    assert served - born > 200 and born > 20 and split > 10 and equal > 0.7 * (served - born), (served, born, split, equal)


def test_live_operators_and_law_of_born_decisions():
    """One T gate and random Clifford gates: how each decision commutes with the axis, and its law in xtim's shots."""
    from ._xtim import run_xtim
    texts, mine, exact = [], [], []
    rng = np.random.default_rng(31)
    while len(texts) < 120:
        c = Circuit(3, 2)
        c.add_gate("H", 0)
        c.add_gate("H", 1)
        c.add_gate("P", 0)
        c.add_gate("CZ", 0, 1)
        c.add_gate("N1", 0, pauli_probs={(1, 0): 1.0})
        c.add_gate("T", 0)
        for _ in range(9):
            q = int(rng.integers(3))
            c.add_gate(*[("H", q), ("P", q), ("X", q), ("Z", q), ("CNOT", q, (q + 1) % 3), ("CZ", 0, 1)][int(rng.integers(6))])
        for q in range(3):
            c.add_gate("M", q)
        law = _record_law(c, range(3), True)
        if len(law) == 1:
            continue
        kinds = ["deterministic" if len({key[k] for key in law}) == 1 else "coin" for k in range(3)]
        plain, exprs = _decision_expressions(c, [0, 1, 2])
        an, faults = _analyze(_with_targets(plain, exprs), True, check=False, noise=True)
        table = decision_operators(an._sweep, 0, kinds)
        n = table.axes.shape[1] // 2
        (axis,) = table.axes
        mine.append([table.decisions.tolist(), [int(o[:n] @ axis[n:] + o[n:] @ axis[:n]) % 2 for o in table.operators]])
        exact.append(law)
        texts.append(to_stim(_declared(c, 3)))
    theirs = run_xtim("""
        import xtim.port as port
        out = []
        for text in _args['texts']:
            s = port.compile(text, port.Consume(decisions=True, groups=True, residual_law=True))
            r = s.run(4000, seed=5)
            kind, content = r.group_plan_content[0][:2]
            x, z, _ = s.plan_structure(bytes([int(kind)]) + len(content).to_bytes(4, 'little') + bytes(content))['axis_table']
            assert len(x) == 1
            b = s.born_dec
            n = b['n']
            table = [int(o[:n].astype(int) @ z[0].astype(int) + o[n:].astype(int) @ x[0].astype(int)) % 2 for o in b['xz']]
            keys, counts = np.unique(np.asarray(r.decisions).astype(int), axis=0, return_counts=True)
            out.append([b['dec_index'].tolist(), table, keys.tolist(), counts.tolist()])
        _out(out)
    """, texts=texts)
    born = 0
    for (random, table), law, (their_random, their_table, keys, counts) in zip(mine, exact, theirs):
        assert random == their_random and table == their_table
        born += any(table)
        found = {tuple(k): n for k, n in zip(keys, counts)}
        assert found.keys() <= law.keys()
        for key, p in law.items():
            assert abs(found.get(key, 0) - 4000 * p) <= 6 * (4000 * p * (1 - p)) ** 0.5 + 1, (key, p, found)
    assert born > 15
