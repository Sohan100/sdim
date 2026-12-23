"""
The output register of `sdim.port`: signs, residual Paulis and rotated axes against the state vector, at
q = 2, 3 and 5, and the signs against xtim at q = 2 (section 25.6 of sdim/tableau/MAGIC.md).
"""
from __future__ import annotations

import itertools
from collections import Counter

import numpy as np
import pytest

from sdim import Circuit
from sdim._magic_expectations import expectation_model
from sdim.magic import MagicCircuitError, decision_model
from sdim.port import Consume, compile_segment
from sdim.stim_io import to_stim

from . import _statevector as sv


def _random(d, seed, noise=True, measure=True):
    """
    A random circuit with T gates and an output register of one or two qudits. Each noise gate gives one Pauli with
    probability 1, so every shot has the same faults. Its records with a noiseless value are
    detectors, and most of the others are decisions.
    """
    rng = np.random.default_rng([d, seed])
    n = int(rng.integers(2, 5 if d == 2 else 4))
    n_out = int(rng.integers(1, min(n, 3)))
    c = Circuit(n, d)
    for q in range(n):
        if rng.random() < 0.8:
            c.add_gate("H", q)
    places = 0
    for _ in range(int(rng.integers(4, 14))):
        k, q = rng.random(), int(rng.integers(n))
        t = (q + 1 + int(rng.integers(n - 1))) % n
        if k < 0.3:
            c.add_gate("CNOT", q, t)
        elif k < 0.6:
            c.add_gate(("T", "T_INV")[int(rng.integers(2))], q)
        elif k < 0.7:
            c.add_gate("P", q)
        elif k < 0.8:
            c.add_gate("H", q)
        elif noise and places < 3:
            fault = (int(rng.integers(d)), int(rng.integers(d)))
            if any(fault):
                c.add_gate("N1", q, pauli_probs={fault: 1.0})
                places += 1
    c.add_gate("OUTPUT_QUBITS", name="out", qudits=list(range(n_out)))
    records = n - n_out if measure else 0
    for q in range(n_out, n_out + records):
        c.add_gate(("M", "M_X")[int(rng.integers(2))], q)
    if not records:
        return c, n_out, []
    classes = decision_model(c, list(range(records))).classes
    declared = []
    for k, name in enumerate(classes):
        if name == "deterministic":
            c.add_gate("DETECTOR", expr=f"rec[{k}]")
            declared.append(k)
    for k, name in enumerate(classes):
        if name == "coin" and rng.random() < 0.8:
            c.add_gate("DECISION", index=len([x for x in declared if classes[x] == "coin"]), rec=k - records)
            declared.append(k)
    return c, n_out, declared


def _leaves(c):
    """The branches of the state vector. The oracle does not read pauli_probs, so the sure Paulis go in as faults."""
    faults = [sv.Fault(i, op.qudit_index, *next(iter(op.params["pauli_probs"])))
              for i, op in enumerate(c.operations) if op.name == "N1"]
    return sv.branches(c, faults, with_noise=False)


def _paulis(d, n, rng, most=12):
    out = [p for p in itertools.product(range(d), repeat=2 * n) if any(p)]
    picks = rng.permutation(len(out))[:most]
    return [(list(out[i][:n]), list(out[i][n:])) for i in picks]


def _weyl(d, x, z):
    u = np.eye(1)
    for a, b in zip(x, z):
        u = np.kron(u, sv.weyl(d, int(a), int(b)))
    return u


def _truth(c, n_out, declared, paulis):
    """Per Pauli {declared values: exponent, or None when the state is not an eigenstate}, from the state vector."""
    d = c.dimension
    total: dict = {}
    for weight, record, psi in _leaves(c):
        key = tuple(int(record[k]) for k in declared)
        m = psi.reshape(d ** n_out, -1)
        rho = weight * (m @ m.conj().T)
        total[key] = total.get(key, 0) + rho
    out = []
    for x, z in paulis:
        u = _weyl(d, x, z)
        found = {}
        for key, rho in total.items():
            e = np.trace(rho @ u) / np.trace(rho).real
            found[key] = int(round(np.angle(e) * d / (2 * np.pi))) % d if abs(abs(e) - 1) < 1e-9 else None
        out.append(found)
    return out


def _one_relation(found: dict, d: int) -> bool:
    """Whether the exponent is one affine function of the declared values on their whole support."""
    if any(k is None for k in found.values()):
        return False
    rows = [[*key, 1, k] for key, k in found.items()]
    width = len(rows[0])
    return len(sv._row_reduce(rows, d, width)) == len(sv._row_reduce([r[:-1] for r in rows], d, width - 1))


@pytest.mark.parametrize("d, part", [(2, 0), (2, 1), (2, 2), (3, 0), (3, 1), (5, 0)])
def test_signs_are_those_of_the_state_vector(d, part):
    """
    With the faults of a circuit fixed, a Pauli is definite exactly when one relation gives its exponent from the
    declared records on their whole support, and the exponent is the one of the state.
    """
    served = definite = varying = adaptive = 0
    for seed in range(1000 * part, 1000 * part + (120 if d == 2 else 150 if d == 3 else 220)):
        try:
            c, n_out, declared = _random(d, seed)
            segment = compile_segment(c, Consume(detectors=True, decisions=True, groups=True, output=True))
        except MagicCircuitError as error:
            assert error.code in ("NONCOMMUTING_T_GATES", "BORN_DECISION", "QUBIT_ROTATED_DECISION",
                                  "FAULT_BETWEEN_MERGED_GATES", "NONDETERMINISTIC_DETECTOR"), (seed, error)
            continue
        served += 1
        paulis = _paulis(d, n_out, np.random.default_rng(seed))
        truth = _truth(c, n_out, declared, paulis)
        r = segment.run(30, seed=seed)
        reference = sv.reference_record(c)
        raw = np.concatenate([(r.detectors + [reference[k] for k in declared[:segment.num_detectors]]) % d,
                              r.decisions], axis=1) if declared else np.zeros((30, 0), np.int64)
        s = r.signs(paulis)
        assert s.definite.shape == s.exponent.shape == (30, len(paulis))
        for p, found in enumerate(truth):
            want = _one_relation(found, d)
            assert (s.definite[:, p] == want).all(), (seed, paulis[p], found)
            if want:
                assert s.exponent[:, p].tolist() == [found[tuple(row)] for row in raw.tolist()], (seed, paulis[p])
                definite += 1
                varying += len(set(found.values())) > 1
            else:
                assert not s.exponent[:, p].any()
                adaptive += any(k is not None for k in found.values())
        first = r.group_signs(paulis)
        np.testing.assert_array_equal(first.definite, s.definite[r.group_first_shot])
        np.testing.assert_array_equal(first.exponent, s.exponent[r.group_first_shot])
    assert served >= 40 and definite > 40 and varying > 5, (served, definite, varying, adaptive)


@pytest.mark.parametrize("d", (2, 3, 5))
def test_prefix_and_plan_give_the_noisy_state(d):
    """
    Without measurements the whole register is the output, and W(prefix) prod S_Q(eta) takes the noiseless state to
    the noisy one. Each Q is its label times a power of w that the plan does not hold, so the
    test looks for one choice of these powers.
    """
    rotated = 0
    omega = np.exp(2j * np.pi / d)
    for seed in range(60):
        rng = np.random.default_rng([d, seed, 7])
        n = 2
        c, quiet = Circuit(n, d), Circuit(n, d)
        for q in range(n):
            for x in (c, quiet):
                x.add_gate("H", q)
        for _ in range(int(rng.integers(4, 10))):
            k, q = rng.random(), int(rng.integers(n))
            if k < 0.25:
                fault = (int(rng.integers(d)), int(rng.integers(d)))
                if any(fault):
                    c.add_gate("N1", q, pauli_probs={fault: 1.0})
                continue
            gate = ("CNOT", q, 1 - q) if k < 0.4 else (("T", "T_INV", "H", "P")[int(rng.integers(4))], q)
            for x in (c, quiet):
                x.add_gate(*gate)
        c.add_gate("OUTPUT_QUBITS", name="out", qudits=[0, 1])
        try:
            segment = compile_segment(c, Consume(groups=True, output=True))
        except MagicCircuitError:
            continue
        r = segment.run(3, seed=0)
        assert r.num_groups == 1
        plan = segment.plan_structure(r.group_keys[0])
        np.testing.assert_array_equal(plan.prefix, r.group_prefix[0])
        if len(plan.axes) > 3:
            continue
        (_, _, start), = sv.branches(quiet)
        (_, _, end), = _leaves(c)
        start, end = start.reshape(-1), end.reshape(-1)
        rotations = []
        for e, label in zip(plan.exponents.tolist(), plan.paulis.tolist()):
            Q = _weyl(d, label[:n], label[n:])
            choices = []
            for phase in range(d):
                A = Q * omega ** phase
                if d == 2:
                    choices.append(np.cos(np.pi / 4 * e) * np.eye(4) - 1j * np.sin(np.pi / 4 * e) * A)
                    continue
                # S_Q(e) = sum_y w^(e y^2 / 2) |Q = w^y><Q = w^y|.
                U = np.zeros((d ** n, d ** n), complex)
                for y in range(d):
                    proj = sum(omega ** (-y * m % d) * np.linalg.matrix_power(A, m) for m in range(d)) / d
                    U += omega ** (e * y * y * (d + 1) // 2 % d) * proj
                choices.append(U)
            rotations.append(choices)
        P = _weyl(d, plan.prefix[:n], plan.prefix[n:])
        best = 0
        for pick in itertools.product(*rotations):
            v = start
            for U in pick:
                v = U @ v
            best = max(best, abs(np.vdot(P @ v, end)))
        assert best > 1 - 1e-9, (seed, best, plan)
        rotated += len(plan.axes) > 0
    assert rotated > 5


@pytest.mark.parametrize("d", (2, 3, 5, 7, 65537, 2147483629))
def test_deterministic_paulis_follow_the_faults(d):
    """A checked T state with noise: the signs of its stabilizer and of a Pauli on a T axis, at every q."""
    c = Circuit(3, d)
    for op in (("H", 0), ("T", 0), ("CNOT", 0, 1), ("N1", 0), ("N1", 1), ("H", 2), ("M", 2)):
        c.add_gate(*op, **({"prob": 0.3} if op[0] == "N1" else {}))
    c.add_gate("DECISION", index=0, rec=-1)
    c.add_gate("OUTPUT_QUBITS", name="out", qudits=[0, 1])
    segment = compile_segment(c, Consume(decisions=True, groups=True, output=True))
    r = segment.run(400, seed=3)
    s = r.signs(["Z0*Z1^-1", "Z0", "X0"])
    assert s.definite[:, 0].all() and not s.definite[:, 1:].any()
    # The residual Pauli moves Z_0 Z_1^-1 by its X powers. The pair starts at exponent 0.
    prefix = r.group_prefix[r.group_id]
    np.testing.assert_array_equal(s.exponent[:, 0], (prefix[:, 0] - prefix[:, 1]) % d)
    assert len(np.unique(s.exponent[:, 0])) > 1
    assert expectation_model(c, ["Z0*Z1^-1"]).classes == ["deterministic"]
    x = ([1, 0], [0, 0])
    assert not r.signs([x]).definite.any()
    everything = r.signs([([0, 0], [0, 0])])
    assert everything.definite.all() and not everything.exponent.any()
    for g in range(min(20, r.num_groups)):
        plan = segment.plan_structure(r.group_keys[g])
        np.testing.assert_array_equal(plan.prefix, r.group_prefix[g])
        assert sorted(r.group_totals(g)[1]) == plan.axes.tolist()


def test_a_bell_pair_needs_its_record():
    """Z on one half has a sign only when the record of the other half is declared, as in xtim."""
    for d in (2, 3):
        c = Circuit(2, d)
        for op in (("H", 0), ("CNOT", 0, 1), ("M", 1)):
            c.add_gate(*op)
        c.add_gate("OUTPUT_QUBITS", name="out", qudits=[0])
        plain = compile_segment(c, Consume(output=True)).run(100, seed=1)
        assert not plain.signs(["Z0", "X0"]).definite.any()
        c.add_gate("DECISION", index=0, rec=-1)
        assert not compile_segment(c, Consume(output=True)).run(100, seed=1).signs(["Z0"]).definite.any()
        r = compile_segment(c, Consume(output=True, decisions=True)).run(100, seed=1)
        s = r.signs(["Z0", "X0"])
        assert s.definite[:, 0].all() and not s.definite[:, 1].any()
        np.testing.assert_array_equal(s.exponent[:, 0], r.decisions[:, 0])
        if d == 2:
            np.testing.assert_array_equal(s.signs()[:, 0], 1 - 2 * r.decisions[:, 0])
        else:
            with pytest.raises(ValueError, match="q = 2"):
                s.signs()


@pytest.mark.parametrize("d", (2, 3, 5))
def test_group_outcomes_are_the_coins_of_the_shots(d):
    c = Circuit(3, d)
    for op in (("H", 0), ("T", 0), ("N1", 0), ("CNOT", 0, 1), ("T_INV", 0), ("CNOT_INV", 0, 1), ("M_X", 0), ("H", 2),
               ("M", 2), ("M", 1)):
        c.add_gate(*op, **({"prob": 0.5} if op[0] == "N1" else {}))
    for k in (0, 2):
        c.add_gate("DETECTOR", expr=f"rec[{k}]")
    c.add_gate("DECISION", index=0, rec=1 - 3)
    r = compile_segment(c, Consume(detectors=True, decisions=True, groups=True)).run(600, seed=2)
    x = np.concatenate([r.detectors, r.decisions], axis=1)
    sizes = set()
    for g in range(r.num_groups):
        law, digits = r.group_law(g), r.group_outcomes(g)
        basis = np.array([[row.get(t, 0) for t in range(3)] for row in law.basis], np.int64).reshape(-1, 3)
        offset = np.array([law.offset.get(t, 0) for t in range(3)])
        np.testing.assert_array_equal((offset + digits @ basis) % d, x[r.group_id == g])
        sizes.add(digits.shape[1])
    assert sizes == {1, 2}
    only = compile_segment(c, Consume(groups=True, detectors=True)).run(600, seed=2)
    law = only.group_law(0)
    assert only.group_outcomes(0).shape == ((only.group_id == 0).sum(), len(law.basis))
    with pytest.raises(AttributeError, match="detectors=True"):
        compile_segment(c, Consume(groups=True)).run(5, seed=2).group_outcomes(0)


def test_refusals_and_undeclared_reads():
    c = Circuit(2, 3)
    c.add_gate("H", 0)
    c.add_gate("T", 0)
    with pytest.raises(MagicCircuitError, match="OUTPUT_QUBITS"):
        compile_segment(c, Consume(output=True))
    c.add_gate("OUTPUT_QUBITS", name="out", qudits=[0])
    segment = compile_segment(c, Consume(output=True))
    r = segment.run(4, seed=0)
    for read in (lambda: r.group_prefix, lambda: r.group_signs(["Z0"]), lambda: r.group_id):
        with pytest.raises(AttributeError, match="groups=True"):
            read()
    plain = compile_segment(c, Consume(groups=True))
    for read in (lambda: plain.run(4, seed=0).signs(["Z0"]), lambda: plain.run(4, seed=0).group_prefix,
                 lambda: plain.plan_structure(b"")):
        with pytest.raises(AttributeError, match="output=True"):
            read()
    for bad, error in (("X1", ValueError), (([1, 0], [0, 0]), ValueError), (3, TypeError), (([1], [0], 1), ValueError)):
        with pytest.raises(error):
            r.signs([bad])
    assert r.signs([]).definite.shape == (4, 0)
    assert segment.run(0, seed=0).signs(["Z0"]).definite.shape == (0, 1)
    with pytest.raises(TypeError, match="OUTPUT_QUBITS"):
        compile_segment(decision_model(c).model, Consume(output=True))


def test_live_signs_have_xtims_law():
    """The joint counts of (detectors, decisions, signs of every Pauli) on random noisy circuits, against xtim's."""
    from scipy.stats import chi2_contingency

    from ._xtim import run_xtim
    texts, mine, paulis = [], [], []
    seed = 5000
    while len(texts) < 40:
        seed += 1
        try:
            c, n_out, _ = _random(2, seed)
            noisy = Circuit(c.num_qudits, 2)
            for op in c.operations:
                if op.name == "N1":
                    noisy.add_gate("N1", op.qudit_index, prob=0.4)
                else:
                    noisy.operations.append(op)
            segment = compile_segment(noisy, Consume(detectors=True, decisions=True, output=True))
        except MagicCircuitError:
            continue
        ps = [[list(p[:n_out]), list(p[n_out:]), sum(a * b for a, b in zip(p[:n_out], p[n_out:]))]
              for p in itertools.product((0, 1), repeat=2 * n_out) if any(p)]
        r = segment.run(3000, seed=seed)
        rows = np.concatenate([r.detectors, r.decisions, r.signs(ps).signs()], axis=1)
        mine.append(Counter(map(tuple, rows.tolist())))
        texts.append(to_stim(noisy))
        paulis.append(ps)
    theirs = run_xtim("""
        import xtim.port as port
        out = []
        for text, paulis in zip(_args['texts'], _args['paulis']):
            try:
                s = port.compile(text, port.Consume(dets=True, decisions=True, groups=True, residual_law=True))
            except Exception as e:
                out.append(str(e)[:80]); continue
            r = s.run(3000, seed=11)
            n, w = s.record_layout()['n'], s.output_wires
            L = []
            for x, z, phase in paulis:
                a, b = np.zeros(n, np.uint8), np.zeros(n, np.uint8)
                for i in range(len(x)):
                    a[w[i]], b[w[i]] = x[i], z[i]
                L.append((a, b, phase % 4))
            rows = np.concatenate([np.asarray(r.dets).astype(int), np.asarray(r.decisions).astype(int),
                                   np.asarray(r.signs(L)).astype(int)], axis=1)
            keys, counts = np.unique(rows, axis=0, return_counts=True)
            out.append([[k, int(c)] for k, c in zip(keys.tolist(), counts)])
        _out(out)
    """, texts=texts, paulis=paulis)
    compared, tests, small = 0, 0, 1.0
    for text, a, b in zip(texts, mine, theirs):
        if isinstance(b, str):
            continue
        compared += 1
        b = Counter({tuple(k): c for k, c in b})
        keys = sorted(set(a) | set(b))
        table = np.array([[a[k] for k in keys], [b[k] for k in keys]])
        assert all(table[:, i].min() > 0 for i in range(len(keys)) if table[:, i].sum() > 60), (text, a, b)
        big = table[:, table.sum(0) >= 20]
        rest = table[:, table.sum(0) < 20].sum(1, keepdims=True)
        table = np.concatenate([big, rest], axis=1) if rest.sum() else big
        if table.shape[1] > 1:
            tests += 1
            small = min(small, chi2_contingency(table).pvalue)
    assert compared > 30 and tests > 10 and small > 1e-6, (compared, tests, small)
