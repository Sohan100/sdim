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
    copy = Circuit(n, d)
    copy.operations.extend(c.operations)
    for k in range(records):
        copy.add_gate("DECISION", index=k, rec=k - records)
    classes = [row.kind for row in compile_segment(copy, Consume(decisions=True)).decision_table]
    declared = []
    for k, name in enumerate(classes):
        if name == "deterministic":
            c.add_gate("DETECTOR", expr=f"rec[{k}]")
            declared.append(k)
    for k, name in enumerate(classes):
        if name != "deterministic" and rng.random() < 0.8:
            c.add_gate("DECISION", index=len([x for x in declared if classes[x] != "deterministic"]), rec=k - records)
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
            assert error.code in ("NONCOMMUTING_T_GATES",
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


def _rotation(d, label, phase, eta):
    """S_Q(eta) for Q = w^phase W(label), with no choice left open."""
    n = len(label) // 2
    Q = _weyl(d, label[:n], label[n:]) * np.exp(2j * np.pi * phase / d)
    if d == 2:
        return np.cos(np.pi / 4 * eta) * np.eye(2 ** n) - 1j * np.sin(np.pi / 4 * eta) * Q
    omega = np.exp(2j * np.pi / d)
    U = np.zeros((d ** n, d ** n), complex)
    for y in range(d):                       # sum_y w^(eta y^2 / 2) |Q = w^y><Q = w^y|
        proj = sum(omega ** (-y * m % d) * np.linalg.matrix_power(Q, m) for m in range(d)) / d
        U += omega ** (eta * y * y * (d + 1) // 2 % d) * proj
    return U


def _without_noise(c):
    quiet = Circuit(c.num_qudits, c.dimension)
    quiet.operations.extend(op for op in c.operations if op.name != "N1")
    return quiet


def _register_states(leaves, declared, d, n_out):
    """{declared raw values: the state of the register, not normalized}."""
    out: dict = {}
    for weight, record, psi in leaves:
        m = psi.reshape(d ** n_out, -1)
        key = tuple(int(record[k]) for k in declared)
        out[key] = out.get(key, 0) + weight * (m @ m.conj().T)
    return out


def _check_plan(c, n_out, declared, segment):
    """
    Every branch of the noisy circuit against the operator of the plan on the branch of the noiseless circuit
    that it comes from. Returns the plan and whether it says that it gives the state.
    """
    from sdim.port import _read_key

    d = c.dimension
    r = segment.run(5, seed=0)
    assert r.num_groups == 1
    plan = segment.plan_structure(r.group_keys[0])
    np.testing.assert_array_equal(plan.prefix, r.group_prefix[0])
    assert plan.reads.shape == (len(plan.axes), len(declared))
    assert not plan.phases[~plan.fixed].any() and not plan.reads[~plan.fixed].any()
    if not plan.fixed.all():
        return plan, False
    F, _ = _read_key(r.group_keys[0])
    reference = sv.reference_record(c)
    noisy = _register_states(_leaves(c), declared, d, n_out)
    quiet = _register_states(sv.branches(_without_noise(c)), declared, d, n_out)
    P = _weyl(d, plan.prefix[:n_out], plan.prefix[n_out:])
    for raw, rho in noisy.items():
        y = [(v - reference[k]) % d if t < segment.num_detectors else v for t, (v, k) in enumerate(zip(raw, declared))]
        U = P
        for eta, label, phase, reads in zip(plan.exponents, plan.paulis, plan.phases, plan.reads):
            U = U @ _rotation(d, label, int(phase + reads @ y) % d if len(y) else int(phase), int(eta))
        start = quiet[tuple((v - F.get(t, 0)) % d for t, v in enumerate(raw))]
        np.testing.assert_allclose(U @ start @ U.conj().T, rho, atol=1e-9, err_msg=str((c, raw, plan)))
    return plan, True


@pytest.mark.parametrize("d", (2, 3, 5, 7))
def test_axes_have_their_phases(d):
    """A Pauli after the T gate turns the axis Z into w^k Z, at every power of the Pauli."""
    for gates in ([], ["P"]):
        for k in range(d):
            for name in ("X", "Z"):
                c = Circuit(1, d)
                c.add_gate("H", 0)
                for g in gates:
                    c.add_gate(g, 0)
                c.add_gate("N1", 0, pauli_probs={(1, 0): 1.0})
                c.add_gate("T", 0)
                for _ in range(k):
                    c.add_gate(name, 0)
                c.add_gate("OUTPUT_QUBITS", name="out", qudits=[0])
                plan, exact = _check_plan(c, 1, [], compile_segment(c, Consume(groups=True, output=True)))
                assert exact and len(plan.axes) == 1
                assert int(plan.phases[0]) == (-k % d if name == "X" else 0)


@pytest.mark.parametrize("d", (2, 3, 5, 65537, 2147483629))
def test_gates_and_their_inverses_leave_the_axis(d):
    """Random Clifford gates after the T gate and then their inverses: the axis is Z again with the phase 0."""
    rng = np.random.default_rng([d, 3])
    inverse = {"H": "H_INV", "P": "P_INV", "X": "X_INV", "Z": "Z_INV", "CNOT": "CNOT_INV", "CZ": "CZ_INV", "SWAP": "SWAP"}
    inverse.update({v: k for k, v in inverse.items()})
    seen = 0
    for _ in range(20):
        gates = []
        for _ in range(40):
            name, q = list(inverse)[int(rng.integers(len(inverse)))], int(rng.integers(3))
            gates.append((name, q, (q + 1) % 3) if name in ("CNOT", "CNOT_INV", "CZ", "CZ_INV", "SWAP") else (name, q))
        for back in (False, True):
            c = Circuit(3, d)
            c.add_gate("H", 0)
            c.add_gate("N1", 0, pauli_probs={(1, 0): 1.0})
            c.add_gate("T", 0)
            for g in gates + ([(inverse[g[0]], *g[1:]) for g in reversed(gates)] if back else []):
                c.add_gate(*g)
            c.add_gate("OUTPUT_QUBITS", name="out", qudits=[0, 1, 2])
            segment = compile_segment(c, Consume(groups=True, output=True))
            plan = segment.plan_structure(segment.run(1, seed=0).group_keys[0])
            assert plan.fixed.all() and len(plan.axes) == 1
            if back:
                assert plan.paulis.tolist() == [[0, 0, 0, 1, 0, 0]] and plan.phases.tolist() == [0]
            seen += not back and int(plan.phases[0]) > 0
    assert seen > 5


@pytest.mark.parametrize("d", (2, 3, 5, 7))
def test_the_phase_of_an_axis_can_depend_on_a_record(d):
    """A Pauli controlled by a random record, or a measured partner of a pair, puts the record in the phase."""
    for kind in ("feedback", "partner", "reset"):
        c = Circuit(2, d)
        c.add_gate("H", 0)
        c.add_gate("H", 1)
        if kind == "partner":
            c.add_gate("CNOT", 1, 0)
        c.add_gate("N1", 0, pauli_probs={(1, 0): 1.0})
        c.add_gate("T", 0)
        if kind == "partner":
            c.add_gate("CNOT_INV", 1, 0)
        c.add_gate("M", 1)
        if kind == "feedback":
            c.add_gate("FEEDBACK", 0, rec=-1, pauli="X")
        if kind == "reset":
            c.add_gate("FEEDBACK", 0, rec=-1, pauli="X_INV")
            c.add_gate("RESET", 1)
            c.add_gate("H", 1)
        undeclared = Circuit(2, d)
        undeclared.operations.extend(c.operations)
        undeclared.add_gate("OUTPUT_QUBITS", name="out", qudits=[0])
        c.add_gate("DECISION", index=0, rec=-1)
        c.add_gate("OUTPUT_QUBITS", name="out", qudits=[0])
        plan, exact = _check_plan(c, 1, [0], compile_segment(c, Consume(decisions=True, groups=True, output=True)))
        assert exact and plan.reads.any() and len(plan.axes) == 1, (kind, plan)
        plan, exact = _check_plan(undeclared, 1, [], compile_segment(undeclared, Consume(groups=True, output=True)))
        assert not exact, kind


@pytest.mark.parametrize("d", (2, 3, 5, 7))
def test_prefix_and_plan_give_the_noisy_state(d):
    """
    On random circuits with Paulis, measurements in the middle, resets and Paulis controlled by records, the plan
    gives the state of every branch whenever it says so. Without measurements it always does.
    """
    exact = rotated = depends = constant = refused = 0
    for seed in range({2: 1200, 3: 400}.get(d, 150)):
        rng = np.random.default_rng([d, seed, 11])
        n, measure = (3 if d < 5 else 2), seed % 4 > 0
        n_out = int(rng.integers(1, n)) if measure else n
        c = Circuit(n, d)
        for q in range(n):
            if rng.random() < 0.85:
                c.add_gate("H", q)
        records = places = 0
        for _ in range(int(rng.integers(5, 14))):
            k, q = rng.random(), int(rng.integers(n))
            t = (q + 1 + int(rng.integers(n - 1))) % n
            if k < 0.2:
                fault = (int(rng.integers(d)), int(rng.integers(d)))
                if any(fault) and places < 3:
                    c.add_gate("N1", q, pauli_probs={fault: 1.0})
                    places += 1
            elif k < 0.35:
                c.add_gate(("CNOT", "CZ", "CNOT_INV", "SWAP")[int(rng.integers(4))], q, t)
            elif k < 0.55:
                c.add_gate(("T", "T_INV")[int(rng.integers(2))], q)
            elif k < 0.75:
                c.add_gate(("X", "Z", "X_INV", "Z_INV")[int(rng.integers(4))], q)
            elif k < 0.85:
                c.add_gate(("P", "H", "P_INV", "H_INV")[int(rng.integers(4))], q)
            elif measure and k < 0.93 and q >= n_out:
                c.add_gate(("M", "M_X")[int(rng.integers(2))], q)
                records += 1
                if rng.random() < 0.5:
                    c.add_gate("RESET", q)
            elif records:
                c.add_gate("FEEDBACK", q, rec=-1, pauli=("X", "Z", "X_INV")[int(rng.integers(3))])
        for q in range(n_out, n):
            c.add_gate(("M", "M_X")[int(rng.integers(2))], q)
            records += 1
        c.add_gate("OUTPUT_QUBITS", name="out", qudits=list(range(n_out)))
        try:
            classes = decision_model(c, list(range(records))).classes if records else []
            declared = [k for k, name in enumerate(classes) if name == "deterministic"]
            for k in declared:
                c.add_gate("DETECTOR", expr=f"rec[{k}]")
            coins = [k for k, name in enumerate(classes) if name == "coin"]
            for i, k in enumerate(coins):
                c.add_gate("DECISION", index=i, rec=k - records)
            segment = compile_segment(c, Consume(detectors=True, decisions=True, groups=True, output=True))
        except MagicCircuitError:
            continue
        plan, good = _check_plan(c, n_out, declared + coins, segment)
        assert good or measure, (seed, plan)
        exact += good and len(plan.axes) > 0
        refused += not good
        rotated += len(plan.axes) > 0
        depends += good and plan.reads.any()
        constant += good and plan.phases.any()
    assert exact > 20 and constant > 10 and depends > 2, (exact, rotated, depends, constant, refused)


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


def test_live_axis_phases_are_xtims():
    """The axis of one T gate after random Clifford gates: label and phase, i^p X^x Z^z in xtim's table."""
    from ._xtim import run_xtim
    texts, mine = [], []
    rng = np.random.default_rng(8)
    for _ in range(60):
        c = Circuit(3, 2)
        c.add_gate("H", 0)
        c.add_gate("P", 0)
        c.add_gate("CNOT", 0, 1)
        c.add_gate("N1", 0, pauli_probs={(1, 0): 1.0})
        c.add_gate("T", 0)
        for _ in range(8):
            q = int(rng.integers(2))
            c.add_gate(*[("H", q), ("P", q), ("X", q), ("Z", q), ("CNOT", q, 1 - q), ("CZ", 0, 1)][int(rng.integers(6))])
        c.add_gate("M", 2)
        c.add_gate("DETECTOR", expr="rec[-1]")
        c.add_gate("OUTPUT_QUBITS", name="out", qudits=[0, 1])
        segment = compile_segment(c, Consume(groups=True, output=True))
        plan = segment.plan_structure(segment.run(1, seed=0).group_keys[0])
        assert plan.fixed.all() and len(plan.axes) == 1
        (label,), (phase,) = plan.paulis.tolist(), plan.phases.tolist()
        mine.append([label, (2 * phase + label[0] * label[2] + label[1] * label[3]) % 4])
        texts.append(to_stim(c))
    theirs = run_xtim("""
        import xtim.port as port
        out = []
        for text in _args['texts']:
            s = port.compile(text, port.Consume(groups=True, residual_law=True))
            kind, content = s.run(1, seed=1).group_plan_content[0][:2]
            x, z, p = s.plan_structure(bytes([int(kind)]) + len(content).to_bytes(4, 'little') + bytes(content))['axis_table']
            w = list(s.output_wires)
            assert len(p) == 1
            out.append([[int(v) for v in [*x[0][w], *z[0][w]]], int(p[0]) % 4])
        _out(out)
    """, texts=texts)
    assert mine == theirs
    assert len({p for _, p in mine}) == 4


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
