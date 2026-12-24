"""
The arrays of a correction applied to a state vector: with the fired faults as the hypothesis the corrected
state is the noiseless one, with fidelity 1 (sections 20.4 and 20.5 of `sdim/tableau/MAGIC.md`).

Every phase comes from the arrays and the model. Nothing is maximized over a phase, a sign or a Pauli.
"""
from __future__ import annotations

import itertools

import numpy as np
import pytest

from sdim import Circuit, magic
from sdim import _magic_correct as mc

from . import _statevector as sv
from .test_magic_correction_arrays import _row


def _on(gate, qudits, n, d, state):
    """A gate matrix on some qudits of a state (or of the columns of a matrix)."""
    k = len(qudits)
    psi = state.reshape((d,) * n + (-1,))
    psi = np.tensordot(gate.reshape((d,) * (2 * k)), psi, axes=(range(k, 2 * k), qudits))
    return np.moveaxis(psi, range(k), qudits).reshape(state.shape)


def _apply(c, state, faults=(), start=0, clifford=False):
    """
    The gates of a circuit from instruction `start` on, with faults {instruction: [(qudit, x, z)]} and
    without its measurements. `clifford` leaves out the T gates.
    """
    d, n = c.dimension, c.num_qudits
    for i, op in enumerate(c.operations[start:], start):
        if op.name in ("N1", "PAULI"):
            for q, x, z in dict(faults).get(i, ()):
                state = _on(sv.weyl(d, x, z), [q], n, d, state)
        elif op.name in ("M", "DETECTOR", "LOGICAL_OBSERVABLE") or clifford and op.name in ("T", "T_INV"):
            continue
        else:
            qudits = [op.qudit_index] + ([] if op.target_index is None else [op.target_index])
            state = _on(sv.gate_matrix(op.name, d), qudits, n, d, state)
    return state


def _circuit(d, seed, late):
    """
    A product of T gates and its inverse with noise between them, read out in the basis of the noiseless
    state: the last qudit is a detector, the others are observables. With `late` the detector is read
    before the second half of the T gates, and noise comes only before it.
    """
    rng = np.random.default_rng(seed)
    n = 3
    c = Circuit(n, d)
    pairs = [tuple(int(v) for v in rng.choice(n - 1 if late else n, 2, replace=False)) for _ in range(2)]
    data = range(n - 1 if late else n)
    for q in data:
        c.add_gate("H", q)
        if rng.random() < 0.5:
            c.add_gate("Z", q)
    if late:
        c.add_gate("CNOT", int(rng.integers(n - 1)), n - 1)
        c.add_gate("CNOT_INV", int(rng.integers(n - 1)), n - 1)
        c.operations.pop()                      # undone below, so that the check is deterministic
        control = c.operations[-1].qudit_index

    def layer(inverse):
        gates = [("T", (0,)), ("CNOT", pairs[0]), ("T", (pairs[0][1],)), ("CNOT", pairs[1]), ("T", (pairs[1][1],)),
                 ("CNOT_INV", pairs[1]), ("CNOT_INV", pairs[0])]
        if inverse:
            other = {"T": "T_INV", "CNOT": "CNOT_INV", "CNOT_INV": "CNOT"}
            gates = [(other[g], q) for g, q in reversed(gates)]
        for g, q in gates:
            c.add_gate(g, *q)
            if rng.random() < 0.35 and not (late and inverse):
                c.add_gate("N1", q[-1], prob=0.1)

    layer(False)
    for q in data:
        c.add_gate("N1", q, prob=0.1)
    if late:
        c.add_gate("CNOT_INV", control, n - 1)
        c.add_gate("N1", n - 1, prob=0.1)
        c.add_gate("M", n - 1)
        c.add_gate("DETECTOR", expr="rec[-1]")
    layer(True)
    for q in data:
        c.add_gate("H_INV", q)
        if rng.random() < 0.5:
            c.add_gate("X", q)
    if not late:
        c.add_gate("M", n - 1)
        c.add_gate("DETECTOR", expr="rec[-1]")
    for q in range(n - 1):
        c.add_gate("M", q)
        c.add_gate("LOGICAL_OBSERVABLE", expr="rec[-1]")
    return c


def _setup(c, rng, corrector_rule):
    """The corrector, a random set of faults as a hypothesis, the same faults on the state, and the axes at the end."""
    d, n = c.dimension, c.num_qudits
    op = magic.operator_model(c, merge=False)
    model = op.model
    rows = {int(r): int(rng.integers(1, d))
            for r in rng.choice(model.num_rows, size=min(model.num_rows, int(rng.integers(1, 4))), replace=False)}
    faults: dict = {}
    for r, v in sorted(rows.items()):
        kind = int(model.fault_kind[r])
        faults.setdefault(int(model.noise_instruction[int(model.fault_gate[r])]), []).append(
            (int(model.fault_qudit[r]), v * (1 - kind), v * kind))
    hyp = magic.Hypothesis(np.array([0, len(rows)]), np.array(sorted(rows), dtype=np.int64),
                           np.array([rows[r] for r in sorted(rows)], dtype=np.int64))
    axes = []
    for i, gate in enumerate(c.operations):
        if gate.name in ("T", "T_INV"):
            # Every axis commutes with the T gates after it, so the Clifford gates alone carry it.
            V = _apply(c, np.eye(d ** n, dtype=complex), start=i + 1, clifford=True)
            axes.append(V @ _on(sv.weyl(d, 0, 1), [gate.qudit_index], n, d, np.eye(d ** n, dtype=complex)) @ V.conj().T)
    return magic.compile_corrector(op, correction=corrector_rule), op, hyp, faults, axes


def _basis_state(psi, d, n) -> tuple:
    """The digits of a state that is a basis state."""
    at = np.flatnonzero(np.abs(psi) > 1e-9)
    assert len(at) == 1
    return tuple(int(v) for v in np.unravel_index(at[0], (d,) * n))


def _syndromes(psi, reference, d, n):
    """(shift of the detector, the normalized state with that outcome)."""
    parts = psi.reshape(-1, d)
    for v in range(d):
        norm = np.linalg.norm(parts[:, v])
        if norm > 1e-6:
            kept = np.zeros_like(parts)
            kept[:, v] = parts[:, v] / norm
            yield (v - reference[-1]) % d, v, kept.reshape(-1)


def _eigenspace(P, value, order):
    """The projector on the eigenvalue exp(2 pi i value / order) of a unitary with P**order = 1."""
    out, power = np.zeros_like(P), np.eye(len(P), dtype=complex)
    for k in range(order):
        out += np.exp(-2j * np.pi * value * k / order) * power
        power = power @ P
    np.testing.assert_allclose(power, np.eye(len(P)), atol=1e-8)
    return out / order


@pytest.mark.parametrize("d,count", [(2, 60), (3, 30), (5, 8), (7, 4)])
def test_the_optimal_arrays_restore_the_noiseless_state(d, count):
    """
    The correction moves the readout O_k prod_g Q_g^(-e_g) with its phase and frame onto qudit k. As an
    operator it sends the joint eigenstate with the values x to |x>, and the noisy state goes to the noiseless one.
    """
    n, rotated, with_y, framed = 3, 0, 0, 0
    order = 4 if d == 2 else d
    for seed in range(count):
        c = _circuit(d, seed, late=False)
        rng = np.random.default_rng(seed + 1000)
        zero = np.eye(d ** n, 1, dtype=complex)[:, 0]
        quiet = _basis_state(_apply(c, zero), d, n)
        corrector, op, hyp, faults, axes = _setup(c, rng, "optimal")
        phase = mc._Data(op).phase
        for s, value, psi in _syndromes(_apply(c, zero, faults), quiet, d, n):
            arrays = corrector.correct(np.array([[s]]), hyp).arrays(d)
            if arrays.lossy.any():
                continue
            corrected = psi
            for k in range(n - 1):
                e = _row(arrays.axes, k)
                y, frame = int(arrays.y[0, k]), int(arrays.frame[0, k])
                R = _on(sv.weyl(d, 0, 1), [k], n, d, np.eye(d ** n, dtype=complex))
                for g, v in e.items():
                    R = R @ np.linalg.matrix_power(axes[g], v if d == 2 else -v % d)
                # c_k of section 20.4 from the arrays: y is the diagonal entry of Gamma.
                if d == 2:
                    c_k = 2 * sum(int(phase[g]) * v for g, v in e.items()) - y
                    a = (2 * quiet[k] - c_k - 2 * frame) % 4
                else:
                    c_k = sum(int(phase[g]) * v for g, v in e.items()) - y * pow(2, -1, d)
                    a = (quiet[k] - c_k - frame) % d
                corrected = _eigenspace(R, a, order) @ corrected
                rotated += bool(e)
                with_y += bool(y)
                framed += bool(frame)
            # The amplitude of |quiet> after the correction, for the outcome the detector has.
            fidelity = np.linalg.norm(corrected) ** 2
            assert abs(fidelity - 1) < 1e-9, (seed, s, value, fidelity)
    assert rotated > count // 2 and framed > count // 4 and with_y


@pytest.mark.parametrize("d,count", [(2, 60), (3, 60), (5, 40), (7, 24)])
def test_the_r2b_arrays_restore_the_noiseless_state(d, count):
    """
    Two ways to apply it. After the circuit: undo the rotations `late` of the late axes, then the shifts `c`.
    At the last detector record: a Pauli that shifts the late axes by `late_tau`, then `c` with its own shift.
    """
    n, applied, ways = 3, 0, 0
    for seed in range(count):
        c = _circuit(d, seed, late=True)
        rng = np.random.default_rng(seed + 1000)
        zero = np.eye(d ** n, 1, dtype=complex)[:, 0]
        eye = np.eye(d ** n, dtype=complex)
        quiet = _basis_state(_apply(c, zero), d, n)
        corrector, op, hyp, faults, axes = _setup(c, rng, "r2b")
        assert op.r2b_available
        cut = next(i for i, o in enumerate(c.operations) if o.name == "M") + 1
        for s, value, psi in _syndromes(_apply(c, zero, faults), quiet, d, n):
            correction = corrector.correct(np.array([[s]]), hyp)
            arrays = correction.arrays(d)
            late, tau = _row(arrays.late, 0), _row(arrays.late_tau, 0)
            # Faults before the first T gates can leave an early axis rotated, which this rule does not undo.
            if not arrays.applied[0] or correction.lossy.any():
                continue
            applied += 1
            want = tuple((quiet[k] + int(arrays.c[0, k])) % d for k in range(n - 1)) + (value,)
            target = np.zeros(d ** n, dtype=complex)
            target[np.ravel_multi_index(want, (d,) * n)] = 1
            # At the last detector record.
            place = {i: o for i, o in enumerate(c.operations) if o.name in ("T", "T_INV")}
            late_axes = [(g, i) for g, i in enumerate(place) if i > cut]
            # The X part decides the shifts of the axes, and a Z part moves the readouts.
            z_part = tuple(int(v) for v in rng.integers(0, d, n - 1))
            for x_part in itertools.product(range(d), repeat=n - 1):
                label = x_part + z_part
                P = eye
                for q in range(n - 1):
                    P = _on(sv.weyl(d, label[q], label[n - 1 + q]), [q], n, d, P)
                V = _apply(c, eye, start=cut, clifford=True)
                moved = V @ P @ V.conj().T
                shifts = {}
                for g, _ in late_axes:
                    ratio = np.vdot(axes[g], moved.conj().T @ axes[g] @ moved) / d ** n
                    shifts[g] = int(np.rint(np.angle(ratio) / (2 * np.pi / d))) % d
                if {g: v for g, v in shifts.items() if v} != tau:
                    continue
                own = []
                for k in range(n - 1):
                    Z = _on(sv.weyl(d, 0, 1), [k], n, d, eye)
                    own.append(int(np.rint(np.angle(np.vdot(Z, moved.conj().T @ Z @ moved) / d ** n)
                                           / (2 * np.pi / d))) % d)
                head = Circuit(n, d)
                head.operations.extend(c.operations[:cut])
                state = _apply(head, zero, faults)
                state = _apply(c, P @ state, faults, start=cut)
                part = state.reshape(-1, d)[:, value]
                at = np.ravel_multi_index(tuple((w + o) % d for w, o in zip(want, own)), (d,) * (n - 1))
                fidelity = abs(part[at]) ** 2 / np.linalg.norm(part) ** 2
                assert abs(fidelity - 1) < 1e-9, (seed, s, label, fidelity)
                ways += 1
                break
            else:
                raise AssertionError(f"no Pauli shifts the late axes by {tau}")
            # After the circuit. In (20.1) the rotation of Q stands to the right of a Pauli that shifts Q by T, so
            # to the left of it the rotation is that of w^(-T) Q. T is minus the shift `late_tau`.
            undone = psi
            for g, v in late.items():
                Q = axes[g]
                if d == 2:
                    assert tau[g] == 1          # Q turns into -Q
                    undone = np.cos(np.pi * v / 4) * undone + 1j * np.sin(np.pi * v / 4) * (Q @ undone)
                    continue
                half = pow(2, -1, d)
                T = -tau.get(g, 0) % d
                turned = np.zeros_like(undone)
                for x in range(d):
                    # S_Q(eta) Q^(eta T / 2) on the eigenvalue x - T.
                    power = v * half * (x * x - T * x) % d
                    turned += np.exp(-2j * np.pi * power / d) * (_eigenspace(Q, x, d) @ undone)
                undone = turned
            fidelity = abs(np.vdot(target, undone)) ** 2
            assert abs(fidelity - 1) < 1e-9, (seed, s, late, tau, fidelity)
    assert applied > count // 8 and ways == applied
