"""Private reference for Pauli expectations given the outcomes of one shot.

The state engine expresses all outputs as affine functions of coins and Born
outcomes. Solve the constraints of the shot first. Only free variables that
enter a rotation or a Born measurement need a sum. In particular a Clifford
circuit needs no loop over the q possible values of a coin.
"""

from __future__ import annotations

import cmath
import math
import operator
from collections import Counter

import numpy as np

from . import _magic_state as state
from ._magic_decisions import _decision_expressions, _num_records
from ._magic_expectations import ExpectationModel, _declarations, _gadget
from ._magic_order import _dot, _reduce
from ._observable_sums import one_added_up
from .circuit import Circuit, _own_operations
from .magic import MagicCircuitError, _check_dimension

__all__: list = []


def _plan(circuit, declaration, decisions, faults):
    """Measure just this declaration, so the others cannot disturb it."""
    n, q = circuit.num_qudits, circuit.dimension
    copy = Circuit(n + 1, q)
    copy.operations.extend(_own_operations(circuit))
    for expr in decisions:
        copy.add_gate("LOGICAL_OBSERVABLE", expr=expr)
    target = f"rec[{_num_records(circuit)}]"
    if declaration.frame:
        target += " + " + declaration.frame
    _gadget(copy, n, declaration.pauli, q)
    copy.add_gate("LOGICAL_OBSERVABLE", expr=target)
    normal, _ = state.simplify(state.normal_form(copy, faults))
    return state.make_plan(normal, tries=0)


def _weight(plan, symbols, turns, shifts):
    """Log probability of the Born outcomes. The coin weight cancels in the ratio."""
    q = plan.q
    psi, weight = np.ones(()), 0.0
    for step in plan.steps:
        if isinstance(step, state.Rotate):
            digit = int(_dot(step.digit[None], symbols[:, None], q)[0, 0])
            psi = state.rotate(psi, step, (digit + shifts[step.index]) % q, turns[step.index], q)
        else:
            value = int(symbols[1 + plan.num_coins + step.outcome])
            psi = state.closed(psi, step, value, q)
            chance = float((abs(psi)**2).sum())
            if chance < state._TINY:
                return -math.inf
            weight += math.log(chance)
            psi = psi / math.sqrt(chance)
    return weight


def _column(plan, outcomes):
    """E[omega**y | outputs = outcomes] for the last output y of the plan."""
    q, normal = plan.q, plan.normal
    rows, phase = plan.outputs[:-1], plan.outputs[-1]
    if outcomes.shape[1] != len(rows):
        raise ValueError(f"expected {len(rows)} shot columns, got {outcomes.shape[1]}")
    if not len(outcomes):
        return np.empty(0, complex)
    # The first coordinate of each row is its constant. Reduce with an identity
    # on the right to apply the same row operations to every shot.
    count = len(phase) - 1
    active = np.zeros(count, bool)
    active[plan.num_coins:] = True
    for step in plan.steps:
        if isinstance(step, state.Rotate):
            active |= step.digit[1:] != 0
    # Pivot on unused coins first. This leaves the smallest number of free
    # symbols that can change the probability of the observed shot.
    order = np.argsort(active, kind="stable")
    matrix, pivots = _reduce(np.column_stack((rows[:, 1 + order], np.eye(len(rows), dtype=np.int64))), q)
    offset = normal.output_faults.sum(axis=1) % q
    rhs = _dot(matrix[:, count:], (outcomes - rows[:, 0] - offset[:-1]).T, q)
    rank = sum(p < count for p in pivots)
    if rhs[rank:].any():
        raise ValueError("impossible shot for these faults")
    fixed = order[pivots[:rank]]
    rhs = rhs[:rank]
    free = np.setdiff1d(np.arange(count), pivots[:rank])
    # A free symbol changes itself by 1 and the pivot symbols by this column.
    directions = np.zeros((count, len(free)), dtype=np.int64)
    directions[order[free], np.arange(len(free))] = 1
    directions[fixed] = -matrix[:rank, free] % q
    live = active[order[free]]
    # An unobserved uniform coin that changes only y kills its expectation.
    zero = _dot(phase[None, 1:], directions[:, ~live], q).any()
    if not plan.steps:
        if zero:
            return np.zeros(len(outcomes), complex)
        exponents = (_dot(phase[None, 1 + fixed], rhs, q)[0] + phase[0] + offset[-1]) % q
        if q == 2:
            return 1 - 2 * exponents
        return np.exp(2j * np.pi * exponents / q)
    directions = directions[:, live]
    paths = q**directions.shape[1]
    if paths * len(plan.steps) * q**(plan.width + 1) > 1 << 28:
        raise MagicCircuitError("STATE_TOO_LARGE", "too many terms in a conditional Pauli expectation")
    turns = [state.turns(row, q) for row in normal.phases]
    shifts = (normal.axis_faults.sum(axis=1) % q).tolist()

    def value(given):
        base = np.zeros(count, np.int64)
        base[fixed] = given
        top, mass, total = -math.inf, 0., 0j
        for path in range(paths):
            symbols = np.ones(count + 1, np.int64)
            symbols[1:] = base
            for direction in directions.T:
                path, digit = divmod(path, q)
                symbols[1:] = (symbols[1:] + digit * direction) % q
            logp = _weight(plan, symbols, turns, shifts)
            if logp == -math.inf:
                continue
            if zero:
                return 0j
            if logp > top:
                factor = math.exp(top - logp)
                mass, total, top = mass * factor, total * factor, logp
            weight = math.exp(logp - top)
            exponent = int((_dot(phase[None], symbols[:, None], q)[0, 0] + offset[-1]) % q)
            total += weight * (1 - 2 * exponent if q == 2 else cmath.exp(2j * math.pi * exponent / q))
            mass += weight
        if not mass:
            raise ValueError("impossible shot for these faults")
        return total / mass

    return np.array([value(row) for row in rhs.T])


def _shot_expectations(circuit, outcomes, expectations=None, *, decisions=None, faults=()):
    """Return complex values with one row per shot and one column per declaration.

    Supply raw detector, observable and decision residues in that order, before
    subtraction of any reference. Include a record in decisions to condition on
    it. Unreported records are averaged, including those in a declaration's
    frame. Declarations and decisions in the circuit precede additional ones.

    Noise is fixed for the batch. As in state.normal_form, faults are tuples
    (after instruction, qudit, X power, Z power), with -1 before the first
    instruction. Noise gates make no other draws. A shot outside the support
    raises ValueError. Born weights use the state engine's numerical cutoff.
    """
    if not isinstance(circuit, Circuit):
        raise TypeError("expected an sdim Circuit")
    circuit = one_added_up(circuit)
    q = int(circuit.dimension)
    _check_dimension(q)
    selected = []
    for fault in faults:
        after, wire, x, z = map(operator.index, fault)
        if not -1 <= after < len(circuit.operations) or not 0 <= wire < circuit.num_qudits:
            raise ValueError("fault outside the circuit")
        selected.append((after, wire, x % q, z % q))
    plain, declarations = _declarations(circuit, expectations)
    if not declarations:
        raise ValueError("supply at least one Pauli declaration")
    _, expressions = _decision_expressions(circuit, decisions)
    rows = np.asarray(outcomes)
    if rows.ndim != 2 or (rows.size and (rows.dtype.kind not in "iub" or (rows < 0).any() or (rows >= q).any())):
        raise ValueError("shot outcomes must be a matrix of integer residues")
    # No observations and no forced faults: use the exact mean where the
    # commuting-axis model applies, even when q is too large for a vector.
    if not rows.shape[1] and not selected and not expressions and not any(
            op.name in ("DETECTOR", "LOGICAL_OBSERVABLE") for op in circuit.operations):
        try:
            model = ExpectationModel(plain, declarations)
        except MagicCircuitError as error:
            if error.code not in ("NONCOMMUTING_T_GATES", "FAULT_BETWEEN_MERGED_GATES"):
                raise
        else:
            values = [model.value(i).value for i in range(len(declarations))]
            return np.tile(values, (len(rows), 1))

    # normal_form stores a pair of Paulis per wire plus records, axes,
    # outputs and faults. make_plan also forms a square commutator matrix.
    # Count the ancilla, its measurement and the target output as well.
    counts = Counter(op.name for op in circuit.operations)
    width = int(circuit.num_qudits) + 1
    fresh = 1 + counts["M"] + counts["M_X"] + counts["RESET"]
    outputs = 1 + counts["DETECTOR"] + counts["LOGICAL_OBSERVABLE"] + len(expressions)
    targets = outputs + counts["T"] + counts["T_INV"]
    pauli_rows = 2 * width + fresh + targets + len(selected)
    entries = pauli_rows * (2 * (width + fresh) + 1) + targets * len(selected)
    if 8 * max(entries, targets**2) > 1 << 30:
        raise MagicCircuitError("STATE_TOO_LARGE", "the conditional Pauli setup exceeds 1 GiB")
    unique, index = np.unique(rows.astype(np.int64, copy=False), axis=0, return_inverse=True)
    result = np.empty((len(unique), len(declarations)), dtype=complex)
    for k, declaration in enumerate(declarations):
        plan = _plan(circuit, declaration, expressions, selected)
        result[:, k] = _column(plan, unique)
    return result[index.reshape(-1)]
