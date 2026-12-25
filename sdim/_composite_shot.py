"""
One shot of a circuit at any q on a WeylTableau, with given errors and the outcomes of
sdim._prime_powers.seeded_outcomes.  It is what `composite_records` of sdim._circuit_core gives, in O(n^3)
for each random measurement and without the extension.
"""
import copy

import numpy as np

from .program import GATE_FUNCTIONS
from ._prime_powers import seeded_outcomes
from .circuit import Circuit
from .gatedata import IDENTITY_ERROR_IDS, SKIPPED_ANNOTATION_IDS
from .tableau._draws import with_chosen_outcomes
from .tableau.tableau_composite import WeylTableau
from .tableau.tableau_gates import _apply_pauli_powers

_NOISE = (17, 18)
_SILENT = (19, 20, 21, *SKIPPED_ANNOTATION_IDS, *IDENTITY_ERROR_IDS)       # 19 to 21 are DETECTOR, LOGICAL_OBSERVABLE and TICK
_MEASURED = (14, 15, 16)        # M, M_X and RESET


def composite_shot(circuit, seed: int, errors=(), tableau=None) -> tuple:
    """
    (values, deterministic, tableau) of the shot, with the records of RESET, in the order of the circuit.

    `errors` are tuples (noise gate, x, z, x2, z2) in order, for X^x Z^z on the gate's first qudit and its second.
    """
    tableau = WeylTableau(circuit.num_qudits, circuit.dimension) if tableau is None else tableau
    values, fixed = [], []

    def work():
        gate, left = 0, iter(errors)
        error = next(left, None)
        for op in circuit.operations:
            if op.gate_id in _NOISE:
                if error is not None and error[0] == gate:
                    _, x, z, x2, z2 = error
                    _apply_pauli_powers(tableau, op.qudit_index, x, z)
                    if op.gate_id == 18:
                        _apply_pauli_powers(tableau, op.target_index, x2, z2)
                    error = next(left, None)
                gate += 1
            elif op.gate_id in _MEASURED:
                result = GATE_FUNCTIONS[op.gate_id](tableau, op.qudit_index, op.target_index)
                m = int(result.measurement_value)
                values.append(m)
                fixed.append(bool(result.deterministic))
                if op.gate_id == 16:
                    _apply_pauli_powers(tableau, op.qudit_index, -m, 0)
            elif op.gate_id not in _SILENT:
                GATE_FUNCTIONS[op.gate_id](tableau, op.qudit_index, op.target_index, *([op.params] if op.params else []))
        if error is not None:
            raise ValueError("an error has no gate")

    with_chosen_outcomes(seeded_outcomes(circuit.dimension, seed), work)
    return values, fixed, tableau


def joined(circuits: list, n: int, q: int) -> Circuit:
    """The operations of the circuits in one circuit, without the ones that do nothing in a shot, and with indices from 0 on."""
    out = Circuit(n, q)
    out.operations = operations = [op for circuit in circuits for op in circuit.operations if op.gate_id not in _SILENT]
    for i, op in enumerate(operations):
        a, b = op.qudit_index, op.target_index
        if a is not None and -n <= a < 0 or b is not None and -n <= b < 0:
            operations[i] = op = copy.copy(op)
            op.qudit_index, op.target_index = [k + n if k is not None and -n <= k < 0 else k for k in (a, b)]
    return out


def errors_of(circuits: list, n: int, q: int):
    """
    None for circuits that sdim._frame_forward refuses, else a function of the key of a shot. It gives the error (x, z, x2, z2)
    or None for each noise gate of the circuits in order. They are the errors of shot 0 of the forward frame sampler, as the
    shot of sdim._native has them, from its numba twin in O(noise gates).
    """
    from . import _frame_forward as frame

    left = joined(circuits, n, q)
    operations = left.operations
    if all(op.gate_id not in _NOISE for op in operations):
        return lambda seed: ()
    kinds = frame._Kinds(q)
    try:
        arrays = frame._read_operations([left], n, q, kinds, False, False)
    except frame._Unusual:
        return None
    counts = np.bincount(arrays[2][4::5], minlength=len(kinds.kinds)).tolist()
    plan = frame.ForwardPlan(n, q, None, arrays, kinds, counts)
    # An event has the number of gates before it and its qudits. Errors at the same place commute, so any noise gate there can
    # take them, but one on two qudits before one on a single qudit.
    gates, place, at = [], 0, {}
    for op in operations:
        if op.gate_id in _NOISE:
            key = place, op.qudit_index, op.target_index if op.gate_id == 18 else 0
            if op.gate_id == 18 or key not in at:
                at[key] = len(gates)
            gates.append(None)
        elif op.gate_id:
            place += 1

    def drawn(seed: int) -> list:
        out = list(gates)
        for *key, _, x, z, x2, z2 in _events(plan, seed).tolist():
            k = at[tuple(key)]
            out[k] = tuple([(a + b) % q for a, b in zip(out[k] or (0, 0, 0, 0), (x, z, x2, z2))])
        return out
    return drawn


def _events(plan, seed: int) -> np.ndarray:
    """The events of shot 0 as rows (place, a, b, shot, x, z, x2, z2)."""
    from ._frame_forward import _counts
    from ._frame_forward_kernel import _draw_events, _first_words
    from ._tasks import _stream_key

    start, gamma = map(np.uint64, _stream_key(seed))
    own, blocks = plan.kernel_arrays(), len(plan.blocks)
    words = np.empty((1, blocks), dtype=np.uint64)
    _first_words(start, gamma, 0, plan.pairs, words)
    counts = np.full((1, blocks), plan.shots, dtype=np.int64)
    for b, (block, mean) in enumerate(zip(plan.blocks, plan.means)):
        if not block[5]:
            table = _counts(mean)
            counts[0, b] = table.first + np.searchsorted(table.thresholds, words[0, b], side="right")
    found = np.empty((int(counts.sum()), 8), dtype=np.int64)
    return found[:_draw_events(start, gamma, 0, plan.pairs, 0, 1, plan.q, plan.shots, plan.per_word, counts, own.blocks, own.kinds,
                               own.keep, plan.cells, plan.choices, own.sites, found)]
