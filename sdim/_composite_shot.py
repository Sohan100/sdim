"""
One shot of a circuit at any q on a WeylTableau, with given errors and the outcomes of
sdim._prime_powers.seeded_outcomes.  It is what `composite_records` of sdim._circuit_core gives, in O(n^3)
for each random measurement and without the extension.
"""
from .program import GATE_FUNCTIONS
from ._prime_powers import seeded_outcomes
from .tableau._draws import chosen_outcomes
from .tableau.tableau_composite import WeylTableau
from .tableau.tableau_gates import _apply_pauli_powers

_NOISE = (17, 18)
_SILENT = (19, 20, 21)          # DETECTOR, LOGICAL_OBSERVABLE and TICK
_MEASURED = (14, 15, 16)        # M, M_X and RESET


def composite_shot(circuit, seed: int, errors=(), tableau=None) -> tuple:
    """
    (values, deterministic, tableau) of the shot, with the records of RESET, in the order of the circuit.

    `errors` are tuples (noise gate, x, z, x2, z2) in order, for X^x Z^z on the gate's first qudit and its second.
    """
    tableau = WeylTableau(circuit.num_qudits, circuit.dimension) if tableau is None else tableau
    values, fixed, gate, left = [], [], 0, iter(errors)
    error = next(left, None)
    with chosen_outcomes(seeded_outcomes(circuit.dimension, seed)):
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
    return values, fixed, tableau
