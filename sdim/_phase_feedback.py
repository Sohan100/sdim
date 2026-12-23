"""
Paulis controlled by measurement records (FEEDBACK, written CNOT rec[-1] q) on the phase space
engine.

FEEDBACK applies the Weyl operator of m (x, z) to a qudit, with m an earlier M or M_X record, so
it moves the point of a shot by m (x, z) (sdim/tableau/PHASE_SPACE.md, section 4).  The kernels of
sdim._phase_space have that step.  The checks and the IR builder of sdim.program refuse the gate, so
they get the circuits with a TICK in the place of each FEEDBACK, and `add_rows` then writes the
gate into the TICK's IR row.  The X and Z blocks of the tableau and which measurements are random
don't depend on a Pauli, so the tableau shot that reads `measurement_results` and
`stabilizer_tableau` runs those circuits too.
"""

from __future__ import annotations

from ._backend import compile_operations
from ._magic_feedback import FEEDBACK_GATE_ID, read
from .circuit import Circuit, CircuitInstruction
from .gatedata import FEEDBACK_PAULI_NAMES, FEEDBACK_PAULIS

_TICK = 21
_RECORDS = (14, 15, 16)         # M, M_X, RESET: the records of the engine
_UNITS = {FEEDBACK_PAULI_NAMES[gate]: units for gate, units in FEEDBACK_PAULIS.items()}


def has_feedback(circuits: list) -> bool:
    """Whether any of the circuits holds a FEEDBACK gate."""
    return any(instr.gate_id == FEEDBACK_GATE_ID
               for circuit in circuits for instr in compile_operations(circuit))


def without_feedback(circuits: list, num_qudits: int) -> tuple:
    """
    The circuits with a TICK in the place of each FEEDBACK, and what those gates do.

    Args:
        circuits (list): The circuits of a program.  One without FEEDBACK is returned as it is.
        num_qudits (int): The program's number of qudits.

    Returns:
        tuple: The circuits, and per FEEDBACK (its IR row, qudit, record, x + 3 z).  The record
            counts RESET as well as M and M_X, as sdim._phase_space.compile_ir takes it, and x and z
            are the units in -1, 0 and 1 of the Pauli that one unit of the record applies.

    Raises:
        ValueError: If a FEEDBACK names no earlier M or M_X record or another Pauli.
        IndexError: If it acts on a qudit outside the program.
    """
    stripped, rows = [], []
    row = records = 0
    measured = []               # the engine's record of each M and M_X
    for circuit in circuits:
        operations = list(compile_operations(circuit))
        found = False
        for i, instr in enumerate(operations):
            gate_id = instr.gate_id
            if gate_id == FEEDBACK_GATE_ID:
                # The checks and messages of sdim.magic.
                ops = read(instr, len(measured), num_qudits, circuit.dimension)
                x, z = _UNITS[instr.params["pauli"]]
                rows.append((row, ops[0][2], measured[ops[0][1]], x + 3 * z))
                operations[i] = CircuitInstruction(circuit.gate_data, "TICK")
                found = True
            elif gate_id in _RECORDS:
                if gate_id != 16:
                    measured.append(records)
                records += 1
            if gate_id != 0:    # the identity has no IR row
                row += 1
        if found:
            copied = Circuit(circuit.num_qudits, circuit.dimension)
            copied.gate_data = circuit.gate_data
            copied.operations = operations
            circuit = copied
        stripped.append(circuit)
    return stripped, rows


def add_rows(ir_array, rows: list):
    """The IR of the circuits of `without_feedback` with their FEEDBACK gates."""
    ir_array = ir_array.copy()
    for row, qudit, record, scalar in rows:
        if ir_array["gate_id"][row] != _TICK:
            raise AssertionError(f"IR row {row} does not hold the place of a FEEDBACK")
        ir_array[row] = (FEEDBACK_GATE_ID, qudit, record, scalar)
    return ir_array


class SettleView:
    """
    What Program._settle_reference reads of a PointCache, for circuits with FEEDBACK: the tableau
    shot runs on copies without the gate.
    """

    def __init__(self, cache):
        self.cache = cache
        self.size = cache.size
        self.initial = cache.initial
        self.record_qudit = cache.record_qudit

    def same_circuits(self, circuits) -> bool:
        return False

    def frozen_circuits(self) -> list:
        return without_feedback(self.cache.frozen_circuits(), self.size[0])[0]
