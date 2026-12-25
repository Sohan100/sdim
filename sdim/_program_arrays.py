"""A Clifford circuit as flat arrays, one entry per instruction."""

from __future__ import annotations

import numpy as np

from ._backend import compile_operations, instruction_fields, is_store
from ._lazy_jit import _kernel
from .circuit import Circuit
from .gatedata import _REFUSED_GATE_IDS, _magic_gate_name, _non_clifford_gate_error
from ._signals import whole_tuple

__all__ = ["program_arrays"]


@_kernel
def _check_qudits(n, gate, qa, qb):
    """
    Counts the qudits of the gates from 0, in place.  Returns (-1, 0), or the position of the first
    bad gate and 0 (qa outside), 1 (qb outside) or 2 (the same qudit twice).
    """
    for i in range(gate.shape[0]):
        g = gate[i]
        if (g < 1 or g > 16) and g != 22:
            continue
        a = qa[i]
        if a < -n or a >= n:
            return i, 0
        if a < 0:
            qa[i] = a = a + n
        if 9 <= g <= 13:
            b = qb[i]
            if b < -n or b >= n:
                return i, 1
            if b < 0:
                qb[i] = b = b + n
            if a == b:
                return i, 2
    return -1, 0


def program_arrays(circuit: Circuit, where: str) -> tuple:
    """
    (gate ids, first qudits, second qudits, MUL scalars) of a circuit, int64.  Qudits of gates are
    checked and counted from 0; those of noise and annotations are not to be read.

    Raises:
        ValueError: For a gate that is not Clifford, a SWEEP or a numbered observable (`where` names the
            caller in the message), or a two-qudit gate on one qudit.
        IndexError: For a qudit outside the circuit.
    """
    q = int(circuit.dimension)
    n = circuit.num_qudits
    operations = compile_operations(circuit)
    fields = instruction_fields(operations)
    if fields is not None:
        gate, qa, qb, no_qa, no_qb = fields
        qa[no_qa] = -1
        qb[no_qb] = -1
    else:
        if is_store(operations):
            operations = circuit.operations
        count = len(operations)
        gate = np.fromiter((op.gate_id for op in operations), np.int64, count)
        qa = np.fromiter((-1 if op.qudit_index is None else op.qudit_index for op in operations), np.int64, count)
        qb = np.fromiter((-1 if op.target_index is None else op.target_index for op in operations), np.int64, count)
    refused = np.flatnonzero(np.isin(gate, _REFUSED_GATE_IDS))
    if len(refused):
        raise _non_clifford_gate_error(_magic_gate_name(int(gate[refused[0]])), where)
    bad, which = whole_tuple(_check_qudits(n, gate, qa, qb))
    if bad >= 0:
        if which == 2:
            raise ValueError("a two-qudit gate needs two different qudits")
        index = (qa, qb)[which][bad]
        raise IndexError(f"a gate acts on qudit {index}, but the circuit has {n} qudits")
    scalar = np.zeros(len(gate), np.int64)
    positions = np.flatnonzero(gate == 22)
    if len(positions):
        if is_store(operations):
            parameters = operations.params_at(positions.tolist())
        else:
            parameters = [operations[i].params for i in positions.tolist()]
        for i, params in zip(positions.tolist(), parameters):
            scalar[i] = int(params.get("a", params.get("scalar"))) % q
    return gate, qa, qb, scalar
