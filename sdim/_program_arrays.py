"""A Clifford circuit as flat arrays, one entry per instruction."""

from __future__ import annotations

import numpy as np

from ._backend import compile_operations, instruction_fields, is_store
from .circuit import Circuit
from .gatedata import _MAGIC_ONLY_GATE_IDS, _magic_gate_name, _non_clifford_gate_error

__all__ = ["program_arrays"]


def program_arrays(circuit: Circuit, where: str) -> tuple:
    """
    (gate ids, first qudits, second qudits, MUL scalars) of a circuit, int64.  Qudits of gates are
    checked and counted from 0; those of noise and annotations are not to be read.

    Raises:
        ValueError: For a gate that is not Clifford (`where` names the caller in the message), or a
            two-qudit gate on one qudit.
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
    refused = np.flatnonzero(np.isin(gate, _MAGIC_ONLY_GATE_IDS))
    if len(refused):
        raise _non_clifford_gate_error(_magic_gate_name(int(gate[refused[0]])), where)
    used = (gate >= 5) & (gate <= 16) | (gate == 22)
    two = (gate >= 9) & (gate <= 13)
    for index, mask in ((qa, used), (qb, two)):
        bad = np.flatnonzero(mask & ((index < -n) | (index >= n)))
        if len(bad):
            raise IndexError(f"a gate acts on qudit {index[bad[0]]}, but the circuit has {n} qudits")
        index[mask] %= n
    if np.any(two & (qa == qb)):
        raise ValueError("a two-qudit gate needs two different qudits")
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
