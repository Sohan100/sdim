"""The inverse of a circuit of unitary gates."""

from __future__ import annotations

import math

import numpy as np

from ._backend import compile_operations, instruction_fields, is_store
from .circuit import Circuit

__all__ = ["inverse"]

# gate: the gate that undoes it.
_INVERSE = {"I": "I", "X": "X_INV", "X_INV": "X", "Z": "Z_INV", "Z_INV": "Z", "H": "H_INV", "H_INV": "H",
            "P": "P_INV", "P_INV": "P", "CNOT": "CNOT_INV", "CNOT_INV": "CNOT", "CZ": "CZ_INV", "CZ_INV": "CZ",
            "SWAP": "SWAP", "T": "T_INV", "T_INV": "T", "CS": "CS_INV", "CS_INV": "CS"}
_TWO_QUDIT = ("CNOT", "CNOT_INV", "CZ", "CZ_INV", "SWAP", "CS", "CS_INV")


def inverse(circuit: Circuit) -> Circuit:
    """
    The circuit that undoes `circuit`: its gates in reverse order, each replaced by its inverse.

    Args:
        circuit (Circuit): Unitary gates and TICKs, at any dimension.

    Returns:
        Circuit: A new circuit on the same qudits.  TICKs keep their places between the gates.

    Raises:
        ValueError: For a measurement, a reset, noise, an annotation, or a gate whose inverse sdim has
            no name for, as `stim.Circuit.inverse` refuses the first four.
    """
    q = int(circuit.dimension)
    out = Circuit(circuit.num_qudits, q)
    operations = compile_operations(circuit)
    fields = instruction_fields(operations)
    if fields is not None:
        gate, qa, qb, _, _ = fields
    else:
        if is_store(operations):
            operations = circuit.operations
        count = len(operations)
        gate = np.fromiter((op.gate_id for op in operations), np.int64, count)
        qa = np.fromiter((0 if op.qudit_index is None else op.qudit_index for op in operations), np.int64, count)
        qb = np.fromiter((0 if op.target_index is None else op.target_index for op in operations), np.int64, count)
    if not len(gate):
        return out
    names = {g.gate_id: name for name, g in circuit.gate_data.gateMap.items()}
    gate, qa, qb = gate[::-1], qa[::-1], qb[::-1]
    # One bulk append for each run of the same gate.
    starts = [0, *(np.flatnonzero(gate[1:] != gate[:-1]) + 1).tolist(), len(gate)]
    for lo, hi in zip(starts, starts[1:]):
        name = names[int(gate[lo])]
        if name in ("TICK", "I"):
            for i in range(lo, hi):
                out.add_gate(name, *(() if name == "TICK" else (int(qa[i]),)))
        elif name == "MUL":
            for i in range(lo, hi):
                params = _params(operations, len(gate) - 1 - i)
                a = int(params.get("a", params.get("scalar")))
                if math.gcd(a, q) != 1:
                    raise ValueError(f"MUL {a} (instruction {len(gate) - 1 - i}) has no inverse mod {q}")
                out.add_gate("MUL", int(qa[i]), a=pow(a, -1, q))
        elif name in _INVERSE:
            if name in _TWO_QUDIT:
                out.add_gates(_INVERSE[name], qa[lo:hi], qb[lo:hi])
            else:
                out.add_gates(_INVERSE[name], qa[lo:hi])
        else:
            raise ValueError(f"the circuit has no inverse: instruction {len(gate) - 1 - lo} is {name}")
    return out


def _params(operations, position: int) -> dict:
    if is_store(operations):
        return operations.params_at(np.array([position]))[0]
    return operations[position].params
