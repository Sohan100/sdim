"""Translate the comparison circuit without loading the benchmark driver."""

from __future__ import annotations

from circuits import MemoryCircuit, record_expression


# The sdim gate of each IR operation. R is sdim's RESET (sdim's "R" is an alias of H).
GATE_NAMES = {"R": "RESET", "M": "M", "H": "H", "H_INV": "H_INV", "CX": "CNOT", "CX_INV": "CNOT_INV"}


def to_sdim(circuit: MemoryCircuit):
    """
    The IR circuit as an `sdim.Circuit`, one `add_gates` call per operation.

    DEP1 is N1 "d", XERR is N1 "f", PAULI1 is N1 with the class keys X*, X*Z* and Z*, and DEP2 is
    N2 with `prob`. Detectors and observables are linear record expressions.
    """
    from sdim import Circuit
    c = Circuit(circuit.num_qudits, circuit.d)
    d = circuit.d
    records = 0
    observables = 0         # LOGICAL_OBSERVABLEs so far (counted, not found by a scan per observable)
    for op in circuit.ops:
        name = op.name
        t = list(op.targets)
        if name in ("R", "M", "H", "H_INV"):
            c.add_gates(GATE_NAMES[name], t)
            if name == "M":
                records += len(t)
        elif name in ("CX", "CX_INV"):
            c.add_gates(GATE_NAMES[name], t[0::2], t[1::2])
        elif name == "DEP1":
            c.add_gates("N1", t, noise_channel="d", prob=op.args[0])
        elif name == "XERR":
            c.add_gates("N1", t, noise_channel="f", prob=op.args[0])
        elif name == "PAULI1":
            px, py, pz = op.args
            probs = {k: v for k, v in (("X*", px), ("X*Z*", py), ("Z*", pz)) if v}
            c.add_gates("N1", t, pauli_probs=probs)
        elif name == "DEP2":
            c.add_gates("N2", t[0::2], t[1::2], prob=op.args[0])
        elif name == "TICK":
            c.add_gate("TICK")
        elif name == "DETECTOR":
            c.add_gate("DETECTOR", expr=record_expression(op.terms, records, d))
        elif name == "OBSERVABLE":
            if op.index != observables:
                from harness import NotSupported
                raise NotSupported("sdim numbers observables in order of appearance")
            c.add_gate("LOGICAL_OBSERVABLE", expr=record_expression(op.terms, records, d))
            observables += 1
        else:
            raise ValueError(f"unknown operation {name}")
    return c


def _without_fresh_resets(ir: MemoryCircuit) -> MemoryCircuit:
    """The circuit without the R ops that come before any other use of their qudit (they act on |0>)."""
    import dataclasses
    used, ops = set(), []
    for op in ir.ops:
        if op.name == "R" and not used & set(op.targets):
            used.update(op.targets)
            continue
        used.update(op.targets)
        ops.append(op)
    return dataclasses.replace(ir, ops=ops)
