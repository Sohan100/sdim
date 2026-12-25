"""
The time reverse of a circuit, keeping its detectors, observables and chosen flows, like
`stim.Circuit.time_reversed_for_flows`.

Gates are inverted and their order reversed, so a Pauli that travelled forwards travels back.  A
reset becomes a measurement.  A measurement becomes a reset where something is sensitive to the
qudit before it and nothing is after it, and stays a measurement otherwise.  It becomes a reset too
where a detector names its record more than once and the coefficients cancel, as in Stim.  Which
records each detector and flow then needs follows from how its Pauli changes at the collapse.  Signs are not
tracked.
"""

from __future__ import annotations

import copy

from . import _backend, _circuit_core
from . import circuit as _circuit
from ._flows import Flow, _require_prime
from ._observable_sums import carry_from_store, one_added_up
from ._pauli import Pauli
from ._program_arrays import program_arrays
from ._regions import _record_terms
from .circuit import Circuit
from .dem import _LINEAR_PART, _LINEAR_SOURCE

__all__ = ["time_reversed_for_flows"]

_INVERSE_NAME = {0: "I", 1: "X_INV", 2: "X", 3: "Z_INV", 4: "Z", 5: "H_INV", 6: "H", 7: "P_INV", 8: "P",
                 9: "CNOT_INV", 10: "CNOT", 11: "CZ_INV", 12: "CZ", 13: "SWAP"}


def _backwards(state: list, gate: int, a: int, b: int, scalar: int, q: int) -> None:
    """Carries every target's Pauli from after a gate to before it: state[k] is {target: (x, z)}."""
    here = state[a]
    if gate in (5, 6):
        sign = 1 if gate == 5 else -1
        for target, (x, z) in here.items():
            here[target] = (sign * z % q, -sign * x % q)
    elif gate in (7, 8):
        sign = -1 if gate == 7 else 1
        for target, (x, z) in here.items():
            here[target] = (x, (z + sign * x) % q)
    elif gate == 22:
        inverse = pow(scalar, -1, q)
        for target, (x, z) in here.items():
            here[target] = (x * inverse % q, z * scalar % q)
    elif gate == 13:
        state[a], state[b] = state[b], state[a]
    elif gate in (9, 10):
        sign = -1 if gate == 9 else 1
        there = state[b]
        # x of the target takes the control's x, z of the control the target's z.
        for target, (x, _) in list(here.items()):
            _add(there, target, sign * x, 0, q)
        for target, (_, z) in list(there.items()):
            _add(here, target, 0, -sign * z, q)
    elif gate in (11, 12):
        sign = -1 if gate == 11 else 1
        there = state[b]
        from_here = [(target, x) for target, (x, _) in here.items() if x]
        from_there = [(target, x) for target, (x, _) in there.items() if x]
        for target, x in from_there:
            _add(here, target, 0, sign * x, q)
        for target, x in from_here:
            _add(there, target, 0, sign * x, q)


def _add(entries: dict, target: int, x: int, z: int, q: int) -> None:
    old = entries.get(target, (0, 0))
    new = ((old[0] + x) % q, (old[1] + z) % q)
    if new == (0, 0):
        entries.pop(target, None)
    else:
        entries[target] = new


def _named_records(gate, operations, q: int) -> set:
    """
    The records with a coefficient other than 0 in a term of a detector or observable, also where the terms of a record
    cancel. Texts that aren't a plain sum of records are left out.
    """
    named, measured = set(), 0
    for g, op in zip(gate.tolist(), operations):
        if g in (14, 15):
            measured += 1
        elif g in (19, 20):
            text = op.params.get("expr")
            if isinstance(text, str) and _LINEAR_SOURCE.fullmatch(text):
                for _, left, sign, record, right in _LINEAR_PART.findall(text):
                    if int(left or 1) * int(right or 1) % q:
                        k = int(sign + record)
                        named.add(measured + k if k < 0 else k)
    return named


def _read(circuit: Circuit):
    """(object, store) of a circuit that have the same operations, or None. The store has the parameters."""
    n, q = circuit.num_qudits, circuit.dimension
    for _ in range(4):
        store = _circuit.operations_of(circuit)
        if type(store) is not _circuit._OperationStore:
            found = _circuit_core._calls_of(store)
            made = _circuit._OperationStore([((None,), *call[1:]) if not call[3] else call for call, _ in found])
            made._packed()
            made._number({row: number for row, (_, number) in enumerate(found) if number})
            made = made.folded_store()
            found = _circuit_core.core_of_store(made, n, q)
            return found and (found[0], made)
        if store.closed:
            continue
        if store.unread is not None:
            store._read_in()
        found = _circuit_core.held_core(circuit)
        seen = store.version, len(store.rows)
        if found is None or store.kept_core is None or store.kept_core[:2] != seen or store.kept_core[2] is not found:
            if found is None:
                return None
            continue
        view = store.folded_store()
        if (store.version, len(store.rows)) == seen:
            return found[0], view
    return None


def _time_reversed(circuit: Circuit, flows: list, keep_measurements: bool):
    """time_reversed_for_flows in C++ (native/time-reverse.md), or None where Python has to answer, errors included."""
    if _backend._native() is None or type(circuit.num_qudits) is not int or type(circuit.dimension) is not int:
        return None
    found = _read(circuit)
    if found is None:
        return None
    core, store = found
    q = circuit.dimension
    out = Circuit(circuit.num_qudits, q)
    records = core.time_reverse(store, out.__dict__["operations"], out.gate_data, flows, keep_measurements, _copied)
    if records is None:
        # The object of a Stim text has one row for an MR, where the store has an M and a RESET for each qudit.
        made = _circuit_core.core_of_store(store, circuit.num_qudits, q)
        if made is None or made[0].rows() == core.rows():
            return None
        out = Circuit(circuit.num_qudits, q)
        records = made[0].time_reverse(store, out.__dict__["operations"], out.gate_data, flows, keep_measurements, _copied)
        if records is None:
            return None
    carry_from_store(store, circuit, out)
    return out, [Flow(dimension=q, input=Pauli(flow.output.factors, q), output=Pauli(flow.input.factors, q), records=needed)
                 for flow, needed in zip(flows, records)]


def _copied(value):
    return _circuit_core._copied(value, {})


def time_reversed_for_flows(circuit: Circuit, flows=(), *, dont_turn_measurements_into_resets: bool = False) -> tuple:
    """
    Reverses a circuit in time.

    Args:
        circuit (Circuit): A Clifford circuit of prime dimension with M, M_X, RESET, noise,
            detectors and observables.
        flows: Flows of the circuit (`Flow` or text) to carry over.
        dont_turn_measurements_into_resets (bool): Keep every measurement a measurement.

    Returns:
        tuple: (reversed circuit, list of flows).  Flow k goes from the output of `flows[k]` to its
            input, with the records it needs; its sign is not computed.  Detectors and observables
            keep their order and stand at the end.

    Raises:
        ValueError: If a flow, detector or observable does not hold, if a detector or observable
            relies on the circuit starting in |0> (add a RESET), or for an instruction with no reverse.
    """
    q = int(circuit.dimension)
    _require_prime(q)
    circuit = one_added_up(circuit, places=False)
    flows = list(flows)
    try:
        read = [f if isinstance(f, Flow) else Flow(f, q) for f in flows]
    except (TypeError, ValueError):
        found = None        # an error of the circuit comes before one of a flow
    else:
        found = _time_reversed(circuit, read, bool(dont_turn_measurements_into_resets))
    return _reversed_in_python(circuit, flows, dont_turn_measurements_into_resets) if found is None else found


def _reversed_in_python(circuit: Circuit, flows: list, dont_turn_measurements_into_resets: bool) -> tuple:
    """time_reversed_for_flows for any circuit."""
    q = int(circuit.dimension)
    gate, qa, qb, scalar = program_arrays(circuit, "time_reversed_for_flows")
    terms, num_detectors, num_observables = _record_terms(circuit)
    flows = [f if isinstance(f, Flow) else Flow(f, q) for f in flows]
    num_records = int(((gate == 14) | (gate == 15)).sum())
    first_flow = num_detectors + num_observables
    state: list = [{} for _ in range(circuit.num_qudits)]

    def name_of(target):
        if target < num_detectors:
            return f"detector {target}"
        if target < first_flow:
            return f"observable {target - num_detectors}"
        return f"flow {target - first_flow}"

    for k, flow in enumerate(flows):
        for record, value in flow.records.items():
            if not -num_records <= record < num_records:
                raise ValueError(f"no record {record}: the circuit has {num_records}")
            terms.setdefault(record % num_records, []).append((first_flow + k, value))
        for a, (x, z) in flow.output.factors.items():
            if not 0 <= a < circuit.num_qudits:
                raise ValueError(f"flow {k} names qudit {a}, but the circuit has {circuit.num_qudits} qudits")
            _add(state[a], first_flow + k, x, z, q)

    operations = circuit.operations
    named = _named_records(gate, operations, q)
    out = Circuit(circuit.num_qudits, q)
    new_terms: list = [{} for _ in range(first_flow + len(flows))]
    made = 0                        # records of the reversed circuit so far
    record = num_records
    annotations: list = []

    run: list = [None, [], []]      # one gate and its qudits, waiting to be added in one call

    def flush():
        name, first, second = run
        if name is not None:
            out.add_gates(name, first, second) if second else out.add_gates(name, first)
        run[:] = None, [], []

    def emit(name, a, b=None):
        if run[0] != name:
            flush()
            run[0] = name
        run[1].append(a)
        if b is not None:
            run[2].append(b)

    def read(target, value):
        entry = new_terms[target]
        entry[made] = (entry.get(made, 0) + value) % q

    for position in range(len(gate) - 1, -1, -1):
        g, a, b = int(gate[position]), int(qa[position]), int(qb[position])
        op = operations[position]
        if g in (19, 20):
            annotations.append(op)
        elif g == 21:
            flush()
            out.add_gate("TICK")
        elif g in (17, 18):
            flush()
            out.operations.append(op)
        elif g in (14, 15):
            record -= 1
            basis = 0 if g == 14 else 1         # the power that commutes with the measurement
            here = state[a]
            for target, pauli in here.items():
                if pauli[basis]:
                    raise ValueError(f"{name_of(target)} does not hold: it anticommutes with "
                                     f"instruction {position}")
            used = [(target, value) for target, value in terms.get(record, ()) if value % q]
            reset = (used or record in named) and not here and not dont_turn_measurements_into_resets
            for target, value in used:
                _add(here, target, 0, value, q) if g == 14 else _add(here, target, -value, 0, q)
            if reset:
                emit("RESET", a)
                if g == 15:
                    emit("H", a)
            else:
                for target, value in used:
                    read(target, -value % q)
                emit("M" if g == 14 else "M_X", a)
                made += 1
        elif g == 16:
            here = state[a]
            for target, (x, z) in here.items():
                if x:
                    raise ValueError(f"{name_of(target)} does not hold: it anticommutes with "
                                     f"instruction {position}")
                read(target, z)
            here.clear()
            emit("M", a)
            made += 1
        elif g in _INVERSE_NAME:
            _backwards(state, g, a, b, 0, q)
            emit(_INVERSE_NAME[g], a, b if g >= 9 else None)
        elif g == 22:
            c = int(scalar[position])
            _backwards(state, g, a, b, c, q)
            flush()
            out.add_gate("MUL", a, a=pow(c, -1, q))
        else:
            raise ValueError(f"instruction {position} ({op.name}) has no time reverse")

    flush()
    starts: list = [{} for _ in range(first_flow + len(flows))]
    for a, here in enumerate(state):
        for target, pauli in here.items():
            starts[target][a] = pauli
    for target in range(first_flow):
        if starts[target]:
            raise ValueError(f"{name_of(target)} reaches the start of the circuit on the qudits "
                             f"{sorted(starts[target])}: it relies on them being |0>, so add a RESET for them")
    for k, flow in enumerate(flows):
        if starts[first_flow + k] != flow.input.factors:
            raise ValueError(f"flow {k} does not hold: {flow}")

    def expression(entry):
        parts = [f"rec[{r - made}]" if v == 1 else f"{v}*rec[{r - made}]" for r, v in sorted(entry.items()) if v]
        return " + ".join(parts) or "0"

    # Detectors are targets 0 onwards, observables follow them.
    target = [0, num_detectors]
    for op in reversed(annotations):        # collected backwards
        is_observable = op.gate_id == 20
        new = copy.copy(op)
        new.params = dict(op.params, expr=expression(new_terms[target[is_observable]]))
        target[is_observable] += 1
        out.operations.append(new)

    reversed_flows = [Flow(dimension=q, input=Pauli(flow.output.factors, q), output=Pauli(flow.input.factors, q),
                           records={r: v for r, v in new_terms[first_flow + k].items() if v})
                      for k, flow in enumerate(flows)]
    return out, reversed_flows
