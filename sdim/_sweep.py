"""
Sweep values: Paulis whose power is given for each shot from outside. Internal for now.

`add_gate("SWEEP", q, index=k, pauli="X")` applies X^s to qudit q, where s in Z_q is entry k of the shot's
row of sweep values. The Pauli is X, X_INV, Z, Z_INV or Y, as for FEEDBACK, which takes s from a
measurement record. In Stim's text these are `CX sweep[k] q`, `CZ sweep[k] q` and `CY sweep[k] q`. Nothing is on
while `sdim.gatedata._SWEEP_VALUES` is False.

A Pauli moves through a Clifford circuit as an error does, so the sweep values add a linear map of
themselves to the records and change nothing else. With S the table of sweep values, one row per shot, and R
the records of the circuit without its SWEEP gates, the records are R + S @ record_map(circuit) mod q. That
holds jointly for all records of a shot, noise and random outcomes included. One backward pass
gives the map.

Detectors and observables are differences to the noiseless shot, and that shot has the same sweep values. So
`sample_detectors` and `sdim.dem` leave the gates out, as Stim does. Everything else refuses a circuit with
SWEEP gates, except `sample_measurements` below, which takes the table.
"""
from __future__ import annotations

import numpy as np

from .circuit import Circuit, _instructions_of, _open_store
from .gatedata import FEEDBACK_GATE_OF_PAULI, FEEDBACK_PAULIS, SWEEP_ID, _non_clifford_gate_error

# The largest number of sweep values that indices may ask for, that of Stim's text.
MAX_SWEEP = 1 << 24


def num_sweep_values(circuit) -> int:
    """One more than the largest index of a SWEEP gate, 0 without one."""
    store = _open_store(circuit)
    if store is not None and not store.runs_gate((SWEEP_ID,)):
        return 0
    return max((op.params["index"] for op in _instructions_of(circuit) if op.gate_id == SWEEP_ID), default=-1) + 1


def check_qudits(op, n: int) -> None:
    """Refuses a gate on a qudit outside a circuit of n qudits, as Program does. A negative index counts from the end."""
    for qudit in (op.qudit_index, op.target_index):
        if qudit is not None and not -n <= qudit < n:
            raise IndexError(f"{op.name} acts on qudit {qudit}, but the program has {n} qudits.")


def without_sweep(circuit) -> Circuit:
    """The circuit without its SWEEP gates, which are checked, since nothing sees them after this."""
    for op in circuit.operations:
        if op.gate_id == SWEEP_ID:
            check_qudits(op, circuit.num_qudits)
    out = Circuit(circuit.num_qudits, circuit.dimension)
    out.operations = [op for op in circuit.operations if op.gate_id != SWEEP_ID]
    return out


def _add(into: dict, other: dict, factor: int, d: int) -> None:
    for record, value in other.items():
        total = (into.get(record, 0) + factor * value) % d
        if total:
            into[record] = total
        else:
            into.pop(record, None)


def _scaled(row: dict, factor: int, d: int) -> dict:
    factor %= d
    return dict(row) if factor == 1 else {r: v * factor % d for r, v in row.items()} if factor else {}


def record_map(circuit, resets: bool = False, *, of_feedback: bool = False) -> tuple:
    """
    How the sweep values move the records, as the entries of a sparse matrix over Z_q. Records are numbered as in
    rec[k], M and M_X only. With `resets` they are the columns of `Program.sample_measurements`, which also
    has one for the value that each RESET found.

    With `of_feedback` the map is that of the FEEDBACK gates instead, and the SWEEP gates are left out. The first
    index is then a record: s times value[i] is what a recorded s adds directly to record[i], by the gates that
    read it. record[i] is later than the record that is read.

    Returns:
        tuple: (sweep, record, value, shape), three int64 arrays and (num_sweep_values, num_records). The value s
            of sweep index sweep[i] adds s * value[i] to record[i], mod q. Entries are sorted and none repeats.

    Raises:
        ValueError: For a gate that is not Clifford.
        IndexError: For a gate on a qudit outside the circuit.
    """
    d, n = int(circuit.dimension), circuit.num_qudits
    # What X and Z on each qudit, applied here, add to the later records.
    xs, zs = [{} for _ in range(n)], [{} for _ in range(n)]
    operations = circuit.operations
    records = sum(op.gate_id in (14, 15) for op in operations)
    column = records + (sum(op.gate_id == 16 for op in operations) if resets else 0)
    shape = (records if of_feedback else num_sweep_values(circuit), column)
    fed = {}                    # what a record adds to later records through FEEDBACK
    at = records
    out = {}
    for op in reversed(operations):
        g = op.gate_id
        check_qudits(op, n)
        if g <= 4 or 17 <= g <= 21 or g in (34, 35, 36, 37, 38, 40):
            continue            # Paulis, noise and annotations
        a = op.qudit_index % n
        if g == 5 or g == 6:    # H turns X into Z and Z into X^-1, H_INV the other way
            x, z = xs[a], zs[a]
            xs[a], zs[a] = (z, _scaled(x, -1, d)) if g == 5 else (_scaled(z, -1, d), x)
        elif g == 7 or g == 8:  # P turns X into X Z
            _add(xs[a], zs[a], 1 if g == 7 else -1, d)
        elif 9 <= g <= 13:
            b = op.target_index % n
            if g <= 10:         # CNOT copies X to the target and Z^-1 to the control
                sign = 1 if g == 9 else -1
                _add(xs[a], xs[b], sign, d)
                _add(zs[b], zs[a], -sign, d)
            elif g <= 12:       # CZ copies X on either side to Z on the other
                sign = 1 if g == 11 else -1
                _add(xs[a], zs[b], sign, d)
                _add(xs[b], zs[a], sign, d)
            else:
                xs[a], xs[b], zs[a], zs[b] = xs[b], xs[a], zs[b], zs[a]
        elif g == 14 or g == 15:
            at -= 1
            column -= 1
            row = {column: 1}
            _add(row, fed.pop(at, {}), 1, d)
            _add((xs if g == 14 else zs)[a], row, 1, d)
        elif g == 16:
            column -= resets
            xs[a], zs[a] = {column: 1} if resets else {}, {}
        elif g == 22:           # MUL by c turns X into X^c and Z into Z^(1/c)
            c = int(op.params.get("a", op.params.get("scalar"))) % d
            xs[a], zs[a] = _scaled(xs[a], c, d), _scaled(zs[a], pow(c, -1, d), d)
        elif g == 33 or g == SWEEP_ID:
            if of_feedback and g == SWEEP_ID:
                continue
            x, z = FEEDBACK_PAULIS[FEEDBACK_GATE_OF_PAULI[op.params["pauli"]]]
            # A negative record counts back from the `at` records before the gate.
            if g == 33:
                read = op.params["rec"] + (at if op.params["rec"] < 0 else 0)
                into = (out if of_feedback else fed).setdefault(read, {})
            else:
                into = out.setdefault(op.params["index"], {})
            _add(into, xs[a], x, d)
            _add(into, zs[a], z, d)
        else:
            raise _non_clifford_gate_error(op.name, "sdim._sweep")
    entries = sorted((k, r, v) for k, row in out.items() for r, v in row.items())
    sweep, record, value = np.array(entries, dtype=np.int64).reshape(-1, 3).T
    return sweep, record, value, shape


def apply_map(entries: tuple, table, d: int) -> np.ndarray:
    """The table of sweep values, one row per shot, times the map of `record_map`, mod q."""
    sweep, record, value, shape = entries
    table = np.asarray(table)
    if table.ndim != 2 or table.shape[1] != shape[0]:
        raise ValueError(f"the sweep table needs shape (shots, {shape[0]}), not {table.shape}")
    if table.dtype.kind not in "biu":
        raise ValueError(f"sweep values are integers, not {table.dtype}")
    if table.size and (table.min() < 0 or table.max() >= d):
        raise ValueError(f"sweep values must be in 0 .. {d - 1}")
    out = np.zeros((table.shape[0], shape[1]), dtype=np.int64)
    for k, r, v in zip(sweep.tolist(), record.tolist(), value.tolist()):
        # Below 2**31 each product fits in int64, and the sum is reduced after every term.
        out[:, r] = (out[:, r] + table[:, k].astype(np.int64) * v) % d
    return out


def sample_measurements(circuit, sweep, *, dtype=np.int64, bit_packed: bool = False, **options) -> np.ndarray:
    """
    `Program.sample_measurements` for a circuit with SWEEP gates, one shot per row of the table `sweep`. The
    draws are those of the circuit without the gates, so a table of zeros gives that circuit's records.
    """
    from .program import Program

    d = int(circuit.dimension)
    if bit_packed and d != 2:
        raise ValueError("bit_packed=True needs q = 2")
    moved = apply_map(record_map(circuit, options.get("_reset_columns", True)), sweep, d)
    records = Program(without_sweep(circuit)).sample_measurements(len(moved), **options)
    moved += records
    moved %= d
    if bit_packed:
        return np.packbits(moved.astype(np.uint8), axis=1, bitorder="little")
    if type(dtype) is str and dtype == "auto":
        dtype = np.uint8 if d <= 256 else np.uint16 if d <= 65536 else np.uint32
    return moved.astype(dtype, copy=False)
