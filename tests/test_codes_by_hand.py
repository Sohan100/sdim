"""
The detectors of sdim._codes at d = 3, against values that do not come from its code: the stabilizers
typed out below, and a Pauli frame written here.

A fault is a Pauli X^a Z^b on one qudit, inserted as an N1 gate that applies it with probability 1.
"""
import re

import numpy as np
import pytest

from sdim import Circuit, Program
from sdim._codes import generated

BIG = 2147483629
ROUNDS = 3


def _surface(x_checks, z_checks, logical_x, logical_z):
    return {"x": x_checks, "z": z_checks, "x_memory": logical_x, "z_memory": logical_z}


# Each check is {data qubit: exponent}, keyed by the coordinates of its measure qubit.
ROTATED = _surface(
    x_checks={(2, 0): {(1, 1): -1, (3, 1): -1},
              (4, 2): {(3, 1): 1, (5, 1): 1, (3, 3): 1, (5, 3): 1},
              (2, 4): {(1, 3): -1, (3, 3): -1, (1, 5): -1, (3, 5): -1},
              (4, 6): {(3, 5): 1, (5, 5): 1}},
    z_checks={(2, 2): {(1, 1): -1, (3, 1): 1, (1, 3): 1, (3, 3): -1},
              (6, 2): {(5, 1): -1, (5, 3): 1},
              (0, 4): {(1, 3): -1, (1, 5): 1},
              (4, 4): {(3, 3): 1, (5, 3): -1, (3, 5): -1, (5, 5): 1}},
    logical_x={(1, 1): 1, (1, 3): 1, (1, 5): 1},
    logical_z={(1, 1): 1, (3, 1): -1, (5, 1): 1})

UNROTATED = _surface(
    x_checks={(1, 0): {(0, 0): 1, (2, 0): 1, (1, 1): 1},
              (3, 0): {(2, 0): -1, (4, 0): -1, (3, 1): -1},
              (1, 2): {(0, 2): -1, (2, 2): -1, (1, 1): -1, (1, 3): -1},
              (3, 2): {(2, 2): 1, (4, 2): 1, (3, 1): 1, (3, 3): 1},
              (1, 4): {(0, 4): 1, (2, 4): 1, (1, 3): 1},
              (3, 4): {(2, 4): -1, (4, 4): -1, (3, 3): -1}},
    z_checks={(0, 1): {(0, 0): 1, (0, 2): 1, (1, 1): -1},
              (2, 1): {(2, 0): -1, (2, 2): -1, (1, 1): 1, (3, 1): 1},
              (4, 1): {(4, 0): 1, (4, 2): 1, (3, 1): -1},
              (0, 3): {(0, 2): -1, (0, 4): -1, (1, 3): 1},
              (2, 3): {(2, 2): 1, (2, 4): 1, (1, 3): -1, (3, 3): -1},
              (4, 3): {(4, 2): -1, (4, 4): -1, (3, 3): 1}},
    logical_x={(0, 0): 1, (0, 2): -1, (0, 4): 1},
    logical_z={(0, 0): 1, (2, 0): -1, (4, 0): 1})

# The colour code's faces by (2 x, y) of their measure qubit, and the sublattice of each data qubit.
FACES = {(4, 0): [(6, 0), (5, 1), (2, 0), (3, 1)],
         (1, 1): [(3, 1), (2, 0), (2, 2), (0, 0)],
         (4, 2): [(5, 1), (3, 1), (2, 2), (3, 3)]}
SUBLATTICE = {(0, 0): "A", (2, 0): "B", (6, 0): "A", (3, 1): "A", (5, 1): "B", (2, 2): "B", (3, 3): "A"}

TASKS = ["repetition_code:memory", "surface_code:rotated_memory_z", "surface_code:rotated_memory_x",
         "surface_code:unrotated_memory_z", "surface_code:unrotated_memory_x", "color_code:memory_xyz"]


def _stabilizers(task):
    return UNROTATED if "unrotated" in task else ROTATED


def _commutation(x_check, z_check):
    return sum(e * z_check.get(v, 0) for v, e in x_check.items())


@pytest.mark.parametrize("code", [ROTATED, UNROTATED])
def test_typed_stabilizers_commute(code):
    """As integers, so at every q."""
    for x_check in code["x"].values():
        assert _commutation(x_check, code["z_memory"]) == 0
        for z_check in code["z"].values():
            assert _commutation(x_check, z_check) == 0
    for z_check in code["z"].values():
        assert _commutation(code["x_memory"], z_check) == 0
    assert _commutation(code["x_memory"], code["z_memory"]) % 2 == 1


def _build(task, q):
    return generated(task, distance=3, rounds=ROUNDS, dimension=q, return_info=True)


def _round_starts(operations):
    """Where each round starts, and where the final measurement's part starts."""
    starts = [next(i for i, op in enumerate(operations) if op.name == "TICK")]
    measured = False
    for i, op in enumerate(operations):
        if op.name == "RESET" and measured and operations[i + 1].name != "RESET":
            starts.append(i + 1)
        measured = op.name == "M" or (measured and op.name == "RESET")
    assert len(starts) == ROUNDS + 1
    return starts


def _run(circuit, operations, at, qudit, a, b):
    """Detector and observable values with X^a Z^b on `qudit` before operation `at`."""
    out = Circuit(circuit.num_qudits, circuit.dimension)
    for i, op in enumerate(operations + [None]):
        if i == at and (a or b):
            out.add_gate("N1", qudit, pauli_probs={(a, b): 1.0})
        if op is not None:
            out.add_gate(op.name, op.qudit_index, op.target_index, **(op.params or {}))
    detectors, observables = Program(out).sample_detectors(1)
    return [int(v) for v in np.ravel(detectors)], [int(v) for v in np.ravel(observables)]


def _gate(sublattice, x, z, times, q):
    for _ in range(times):
        if sublattice == "A":
            x, z = (z - x) % q, -x % q
        else:
            x, z = (-z - x) % q, x
    return x, z


def _expected(task, info, q, start, data, a, b):
    """Values for X^a Z^b on the data qubit at coordinates `data` before round `start` (0 .. ROUNDS)."""
    detectors = []
    if task.startswith("repetition"):
        def change(position):
            left, right = position - 1, position + 1
            return ((data == left) - (data == right)) * a

        for position, t in info.detector_coords:
            detectors.append(change(int(position)) if int(t) == start else 0)
        observable = a if data == 4 else 0
    elif task.startswith("color"):
        sublattice = "A" if q == 2 else SUBLATTICE[data]

        def measured(face, k):
            """The change of the record of `face` in round k: round k applies the gate, then measures Z."""
            if k < start or data not in FACES[face]:
                return 0
            return _gate(sublattice, a, b, (k - start + 1) % 3, q)[0]

        # The data is read after -ROUNDS % 3 more applications than the rounds had.
        final = _gate(sublattice, a, b, (ROUNDS - start + -ROUNDS % 3) % 3, q)[0]
        for x, y, t in info.detector_coords:
            face, t = (int(2 * x), int(y)), int(t)
            if t < ROUNDS - 1:
                value = sum(measured(face, k) for k in range(max(t - 1, 0), t + 2))
            else:
                assert ROUNDS % 3 == 0
                value = (final if data in FACES[face] else 0) - measured(face, ROUNDS - 1)
            detectors.append(value)
        observable = final if data[1] == 0 else 0
    else:
        code = _stabilizers(task)
        for x, y, t in info.detector_coords:
            check, t = (int(x), int(y)), int(t)
            if t != start:
                detectors.append(0)
            elif check in code["z"]:
                detectors.append(code["z"][check].get(data, 0) * a)
            else:
                detectors.append(-code["x"][check].get(data, 0) * b)
        logical = code["x_memory" if task.endswith("_x") else "z_memory"]
        observable = logical.get(data, 0) * (b if task.endswith("_x") else a)
    return [v % q for v in detectors], [observable % q]


def _data_qubits(task, info):
    """{qubit index: coordinates} of the data qubits."""
    coords = info.qubit_coords
    if task.startswith("repetition"):
        return {i: i for i in (0, 2, 4)}  # Stim gives no qubit coordinates here
    if task.startswith("color"):
        return {i: (int(2 * c[0]), int(c[1])) for i, c in coords.items()
                if (int(2 * c[0]), int(c[1])) in SUBLATTICE}
    code = _stabilizers(task)
    data = {v for check in code["z"].values() for v in check}
    return {i: (int(c[0]), int(c[1])) for i, c in coords.items() if (int(c[0]), int(c[1])) in data}


def _powers(q):
    return range(1, q) if q < 11 else (1, 2, (q - 1) // 2, q - 1)


@pytest.mark.parametrize("q", [3, 5, 7, BIG])
@pytest.mark.parametrize("task", TASKS)
def test_a_data_error_between_rounds_gives_the_stabilizers_syndrome(task, q):
    circuit, info = _build(task, q)
    operations = list(circuit.operations)
    starts = _round_starts(operations)
    data = _data_qubits(task, info)
    assert len(data) == {"r": 3, "c": 7}.get(task[0], 13 if "unrotated" in task else 9)
    assert _run(circuit, operations, len(operations), 0, 0, 0) == \
        ([0] * len(info.detector_coords), [0])
    for start, at in enumerate(starts):
        for qudit, where in data.items():
            for k in _powers(q):
                for a, b in ((k, 0), (0, k), (k, k)):
                    assert _run(circuit, operations, at, qudit, a, b) == \
                        _expected(task, info, q, start, where, a, b), (start, where, a, b)


# ------------------------------------------------------------------ a fault at every place

def _frame(circuit, operations, q):
    """
    For X or Z on each qudit before each operation, the changes of the measurement records, by a
    Pauli frame of its own.  Returns {(at, qudit, "x" or "z"): {record: change}}.  The changes are
    linear in the fault.
    """
    n = circuit.num_qudits
    changes = {}
    live = {}
    records = 0
    for at, op in enumerate(operations):
        for qudit in range(n):
            for kind in "xz":
                key = (at, qudit, kind)
                live[key] = {qudit: (1, 0) if kind == "x" else (0, 1)}
                changes[key] = {}
        name, c, t = op.name, op.qudit_index, op.target_index
        if name in ("TICK", "DETECTOR", "LOGICAL_OBSERVABLE"):
            continue
        for key, frame in live.items():
            x, z = frame.get(c, (0, 0))
            if name in ("CNOT", "CNOT_INV"):
                sign = 1 if name == "CNOT" else -1
                tx, tz = frame.get(t, (0, 0))
                frame[c] = x, (z - sign * tz) % q
                frame[t] = (tx + sign * x) % q, tz
            elif name == "H":
                frame[c] = -z % q, x
            elif name == "H_INV":
                frame[c] = z, -x % q
            elif name == "P":
                frame[c] = x, (z + x) % q
            elif name == "P_INV":
                frame[c] = x, (z - x) % q
            elif name == "RESET":
                frame.pop(c, None)
            else:
                assert name in ("M", "M_X"), name
                value = x if name == "M" else z
                if value:
                    changes[key][records] = value
        records += name in ("M", "M_X")
    return changes


def _sums(operations):
    """The DETECTOR and the LOGICAL_OBSERVABLE rows as [(record, sign)], records counted from 0."""
    detectors, observables, records = [], [], 0
    for op in operations:
        records += op.name in ("M", "M_X")
        if op.name in ("DETECTOR", "LOGICAL_OBSERVABLE"):
            terms = re.findall(r"([+-]?)rec\[-(\d+)\]", op.params["expr"])
            assert "".join(f"{sign}rec[-{back}]" for sign, back in terms) == op.params["expr"]
            found = [(records - int(back), -1 if sign == "-" else 1) for sign, back in terms]
            (detectors if op.name == "DETECTOR" else observables).append(found)
    return detectors, observables


@pytest.mark.parametrize("q", [3, 5])
@pytest.mark.parametrize("task", TASKS)
def test_every_fault_at_every_place_agrees_with_a_frame_written_here(task, q):
    circuit, _ = _build(task, q)
    operations = list(circuit.operations)
    detectors, observables = _sums(operations)
    changes = _frame(circuit, operations, q)
    places = [(at, qudit) for at, op in enumerate(operations) if op.name not in ("DETECTOR", "LOGICAL_OBSERVABLE")
              for qudit in range(circuit.num_qudits)]
    predicted = {}
    for at, qudit in places:
        for k in range(1, q):
            for a, b in ((k, 0), (0, k), (k, k)):
                record = {}
                for kind, power in (("x", a), ("z", b)):
                    for r, value in changes[at, qudit, kind].items():
                        record[r] = (record.get(r, 0) + power * value) % q
                values = tuple(tuple(sum(s * record.get(r, 0) for r, s in terms) % q for terms in rows)
                               for rows in (detectors, observables))
                # Faults with the same prediction are run once for each prediction.
                predicted.setdefault(values, []).append((at, qudit, a, b))
    # One run for each prediction and each (qudit, a, b) that gives it.
    for values, faults in predicted.items():
        chosen = {(qudit, a, b): at for at, qudit, a, b in faults}
        for (qudit, a, b), at in chosen.items():
            assert tuple(map(tuple, _run(circuit, operations, at, qudit, a, b))) == values, (at, qudit, a, b)
