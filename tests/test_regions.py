"""Detecting regions, against Stim at q = 2 and against inserted errors at q > 2."""

import math
import sys

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from sdim import Circuit, Program
from sdim._pauli import Pauli
from sdim._regions import _detecting_regions, detecting_regions

from ._clifford_circuits import GATES, random_gates


def _circuit(q, n, ops):
    circuit = Circuit(n, q)
    for name, qudits, *params in ops:
        circuit.add_gate(name, *qudits, **(params[0] if params else {}))
    return circuit


def _random_ops(rng, q, n):
    """Gates, TICKs, measurements and resets, with detectors that are often deterministic."""
    ops = []
    records = 0
    for _ in range(int(rng.integers(2, 6))):
        block = random_gates(rng, n, int(rng.integers(1, 8)))
        inverse = {"H": "H_INV", "H_INV": "H", "P": "P_INV", "P_INV": "P", "X": "X_INV", "X_INV": "X", "Z": "Z_INV", "Z_INV": "Z",
                   "CNOT": "CNOT_INV", "CNOT_INV": "CNOT", "CZ": "CZ_INV", "CZ_INV": "CZ", "SWAP": "SWAP"}
        for name, qudits in block:
            ops.append((name, qudits))
            ops.append(("TICK", []))
        if q > 2 and rng.random() < 0.3:
            c = int(rng.integers(1, q))
            while math.gcd(c, q) != 1:      # MUL takes a unit.
                c = int(rng.integers(1, q))
            ops += [("MUL", [0], {"a": c}), ("TICK", []), ("MUL", [0], {"a": pow(c, -1, q)})]
        for name, qudits in block[::-1]:
            ops.append((inverse[name], qudits))
            ops.append(("TICK", []))
        for a in range(n):
            if rng.random() < 0.5:
                name = "M" if rng.random() < 0.8 else "RESET"
                ops.append((name, [a]))
                records += name == "M"
    for a in range(n):
        ops.append(("M", [a]))
        records += 1
    return ops, records


def _expression(rng, q, records):
    picks = rng.choice(records, int(rng.integers(1, min(records, 3) + 1)), replace=False)
    return {int(r) - records: int(rng.integers(1, q)) for r in picks}


def _text(terms):
    return " + ".join(f"{c}*rec[{r}]" for r, c in terms.items())


def test_equals_stim_on_random_circuits():
    stim = pytest.importorskip("stim")
    rng = np.random.default_rng(4)
    compared = 0
    for trial in range(1000):
        n = int(rng.integers(1, 6))
        ops, records = _random_ops(rng, 2, n)
        detectors = [_expression(rng, 2, records) for _ in range(int(rng.integers(1, 6)))]
        ours = _circuit(2, n, ops)
        theirs = stim.Circuit()
        theirs.append("I", range(n))
        for name, qudits, *_ in ops:
            if name == "TICK":
                theirs.append("TICK")
            elif name == "M":
                theirs.append("M", qudits)
            elif name == "RESET":
                theirs.append("R", qudits)
            else:
                theirs.append(GATES[name][0], qudits)
        for terms in detectors:
            ours.add_gate("DETECTOR", expr=_text(terms))
            theirs.append("DETECTOR", [stim.target_rec(r) for r in terms])
        ours.add_gate("LOGICAL_OBSERVABLE", expr=_text(detectors[0]))
        theirs.append("OBSERVABLE_INCLUDE", [stim.target_rec(r) for r in detectors[0]], 0)
        try:
            expected = theirs.detecting_regions()
        except ValueError:
            with pytest.raises(ValueError, match="not deterministic"):
                detecting_regions(ours)
            expected = theirs.detecting_regions(ignore_anticommutation_errors=True)
            found = detecting_regions(ours, ignore_anticommutation_errors=True)
        else:
            found = detecting_regions(ours)
            compared += 1
        letters = {(1, 0): 1, (1, 1): 2, (0, 1): 3}
        for target, regions in expected.items():
            mine = found[str(target)]
            theirs_by_tick = {tick: {a: int(pauli[a]) for a in range(len(pauli)) if pauli[a]}
                              for tick, pauli in regions.items()}
            assert {tick: {a: letters[p] for a, p in pauli.factors.items()}
                    for tick, pauli in mine.items()} == {t: v for t, v in theirs_by_tick.items() if v}, trial
    assert compared > 500


@pytest.mark.parametrize("task", ["repetition_code:memory", "surface_code:rotated_memory_x",
                                  "surface_code:rotated_memory_z"])
def test_equals_stim_on_codes(task):
    stim = pytest.importorskip("stim")
    from sdim.stim_io import from_stim

    theirs = stim.Circuit.generated(task, distance=5, rounds=4)
    found = detecting_regions(from_stim(str(theirs)))
    letters = {(1, 0): 1, (1, 1): 2, (0, 1): 3}
    for target, regions in theirs.detecting_regions().items():
        mine = found[str(target)]
        assert sorted(mine) == sorted(regions)
        for tick, pauli in regions.items():
            assert {a: letters[p] for a, p in mine[tick].factors.items()} == {
                a: int(pauli[a]) for a in range(len(pauli)) if pauli[a]}


@pytest.mark.parametrize("q", [3, 5, 7, 65537, 2147483629])
def test_regions_are_the_shifts_of_inserted_errors(q):
    """Insert X^x Z^z at a TICK, run the circuit, and compare each detector with b x - a z."""
    rng = np.random.default_rng(q % 1000)
    checked = 0
    for _ in range({3: 60, 4: 60, 6: 60, 9: 60}.get(q, 10)):
        n = int(rng.integers(1, 4))
        ops, records = _random_ops(rng, q, n)
        detectors = [_expression(rng, q, records) for _ in range(3)]
        circuit = _circuit(q, n, ops)
        for terms in detectors:
            circuit.add_gate("DETECTOR", expr=_text(terms))
        try:
            found = detecting_regions(circuit)
        except ValueError:
            continue
        ticks = [i for i, op in enumerate(ops) if op[0] == "TICK"]
        for tick in rng.choice(len(ticks), min(4, len(ticks)), replace=False).tolist():
            a, x, z = int(rng.integers(n)), int(rng.integers(min(q, 4))), int(rng.integers(min(q, 4)))
            at = ticks[tick]
            error = [("X", [a])] * x + [("Z", [a])] * z
            noisy = _circuit(q, n, ops[:at] + error + ops[at:])
            results = Program(noisy).simulate()
            values = _record_values(results, noisy)
            for k, terms in enumerate(detectors):
                got = sum(c * values[r] for r, c in terms.items()) % q
                wa, wb = found[f"D{k}"].get(tick, Pauli(dimension=q)).factors.get(a, (0, 0))
                assert got == (wb * x - wa * z) % q
                checked += 1
    assert checked > 50


def _record_values(results, circuit):
    """The M outcomes in circuit order.  Program.simulate lists them by qudit, then by time."""
    by_qudit = {}
    for result in results:
        by_qudit.setdefault(result.qudit_index, []).append(result.measurement_value)
    taken = {}
    values = []
    for op in circuit.operations:
        if op.name in ("M", "M_X", "RESET"):
            a = op.qudit_index
            k = taken.get(a, 0)
            taken[a] = k + 1
            if op.name != "RESET":
                values.append(by_qudit[a][k])
    return values


def test_targets_ticks_and_errors():
    circuit = Circuit(2, 3)
    circuit.add_gate("TICK")
    circuit.add_gate("H", 0)
    circuit.add_gate("TICK")
    circuit.add_gate("CNOT", 0, 1)
    circuit.add_gate("TICK")
    circuit.add_gate("M", [0, 1])
    circuit.add_gate("DETECTOR", expr="rec[-1]")
    with pytest.raises(ValueError, match="D0 is not deterministic"):
        detecting_regions(circuit)
    found = detecting_regions(circuit, "D0", [2], ignore_anticommutation_errors=True)
    assert found == {"D0": {2: Pauli("Z1", 3)}}
    with pytest.raises(ValueError, match="no target"):
        detecting_regions(circuit, "D1")
    assert str(Pauli("w^2*X0*Z1^2*Y2", 5)) == "w^2*X0*Z1^2*Y2"
    assert str(Pauli("-Y0*X1")) == "-Y0*X1" and Pauli("-Y0*X1").phase == 1


def test_threads_read_whole_regions():
    """Threads that read a target of the same regions for the first time all get its finished dict."""
    circuit = Circuit(3, 3)
    circuit.add_gate("RESET", [0, 1, 2])
    for _ in range(300):
        circuit.add_gate("CNOT", [0, 1], [1, 2])
        circuit.add_gate("TICK")
    circuit.add_gate("M", [0, 1, 2])
    for k in range(1, 4):
        circuit.add_gate("DETECTOR", expr=f"rec[-{k}]")
    want = {target: dict(region) for target, region in _detecting_regions(circuit, 3, None, None, False).items()}
    before = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)
    try:
        with ThreadPoolExecutor(6) as pool:
            for _ in range(20):
                shared = _detecting_regions(circuit, 3, None, None, False)
                assert all(pool.map(lambda _: shared == want, range(12)))
    finally:
        sys.setswitchinterval(before)
