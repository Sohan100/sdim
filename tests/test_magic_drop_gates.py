"""
Tests of `drop_gates` of `sdim.magic.model` and `analyze`: T gates that change no law are left out (section 17.9 of
`sdim/tableau/MAGIC.md`). The laws are checked against statevectors.
"""
from __future__ import annotations

import functools

import numpy as np
import pytest

import sdim
from sdim import _backend, magic

from . import _magic_reference as ref
from .test_magic_merge import INVERSE, build, check_laws, verdicts

SMALL = (2, 3, 5)
ALL = (2, 3, 5, 7, 65537, 2147483629)
CLASHES = ("NONCOMMUTING_T_GATES", "FAULT_BETWEEN_MERGED_GATES")


def dropping(monkeypatch):
    monkeypatch.setattr(magic, "model", functools.partial(magic.model, drop_gates=True))


def random_circuit(d, rng):
    """A block and its inverse on two qudits, T gates at random places, a record and a reset in between or not."""
    names = ["H", "H", "P", "X", "Z", "CNOT", "CZ"]
    block = []
    for _ in range(int(rng.integers(2, 6))):
        name = str(rng.choice(names))
        block.append((name, 0, 1) if name in ("CNOT", "CZ") and rng.random() < 0.5
                     else (name, 1, 0) if name in ("CNOT", "CZ") else (name, int(rng.integers(2))))
    ops = block + [(INVERSE[op[0]],) + op[1:] for op in reversed(block)]
    ends = [("M", 0), ("M", 1)]
    detectors = [{0: 1}, {1: 1}]
    if rng.random() < 0.4:
        ops += [("M", 0), ("RESET", 0), ("H", 0), ("H_INV", 0)]
        detectors = [{0: 1}, {1: 1}, {2: 1}]
    for _ in range(int(rng.integers(2, 6))):
        at = int(rng.integers(len(ops) + 1))
        ops.insert(at, (str(rng.choice(["T", "T_INV"])), int(rng.integers(2))))
    return ref.Circuit(d, 2, ops + ends, detectors, name=str(ops))


@pytest.mark.parametrize("d", SMALL)
def test_the_law_without_the_dropped_gates_is_the_statevector_law(d, monkeypatch):
    rng = np.random.default_rng(100 + d)
    dropping(monkeypatch)
    dropped = new = 0
    for _ in range(4000):
        circ = random_circuit(d, rng)
        circuit = build(d, 2, circ.ops, circ.detectors, range(-1, len(circ.ops)))
        try:
            an = magic.analyze(circuit, drop_gates=True)
        except magic.MagicCircuitError:
            continue
        if not an.dropped_gates:
            continue
        try:
            magic.analyze(circuit)
        except magic.MagicCircuitError as error:
            assert error.code in CLASHES
            new += 1
        else:
            if dropped > 6:
                continue
        dropped += 1
        expect = verdicts(circuit)
        assert all(ok for ok, _ in expect), circ.name
        assert an.reference.tolist() == [v for _, v in expect], circ.name
        check_laws(circuit, rng, singles=d < 5, sets=4)
        if new >= (12 if d < 5 else 5) and dropped > new:
            break
    assert new >= 5 and dropped > new


def crossed(d, noise=0.1):
    """T gates on X of a qudit in |0> between two T gates on its Z: refused without `drop_gates`."""
    c = sdim.Circuit(2, d)
    c.add_gate("T", 0)                              # 0: Z of |0> is a stabilizer
    c.add_gate("H", 1)
    c.add_gate("T", 1)                              # 2: stays
    c.add_gate("N1", 1, prob=noise, noise_channel="d")
    c.add_gate("T_INV", 1)                          # 4: stays
    c.add_gate("H_INV", 1)
    c.add_gate("M", 1)
    c.add_gate("T", 1)                              # 7: after the record, commutes with all that follows
    c.add_gate("M", 0)
    c.add_gate("DETECTOR", expr="rec[-2]")
    c.add_gate("DETECTOR", expr="rec[-1]")
    c.add_gate("H", 0)
    c.add_gate("T", 0)                              # 12: seen by no detector
    return c


@pytest.mark.parametrize("native", (True, False))
@pytest.mark.parametrize("d", ALL)
def test_which_gates_go(d, native):
    if native and not _backend.native_available():
        pytest.skip("needs sdim._native")
    circuit = crossed(d)
    clean = sdim.Circuit(2, d)
    for i, gate in enumerate(circuit.operations):
        if i not in (0, 7, 12):
            clean.operations.append(gate)
    if native:
        found, want = magic.model(circuit, drop_gates=True), magic.model(clean)
    else:
        with _backend._without_native():
            found, want = magic.model(circuit, drop_gates=True), magic.model(clean)
    with pytest.raises(magic.MagicCircuitError):
        magic.model(circuit)
    assert found.analysis.dropped_gates == (0, 7, 12) and found.analysis.num_axes == want.analysis.num_axes == 2
    assert found.analysis.axis_instruction.tolist() == [2, 4]
    for a, b in zip(found.sample(2000, seed=3), want.sample(2000, seed=3), strict=True):
        np.testing.assert_array_equal(a, b)
    assert found.sample(2000, seed=3)[0].any()


def test_a_circuit_keeps_its_gates_by_default():
    circuit = sdim.Circuit(1, 2)
    for name in ("T", "H", "T", "T_INV", "H"):
        circuit.add_gate(name, 0)
    circuit.add_gate("M", 0)
    circuit.add_gate("DETECTOR", expr="rec[-1]")
    assert magic.analyze(circuit).dropped_gates == ()
    ch = sdim.Circuit(1, 2)
    ch.add_gate("T", 0)
    ch.add_gate("M", 0)
    ch.add_gate("DETECTOR", expr="rec[-1]")
    assert magic.analyze(ch).num_axes == 1
    without = magic.analyze(ch, drop_gates=True)
    assert without.num_axes == 0 and without.dropped_gates == (0,)
