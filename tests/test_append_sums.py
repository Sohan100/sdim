"""_OperationStore._append_sums: many detectors from arrays, as the same detectors one by one."""
import random

import numpy as np
import pytest

from sdim import Circuit, Program
from sdim.circuit import operations_of


def head_of(circuit, name="DETECTOR"):
    data = circuit.gate_data
    gate = data.get_gate_id(name)
    return data, gate, data.get_gate_name(gate), name, ("expr",), (None,)


def random_sums(rng, count, reach):
    records, ends, coefs = [], [], []
    for _ in range(count):
        for _ in range(rng.randrange(0, 6)):
            records.append(-rng.randint(1, reach))
            coefs.append(rng.choice([1, 1, -1, 0, 2, rng.randrange(-2 ** 62, 2 ** 62)]))
        ends.append(len(records))
    return records, ends, coefs


def build(q, seed, bulk, loop):
    rng = random.Random(seed)
    circuit = Circuit(4, q)
    store = operations_of(circuit)

    def sums(name, count, reach, before):
        records, ends, coefs = random_sums(rng, count, reach)
        if bulk:
            store._append_sums(head_of(circuit, name), np.array(records, dtype=np.int64), np.array(ends), np.array(
                coefs, dtype=np.int64), q, before)
        else:
            for start, end in zip([0, *ends], ends):
                store._append_terms(head_of(circuit, name), None, records[start:end], coefs[start:end], q, before)

    circuit.add_gates("N1", [0, 1, 2, 3], prob=0.3)
    circuit.add_gates("M", [0, 1, 2, 3])
    sums("DETECTOR", 7, 4, 4)
    if loop:
        store._open_loop(5)
    circuit.add_gate("CNOT", 0, 1)
    circuit.add_gates("N1", [1, 2], prob=0.3)
    circuit.add_gates("M", [1, 2])
    sums("DETECTOR", 9, 6, 6)
    if loop:
        store._close_loop()
    sums("LOGICAL_OBSERVABLE", 3, 6, 14 if loop else 6)
    return circuit


@pytest.mark.parametrize("q", [2, 3, 5, 7, 65537, 2147483629])
@pytest.mark.parametrize("loop", [False, True])
def test_the_rows_are_those_of_append_terms(q, loop):
    for seed in range(12):
        a, b = build(q, seed, True, loop), build(q, seed, False, loop)
        for name in ("rows", "qudits", "targets", "terms", "term_ends"):
            assert bytes(getattr(operations_of(a), name)) == bytes(getattr(operations_of(b), name)), (seed, name)
        samples = []
        for circuit in (a, b):
            np.random.seed(seed)
            random.seed(seed)
            samples.append(Program(circuit).sample_detectors(10))
        assert all(np.array_equal(x, y) for x, y in zip(*samples))
        assert [(op.name, op.params) for op in a.operations] == [(op.name, op.params) for op in b.operations]


@pytest.mark.parametrize("records, ends, coefs, before", [
    ([0], [1], [1], 4), ([3], [1], [1], 4), ([-1, -5], [1, 2], [1, 1], 4), ([-1], [2], [1], 4), ([-1, -2], [1], [1, 1], 4),
    ([-1, -2], [2, 1], [1, 1], 4), ([-1, -2], [-1, 2], [1, 1], 4), ([-1], [1], [1, 1], 4), ([-1], [], [1], 4)])
def test_a_refused_call_appends_nothing(records, ends, coefs, before):
    circuit = Circuit(4, 3)
    circuit.add_gates("M", [0, 1, 2, 3])
    store = operations_of(circuit)
    held = len(store)
    with pytest.raises(ValueError):
        store._append_sums(head_of(circuit), *(np.array(x, dtype=np.int64) for x in (records, ends, coefs)), 3, before)
    assert len(store) == held
    store._append_sums(head_of(circuit), [-1, -4], [1, 1, 2], [2, 1], 3, 4)
    assert [op.params["expr"] for op in circuit.operations[4:]] == ["2*rec[-1]", "0", "rec[-4]"]
