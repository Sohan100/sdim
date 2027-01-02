"""Fresh backward extraction of class channels must agree with the split builder."""
import numpy as np
import pytest

from sdim import Circuit, _backend, dem
from sdim.program import _open_store

pytestmark = pytest.mark.skipif(_backend._native() is None, reason="needs native block reader")


def _circuit(q, table, both):
    circuit = Circuit(4, q)
    circuit.add_gate("RESET", list(range(4)))
    circuit.add_gate("N1", 0, prob=0.001)
    if both:
        circuit.add_gate("N2", [0, 2], [1, 3], pauli_probs=table)
    else:
        circuit.add_gate("N1", list(range(4)), pauli_probs=table)
    circuit.add_gate("CNOT", 1, 0)
    circuit.add_gate("N1", 3, noise_channel="f", prob=0.02)
    circuit.add_gate("M", list(range(4)))
    for i in range(3):
        circuit.add_gate("DETECTOR", expr=f"rec[{i - 4}]-rec[{i - 3}]")
    circuit.add_gate("LOGICAL_OBSERVABLE", expr="rec[-1]")
    return circuit


@pytest.mark.parametrize("q", [2, 3, 5, 65537, 2147483629])
@pytest.mark.parametrize("merge", [False, True])
@pytest.mark.parametrize("both,table", [
    (False, {"X*": 0.0125}), (False, {"Z*": 0.02}),
    (False, {"X*": 0.0001, "X*Z*": 0.0001, "Z*": 0.001}),
    (True, {"X*,I": 0.001}), (True, {"X*,Z*": 0.001, "X*,I": 0.01, "I,Z*": 0.01}),
])
def test_direct_class_channels(q, merge, both, table, monkeypatch):
    def fresh():
        return _circuit(q, dict(table), both)

    circuit = fresh()
    direct = dem.DetectorErrorModel.from_circuit(circuit, merge=merge)
    # A failed fused probe has to materialize the operation arrays.
    assert _open_store(circuit)._cache is None
    with monkeypatch.context() as m:
        m.setattr(dem, "_SHARE_COMPILES", False)
        m.setattr(dem, "_store_compiled", lambda *args: None)
        reference = dem.DetectorErrorModel.from_circuit(fresh(), merge=merge)
    assert str(direct) == str(reference)
    assert direct == reference
    assert [x.source for x in direct.mechanisms] == [x.source for x in reference.mechanisms]
    x, y = [model.compile_sampler(42, dtype="auto") for model in (direct, reference)]
    for count in (1, 73, 6):
        for a, b in zip(x.sample(count), y.sample(count)):
            np.testing.assert_array_equal(a, b)


def test_custom_table_entries_remain_on_the_existing_path():
    class Key(str):
        pass

    class Value(float):
        pass

    for table in ({Key("X*"): 0.1}, {("*", 0): Value(0.01)}, {(1, 0): Value(0.01)}, {(True, 0): 0.01},
                  {(Key("*"), 0): 0.01}, {("*", False): 0.01}):
        # Replace the entries after the gate has been accepted.
        held = {("*", 0): 0.01}
        circuit = _circuit(2, held, False)
        held.clear()
        held.update(table)
        ops = _backend.compile_operations(circuit)
        assert dem._store_compiled(ops, circuit, 4, 2, True) is None


def test_changed_table_is_read_again():
    table = {("*", 0): 0.015}
    circuit = _circuit(3, table, False)
    first = str(dem.DetectorErrorModel.from_circuit(circuit))
    table["*", 0] = 0.025
    second = str(dem.DetectorErrorModel.from_circuit(circuit))
    assert first != second
    assert second == str(dem.DetectorErrorModel.from_circuit(_circuit(3, dict(table), False)))
