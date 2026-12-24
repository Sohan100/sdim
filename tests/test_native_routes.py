"""
Common circuits, error models and texts take the C++ readers and writers. A call that falls back to Python gives
the same result and is only slower, so nothing else shows that it did.
"""
import ast
import pathlib
import re

from types import SimpleNamespace

import pytest

from sdim import Circuit, _backend, stim_io
from sdim.circuit_io import _write_native, read_circuit, write_circuit
from sdim.dem import DetectorErrorModel
from sdim.stim_io import from_stim, to_stim

pytestmark = pytest.mark.skipif(_backend._native() is None, reason="needs sdim._native")

DOCS = pathlib.Path(__file__).parent.parent / "docs"
TASKS = ("repetition_code:memory", "surface_code:rotated_memory_z", "surface_code:rotated_memory_x",
         "surface_code:unrotated_memory_z", "surface_code:unrotated_memory_x", "color_code:memory_xyz")


def _texts():
    """The text constants with a line of Stim text in the Python blocks of the documentation."""
    found = []
    for path in sorted(DOCS.glob("*.md")):
        for block in re.findall(r"^```python\n(.*?)^```", path.read_text(encoding="utf-8"), re.MULTILINE | re.DOTALL):
            try:
                tree = ast.parse(block)
            except SyntaxError:
                continue
            for node in ast.walk(tree):
                if (isinstance(node, ast.Constant) and isinstance(node.value, str)
                        and re.search(r"^\s*(H|R|M|CX|T|CCZ|TPP|SPP|REPEAT|DETECTOR)\b.*\n", node.value, re.MULTILINE)):
                    found.append((path.name, node.value))
    return found


def _memory(q, loops):
    """Rounds of two checks on three qudits, with the detector texts that code circuits have."""
    circuit = Circuit(5, q)
    circuit.add_gate("RESET", [0, 1, 2, 3, 4])
    circuit.add_gate("M", [3, 4])
    circuit.add_gate("RESET", [3, 4])
    body = Circuit(5, q)
    body.add_gate("N1", [0, 1, 2], noise_channel="d", prob=0.01)
    body.add_gate("CNOT", [0, 1], [3, 4])
    body.add_gate("CNOT_INV", [1, 2], [3, 4])
    body.add_gate("N2", [0, 1], [3, 4], prob=0.01)
    body.add_gate("M", [3, 4])
    body.add_gate("RESET", [3, 4])
    body.add_gate("DETECTOR", expr="rec[-2]-rec[-4]")
    body.add_gate("DETECTOR", expr="-rec[-1] + rec[-3]")
    body.add_gate("TICK")
    circuit += body * 5 if loops else body
    circuit.add_gate("M", [0, 1, 2])
    circuit.add_gate("DETECTOR", expr=f"rec[-3] + {q - 1}*rec[-2] - rec[-5]")
    circuit.add_gate("LOGICAL_OBSERVABLE", expr="rec[-1]")
    return circuit


def _all_routes(circuit, info=None):
    assert stim_io._to_stim_native(circuit, info) is not None
    assert _write_native(circuit, {}) is not None


def test_the_texts_of_the_documentation():
    read = 0
    for name, text in _texts():
        try:
            circuit, info = from_stim(text, return_info=True)
        except ValueError:
            continue        # not a circuit
        read += 1
        assert stim_io._from_stim_native(text, 2) is not None, (name, text)
        _all_routes(circuit, info)
        _all_routes(circuit)
    assert read > 0


@pytest.mark.parametrize("task", TASKS)
def test_the_codes_of_stim(task):
    stim = pytest.importorskip("stim")
    text = str(stim.Circuit.generated(task, distance=3, rounds=5, after_clifford_depolarization=0.01,
                                      before_measure_flip_probability=0.01))
    assert stim_io._from_stim_native(text, 2) is not None
    circuit, info = from_stim(text, return_info=True)
    _all_routes(circuit, info)
    _all_routes(circuit)


@pytest.mark.parametrize("q", (2, 3, 65537))
@pytest.mark.parametrize("loops", (False, True))
def test_code_circuits(q, loops, tmp_path):
    circuit = _memory(q, loops)
    path = write_circuit(circuit, "a.chp", directory=str(tmp_path))
    if q == 2:
        _all_routes(circuit)
        assert stim_io._from_stim_native(to_stim(circuit), 2) is not None
    assert _write_native(circuit, {}) is not None
    assert _write_native(read_circuit(path), {}) is not None
    assert DetectorErrorModel.from_circuit(circuit)._native_mechanism_lines() is not None


def test_a_defect_of_the_readers_and_writers_is_not_hidden(monkeypatch):
    def broken(*args):
        raise RuntimeError("a defect")

    native = _backend._native()
    with monkeypatch.context() as patch:
        patch.setattr(native, "_CircuitCore", SimpleNamespace(from_text=broken))
        with pytest.raises(RuntimeError, match="a defect"):
            from_stim("H 0\n")
    monkeypatch.setattr(native, "read_stim", broken)
    with pytest.raises(RuntimeError, match="a defect"):
        from_stim("H 0\n", return_info=True)
    circuit = Circuit(1)
    circuit.add_gate("X", 0)
    monkeypatch.setattr(native, "stim_text", broken)
    with pytest.raises(RuntimeError, match="a defect"):
        to_stim(circuit)
