"""The first shots of a long circuit from a file run on the object of its text, and nothing reads the text into arrays."""
import random

import numpy as np
import pytest

from sdim import Circuit, Program, _backend, _circuit_core, read_circuit, write_circuit
from sdim.circuit import operations_of
from sdim.stim_io import from_stim

pytestmark = pytest.mark.skipif(not _backend.native_available(), reason="needs the extension")


@pytest.fixture(autouse=True)
def every_circuit_is_long(monkeypatch):
    monkeypatch.setattr("sdim._streams.EVENTS", True)
    monkeypatch.setattr("sdim.circuit_io._SMALL_TEXT", 0)
    monkeypatch.setattr(_circuit_core, "_MOST_WRITTEN_FOR_FEW", 300)
    monkeypatch.setattr("sdim._frame_forward._LONG", 300)       # above it, records come from the object too


def circuit_of(q, loops):
    body = Circuit(4, q)
    body.add_gates("N1", [0, 1, 2], prob=0.05, noise_channel="d")
    body.add_gates("CNOT", [0, 2], [1, 3])
    body.add_gate("M", 1)
    body.add_gate("RESET", 3)
    body.add_gate("M", 3)
    body.add_gate("DETECTOR", expr="rec[-1]")
    circuit = Circuit(4, q)
    circuit.add_gate("H", 0)
    if loops:
        return circuit + body * 60
    for _ in range(60):
        circuit += body
    return circuit


def chp(q, loops, tmp_path):
    write_circuit(circuit_of(q, loops), str(tmp_path / "c.chp"))
    return lambda: read_circuit(str(tmp_path / "c.chp"))


def stim(q, loops, tmp_path):
    body = "DEPOLARIZE1(0.05) 0 1 2\nCX 0 1 2 3\nM 1\nR 3\nM 3\nDETECTOR rec[-1]\n"
    text = "H 0\n" + (f"REPEAT 60 {{\n{body}}}\n" if loops else body * 60)
    return lambda: from_stim(text, q)


TEXTS = {"chp": chp, "stim": stim}
CALLS = {
    "detectors": lambda p, shots: p.sample_detectors(shots),
    "small detectors": lambda p, shots: p.sample_detectors(shots, dtype="uint8"),
    "packed detectors": lambda p, shots: p.sample_detectors(shots, bit_packed=True),
    "records": lambda p, shots: (p.sample_measurements(shots),),
    "packed records": lambda p, shots: (p.sample_measurements(shots, bit_packed=True),),
    "simulate": lambda p, shots: ([[r.measurement_value for r in p.simulate(1)]],),
}


@pytest.mark.parametrize("loops", [False, True])
@pytest.mark.parametrize("shots", [1, 64, 1000])
@pytest.mark.parametrize("call", CALLS)
@pytest.mark.parametrize("q", [2, 3])
@pytest.mark.parametrize("text", TEXTS)
def test_the_first_shots_leave_the_text_unread(text, q, call, shots, loops, tmp_path):
    if "packed" in call and q > 2 or call == "simulate" and shots > 1:
        pytest.skip("no such call")
    read = TEXTS[text](q, loops, tmp_path)

    def rows(circuit):
        random.seed(2)
        np.random.seed(2)
        program = Program(circuit)
        out = [np.asarray(x).tolist() for x in CALLS[call](program, shots)]
        still = operations_of(circuit).unread is not None
        # Results of a shot that waited, and a second call.
        return still, out, repr(program.measurement_results), [np.asarray(x).tolist() for x in CALLS[call](program, shots)]
    circuit = read()
    still, *got = rows(circuit)
    assert still and operations_of(circuit).unread is not None
    full = read()
    assert len(operations_of(full).rows) and operations_of(full).unread is None and operations_of(full).count() > 300
    assert got == list(rows(full)[1:])
