"""
Seeded rows of the samplers are those of sdim 2.0 while the noise events are off.

ROWS holds digests that the wheel of sdim 2.0.2 from PyPI gave. To make them again, unpack that wheel into a folder and run
`PYTHONPATH=<folder> python -P tests/test_rows_of_2_0.py`, which prints the dict.
"""

import contextlib
import hashlib
import random

import numpy as np
import pytest

from sdim import Circuit, Program
from sdim.dem import DetectorErrorModel

DIMENSIONS = (2, 3, 5, 6, 2147483629)
CALLS = ("detectors, 1", "detectors, 40", "detectors, 3000", "detectors in chunks", "records, 1", "records, 40",
         "records, 3000", "records in chunks", "simulate, 1", "simulate, 30", "by the model", "model, 1", "model, 3000",
         "compiled sampler")


def calls(q: int) -> list:
    """The calls at this q. A composite q has no detector error model."""
    return [call for call in CALLS if q != 6 or not ("model" in call or "sampler" in call)]


def circuit(q: int) -> Circuit:
    """Two rounds of a small code with every noise channel, a reset, and outcomes that are random without noise."""
    c = Circuit(4, q)
    c.add_gate("H", 0)
    c.add_gate("CNOT", 0, 1)
    c.add_gate("H", 3)
    for _ in range(2):
        c.add_gate("N1", [0, 1], noise_channel="d", prob=0.05)
        c.add_gate("N1", 0, noise_channel="f", prob=0.1)
        c.add_gate("N1", 1, noise_channel="p", prob=0.1)
        c.add_gate("CNOT", 0, 2)
        c.add_gate("N2", 0, 2, prob=0.08)
        c.add_gate("CNOT_INV", 1, 2)
        c.add_gate("N1", 2, pauli_probs={"X": 0.03, "Z": 0.02, "XZ": 0.01})
        c.add_gate("M", 2)
        c.add_gate("RESET", 2)
        c.add_gate("DETECTOR", expr="rec[-1]")
    c.add_gate("M", [0, 1, 3])
    c.add_gate("DETECTOR", expr="rec[-3] - rec[-2]")
    c.add_gate("LOGICAL_OBSERVABLE", expr="rec[-3] - rec[-2]")
    return c


def _digest(parts) -> str:
    sha = hashlib.sha256()
    for part in parts:
        part = np.asarray(part, dtype=np.int64)
        sha.update(repr(part.shape).encode() + part.tobytes())
    return sha.hexdigest()[:16]


def _values(results) -> list:
    """The numbers in what simulate returns, at any depth. One shot has fewer levels than many."""
    if isinstance(results, dict):
        results = [value for key, value in sorted(results.items()) if key != "label"]
    if isinstance(results, (list, tuple, np.ndarray)):
        return [value for one in results for value in _values(one)]
    return [int(getattr(results, "measurement_value", results))]


def rows(q: int, call: str) -> str:
    np.random.seed(11)
    random.seed(12)
    name, _, shots = call.partition(", ")
    program, shots = Program(circuit(q)), int(shots or 0)
    if name == "detectors":
        found = program.sample_detectors(shots)
    elif name == "records":
        found = [program.sample_measurements(shots)]
    elif name == "detectors in chunks":
        found = [part for chunk in program.iter_detectors(1000, chunk_size=300) for part in chunk]
    elif name == "records in chunks":
        found = list(program.iter_measurements(1000, chunk_size=300))
    elif name == "simulate":
        found = [_values(program.simulate(shots=shots))]
    elif name == "by the model":
        found = program.sample_detectors(1000, method="dem")
    elif name == "model":
        found = DetectorErrorModel.from_circuit(circuit(q)).sample(shots, seed=5)
    else:
        sampler = DetectorErrorModel.from_circuit(circuit(q)).compile_sampler(6)
        found = [part for n in (1, 100, 700) for part in sampler.sample(n)]
    return _digest(found)


ROWS = {
    2: {
        "detectors, 1": "7aab6beea1dbc6c9",
        "detectors, 40": "f8e80dbfa0200890",
        "detectors, 3000": "a08b08b6707d69a6",
        "detectors in chunks": "3b3135469b1db80f",
        "records, 1": "59cd80480017b4aa",
        "records, 40": "a15cbd420545a51b",
        "records, 3000": "5416ef1223d3fd44",
        "records in chunks": "c7413f0b9fde2bb6",
        "simulate, 1": "f5ddc3ebcde4bac6",
        "simulate, 30": "b7e2e83901551149",
        "by the model": "590c66852b5e405e",
        "model, 1": "df3262ca447a42f0",
        "model, 3000": "92882859898499aa",
        "compiled sampler": "8f0608142db546d2",
    },
    3: {
        "detectors, 1": "7aab6beea1dbc6c9",
        "detectors, 40": "9d8ba3b2ed792686",
        "detectors, 3000": "6e1d19b2a43f0495",
        "detectors in chunks": "3445c25937a65ccf",
        "records, 1": "0b1e421d2e40932c",
        "records, 40": "6d300efe2e92189d",
        "records, 3000": "bbc7e2148cdb9ae1",
        "records in chunks": "e0d1c4be12374430",
        "simulate, 1": "dd919066e03a8750",
        "simulate, 30": "6fb926959403eb86",
        "by the model": "f719d09b3b81230f",
        "model, 1": "38ea771882172716",
        "model, 3000": "382274d025d8bf03",
        "compiled sampler": "0015a99374e8ec19",
    },
    5: {
        "detectors, 1": "7aab6beea1dbc6c9",
        "detectors, 40": "6ddba3811ead737e",
        "detectors, 3000": "0f55875ca1f410a2",
        "detectors in chunks": "7a166d15407edeae",
        "records, 1": "c8a47e07f35e7487",
        "records, 40": "d9cddfe6d085fbd9",
        "records, 3000": "985cde372c6f282e",
        "records in chunks": "46d50ed17277543d",
        "simulate, 1": "25ff261c2c192f42",
        "simulate, 30": "ed53242c267d2cd1",
        "by the model": "4ad769d51784a5ba",
        "model, 1": "6c9c5fe3df2a0244",
        "model, 3000": "d969dfa7f01bfab6",
        "compiled sampler": "c48fd8cb21f32952",
    },
    6: {
        "detectors, 1": "7aab6beea1dbc6c9",
        "detectors, 40": "be27958f0c043885",
        "detectors, 3000": "082cbd9ca807a665",
        "detectors in chunks": "441fa96d0e0cacf3",
        "records, 1": "fb066f57a065b4aa",
        "records, 40": "7e757caf6c58755b",
        "records, 3000": "e3e12e106e6bceda",
        "records in chunks": "efcd182d8695984d",
        "simulate, 1": "079eafa044749363",
        "simulate, 30": "eb908ce9fcf99fc0",
    },
    2147483629: {
        "detectors, 1": "7aab6beea1dbc6c9",
        "detectors, 40": "a56e16693db308c2",
        "detectors, 3000": "dcdca2e7b8e09c79",
        "detectors in chunks": "cc54343a217a2a31",
        "records, 1": "484b45883a6cd4ff",
        "records, 40": "196e227c4fe86d88",
        "records, 3000": "099fc9a4f4722eab",
        "records in chunks": "13ea6ea67fcc42c5",
        "simulate, 1": "d3ecaa02bbbb0226",
        "simulate, 30": "80eac3e56482f085",
        "by the model": "f1036c2cd13e21ec",
        "model, 1": "dee610a733733e68",
        "model, 3000": "c76c3aeffbf21b81",
        "compiled sampler": "6474797b577c902c",
    },
}


@pytest.mark.parametrize("native", (True, False))
@pytest.mark.parametrize("q", DIMENSIONS)
def test_rows_are_those_of_sdim_2_0(q, native, monkeypatch):
    from sdim import _backend, _streams
    monkeypatch.setattr(_streams, "EVENTS", False)
    monkeypatch.setattr(_streams, "COMPOSITE", False)
    with contextlib.nullcontext() if native else _backend._without_native():
        assert {call: rows(q, call) for call in calls(q)} == ROWS[q]


@pytest.mark.parametrize("q", (2, 3, 5, 2147483629))
def test_the_noise_events_give_other_rows(q, monkeypatch):
    """So the test above would see it if one of its calls drew them while they are off. simulate for one shot draws none."""
    from sdim import _streams
    monkeypatch.setattr(_streams, "EVENTS", True)
    same = [call for call in calls(q) if rows(q, call) == ROWS[q][call]]
    assert set(same) <= {"simulate, 1", "detectors, 1", "records, 1", "model, 1"} and "simulate, 1" in same


if __name__ == "__main__":
    print("ROWS = {")
    for dimension in DIMENSIONS:
        print(f"    {dimension}: {{")
        for one_call in calls(dimension):
            print(f'        "{one_call}": "{rows(dimension, one_call)}",')
        print("    },")
    print("}")
