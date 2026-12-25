"""
The first call of a process on a circuit without operations, or with none that a sampler has to run.

The first gate that is added sets up the native extension for the circuit's store, so each case needs a process of its own.
"""
import os
import pickle
import random
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import sdim
from sdim import Circuit, Program, _streams
from sdim.circuit_io import write_circuit
from ._streams import switched

FIRST = """
import sys
import numpy as np
import sdim
from sdim import Circuit, Program
from sdim.dem import DetectorErrorModel

def build(kind, q):
    c = Circuit(2, q)
    if kind == "annotations":
        c.add_gate("TICK")
        c.add_gate("DETECTOR", expr="0")
        c.add_gate("LOGICAL_OBSERVABLE", expr="0")
    elif kind == "noise":
        c.add_gate("N1", 0, noise_channel="d", prob=0.3)
        c.add_gate("N2", 0, 1, prob=0.2)
    return c

CALLS = {
    "detectors": lambda c: Program(c).sample_detectors(5),
    "detectors, many": lambda c: Program(c).sample_detectors(3000),
    "detectors, chunks": lambda c: Program(c).sample_detectors(100, chunk_size=7),
    "detectors, packed": lambda c: Program(c).sample_detectors(5, bit_packed=c.dimension == 2),
    "detectors, iterated": lambda c: list(Program(c).iter_detectors(10, chunk_size=3)),
    "measurements, iterated": lambda c: list(Program(c).iter_measurements(10, chunk_size=3)),
    "measurements": lambda c: Program(c).sample_measurements(5),
    "one shot": lambda c: Program(c).simulate(shots=1),
    "shots": lambda c: Program(c).simulate(shots=5),
    "model": DetectorErrorModel.from_circuit,
    "model, not merged": lambda c: DetectorErrorModel.from_circuit(c, merge=False),
    "model, sampled": lambda c: DetectorErrorModel.from_circuit(c).sample(5, seed=1),
}

def plain(x):
    if isinstance(x, np.ndarray):
        return x.shape, str(x.dtype), x.tolist()
    if isinstance(x, (tuple, list)):
        return [plain(y) for y in x]
    return str(x)

kind, q, names = sys.argv[1], int(sys.argv[2]), sys.argv[3].split(";")
assert sdim.__file__ == sys.argv[4]
first = [plain(CALLS[name](build(kind, q))) for name in names]
Circuit(1, 2).add_gate("X", 0)
for name, value in zip(names, first):
    assert plain(CALLS[name](build(kind, q))) == value, name
    print(name, value)
"""
CALLS = ("detectors", "detectors, many", "detectors, chunks", "detectors, packed", "detectors, iterated",
         "measurements, iterated", "measurements", "one shot", "shots", "model",
         "model, not merged", "model, sampled")


def started(folder, events, code, *arguments):
    """What a new process prints."""
    env = dict(os.environ)
    # The package under test, wherever it is, and not one in the working directory.
    env["PYTHONPATH"] = os.pathsep.join([str(Path(sdim.__file__).parents[1]), *filter(None, [env.get("PYTHONPATH")])])
    out = subprocess.run([sys.executable, "-c", switched(events == "1") + code, *arguments], env=env, cwd=folder, capture_output=True, text=True, timeout=600)
    assert out.returncode == 0, (out.returncode, out.stderr[-2000:])
    return out.stdout


def run(folder, kind, q, names, events):
    return started(folder, events, FIRST, kind, str(q), names, sdim.__file__)


@pytest.mark.parametrize("name", CALLS)
def test_an_empty_circuit(name, tmp_path):
    # Whatever the first call is, and with the same result as without the forward frame sampler: there is nothing to draw.
    assert run(tmp_path, "empty", 2, name, "1") == run(tmp_path, "empty", 2, name, "0")


@pytest.mark.parametrize("kind, q", [("empty", 3), ("annotations", 2), ("annotations", 3), ("noise", 2), ("noise", 3)])
def test_circuits_without_gates(kind, q, tmp_path):
    assert run(tmp_path, kind, q, ";".join(CALLS), "1") == run(tmp_path, kind, q, ";".join(CALLS), "0")


READ = """
import pickle, sys
import sdim
from sdim import Program
from sdim.circuit_io import read_circuit

assert sdim.__file__ == sys.argv[3]
if sys.argv[1] == "pickle":
    with open(sys.argv[2], "rb") as file:
        circuit = pickle.load(file)
else:
    circuit = read_circuit(sys.argv[2])
import random
import numpy as np
np.random.seed(1), random.seed(1)
detectors, observables = Program(circuit).sample_detectors(300)
print(detectors.tolist(), observables.tolist(), Program(circuit).sample_measurements(300).tolist())
"""


@pytest.mark.parametrize("empty", [True, False])
@pytest.mark.parametrize("how", ["pickle", "file"])
def test_a_circuit_that_the_process_did_not_build(how, empty, tmp_path):
    circuit = Circuit(2, 3)
    if not empty:
        circuit.add_gate("H", 0)
        circuit.add_gate("CNOT", 0, 1)
        circuit.add_gate("N1", 1, noise_channel="d", prob=0.3)
        circuit.add_gate("M", [0, 1])
        circuit.add_gate("DETECTOR", expr="rec[-1] + 2*rec[-2]")
    path = tmp_path / "circuit"
    if how == "pickle":
        path.write_bytes(pickle.dumps(circuit))
    else:
        write_circuit(circuit, str(path))
    printed = {events: started(tmp_path, events, READ, how, str(path), sdim.__file__) for events in ("1", "0")}
    for events, out in printed.items():     # here the same circuit is built in the process
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(_streams, "EVENTS", events == "1")
            np.random.seed(1), random.seed(1)
            detectors, observables = Program(circuit).sample_detectors(300)
            assert out == f"{detectors.tolist()} {observables.tolist()} {Program(circuit).sample_measurements(300).tolist()}\n"
