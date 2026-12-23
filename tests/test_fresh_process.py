"""
The first call of a process on a circuit without operations, or with none that a sampler has to run.

The first gate that is added sets up the native extension for the circuit's store, so each case needs a process of its own.
"""
import os
import subprocess
import sys
from pathlib import Path

import pytest

import sdim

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
CALLS = ("detectors", "detectors, many", "detectors, chunks", "detectors, packed", "measurements", "one shot", "shots", "model",
         "model, not merged", "model, sampled")


def run(folder, kind, q, names, events):
    env = {**os.environ, "SDIM_FRAME_EVENTS": events}
    # The package under test, wherever it is, and not one in the working directory.
    env["PYTHONPATH"] = os.pathsep.join([str(Path(sdim.__file__).parents[1]), *filter(None, [env.get("PYTHONPATH")])])
    out = subprocess.run([sys.executable, "-c", FIRST, kind, str(q), names, sdim.__file__], env=env, cwd=folder,
                         capture_output=True, text=True, timeout=600)
    assert out.returncode == 0, (out.returncode, out.stderr[-2000:])
    return out.stdout


@pytest.mark.parametrize("name", CALLS)
def test_an_empty_circuit(name, tmp_path):
    # Whatever the first call is, and with the same result as without the forward frame sampler: there is nothing to draw.
    assert run(tmp_path, "empty", 2, name, "1") == run(tmp_path, "empty", 2, name, "0")


@pytest.mark.parametrize("kind, q", [("empty", 3), ("annotations", 2), ("annotations", 3), ("noise", 2), ("noise", 3)])
def test_circuits_without_gates(kind, q, tmp_path):
    assert run(tmp_path, kind, q, ";".join(CALLS), "1") == run(tmp_path, kind, q, ";".join(CALLS), "0")
