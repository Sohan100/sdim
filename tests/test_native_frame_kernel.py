"""
The native frame kernel gives the records of the numba one, and with sdim._native no first call of
a route loads numba.
"""
import os
import random
import subprocess
import sys

import numpy as np
import pytest

import sdim
from sdim import Circuit, Program, _backend
from sdim.program import _run_frame

from .test_native_text import QS

pytestmark = pytest.mark.skipif(_backend._native() is None, reason="needs sdim._native")


def _circuit(q, seed, n=5, ops=60):
    rng = random.Random(seed)
    c = Circuit(n, q)
    records = 0
    names = ["H", "H_INV", "P", "P_INV", "CNOT", "CNOT_INV", "CZ", "CZ_INV", "SWAP", "M", "M_X", "RESET", "MR",
             "N1", "N2", "MUL"]
    for _ in range(ops):
        name = rng.choice(names)
        a, b = rng.sample(range(n), 2)
        if name in ("CNOT", "CNOT_INV", "CZ", "CZ_INV", "SWAP"):
            c.add_gate(name, a, b)
        elif name == "N1":
            kind = rng.choice(["d", "f", "p", "probs", "star", "always"])
            if kind == "probs":
                c.add_gate("N1", a, pauli_probs={(1, 0): 0.2, (1, q - 1): 0.1})
            elif kind == "star":
                c.add_gate("N1", a, pauli_probs={"X*": 0.2, "Z*": 0.1})
            else:
                c.add_gate("N1", a, noise_channel="d" if kind == "always" else kind,
                           prob=1.0 if kind == "always" else 0.3)
        elif name == "N2":
            c.add_gate("N2", a, b, prob=0.2)
        elif name == "MUL":
            c.add_gate("MUL", a, scalar=rng.randrange(1, q))
        else:
            c.add_gate(name, a)
            records += name in ("M", "M_X", "MR")
    c.add_gate("M", list(range(n)))
    c.add_gate("DETECTOR", expr="rec[-1] - rec[-2]" if q > 2 else "rec[-1] + rec[-2]")
    return c


def _flat(results):
    """simulate's return value, whose shape depends on the shots and the detectors, as plain values."""
    if isinstance(results, (list, tuple)):
        return [_flat(item) for item in results]
    if isinstance(results, dict):
        return [(key, _flat(value)) for key, value in results.items()]
    if isinstance(results, np.ndarray):
        return str(results.dtype), results.tolist()
    if hasattr(results, "measurement_value"):
        return results.deterministic, int(results.measurement_value)
    return results


def _results(c, shots):
    np.random.seed(5)
    random.seed(5)
    measured = Program(c).sample_measurements(shots)
    simulated = Program(c).simulate(shots=shots)
    values = _flat(simulated)
    return measured.tobytes(), str(measured.dtype), values, np.random.get_state()[1].tobytes()


@pytest.mark.parametrize("q", QS)
def test_sampled_noise(q):
    for seed in range(8):
        c = _circuit(q, seed)
        shots = [1, 7, 70, 5000][seed % 4] if seed < 7 else 3
        native = _results(c, shots)
        with _backend._without_native():
            numba = _results(c, shots)
        assert native == numba, seed


@pytest.mark.parametrize("q", QS)
def test_injected_noise(q):
    c = _circuit(q, 3)
    shots = 40
    ir, _, info = Program._build_ir([c], shots)
    reference = np.zeros((c.num_qudits, 200), dtype=np.int64)
    noise = np.random.default_rng(q).integers(-2 * q, 2 * q, size=(200, shots, 4))

    def run():
        np.random.seed(2)
        out = _run_frame(ir, reference, c.num_qudits, q, shots, noise, info, None)
        return out.records.tobytes()

    native = run()
    with _backend._without_native():
        assert run() == native


_ROUTES = """
import sys
import sdim
from sdim import Circuit, Program
from sdim.dem import DetectorErrorModel
for q in (2, 3, 5, 65537):
    c = Circuit(3, q)
    c.add_gate("H", 0); c.add_gate("CNOT", 0, 1); c.add_gate("CNOT", 1, 2)
    c.add_gate("N1", 0, noise_channel="f", prob=0.01)
    c.add_gate("N2", 1, 2, prob=0.01)
    c.add_gate("M", [0, 1, 2])
    c.add_gate("DETECTOR", expr="rec[0] - rec[1]" if q > 2 else "rec[0] + rec[1]")
    Program(c).sample_measurements(16)
    Program(c).sample_measurements(1, method="tableau")
    Program(c).simulate(shots=16)
    Program(c).sample_detectors(16)
    model = DetectorErrorModel.from_circuit(c)
    str(model)
    model.sample(16)
    model.compile_sampler(seed=1).sample(16)
    print(q, "numba" in sys.modules)
"""


def test_first_calls_leave_numba_unimported():
    root = os.path.dirname(os.path.dirname(os.path.abspath(sdim.__file__)))
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(
        [root] + [p for p in [os.environ.get("PYTHONPATH")] if p]))
    out = subprocess.run([sys.executable, "-c", _ROUTES], env=env, capture_output=True, text=True, timeout=600)
    assert out.returncode == 0, out.stderr
    assert out.stdout.splitlines() == [f"{q} False" for q in (2, 3, 5, 65537)]


# Seeded outputs of every route in a new process, where nothing has loaded numba: at q = 3 the small calls
# then take the unpacked kernel.  Printed as hashes, with whether numba got loaded on the last line.
_SEEDED = """
import hashlib, random, sys
import numpy as np
from sdim import Circuit, Program

def digest(value):
    if isinstance(value, np.ndarray):
        value = (str(value.dtype), value.shape, value.tobytes())
    elif isinstance(value, dict):
        value = [(key, digest(item)) for key, item in value.items()]
    elif isinstance(value, (list, tuple)):
        value = [digest(item) for item in value]
    elif hasattr(value, "measurement_value"):
        value = (value.deterministic, int(value.measurement_value))
    elif hasattr(value, "x_block"):
        value = [digest(getattr(value, name)) for name in sorted(vars(value)) if name.endswith(("_block", "_vector"))]
    return hashlib.sha256(repr(value).encode()).hexdigest()

def circuit(q):
    c = Circuit(4, q)
    for i in range(3):
        c.add_gate("H", i)
        c.add_gate("CNOT", i, i + 1)
    c.add_gate("P", 1)
    c.add_gate("N1", 0, noise_channel="d", prob=0.2)
    c.add_gate("N2", 1, 2, prob=0.2)
    c.add_gate("MR", [0, 1])
    c.add_gate("H", 0)
    c.add_gate("CZ", 0, 2)
    c.add_gate("M_X", 0)
    c.add_gate("M", [1, 2, 3])
    c.add_gate("DETECTOR", expr="rec[-1] - rec[-2]" if q > 2 else "rec[-1] + rec[-2]")
    return c

for q in (2, 3, 5, 65537, 2147483629):
    random.seed(3)
    np.random.seed(3)
    out = []
    for shots in (1, 70, 2000):
        out.append(digest(Program(circuit(q)).sample_measurements(shots)))
        out.append(digest(Program(circuit(q)).sample_detectors(shots)))
        out.append(digest(list(Program(circuit(q)).iter_measurements(shots, chunk_size=64))))
    program = Program(circuit(q))
    out.append(digest(program.simulate(shots=3)))
    out.append(digest(program.stabilizer_tableau))
    out.append(digest(Program(circuit(q)).sample_measurements(2, method="tableau")))
    print(q, digest(out), digest(np.random.get_state()[1]), digest(random.getstate()))
print("numba" in sys.modules)
"""


def test_seeded_outputs_of_new_processes():
    root = os.path.dirname(os.path.dirname(os.path.abspath(sdim.__file__)))
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(
        [root] + [p for p in [os.environ.get("PYTHONPATH")] if p]))
    env.pop("SDIM_NO_NATIVE", None)
    runs = []
    # The kernel's AVX2 version where the CPU has it, its baseline one, and numba's.
    env.pop("SDIM_NATIVE_ISA", None)
    for extra in ({}, {"SDIM_NATIVE_ISA": _backend._native().supported_isas()[0]}, {"SDIM_NO_NATIVE": "1"}):
        out = subprocess.run([sys.executable, "-c", _SEEDED], env=dict(env, **extra), capture_output=True, text=True,
                             timeout=900)
        assert out.returncode == 0, out.stderr
        runs.append(out.stdout.splitlines())
    assert [run[-1] for run in runs] == ["False", "False", "True"]
    assert runs[0][:-1] == runs[1][:-1] == runs[2][:-1]
