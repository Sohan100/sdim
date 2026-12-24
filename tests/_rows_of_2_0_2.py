"""
The rows of sdim 2.0.2 for fixed seeds, as SHA-256 of their values and of both global generators after each call.

`tests/testdata/rows_2_0_2.json` was written with the published wheel (`sdim==2.0.2` from PyPI) by

    python tests/_rows_of_2_0_2.py tests/testdata/rows_2_0_2.json

in an environment with that wheel. The file is not made again from a later version. `test_rows_of_2_0_2.py` runs the same
calls with the sdim of this tree.
"""

import hashlib
import json
import random
import sys

import numpy as np

from sdim import Circuit, Program
from sdim.dem import DetectorErrorModel

PRIMES = (2, 3, 5, 2147483629)


def memory(q: int, noise: float = 0.05) -> Circuit:
    """Two checks for three rounds, with random first outcomes, every kind of noise and a RESET."""
    circuit = Circuit(5, q)
    for a in (0, 2):
        circuit.add_gate("H", a)
    for r in range(3):
        for a in (0, 2, 4):
            circuit.add_gate("N1", a, noise_channel="d", prob=noise)
        for a in (0, 2):
            circuit.add_gate("CNOT", a, a + 1)
            circuit.add_gate("CNOT_INV", a + 2, a + 1)
            circuit.add_gate("N2", a, a + 1, prob=noise)
        for a in (1, 3):
            circuit.add_gate("N1", a, noise_channel="f", prob=noise)
            circuit.add_gate("M", a)
        for a in (1, 3):
            circuit.add_gate("RESET", a)
        if r:
            circuit.add_gate("DETECTOR", expr="rec[-2] - rec[-4]")
            circuit.add_gate("DETECTOR", expr="rec[-1] - rec[-3]")
    circuit.add_gate("P", 0)
    circuit.add_gate("M_X", 4)
    for a in (0, 2):
        circuit.add_gate("M", a)
    circuit.add_gate("LOGICAL_OBSERVABLE", expr="rec[-5] - rec[-7]")
    return circuit


def odd(q: int) -> Circuit:
    """The same with a constant and a product, which are not linear sums of records."""
    circuit = memory(q)
    circuit.add_gate("DETECTOR", expr="rec[-4] - rec[-6] + 1")
    circuit.add_gate("DETECTOR", expr="rec[-1] * rec[-2]")
    return circuit


def _values(results) -> list:
    """The outcomes of simulate, with their flags."""
    if hasattr(results, "measurement_value"):
        return [int(results.qudit_index), bool(results.deterministic), int(results.measurement_value)]
    return [_values(part) for part in results]


def _update(digest, out) -> None:
    if isinstance(out, np.ndarray):
        digest.update(f"{out.dtype.str}{out.shape}".encode())
        digest.update(np.ascontiguousarray(out).tobytes())
    elif isinstance(out, tuple):
        for part in out:
            _update(digest, part)
    else:
        digest.update(json.dumps(out).encode())


def calls(q: int) -> dict:
    """Each call by name."""
    def program(make=memory):
        return Program(make(q))

    def twice():
        one = program()
        return one.sample_detectors(70), one.sample_measurements(70), one.sample_detectors(5)

    def simulated(shots, make=memory):
        results, detectors = program(make).simulate(shots=shots, raw_detector_output=True)
        return _values(results), *detectors

    def chunks(method):
        return tuple(getattr(program(), method)(700, chunk_size=256))

    def compiled():
        sampler = DetectorErrorModel.from_circuit(memory(q)).compile_sampler(seed=9)
        return sampler.sample(300), sampler.sample(1), sampler.sample(3000)

    def fired():
        det, obs, lists = DetectorErrorModel.from_circuit(memory(q)).compile_sampler(seed=9).sample(300, return_fired=True)
        return det, obs, [np.asarray(row).tolist() for row in lists]

    def left():
        one = program()
        one.sample_detectors(20)
        return _values(one.measurement_results), one.stabilizer_tableau.phase_vector

    found = {}
    for shots in (1, 64, 5000):
        found[f"sample_detectors({shots})"] = lambda shots=shots: program().sample_detectors(shots)
        found[f"sample_measurements({shots})"] = lambda shots=shots: program().sample_measurements(shots)
        found[f"error model, sample({shots})"] = lambda shots=shots: DetectorErrorModel.from_circuit(memory(q)).sample(shots, 9)
    for shots in (2, 65, 501):
        found[f"simulate({shots})"] = lambda shots=shots: simulated(shots)
    found.update({
        "sample_detectors(300), auto": lambda: program().sample_detectors(300, dtype="auto"),
        "sample_detectors(300), odd": lambda: program(odd).sample_detectors(300),
        "sample_measurements(300), odd": lambda: program(odd).sample_measurements(300),
        "simulate(41), odd": lambda: simulated(41, odd),
        "several calls": twice,
        "iter_detectors": lambda: chunks("iter_detectors"),
        "iter_measurements": lambda: chunks("iter_measurements"),
        "method dem": lambda: program().sample_detectors(900, method="dem"),
        "method tableau": lambda: program().sample_measurements(12, method="tableau"),
        "simulate(1)": lambda: _values(program().simulate(1)),
        "simulate(3), tableau": lambda: _values(program().simulate(3, force_tableau=True)),
        "reference shot": left,
        "error model, fast": lambda: DetectorErrorModel.from_circuit(memory(q)).sample(3000, 9, fast=True),
        "compiled sampler": compiled,
        "fired lists": fired,
    })
    if q == 2:
        found["sample_detectors(5000), packed"] = lambda: program().sample_detectors(5000, bit_packed=True)
        found["sample_measurements(5000), packed"] = lambda: program().sample_measurements(5000, bit_packed=True)
    return found


def hashes(call) -> list:
    """The SHA-256 of what call() returns after fixed seeds, and that of both generators after it."""
    random.seed(1)
    np.random.seed(2)
    rows, states = hashlib.sha256(), hashlib.sha256()
    _update(rows, call())
    _, words, position, *_ = np.random.get_state()
    states.update(repr(random.getstate()).encode() + words.tobytes() + str(position).encode())
    return [rows.hexdigest(), states.hexdigest()]


if __name__ == "__main__":
    import sdim

    assert sdim.__version__ == "2.0.2", "this is not sdim 2.0.2"
    with open(sys.argv[1], "w", encoding="ascii") as file:
        json.dump({f"q={q} {name}": hashes(call) for q in PRIMES for name, call in calls(q).items()}, file, indent=0)
        file.write("\n")
