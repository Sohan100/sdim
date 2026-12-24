"""
Circuits with few operations for their width: a first call keeps the default tableau packed, so its memory is about
n^2 / 2 bytes and not the 32 n^2 of six int64 arrays, and gives what the gate-by-gate loop gives.
"""
import random
import subprocess
import sys

import numpy as np
import pytest

from sdim import Circuit, Program, _backend
from sdim.tableau import tableau_runner

native = _backend._native()
pytestmark = pytest.mark.skipif(native is None or not tableau_runner.JIT_ENABLED,
                                reason="needs the C++ extension and the JIT")
ARRAYS = ("x_block", "z_block", "phase_vector", "destab_x_block", "destab_z_block", "destab_phase_vector")


def short(q, n, seed):
    """At most 25 operations on n qudits, then two measurements."""
    rng = random.Random(seed)
    c = Circuit(n, q)
    for _ in range(rng.randint(0, 24)):
        gate = rng.choice(["H", "P", "X", "Z_INV", "CNOT", "CZ", "SWAP", "M", "M_X", "RESET", "N1", "N2"])
        a, b = rng.sample(range(n), 2)
        if gate == "N1":
            c.add_gate(gate, a, prob=0.4, noise_channel=rng.choice("dfp"))
        elif gate == "N2":
            c.add_gate(gate, a, b, prob=0.4)
        elif gate in ("CNOT", "CZ", "SWAP"):
            c.add_gate(gate, a, b)
        else:
            c.add_gate(gate, a)
    c.add_gate("M", [0, n - 1])
    return c


def outcome(circuit, seed, call):
    """What two calls of one Program return, with the results, the tableau and both generators after them."""
    random.seed(seed)
    np.random.seed(seed)
    p = Program(circuit)
    kind, count = call
    if kind == "simulate":
        rows = [repr(p.simulate(shots=count)) for _ in range(2)]
    else:
        rows = [p.sample_measurements(count, **({} if kind == "frames" else {"method": "tableau"})) for _ in range(2)]
        rows = [(r.dtype, r.shape, r.tobytes()) for r in rows]
    t = p.stabilizer_tableau
    tableau = [(getattr(t, name).dtype, getattr(t, name).tobytes()) for name in ARRAYS]
    return rows, repr(p.measurement_results), tableau, random.getstate(), repr(np.random.get_state())


@pytest.mark.parametrize("call", [("frames", 1), ("frames", 70), ("tableau", 1), ("tableau", 3), ("simulate", 1)])
@pytest.mark.parametrize("q", [2, 3, 5, 7, 65537, 2147483629])
def test_a_short_circuit_gives_what_the_gate_loop_gives(q, call, monkeypatch):
    for seed in range(12):
        n = (2, 3, 9, 65, 130, 300)[seed % 6]
        got = outcome(short(q, n, seed), seed, call)
        with monkeypatch.context() as m:
            m.setattr(tableau_runner, "_NATIVE_RUN", False)
            m.setattr(tableau_runner.TableauRunner, "compile", classmethod(lambda cls, *a, **k: None))
            assert got == outcome(short(q, n, seed), seed, call)


# A noisy tableau shot at odd q still makes the int64 tableau above 1,024 qudits.
@pytest.mark.parametrize("q, method", [(2, None), (3, None), (2147483629, None), (2, "tableau")])
def test_a_first_call_on_20000_qudits_stays_below_600_megabytes(q, method):
    pytest.importorskip("resource")
    code = f"""
import resource, sys
from sdim import Circuit, Program
import sdim.tableau.tableau_prime as tableau_prime
def refuse(n, d):
    raise AssertionError("made the int64 tableau")
tableau_prime.default_extended_tableau = refuse
c = Circuit(20000, {q})
c.add_gate("H", 0)
c.add_gate("CNOT", 0, 1)
c.add_gate("N1", [0, 1, 2], prob=0.01, noise_channel="d")
c.add_gate("M", [0, 1, 2])
unit = 1 if sys.platform == "darwin" else 1024
before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
rows = Program(c).sample_measurements(1{', method="tableau"' if method else ''})
print(rows.shape, (resource.getrusage(resource.RUSAGE_SELF).ru_maxrss - before) * unit)
"""
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout
    shape, _, used = out.rpartition(" ")
    assert shape == "(1, 3)" and int(used) < 600 * 10 ** 6
