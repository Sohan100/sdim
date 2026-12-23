"""
Noiseless measurement records at odd prime q, for lagsim and sdim.

lagsim takes no noise, no detectors and no T gates, so it has cells of its own: the measurement
record of a Clifford circuit. A circuit here is (number of qudits, q, ops), with ops of
("H", a), ("H_INV", a), ("P", a), ("CX", a, b), ("CX_INV", a, b), ("M", a) and ("R", a).
"""

from __future__ import annotations

import importlib.util
import random
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def surface(d_code: int, q: int):
    """The noiseless rotated surface-code memory of `benchmarks/compare/circuits.py`, d rounds."""
    spec = importlib.util.spec_from_file_location("sdim_compare_circuits", ROOT / "benchmarks/compare/circuits.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    ir = module.build(module.Spec("surface", d_code, d=q, noise="none"))
    ops = []
    for o in ir.ops:
        if o.name in ("DETECTOR", "OBSERVABLE", "TICK"):
            continue
        w = 2 if o.name.startswith("CX") else 1
        ops += [(o.name, *o.targets[i:i + w]) for i in range(0, len(o.targets), w)]
    return ir.num_qudits, q, ops


def random_circuit(n: int, q: int, gates: int, seed: int, *, mid: int = 0):
    """Random H, P and CX, `mid` measurements among them, and every qudit measured at the end."""
    rng = random.Random(seed)
    at = set(rng.sample(range(gates), mid))
    ops = [("H", a) for a in range(n)]
    for i in range(gates):
        name = rng.choice(["H", "P", "CX"])
        ops.append(("CX", *rng.sample(range(n), 2)) if name == "CX" else (name, rng.randrange(n)))
        if i in at:
            ops.append(("M", rng.randrange(n)))
    return n, q, ops + [("M", a) for a in range(n)]


RECORD_CIRCUITS = {
    "surface_d3_q3": lambda: surface(3, 3),
    "surface_d5_q3": lambda: surface(5, 3),
    "surface_d11_q3": lambda: surface(11, 3),
    "surface_d11_q65537": lambda: surface(11, 65537),
    "random_n50_q5": lambda: random_circuit(50, 5, 1000, seed=5),
}


class Lagsim:
    name = "lagsim"

    def __init__(self, seed=1):
        from lagsim import AffFrame
        self.AffFrame, self.rng = AffFrame, np.random.default_rng(seed)

    def versions(self):
        from importlib.metadata import version
        return {"lagsim": version("lagsim"), "numpy": np.__version__, "isa": "NumPy's own dispatch"}

    def compile(self, circuit):
        return circuit

    def sample(self, circuit, shots):
        n, q, ops = circuit
        frame = self.AffFrame(q, n, shots, rng=self.rng)
        records = []
        for op in ops:
            name = op[0]
            if name == "H":
                frame.h(op[1])
            elif name == "H_INV":
                frame.h(op[1])
                frame.h(op[1])
                frame.h(op[1])
            elif name == "P":
                frame.s(op[1])
            elif name == "CX":
                frame.c(op[1], op[2])
            elif name == "CX_INV":
                frame.c_a(-1, op[1], op[2])
            elif name == "M":
                records.append(frame.m(op[1], self.rng))
            else:
                frame.x_a(-frame.m(op[1], self.rng), op[1])
        return np.array(records).T


class SdimRecords:
    name = "sdim"
    method = None

    def __init__(self, seed=1):
        import sdim
        self.sdim = sdim
        np.random.seed(seed)
        random.seed(seed)

    def versions(self):
        import os
        import subprocess

        import sdim._backend as backend
        root = os.path.dirname(os.path.dirname(self.sdim.__file__))
        commit = subprocess.run(["git", "-C", root, "rev-parse", "--short=12", "HEAD"],
                                capture_output=True, text=True).stdout.strip()
        return {"commit": commit, "isa": backend.native_isa()}

    def compile(self, circuit):
        n, q, ops = circuit
        built = self.sdim.Circuit(n, q)
        for op in ops:
            name = {"CX": "CNOT", "CX_INV": "CNOT_INV", "R": "RESET"}.get(op[0], op[0])
            built.add_gate(name, *op[1:])
        return self.sdim.Program(built)

    def sample(self, program, shots):
        return np.asarray(program.sample_measurements(shots, dtype="auto", **({"method": self.method} if self.method else {}))).reshape(shots, -1)


class SdimPhaseSpace(SdimRecords):
    name = "sdim_phase_space"
    method = "phase_space"


RECORD_ADAPTERS = {a.name: a for a in (Lagsim, SdimRecords, SdimPhaseSpace)}
