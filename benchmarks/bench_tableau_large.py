"""
One noiseless q = 2 tableau shot against Stim's TableauSimulator, from 20 to 30,000 qubits.

Every call runs a circuit that ran once before. The circuits are, on n qubits,

    scrambled   20 layers of H, S and CX on random qubits, then every qubit is measured
    shallow     3 such layers, then every qubit is measured
    layers      20 such layers with a random tenth of the qubits measured after each, then every qubit
    many        20 such layers, then 1,000 measurements of random qubits, one after the other
    surface     3 rounds of a rotated surface-code memory (n is the nearest size)

Columns: `sample_measurements(1, method="tableau")` on a kept Program, the kernel alone, the shot on
rows that also ends with the tableau (up to --rows qubits), and Stim, in milliseconds, medians.

A shot costs O(n / 64) words per gate and per deterministic measurement and at most O(n^2 / 64) per
random one, and n^2 / 2 bytes of memory. The largest scrambled cells take minutes with Stim.

Usage:
    python benchmarks/bench_tableau_large.py [--circuits shallow surface] [--sizes 100 1000] [--rows 1000] [--no-stim]
"""

from __future__ import annotations

import argparse
import os
import random
import statistics
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import stim  # noqa: E402

from sdim import Circuit, Program, _backend  # noqa: E402
from sdim.program import _open_store, _records_needed_cached  # noqa: E402

NAMES = {"H": "H", "S": "P", "CX": "CNOT", "M": "M", "R": "RESET"}


def make(family: str, n: int) -> stim.Circuit:
    out = stim.Circuit()
    if family == "surface":
        d = max(3, int((n / 2) ** 0.5) | 1)
        for i in stim.Circuit.generated("surface_code:rotated_memory_x", distance=d, rounds=3).flattened():
            targets = [t.value for t in i.targets_copy()] if i.name in ("RX", "R", "H", "CX", "MR", "MX", "M") else []
            for name in {"RX": ("R", "H"), "MR": ("M", "R"), "MX": ("H", "M")}.get(i.name, (i.name,)) if targets else ():
                out.append(name, targets)
        return out
    rng = random.Random(1)
    qubits = list(range(n))
    for _ in range(3 if family == "shallow" else 20):
        rng.shuffle(qubits)
        out.append("H", qubits[:n // 4])
        out.append("S", qubits[n // 4:n // 2])
        rng.shuffle(qubits)
        out.append("CX", qubits[:n // 2 * 2])
        if family == "layers":
            out.append("M", rng.sample(qubits, max(1, n // 10)))
    out.append("M", [rng.randrange(n) for _ in range(1000)] if family == "many" else range(n))
    return out


def to_sdim(circuit: stim.Circuit) -> Circuit:
    out = Circuit(circuit.num_qubits, 2)
    for i in circuit:
        targets = [t.value for t in i.targets_copy()]
        out.add_gate(NAMES[i.name], *((targets[::2], targets[1::2]) if i.name == "CX" else (targets,)))
    return out


def median_ms(call, budget: float) -> float:
    """The median of up to 25 calls, as many as fit in `budget` seconds but at least one."""
    times = []
    while not times or (len(times) < 25 and sum(times) < budget):
        start = time.perf_counter()
        call()
        times.append(time.perf_counter() - start)
    return 1e3 * statistics.median(times)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--circuits", nargs="+", default=["scrambled", "shallow", "layers", "many", "surface"])
    ap.add_argument("--sizes", nargs="+", type=int, default=[20, 50, 100, 300, 1000, 3000])
    ap.add_argument("--rows", type=int, default=1000)
    ap.add_argument("--budget", type=float, default=1.0, help="seconds per number")
    ap.add_argument("--no-stim", action="store_true")
    args = ap.parse_args()
    native = _backend._native()
    print("| circuit | qubits | sdim | kernel | rows | stim | stim / sdim |\n|---|---:|---:|---:|---:|---:|---:|")
    for family in args.circuits:
        for size in args.sizes:
            theirs = make(family, size)
            ours = to_sdim(theirs)
            n = ours.num_qudits
            program = Program(ours)
            random.seed(1)
            if n <= 3000:
                program.sample_measurements(1, method="tableau")
            ops = native.flat_ops(_open_store(ours), n, 2, _records_needed_cached)
            row = [median_ms(lambda: program.sample_measurements(1, method="tableau"), args.budget),
                   median_ms(lambda: native.flat_column_shot(ops, random.getrandbits), args.budget),
                   median_ms(lambda: native.flat_shot(ops, native.BitsShot(n), random.getrandbits), args.budget)
                   if n <= args.rows else None,
                   None if args.no_stim else
                   median_ms(lambda: stim.TableauSimulator(seed=1).do_circuit(theirs), args.budget)]
            cells = ["-" if v is None else f"{v:.3f}" for v in row]
            print(f"| {family} | {n} | " + " | ".join(cells) + " | "
                  + ("-" if row[3] is None else f"{row[3] / row[0]:.2f}") + " |", flush=True)


if __name__ == "__main__":
    main()
