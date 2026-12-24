"""
Circuits with Paulis controlled by records on the phase space engine, against sdim.magic.

    taskset -c 1 python benchmarks/bench_phase_feedback.py [--quick]

The circuit is a rotated surface code memory with r = d rounds and depolarizing noise p = 0.001, in
which every ancilla is reset by feedback (M, then CNOT_INV rec on it) and the record of every Z
check moves one of its data qudits by X to that power.  It prints two tables.

1. Raw records.  The engine's method="phase_space" against one shot of the tableau.  The tableau
   refuses FEEDBACK, so its shot leaves those gates out.  A shot driven gate by gate with them in
   costs at least as much.
2. Detectors and the observable.  sdim.magic.compile_sampler, which samples them from the law of
   the faults and runs these circuits today, against the engine's records and the detectors
   computed from them.  sdim.magic gives no raw records of such a circuit.

Setup is the first call, a compile and 1 shot.  Each time per shot is the median of five calls after
the first one, at the given number of shots.  Pin the process to one core.
"""

import argparse
import statistics
import sys
import time
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).parent / "compare"), str(Path(__file__).parent / "compare" / "adapters")]
import circuits  # noqa: E402

from sdim import Circuit, Program, _backend, _phase_shots, magic  # noqa: E402

DIMENSIONS = (3, 11, 65537, 2147483629)


def feedback_memory(distance, q):
    """The sdim circuit and its MemoryCircuit."""
    ir = circuits.build(circuits.Spec("surface", distance, q, noise="dep", p=0.001))
    lay = circuits.layout(ir.spec)
    ancillas = list(ir.ancillas[0])
    c = Circuit(ir.num_qudits, q)
    measured_ancillas = False
    for op in ir.ops:
        name, t = op.name, list(op.targets)
        if name == "R" and measured_ancillas:
            continue                    # the feedback after M has reset them
        if name in ("R", "M", "H", "H_INV"):
            c.add_gates({"R": "RESET"}.get(name, name), t)
            if name == "M" and t == ancillas:
                measured_ancillas = True
                for i, a in enumerate(ancillas):
                    c.add_gate("CNOT_INV", f"rec[-{len(ancillas) - i}]", a)
                for i, terms in enumerate(lay.z_checks):
                    c.add_gate("CNOT", f"rec[-{len(ancillas) - i}]", terms[0][0])
        elif name in ("CX", "CX_INV"):
            c.add_gates({"CX": "CNOT", "CX_INV": "CNOT_INV"}[name], t[0::2], t[1::2])
        elif name == "DEP1":
            c.add_gates("N1", t, noise_channel="d", prob=op.args[0])
        elif name == "XERR":
            c.add_gates("N1", t, noise_channel="f", prob=op.args[0])
        elif name == "DEP2":
            for a, b in zip(t[0::2], t[1::2]):
                c.add_gate("N2", a, b, prob=op.args[0])
        elif name in ("DETECTOR", "OBSERVABLE"):
            # Records are absolute here, and both count M only.
            expr = " + ".join(f"{sign} * rec[{record}]" for record, sign in op.terms)
            c.add_gate("DETECTOR" if name == "DETECTOR" else "LOGICAL_OBSERVABLE", expr=expr)
    return c, ir


def detectors(ir, records, q):
    """The detector and observable values of the M records, one sparse sum per detector."""
    rows = [op.terms for op in ir.ops if op.name in ("DETECTOR", "OBSERVABLE")]
    out = np.empty((records.shape[0], len(rows)), dtype=np.int64)
    for k, terms in enumerate(rows):
        out[:, k] = records[:, [r for r, _ in terms]] @ np.array([s for _, s in terms]) % q
    return out


def records_route(c):
    program = _phase_shots.feedback_program(c)
    return lambda shots: program.sample_measurements(shots, method="phase_space")


def engine_route(c, ir, q):
    records = records_route(c)
    keep = np.array([op.name == "M" for op in c.operations if op.name in ("M", "RESET")])
    return lambda shots: detectors(ir, records(shots)[:, keep], q)


def tableau_route(c):
    plain = Circuit(c.num_qudits, c.dimension)
    plain.operations.extend(op for op in c.operations if op.name != "FEEDBACK")
    program = Program(plain)
    return lambda shots: program.sample_measurements(shots, method="tableau")


def today_route(c):
    sampler = magic.compile_sampler(c, seed=1)
    return lambda shots: sampler.sample(shots)


def timed(make, shots):
    start = time.perf_counter()
    sample = make()
    sample(1)
    setup = time.perf_counter() - start
    sample(shots)
    times = []
    for _ in range(5):
        start = time.perf_counter()
        sample(shots)
        times.append(time.perf_counter() - start)
    return setup, statistics.median(times) / shots


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--quick", action="store_true", help="d = 3 and 5 only")
    parser.add_argument("--shots", type=int, default=20000)
    args = parser.parse_args()
    print(_backend.report())
    # Imports and kernels, before the clock.
    warm, ir = feedback_memory(3, 3)
    engine_route(warm, ir, 3)(64)
    tableau_route(warm)(1)
    today_route(warm)(64)
    distances = (3, 5) if args.quick else (3, 5, 11)
    print("\n| d | q | tableau setup ms | engine setup ms | tableau us/shot | engine us/shot | speedup |"
          "\n|---|---|---|---|---|---|---|")
    for d in distances:
        for q in DIMENSIONS:
            c, _ = feedback_memory(d, q)
            new_setup, new = timed(lambda: records_route(c), args.shots)
            old_setup, old = timed(lambda: tableau_route(c), 1)
            print(f"| {d} | {q} | {old_setup * 1e3:.1f} | {new_setup * 1e3:.1f} | {old * 1e6:.0f} | {new * 1e6:.2f} "
                  f"| {old / new:.0f} |", flush=True)
    print("\n| d | q | magic setup ms | engine setup ms | magic us/shot | engine us/shot | magic is faster by |"
          "\n|---|---|---|---|---|---|---|")
    for d in distances:
        for q in DIMENSIONS:
            c, ir = feedback_memory(d, q)
            new_setup, new = timed(lambda: engine_route(c, ir, q), args.shots)
            old_setup, old = timed(lambda: today_route(c), args.shots)
            print(f"| {d} | {q} | {old_setup * 1e3:.1f} | {new_setup * 1e3:.1f} | {old * 1e6:.2f} | {new * 1e6:.2f} "
                  f"| {new / old:.0f} |", flush=True)


if __name__ == "__main__":
    main()
