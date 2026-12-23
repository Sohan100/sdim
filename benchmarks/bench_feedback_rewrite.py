"""
What the rewriting of sdim._feedback_rewrite costs a frame shot.

    taskset -c 1 python benchmarks/bench_feedback_rewrite.py [--quick]

The circuit is a rotated surface code memory with r = d rounds and depolarizing noise p = 0.001.
Each case is compared with the same circuit without feedback, which resets its ancillas with RESET.

1. resets: every ancilla is reset by feedback (M, then CNOT_INV rec on it).
2. one at a time: each ancilla is measured, reset by feedback, and then moves a data qudit by the
   record, before the next ancilla is measured.
3. all alive: every ancilla of a round is measured and reset, and then each moves a data qudit.

Times are per shot of sample_detectors with the frame simulator, the median of five calls after the
first one.  Pin the process to one core.
"""

import argparse
import statistics
import sys
import time
from pathlib import Path

sys.path[:0] = [str(Path(__file__).parent / "compare"), str(Path(__file__).parent / "compare" / "adapters")]
import circuits  # noqa: E402

from sdim import Circuit, Program  # noqa: E402
from sdim._feedback_rewrite import FeedbackProgram, rewrite  # noqa: E402


def memory(distance, q, case):
    """The circuit of a case, or the one without feedback for case None."""
    ir = circuits.build(circuits.Spec("surface", distance, q, noise="dep", p=0.001))
    lay = circuits.layout(ir.spec)
    ancillas = list(ir.ancillas[0])
    checks = list(lay.x_checks) + list(lay.z_checks)
    c = Circuit(ir.num_qudits, q)
    measured = False

    def move(record, k):
        c.add_gate("CNOT" if k >= len(lay.x_checks) else "CZ", f"rec[-{record}]", checks[k][0][0])

    for op in ir.ops:
        name, t = op.name, list(op.targets)
        if name == "R" and measured:
            continue                    # reset after M
        if name == "M" and t == ancillas:
            measured = True
            if case in ("one at a time", "all alive"):
                if case == "all alive":
                    c.add_gates("M", t)
                for i, a in enumerate(ancillas):
                    if case == "one at a time":
                        c.add_gate("M", a)
                    c.add_gate("CNOT_INV", "rec[-1]" if case == "one at a time" else f"rec[-{len(ancillas) - i}]", a)
                    if case == "one at a time":
                        move(1, i)
                if case == "all alive":
                    for i in range(len(ancillas)):
                        move(len(ancillas) - i, i)
            else:
                c.add_gates("M", t)
                for i, a in enumerate(ancillas):
                    if case == "resets":
                        c.add_gate("CNOT_INV", f"rec[-{len(ancillas) - i}]", a)
                    else:
                        c.add_gate("RESET", a)
        elif name in ("R", "M", "H", "H_INV"):
            c.add_gates({"R": "RESET"}.get(name, name), t)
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
            expr = " + ".join(f"{sign} * rec[{record}]" for record, sign in op.terms)
            c.add_gate("DETECTOR" if name == "DETECTOR" else "LOGICAL_OBSERVABLE", expr=expr)
    return c


def per_shot(program, shots):
    program.sample_detectors(shots)
    times = []
    for _ in range(5):
        start = time.perf_counter()
        program.sample_detectors(shots)
        times.append(time.perf_counter() - start)
    return statistics.median(times) / shots


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    shots = 1000 if args.quick else 20000
    print("| d | q | case | qudits | spare | without | with | ratio |\n|---|---|---|---|---|---|---|---|")
    for distance in (3,) if args.quick else (3, 5, 11):
        for q in (3, 11):
            plain = per_shot(Program(memory(distance, q, None)), shots)
            for case in ("resets", "one at a time", "all alive"):
                c = memory(distance, q, case)
                spare = rewrite(c).circuit.num_qudits - c.num_qudits
                t = per_shot(FeedbackProgram(c), shots)
                print(f"| {distance} | {q} | {case} | {c.num_qudits} | {spare} | {plain * 1e6:.2f} us | "
                      f"{t * 1e6:.2f} us | {t / plain:.2f} |", flush=True)


if __name__ == "__main__":
    main()
