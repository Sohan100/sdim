"""
What a warm `sample_measurements` call of sdim spends on its reference shot, and on the rest.

    python quickqudits_frames.py OUT.json

Memory circuits with resets (d rounds) and one-qudit depolarizing noise, p = 0.001. The program is
reused between calls. The functions that compute a call's reference outcomes are wrapped with a
timer and a counter, so a call's time splits into "reference" and "frames" (everything else).
"""

from __future__ import annotations

import functools
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "compare"))

import sdim.program as program_module  # noqa: E402
from circuits import Spec, build  # noqa: E402
from adapters.sdim_adapter import to_sdim  # noqa: E402

SPENT = {}


def timed(owner, name):
    plain = getattr(owner, name)

    @functools.wraps(plain)
    def wrapper(*args, **kwargs):
        start = time.perf_counter()
        out = plain(*args, **kwargs)
        row = SPENT.setdefault(name, [0, 0.0])
        row[0] += 1
        row[1] += time.perf_counter() - start
        return out

    setattr(owner, name, wrapper)


def median(values):
    return sorted(values)[len(values) // 2]


def main(out: str) -> None:
    timed(program_module.Program, "_simulate_tableau")
    timed(program_module.Program, "_replayed_reference")
    timed(program_module, "_affine_reference")
    rows = []
    for family in ("repetition", "surface"):
        for d in (3, 5, 11):
            for q in (5, 7, 4, 6, 9):
                ir = build(Spec(family, d, d=q, noise="dep1", p=0.001))
                circuit = to_sdim(ir)
                program = program_module.Program(circuit)
                for _ in range(3):
                    program.sample_measurements(1)
                slow = d == 11 and q in (4, 6, 9)
                for shots in (1, 1024, 100_000):
                    calls = []
                    for _ in range(3 if slow else 9):
                        SPENT.clear()
                        start = time.perf_counter()
                        program.sample_measurements(shots)
                        total = time.perf_counter() - start
                        reference = sum(v[1] for v in SPENT.values())
                        calls.append((total, reference, {k: v[0] for k, v in SPENT.items()}))
                    row = dict(code=family, d=d, q=q, qudits=ir.num_qudits, shots=shots, calls=len(calls),
                               total=median([c[0] for c in calls]), reference=median([c[1] for c in calls]),
                               frames=median([c[0] - c[1] for c in calls]), ran=calls[-1][2])
                    rows.append(row)
                    print(f"{family:10} d={d:<2} q={q} shots={shots:<6} total {row['total'] * 1e3:10.3f} ms  "
                          f"reference {row['reference'] * 1e3:10.3f}  frames {row['frames'] * 1e3:9.3f}  {row['ran']}",
                          flush=True)
                    with open(out, "w") as f:
                        json.dump(rows, f, indent=1)


if __name__ == "__main__":
    main(sys.argv[1])
