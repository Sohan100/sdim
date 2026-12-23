"""
Where the set-up of the frame sampler and of the error model spends its time.

Each call of the extension is timed by wrapping it, on a fresh circuit each time, and the medians are printed in ms.
A backward run of the frame sampler includes its 4,096 shots. Run it pinned to one core:

    taskset -c 1 python benchmarks/profile_backward.py
"""

from __future__ import annotations

import collections
import random
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "compare"))

import circuits  # noqa: E402
import numpy as np  # noqa: E402
from adapters.sdim_adapter import to_sdim  # noqa: E402

import sdim._native as native  # noqa: E402
from sdim import Program  # noqa: E402
from sdim.dem import DetectorErrorModel  # noqa: E402

CASES = {"d5": {"L": 5}, "d11": {"L": 11}, "d21": {"L": 21}, "d5-r1000": {"L": 5, "rounds": 1000}}
STEPS = {
    "forward, 1 shot": lambda c: Program(c).sample_detectors(1, dtype="auto"),
    "backward, 4096 shots": lambda c: Program(c).sample_detectors(4096, dtype="auto", bit_packed=True),
    "error model": DetectorErrorModel.from_circuit,
}
spent = collections.defaultdict(float)
inside = [False]


def timed(name, function):
    def call(*args, **kwargs):
        if inside[0]:
            return function(*args, **kwargs)
        inside[0] = True
        start = time.perf_counter()
        try:
            return function(*args, **kwargs)
        finally:
            spent[name] += time.perf_counter() - start
            inside[0] = False
    return call


def main():
    for name in dir(native):
        function = getattr(native, name)
        if callable(function) and not isinstance(function, type) and not name.startswith("__"):
            setattr(native, name, timed(name, function))
    for case, sizes in CASES.items():
        ops = circuits.build(circuits.Spec(family="surface", **sizes))
        print(case)
        for step, run in STEPS.items():
            totals, parts = [], []
            for _ in range(5):
                circuit = to_sdim(ops)
                random.seed(1)
                np.random.seed(1)
                spent.clear()
                start = time.perf_counter()
                run(circuit)
                totals.append(1e3 * (time.perf_counter() - start))
                parts.append(dict(spent))
            total = statistics.median(totals)
            names = {n for part in parts for n in part}
            rows = sorted(((1e3 * statistics.median(p.get(n, 0.0) for p in parts), n) for n in names), reverse=True)
            shown = ", ".join(f"{n} {t:.2f}" for t, n in rows if t > 0.01 * total)
            print(f"  {step}: {total:.2f}, outside the extension {total - sum(t for t, _ in rows):.2f}, {shown}")


if __name__ == "__main__":
    main()
