"""
The DEM sampler against the event sampler of `sdim._poisson_kernel`, which no public function uses yet.

    SDIM_NO_NATIVE=1 python benchmarks/bench_event_sampler.py
    SDIM_NO_NATIVE=1 python benchmarks/bench_event_sampler.py --cells surface:11:3:dep:0.001 --threads 4

A cell is FAMILY:DISTANCE:Q:NOISE:P, with the circuits of `benchmarks/compare/circuits.py`. Each cell runs twice
in fresh processes, with either sampler first, and gives the median time of --repeats calls in ns per shot:
bit-packed rows at q = 2, dtype="auto" otherwise. It also gives the time in ms of a new sampler with its first
shot. SDIM_NO_NATIVE=1 compares numba with numba. The exit status is 1 if the event sampler takes longer per
shot in any cell, in either order. The time of a new sampler does not count for the status.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "compare"))
sys.path.insert(0, os.path.join(HERE, "compare", "adapters"))

CELLS = ("surface:3:2:dep:0.00001", "surface:5:2:dep:0.001", "surface:11:2:dep:0.001", "surface:11:2:biased:0.001",
         "surface:21:2:dep:0.001", "repetition:81:2:dep:0.001", "surface:11:2:dep:0.01", "surface:5:3:dep:0.001",
         "surface:11:3:dep:0.001", "surface:11:3:biased:0.001", "surface:11:3:dep:0.01", "surface:11:5:dep:0.001",
         "repetition:81:3:dep:0.001", "surface:5:65537:dep:0.001", "surface:5:2147483629:dep:0.001",
         "surface:11:2147483629:dep:0.001")


def _median(call, repeats: int) -> float:
    call()
    times = []
    for _ in range(repeats):
        t = time.perf_counter()
        call()
        times.append(time.perf_counter() - t)
    return statistics.median(times)


def cell(name: str, order: str, threads: int, seconds: float, repeats: int) -> dict:
    from circuits import Spec, build
    from sdim_adapter import to_sdim

    from sdim import _backend
    from sdim._poisson_kernel import EventStream
    from sdim.dem import DetectorErrorModel
    family, distance, q, noise, p = name.split(":")
    spec = Spec(family, int(distance), d=int(q), p=float(p), noise=noise)
    dem = DetectorErrorModel.from_circuit(to_sdim(build(spec)))
    packed = q == "2"
    old, new = dem.compile_sampler(1, dtype="auto"), EventStream(dem, 1)
    draw = {"dem": lambda n: old.sample(n, bit_packed=packed), "events": lambda n: new.packed(n, threads)}
    first = {"dem": lambda: dem.compile_sampler(1, dtype="auto").sample(1, bit_packed=packed),
             "events": lambda: EventStream(dem, 1).packed(1, threads)}
    draw["dem"](1024)
    t = time.perf_counter()
    draw["dem"](4096)
    # Both samplers draw the same number of shots, a whole number of tiles.
    shots = 1024 * int(min(max(4 * seconds / (time.perf_counter() - t), 4), 256))
    out = {"backend": _backend.backend(), "shots": shots}
    for which in ("dem", "events") if order == "dem first" else ("events", "dem"):
        out[which] = 1e9 / shots * _median(lambda: draw[which](shots), repeats)
        out[which + " first shot"] = 1e3 * _median(first[which], repeats)
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cells", default=",".join(CELLS))
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--seconds", type=float, default=0.03, help="about the time of one call")
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--cell", nargs=2, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.cell:
        print(json.dumps(cell(*args.cell, args.threads, args.seconds, args.repeats)))
        return 0
    env = dict(os.environ, NUMBA_NUM_THREADS=str(args.threads))
    slower = 0
    print(f"{'cell':34}{'first':12}{'dem ns':>9}{'events ns':>11}{'ratio':>7}{'new: dem ms':>13}{'events ms':>11}")
    for name in args.cells.split(","):
        for order in ("dem first", "events first"):
            command = [sys.executable, os.path.abspath(__file__), "--cell", name, order, "--threads", str(args.threads),
                       "--seconds", str(args.seconds), "--repeats", str(args.repeats)]
            r = json.loads(subprocess.run(command, env=env, check=True, capture_output=True, text=True).stdout)
            slower += r["events"] > r["dem"]
            print(f"{name:34}{order[:-6]:12}{r['dem']:9.1f}{r['events']:11.1f}{r['dem'] / r['events']:7.2f}"
                  f"{r['dem first shot']:13.2f}{r['events first shot']:11.2f}", flush=True)
    print(f"slower in {slower} of {2 * len(args.cells.split(','))} runs")
    return 1 if slower else 0


if __name__ == "__main__":
    sys.exit(main())
