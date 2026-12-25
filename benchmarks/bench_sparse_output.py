"""
What sparse detector rows cost, by route, on rotated surface codes of d rounds with depolarizing noise.

Each line of the output is one cell (route, d, p, q, shots) as JSON. The routes:

* ``sparse``: `CompiledDemSampler.sample_sparse`, on the stream that --chain chooses.
* ``dense``: `sample` and then `sdim.dem._sparsify`, split into the sampling, the dense buffer
  (allocating it and touching its pages) and the conversion.
* ``events``: the sparse rows of the event sampler, `sdim._sparse_events.SparseEventStream`,
  where the module exists.
* ``events-dense``: `EventStream.sample` and then `_sparsify`, split like ``dense``.

Times are in seconds per call, the median of the repeats, on a sampler that has made one call.
``peak_bytes`` is how far the resident size rose above its value before the call (Linux only).
Run one process at a time:

    python -P benchmarks/bench_sparse_output.py --routes sparse,dense --out none.jsonl
    python -P benchmarks/bench_sparse_output.py --chain --routes sparse,dense --out chain.jsonl
"""

from __future__ import annotations

import argparse
import ctypes
import gc
import json
import os
import statistics
import sys
import time

import numpy as np

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "compare"))
sys.path.append(os.path.join(sys.path[-1], "adapters"))

SEED = 2026
# Samplers draw whole blocks of shots and serve later calls from them, so one timed call shows either a draw or a copy.
# Sparse calls are timed in batches of this many shots, which every block and tile size divides, and divided by the calls.
BATCH = 4096


def build_dem(d: int, p: float, q: int):
    from circuits import Spec, build
    from sdim_adapter import to_sdim

    from sdim.dem import DetectorErrorModel

    circuit = to_sdim(build(Spec("surface", d, d=q, p=p)))
    return DetectorErrorModel.from_circuit(circuit)


def _status(field: str) -> int:
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith(field + ":"):
                return 1024 * int(line.split()[1])
    return 0


def peak_bytes(call) -> int | None:
    """How far the resident size rises above its value before `call`, or None where it can't be read."""
    gc.collect()
    try:
        ctypes.CDLL(None).malloc_trim(0)
        with open("/proc/self/clear_refs", "w") as f:
            f.write("5")
    except (OSError, AttributeError):
        return None
    before = _status("VmRSS")
    call()
    return max(0, _status("VmHWM") - before)


def timed(call, budget: float, most: int = 25) -> list:
    """The results of `call`, which returns a tuple of times, repeated within `budget` seconds (at least 3 times)."""
    out, start = [], time.perf_counter()
    while len(out) < 3 or (len(out) < most and time.perf_counter() - start < budget):
        out.append(call())
    return [statistics.median(column) for column in zip(*out)]


def _clock(call):
    t = time.perf_counter()
    result = call()
    return time.perf_counter() - t, result


def measure(route: str, dem, shots: int, budget: float) -> dict:
    from sdim import dem as dem_module

    q = dem.dimension
    dtype = dem_module._sample_dtype("auto", q)
    nd, no = dem.num_detectors, dem.num_observables
    if route in ("sparse", "dense"):
        sampler = dem.compile_sampler(SEED, dtype="auto")
        sampler.sample_sparse(1) if route == "sparse" else sampler.sample(1)
    elif route == "events-dense":
        from sdim._poisson_kernel import EventStream
        sampler = EventStream(dem, SEED)
        sampler.sample(1, dtype)
    else:
        from functools import partial

        from sdim._sparse_events import SparseEventStream
        made = SparseEventStream(dem, SEED)
        sampler = argparse.Namespace(sample_sparse=partial(made.sample_sparse, dtype=dtype))
        sampler.sample_sparse(1)
    row = {}
    if route in ("sparse", "events"):
        calls = max(1, BATCH // shots)

        def batch():
            for _ in range(calls):
                sampler.sample_sparse(shots)

        (row["total"],) = timed(lambda: (_clock(batch)[0] / calls,), budget)
        sparse, obs = sampler.sample_sparse(shots)
        row["entries"] = len(sparse.value)
        del sparse, obs
        row["peak_bytes"] = peak_bytes(lambda: sampler.sample_sparse(shots))
        return row

    def draw(det, obs):
        if route == "dense":
            sampler.sample_into(det, obs)
            return det, obs
        return sampler.sample(shots, dtype)

    def split():
        buffer_s = 0.0
        det = obs = None
        if route == "dense":
            t = time.perf_counter()
            det, obs = np.empty((shots, nd), dtype), np.empty((shots, no), dtype)
            det.fill(0)
            obs.fill(0)
            buffer_s = time.perf_counter() - t
        sample_s, (det, obs) = _clock(lambda: draw(det, obs))
        convert_s, _ = _clock(lambda: dem_module._sparsify(det))
        return sample_s, buffer_s, convert_s

    row["sample"], row["buffer"], row["convert"] = timed(split, budget)
    row["total"] = row["sample"] + row["buffer"] + row["convert"]

    def whole():
        det, obs = (np.empty((shots, nd), dtype), np.empty((shots, no), dtype)) if route == "dense" else (None, None)
        det, obs = draw(det, obs)
        sparse = dem_module._sparsify(det)
        row["entries"] = len(sparse.value)

    row["peak_bytes"] = peak_bytes(whole)
    return row


def main():
    def ints(text):
        return [int(x) for x in text.split(",")]

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--routes", default="sparse,dense")
    parser.add_argument("--d", type=ints, default=[3, 5, 7, 11, 21])
    parser.add_argument("--p", type=lambda t: [float(x) for x in t.split(",")], default=[1e-4, 1e-3, 1e-2])
    parser.add_argument("--q", type=ints, default=[2, 3, 5, 257, 65537])
    parser.add_argument("--shots", type=ints, default=[1, 64, 1024, 65536])
    parser.add_argument("--budget", type=float, default=0.3, help="seconds of repeats in a cell")
    parser.add_argument("--out", default="-")
    parser.add_argument("--chain", action="store_true", help="turn on the chain stream of the DEM samplers")
    args = parser.parse_args()
    from sdim import _backend
    import sdim.dem

    sdim.dem._CHAIN_STREAM = args.chain

    out = sys.stdout if args.out == "-" else open(args.out, "w")
    info = {"backend": _backend.report(), "chain": args.chain}
    print(json.dumps(info), file=out, flush=True)
    for q in args.q:
        for d in args.d:
            for p in args.p:
                dem = build_dem(d, p, q)
                for shots in args.shots:
                    for route in args.routes.split(","):
                        row = {"route": route, "d": d, "p": p, "q": q, "shots": shots,
                               "detectors": dem.num_detectors, **measure(route, dem, shots, args.budget)}
                        print(json.dumps(row), file=out, flush=True)


if __name__ == "__main__":
    main()
