"""Time sampling through prediction on identical q=2 streams, in both orders.

    python benchmarks/bench_matching_rows.py --shots 2048 rep-d9 rot-d5 rot-d11

Run on one core. The reference reproduces the worker's per-column sort. The
worker and sparse cases include drawing the rows, with the decoder already
compiled. Each comparison checks predictions and observables for every shot.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE / "compare"), str(HERE / "grid")]

from adapters.sdim_adapter import to_sdim  # noqa: E402
from cells import CIRCUITS  # noqa: E402
from circuits import Spec, build  # noqa: E402
from sdim.dem import DetectorErrorModel  # noqa: E402
from shepherd.decoder import Decoder  # noqa: E402
from shepherd.worker import decode_batch  # noqa: E402


def measure(name, shots, repeats):
    dem = DetectorErrorModel.from_circuit(to_sdim(build(Spec(**CIRCUITS[name]["spec"]))))

    def make(route):
        sampler = dem.compile_sampler(12345, dtype="auto")
        decoder = Decoder.create("pymatching").compile_decoder_for_dem(dem)

        def run():
            if route == "sparse":
                rows, obs = sampler.sample_sparse(shots)
                return decoder.decode_shots_sparse(*rows), obs
            rows, obs = sampler.sample(shots)
            if route == "worker":
                return decode_batch(decoder, rows, dem.num_observables), obs
            unique, back = np.unique(rows, axis=0, return_inverse=True)
            return decoder.decode_shots(unique)[back.reshape(-1)], obs

        return run

    routes = ["reference", "worker", "sparse"]
    calls = {key: make(key) for key in routes}
    for order in (routes, routes[::-1]):
        times = {key: [] for key in order}
        for _ in range(repeats + 1):
            results = {}
            for key in order:
                start = time.perf_counter_ns()
                results[key] = calls[key]()
                times[key].append((time.perf_counter_ns() - start) / shots)
            for key in routes[1:]:
                for actual, expected in zip(results[key], results["reference"]):
                    np.testing.assert_array_equal(actual, expected)
        print(json.dumps(dict(circuit=name, shots=shots, order=order,
                              ns_per_shot={k: statistics.median(v[1:]) for k, v in times.items()})), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shots", type=int, default=2048)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("names", nargs="*", default=["rep-d9", "rot-d3", "rot-d5", "rot-d11", "rot-d21"])
    args = parser.parse_args()
    if args.shots < 1 or args.repeats < 1:
        parser.error("shots and repeats must be positive")
    for name in args.names:
        if name not in CIRCUITS:
            parser.error(f"unknown circuit {name!r}")
        q = CIRCUITS[name]["spec"].get("d", 2)
        if q != 2:
            parser.error(f"this benchmark requires q=2, got q={q} for {name!r}")
    for name in args.names:
        measure(name, args.shots, args.repeats)
