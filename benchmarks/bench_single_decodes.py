"""
One shot, or a few, per call of `decode_shots`, against PyMatching's `decode_batch` on bit-packed rows of the same graph.

    PYTHONPATH=.:shepherd/src OMP_NUM_THREADS=1 python benchmarks/bench_single_decodes.py

Each row is one memory circuit at p = 0.001. The times are the best of --repeats passes over different sampled shots, in
microseconds per call. "first calls" is the mean of a fresh decoder's first 100 single shots, before "pymatching" has its
tables at q = 2. PyMatching decodes qubits only, so it has no time at q = 3.
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "compare", "adapters"), os.path.join(HERE, "compare")]

from circuits import Spec, build  # noqa: E402
from sdim_adapter import to_sdim  # noqa: E402

from sdim.dem import DetectorErrorModel  # noqa: E402
from shepherd.decoder import Decoder  # noqa: E402

CIRCUITS = {
    "surface d=3": dict(family="surface", L=3), "surface d=5": dict(family="surface", L=5),
    "surface d=11": dict(family="surface", L=11), "surface d=11 biased": dict(family="surface", L=11, noise="biased"),
    "repetition d=9": dict(family="repetition", L=9), "repetition d=81": dict(family="repetition", L=81),
}


def per_call(call, rows: list, repeats: int) -> float:
    best = float("inf")
    for _ in range(repeats):
        began = time.perf_counter()
        for row in rows:
            call(row)
        best = min(best, time.perf_counter() - began)
    return 1e6 * best / len(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--shots", type=int, default=4096)
    args = parser.parse_args()
    print("| circuit | q | decoder | first calls | 1 shot uint8 | int64 | 64 shots | PyMatching 1 shot | 64 shots |")
    print("|---|---|---|---|---|---|---|---|---|")
    for name, circuit in CIRCUITS.items():
        for q in (2, 3):
            dem = DetectorErrorModel.from_circuit(to_sdim(build(Spec(d=q, p=0.001, **circuit))))
            detections = np.asarray(dem.compile_sampler(seed=3).sample(args.shots)[0])
            small = np.ascontiguousarray(detections).astype(np.uint8)
            blocks = [small[i:i + 64] for i in range(0, args.shots, 64)]
            singles = min(512, args.shots)
            for decoder_name in ("pymatching", "union_find"):
                decoder = Decoder.create(decoder_name).compile_decoder_for_dem(dem)
                began = time.perf_counter()
                for i in range(100):
                    decoder.decode_shots(small[i:i + 1])
                first = 1e4 * (time.perf_counter() - began)
                many = np.tile(small, (max(1, (1 << 17) // args.shots), 1)) if q == 2 else small[:256]
                for _ in range(4):
                    decoder.decode_shots(many)
                times = [per_call(decoder.decode_shots, [row[None] for row in small[:singles].astype(dtype)], args.repeats)
                         for dtype in (np.uint8, np.int64)]
                times.append(per_call(decoder.decode_shots, blocks, args.repeats))
                other = "| |"
                if q == 2 and decoder_name == "pymatching":
                    matching = decoder._matching
                    packed = np.packbits(small[:, :matching.num_detectors], axis=1, bitorder="little")

                    def batch(rows, matching=matching):
                        return matching.decode_batch(rows, bit_packed_shots=True)

                    one = per_call(batch, [packed[i:i + 1] for i in range(singles)], args.repeats)
                    more = per_call(batch, [packed[i:i + 64] for i in range(0, args.shots, 64)], args.repeats)
                    other = f"| {one:.2f} | {more:.1f} |"
                print(f"| {name} | {q} | {decoder_name} | {first:.1f} | " + " | ".join(f"{t:.2f}" for t in times) + f" {other}",
                      flush=True)


if __name__ == "__main__":
    main()
