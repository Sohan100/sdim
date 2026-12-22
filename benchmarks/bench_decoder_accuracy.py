"""Compare Shepherd and independent PyMatching on identical q=2 shots.

    python benchmarks/bench_decoder_accuracy.py --shots 10000 --batch 1024 --seed 12345

Use the installed sdim and shepherd packages. Report the sdim backend on stderr.
Print one JSON line per full-grid decoding circuit, or pass circuit names to select a subset.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pymatching
import stim

BENCH = Path(__file__).resolve().parent
sys.path[:0] = [str(BENCH), str(BENCH / "compare")]

from adapters.sdim_adapter import to_sdim  # noqa: E402
from circuits import Spec, build, to_stim_text  # noqa: E402
from grid.cells import CIRCUITS, circuits_of  # noqa: E402
from sdim import _backend  # noqa: E402
from sdim.dem import DetectorErrorModel  # noqa: E402
from shepherd.decoder import Decoder  # noqa: E402

CASES = {
    name: Spec(**CIRCUITS[name]["spec"])
    for name in circuits_of("full")
    if "decode" in CIRCUITS[name]["steps"] and CIRCUITS[name]["spec"].get("d", 2) == 2
}


def compare(name, shots, batch, seed):
    # Both writers visit the same DETECTOR annotations in order and use logical Z at index 0.
    ir = build(CASES[name])
    dem = DetectorErrorModel.from_circuit(to_sdim(ir))
    model = stim.Circuit(to_stim_text(ir)).detector_error_model(decompose_errors=True)
    for m in (dem, model):
        if m.num_detectors != ir.num_detectors or m.num_observables != 1:
            raise ValueError(f"{name}: detector or logical observable count mismatch")

    shepherd = Decoder.create("pymatching").compile_decoder_for_dem(dem)
    matching = pymatching.Matching.from_detector_error_model(model)
    sampler = dem.compile_sampler(seed, dtype="auto")
    both = shepherd_only = pymatching_only = 0
    for start in range(0, shots, batch):
        n = min(batch, shots - start)
        dets, obs = sampler.sample(n)
        dets = np.ascontiguousarray(dets, dtype=np.uint8)
        a = shepherd.decode_shots(dets)
        b = matching.decode_batch(dets)
        if not a.shape == b.shape == obs.shape == (n, 1):
            raise ValueError(f"{name}: expected one logical bit per shot")
        fail_a, fail_b = a != obs, b != obs
        both += int(np.count_nonzero(fail_a & fail_b))
        shepherd_only += int(np.count_nonzero(fail_a & ~fail_b))
        pymatching_only += int(np.count_nonzero(fail_b & ~fail_a))

    # With one binary observable, exactly one decoder fails on every disagreement.
    s, p = both + shepherd_only, both + pymatching_only
    return dict(cell=name, shots=shots, batch=batch, seed=seed,
                shepherd_errors=s, shepherd_rate=s / shots,
                pymatching_errors=p, pymatching_rate=p / shots,
                both_errors=both, shepherd_only_errors=shepherd_only,
                pymatching_only_errors=pymatching_only,
                disagreements=shepherd_only + pymatching_only, no_worse=s <= p)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shots", type=int, default=10_000)
    parser.add_argument("--batch", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("names", nargs="*", help="default: " + ", ".join(CASES))
    args = parser.parse_args()
    if args.shots < 1 or args.batch < 1 or args.seed < 0:
        parser.error("shots and batch must be positive and seed nonnegative")
    for name in args.names:
        if name not in CASES:
            parser.error(f"unknown q=2 decoding circuit {name!r}, choose from {', '.join(CASES)}")
    print(_backend.report(), file=sys.stderr)
    for name in args.names or CASES:
        print(json.dumps(compare(name, args.shots, args.batch, args.seed)), flush=True)


if __name__ == "__main__":
    main()
