"""Compare the memory, time and corrections of the opt-in window retries.

Run one cell per fresh process on Linux. Use the same arguments and seed for
each strategy. The first and warm calls include any rebuilding on a retry.
Peak RSS includes setup and input, and is read before building the reference.
Use --check for just a correctness check without timing.

    python benchmarks/bench_window_retries.py rails direct --dimension 3 --buffer 1
    python benchmarks/bench_window_retries.py rails left --dimension 3 --buffer 1
    python benchmarks/bench_window_retries.py pair left --rounds 4096 --shots 16
    python benchmarks/bench_window_retries.py surface direct --distance 7 --buffer 7
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench_window_decoding import Decoder, Memory, Rounds, WindowDecoder  # noqa: E402


def rails(args):
    """Two chains with a single bridge near the end, without boundary detectors."""
    n, q = args.rounds + 1, args.dimension
    gap = args.buffer + args.extra
    short = min(n, 2 * gap + 9)
    if short < 2 * gap + 5:
        raise ValueError("increase rounds to put the bridge after the repeating middle")
    weight = math.log((1 - args.p) / args.p)
    items = [(weight, [{i: 1, i + 2: q - 1}]) for i in range(2 * short - 2)]
    bridge = 2 * (short - 1 - gap)
    items.append((weight, [{bridge: 1, bridge + 1: q - 1, 2 * short: 1}]))
    graph = Rounds(items, (2, 2, 2), 2 * short)
    rows = np.zeros((args.shots, 2 * n), dtype=np.int64)
    if args.code == "pair":
        # A deliberately forced crossing. Never count it as a random-fault sample.
        rows[:, -2:] = [1, q - 1]
        return graph, rows, np.ones((len(rows), 1), dtype=np.int64)
    rng = np.random.default_rng(args.seed)

    def faults(shape):
        return (rng.random(shape) < args.p) * rng.integers(1, q, size=shape)

    along = faults((len(rows), 2 * n - 2))
    rows[:, :-2] += along
    rows[:, 2:] -= along
    across = faults((len(rows), 1))
    start = 2 * (n - 1 - gap)
    rows[:, start:start + 2] += across * np.array([1, -1])
    return graph, rows % q, across


def run(args):
    if not args.check:
        import resource

    memory = Memory(args.distance, args.dimension, args.p)
    compiled = Decoder.create("pymatching").compile_decoder_for_dem(memory.short)
    graph = None
    if args.code == "surface":
        rows, observed = memory.sample(args.rounds + 1, args.shots, args.seed)
    else:
        graph, rows, observed = rails(args)
    decoder = WindowDecoder(compiled, memory.layout if graph is None else graph.layout,
                            args.commit, args.buffer, graph=graph,
                            retry_unmatched={"off": False, "direct": True, "left": "left"}[args.mode])
    stats = vars(args).copy()
    if args.check:
        actual = decoder.decode_shots(rows)
    else:
        before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        start = time.perf_counter()
        actual = decoder.decode_shots(rows)
        first = time.perf_counter() - start
        times = []
        for _ in range(3):
            start = time.perf_counter()
            again = decoder.decode_shots(rows)
            times.append(time.perf_counter() - start)
            np.testing.assert_array_equal(again, actual)
        stats.update(first_s=first, warm_s=float(np.median(times)), before_kib=before,
                     peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    expected = decoder.whole(args.rounds + 1).decode_shots(rows)
    stats.update(retried=decoder.last_retries, whole_retries=decoder.last_whole_retries,
                 different=int((actual != expected).any(axis=1).sum()),
                 errors=int((actual != observed).any(axis=1).sum()),
                 whole_errors=int((expected != observed).any(axis=1).sum()))
    print(json.dumps(stats, sort_keys=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("code", choices=["rails", "pair", "surface"])
    parser.add_argument("mode", choices=["direct", "left", "off"])
    parser.add_argument("--rounds", type=int, default=40)
    parser.add_argument("--shots", type=int, default=1024)
    parser.add_argument("--dimension", type=int, default=2)
    parser.add_argument("--distance", type=int, default=3)
    parser.add_argument("--p", type=float, default=0.02)
    parser.add_argument("--commit", type=int, default=1)
    parser.add_argument("--buffer", type=int, default=1)
    parser.add_argument("--extra", type=int, default=4)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--check", action="store_true")
    run(parser.parse_args())
