"""Compare peak resident memory of dense and streamed window decoding in fresh processes.

Run with the same installed packages as bench_window_decoding.py. The streaming case keeps
only the sampled blocks that overlap the current window. Both cases count the sampler and
decoder in the peak and check the same input, observables and predictions. This benchmark
uses the private window prototype, without a whole-graph retry.
"""

from __future__ import annotations

import argparse
from collections import deque
import hashlib
import json
from pathlib import Path
import subprocess
import sys


def _update(digest, a):
    import numpy as np

    digest.update(repr((a.shape, a.dtype.str)).encode())
    digest.update(np.ascontiguousarray(a))


class _Columns:
    """Read raw detector slices in order. A slice can overlap the preceding one."""

    ndim = 2

    def __init__(self, chunks, shots, width, dtype):
        self.shape = (shots, width)
        self.dtype = dtype
        self.chunks = iter(chunks)
        self.pieces = deque()
        self.start = self.stop = self.consumed = self.peak = 0

    def __getitem__(self, key):
        import numpy as np

        rows, cols = key
        start, stop = cols.start, cols.stop
        if (rows != slice(None) or cols.step is not None or not self.start <= start <= self.consumed
                or not start < stop <= self.shape[1]):
            raise ValueError("window input must advance through consecutive detector columns")
        self.start = start
        while self.pieces and self.pieces[0][1] <= start:
            self.pieces.popleft()
        while self.stop < stop:
            part = next(self.chunks, None)
            if part is None or part.dtype != self.dtype or part.ndim != 2 or part.shape[0] != self.shape[0]:
                raise ValueError("missing or incompatible detector columns")
            end = self.stop + part.shape[1]
            if not self.stop < end <= self.shape[1]:
                raise ValueError("invalid detector block width")
            self.pieces.append((self.stop, end, part))
            self.stop = end
        self.peak = max(self.peak, self.stop - self.pieces[0][0])
        parts = [part[:, max(0, start - a):stop - a] for a, _, part in self.pieces if a < stop]
        result = parts[0] if len(parts) == 1 else np.concatenate(parts, axis=1)
        self.consumed = max(self.consumed, stop)
        return result

    def finish(self):
        if self.consumed != self.shape[1] or next(self.chunks, None) is not None:
            raise ValueError("extra or unread detector columns")


def _finalized(memory, rounds, shots, seed, obs, digest):
    """Emit a column only after every mechanism that can affect it has contributed."""
    import numpy as np

    q = memory.short.dimension
    dtype = np.uint8 if q < 128 else np.int64
    overlap = np.empty((shots, 0), dtype=dtype)
    expected = 0
    for at, stop, fired, moved in memory._blocks(rounds, shots, seed):
        if (at != expected or not at < stop or fired.ndim != 2 or fired.shape[0] != shots
                or fired.shape[1] < max(stop - at, overlap.shape[1])):
            raise ValueError("inconsistent sampled block")
        expected = stop
        obs += moved
        n = overlap.shape[1]
        if n:
            fired[:, :n] = (overlap + fired[:, :n]) % q
        count = stop - at
        overlap = fired[:, count:].astype(dtype, copy=True)
        done = fired[:, :count].astype(dtype, copy=False)
        _update(digest, done)
        yield done
    if overlap.shape[1] or expected != memory.faults.start(rounds, rounds):
        raise ValueError("sampled columns do not cover the experiment")
    obs %= q


def _measure(mode, args):
    import resource

    import numpy as np
    from bench_window_decoding import BLOCK, Memory, decoder_of
    from sdim import _backend

    rounds = args.rounds[0] + 1
    m = Memory(args.distance, args.dimension, args.p)
    width = m.faults.start(rounds, rounds)
    shots = args.shots
    dtype = np.dtype(np.uint8 if args.dimension < 128 else np.int64)
    decoder = decoder_of(m, args.decoder, args.distance, 2 * args.distance)
    digest = hashlib.sha256(repr((shots, width, dtype.str)).encode())
    if mode == "dense":
        x, obs = m.sample(rounds, shots, args.seed)
        for begin in range(0, rounds, BLOCK):
            part = x[:, m.faults.start(begin, rounds):m.faults.start(min(rounds, begin + BLOCK), rounds)]
            _update(digest, part)
    else:
        obs = np.zeros((shots, m.short.num_observables), dtype=np.int64)
        chunks = _finalized(m, rounds, shots, args.seed, obs, digest)
        x = _Columns(chunks, shots, width, dtype)
    predicted = decoder.decode_shots(x)
    if mode == "stream":
        x.finish()
    if obs.shape != predicted.shape or predicted.shape != (shots, m.short.num_observables):
        raise ValueError("unexpected observable shape")
    if predicted.dtype != np.int64:
        raise ValueError("predictions must be int64")
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    observables, predictions = hashlib.sha256(), hashlib.sha256()
    _update(observables, obs)
    _update(predictions, predicted)
    return dict(peak_mib=peak / (2 ** 20 if sys.platform == "darwin" else 1024),
                columns=width if mode == "dense" else x.peak, detectors=digest.hexdigest(),
                observables=observables.hexdigest(),
                predictions=predictions.hexdigest(),
                backend=_backend.report(),
                samplers=len(m._samplers), graphs=len(decoder._windows),
                window=max(w.width for w in decoder._windows.values()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, nargs="+", default=[10000, 100000])
    parser.add_argument("--shots", type=int, default=200)
    parser.add_argument("--distance", type=int, default=3)
    parser.add_argument("--dimension", type=int, default=2)
    parser.add_argument("--decoder", choices=["pymatching", "union_find"], default="pymatching")
    parser.add_argument("--p", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--first", choices=["dense", "stream"], default="dense")
    parser.add_argument("--child", choices=["dense", "stream"], help=argparse.SUPPRESS)
    args = parser.parse_args()
    if sys.platform not in ("linux", "darwin"):
        parser.error("peak RSS measurement needs Linux or macOS")
    if args.shots < 1 or min(args.rounds) < 2:
        parser.error("use at least one shot and two memory rounds")
    if args.child:
        if len(args.rounds) != 1:
            parser.error("a child measures one round count")
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        print(json.dumps(_measure(args.child, args)))
        return
    cmd = [sys.executable, "-P", str(Path(__file__).resolve()), "--shots", str(args.shots), "--seed", str(args.seed),
           "--distance", str(args.distance), "--dimension", str(args.dimension), "--decoder", args.decoder,
           "--p", str(args.p)]
    print(f"{args.decoder}, d = {args.distance}, q = {args.dimension}, p = {args.p}, {args.shots} shots, "
          f"seed {args.seed}, commit {args.distance}, buffer {2 * args.distance}")
    print("| Rounds | Input | Peak RSS (MiB) | Buffered detector columns | Cached samplers | Cached graphs | Window width |")
    print("| --: | :-- | --: | --: | --: | --: | --: |")
    for r in args.rounds:
        rows = {}
        for mode in (("dense", "stream") if args.first == "dense" else ("stream", "dense")):
            output = subprocess.check_output(cmd + ["--rounds", str(r), "--child", mode], text=True)
            rows[mode] = json.loads(output)
        for field in ("backend", "detectors", "observables", "predictions"):
            if rows["dense"][field] != rows["stream"][field]:
                raise ValueError(f"{field} differ at {r} rounds")
        for mode, a in rows.items():
            print(f"| {r} | {mode} | {a['peak_mib']:.2f} | {a['columns']} | {a['samplers']} | "
                  f"{a['graphs']} | {a['window']} |", flush=True)


if __name__ == "__main__":
    main()
