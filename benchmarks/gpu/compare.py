"""
Compares the bytes of the event sampler on a GPU with those of the CPU, and times both.

    python benchmarks/gpu/compare.py --out result.txt

perlmutter.sh runs this on a node of Perlmutter. The exit status is 1 if a byte differs or a part fails. The times of a run
with --driver, which puts another library in place of the CUDA driver to test this program, mean nothing.
"""

import argparse
import hashlib
import os
import platform
import random
import statistics
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np

import sdim
from sdim import _backend, _gpu, _gpu_events
from sdim import _poisson_plan as rules
from sdim._codes import generated
from sdim._gpu_events import GpuEventStream
from sdim._poisson_build import build_plan
from sdim._poisson_kernel import EventStream
from sdim.dem import DetectorErrorModel, ErrorMechanism

SIZES = [10 ** k for k in range(3, 9)]
CASES = [(q, d) for d in (3, 11, 21, 31, 51) for q in (2, 3, 5, 257)]
CALL_BYTES = 1 << 32        # the most output of one call, so larger numbers of shots take several calls
# What the CPU gave on another machine, x86-64 with AVX-512.
EXPECTED = {"Random models": "c71c7160eb296c9a", "Surface codes": "00e9879094fec09c"}
LONGEST = 3.0               # seconds: a size that should take longer is left out


class Report:
    def __init__(self, path):
        self.file = open(path, "w", encoding="utf-8") if path else None
        self.failed = False

    def __call__(self, text=""):
        print(text, flush=True)
        if self.file:
            self.file.write(text + "\n")
            self.file.flush()


def surface(q, d, p=1e-3):
    circuit = generated("surface_code:rotated_memory_z", distance=d, rounds=d, dimension=q, after_clifford_depolarization=p,
                        before_round_data_depolarization=p, before_measure_flip_probability=p, after_reset_flip_probability=p)
    return DetectorErrorModel.from_circuit(circuit)


def random_model(q, width, mechanisms, seed):
    """Mechanisms of one to five generators, with probabilities 0 and 1 among them."""
    rng = random.Random(seed)
    out = []
    for _ in range(mechanisms):
        generators = [{t: rng.randrange(1, q) for t in rng.sample(range(width), rng.randint(1, 4))} for _ in range(rng.randint(1, 5))]
        out.append(ErrorMechanism(rng.choice((0.0, 1e-40, 0.001, 0.02, 0.3, 1.0)), generators))
    return DetectorErrorModel(q, width - 1, 1, out)


def output(q):
    """The smallest type of the values, and packed bits at q = 2."""
    return np.uint8 if q <= 256 else np.uint16 if q <= 65536 else np.uint32, q == 2


def compare(say, name, models, seeds, quick):
    """Draws calls that start and end inside tiles, and compares every byte. The digest is that of the CPU's bytes."""
    digest, calls, size, wrong = hashlib.sha256(), 0, 0, 0
    for q, dem in models:
        dtype, packed = output(q)
        plan = build_plan(dem)
        tile = plan.shots
        for seed in seeds:
            gpu, cpu = GpuEventStream(dem, seed, plan=plan), EventStream(dem, seed)
            for shots in (5 * tile + 3, 2 * tile, 40 * tile - 7):
                for a, b in zip(gpu.sample(shots, dtype, packed), cpu.sample(shots, dtype, packed), strict=True):
                    digest.update(b.tobytes())
                    size += b.nbytes
                    if a.dtype != b.dtype or a.shape != b.shape or not np.array_equal(a, b):
                        wrong += 1
                        if wrong <= 5:
                            say(f"  DIFFERENT: q={q}, seed {seed}, {shots} shots, {np.count_nonzero(a != b)} values of {b.size}")
                calls += 1
            gpu.close()
    say.failed |= wrong > 0
    say(f"{name}: {calls} calls, {size / 1e6:.0f} MB, {'EQUAL' if not wrong else f'{wrong} ARRAYS DIFFER'}, sha256 {digest.hexdigest()[:16]}")
    if not quick and digest.hexdigest()[:16] != EXPECTED[name]:
        say.failed = True
        say(f"  DIFFERENT: the CPU gave {EXPECTED[name]} on another machine")


def seconds(call):
    start = time.perf_counter()
    call()
    return time.perf_counter() - start


def timed(call):
    """The median of up to five runs after a first one, which gets memory and is not counted unless it is long."""
    first = seconds(call)
    if first > 1:
        return first
    runs = [seconds(call)]
    while len(runs) < 5 and sum(runs) < 0.6:
        runs.append(seconds(call))
    return statistics.median(runs)


def kept(tiles, shots):
    """Draws whole tiles for `shots` shots and leaves the rows on the GPU."""
    left = -(-shots // tiles.plan.shots)
    with tiles.gpu.current():
        most = tiles._make_pieces(left)
        pieces, at = tiles._pieces[2], 0
        while left:
            piece, now = pieces[at % len(pieces)], min(most, left)
            tiles.gpu.driver.cuStreamSynchronize(piece.stream)
            tiles._draw(piece, at * most, now)
            left, at = left - now, at + 1
        for piece in pieces:
            tiles.gpu.driver.cuStreamSynchronize(piece.stream)


def text(t):
    return "-" if t is None else f"{t:.3g}"


def times(say, q, d, threads):
    dem = surface(q, d)
    plan, (dtype, packed) = build_plan(dem), output(q)
    gpu, cpu = GpuEventStream(dem, 1, plan=plan), EventStream(dem, 1)
    row = sum((n + 7) // 8 if packed else n * np.dtype(dtype).itemsize for n in gpu.columns)

    # As many bytes as a large call has, compared once.
    shots = max(plan.shots, min(1 << 22, (1 << 28) // row))
    same = all(np.array_equal(a, b) for a, b in zip(gpu.sample(shots, dtype, packed), cpu.sample(shots, dtype, packed), strict=True))
    say.failed |= not same
    say(f"\nq={q} d={d}: {row} bytes a shot, tiles of {plan.shots} shots, {len(plan.blocks)} blocks, "
        f"{shots} shots compared: {'EQUAL' if same else 'DIFFERENT'}")

    each = max(1, CALL_BYTES // row)

    def calls(sample):
        def run(shots):
            while shots:
                sample(min(shots, each))
                shots -= min(shots, each)
        return run

    ways = [calls(lambda n, t=t: cpu.sample(n, dtype, packed, threads=t)) for t in threads]
    ways += [calls(lambda n: gpu.sample(n, dtype, packed)), lambda n: kept(gpu.tiles, n)]
    say("shots".rjust(10) + "".join(n.rjust(12) for n in [*(f"cpu {t}" for t in threads), "gpu", "gpu, kept"]))
    last = [0.0] * len(ways)
    for shots in SIZES:
        # Ten times the shots take at most ten times the time, up to the scatter of a run.
        now = [None if t is None or 10 * t > LONGEST else timed(lambda w=w: w(shots)) for w, t in zip(ways, last, strict=True)]
        if not any(now):
            break
        last = now
        say(f"{shots:10d}" + "".join(text(t).rjust(12) for t in now))
    gpu.close()


def pieces(say):
    """The time of one call with pieces of other sizes than the default."""
    dem, usual = surface(2, 21), _gpu_events._PIECE_BYTES
    plan, shots = build_plan(dem), 1 << 20
    out = []
    try:
        for bits in (22, 24, 26, 28, 30):
            _gpu_events._PIECE_BYTES = 1 << bits
            gpu = GpuEventStream(dem, 1, plan=plan)
            out.append(f"{1 << bits - 20} MiB {text(timed(lambda: gpu.sample(shots, np.uint8, True)))}"
                       f" / {text(timed(lambda: kept(gpu.tiles, shots)))}")
            gpu.close()
    finally:
        _gpu_events._PIECE_BYTES = usual
    say(f"Pieces, q=2 d=21, {shots} shots, seconds to arrays / kept on the GPU: " + ", ".join(out))


def machine(say, threads):
    names = [line.split(":", 1)[1].strip() for line in open("/proc/cpuinfo") if line.startswith("model name")]
    say(f"sdim {sdim.__version__}, Python {platform.python_version()}, NumPy {np.__version__}")
    say(f"CPU: {names[0] if names else platform.machine()}, {len(os.sched_getaffinity(0))} threads for this program, "
        f"{_backend.native_isa()}, threads timed: {', '.join(map(str, threads))}")
    try:
        fields = "name,driver_version,memory.total,pcie.link.gen.max,pcie.link.width.max"
        found = subprocess.run(["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader"], capture_output=True, text=True, timeout=60)
        say("GPUs: " + "; ".join(found.stdout.split("\n")).strip("; "))
    except (OSError, subprocess.TimeoutExpired):
        say("nvidia-smi does not run here")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", help="a text file that gets a copy of the output")
    parser.add_argument("--minutes", type=float, default=20, help="starts no further timing after this long")
    parser.add_argument("--commit", default="unknown", help="what the first line says")
    parser.add_argument("--quick", action="store_true", help="fewer models, and times for d = 3 only")
    parser.add_argument("--driver", type=Path, help="a library in place of libcuda, to test this program")
    options = parser.parse_args()
    start, say = time.monotonic(), Report(options.out)
    say(f"sdim on a GPU, commit {options.commit}")
    if options.driver:
        say("NOT A GPU: a library stands in for the driver, so the times mean nothing.")
        _gpu._LIBRARIES = (str(options.driver.resolve()),)
    here = len(os.sched_getaffinity(0))
    threads = sorted({1, min(64, here), here})
    machine(say, threads)
    if _backend._native() is None:
        say("FAILED: sdim has no C++ extension here, so the CPU times would be those of the slower kernels.")
        return 1
    if not _gpu.available():
        say(f"FAILED: no GPU. {_gpu.why_not()}")
        return 1
    say(f"sdim uses {_gpu.device()!r}")

    def part(run, *arguments):
        try:
            run(say, *arguments)
        except Exception:
            say.failed = True
            say(f"FAILED: {run.__name__}{arguments[:2] if run is times else ''}\n{traceback.format_exc()}")

    small = surface(2, 3)
    first = seconds(lambda: GpuEventStream(small, 0).sample(1 << 12))
    say(f"First call, with the context and the kernels: {first:.2f} s\n")

    quick = options.quick
    qs = (2, 3, 257) if quick else (2, 3, 4, 5, 6, 7, 9, 16, 251, 255, 256, 257, 1009, 65535, 65536, 65537)
    models = [(q, random_model(q, width, 80, width)) for q in qs for width in (9, 60, 700)]
    part(compare, "Random models", models, range(2 if quick else 4), quick)
    ds, ps = ((3,), (1e-3,)) if quick else ((3, 5, 9, 15), (1e-4, 1e-3, 1e-2))
    models = [(q, surface(q, d, p)) for q in (2, 3, 5, 257) for d in ds for p in ps]
    part(compare, "Surface codes", models, range(2 if quick else 3), quick)
    if not quick:
        say()
        part(pieces)
    say(f"\nSeconds for all shots, medians. '-' was left out because it would take over {LONGEST:.0f} s."
        "\nThe gpu column ends with arrays on the host, as the cpu columns do. 'kept' leaves packed rows on the GPU."
        f"\nOne call writes at most {CALL_BYTES >> 30} GiB, and more shots take several calls.")
    skipped = []
    for q, d in CASES[:4] if quick else CASES:
        if time.monotonic() - start > 60 * options.minutes:
            skipped.append(f"q={q} d={d}")
        else:
            part(times, q, d, threads)
    if skipped:
        say("\nNot timed, out of time: " + ", ".join(skipped))
    say(f"\n{'FAILED, see above' if say.failed else 'ALL BYTES EQUAL'}, after {(time.monotonic() - start) / 60:.1f} minutes")
    return int(say.failed)


if __name__ == "__main__":
    sys.exit(main())
