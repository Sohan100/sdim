"""
Calls for a few shots on small codes, in microseconds: sdim's detector samplers against Stim's, new against new and
prepared against prepared, and where the time of a new circuit goes.

    python benchmarks/bench_small_calls.py [--circuits rep-3 rot-5 ...] [--rounds 9] [--count 200] [--stages] [--json F]

"new" has a circuit that no call has seen, for both tools, and times the sampler and one shot. Making the circuit isn't
timed. "again" is a call of a sampler that exists. Each value is the median of the rounds, and a round takes all routes in
turn, in the other order every second time. Without a seed Stim asks the system for one, which takes longer than a small
circuit, so there are rows with a seed too. Pin the process to one core and run nothing next to it.

The frame routes of sdim need the forward frame sampler, so the script turns sdim._streams.EVENTS on.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import random
import statistics
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE / "compare")]

import numpy as np  # noqa: E402

from sdim import _streams  # noqa: E402

_streams.EVENTS = True

CIRCUITS = "rep-3", "rep-5", "rep-9", "rot-3", "rot-5", "rot-7"


def described(name: str, q: int):
    from circuits import Spec, build
    family, size = name.split("-")
    more = {"rotated": True} if family == "rot" else {}
    return build(Spec(family="surface" if family == "rot" else "repetition", L=int(size), d=q, noise="dep", p=0.001, **more))


def each(call, inputs) -> float:
    """Microseconds for a call, over all inputs."""
    start = time.perf_counter_ns()
    for value in inputs:
        call(value)
    return (time.perf_counter_ns() - start) / 1000 / len(inputs)


def routes(ir, count: int) -> dict:
    """name -> (function that makes the inputs of a round, call)."""
    from adapters.sdim_adapter import to_sdim

    from sdim import Program
    from sdim.dem import DetectorErrorModel

    def circuits():
        return [to_sdim(ir) for _ in range(count)]

    def nothing():
        return range(count)

    def whole_blocks():
        # The model sampler draws 256 shots at a time and cuts small calls out of them, so a round has to hold whole blocks.
        return range(-(-count // 256) * 256)

    program = Program(to_sdim(ir))
    model = DetectorErrorModel.from_circuit(to_sdim(ir)).compile_sampler(1, dtype="auto")
    found = {
        "frame new, 1": (circuits, lambda c: Program(c).sample_detectors(1, dtype="auto")),
        "frame again, 1": (nothing, lambda _: program.sample_detectors(1, dtype="auto")),
        "frame again, 64": (nothing, lambda _: program.sample_detectors(64, dtype="auto")),
        "dem again, 1": (whole_blocks, lambda _: model.sample(1)),
        "dem again, 64": (whole_blocks, lambda _: model.sample(64)),
    }
    if ir.d != 2:
        return found
    import stim

    from circuits import to_stim_text
    text = to_stim_text(ir)
    seen = stim.Circuit(text)
    sampler = stim.Circuit(text).compile_detector_sampler()
    dem = stim.Circuit(text).detector_error_model().compile_sampler()
    return found | {
        "stim frame new, 1": (lambda: [stim.Circuit(text) for _ in range(count)],
                              lambda c: c.compile_detector_sampler().sample(1, separate_observables=True)),
        "stim frame new, 1, seeded": (lambda: [stim.Circuit(text) for _ in range(count)],
                                      lambda c: c.compile_detector_sampler(seed=5).sample(1, separate_observables=True)),
        "stim frame new, 1, seeded, circuit seen": (lambda: [seen] * count, lambda c: c.compile_detector_sampler(seed=5).sample(
            1, separate_observables=True)),
        "stim frame again, 1": (nothing, lambda _: sampler.sample(1, separate_observables=True)),
        "stim frame again, 64": (nothing, lambda _: sampler.sample(64, separate_observables=True)),
        "stim dem again, 1": (nothing, lambda _: dem.sample(1)),
        "stim dem again, 64": (nothing, lambda _: dem.sample(64)),
    }


def stages(ir, count: int) -> dict:
    """The parts of a new circuit with one shot, each on circuits of its own. "Python" is what the parts leave of the whole."""
    from adapters.sdim_adapter import to_sdim

    from sdim import Program, _backend, _frame_forward
    from sdim import _frame_draws as rules

    native = _backend._native()
    make, q = native.FrameForward, ir.d
    n = to_sdim(ir).num_qudits
    per_word, width = _frame_forward._digits(q)
    isa = _backend.native_isa()
    factor = _frame_forward._Kinds(q).store_factor
    out = {}
    fresh = [to_sdim(ir) for _ in range(count)]
    out["Program()"] = each(Program, fresh)
    fresh = [to_sdim(ir) for _ in range(count)]
    out["whole"] = each(lambda c: Program(c).sample_detectors(1, dtype="auto"), fresh)

    # The parts, in the order of a call, with the clock read around each.
    clock = time.perf_counter_ns
    fresh = [to_sdim(ir) for _ in range(count)]
    total = dict.fromkeys(("reading", "tables", "buffers", "seeds", "kernel", "letting go"), 0)
    idle = min(clock() - clock() for _ in range(100))
    for circuit in fresh:
        store = circuit.__dict__["operations"]
        t0 = clock()
        made = make(n, q)
        store._packed()
        made.read_plain(store, _frame_forward._plain_rate, factor)
        t1 = clock()
        made.prepare(per_word, width, rules.MIN_EVENTS, rules.MAX_BLOCK_WORK, rules.MAX_BLOCK_EVENTS, _frame_forward._slow_count)
        t2 = clock()
        det = _backend.output_empty((1, made.widths()[0]), np.uint8)
        obs = _backend.output_empty((1, made.widths()[1]), np.uint8)
        t3 = clock()
        key = native.seed_stream_key(_frame_forward._draw_seed())
        random.getrandbits(64)
        t4 = clock()
        made.sample(*key, 0, 1, det, obs, False, isa, False, False)
        t5 = clock()
        del made
        t6 = clock()
        for name, a, b in zip(total, (t0, t1, t2, t3, t4, t5), (t1, t2, t3, t4, t5, t6)):
            total[name] += b - a + idle
    out |= {name: value / 1000 / count for name, value in total.items()}
    out["Python"] = out["whole"] - sum(out[name] for name in total)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--circuits", nargs="+", default=CIRCUITS)
    parser.add_argument("--rounds", type=int, default=9)
    parser.add_argument("--count", type=int, default=200)
    parser.add_argument("--q", type=int, default=2)
    parser.add_argument("--stages", action="store_true")
    parser.add_argument("--json")
    args = parser.parse_args()
    from sdim import _backend
    print(_backend.report())
    if args.q == 2:
        import stim
        print("stim", stim.__version__, stim.Circuit.__module__)
    result = {}
    for name in args.circuits:
        ir = described(name, args.q)
        found = {} if args.stages else routes(ir, args.count)
        samples: dict = {}
        for i in range(args.rounds + 1):
            if args.stages:
                gc.collect()
                got = stages(ir, args.count)
            else:
                got = {}
                for route in sorted(found, reverse=bool(i % 2)):
                    inputs = found[route][0]()
                    gc.collect()
                    got[route] = each(found[route][1], inputs)
            for route, value in got.items():
                if i:       # the first round warms the caches
                    samples.setdefault(route, []).append(value)
        result[name] = {route: statistics.median(values) for route, values in samples.items()}
        order = result[name] if args.stages else list(found)
        print(name, " ".join(f"[{route} {result[name][route]:.2f}]" for route in order), flush=True)
    if args.json:
        Path(args.json).write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
