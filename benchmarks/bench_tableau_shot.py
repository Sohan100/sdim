"""
Where the first tableau shot of a circuit spends its time, next to Stim's TableauSimulator.

A shot is `Program(circuit).sample_measurements(1, method="tableau")` on a noiseless memory circuit,
the call of the grid's `one_shot` step. For each circuit the script reports, in milliseconds:

    process     the only call of a new process, after the import and the build of the circuit
    fresh       the same call on a new circuit object, in a process that ran others before
    again       the call on a Program that ran before
    stim        Stim's TableauSimulator on the same circuit, a new object each time, and again

`--stages` splits `process` and `fresh` into the parts of the call. The parts are timed by wrapping
the functions that do them, so they include one Python call each (about 0.1 us) and the rest
of the call is listed as `other`.

A shot costs O(G n / 64) word operations at q = 2 and O(G n) at other q for G operations on n qudits,
and the preparation costs O(G) at every q.

Usage:
    python benchmarks/bench_tableau_shot.py [--circuits rot-d5 rot-d11 rot-d21] [--q 2] [--runs 7] [--stages]
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import statistics
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.dirname(HERE), os.path.join(HERE, "compare"), os.path.join(HERE, "grid")]

DEFAULT = ("rot-d5", "rot-d11", "rot-d21", "rot-d5-r1000", "rot-d3-r5000", "rep-d9", "rep-d81")
PARTS = ("Program", "check of the arrays", "checks", "store arrays", "runner rows", "measured qudits", "runner object", "new state",
         "gates and measurements", "keep records", "other")


def noiseless(name: str, q: int):
    """The IR of the grid circuit `name` without noise and without resets of |0>, at dimension q."""
    from adapters.sdim_adapter import _without_fresh_resets
    from cells import CIRCUITS
    from circuits import Spec, build
    return _without_fresh_resets(build(Spec(**{**CIRCUITS[name]["spec"], "d": q, "noise": "none"})))


class Clock:
    """Time spent in each part, without the parts called inside it."""

    def __init__(self):
        self.parts = dict.fromkeys(PARTS, 0.0)
        self._inner = [0.0]

    def wrap(self, part, function):
        def timed(*args, **kwargs):
            self._inner.append(0.0)
            start = time.perf_counter()
            try:
                return function(*args, **kwargs)
            finally:
                spent = time.perf_counter() - start
                self.parts[part] += spent - self._inner.pop()
                self._inner[-1] += spent
        return timed

    def install(self):
        """Wraps the parts of the call. The process is only good for timing afterwards."""
        import sdim._native as native
        from sdim import program
        from sdim.circuit import _OperationStore
        from sdim.tableau import tableau_runner as runner
        program.Program.__init__ = self.wrap("Program", program.Program.__init__)
        program._check_simulation = self.wrap("checks", program._check_simulation)
        _OperationStore.block_arrays = self.wrap("store arrays", _OperationStore.block_arrays)
        native.store_runner_program = self.wrap("runner rows", native.store_runner_program)
        native.store_runner_metadata = self.wrap("measured qudits", native.store_runner_metadata)
        runner._construct = self.wrap("runner object", runner._construct)
        if hasattr(runner, "flat_shot"):       # the shots that read the arrays of the store in place
            runner.flat_operations = self.wrap("check of the arrays", runner.flat_operations)
            runner.LazyTableau.identity = self.wrap("new state", runner.LazyTableau.identity)
            native.flat_shot = self.wrap("gates and measurements", native.flat_shot)
        cls = runner.TableauRunner
        cls.lazy_shot = self.wrap("new state", cls.lazy_shot)
        cls.run_lazy_shot = self.wrap("gates and measurements", cls.run_lazy_shot)
        program.Program._keep_records = self.wrap("keep records", program.Program._keep_records)

    def take(self, total: float) -> dict:
        parts = dict(self.parts, other=total - sum(self.parts.values()))
        self.parts = dict.fromkeys(PARTS, 0.0)
        self._inner = [0.0]
        return parts


def shot(circuit):
    from sdim import Program
    return Program(circuit).sample_measurements(1, method="tableau")


def timed(call, *args):
    gc.collect()
    start = time.perf_counter()
    call(*args)
    return time.perf_counter() - start


def child(name: str, q: int, runs: int, stages: bool, mode: str) -> dict:
    """The times of one process, in seconds."""
    if mode == "stim":
        import stim
        from circuits import to_stim_text
        text = to_stim_text(noiseless(name, q))

        def run(circuit):
            simulator = stim.TableauSimulator(seed=0)
            simulator.do_circuit(circuit)
            return simulator.current_measurement_record()
        made = [stim.Circuit(text) for _ in range(runs + 1)]
        times = [timed(run, c) for c in made][1:]
        return {"stim": times, "stim again": [timed(run, made[0]) for _ in range(runs)]}
    import random

    from adapters.sdim_adapter import to_sdim

    from sdim import Program
    random.seed(0)
    ir = noiseless(name, q)
    clock = Clock()
    if mode == "process":
        circuit = to_sdim(ir)
        if stages:
            clock.install()
        total = timed(shot, circuit)
        return {"process": [total], "parts": [clock.take(total)]}
    made = [to_sdim(ir) for _ in range(runs + 1)]
    shot(made.pop())
    program = Program(to_sdim(ir))
    program.sample_measurements(1, method="tableau")
    again = [timed(lambda: program.sample_measurements(1, method="tableau")) for _ in range(runs)]
    if stages:
        clock.install()
    fresh, parts = [], []
    while made:
        fresh.append(timed(shot, made.pop()))
        parts.append(clock.take(fresh[-1]))
    return {"fresh": fresh, "again": again, "parts": parts}


def run_child(name, q, runs, stages, mode) -> dict:
    command = [sys.executable, os.path.abspath(__file__), "--child", json.dumps([name, q, runs, stages, mode])]
    done = subprocess.run(command, capture_output=True, text=True)
    if done.returncode:
        raise SystemExit(done.stderr)
    return json.loads(done.stdout.splitlines()[-1])


def median_ms(values) -> float:
    return 1e3 * statistics.median(values)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--circuits", nargs="+", default=DEFAULT)
    ap.add_argument("--q", type=int, default=2)
    ap.add_argument("--runs", type=int, default=7)
    ap.add_argument("--stages", action="store_true")
    ap.add_argument("--child", help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.child:
        print(json.dumps(child(*json.loads(args.child))))
        return
    print(f"q = {args.q}, median of {args.runs}, ms")
    print("| circuit | process | fresh | again | stim | stim again |\n|---|---:|---:|---:|---:|---:|")
    split = []
    for name in args.circuits:
        firsts = [run_child(name, args.q, 1, args.stages, "process") for _ in range(args.runs)]
        warm = run_child(name, args.q, args.runs, args.stages, "warm")
        row = [median_ms([f["process"][0] for f in firsts]), median_ms(warm["fresh"]), median_ms(warm["again"])]
        if args.q == 2:
            stim = run_child(name, 2, args.runs, False, "stim")
            row += [median_ms(stim["stim"]), median_ms(stim["stim again"])]
        cells = [f"{v:.3f}" for v in row] + ["-"] * (5 - len(row))
        print(f"| {name} | " + " | ".join(cells) + " |", flush=True)
        split.append((name, [f["parts"][0] for f in firsts], warm["parts"]))
    if args.stages:
        for title, at in (("the only call of a new process", 1), ("a new circuit in a warm process", 2)):
            print(f"\n{title}, ms\n| part | " + " | ".join(s[0] for s in split) + " |")
            print("|---|" + "---:|" * len(split))
            for part in PARTS:
                print(f"| {part} | " + " | ".join(f"{median_ms([p[part] for p in s[at]]):.3f}" for s in split) + " |")


if __name__ == "__main__":
    main()
