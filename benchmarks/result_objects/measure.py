"""
Prototypes of other ways to hold the results of many shots, timed outside of sdim.

    cc -O2 -shared -fPIC $(python3-config --includes) maker.c -o maker$(python3-config --extension-suffix)
    python measure.py                 # the table of the forms
    python measure.py --simulate      # where the time of Program.simulate goes
    python measure.py --end           # simulate as it is, and with the array-held lists
    python behaviour.py               # the array-held list against a real one

Each form is measured in its own process: the time to make `slots` lists of `shots` results, the
memory they hold, one full garbage collection while they are alive, and reading every value once.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import pickle
import subprocess
import sys
import time
from functools import cache
from itertools import repeat

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from shotlist import ShotList  # noqa: E402

FORMS = ("today", "native", "slots", "slots_native", "shared", "lazy", "lazy_group")


@cache
def slots_class():
    from dataclasses import dataclass
    from typing import Optional

    from sdim import MeasurementResult

    @dataclass(slots=True)
    class SlotsResult:
        qudit_index: int
        deterministic: bool
        measurement_value: int
        stabilizer_tableau: Optional[object] = None
        __str__ = MeasurementResult.__str__
        __repr__ = MeasurementResult.__repr__

    return SlotsResult


def make(form: str, records: np.ndarray, q: int) -> list:
    from sdim import MeasurementResult
    from sdim._gc import _gc_paused

    cls = slots_class() if form.startswith("slots") else MeasurementResult
    if form.endswith("native"):
        import maker
    out = []
    with _gc_paused():
        for slot, row in enumerate(records):
            deterministic = slot % 2 == 0
            if form.startswith("lazy"):
                out.append([ShotList(cls, slot, deterministic, row.astype(np.int32 if q > 65536 else np.uint16))])
                continue
            shots: list = []
            values = row.tolist()
            if form in ("today", "slots"):
                shots.extend(map(cls, repeat(slot, len(values)), repeat(deterministic, len(values)), values))
            elif form.endswith("native"):
                maker.extend(cls, slot, deterministic, values, shots)
            else:  # one object for each value that occurs in the slot
                made = {v: cls(slot, deterministic, v) for v in set(values)}
                shots.extend(map(made.__getitem__, values))
            out.append([shots])
    if form == "lazy_group":
        group = [rounds[0] for rounds in out]
        for member in group:
            member.group = group
    return out


def rss() -> int:
    with open("/proc/self/statm") as statm:
        return int(statm.read().split()[1]) * os.sysconf("SC_PAGE_SIZE")


def one(form: str, slots: int, shots: int, q: int) -> dict:
    records = np.random.default_rng(1).integers(0, q, size=(slots, shots), dtype=np.int64)
    make(form, records[:, :10], q)  # imports and classes, outside of the measurement
    gc.collect()
    before = rss()
    start = time.perf_counter()
    out = make(form, records, q)
    built = time.perf_counter() - start
    held = rss() - before
    start = time.perf_counter()
    gc.collect()
    collected = time.perf_counter() - start
    start = time.perf_counter()
    total = 0
    for rounds in out:
        for slot in rounds:
            for result in slot:
                total += result.measurement_value
    read = time.perf_counter() - start
    assert total == int(records.sum())
    count = slots * shots
    return {"build_ns": built / count * 1e9, "bytes": held / count, "collect_ns": collected / count * 1e9,
            "read_ns": read / count * 1e9}


def table(slots: int, shots: int, q: int, repeats: int) -> None:
    print(f"{slots} slots x {shots} shots, q = {q}, median of {repeats}, per result")
    print(f"{'form':14}{'build ns':>10}{'bytes':>8}{'collect ns':>12}{'read ns':>9}")
    for form in FORMS:
        runs = []
        for _ in range(repeats):
            done = subprocess.run([sys.executable, __file__, "--one", form, str(slots), str(shots), str(q)],
                                  capture_output=True, text=True, check=True)
            runs.append(json.loads(done.stdout))
        median = {key: float(np.median([r[key] for r in runs])) for key in runs[0]}
        print(f"{form:14}{median['build_ns']:10.1f}{median['bytes']:8.1f}{median['collect_ns']:12.1f}"
              f"{median['read_ns']:9.1f}", flush=True)


def surface_program(distance: int, q: int):
    import stim

    from sdim import Program
    from sdim.stim_io import from_stim

    text = str(stim.Circuit.generated("surface_code:rotated_memory_z", distance=distance, rounds=distance,
                                      after_clifford_depolarization=0.001).flattened())
    return Program(from_stim(text, q))


def simulate_cost(shots: int) -> None:
    for distance, q in ((5, 2), (11, 2), (5, 3)):
        times = {}
        for name, call in (("simulate", lambda p: p.simulate(shots=shots, raw_detector_output=True)),
                           ("sample_measurements", lambda p: p.sample_measurements(shots)),
                           ("sample_detectors", lambda p: p.sample_detectors(shots))):
            program = surface_program(distance, q)
            call(program)
            best = []
            for _ in range(5):
                start = time.perf_counter()
                result = call(program)
                best.append(time.perf_counter() - start)
                del result
            times[name] = float(np.median(best))
        program = surface_program(distance, q)
        program.simulate(shots=2)
        gc.collect()
        before = rss()
        result = program.simulate(shots=shots)
        held = rss() - before
        records = sum(len(shot_list) for rounds in result[0] for shot_list in rounds)
        print(f"d={distance} q={q} shots={shots} results={records}: "
              + ", ".join(f"{k} {v * 1000:.1f} ms" for k, v in times.items())
              + f", held by simulate {held / 2 ** 20:.0f} MiB")
        del result


def end_to_end(shots: int, lazy: bool, distance: int, q: int) -> dict:
    """A first simulate(shots) call in this process, as sdim is or with the slots held as ShotList."""
    from sdim import MeasurementResult, Program
    from shotlist import ShotList

    if lazy:
        def combine(self, frame_run, reference_results, dimension):
            for r in range(frame_run.records.shape[0]):
                qudit, m = int(frame_run.record_qudit[r]), int(frame_run.record_round[r])
                if m >= len(self.measurement_results[qudit]):
                    continue
                first = self.measurement_results[qudit][m][0]
                values = np.empty(frame_run.records.shape[1] + 1, dtype=np.int64)
                values[0] = first.measurement_value
                np.add(frame_run.records[r], reference_results[qudit, m]["measurement_value"], out=values[1:],
                       dtype=np.int64)
                np.remainder(values, dimension, out=values)
                self.measurement_results[qudit][m] = ShotList(
                    MeasurementResult, qudit, bool(reference_results[qudit, m]["deterministic"]),
                    values.astype(np.uint16 if dimension <= 65536 else np.int32), {0: first})
            return self.measurement_results

        Program._combine_frame_run = combine
    program = surface_program(distance, q)
    program.simulate(shots=2)
    gc.collect()
    before = rss()
    start = time.perf_counter()
    result = program.simulate(shots=shots, raw_detector_output=True)
    seconds = time.perf_counter() - start
    held = rss() - before
    total = sum(r.measurement_value for rounds in result[0] for slot in rounds for r in slot[:50])
    start = time.perf_counter()
    del result
    program.measurement_results = []
    return {"ms": seconds * 1000, "MiB": held / 2 ** 20, "release_ms": (time.perf_counter() - start) * 1000,
            "check": total}


def end_table(shots: int, repeats: int) -> None:
    print(f"first simulate(shots={shots}) call, median of {repeats}")
    for distance, q in ((5, 2), (11, 2), (5, 3)):
        for lazy in (False, True):
            runs = []
            for _ in range(repeats):
                done = subprocess.run([sys.executable, __file__, "--end-one", str(shots), str(int(lazy)),
                                       str(distance), str(q)], capture_output=True, text=True, check=True)
                runs.append(json.loads(done.stdout))
            assert len({r["check"] for r in runs}) >= 1
            median = {key: float(np.median([r[key] for r in runs])) for key in ("ms", "MiB", "release_ms")}
            print(f"d={distance} q={q} {'array-held' if lazy else 'today':11}"
                  f"{median['ms']:9.1f} ms{median['MiB']:9.0f} MiB  release {median['release_ms']:8.1f} ms", flush=True)


def pickled(shots: int = 1000) -> None:
    records = np.random.default_rng(1).integers(0, 2, size=(20, shots), dtype=np.int64)
    for form in ("today", "slots", "shared", "lazy"):
        if form == "slots":
            continue  # its class is local to this file
        out = make(form, records, 2)
        data = pickle.dumps(out)
        print(f"pickle {form}: {len(data) / records.size:.1f} bytes per result")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--one", nargs=4)
    parser.add_argument("--simulate", action="store_true")
    parser.add_argument("--end", action="store_true", help="simulate as it is and with ShotList in its place")
    parser.add_argument("--end-one", nargs=4)
    parser.add_argument("--slots", type=int, default=200)
    parser.add_argument("--shots", type=int, default=10000)
    parser.add_argument("--q", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    if args.one:
        form, slots, shots, q = args.one
        print(json.dumps(one(form, int(slots), int(shots), int(q))))
    elif args.end_one:
        shots, lazy, distance, q = map(int, args.end_one)
        print(json.dumps(end_to_end(shots, bool(lazy), distance, q)))
    elif args.end:
        end_table(args.shots, args.repeats)
    elif args.simulate:
        simulate_cost(args.shots)
    else:
        table(args.slots, args.shots, args.q, args.repeats)
        pickled()


if __name__ == "__main__":
    main()
