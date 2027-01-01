"""Time the first 1,000 shots of a distance-nine memory experiment with 100 check rounds.

    python benchmarks/bench_repetition_matching.py --runs 9
    python benchmarks/bench_repetition_matching.py --q 2 --p .005 --json

Each run starts a Python process. Imports and circuit construction precede both clocks. SDIM starts at Task
construction and includes its id, the worker setup and the first run_batch. For qubits the peer starts at an
equivalent Stim circuit and includes its DEM, PyMatching graph, sampling, decoding and error count. Both
tools use fresh samples, so the error counts need not coincide. There is no Stim comparison above q = 2.
Run with the wheels being compared installed in the active environment. --json includes each observation.
"""
from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
import time


def _stim_circuit(stim, build):
    """Give Stim the same repeated rounds. to_stim writes out all the instructions."""
    from sdim.stim_io import to_stim

    flat = stim.Circuit(to_stim(build()))
    if any(isinstance(op, stim.CircuitRepeatBlock) for op in flat):
        return flat
    # A round starts and ends at the same place in the instructions. Take the stride from a circuit one round shorter.
    step = len(flat) - len(stim.Circuit(to_stim(build(99))))
    if step > 0:
        for passes in (99, 98):
            for start in range(len(flat) - passes * step + 1):
                body = flat[start:start + step]
                if body != flat[start + step:start + 2 * step]:
                    continue
                compact = flat[:start] + body * passes + flat[start + passes * step:]
                if compact.flattened() == flat.flattened():
                    return compact
    raise ValueError("the Stim circuit did not retain the repeated rounds")


def measure(q: int, p: float, first: str) -> dict:
    import numpy as np
    import pymatching

    import shepherd.decoders.pymatching_binarized_qudit_syndromes  # noqa: F401
    from shepherd.benchmarking.ler import z_memory_circuit
    from shepherd.codes.css import repetition_code
    from shepherd.collect import _worker_task
    from shepherd.task import Task
    from shepherd.worker import WorkerState, run_batch

    def build(rounds=100):
        return z_memory_circuit(repetition_code(9, q), rounds=rounds, p=p)

    circuit = build()
    shots = 1000
    row = {"q": q, "p": p, "first": first, "pymatching": pymatching.__version__}
    if q == 2:
        import stim

        # Reading instructions can write out a loop. Convert a separate circuit so each tool starts on fresh input.
        other = _stim_circuit(stim, build)
        row["stim"] = stim.__version__

    def ours():
        start = time.perf_counter_ns()
        task = Task(circuit, "pymatching")
        name = task.strong_id()
        identified = time.perf_counter_ns()
        state = WorkerState({name: _worker_task(name, task, {})}, {})
        key, stats = run_batch(name, shots, state)
        stop = time.perf_counter_ns()
        assert key == name and stats.shots == shots and stats.discards == 0
        row.update(sdim_ms=(stop - start) / 1e6, id_ms=(identified - start) / 1e6, strong_id=name, errors=int(stats.errors))
        if q == 2:
            model = state.tasks[name].dem
            assert (model.num_detectors, model.num_observables) == (other.num_detectors, other.num_observables)

    def peer():
        start = time.perf_counter_ns()
        model = other.detector_error_model(decompose_errors=True)
        matching = pymatching.Matching.from_detector_error_model(model)
        det, obs, _ = model.compile_sampler().sample(shots, bit_packed=True)
        predicted = matching.decode_batch(det, bit_packed_shots=True, bit_packed_predictions=True)
        errors = np.count_nonzero(np.any(predicted != obs, axis=1))
        stop = time.perf_counter_ns()
        assert predicted.shape == obs.shape and len(obs) == shots
        row.update(stim_ms=(stop - start) / 1e6, stim_errors=int(errors))

    if first == "stim":
        peer()
    ours()
    if q == 2 and first == "sdim":
        peer()
    return row


def benchmark(q: int, p: float, runs: int) -> dict:
    rows = []
    for i in range(runs):
        first = "stim" if q == 2 and i % 2 else "sdim"
        cmd = [sys.executable, "-P", __file__, "--one", str(q), str(p), first]
        rows.append(json.loads(subprocess.check_output(cmd, text=True)))
    if len({r["strong_id"] for r in rows}) != 1:
        raise ValueError("the task id changed between processes")
    summary = []
    for first in ("sdim", "stim"):
        group = [r for r in rows if r["first"] == first]
        if not group:
            continue
        values = {"first": first, "runs": len(group)}
        for key in ("id_ms", "sdim_ms", "stim_ms"):
            if key in group[0]:
                values[key] = statistics.median(r[key] for r in group)
        if q == 2:
            values["time_ratio"] = values["sdim_ms"] / values["stim_ms"]
        summary.append(values)
    return {"q": q, "p": p, "medians": summary, "runs": rows}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--q", type=int, nargs="+", default=[2, 3, 65537, 2**31 - 1])
    parser.add_argument("--p", type=float, nargs="+", default=[0.001, 0.005])
    parser.add_argument("--runs", type=int, default=9)
    parser.add_argument("--json", action="store_true", help="include all raw measurements")
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("--runs must be positive")
    for q in args.q:
        for p in args.p:
            result = benchmark(q, p, args.runs)
            if not args.json:
                del result["runs"]
            print(json.dumps(result), flush=True)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--one"]:
        print(json.dumps(measure(int(sys.argv[2]), float(sys.argv[3]), sys.argv[4])))
    else:
        main()
