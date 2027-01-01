"""First and later calls at each supported dimension.

    python benchmarks/bench_every_q.py --runs 5 --json measurements.json
    python benchmarks/bench_every_q.py --q 3 2147483647 --steps dem_build dem_sample

Use the installed SDIM and Shepherd wheels. Each (dimension, step, run) starts a Python
interpreter. Circuit fixtures and imports precede the clock. A separate, untimed process
records which implementations actually returned on the first and subsequent calls.
The CLI sample shortcut and the two study batches draw fresh entropy, so profiled dispatch
can differ from timed dispatch. See EVERY_Q.md for workloads and what each clock covers.
"""
from __future__ import annotations

import argparse
import contextlib
import gc
import io
import json
import os
import platform
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PRIMES = (2, 3, 5, 101, 65537, 2147483647)
COMPOSITES = (4, 6, 36, 2147483646)
STEPS = (
    "build", "read_flat", "read_loop", "cli_sample", "cli_detect", "cli_analyze",
    "simulate_text", "tableau_text", "measure_text",
    "simulate", "tableau", "measure_one", "measure_noisy", "measure_batch",
    "measure_auto", "frame_one", "frame_batch", "frame_large", "frame_packed", "frame_dem",
    "dem_build", "dem_lines", "dem_shift_lines", "dem_generators", "dem_compile", "dem_one", "dem_sample", "dem_sparse",
    "dem_packed", "xdem_build", "xdem_compile", "xdem_sample",
    "xdem_circuit", "xdem_one", "xdem_batch",
    "matching_setup", "matching_decode", "matching_study",
    "union_find_setup", "union_find_decode", "union_find_study",
)
SEED = 41971
SHOTS = 1000


def _outside_domain(q, step):
    if step in ("frame_packed", "dem_packed") and q != 2:
        return "packed bits need q = 2"
    if q in COMPOSITES:
        if step.startswith(("matching_", "union_find_")):
            return "Shepherd tasks require prime q"
        if step.startswith("xdem_"):
            return "magic gates require prime q"
        if step in ("dem_lines", "dem_shift_lines", "dem_generators"):
            return "line conversion requires prime q"
    return None


def _text(loop):
    # Read the same instructions flat and in a loop. One data qudit, with shift noise and
    # one fixed detector per round. No modulus-dependent sign convention is needed.
    body = "X_ERROR(0.005) 0\nMR 0\nDETECTOR rec[-1]\n"
    return "REPEAT 100 {\n" + body + "}\n" if loop else body * 100


def _quiet_text():
    return "R 0 1\nH 0\nCX 0 1\nM 0 1\n" * 100


def _command(q, step, root):
    from sdim import _first_sample
    from sdim.__main__ import main

    source, out = root / "c.stim", root / "result"
    source.write_text(_quiet_text() if step == "cli_sample" else _text(True))
    verb = {"cli_sample": "sample", "cli_detect": "detect", "cli_analyze": "analyze_errors"}[step]
    args = [verb, "--in", str(source), "--out", str(out), "--dimension", str(q)]
    if verb == "sample":
        args += ["--shots", "1"]  # The one-shot CLI shortcut does not accept --seed.
    elif verb == "detect":
        args += ["--shots", "1", "--seed", str(SEED)]

    def call():
        rc = _first_sample.sample(args) if verb == "sample" else None
        return main(args) if rc is None else rc

    def check(rc):
        if rc or not out.stat().st_size:
            raise ValueError(f"{verb} at q = {q} returned {rc} or wrote no data")

    return call, check


def _study(q, step):
    from shepherd.benchmarking.ler import z_memory_circuit
    from shepherd.codes.css import repetition_code
    from shepherd.collect import _worker_task
    from shepherd.decoder import Decoder
    from shepherd.task import Task
    from shepherd.worker import WorkerState, run_batch

    family, op = step.rsplit("_", 1)
    name = "pymatching" if family == "matching" else "union_find"
    Decoder.lookup(name)
    if family == "matching":
        import pymatching  # noqa: F401
    c = z_memory_circuit(repetition_code(9, q), rounds=100, p=.005)
    state = key = None

    def batch():
        nonlocal state, key
        if state is None:
            task = Task(c, name)
            key = task.strong_id()
            state = WorkerState({key: _worker_task(key, task, {})}, {})
        return run_batch(key, SHOTS, state)

    def check(result):
        if result[0] != key or result[1].shots != SHOTS or result[1].discards:
            raise ValueError("unexpected number of shots or task id")

    if op == "study":
        return batch, check
    model = Task(c, name).dem()

    def setup():
        return Decoder.create(name).compile_decoder_for_dem(model)

    if op == "setup":
        return setup, _present
    decoder = setup()
    rows, _, dropped = model.compile_sampler(seed=SEED, dtype="auto").sample(SHOTS, postselect=())
    if dropped:
        raise ValueError("unexpected postselection")
    return lambda: decoder.decode_shots(rows), _array(SHOTS, model.num_observables)


def _array(n, width=None):
    def check(result):
        if result.ndim != 2 or len(result) != n or (width is not None and result.shape[1] != width):
            raise ValueError(f"unexpected array shape {result.shape}")
    return check


def _present(result):
    if result is None:
        raise ValueError("call returned no result")


def _pairs(n):
    def check(result):
        _array(n)(result[0])
        _array(n)(result[1])
    return check


def _sparse_batch(result):
    sparse, observable, discarded = result
    if discarded or sparse.num_shots != SHOTS:
        raise ValueError("unexpected postselection or sparse row count")
    _array(SHOTS)(observable)


def _fixture(q, step, root):
    if step.startswith("cli_"):
        return _command(q, step, root)
    if step.startswith(("matching_", "union_find_")):
        return _study(q, step)
    if step.startswith("read_"):
        from sdim.stim_io import from_stim

        text = _text(step == "read_loop")
        return lambda: from_stim(text, dimension=q), _present
    if step.endswith("_text"):
        from sdim import Program
        from sdim.stim_io import from_stim

        program = Program(from_stim(_quiet_text(), dimension=q))
        if step == "simulate_text":
            return lambda: program.simulate(1), _present
        if step == "tableau_text":
            return lambda: program.sample_measurements(1, method="tableau"), _array(1)
        return lambda: program.sample_measurements(1), _array(1)
    if step == "dem_shift_lines":
        from sdim.dem import DetectorErrorModel
        from sdim.stim_io import from_stim

        model = DetectorErrorModel.from_circuit(from_stim(_text(True), dimension=q))
        return model.to_lines, _present
    if step.startswith("xdem_"):
        from bench_magic_sampler import rep_circuits
        from sdim import magic

        circuit, _ = rep_circuits(q, 3, .001)
        if step == "xdem_build":
            return lambda: magic.to_dem(circuit), _present
        if step == "xdem_circuit":
            return lambda: magic.compile_sampler(circuit, seed=SEED, dtype="auto"), _present
        if step in ("xdem_one", "xdem_batch"):
            sampler = magic.compile_sampler(circuit, seed=SEED, dtype="auto")
            n = 1 if step == "xdem_one" else SHOTS
            return lambda: sampler.sample(n), _pairs(n)
        model = magic.to_dem(circuit)
        if step == "xdem_compile":
            return lambda: magic.compile_sampler(model, seed=SEED, dtype="auto"), _present
        sampler = magic.compile_sampler(model, seed=SEED, dtype="auto")
        return lambda: sampler.sample(SHOTS), _pairs(SHOTS)

    from adapters.sdim_adapter import to_sdim
    from circuits import Spec, build
    from sdim import Program

    quiet = step in ("simulate", "tableau", "measure_one")
    ir = build(Spec("surface", 3, d=q, rounds=3, noise="none" if quiet else "dep"))
    if step == "build":
        return lambda: to_sdim(ir), _present
    circuit = to_sdim(ir)
    if step.startswith("dem_"):
        from sdim.dem import DetectorErrorModel

        def make():
            return DetectorErrorModel.from_circuit(circuit, check_dimension_prime=q in PRIMES)

        if step == "dem_build":
            return make, _present
        model = make()
        if step == "dem_lines":
            return model.to_lines, _present
        if step == "dem_generators":
            return model.to_generator_lines, _present
        if step == "dem_compile":
            return lambda: model.compile_sampler(seed=SEED, dtype="auto"), _present
        sampler = model.compile_sampler(seed=SEED, dtype="auto")
        if step == "dem_packed":
            return lambda: sampler.sample(SHOTS, bit_packed=True), _pairs(SHOTS)
        if step == "dem_sparse":
            return lambda: sampler.sample_sparse(SHOTS, postselect=()), _sparse_batch
        n = 1 if step == "dem_one" else SHOTS
        return lambda: sampler.sample(n), _pairs(n)
    program = Program(circuit)
    if step == "simulate":
        return lambda: program.simulate(1), _present
    if step == "tableau":
        return lambda: program.sample_measurements(1, method="tableau"), _array(1)
    if step == "measure_auto":
        return lambda: program.sample_measurements(SHOTS, dtype="auto"), _array(SHOTS)
    if step.startswith("measure_"):
        n = SHOTS if step == "measure_batch" else 1
        return lambda: program.sample_measurements(n), _array(n)
    if step == "frame_dem":
        import sdim.dem  # noqa: F401
    n = {"frame_one": 1, "frame_large": 16384}.get(step, SHOTS)
    method = "dem" if step == "frame_dem" else "frame"
    return (lambda: program.sample_detectors(n, method=method, dtype="auto", bit_packed=step == "frame_packed"),
            _pairs(n))


def _trace(call, check):
    """Record Python returns and native calls separately. A C call can still decline a request."""
    paths = set()

    def profile(frame, event, value):
        if event == "call":
            # These draws write in place and return None on success.
            name = frame.f_code.co_name
            if name in ("draw", "draw_walk", "draw_lanes") and frame.f_globals.get("__name__") == "sdim._magic_sample":
                paths.add("_magic_sample." + name)
        elif event == "c_return":
            module = getattr(value, "__module__", "") or ""
            if module.startswith("sdim.") and "native" in module:
                paths.add("called_native." + value.__name__)
        elif event == "return" and frame.f_code.co_name == "_first_call" and value is None:
            if frame.f_globals.get("__name__") == "sdim.magic":
                sampler = frame.f_locals["self"]
                if not hasattr(sampler._compiled.held, "qudit_walk"):
                    if sampler._dimension != 2 and not sampler._axis_free:
                        paths.add("declined.rotating_axes")
                    if sampler._dtype.itemsize not in (1, 8):
                        paths.add("declined.output_width")
        elif event == "return" and value is not None and value is not False:
            module = frame.f_globals.get("__name__", "")
            name = frame.f_code.co_name
            if module == "sdim.program" and frame.f_code.co_qualname == "_DemCache.matches" and value is True:
                paths.add("program._DemCache.matches")
            if module.startswith(("sdim.", "shepherd.")) and name in _PROBES:
                paths.add(module.split(".")[-1] + "." + name)

    previous = sys.getprofile()
    sys.setprofile(profile)
    try:
        result = call()
    finally:
        sys.setprofile(previous)
    check(result)
    return sorted(paths)


_PROBES = frozenset("""
    few_records _native_compile _first_call _lane_call _draw_in_pieces _draw_blocks _draw_rows
    _kept_plan first_plan _first_plan _core_plan record_sampler sample_measurements
    detector_error_model_text _store_split _native_compiled_sampler _shot_walk
    _shared_compile _kept_model _repeated_model
    _from_stim_native _from_stim_python _read_arrays _simulate _flat_shot _symbol_shot
    first_row tableau_shot sample_sparse _sparse to_lines to_generator_lines compile_decoder_for_dem
    sample _values _shot_file _text_row _text_shot _one_shot_row _one_shot_row_now _one_shot _new_dem_cache
    _record_fills _draw_measurements _draw_detectors _tableau_measurements _first_row
    few_detectors frame_sampler _array_sampler _dem_array_sampler _frame_array_sampler
    _store_compiled _compile _backward_kernel _forward_kernel _from_circuit from_circuit
    compile_sampler to_dem _first_edges _decode_few _lift_few _decode_batch _matching_draws
    _row_lift _decode_blocks _predict_packed decode_shots decode_shots_sparse _counted_apart
    _decode_batch_counted _worker_task _get_compiled _one_pass _decode_with_lines _study
""".split())


def _run(q, step, later):
    try:
        return _observe(q, step, later)
    except ValueError as error:
        detail = str(error)
        if q in COMPOSITES and "from_stim reads a circuit at a prime dimension" in detail:
            return {"unavailable": "text reader requires prime q"}
        if q in COMPOSITES and step.startswith("cli_") and "--dimension must be a prime" in detail:
            return {"unavailable": "command requires prime q"}
        if step == "frame_dem" and q in COMPOSITES and "require a prime dimension" in detail:
            return {"unavailable": "program still requires prime q for method=dem"}
        if step == "dem_lines" and "lines for one mechanism" in detail:
            return {"unavailable": "line limit", "detail": detail}
        raise


def _observe(q, step, later):
    sys.path[:0] = [str(HERE), str(HERE / "compare")]
    import random

    import numpy as np

    random.seed(SEED)
    np.random.seed(SEED)
    with tempfile.TemporaryDirectory() as folder, contextlib.ExitStack() as stack:
        call, check = _fixture(q, step, Path(folder))
        if step.startswith("cli_"):
            # Check the diagnostic of an older command that still needs a prime, outside the clock.
            errors = stack.enter_context(contextlib.redirect_stderr(io.StringIO()))
            check_output = check

            def check(rc):
                if rc:
                    raise ValueError(f"{step} returned {rc}: {errors.getvalue()}")
                check_output(rc)
        if later <= 0:
            return {"routes": [_trace(call, check) for _ in range(1 - later)]}
        gc.collect()
        elapsed = []
        for _ in range(later + 1):
            start = time.perf_counter_ns()
            result = call()
            elapsed.append(time.perf_counter_ns() - start)
            check(result)
            del result
        return {"first_ns": elapsed[0], "later_ns": elapsed[1:]}


def _child(q, step, later):
    command = [sys.executable, "-B", str(Path(__file__).resolve()), "--one", str(q), step, str(later)]
    return json.loads(subprocess.check_output(command, text=True))


TIMINGS = ("first_us", "second_us", "first_2_total_us", "first_3_total_us", "first_10_total_us", "later_us")


def timings(samples):
    """Take a median across processes after adding the times within each process."""
    rows = [[s["first_ns"], *s["later_ns"]] for s in samples]
    return {
        "first_us": statistics.median(r[0] for r in rows) / 1000,
        "second_us": statistics.median(r[1] for r in rows) / 1000,
        "first_2_total_us": statistics.median(sum(r[:2]) for r in rows) / 1000,
        "first_3_total_us": statistics.median(sum(r[:3]) for r in rows) / 1000 if len(rows[0]) >= 3 else None,
        "first_10_total_us": statistics.median(sum(r[:10]) for r in rows) / 1000 if len(rows[0]) >= 10 else None,
        "later_us": statistics.median(statistics.median(r[1:]) for r in rows) / 1000,
    }


def measure(q, step, runs, later):
    reason = _outside_domain(q, step)
    if reason:
        return {"unavailable": reason}
    out = _child(q, step, -later)
    if "unavailable" in out:
        return out
    rows = [_child(q, step, later) for _ in range(runs)]
    if any("unavailable" in row for row in rows):
        raise ValueError(f"inconsistent availability for {q} {step}")
    out["samples"] = rows
    out.update(timings(rows))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--later", type=int, default=9)
    parser.add_argument("--steps", nargs="+", choices=STEPS, default=STEPS)
    parser.add_argument("--q", nargs="+", type=int, choices=PRIMES + COMPOSITES, default=PRIMES + COMPOSITES)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    if args.runs < 1 or args.later < 1:
        parser.error("--runs and --later must be positive")
    if len(set(args.steps)) != len(args.steps) or len(set(args.q)) != len(args.q):
        parser.error("repeated steps or dimensions")
    from hashlib import sha256
    from importlib.metadata import PackageNotFoundError, distribution

    from importlib.util import cache_from_source

    versions, packages, bytecode = {}, {}, {}
    for name in ("sdim", "numpy", "shepherd", "pymatching", "numba"):
        try:
            package = distribution(name)
            versions[name] = package.version
            if name in ("sdim", "shepherd"):
                sources = [f for f in package.files or () if f.suffix == ".py" and f.parts[0] == name]
                cached = sum(Path(cache_from_source(str(f.locate()))).is_file() for f in sources)
                bytecode[name] = {"sources": len(sources), "cache_files": cached}
                if not sources or cached != len(sources):
                    print(f"{name} has bytecode for {cached}/{len(sources)} installed sources. "
                          "Compile the wheels before comparing first calls.", file=sys.stderr)
                # Two different builds can advertise the same release number.
                files = sorted(f"{f} {f.hash.value}" for f in package.files or ()
                               if f.hash and f.suffix in (".py", ".so", ".pyd", ".dylib"))
                packages[name] = sha256("\n".join(files).encode()).hexdigest() if files else None
        except PackageNotFoundError:
            versions[name] = None
    settings = ("SDIM_NO_NATIVE", "SDIM_REQUIRE_NATIVE", "SDIM_NATIVE_ISA", "RAYON_NUM_THREADS",
                "OMP_NUM_THREADS", "OMP_THREAD_LIMIT", "NUMBA_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
    result = {"python": sys.version, "runs": args.runs, "later": args.later, "shots": SHOTS,
              "machine": platform.machine(), "versions": versions, "package_records": packages, "seed": SEED,
              "bytecode": bytecode,
              "fresh_entropy": ["cli_sample", "matching_study", "union_find_study"],
              "environment": {k: os.environ.get(k) for k in settings},
              "measurements": {}}
    print(f"{'q':>10}  {'step':22} " + " ".join(f"{name:>17}" for name in TIMINGS))
    for q in args.q:
        cells = result["measurements"][str(q)] = {}
        for step in args.steps:
            cell = cells[step] = measure(q, step, args.runs, args.later)
            status = cell.get("unavailable") or " ".join(
                f"{cell[name]:17.2f}" if cell[name] is not None else f"{'-':>17}" for name in TIMINGS
            )
            print(f"{q:10d}  {step:22} {status}", flush=True)
            if args.json:
                with tempfile.NamedTemporaryFile("w", dir=args.json.parent, delete=False, encoding="utf-8") as tmp:
                    try:
                        json.dump(result, tmp, indent=2)
                        tmp.write("\n")
                        tmp.close()
                        os.replace(tmp.name, args.json)
                    finally:
                        Path(tmp.name).unlink(missing_ok=True)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--one"]:
        print(json.dumps(_run(int(sys.argv[2]), sys.argv[3], int(sys.argv[4]))))
    else:
        main()
