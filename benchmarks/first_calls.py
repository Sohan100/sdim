"""
Import, first calls and peak memory of sdim, Stim, PyMatching and xtim, each in a fresh process.

One process imports the tool, reads a circuit, makes the object of a step (the set-up) and makes its
first call. It reports the three times and the peak resident size (Linux only). The steps:

- `frames`: detector sampler, then one detector shot.
- `dem`: detector error model (no first call).
- `dem_sample`: sampler of the error model, then one shot.
- `decode`: decoder from the error model, then one decoded shot (sdim: shepherd's pymatching).
- `records`: measurement sampler, then one shot.
- `tableau`: one shot of the tableau simulator.
- `tgates`: sampler of a circuit with T gates (sdim.magic, xtim), then one shot.

Each cell runs with the files of the interpreters and of sdim in the page cache ("warm") and after
they are dropped from it ("cold", by posix_fadvise; libraries that another process maps stay). An
sdim cell that loaded numba also runs with an empty numba cache. `--profile` adds, for sdim, the time
of the set-up and first call by where it was spent and the numba kernels that ran.

    SDIM_STIM_PYTHON=.../bin/python SDIM_XTIM_PYTHON=.../bin/python \\
        python benchmarks/first_calls.py --work /tmp/first --out first.jsonl --core 3

The Stim environment holds stim, numpy and pymatching. Run nothing else on the machine meanwhile.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import subprocess
import sys
import tempfile
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
STEPS = ("frames", "dem", "dem_sample", "decode", "records", "tableau", "tgates")
TOOL_STEPS = {"sdim": STEPS, "stim": STEPS[:-1], "xtim": ("frames", "dem", "dem_sample", "tgates")}


def _status(field: str) -> int:
    with open("/proc/self/status") as f:
        return next(int(line.split()[1]) for line in f if line.startswith(field + ":"))


# ------------------------------------------------------------------ the worker

def _sdim(step: str, path: str, q: int):
    """(set-up, first call or None) of sdim: the imports are made here, before the clock."""
    sys.path[:0] = [str(ROOT), str(ROOT / "shepherd" / "src")]
    from sdim import Circuit, Program, read_circuit
    from sdim.stim_io import from_stim

    def read():
        if path.endswith(".stim"):
            return from_stim(pathlib.Path(path).read_text(), q)
        return read_circuit(path)

    if step in ("frames", "records", "tableau"):
        sample = {"frames": lambda p: p.sample_detectors(1, dtype="auto"),
                  "records": lambda p: p.sample_measurements(1, dtype="auto"),
                  "tableau": lambda p: p.sample_measurements(1, method="tableau")}[step]
        return read, Program, sample
    if step == "tgates":
        from sdim import magic
        return read, lambda c: magic.compile_sampler(c, seed=1, dtype="auto"), lambda s: s.sample(1)
    from sdim.dem import DetectorErrorModel
    build = DetectorErrorModel.from_circuit
    if step == "dem":
        return read, build, None
    if step == "dem_sample":
        return read, lambda c: build(c).compile_sampler(1, dtype="auto"), lambda s: s.sample(1)
    import shepherd.decoders.pymatching_binarized_qudit_syndromes  # noqa: F401
    from shepherd.decoder import Decoder
    model = []

    def decoder(c):
        model.append(build(c))
        return Decoder.create("pymatching").compile_decoder_for_dem(model[0])

    return read, decoder, lambda d: d.decode_shots(model[0].compile_sampler(2, dtype="auto").sample(1)[0])


def _stim(step: str, path: str, q: int):
    import numpy  # noqa: F401  (Stim would otherwise load it inside the first call)
    import stim

    def read():
        return stim.Circuit(pathlib.Path(path).read_text())

    if step == "frames":
        return read, lambda c: c.compile_detector_sampler(seed=1), lambda s: s.sample(1, separate_observables=True)
    if step == "records":
        return read, lambda c: c.compile_sampler(seed=1), lambda s: s.sample(1)
    if step == "tableau":
        return read, lambda c: (stim.TableauSimulator(seed=1), c), lambda p: p[0].do(p[1])
    if step == "dem":
        return read, lambda c: c.detector_error_model(), None
    if step == "dem_sample":
        return read, lambda c: c.detector_error_model().compile_sampler(seed=1), lambda s: s.sample(1)
    import pymatching
    shot = []

    def decoder(c):
        shot.append(c.compile_detector_sampler(seed=2))
        return pymatching.Matching.from_detector_error_model(c.detector_error_model(decompose_errors=True))

    return read, decoder, lambda m: m.decode_batch(shot[0].sample(1))


def _xtim(step: str, path: str, q: int):
    import xtim

    def read():
        return pathlib.Path(path).read_text()

    if step in ("frames", "tgates"):
        return (read, lambda text: xtim.compile_twirl_sampler(text, selfcheck=0),
                lambda s: s.sample(1, seed=1, threads=1))
    model = lambda text: xtim.Circuit(text).detector_error_model_text()  # noqa: E731
    if step == "dem":
        return read, model, None
    return (read, lambda text: xtim.XdemSampler(model(text)),
            lambda s: s.sample(1, seed=1, threads=1, status=False, compute_cspace=False))


def _category(filename: str, function: str) -> str:
    if "numba" in filename or "llvmlite" in filename:
        return "numba"
    if "importlib" in filename or "_imp." in function or "marshal" in function:
        return "imports"
    if "sdim._native" in function:
        return "native"
    if f"{os.sep}sdim{os.sep}" in filename or f"{os.sep}shepherd{os.sep}" in filename:
        return "sdim Python"
    return "other"


def _kernels() -> list:
    """The numba kernels of sdim and shepherd that ran: [name, loaded from the cache, compiled]."""
    import gc
    out = []
    for obj in gc.get_objects():
        if type(obj).__name__ == "CPUDispatcher" and obj.__module__.split(".")[0] in ("sdim", "shepherd"):
            hits, misses = sum(obj._cache_hits.values()), sum(obj._cache_misses.values())
            if hits or misses:
                out.append([f"{obj.__module__}.{obj.__qualname__}", hits, misses])
    return sorted(out)


def worker(tool: str, step: str, path: str, q: int, profile: bool) -> dict:
    clock = time.perf_counter
    start = clock()
    read, setup, call = {"sdim": _sdim, "stim": _stim, "xtim": _xtim}[tool](step, path, q)
    imported = clock()
    circuit = read()
    was_read = clock()
    profiler = None
    if profile:
        import cProfile
        profiler = cProfile.Profile()
        was_read = clock()
        profiler.enable()
    made = setup(circuit)
    set_up = clock()
    if call is not None:
        call(made)
    done = clock()
    result = {"import_ms": 1e3 * (imported - start), "read_ms": 1e3 * (was_read - imported),
              "setup_ms": 1e3 * (set_up - was_read), "first_ms": 1e3 * (done - set_up),
              "peak_mib": _status("VmHWM") / 1024, "numba": "numba" in sys.modules}
    if profiler is not None:
        import pstats
        profiler.disable()
        spent = {}
        for (filename, _, function), row in pstats.Stats(profiler).stats.items():
            key = _category(filename, function)
            spent[key] = spent.get(key, 0.0) + 1e3 * row[2]
        result["spent_ms"] = spent
        result["kernels"] = _kernels() if result["numba"] else []
    return result


# ------------------------------------------------------------------ the parent

def circuits(work: pathlib.Path, distances, dimensions) -> dict:
    """
    {(L, q, "plain" or "t"): file}, written under `work`. "plain" is the rotated surface code memory of
    distance L with L rounds. "t" is, at q = 2, the memory with T layers of xtim_compare.py, and at
    odd q one T, noise and T_INV on each of L * L qudits.
    """
    sys.path[:0] = [str(ROOT), str(ROOT / "benchmarks" / "compare"), str(ROOT / "benchmarks")]
    from adapters.sdim_adapter import to_sdim
    from circuits import Spec, build, to_stim_text
    from xtim_compare import memory_text

    from sdim import Circuit, write_circuit
    files = {}
    for L in distances:
        for q in dimensions:
            memory = build(Spec(family="surface", L=L, d=q))
            name = work / f"surface-d{L}-q{q}"
            if q == 2:
                name.with_suffix(".stim").write_text(to_stim_text(memory))
                files[L, q, "plain"] = str(name.with_suffix(".stim"))
            else:
                write_circuit(to_sdim(memory), name.name + ".chp", directory=str(work))
                files[L, q, "plain"] = str(name) + ".chp"
            if q == 2:
                t = work / f"t-d{L}-q{q}.stim"
                t.write_text(memory_text(L, L, 0.001))
                files[L, q, "t"] = str(t)
            else:    # the surface memory with T layers has random detectors at odd q
                t = Circuit(L * L, q)
                for i in range(L * L):
                    for gate in ("T", "N1", "T_INV", "M"):
                        t.add_gate(gate, i, **({"prob": 0.001} if gate == "N1" else {}))
                    t.add_gate("DETECTOR", expr="rec[-1]")
                write_circuit(t, f"t-d{L}-q{q}.chp", directory=str(work))
                files[L, q, "t"] = str(work / f"t-d{L}-q{q}.chp")
    return files


def drop_from_page_cache(roots) -> None:
    os.sync()
    for root in roots:
        for folder, _, names in os.walk(root):
            for name in names:
                try:
                    fd = os.open(os.path.join(folder, name), os.O_RDONLY)
                except OSError:
                    continue
                try:
                    os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
                finally:
                    os.close(fd)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--worker", nargs=4, metavar=("TOOL", "STEP", "FILE", "Q"), help=argparse.SUPPRESS)
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--work", type=pathlib.Path)
    parser.add_argument("--out", type=pathlib.Path)
    parser.add_argument("--core", type=int, default=None)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--distances", default="5,11")
    parser.add_argument("--dimensions", default="2,3,65537")
    args = parser.parse_args()
    if args.worker:
        tool, step, path, q = args.worker
        try:
            result = worker(tool, step, path, int(q), args.profile)
        except Exception as error:      # a refusal is a result
            result = {"error": f"{type(error).__name__}: {str(error).splitlines()[0][:200]}"}
        print(json.dumps(result))
        return
    args.work.mkdir(parents=True, exist_ok=True)
    pythons = {"sdim": sys.executable, "stim": os.environ.get("SDIM_STIM_PYTHON"),
               "xtim": os.environ.get("SDIM_XTIM_PYTHON")}
    pythons = {tool: python for tool, python in pythons.items() if python}
    roots = {str(ROOT / "sdim"), str(ROOT / "shepherd" / "src")}
    for python in pythons.values():
        code = "import sys; print(sys.prefix); print(sys.base_prefix + '/lib')"
        roots.update(subprocess.run([python, "-c", code], capture_output=True, text=True, check=True).stdout.split())
    warm_cache = args.work / "numba-warm"
    pin = [] if args.core is None else ["taskset", "-c", str(args.core)]

    def run(tool, step, path, q, cache, profile=False) -> dict:
        command = pin + [pythons[tool], str(pathlib.Path(__file__).resolve()), "--worker", tool, step, path, str(q)]
        env = dict(os.environ, NUMBA_CACHE_DIR=str(cache))
        done = subprocess.run(command + (["--profile"] if profile else []), capture_output=True, text=True,
                              env=env, cwd=args.work, timeout=900)
        if done.returncode:
            return {"error": (done.stderr.strip().splitlines() or [f"exit {done.returncode}"])[-1][:200]}
        return json.loads(done.stdout.strip().splitlines()[-1])

    distances = [int(x) for x in args.distances.split(",")]
    dimensions = [int(x) for x in args.dimensions.split(",")]
    files = circuits(args.work, distances, dimensions)
    with open(args.out, "a") as out:
        def record(**row):
            out.write(json.dumps(row) + "\n")
            out.flush()

        for (L, q, kind), path in files.items():
            for step in STEPS:
                if (step == "tgates") != (kind == "t"):
                    continue
                tools = [t for t in pythons if step in TOOL_STEPS[t] and (q == 2 or t == "sdim")]
                first = {tool: run(tool, step, path, q, warm_cache) for tool in tools}   # fills the caches
                for tool in tools:
                    cell = dict(tool=tool, step=step, L=L, q=q)
                    if "error" in first[tool]:
                        record(state="warm", **cell, **first[tool])
                        continue
                    for rep in range(args.repeats):
                        record(state="warm", rep=rep, **cell, **run(tool, step, path, q, warm_cache))
                    for rep in range(min(3, args.repeats)):
                        drop_from_page_cache(roots | {str(warm_cache)})
                        record(state="cold", rep=rep, **cell, **run(tool, step, path, q, warm_cache))
                    if first[tool].get("numba"):
                        with tempfile.TemporaryDirectory(dir=args.work) as empty:
                            record(state="empty", **cell, **run(tool, step, path, q, empty))
                    if tool == "sdim":
                        record(state="profile", **cell, **run(tool, step, path, q, warm_cache, profile=True))
                    print(tool, step, L, q, "done", file=sys.stderr)


if __name__ == "__main__":
    main()
