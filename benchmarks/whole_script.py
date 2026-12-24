"""
Wall time and peak memory of a whole script in a new process: start Python, import, read the
circuit's text, sample one detector shot, print the row, end.

The tools are sdim, an older sdim release and Stim, on the rotated surface code memory of distance d
with d rounds. sdim reads its own .chp text, at q = 2 and q = 3. Stim reads the .stim text of the
same circuit at q = 2 and returns its rows as NumPy arrays. The time is taken by the parent around
the process, so it includes the interpreter's start and exit. The memory is the peak resident size
that the script reads at its end (Linux only). Each cell has one run that is not counted, which
fills the numba and page caches; then the tools run in turn, in the opposite order every other time.

    SDIM_PYTHON=.../bin/python SDIM_OLD_PYTHON=.../bin/python SDIM_STIM_PYTHON=.../bin/python \\
        python benchmarks/whole_script.py --work /tmp/whole --out whole.jsonl --core 3

Each of the three environments holds an installed wheel of one tool (the python that runs this file
also needs sdim and Stim, to write the circuits). Run nothing else on the machine meanwhile.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import statistics
import subprocess
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]

_END = """
import sys
peak = next(line.split()[1] for line in open("/proc/self/status") if line.startswith("VmHWM:"))
module = sys.modules.get("sdim") or sys.modules["stim"]
print(peak, "numba" in sys.modules, module.__file__, file=sys.stderr)
"""
SCRIPTS = {
    "sdim": """
import sys
from sdim import Program, read_circuit
print(Program(read_circuit(sys.argv[1])).sample_detectors(1))
""" + _END,
    "stim": """
import sys
import stim
circuit = stim.Circuit(open(sys.argv[1]).read())
print(circuit.compile_detector_sampler().sample(1, separate_observables=True))
""" + _END,
}
SCRIPTS["old"] = SCRIPTS["sdim"]


def circuits(work: pathlib.Path, distances) -> dict:
    """{(d, q): {"chp": file, "stim": file at q = 2}}, written under `work`."""
    sys.path[:0] = [str(ROOT), str(ROOT / "benchmarks" / "compare"), str(ROOT / "benchmarks")]
    from adapters.sdim_adapter import to_sdim
    from circuits import Spec, build, to_stim_text

    from sdim import write_circuit
    files = {}
    for d in distances:
        for q in (2, 3):
            memory = build(Spec(family="surface", L=d, d=q))
            name = f"surface-d{d}-q{q}"
            write_circuit(to_sdim(memory), name + ".chp", directory=str(work))
            files[d, q] = {"chp": str(work / (name + ".chp"))}
            if q == 2:
                (work / (name + ".stim")).write_text(to_stim_text(memory))
                files[d, q]["stim"] = str(work / (name + ".stim"))
    return files


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--work", type=pathlib.Path, required=True)
    parser.add_argument("--out", type=pathlib.Path, required=True)
    parser.add_argument("--core", type=int, default=None)
    parser.add_argument("--repeats", type=int, default=15)
    parser.add_argument("--distances", default="5,11,21")
    args = parser.parse_args()
    work = args.work.resolve()
    work.mkdir(parents=True, exist_ok=True)
    pythons = {"sdim": os.environ.get("SDIM_PYTHON"), "old": os.environ.get("SDIM_OLD_PYTHON"),
               "stim": os.environ.get("SDIM_STIM_PYTHON")}
    pythons = {tool: python for tool, python in pythons.items() if python}
    pin = [] if args.core is None else ["taskset", "-c", str(args.core)]

    def run(tool: str, path: str) -> dict:
        env = dict(os.environ, NUMBA_CACHE_DIR=str(work / f"numba-{tool}"))
        start = time.perf_counter()
        done = subprocess.run(pin + [pythons[tool], "-c", SCRIPTS[tool], path], capture_output=True, text=True,
                              env=env, cwd=work, timeout=900)
        wall = time.perf_counter() - start
        if done.returncode:
            raise SystemExit(f"{tool} {path}: {done.stderr.strip()[-2000:]}")
        peak, numba, module = done.stderr.strip().splitlines()[-1].split(" ", 2)
        return {"wall_ms": 1e3 * wall, "peak_mib": int(peak) / 1024, "numba": numba == "True", "module": module}

    cells = []    # (d, q, tool, file)
    for (d, q), texts in circuits(work, [int(x) for x in args.distances.split(",")]).items():
        for tool in pythons:
            text = texts.get("stim" if tool == "stim" else "chp")
            if text:
                cells.append((d, q, tool, text))
    for _, _, tool, path in cells:
        run(tool, path)
    rows = {}
    with open(args.out, "a") as out:
        for repeat in range(args.repeats):
            for d, q, tool, path in cells if repeat % 2 == 0 else reversed(cells):
                row = run(tool, path)
                rows.setdefault((d, q, tool), []).append(row)
                out.write(json.dumps(dict(d=d, q=q, tool=tool, repeat=repeat, **row)) + "\n")
                out.flush()
    print("d   q  tool  wall ms (min-max)      peak MiB  numba  module")
    for d, q, tool, _ in cells:
        got = rows[d, q, tool]
        walls = [row["wall_ms"] for row in got]
        print(f"{d:<3} {q}  {tool:<5} {statistics.median(walls):7.1f} ({min(walls):.1f}-{max(walls):.1f})"
              f"{statistics.median(row['peak_mib'] for row in got):10.1f}  {got[0]['numba']!s:<6} {got[0]['module']}")


if __name__ == "__main__":
    main()
