"""
A speed check for CI that does not depend on how fast the runner is.

    python benchmarks/grid/speedcheck.py --python stim=$(which python)

It times a few cells of sdim and of Stim (PyMatching for the decoding steps) in turn on the same
machine, and divides sdim's time by the other's. A cell is slow when that ratio is at least 1.3
times the one in speed_baseline.json in both run orders, and still is when it is timed again.
Exit status 1 means a slow or unmeasured cell.

    python benchmarks/grid/speedcheck.py --python stim=... --update     # write the baseline of this CPU

The check fixes sdim's instruction set to AVX2, which CI runners have, and Stim's wheel uses SSE2.
The ratios still depend on the CPU, up to three times in a cell with large output, while two runs on
one CPU model differ by a few percent. So the baseline has the ratios of each model that CI has
given so far. A new model is held to the highest ratio among the models of its maker, and one of an
unknown maker to the highest of all. Update the baseline from runs on the runners.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent

import run  # noqa: E402
from results import load, median  # noqa: E402

BASELINE = HERE / "speed_baseline.json"
LIMIT = 1.3
ISA = "avx2"
# (circuit, step, batch, output, the tool it is divided by)
CELLS = (
    ("rot-d11", "build", None, None, "stim"),
    ("rot-d11", "dem", None, None, "stim"),
    ("rot-d11", "dem_setup", None, None, "stim"),
    ("rot-d11", "dem_sample", 1024, "packed", "stim"),
    ("rot-d11", "dem_sample", 65536, "default", "stim"),
    ("rot-d11", "frame_sample", 1024, "packed", "stim"),
    ("rot-d11", "frame_sample", 65536, "default", "stim"),
    ("rot-d11", "measure_sample", 65536, "packed", "stim"),
    ("rot-d5", "one_shot_again", None, None, "stim"),
    ("rot-d5", "decoder_setup", None, None, "pymatching"),
    ("rot-d5", "decode", 65536, None, "pymatching"),
)


def name_of(cell) -> str:
    return "/".join(str(x) for x in cell[:4] if x is not None)


def ratios(data, cell) -> list:
    """sdim's median over the other tool's for each run order, None where either has none."""
    circuit, step, batch, output, other = cell
    out = []
    for order in (0, 1):
        ours, theirs = (median(data["cells"].get((tool, circuit, step, batch, output, "warm", order, 1)))
                        for tool in ("sdim", other))
        out.append(None if ours is None or theirs is None else ours / theirs)
    return out


def judge(now: list, base: float | None, limit: float = LIMIT) -> str:
    """"ok", "slow" (over the limit in both orders), "new" (no baseline) or "not measured"."""
    if any(r is None for r in now):
        return "not measured"
    if base is None:
        return "new"
    return "slow" if min(now) >= base * limit else "ok"


def maker_of(cpu: str) -> str | None:
    return next((maker for maker in ("AMD", "Intel") if maker.lower() in cpu.lower()), None)


def baseline_for(cpu: str, cpus: dict) -> tuple[dict, str]:
    """The ratios that a run on `cpu` is held to, from {CPU: ratios}, and whose they are."""
    if cpu in cpus:
        return cpus[cpu], cpu
    maker = maker_of(cpu)
    near = [r for name, r in cpus.items() if maker and maker_of(name) == maker]
    whose = f"the highest of {len(near)} {maker} CPUs" if near else f"the highest of all {len(cpus)} CPUs"
    near = near or list(cpus.values())
    return {cell: max(r[cell] for r in near if cell in r) for cell in dict.fromkeys(c for r in near for c in r)}, whose


def machines(data, whose: str) -> str:
    """The CPU of this run and whose baseline it is held to."""
    return f"CPU: {cpu_of(data)}\nCPU of the baseline: {whose}\n"


def cpu_of(data) -> str:
    return data["header"][-1]["machine"]["cpu"]


def time_cells(cells, args, out: str) -> None:
    """One run of the grid for each (circuit, step, batch, output) of `cells`."""
    for circuit, step, batch, output, other in cells:
        argv = ["--circuits", circuit, "--steps", step, "--tools", f"sdim,{other}", "--out", out, "--repeats", "9",
                "--sdim-repo", args.sdim_repo]
        if batch is not None:
            argv += ["--batches", str(batch)]
        if output is not None:
            argv += ["--outputs", output]
        for item in args.python:
            argv += ["--python", item]
        run.main(argv)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Compare sdim's speed with Stim's on this machine.")
    ap.add_argument("--python", action="append", default=[], metavar="TOOL=PATH")
    ap.add_argument("--sdim-repo", default=str(HERE.parents[1]))
    ap.add_argument("--baseline", default=str(BASELINE))
    ap.add_argument("--update", action="store_true", help="write the measured ratios as the baseline of this CPU")
    args = ap.parse_args(argv)
    os.environ["SDIM_NATIVE_ISA"] = ISA
    given = dict(item.split("=", 1) for item in args.python)
    if "stim" in given and "pymatching" not in given:
        args.python.append(f"pymatching={given['stim']}")

    with tempfile.TemporaryDirectory() as tmp:
        out = str(Path(tmp) / "speed.jsonl")
        time_cells(CELLS, args, out)
        data = load(out)
        new = args.update and not Path(args.baseline).exists()
        cpus = {} if new else json.loads(Path(args.baseline).read_text())["cpus"]
        baseline, whose = ({}, "none") if args.update else baseline_for(cpu_of(data), cpus)
        again = [c for c in CELLS if judge(ratios(data, c), baseline.get(name_of(c))) == "slow"]
        if again:
            time_cells(again, args, out)   # later lines replace the first ones
            data = load(out)

    measured = {name_of(c): ratios(data, c) for c in CELLS}
    if args.update:
        missing = [n for n, r in measured.items() if None in r]
        if missing:
            raise SystemExit(f"no time for {missing}; the baseline is unchanged")
        cpus[cpu_of(data)] = {n: round(sum(r) / len(r), 4) for n, r in measured.items()}
        Path(args.baseline).write_text(json.dumps({"isa": ISA, "cpus": cpus}, indent=2, sort_keys=True) + "\n")
        print(f"wrote {args.baseline}")
        return 0

    print(machines(data, whose))
    print("| cell | against | baseline | now, both orders | verdict |\n|---|---|---:|---:|---|")
    bad = 0
    for cell in CELLS:
        name = name_of(cell)
        base = baseline.get(name)
        verdict = judge(measured[name], base)
        bad += verdict in ("slow", "not measured")
        now = " / ".join("-" if r is None else f"{r:.3f}" for r in measured[name])
        print(f"| {name} | {cell[4]} | {'-' if base is None else f'{base:.3f}'} | {now} | {verdict} |")
    print(f"\n{bad} slow or unmeasured of {len(CELLS)} cells (limit {LIMIT} times the baseline).")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
