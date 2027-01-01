"""
Peak memory of the cells the reference tool does not win, in stages, one process per cell and tool.

    python stages.py FIRST.jsonl --out stages.jsonl [--python TOOL=PATH] [--sdim-repo DIR]
    python stages.py --table stages.jsonl

FIRST.jsonl is a results file of mode "first". The stages, in MiB, are: a, Python and NumPy; b,
the import of the package; c, what a first call of the same step on a tiny circuit loads; d, what
the cell's input and call add after that. The table gives d alone next to the total, so a loss
that comes only from what is loaded before the call can be told from one that does not.
SDIM_ variables are passed on to every process.
"""

from __future__ import annotations

import argparse
import gc
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.append(str(HERE.parent / "compare"))

# The package a tool's stage b imports. PyMatching's cells need Stim for their input.
PACKAGES = {"sdim": ("sdim",), "stim": ("stim",), "xtim": ("xtim",), "pymatching": ("stim", "pymatching")}
TINY = {"family": "repetition", "L": 3, "noise": "dep", "p": 0.001}
MARGIN = 0.03


def _mb(field: str = "VmRSS") -> float:
    with open("/proc/self/status") as f:
        return next(int(line.split()[1]) / 1024 for line in f if line.startswith(field + ":"))


def one(tool: str, circuit: str, step: str, batch: str, output: str, repo: str) -> dict:
    """The stages of one cell, in this process, which has to be new."""
    import importlib

    import numpy  # noqa: F401
    a = _mb()
    if tool == "sdim":
        sys.path[:0] = [repo, str(Path(repo) / "shepherd" / "src")]
    for name in PACKAGES[tool]:
        importlib.import_module(name)
    b = _mb()
    from api import Args
    from cells import CIRCUITS
    from circuits import Spec, build
    from worker import load_tool
    module = load_tool(HERE / "tools" / f"{tool}.py")
    size = None if batch == "-" else int(batch)
    form = None if output == "-" else output

    def call(spec_dict, shots):
        spec = Spec.from_dict(spec_dict)
        case = getattr(module.Runner(build(spec), spec, Args(repo=repo)), step)(shots, form)
        case.run(*(() if case.prepare is None else (case.prepare(),)))

    call(TINY, None if size is None else 1)
    gc.collect()
    c = _mb()
    with open("/proc/self/clear_refs", "w") as f:
        f.write("5")
    call(CIRCUITS[circuit]["spec"], size)
    peak = _mb("VmHWM")
    return {"a": a, "b": b - a, "c": c - b, "d": peak - c, "total": peak, "numba": "numba" in sys.modules}


def lost_cells(path: str) -> dict:
    """{cell: (tools the reference does not win it against, {tool: peaks of both orders})} of a first-mode file."""
    from results import load
    from wins import _by_row, _peaks
    lost = {}
    for key, tools in _by_row(load(path)).items():
        circuit, step, batch, output, mode, _threads = key
        if mode != "first":
            continue
        peaks = {name: _peaks(orders) for name, orders in tools.items()}
        ours = peaks.get("sdim")
        if not ours or any(v is None for v in ours):
            continue
        rivals = [name for name, v in peaks.items() if not name.startswith("sdim") and all(x is not None for x in v)
                  and not all(s <= o * (1 - MARGIN) for s, o in zip(ours, v))]
        if rivals:
            lost[(circuit, step, batch, output)] = (rivals, peaks)
    return lost


def measure(args) -> None:
    from run import drop_page_cache, python_of, tools
    print("page cache " + drop_page_cache(), file=sys.stderr)
    found = tools()
    given = dict(item.split("=", 1) for item in args.python)
    with open(args.out, "w") as out:
        for key, (rivals, peaks) in sorted(lost_cells(args.results).items(), key=str):
            circuit, step, batch, output = key
            others = [n for n in ("stim", "xtim", "pymatching") if n in peaks and all(peaks[n])]
            for tool in ["sdim"] + others:
                argv = [python_of(found[tool][1], given), str(HERE / "stages.py"), "--one", tool, circuit, step,
                        "-" if batch in (None, "") else str(batch), output or "-", args.sdim_repo]
                p = subprocess.run(argv, capture_output=True, text=True, timeout=600)
                result = json.loads(p.stdout.splitlines()[-1]) if p.returncode == 0 else {
                    "error": p.stderr.strip().splitlines()[-1:]}
                out.write(json.dumps({"key": list(key), "tool": tool, "lost_to": rivals, **result}) + "\n")
                out.flush()


def table(path: str) -> str:
    from wins import RESET_NOTE
    cells: dict = {}
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            cells.setdefault(tuple(r["key"]), {})[r["tool"]] = r
    rows, count = [], {}
    for key, tools in cells.items():
        ours = tools["sdim"]
        for name in ours["lost_to"]:
            theirs = tools[name]
            only = ours["d"] - theirs["d"] <= MARGIN * theirs["total"]
            tally = count.setdefault(name, [0, 0])
            tally[0] += only
            tally[1] += 1
            label = " ".join(str(v) for v in key if v not in (None, ""))
            rows.append(f"| {label} | {name} | {ours['total']:.0f} | {theirs['total']:.0f} | {ours['d']:.1f} "
                        f"| {theirs['d']:.1f} | {'yes' if only else 'no'} |")
    head = ["# Peak memory of the cells not won, total and what the cell adds (MiB)", "",
            "d is what the cell's input and call add after everything they load is loaded. \"Only loading\" "
            "says that sdim's d is not above the other's by more than 3 % of the other's total.", ""]
    head += [f"- {name}: {only} of {all_} cells not won come only from what is loaded" for name, (only, all_)
             in sorted(count.items())]
    if any(key[1] in ("measure_first", "measure_sample") for key in cells):
        head += ["", RESET_NOTE]
    head += ["", "| cell | against | sdim total | other total | sdim d | other d | only loading |",
             "|---|---|---:|---:|---:|---:|---|"]
    return "\n".join(head + rows) + "\n"


def main(argv=None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["--one"]:
        print(json.dumps(one(*argv[1:])))
        return
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("results", nargs="?")
    ap.add_argument("--out")
    ap.add_argument("--table", help="print the table of a file that --out wrote")
    ap.add_argument("--python", action="append", default=[], metavar="TOOL=PATH")
    ap.add_argument("--sdim-repo", default=str(HERE.parents[1]))
    args = ap.parse_args(argv)
    if args.table:
        sys.stdout.write(table(args.table))
    elif args.results and args.out:
        measure(args)
    else:
        ap.error("give a results file and --out, or --table")


if __name__ == "__main__":
    main()
