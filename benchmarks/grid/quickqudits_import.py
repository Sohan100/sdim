"""Time to import each tool in a new process, with everything its first call needs.

    python quickqudits_import.py OUT.json --sdim PY --qq PY
"""
import argparse
import json
import os
import subprocess

CODE = {"sdim": "import sdim, sdim.circuit_io; sdim.Program, sdim.Circuit",
        "qq": "import quickqudits; quickqudits.io"}
TIMED = ("import resource, time; a = time.perf_counter(); {}; b = time.perf_counter(); "
         "print(b - a, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)")

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("--sdim", required=True)
ap.add_argument("--qq", required=True)
ap.add_argument("--runs", type=int, default=9)
args = ap.parse_args()
env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
           NUMBA_NUM_THREADS="1")
rows = {tool: [] for tool in CODE}
for run in range(args.runs):
    for tool in (("sdim", "qq") if run % 2 else ("qq", "sdim")):
        out = subprocess.run(["taskset", "-c", "2", getattr(args, tool), "-c", TIMED.format(CODE[tool])],
                             env=env, capture_output=True, text=True, check=True, cwd="/")
        rows[tool].append([float(v) for v in out.stdout.split()])
summary = {tool: {"seconds": sorted(r[0] for r in v)[len(v) // 2], "rss_mb": sorted(r[1] for r in v)[len(v) // 2],
                  "runs": v} for tool, v in rows.items()}
json.dump(summary, open(args.out, "w"), indent=1)
print({t: (round(s["seconds"] * 1e3, 1), round(s["rss_mb"])) for t, s in summary.items()})
