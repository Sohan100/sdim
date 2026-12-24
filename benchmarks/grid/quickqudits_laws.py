"""
Do sdim and QuickQudits give the same laws? Single outcomes, pairs, linear combinations and
detectors of 10^6 shots of each, at q = 3, 4, 5, 6 and 9, by the two-sample tests of
benchmarks/compare/harness.py.

    python quickqudits_laws.py --sdim PY --qq PY --out R.json
    python quickqudits_laws.py worker TOOL CIRCUIT Q SHOTS OUT   (used by the above)

The circuits are those of quickqudits_compare.py with more noise (p = 0.02), and a random circuit
without noise. At q = 9 sdim's P is QuickQudits' S followed by Z^5 (the two tools define the phase
gate differently at odd composite q), so QuickQudits gets that pair of gates for each P.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import quickqudits_compare as grid  # noqa: E402  (adds ../compare to sys.path)

CASES = [("rep-3", True), ("rot-3", True), ("rand-8", True), ("rand-8", False), ("rand-5", True)]
QS = [3, 4, 5, 6, 9]
SHOTS = 10**6
CHUNK = 10**5


def worker(tool: str, name: str, q: int, shots: int, out: str) -> None:
    import numpy as np
    from circuits import detector_values
    from harness import StatsAccumulator

    circuit, noisy = name.split("/")[0], name.endswith("/noisy")
    grid.P = 0.02
    np.random.seed(11)
    t = (grid.Sdim if tool == "sdim" else grid.QQ)(circuit, q, noisy)
    if tool == "qq" and q == 9:
        ops = []
        for gate, targets in t.ops:
            ops.append((gate, targets))
            if gate == "S":
                ops += [("Z", targets)] * 5
        t.ops = ops
    built = t.build()
    sample = t.sampler(built)
    ir = t.ir
    # sdim gives a RESET a column of its own beside those of the measurements.
    columns = [name for name, targets in t.ops if name in ("M", "R") for _ in targets]
    columns = [k for k, name in enumerate(columns) if name == "M"]
    acc, det, done = None, None, 0
    while done < shots:
        n = min(CHUNK, shots - done)
        records = np.asarray(sample(n))
        if tool == "sdim":
            records = records[:, columns]
        if ir is not None and tool == "qq":
            records = records[:, ir.record_qudit]
        if acc is None:
            acc = StatsAccumulator(records.shape[1], 0, q, pairs=True)
        acc.add(records, np.zeros((n, 0), dtype=np.int64))
        if ir is not None:
            a, b = detector_values(ir, records)
            if det is None:
                det = StatsAccumulator(a.shape[1], b.shape[1], q, pairs=True)
            det.add(a, b)
        done += n
    result = {"records": acc.to_dict()}
    if det is not None:
        result["detectors"] = det.to_dict()
        if tool == "sdim":   # sdim's own detector sampler against its records
            own, sample = None, t.detector_sampler(built)
            done = 0
            while done < shots:
                n = min(CHUNK, shots - done)
                a, b = sample(n)
                if own is None:
                    own = StatsAccumulator(a.shape[1], b.shape[1], q, pairs=True)
                own.add(a, b)
                done += n
            result["own_detectors"] = own.to_dict()
    with open(out, "w") as f:
        json.dump(result, f)


def main() -> None:
    if sys.argv[1] == "worker":
        tool, name, q, shots, out = sys.argv[2:7]
        worker(tool, name, int(q), int(shots), out)
        return
    ap = argparse.ArgumentParser()
    ap.add_argument("--sdim", required=True)
    ap.add_argument("--qq", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    from harness import compare_stats
    rows = []
    for circuit, noisy in CASES:
        name = f"{circuit}/{'noisy' if noisy else 'clean'}"
        for q in QS:
            got, errors = {}, {}
            for tool, python in (("sdim", args.sdim), ("qq", args.qq)):
                path = os.path.join(tempfile.mkdtemp(), "stats.json")
                p = subprocess.run([python, os.path.abspath(__file__), "worker", tool, name, str(q), str(SHOTS), path],
                                   capture_output=True, text=True, timeout=1800)
                if p.returncode:
                    errors[tool] = p.stderr.strip().splitlines()[-1][:300]
                else:
                    with open(path) as f:
                        got[tool] = json.load(f)
            for tool, reason in errors.items():
                rows.append({"circuit": name, "q": q, "what": "run", "verdict": f"{tool} failed: {reason}"})
            if not errors:
                pairs = [(k, got["sdim"][k], got["qq"][k]) for k in got["qq"]]
                if "own_detectors" in got["sdim"]:
                    pairs.append(("sdim detector sampler", got["sdim"]["own_detectors"], got["qq"]["detectors"]))
                for what, a, b in pairs:
                    c = compare_stats(a, b)
                    rows.append({"circuit": name, "q": q, "what": what,
                                 **{k: c.get(k) for k in ("verdict", "tests", "max_abs_z", "threshold", "failures",
                                                          "where", "mean_z2")}})
            for r in rows[-3:]:
                if r["circuit"] == name and r["q"] == q:
                    print(name, q, r["what"], r["verdict"], r.get("max_abs_z"), r.get("threshold"), flush=True)
            with open(args.out, "w") as f:
                json.dump(rows, f, indent=1)


if __name__ == "__main__":
    main()
