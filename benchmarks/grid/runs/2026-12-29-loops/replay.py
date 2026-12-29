"""Recreate the public grid and folded model timing tables."""
import argparse
import csv
from hashlib import sha256
from itertools import product
from math import isclose, sqrt
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parent
BASE = "7cc2786520121e1f93e1bfab7aa5b87921217a70"
HEAD = "3def83e362389202f3b4f41a23c0149e8bb8426f"
GRID = {BASE: "../2026-12-29/comparisons.csv", HEAD: "../2026-12-29-recheck/comparisons.csv"}
FILES = {
    "sizes.csv": "5628e68da44eedac424543e6c269604792d024f82fe062eaf84cfb710b3da6d1",
    "times.csv": "2e635cc801de855c52f6d26fa0829e85f012167b06b885c66dd43d5e3ac0dbec",
    GRID[BASE]: "5196a8d604ddf5a12c81f34a4310f71a3cdc6e7f6d00909a349ce653efd9e22f",
    GRID[HEAD]: "43cd88b60c1920d85a22d506625bf9570bd01f0f254249d6f27c9c2d6abd37cd",
}
CASES = ("rot-d3-r5000", "rot-d5-r1000")
METHODS = {
    "public": "Public flat model",
    "parse": "Read circuit",
    "private": "Shepherd folded model",
    "held": "Shepherd with circuit held",
    "constructor": "Folded constructor",
    "unroll": "Expand existing folded model",
    "private_flat": "Shepherd then expand",
    "sections": "Shepherd then line sections",
}


def check(ok, detail):
    if not ok:
        raise ValueError(detail)


def read(name):
    path = ROOT / name
    check(sha256(path.read_bytes()).hexdigest() == FILES[name], name)
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def load():
    dims = read("sizes.csv")
    check(tuple(r["circuit"] for r in dims) == CASES, "circuit counts")
    for row in dims:
        check(all(int(v) > 0 for k, v in row.items() if k != "circuit"), row["circuit"])
    clocks = {}
    for row in read("times.csv"):
        k = row["revision"], row["circuit"], row["method"], int(row["order"])
        calls = int(row["calls_per_repeat"])
        seconds = [float(row[f"seconds_{i}"]) for i in range(1, 6)]
        check(k not in clocks and min(seconds) > 0 and calls >= 1, k)
        clocks[k] = median(seconds) * 1000
    check(set(clocks) == set(product(GRID, CASES, METHODS, range(2))), "method coverage")
    pairs = {}
    for rev, path in GRID.items():
        for r in read(path):
            if (r["mode"], r["step"], r["tool"]) != ("warm", "loop_dem", "stim"):
                continue
            k = rev, r["circuit"]
            check(k not in pairs and r["unit"] == "s/call" and int(r["threads"]) == 1, k)
            sides = [[float(r[f"{who}_{i}"]) * 1000 for i in range(2)] for who in ("sdim", "other")]
            check(all(min(vals) > 0 for vals in sides), k)
            values = [sqrt(a * b) for a, b in sides]
            ratio = values[0] / values[1]
            check(isclose(ratio, float(r["ratio"]), rel_tol=1e-10), k)
            pairs[k] = (*values, ratio)
    check(set(pairs) == set(product(GRID, CASES)), "grid coverage")
    return dims, clocks, pairs


def table(dims, clocks, pairs):
    lines = [
        "# Loop conversion timings", "",
        "Times are milliseconds per call. See [what each method returns](README.md).", "",
        "## Archived comparison", "",
        "Both times are geometric means of the two tool-order medians. The ratio is SDIM time divided by Stim time.", "",
        "| Revision | Circuit | SDIM | Stim | Ratio |",
        "|---|---|---:|---:|---:|",
    ]
    for (rev, case), (a, b, ratio) in sorted(pairs.items(), key=lambda v: (v[0][0] != BASE, v[0][1])):
        lines.append(f"| {rev[:8]} | {case} | {a:.5f} | {b:.5f} | {ratio:.2f} |")
    lines.extend([
        "", "## Folded and expanded models beside the archived Stim results", "",
        "Each row uses one repeated circuit. The SDIM diagnostic reverses method order.",
        "Stim comes from the corresponding archived grid, which reverses tool order.",
        "Each value is the geometric mean of the two order medians in milliseconds per warm call.",
        "These separate experiments do not give a paired speedup.", "",
        "| Revision | Circuit | Shepherd folded | Shepherd then expand | Stim in the grid |",
        "|---|---|---:|---:|---:|",
    ])
    for rev, case in product(GRID, CASES):
        folded, expanded = (
            sqrt(clocks[rev, case, key, 0] * clocks[rev, case, key, 1])
            for key in ("private", "private_flat")
        )
        stim = pairs[rev, case][1]
        lines.append(f"| {rev[:8]} | {case} | {folded:.5f} | {expanded:.5f} | {stim:.5f} |")
    lines.extend([
        "", "## Separate SDIM measurements", "",
        "The second worker reverses the method order. Each column gives a median of five repeats.",
        "The combined column takes the geometric mean of the two medians. Each method is a full timed call.", "",
        "| Revision | Circuit | Method | Forward | Reverse | Combined |",
        "|---|---|---|---:|---:|---:|",
    ])
    for rev, case, method in product(GRID, CASES, METHODS):
        a, b = [clocks[rev, case, method, i] for i in range(2)]
        lines.append(f"| {rev[:8]} | {case} | {METHODS[method]} | {a:.5f} | {b:.5f} | {sqrt(a*b):.5f} |")
    lines.extend([
        "", "## Representation sizes", "",
        "The two revisions agreed on all counts. Walk bytes and column bytes cover different objects.",
        "Neither count includes the full resident memory of the worker.", "",
        "| Circuit | Core rows | Expanded rows | Noise gates visited | Interior repeats | Walk bytes | Mechanisms | Flat column bytes |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for row in dims:
        keys = ("core_rows", "expanded_rows", "walked", "interior_repeats", "walk_bytes", "mechanisms", "column_bytes")
        fields = " | ".join(f"{int(row[k]):,}" for k in keys)
        lines.append(f"| {row['circuit']} | {fields} |")
    return "\n".join(lines) + "\n"


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--write", action="store_true")
    args = cli.parse_args()
    data = table(*load()).encode()
    path = ROOT / "tables.md"
    if args.write:
        path.write_bytes(data)
    check(data == path.read_bytes(), "tables.md")
    print("Four grid pairs, 64 method medians and 320 repeat measurements verified")


if __name__ == "__main__":
    main()
