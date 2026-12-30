"""Recompute paired import memory and bytecode checks from the included records."""

import argparse
import csv
import hashlib
import io
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median


HERE = Path(__file__).resolve().parent
INPUTS = HERE / "inputs"
RUNS = ("stock", "compiled", "postflight")
TOOLS = ("sdim", "stim", "xtim", "pymatching", "quickqudits", "stim+pymatching")
ENVS = ("sdim", "stim", "xtim", "quickqudits")
VERSIONS = {
    "sdim": "2.0.1", "stim": "1.16.0", "xtim": "4.4.0",
    "pymatching": "2.4.0", "quickqudits": "1.0.1", "numpy": "2.5.5",
}
TRACES = ("pyc-before.json", "pyc-after.json") + tuple(f"{x}-compile.json" for x in ENVS)
BUILDS = ("grid-pyc-audit.py", "grid-compile.py", "commit", "grid-commit", "benchmarks.sha")
COMMON = ("wheels.sha", "native.sha", "source.sha", "harness.sha", "stim-frozen",
          "xtim-frozen", "quickqudits-frozen", "import-peak.py")
PYC = ("site", "sdim", "shepherd", "grid", "compare")


def check(ok, label):
    if not ok:
        raise ValueError(label)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def provenance():
    with (INPUTS / "provenance.csv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    check(tuple(x["run"] for x in rows) == RUNS, "run list")
    for x in rows:
        check(x["tree"] == "f95619ee1125b01d49c772c0e88c15ad84f1354a", "tree")
        check(x["peaks.jsonl"] == sha(INPUTS / (x["run"] + ".jsonl")), "probe digest")
    for name in COMMON + BUILDS + TRACES:
        active = rows if name in COMMON else rows[1:]
        value = active[0][name]
        check(re.fullmatch("[0-9a-f]{64}", value) is not None, name)
        check(all(x[name] == value for x in active), name)
        if name not in COMMON:
            check(not rows[0][name], "unexpected stock cache evidence")
        if name in TRACES:
            check(sha(INPUTS / name) == value, name)
    return rows[1]


def schedule():
    for run in range(12):
        offset = run // 2
        sequence = TOOLS[offset:] + TOOLS[:offset]
        if run % 2:
            sequence = sequence[::-1]
        for position, tool in enumerate(sequence):
            scopes = ("direct", "numpy")
            if (position + offset) % 2:
                scopes = scopes[::-1]
            for scope in scopes:
                yield run, position, tool, scope


def probes(run):
    with (INPUTS / (run + ".jsonl")).open(encoding="utf-8") as f:
        records = [json.loads(line) for line in f]
    check(len(records) == 144, "probe count")
    for key, row in zip(schedule(), records):
        check(tuple(row[k] for k in ("run", "position", "tool", "scope")) == key, "order")
        tool, scope = key[2:]
        versions = {k: VERSIONS[k] for k in tool.split("+") + ["numpy"]}
        check(row["python"] == "3.12.15" and row["versions"] == versions, "versions")
        if tool == "sdim":
            check(row["loaded"] == (["numpy"] if scope == "numpy" else []), "lazy import")
        for phase in ("initial", "baseline", "imported"):
            data = row[phase]
            check(set(data) == {"VmHWM", "VmRSS", "smaps_Rss"}, "counters")
            check(all(type(v) is int and v > 0 for v in data.values()), "memory values")
            check(data["VmHWM"] >= data["VmRSS"], "high-water mark")
        if scope == "direct":
            check(row["initial"] == row["baseline"], "direct baseline")
    return records


def measurements(row):
    base = row["baseline"]["smaps_Rss"]
    after = row["imported"]["smaps_Rss"]
    return {"baseline": base, "after": after, "added": after - base,
            "hwm": row["imported"]["VmHWM"]}


def comparison():
    result = []
    ref = probes(RUNS[0])
    for trial in RUNS[1:]:
        groups = defaultdict(list)
        for x, y in zip(ref, probes(trial)):
            check(x["loaded"] == y["loaded"], "module list")
            a, b = measurements(x), measurements(y)
            for field in a:
                groups[x["tool"], x["scope"], field].append((a[field], b[field]))
        for (tool, scope, field), pairs in groups.items():
            check(len(pairs) == 12, "matched pairs")
            left, right = zip(*pairs)
            delta = [b - a for a, b in pairs]
            result.append(dict(
                reference=RUNS[0], probe=trial, tool=tool, scope=scope, metric=field,
                pairs=len(pairs), reference_kib=median(left), probe_kib=median(right),
                paired_delta_kib=median(delta), lower=sum(d < 0 for d in delta),
                equal=delta.count(0), higher=sum(d > 0 for d in delta),
            ))
    check(len(result) == 96, "comparison coverage")
    return result


def load(name):
    return json.loads((INPUTS / name).read_bytes())


def inventory(meta):
    before = load("pyc-before.json")
    after = load("pyc-after.json")
    check({k: v for k, v in after.items() if k not in ("failures", "workers")} == before,
          "inventory changed during run")
    check(before["driver"] == meta["grid-pyc-audit.py"], "audit driver")
    check(before["commit"] == "3def83e362389202f3b4f41a23c0149e8bb8426f", "commit")
    check(before["grid"] == "d96b92103c574cceb0136de97109a93010a38c31d022f19efc627638f245dcdd",
          "grid worker")
    check(set(before["interpreters"]) == set(ENVS), "environment names")
    check(len(set(before["prefix"].values())) == 4, "environment count")
    counts = {}
    for label, entry in before["inventory"].items():
        n = entry["counts"]["python"]
        check(n > 0 and entry == {"counts": {"python": n, "timestamp": n}, "issues": []},
              "timestamp inventory")
        counts[label] = n
    local = sum(counts[k] for k in ("input.sdim", "input.shepherd", "grid", "compare"))
    check(len(counts) == 8 and sum(counts.values()) == 15811, "source inventory")
    for tool in ENVS:
        spec = before["interpreters"][tool]
        check(spec == dict(version="3.12.15", tag="cpython-312", magic="cb0d0d0a"), tool)
        data = load(tool + "-compile.json")
        n = counts[f"venv.{tool}.0"] + (local if tool == "sdim" else 0)
        check(data["tool"] == tool and data["version"] == spec["version"], tool)
        check(data["magic"] == spec["magic"] and not data["failed"], tool)
        check(data["before"] == data["exit"] == 0 and data["entries"] == data["after"] == n,
              "compiler inventory")
    check(not after["failures"], "failed loader control")
    return after["workers"]


def loaders(workers):
    traces = []
    total = Counter()
    labels = set()
    observed = set()
    check(len(workers) == 13, "control count")
    for index, worker in enumerate(workers, start=1):
        step, batch, output = worker["cell"]
        tool = worker["tool"]
        labels.add(tool)
        observed.add((tool, step))
        scripted = step == "script"
        check(worker["recorded_peak"] is (not scripted), "peak availability")
        check((worker["script"] is not None) == scripted, "script child")
        for role in ("parent", "script"):
            process = worker[role]
            if process is None:
                continue
            check(process["misses"] == [], "source fallback")
            matches = Counter(process["matches"])
            check(not set(matches).difference(PYC + ("other", "site_so", "sdim_so")),
                  "unexpected match category")
            check(all(type(v) is int and v > 0 for v in matches.values()), "loader counts")
            check(matches["site"] > 0, "package coverage")
            if role == "parent":
                check(matches["grid"] and matches["compare"], "adapter coverage")
            if tool.startswith("sdim"):
                check(matches["sdim"] and matches["sdim_so"], "SDIM coverage")
                if role == "script":
                    check(matches["shepherd"], "script decoder coverage")
            total.update(matches)
            traces.append(dict(
                worker=index, tool=tool, circuit=worker["circuit"], step=step,
                batch=batch, output=output, role=role,
                recorded_peak=int(worker["recorded_peak"]) if role == "parent" else None,
                **{k: matches[k] for k in PYC + ("other", "site_so", "sdim_so")},
                counted_pyc=sum(matches[k] for k in PYC), misses=len(process["misses"]),
            ))
    expected = set(ENVS) | {"pymatching", "sdim_measured", "sdim_method_phase", "sdim_reference_phase"}
    check(labels == expected and len(observed) == 13, "adapter set")
    check(len(traces) == 15 and sum(x["recorded_peak"] for x in workers) == 11, "trace count")
    check(sum(total[k] for k in PYC) == 3946, "bytecode observations")
    check(total["site_so"] + total["sdim_so"] == 215, "extension observations")
    return traces


def encoded(rows):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode("utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Write both CSVs into a new directory.")
    args = parser.parse_args()
    meta = provenance()
    records = comparison()
    traces = loaders(inventory(meta))
    tables = {"comparison.csv": encoded(records), "loaders.csv": encoded(traces)}
    if args.output:
        args.output.mkdir()
        for name, data in tables.items():
            (args.output / name).write_bytes(data)
    else:
        for name, data in tables.items():
            check((HERE / name).read_bytes() == data, "replay mismatch in " + name)
    print("Checked 432 probes, 13 loader controls and 2 child traces.")
    for run in RUNS[1:]:
        rows = [r for r in records if r["probe"] == run and r["metric"] == "after"]
        print(run, sum(r["lower"] for r in rows), "of 144 lower post-import RSS")


if __name__ == "__main__":
    main()
