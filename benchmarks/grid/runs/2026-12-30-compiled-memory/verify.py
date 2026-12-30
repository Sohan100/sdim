#!/usr/bin/env python3
"""Replay the compiled-memory endpoint study with Python 3.11+ and the standard library."""
import csv
import hashlib
import io
import random
from collections import defaultdict
from itertools import product
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parent
# Each entry gives detectors, observables, measurements, resets.
SHAPES = {
    "rot-d3": (24, 1, 33, 33),
    "rot-d5": (120, 1, 145, 145),
    "rot-d11": (1320, 1, 1441, 1441),
    "rot-d21": (9240, 1, 9681, 9681),
    "rep-d9": (80, 1, 81, 81),
    "quick-rot-d3-r100": (800, 1, 809, 809),
    "quick-fresh-rot-d3": (24, 1, 33, 33),
}
THREE = ("rot-d3", "rot-d5", "rot-d11")
STEPS = ("frame_sample", "measure_sample")
OUTPUTS = ("default", "packed")
KEY = ("name", "step", "batch", "output", "mode", "tool", "rep")
STOPS = ("worker", "numpy", "package", "native")
HOOKS = tuple(f"{op}{i}" for i in range(4) for op in ("begin", "end"))
END = ("versions", "input", "runner", "reset", "setup", "live", "released", "done")
PARTS = ("anon", "native", "numpy", "python", "support", "other")
MAPS = tuple(f"{where}_{kind}" for where in ("reset", "live")
             for kind in (*PARTS, "huge", "private", "rss", "hwm"))
STATUS = ("held_kib", "peak_kib")
FIELDS = (*KEY, *STOPS, *HOOKS, *END, *MAPS, *STATUS, "grid_estimate_bytes", "result_bytes")
PIECES = ("worker", "numpy", "package", "loader", "versions", "input", "runner", "gc", "setup", "call")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def schedule():
    panels = []
    for rep in range(4):
        for name in SHAPES:
            batches = [1, 64] if name.startswith("quick-") else [1, 64, 1024]
            if name in ("rot-d3", "rot-d11"):
                batches.extend((65536, 1048576))
            for batch, step, output in product(batches, STEPS, OUTPUTS):
                tools = ["sdim", "stim"]
                if step == "measure_sample":
                    tools.append("sdim_measured")
                modes = ["original", "split"]
                if name in THREE and batch <= 1024:
                    modes.append("plain")
                if rep % 2:
                    tools.reverse()
                    modes.reverse()
                panels.append([(name, step, batch, output, mode, tool, rep)
                               for mode in modes for tool in tools])
    random.Random(40210).shuffle(panels)
    require(len(panels) == 368, "Panel count")
    return [key for panel in panels for key in panel]


def read_sample(key, record):
    name, step, batch, output, mode, tool, rep = key
    require(None not in record and tuple(record[k] for k in KEY) == tuple(map(str, key)), f"Schedule {key}")
    n = (4 if tool == "stim" else 2) if mode == "split" else 0
    blanks = set(HOOKS[2*n:])
    if mode == "original":
        blanks.update(("numpy", "package", "native"))
    require({k for k, v in record.items() if v == ""} == blanks, f"Missing endpoint {key}")
    v = {k: int(record[k]) for k in (*STOPS, *HOOKS, *END, *MAPS, *STATUS) if k not in blanks}
    require(all(a >= 0 and a % 4 == 0 for a in v.values()), f"Invalid page count {key}")
    for where in ("reset", "live"):
        require(sum(v[where + "_" + s] for s in PARTS) == v[where], f"Mapping totals {key}")
        require(v[where + "_huge"] <= v[where + "_anon"] and v[where + "_native"] > 0
                and v[where + "_private"] <= v[where], f"Mapping attribution {key}")
    require(v["peak_kib"] >= v["held_kib"] and v["live_hwm"] == v["peak_kib"], f"Peak {key}")
    nd, no, nm, nr = SHAPES[name]
    widths = (nd, no) if step == "frame_sample" else (nm + (nr if tool == "sdim" else 0),)
    packed = output == "packed"
    size = batch * sum((w + 7) // 8 if packed else w for w in widths)
    estimate = batch * (nd + no if step == "frame_sample" else nm) / (8 if packed else 1)
    require(size == int(record["result_bytes"]) and estimate == float(record["grid_estimate_bytes"]),
            f"Returned bytes or estimate {key}")
    row = dict(worker=v["worker"])
    if mode == "split":
        loader = sum(v[f"end{i}"] - v[f"begin{i}"] for i in range(n))
        row.update(numpy=v["numpy"] - v["worker"], package=v["native"] - v["numpy"] - loader,
                   loader=loader, versions=v["versions"] - v["native"])
    else:
        row["initial"] = v["versions"] - v["worker"]
    for column, start, stop in (("input", "versions", "input"), ("runner", "input", "runner"),
                                ("gc", "runner", "reset"), ("setup", "reset", "setup"),
                                ("call", "setup", "live")):
        row[column] = v[stop] - v[start]
    require(sum(row.values()) == v["live"], f"Nonadditive decomposition {key}")
    row.update(before_setup=v["reset"], live=v["live"], released=v["released"],
               held=v["held_kib"], peak=v["peak_kib"], anon=v["live_anon"],
               mapped_native=v["live_native"], mapped_numpy=v["live_numpy"], returned=size / 1024)
    return row


def samples():
    data = {}
    with (ROOT / "endpoints.csv").open(encoding="ascii", newline="") as f:
        rows = csv.DictReader(f)
        require(tuple(rows.fieldnames) == FIELDS, "Endpoint layout")
        for key, rec in zip(schedule(), rows, strict=True):
            require(key not in data, "Duplicate worker")
            data[key] = read_sample(key, rec)
    require(len(data) == 2200, "Worker count")
    return data


def to_csv(rows):
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue().encode("ascii")


def averages(group):
    require(len(group) in (4, 12), "Expected one or three four-worker sets")
    return {col: mean(r[col] for r in group) for col in group[0]}


def compare(left, right, stat):
    require(len(left) == len(right) == 4, "Unmatched pairs")
    return {col: stat(a[col] - b[col] for a, b in zip(left, right, strict=True)) for col in left[0]}


def fmt(vals):
    # Keep KiB as the unit in the CSV files. Round only after calculating each statistic.
    return {name + "_kib": f"{x:.6f}" for name, x in vals.items()}


def case_tables(data):
    groups = defaultdict(list)
    for (name, step, batch, output, mode, tool, rep), values in sorted(data.items()):
        if mode == "split":
            group = groups[name, step, batch, output, tool]
            require(rep == len(group), "Repetition order")
            group.append(values)
    stats, diffs = [], []
    for key, group in groups.items():
        name, step, batch, output, tool = key
        info = dict(name=name, step=step, batch=batch, output=output, tool=tool)
        stats.append(dict(**info, **fmt(averages(group))))
        if tool != "stim":
            stim = groups[name, step, batch, output, "stim"]
            for f in (mean, median):
                diffs.append(dict(**info, statistic=f.__name__, **fmt(compare(group, stim, f))))
    require(len(stats) == 230 and len(diffs) == 276, "Group counts")
    return {"stages.csv": to_csv(stats), "differences.csv": to_csv(diffs)}


def controls(data):
    group = defaultdict(list)
    for key, record in data.items():
        name, step, batch, output, mode, tool, rep = key
        if mode != "split":
            measured = data[name, step, batch, output, "split", tool, rep]
            for field in ("before_setup", "setup", "call", "live", "held", "peak"):
                group[tool, mode, field].append(measured[field] - record[field])
    rows = []
    for (tool, mode, field), deltas in sorted(group.items()):
        size = 368 if mode == "original" else 144
        require(len(deltas) == (size // 2 if tool == "sdim_measured" else size), "Control pairs")
        rows.append(dict(tool=tool, control=mode, field=field, pairs=len(deltas),
                         median_kib=median(deltas), mean_kib=f"{mean(deltas):.6f}",
                         min_kib=min(deltas), max_kib=max(deltas)))
    require(len(rows) == 36, "Control count")
    return to_csv(rows)


def markdown(data):
    headings = ("Worker", "NumPy", "Package", "Extension", "Versions", "Input", "Runner", "GC",
                "Setup", "Call", "Before setup", "Live", "Held", "Peak")
    columns = (*PIECES, "before_setup", "live", "held", "peak")
    text = ["# One-shot memory by stage", "",
            "Arithmetic means in MiB. Each circuit uses four workers per tool. The three-circuit mean",
            "uses all 12. The columns through Call sum to Live before rounding. Before setup is",
            "the subtotal through GC. Held and Peak use the grid's separate status counters.",
            "See [the method](README.md) for the loader intervals and output definitions.", ""]
    for step, heading, tool in (("frame_sample", "Frames", "sdim"),
                                ("measure_sample", "Measurements only", "sdim_measured"),
                                ("measure_sample", "Measurements including SDIM reset records", "sdim")):
        text.extend([f"## {heading}", ""])
        for output in ("packed", "default"):
            text.extend(["### " + output.capitalize(), "",
                         "| Circuit | Tool | " + " | ".join(headings) + " |",
                         "| --- | --- |" + " ---: |" * len(headings)])
            for name in (*THREE, "Mean"):
                members = THREE if name == "Mean" else (name,)
                sides = {}
                for version in (tool, "stim"):
                    group = [data[n, step, 1, output, "split", version, rep]
                             for n in members for rep in range(4)]
                    sides[version] = averages(group)
                sides["SDIM minus Stim"] = {k: sides[tool][k] - sides["stim"][k] for k in columns}
                for label, values in sides.items():
                    fields = " | ".join(f"{values[k] / 1024:.3f}" for k in columns)
                    text.append(f"| {name} | {label} | {fields} |")
            text.append("")
    return ("\n".join(text).rstrip() + "\n").encode("utf-8")


def replay():
    data = samples()
    return {**case_tables(data), "controls.csv": controls(data), "one-shot.md": markdown(data)}


def verify():
    outputs = replay()
    for name, expected in outputs.items():
        require((ROOT / name).read_bytes() == expected, f"Changed result {name}")
    manifest = {}
    for line in (ROOT / "SHA256SUMS").read_text(encoding="ascii").splitlines():
        checksum, name = line.split("  ", 1)
        require(name not in manifest, "Duplicate digest")
        manifest[name] = checksum
    require(set(manifest) == {"README.md", "verify.py", "endpoints.csv", *outputs}, "Digest inventory")
    for name, checksum in manifest.items():
        require(hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == checksum, f"Digest {name}")
    print(f"Replayed 2,200 workers, 230 stage rows, 138 comparisons and {len(manifest)} digests.")


if __name__ == "__main__":
    verify()
