#!/usr/bin/env python3
"""Recalculate the SDIM timing tables from the supplied CSV files. Requires Python 3.11+."""
import csv
import hashlib
import io
import itertools
import math
import random
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parent
MODES = ("original", "precompiled")
LANES = {"lower-probe": 12, "lower-control": 6, "upper-probe": 12, "upper-control": 6}
STAGES = ("frame_sample", "dem_sample", "measure_sample")


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def as_csv(rows):
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue().encode("utf8")


def read_csv(path, columns):
    with path.open(encoding="utf8", newline="") as stream:
        records = csv.DictReader(stream)
        require(records.fieldnames == columns, "Unexpected fields in " + path.name)
        rows = list(records)
    require(all(None not in x and None not in x.values() for x in rows), "Missing or extra fields")
    return rows


def circuits():
    sizes = [("rotated", 5, 290), ("rotated", 9, 1602), ("unrotated", 5, 482),
             ("repetition", 9, 162), ("repetition", 27, 1458)]
    for q, p, noise, (name, n, width) in itertools.product(
        [2, 3, 5, 7, 65537, 1000003, 2147483629], [0.001, 0.01], ["biased10", "dep"], sizes
    ):
        yield f"{name}-L{n}-r{n}-d{q}-{noise}-p{p:g}", width


def grid(path):
    """Each sweep provides a first-call duration and five values in seconds per shot."""
    fields = ["cell"]
    for role in ("qudits", "before"):
        fields += [role + "_shots", role + "_first_s"] + [f"{role}_s_per_shot_{i}" for i in range(1, 6)]
    records = read_csv(path, fields)
    require(len(records) == 420, "Incomplete sweep")
    result = []
    for record, ((key, width), step) in zip(records, itertools.product(circuits(), STAGES), strict=True):
        cell = key + "/" + step
        require(record["cell"] == cell, "Unexpected sweep cell")
        times = {}
        for role in ("qudits", "before"):
            n = int(record[role + "_shots"])
            first = float(record[role + "_first_s"])
            values = [float(record[f"{role}_s_per_shot_{i}"]) for i in range(1, 6)]
            require(4096 <= n <= min(2**20, 2**29 // width), cell + " batch")
            require(all(x > 0 and math.isfinite(x) for x in (first, *values)), cell + " duration")
            times[role] = n, first, median(values)
        na, fa, a = times["qudits"]
        nb, fb, b = times["before"]
        result.append(dict(cell=cell, qudits_shots=na, before_shots=nb, equal=int(na == nb),
                           qudits_ns=1e9 * a, before_ns=1e9 * b, ratio=a / b, over5=int(a > 1.05 * b),
                           reverse_over5=int(b > 1.05 * a), first_ratio=fa / fb))
    return result


def selected_cases(path):
    selected = {}
    for row in grid(path / "selection.csv"):
        if row["over5"]:
            key, stage = row["cell"].split("/")
            require(key not in selected, "More than one selected stage per circuit")
            selected[key] = stage, (row["before_shots"], row["qudits_shots"])
    require(len(selected) == 9, "Unexpected size of the original selection")
    return selected


def read_pairs(path, selected):
    fields = ["mode", "lane", "pair", "order", "position", "cell", "shots", "previous_measure"]
    fields.extend(f"{r}_ns_{i}" for r in ("base", "new") for i in range(1, 14))
    rows = read_csv(path / "paired-ns.csv", fields)
    require(len(rows) == len(MODES) * sum(LANES.values()) * len(selected), "Pair count")
    stream = iter(rows)
    timings = {}
    for mode in MODES:
        for lane, rounds in LANES.items():
            ceiling = min if lane.startswith("lower") else max
            for i in range(rounds):
                order = list(selected)
                random.Random(12345 + 911 * i).shuffle(order)
                prior = 0
                for j, key in enumerate(order):
                    stage, sizes = selected[key]
                    n = ceiling(sizes)
                    require(n > 65536, "Expected thirteen calls at the selected batch")
                    row = next(stream)
                    header = [mode, lane, i + 1, "BA" if i % 2 else "AB", j + 1, key + "/" + stage, n, prior]
                    require([row[k] for k in fields[:8]] == [str(x) for x in header], "Pair order, cell or batch")
                    for role in ("base", "new"):
                        ns = [int(row[f"{role}_ns_{k}"]) for k in range(1, 14)]
                        require(min(ns) > 0, "Nonpositive duration")
                        timings[mode, lane, i, key, role] = dict(
                            first_us=ns[0] / 1000, second_us=ns[1] / 1000,
                            warm_ns=median(ns[-7:]) / n, prior=prior
                        )
                    if stage == "measure_sample":
                        prior = 1
    return timings


def summarize(pairs):
    row = dict(pairs=len(pairs))
    for metric in ("first_us", "second_us", "warm_ns"):
        ratios = [item["new"][metric] / item["base"][metric] for item in pairs]
        row["base_" + metric] = median(item["base"][metric] for item in pairs)
        row["new_" + metric] = median(item["new"][metric] for item in pairs)
        row["delta_" + metric] = median(item["new"][metric] - item["base"][metric] for item in pairs)
        row["ratio_" + metric] = median(ratios)
        if metric != "second_us":
            for i, label in enumerate(("ab", "ba")):
                subset = [r for item, r in zip(pairs, ratios, strict=True) if item["index"] % 2 == i]
                row[f"{label}_{metric}"] = median(subset) if subset else ""
            row["wins_" + metric] = sum(x < 1 for x in ratios)
            row["over5_" + metric] = sum(x > 1.05 for x in ratios)
    return row


def by_position(selected, timings):
    """Pool first 16-shot measurement calls by position, keeping instrumentation separate."""
    results = []
    for mode, kind, prior in itertools.product(MODES, ("control", "probe"), (0, 1)):
        data = []
        for lane, rounds in LANES.items():
            if lane.endswith(kind):
                for i in range(rounds):
                    pairs = []
                    for key, (stage, _) in selected.items():
                        if stage == "measure_sample" and timings[mode, lane, i, key, "base"]["prior"] == prior:
                            pairs.append(dict(index=i, base=timings[mode, lane, i, key, "base"],
                                              new=timings[mode, lane, i, key, "new"]))
                    require(len(pairs) == (6 if prior else 1), "Unexpected measurement positions")
                    data.extend(pairs)
        results.append(dict(mode=mode, kind=kind, previous_measure=prior, **summarize(data)))
    return as_csv(results)


def first_nine(path):
    selected = selected_cases(path)
    timings = read_pairs(path, selected)
    controls, summary, context = [], [], []
    for key, (stage, shots) in selected.items():
        for mode in MODES:
            grouped = []
            for lane, rounds in LANES.items():
                data = [{"index": i, "base": timings[mode, lane, i, key, "base"],
                         "new": timings[mode, lane, i, key, "new"]} for i in range(rounds)]
                n = min(shots) if lane.startswith("lower") else max(shots)
                controls.append(dict(cell=key + "/" + stage, mode=mode, lane=lane, shots=n, **summarize(data)))
                grouped.extend(data)
            summary.append(dict(cell=key + "/" + stage, mode=mode, **summarize(grouped)))
            for earlier in (0, 1):
                data = [x for x in grouped if x["base"]["prior"] == earlier]
                if data:
                    context.append(dict(cell=key + "/" + stage, mode=mode,
                                        previous_measure=earlier, **summarize(data)))
    return {"position.csv": by_position(selected, timings),
            "lanes.csv": as_csv(controls), "summary.csv": as_csv(summary), "context.csv": as_csv(context)}


def verify():
    ledger = {}
    for line in (ROOT / "SHA256SUMS").read_text().splitlines():
        checksum, filename = line.split("  ", 1)
        require(filename not in ledger, "Duplicate file")
        ledger[filename] = checksum
    expected = {"README.md", "verify.py"}
    for folder, process, inputs in (
        ("first-nine", first_nine, {"paired-ns.csv", "selection.csv"}),
    ):
        path = ROOT / folder
        outputs = process(path)
        expected.update(folder + "/" + f for f in {"README.md", *inputs, *outputs})
        for filename, data in outputs.items():
            require((path / filename).read_bytes() == data, "Summary differs in " + filename)
        print(f"Recalculated {folder} from the archived timings")
    require(set(ledger) == expected, "Checksum inventory differs")
    for filename in sorted(expected):
        actual = hashlib.sha256((ROOT / filename).read_bytes()).hexdigest()
        require(actual == ledger[filename], "Checksum mismatch in " + filename)
    print(f"Verified {len(expected)} file digests")


if __name__ == "__main__":
    verify()
