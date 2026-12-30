#!/usr/bin/env python3
"""Replay the packed-frame setup diagnostics using only the standard library."""
from collections import Counter, defaultdict
import csv
from hashlib import sha256
from io import StringIO
from itertools import product
from pathlib import Path
import re
from statistics import mean, median

ROOT = Path(__file__).resolve().parent
CASES = ("rot-d3", "rot-d5", "rot-d11")
BATCHES = (1, 64, 1024)
VARIANTS = ("archive", "separate", "revised")
LABELS = ("Archive control", "Separate versions", "Revised adapter")
ORDER = tuple(zip(VARIANTS, LABELS))
MODES = ("direct", "split")
STAGES = ("worker", "versions", "input", "runner", "reset", "program", "convert", "construct", "setup", "live")
DIRECT = STAGES[:5] + STAGES[8:]
MAPS = ("total", "anon", "native", "numpy", "python", "support", "other", "heap", "private")
PHASES = ("setup", "program", "convert", "construct", "sample")
DIAGNOSTICS = tuple(product(CASES, range(2), VARIANTS))
RAW = ("endpoints", "reference", "modules", "allocator", "traces", "sites", "calls")
SHORT = ("name", "rep", "variant")
LONG = ("name", "batch", "rep", "variant", "mode")
COLUMNS = {
    "endpoints": LONG + ("stage",) + tuple(k + "_kib" for k in MAPS),
    "reference": ("name", "batch", "rep", "mode", "reset_kib", "setup_kib", "live_kib"),
    "modules": SHORT + ("stage", "added", "selected"),
    "allocator": SHORT + ("stage", "blocks", "used_bytes", "mmap_bytes", "arena_bytes", "free_bytes"),
    "traces": SHORT + ("phase", "live_bytes", "peak_bytes", "snapshot_bytes", "blocks"),
    "sites": SHORT + ("phase", "category", "module", "domain", "bytes", "blocks"),
    "calls": SHORT + ("position", "module", "depth", "inclusive_bytes", "exclusive_bytes"),
}
TEXT = {"name", "variant", "mode", "stage", "selected", "phase", "category", "module"}


def require(ok, why):
    if not ok:
        raise ValueError(why)


def read(files, stem):
    rows = csv.DictReader(StringIO(files[stem + ".csv"]))
    require(tuple(rows.fieldnames) == COLUMNS[stem], ("columns", stem))
    for item in rows:
        require(None not in item and None not in item.values(), ("fields", stem))
        for key, value in item.items():
            if key not in TEXT:
                require(re.fullmatch(r"0|[1-9][0-9]*", value), (stem, key))
                item[key] = int(value)
        yield item


def table(items):
    stream = StringIO()
    writer = csv.DictWriter(stream, list(items[0]), lineterminator="\n")
    writer.writeheader()
    for record in items:
        writer.writerow({k: f"{v:.3f}" if isinstance(v, float) else v for k, v in record.items()})
    return stream.getvalue()


def read_memory(files):
    grouped = defaultdict(dict)
    order = defaultdict(list)
    for row in read(files, "endpoints"):
        key = tuple(row[k] for k in LONG)
        stage = row["stage"]
        if key not in grouped:
            order[key[:2]].append(key[2:])
        require(stage not in grouped[key], ("endpoint", key, stage))
        z = {k: row[k + "_kib"] for k in MAPS}
        require(all(n % 4 == 0 for n in z.values()), ("units", key))
        require(z["total"] == sum(z[k] for k in MAPS[1:7]) > 0, ("map sum", key))
        require(max(z["heap"], z["private"]) <= z["total"], ("subsets", key))
        grouped[key][stage] = z
    cells = set(product(CASES, BATCHES))
    require(set(order) == cells, "cells")
    expected = [(rep, variant, mode) for rep in range(4)
                for variant in (VARIANTS[::-1] if rep % 2 else VARIANTS)
                for mode in (MODES[::-1] if rep % 2 else MODES)]
    require(all(sequence == expected for sequence in order.values()), "panel order")
    require(set(grouped) == set(product(CASES, BATCHES, range(4), VARIANTS, MODES)), "coverage")
    for key, levels in grouped.items():
        require(tuple(levels) == (DIRECT if key[-1] == "direct" else STAGES), ("boundaries", key))
        require(levels["worker"]["native"] == 0 and levels["setup"]["native"] > 0, ("extension", key))
        require((levels["reset"]["native"] > 0) == (key[-2] == "archive"), ("load order", key))
        if key[-1] == "split":
            require(levels["program"]["native"] > 0, ("late extension", key))
    ref = {}
    for r in read(files, "reference"):
        key = tuple(r[k] for k in ("name", "batch", "rep", "mode"))
        require(key not in ref, key)
        ref[key] = {k: r[k + "_kib"] for k in ("reset", "setup", "live")}
        require(all(v > 0 and v % 4 == 0 for v in ref[key].values()), key)
    require(set(ref) == set(product(CASES, BATCHES, range(4), ("original", "plain", "split"))), "earlier controls")
    return grouped, ref


def memory_tables(grouped, ref):
    stages, controls = [], []
    for name, batch in product(CASES, BATCHES):
        def delta(variant, mode, a, b, field="total"):
            panel = [grouped[name, batch, rep, variant, mode] for rep in range(4)]
            return [p[b][field] - (p[a][field] if a else 0) for p in panel]

        for variant in VARIANTS:
            direct = lambda a, b: mean(delta(variant, "direct", a, b))
            split = lambda a, b, k="total": mean(delta(variant, "split", a, b, k))
            item = dict(name=name, batch=batch, variant=variant, reset_kib=direct(None, "reset"),
                        setup_kib=direct("reset", "setup"), call_kib=direct("setup", "live"),
                        live_kib=direct(None, "live"), import_kib=split("reset", "program"),
                        conversion_kib=split("program", "convert"), constructor_kib=split("convert", "construct"),
                        case_kib=split("construct", "setup"), split_setup_kib=split("reset", "setup"),
                        import_anon_kib=split("reset", "program", "anon"),
                        import_native_kib=split("reset", "program", "native"),
                        conversion_heap_kib=split("program", "convert", "heap"))
            require(sum(item[k + "_kib"] for k in ("reset", "setup", "call")) == item["live_kib"], "live")
            require(sum(item[k + "_kib"] for k in ("import", "conversion", "constructor", "case")) == item["split_setup_kib"], "split")
            stages.append(item)
            diff = [a-b for a, b in zip(delta(variant, "split", "reset", "setup"),
                                         delta(variant, "direct", "reset", "setup"))]
            row = dict(name=name, batch=batch, variant=variant, split_minus_direct_kib=mean(diff),
                       median_kib=median(diff), max_abs_kib=max(map(abs, diff)))
            for mode in ("original", "plain", "split"):
                prior = [ref[name, batch, r, mode] for r in range(4)]
                row["prior_" + mode + "_setup_kib"] = mean(p["setup"]-p["reset"] for p in prior)
                row["prior_" + mode + "_live_kib"] = mean(p["live"] for p in prior)
            controls.append(row)
    return stages, controls


def inventory(files):
    data = defaultdict(dict)
    heap = defaultdict(dict)
    for r in read(files, "modules"):
        key = tuple(r[k] for k in SHORT)
        stage = r["stage"]
        names = r["selected"].split("|") if r["selected"] else []
        require(stage not in data[key] and names == sorted(set(names)) and len(names) <= r["added"], ("modules", key))
        require(all(re.fullmatch(r"sdim(?:\.[A-Za-z_][A-Za-z_0-9]*)*|adapters\.sdim_(?:adapter|circuit)|array|atexit", m)
                    for m in names), "invalid module")
        if stage in ("program", "convert", "construct", "setup", "live"):
            require(len(names) == r["added"], ("setup inventory", key))
        data[key][stage] = set(names)
    for r in read(files, "allocator"):
        key = tuple(r[k] for k in SHORT)
        require(r["stage"] not in heap[key] and r["blocks"] > 0, key)
        require(r["arena_bytes"] == r["used_bytes"] + r["free_bytes"], ("allocator", key))
        heap[key][r["stage"]] = r["used_bytes"] + r["mmap_bytes"]
    require(set(data) == set(heap) == set(DIAGNOSTICS), "inventory coverage")
    for key in DIAGNOSTICS:
        p = data[key]
        require(tuple(p) == tuple(heap[key]) == STAGES, key)
        seen = set()
        for modules in p.values():
            require(seen.isdisjoint(modules), ("duplicate import", key))
            seen |= modules
        adapter = "adapters.sdim_circuit" if key[-1] == "revised" else "adapters.sdim_adapter"
        require(adapter in p["runner"] and "sdim.program" in p["program"], ("adapter", key))
        require("sdim._native" in p["versions" if key[-1] == "archive" else "program"], ("native", key))
        require(not any(p[k] for k in ("convert", "construct", "setup", "live")), ("late modules", key))
    return data, heap


def import_table(files, inventory):
    workers = defaultdict(list)
    for r in read(files, "calls"):
        key = tuple(r[k] for k in SHORT)
        require(r["position"] == len(workers[key]), ("order", key))
        workers[key].append(r)
    require(set(workers) == set(DIAGNOSTICS), "import coverage")
    totals = defaultdict(Counter)
    for key, calls in workers.items():
        modules = inventory[key]["program"]
        require({c["module"] for c in calls} == modules | {"sdim.circuit"}, ("module lists", key))
        # The child reports each import on return. A parent follows all of its children.
        pending = Counter()
        require([r["module"] for r in calls if r["depth"] == 0] == ["sdim.program", "sdim.circuit"], ("root modules", key))
        for module in modules:
            totals[key[-1], module]["loaded"] += 1
        roots = 0
        for r in calls:
            depth = r["depth"]
            children = pending.pop(depth + 1, 0)
            require(not any(d > depth for d in pending), ("nesting", key))
            require(r["inclusive_bytes"] == r["exclusive_bytes"] + children, ("import ownership", key))
            pending[depth] += r["inclusive_bytes"]
            if depth == 0:
                roots += 1
            bucket = totals[key[-1], r["module"]]
            bucket["count"] += 1
            bucket["inclusive"] += r["inclusive_bytes"]
            bucket["exclusive"] += r["exclusive_bytes"]
        require(set(pending) == {0} and roots == 2 and pending[0] == sum(r["exclusive_bytes"] for r in calls), ("roots", key))
    return [dict(variant=v, module=m, calls=z["count"], workers_loaded=z["loaded"],
                 mean_exclusive_bytes=z["exclusive"]/6, mean_inclusive_bytes=z["inclusive"]/6)
            for (v,m),z in sorted(totals.items())]


def allocation_table(files, modules, heap):
    sites = defaultdict(Counter)
    seen = set()
    for r in read(files, "sites"):
        key = tuple(r[k] for k in SHORT) + (r["phase"],)
        tag = r["category"], r["module"], r["domain"]
        require((key, tag) not in seen and r["blocks"] > 0 and r["domain"] in (0, 389047), ("site", key))
        seen.add((key, tag))
        category, module, domain = tag
        if category == "sdim":
            require(re.fullmatch(r"sdim(?:\.[A-Za-z_][A-Za-z_0-9]*)+", module), ("site", module))
        elif category == "importlib":
            require(module in ("importlib._bootstrap", "importlib._bootstrap_external"), module)
        else:
            require(category == module and category in ("grid", "dependency", "other"), category)
        sites[key][category] += r["bytes"]
        sites[key]["bytes"] += r["bytes"]
        sites[key]["blocks"] += r["blocks"]
    traces = {}
    for r in read(files, "traces"):
        key = tuple(r[k] for k in SHORT) + (r["phase"],)
        require(key in sites and key not in traces, key)
        require(r["blocks"] == sites[key]["blocks"] and r["snapshot_bytes"] == sites[key]["bytes"], ("trace sums", key))
        require(r["peak_bytes"] >= r["live_bytes"] > 0 and 0 <= r["snapshot_bytes"] - r["live_bytes"] <= 1024, ("snapshot", key))
        traces[key] = r
    require(set(traces) == set(sites) == {k+(phase,) for k in DIAGNOSTICS for phase in PHASES}, "snapshot coverage")
    result = []
    for name, variant in product(CASES, VARIANTS):
        ids = [(name, rep, variant) for rep in range(2)]
        item = dict(name=name, variant=variant)
        for phase in PHASES:
            item[phase + "_bytes"] = mean(traces[k+(phase,)]["snapshot_bytes"] for k in ids)
        for label in ("importlib", "sdim", "grid", "dependency", "other"):
            item["setup_" + label + "_bytes"] = mean(sites[k+("setup",)][label] for k in ids)
        require(sum(item["setup_" + k + "_bytes"] for k in ("importlib","sdim","grid","dependency","other"))
                == item["setup_bytes"], "leaf accounting")
        for start, end in (("reset","program"),("program","convert"),("convert","construct")):
            item["allocator_" + end + "_bytes"] = mean(heap[k][end]-heap[k][start] for k in ids)
        item["program_modules"] = mean(len(modules[k]["program"]) for k in ids)
        item["program_sdim_modules"] = mean(sum(m.startswith("sdim.") for m in modules[k]["program"]) for k in ids)
        result.append(item)
    return result


def captions(stages, controls, allocations, imports, workers):
    def one(v, k):
        return mean(r[k+"_kib"] for r in stages if r["variant"] == v and r["batch"] == 1)/1024
    def traced(v, k):
        return mean(r[k] for r in allocations if r["variant"] == v)
    before, separate, after = [one(v,"live") for v in VARIANTS]
    lead = (f"**One packed frame shot used {after:.2f} MiB with the revised adapter and {before:.2f} MiB in the archive control.** "
            f"The difference was {before-after:.2f} MiB with results live. Separating version discovery and letting the worker "
            f"load dependencies as needed reduced the mean by {before-separate:.2f} MiB. Using the smaller circuit conversion "
            f"module reduced the mean by another {separate-after:.2f} MiB.")
    def drops(a,b):
        return [workers[n,1,r,a,"direct"]["live"]["total"] - workers[n,1,r,b,"direct"]["live"]["total"]
                for n,r in product(CASES, range(4))]
    first = drops("archive", "separate")
    second = drops("separate", "revised")
    paired = (f"The separate version check reduced live memory in {sum(v>0 for v in first)} of {len(first)} pairs. "
              f"The smaller conversion module reduced it in {sum(v>0 for v in second)} of {len(second)} pairs. "
              f"Its effect ranged from {-min(second)} KiB higher to {max(second)} KiB lower.")
    def line(label, values):
        return "| " + label + " | " + " | ".join(f"{x:.3f}" for x in values) + " |"
    stages_text = "\n".join(line(label, [one(v,k) for k in ("reset","setup","call","live")]) for v,label in ORDER)
    pieces_text = "\n".join(line(label,[one(v,k) for k in ("import","conversion","constructor","case","split_setup","import_native")])
                            for v,label in ORDER)
    names = ("sdim.program", "sdim.circuit", "sdim._native", "sdim._frame_forward", "sdim._measurement_records",
             "sdim.tableau.tableau_runner", "sdim.dem_fast")
    rank = {(r["variant"],r["module"]): r["mean_exclusive_bytes"]/1024 for r in imports}
    import_text = "\n".join(line(f"\x60{m}\x60", [rank.get((v,m),0) for v in VARIANTS]) for m in names)
    archive = [r for r in controls if r["variant"] == "archive" and r["batch"] == 1]
    def prior(mode, key):
        return mean(r["prior_" + mode + "_" + key + "_kib"] for r in archive)/1024
    calibration = (f"The earlier NumPy-first controls with regular loaders used {prior('plain','setup'):.3f} MiB during setup "
                   f"and {prior('plain','live'):.3f} MiB with results live. Instrumenting the loaders in that study gave "
                   f"{prior('split','setup'):.3f} MiB and {prior('split','live'):.3f} MiB. Here the corresponding archive control "
                   f"used {one('archive','setup'):.3f} MiB and {before:.3f} MiB.")
    counts = (f"Importing \x60Program\x60 added {traced('archive','program_modules'):.0f} modules in the archive control and "
              f"{traced('revised','program_modules'):.0f} with the revised adapter. Of the latter, "
              f"{traced('revised','program_sdim_modules'):.0f} belonged to SDIM.")
    allocation_text = "\n".join(line(label,[traced(v,k+"_bytes")/1024 for k in ("setup","setup_importlib","program","convert","construct")])
                                for v,label in ORDER)
    conversion = [next(r["convert_bytes"] for r in allocations if r["name"] == name and r["variant"] == "archive")/1024
                  for name in CASES]
    scaling = (f"In the archive control, the traced bytes retained during conversion rose from {conversion[0]:.1f} KiB at distance 3 "
               f"to {conversion[1]:.1f} KiB at distance 5 and {conversion[2]:.1f} KiB at distance 11. "
               f"The separate constructor snapshots averaged {traced('archive','construct_bytes'):.0f} bytes.")
    return dict(lead=lead, paired=paired, stages=stages_text, pieces=pieces_text, counts=counts, imports=import_text,
                calibration=calibration, allocation=allocation_text, scaling=scaling)


def replay(files):
    grouped, ref = read_memory(files)
    stages, controls = memory_tables(grouped, ref)
    modules, heap = inventory(files)
    allocations = allocation_table(files, modules, heap)
    imports = import_table(files, modules)
    summaries = {"stages.csv": table(stages), "controls.csv": table(controls),
                 "allocations.csv": table(allocations), "imports.csv": table(imports)}
    return summaries, captions(stages, controls, allocations, imports, grouped)


def verify():
    raw = {name+".csv": (ROOT/(name+".csv")).read_text() for name in RAW}
    summaries, notes = replay(raw)
    for name, text in summaries.items():
        require((ROOT/name).read_bytes() == text.encode(), ("summary", name))
    readme = (ROOT/"README.md").read_text()
    for key, paragraph in notes.items():
        require(readme.count(paragraph) == 1, ("README", key))
    expected = set(raw) | set(summaries) | {"README.md", "verify.py"}
    hashes = "".join(sha256((ROOT/name).read_bytes()).hexdigest() + "  " + name + "\n" for name in sorted(expected))
    require((ROOT/"SHA256SUMS").read_text() == hashes, "digests")
    print("Verified 216 memory workers, 144 diagnostic workers and 108 earlier controls.")
    print("Rebuilt four summaries and checked the README figures and file digests.")


if __name__ == "__main__":
    verify()
