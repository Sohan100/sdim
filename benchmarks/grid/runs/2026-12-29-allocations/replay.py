"""Rebuild the memory attribution tables using only the accompanying CSV files."""
from collections import Counter, defaultdict
from csv import DictReader
from hashlib import sha256
from itertools import product
from pathlib import Path
from runpy import run_path
from statistics import median
import sys

ROOT = Path(__file__).resolve().parent
NAMES = ("rot-d3", "rot-d11")
STEPS = ("frame_sample", "measure_sample")
PHASES = ("native", "setup")
MASKS = ("src", "C", "P", "CP", "F", "CF", "PF", "CPF")


def check(ok, message):
    if not ok:
        raise ValueError(message)


def data(name):
    with (ROOT / (name + ".csv")).open(encoding="utf-8", newline="") as source:
        rows = list(DictReader(source))
    check(all(None not in r and None not in r.values() for r in rows), name)
    return rows


def unique(rows, names):
    by_key = {tuple(r[k] for k in names.split()): r for r in rows}
    check(len(by_key) == len(rows), names)
    return by_key


def verify_files():
    inventory = {}
    for line in (ROOT / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split("  ")
        check(name == Path(name).name and name not in inventory, "manifest names")
        inventory[name] = digest
    check({f.name for f in ROOT.iterdir() if f.is_file() and f.name != "SHA256SUMS"} == inventory.keys(),
          "manifest coverage")
    for name, digest in inventory.items():
        check(sha256((ROOT / name).read_bytes()).hexdigest() == digest, name)


def allocations():
    workers = data("workers")
    modes = ("system", "Python")
    expected = list(product(NAMES, STEPS, PHASES, modes))
    check(len(workers) == len(expected), "worker count")
    for i, (w, key) in enumerate(zip(workers, expected)):
        check(w["worker"] == str(i) and tuple(w[k] for k in ("name", "step", "stage", "mode")) == key, key)
    stacks = unique(data("callers"), "caller")
    check(len(stacks) == 308, "callers")
    requests = data("requests")
    live = data("live-sites")
    check((len(requests), len(live)) == (3288, 66), "allocation counts")
    check({(r["caller"],) for r in requests + live} == stacks.keys(), "caller coverage")
    for r in requests + live:
        w = workers[int(r["worker"])]
        check(all(w[k] == r[k] for k in ("worker", "mode", "name", "step", "stage")), "profile identity")
        check(int(r["bytes"]) > 65536, "size threshold")
    for w in workers:
        batch = [r for r in requests if r["worker"] == w["worker"]]
        check(len(batch) == int(w["over_64_kib"]), "batch count")
        sites = [r for r in live if r["worker"] == w["worker"]]
        check(all(int(r["count"]) > 0 for r in sites), "live site count")
        check(sum(int(r["bytes"]) for r in sites) <= int(w["outstanding_bytes"]), "live bytes")
        previous = -1
        for r in batch:
            current, end = int(r["event"]), int(w["events"])
            check(previous < current < end, "event order")
            previous = current
            if r["release_event"]:
                check(current < int(r["release_event"]) < end, "release order")
            s = stacks[r["caller"],]
            name = r["purpose"]
            if name == "compiler arena":
                check(r["allocator"] == "MMAP" and int(r["bytes"]) == 1048576 and
                      "_PyMem_ArenaAlloc" in s["native"] and "source_to_code" in s["python"], "arena")
            elif name == "source read":
                check("get_data" in s["python"], "read")
            elif name == "compilation":
                check("source_to_code" in s["python"], "compile")
            elif name == "module initialization":
                check(r["allocator"] == "POSIX_MEMALIGN" and int(r["bytes"]) == 131904 and
                      "PyModule_ExecDef" in s["native"] and "_extension.py" in s["python"], "initialization")
            else:
                check(name == "circuit growth" and "add_gates" in s["python"] and r["name"] == "rot-d11", "circuit")
    lines = ["# Allocation and mapping checks", "", "## Requests over 64 KiB", "",
             "Each row covers four fresh workers. The two profiler modes observe overlapping work. "
             "A blank release event means the observed interval ended without a matching release in that trace.", "",
             "| Profiler | Phase | Source read | Compilation | Arena maps | Module init | Circuit growth | Total | Without observed release |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for mode, phase in product(modes, PHASES):
        batch = [r for r in requests if (r["mode"], r["stage"]) == (mode, phase)]
        c = Counter(r["purpose"] for r in batch)
        counts = [c[k] for k in ("source read", "compilation", "compiler arena", "module initialization", "circuit growth")]
        check(sum(counts) == len(batch), "totals")
        lines.append("| " + " | ".join(map(str, [mode, phase, *counts, len(batch),
                                                   sum(not r["release_event"] for r in batch)])) + " |")
    return lines


def loaders():
    records, medians = data("loader-calls"), data("loader-medians")
    check((len(records), len(medians)) == (228, 19), "loader coverage")
    fields = "stage worker scope point source_bytes"
    groups = unique(medians, fields)
    lines = ["", "## Loading Python source and setting up the case", "",
             "Medians in KiB from 12 fresh workers per group. Segment, loader and source-file rows describe the "
             "same interval at different levels. Compare the control and instrumented workers separately.", "",
             "| Phase | Worker | Scope | Point | Anonymous | Heap | Unnamed | RSS |",
             "|---|---|---|---|---:|---:|---:|---:|"]
    for key, summary in groups.items():
        batch = [r for r in records if tuple(r[k] for k in fields.split()) == key]
        check(len(batch) == int(summary["workers"]) == 12, "loader groups")
        check(unique(batch, "name step rep").keys() == set(product(NAMES, STEPS, "012")), "loader identities")
        for f in ("anon", "heap", "blank", "native_cow", "native_file", "stack", "rss"):
            col = f + "_kib"
            check(median(int(r[col]) for r in batch) == float(summary[col]), col)
        changes = [int(r["anon_kib"]) for r in batch]
        check((min(changes), max(changes)) ==
              (int(summary["anon_min_kib"]), int(summary["anon_max_kib"])), "range")
        lines.append("| " + " | ".join([*key[:4], *[f"{float(summary[k + '_kib']):,.0f}"
                                                     for k in ("anon", "heap", "blank", "rss")]]) + " |")
    snapshots = unique(data("traced-totals"), "name step rep stage")
    check(snapshots.keys() == set(product(NAMES, STEPS, "012", PHASES)), "snapshot keys")
    retained = data("python-retained")
    check(len(retained) == 24, "Python retained count")
    unique(retained, "name step rep stage occurrence")
    for key, summary in snapshots.items():
        check(int(summary["peak"]) >= int(summary["nbytes"]) ==
              sum(int(summary[k]) for k in ("python", "numpy", "other")), "snapshot size")
        batch = [r for r in retained if tuple(r[k] for k in ("name", "step", "rep", "stage")) == key]
        sizes = sorted(int(r["bytes"]) for r in batch)
        check(sizes == ([415088] if key[3] == "native" else [171222, 171222] if key[0] == "rot-d11" else []),
              "retained Python blocks")
    lines += ["", "## Traced Python allocations", "",
              "Independent tracemalloc workers. Values are medians in MiB. Peak and live bytes overlap.", "",
              "| Phase | Live at the end | Peak during the interval |", "|---|---:|---:|"]
    for stage in PHASES:
        batch = [s for k, s in snapshots.items() if k[3] == stage]
        a, b = [median(int(r[k]) for r in batch) / 2**20 for k in ("nbytes", "peak")]
        lines.append(f"| {stage} | {a:.3f} | {b:.3f} |")
    return lines


def bytecode():
    cells = data("source-parse")
    rank = {int(r["plan_rank"]) for r in cells}
    check(len(cells) == 192 and rank == set(range(1, 193)), "schedule")
    keys = list(product(("forward", "reverse"), ("3", "11"), STEPS, "012"))
    groups = defaultdict(dict)
    audits = {}
    for r in cells:
        key = (r["order"], r["distance"], r["step"], r["repetition"])
        mask = r["mask"]
        pos = int(r["mask_rank"])
        check(mask in MASKS and key in keys and mask not in groups[key], "duplicate or missing pair")
        counts = tuple(int(r["audit_" + s]) for s in ("modules", "compiled", "cached"))
        cached = len(mask) if mask != "src" else 0
        check(counts == (43, 43 - cached, cached), "module audit")
        check(audits.setdefault((key[0], pos), mask) == mask, "audit order")
        p = [int(r[phase + "_anonymous_kib"]) for phase in ("sdim", "native", "reset", "setup")]
        check(all(0 <= n <= int(r[k + "_smaps_rss_kib"]) for n, k in zip(p, ("sdim", "native", "reset", "setup"))),
              "resident counters")
        groups[key][mask] = (p[1] - p[0], p[3] - p[2], p[3] - p[0])
    check(len(audits) == 16 and all(audits["forward", p] == audits["reverse", 9 - p] for p in range(1, 9)),
          "order reversal")
    check(all(set(groups[k]) == set(MASKS) for k in keys), "complete mask coverage")
    result = ["", "## Changing which Python modules have cached bytecode", "",
              "Each row gives the medians of 24 fresh processes, in MiB. "
              "C denotes circuit, P denotes program and F denotes _frame_forward. "
              "The last two columns match the same distance, step, repetition and order to a source-only worker.", "",
              "| Cached | Native phase | Setup phase | From lazy import through setup | Paired change | Lower than source |",
              "|---|---:|---:|---:|---:|---:|"]
    for mask in MASKS:
        typical = [median(groups[k][mask][i] for k in keys) / 1024 for i in range(3)]
        diffs = [(groups[k][mask][2] - groups[k]["src"][2]) / 1024 for k in keys]
        label = "None" if mask == "src" else mask
        result.append(f"| {label} | " + " | ".join(f"{v:.3f}" for v in typical) +
                      f" | {median(diffs):+.3f} | {sum(x < 0 for x in diffs)}/24 |")
    return result


def reclamation():
    lines = ["", "## Reclaimable anonymous memory", "",
             "Separate endpoint workers. Values are median changes in MiB, with eight matched comparisons per row. "
             "A negative change means fewer pages were reclaimable at the later endpoint.", "",
             "| Revision | Bytecode | Phase | Extra reclaimable | Of which on the heap |",
             "|---|---|---|---:|---:|"]
    for number, rev in enumerate(("7cc27865", "3def83e3"), start=1):
        rows = data(f"reclaim-{number}")
        axes = ("source", "compiled")
        check(unique(rows, "scene step rep cache phase").keys() ==
              set(product(NAMES, STEPS, "01", axes, PHASES)), "trim coverage")
        for r in rows:
            extra = int(r["end_reclaim"]) - int(r["prev_reclaim"])
            check(extra == int(r["extra_reclaim_anon"]) == int(r["extra_reclaim_heap"]), "heap deltas")
            check(int(r["sham"]) == int(r["next_trim"]) == 0, "sham and repeat")
            for col in ("anon", "heap", "rss"):
                check(int(r["growth_" + col]) == int(r["residual_" + col]) +
                      int(r["extra_reclaim_" + col]), "reclamation")
        for kind, phase in product(axes, PHASES):
            batch = [r for r in rows if (r["cache"], r["phase"]) == (kind, phase)]
            a, h = (median(int(r["extra_reclaim_" + col]) for r in batch) / 1024 for col in ("anon", "heap"))
            lines.append(f"| {rev} | {kind} | {phase} | {a:+.3f} | {h:+.3f} |")
    return lines


def main():
    write = sys.argv[1:] == ["--write"]
    check(write or not sys.argv[1:], "use --write to regenerate the tables")
    if not write:
        verify_files()
    run_path(str(ROOT / "check_maps.py"))["main"]()
    output = "\n".join(allocations() + loaders() + bytecode() + reclamation()) + "\n"
    path = ROOT / "tables.md"
    if write:
        path.write_text(output, encoding="utf-8")
    check(path.read_text(encoding="utf-8") == output, "tables")
    print("Replayed 3,288 requests, 66 live sites, 24 retained Python blocks, 192 bytecode trials and 64 trim comparisons.")


if __name__ == "__main__":
    main()
