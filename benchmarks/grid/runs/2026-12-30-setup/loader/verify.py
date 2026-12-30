"""Rebuild the loader report using only the five public CSVs and Python 3.11."""
import csv
import hashlib
from itertools import permutations, product
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parent
FILES = {"README.md", "verify.py", "paired.csv", "imports.csv", "sections.csv", "source.csv", "bindings.csv"}
PARTS = ("total_kib", "anon_kib", "native_kib", "python_kib", "other_kib")
ORDERS = list(permutations(("plain", "split", "direct")))
MODES = [mode for i in range(12) for mode in ORDERS[i % 6]] + ["source", "trace"]
STAGES = {
    "plain": "worker numpy package native",
    "split": "worker numpy package backend begin0 end0 begin1 end1 native",
    "direct": "worker numpy package begin0 end0 begin1 end1 direct backend native",
}


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def records(path, fields):
    with (ROOT / path).open(encoding="ascii", newline="") as fp:
        it = csv.DictReader(fp)
        check(tuple(it.fieldnames) == tuple(fields), f"Header in {path}")
        for row in it:
            check(None not in row and all(row.values()), f"Incomplete row in {path}")
            yield row


def counters(row):
    v = tuple(int(row[k]) for k in PARTS)
    check(all(x >= 0 and x % 4 == 0 for x in v) and sum(v[1:]) == v[0], "Page accounting")
    return v


def arithmetic(left, right, sign=-1):
    return tuple(x + sign * y for x, y in zip(left, right, strict=True))


def table(values, stat):
    return [stat(col) / 1024 for col in zip(*values, strict=True)]


def paired():
    rows = records("paired.csv", ("distance", "rep", "tool", *PARTS))
    samples = {"sdim": [], "stim": []}
    schedule = product((3, 5, 11), range(4), samples)
    for (d, rep, tool), r in zip(schedule, rows, strict=True):
        check((int(r["distance"]), int(r["rep"]), r["tool"]) == (d, rep, tool), "Pair order")
        samples[tool].append(counters(r))
    a, b = samples.values()
    delta = [arithmetic(x, y) for x, y in zip(a, b, strict=True)]
    return [table(v, mean) for v in (a, b, delta)]


def imported():
    data = {i: {} for i in range(36)}
    rows = records("imports.csv", ("worker", "mode", "stage", *PARTS))
    schedule = ((i, mode, tag) for i, mode in enumerate(MODES[:36]) for tag in STAGES[mode].split())
    for key, r in zip(schedule, rows, strict=True):
        check((int(r["worker"]), r["mode"], r["stage"]) == key, "Import order")
        data[key[0]][key[2]] = counters(r)
    values = {}
    for i, e in data.items():
        mode = MODES[i]
        check(e["package"][2] == 0 and e["native"][2] > 0, "Native selection")
        values.setdefault((mode, "full"), []).append(arithmetic(e["native"], e["numpy"]))
        if mode == "plain":
            continue
        check(e["begin0"][2] == 0 and e["end0"][2] > 0, "First extension load")
        create = arithmetic(e["end0"], e["begin0"])
        execute = arithmetic(e["end1"], e["begin1"])
        for phase, v in (("create", create), ("exec", execute), ("loader", arithmetic(create, execute, 1))):
            values.setdefault((mode, phase), []).append(v)
    check(all(len(v) == 12 for v in values.values()), "Workers per mode")
    return data, {k: table(v, median) for k, v in values.items()}


def sections(data):
    bins = [f"mib_{i}_kib" for i in range(28)]
    rows = records("sections.csv", ("worker", "mode", "stage", "ranges", "text_bytes",
                                   "rodata_bytes", "remainder_bytes", *bins))
    schedule = ((i, mode, tag) for i, mode in enumerate(MODES[:36]) if mode != "plain"
                for tag in ("end0", "end1"))
    groups = {}
    for key, row in zip(schedule, rows, strict=True):
        check((int(row["worker"]), row["mode"], row["stage"]) == key, "Section order")
        i, mode, tag = key
        native = data[i][tag][2]
        pages = [int(row[b]) for b in bins]
        sizes = [int(row[k]) for k in ("text_bytes", "rodata_bytes", "remainder_bytes")]
        check(all(x % 4 == 0 and 0 <= x <= 1024 for x in pages) and sum(pages) == native, "File bins")
        check(all(x >= 0 for x in sizes) and sum(sizes) == native * 1024, "Section overlap")
        check(sizes[0] <= 27220762 and sizes[1] <= 321896, "ELF section size")
        runs = int(row["ranges"])
        check(0 < runs <= native // 4, "Resident spans")
        groups.setdefault((mode, tag), []).append(
            [native / 1024, *(s / 1048576 for s in sizes), runs, sum(p > 0 for p in pages)]
        )
    return {k: [median(col) for col in zip(*v, strict=True)] for k, v in groups.items()}


def bindings():
    fields = ("types", "callables", "other", "member_callables", "member_other", "aliases", "shallow_bytes")
    rows = records("bindings.csv", ("worker", "mode", *fields))
    counts = set()
    for (i, mode), row in zip(enumerate(MODES), rows, strict=True):
        check((int(row["worker"]), row["mode"]) == (i, mode), "Binding order")
        v = tuple(int(row[k]) for k in fields)
        check(min(v) >= 0 and min(v[0], v[1], v[-1]) > 0, "Binding totals")
        counts.add(v)
    check(len(counts) == 1, "Different binding counts")
    return counts.pop()


def source():
    rows = records("source.csv", ("index", "module", "method", "parent", "begin_anon_kib",
                                  "end_anon_kib", "traced_change_bytes"))
    names = "_backend _tls _extension _signals _lazy_jit _locks circuit gatedata pauli_channel _records _ancilla _native _native"
    parent = [-1, 0, 0, 2, 0, 4, 0, 6, 7, 7, 6, -1, -1]
    result = []
    for i, (name, row) in enumerate(zip(names.split(), rows, strict=True)):
        method = "create_module" if i == 11 else "exec_module"
        check((int(row["index"]), row["module"], row["method"], int(row["parent"])) ==
              (i, "sdim." + name, method, parent[i]), "Import tree")
        a, b = (int(row[k]) for k in ("begin_anon_kib", "end_anon_kib"))
        check(a % 4 == b % 4 == 0 and min(a, b) > 0, "Anonymous pages")
        label = name if name != "_native" else name + "." + method
        result.append((label, b - a, int(row["traced_change_bytes"])))
    return result


def report():
    old = paired()
    endpoints, new = imported()
    mapped = sections(endpoints)
    types, functions, other, members, attrs, aliases, shallow = bindings()
    modules = source()

    def memrow(label, numbers, delta=False):
        vals = [format(x, "+.3f" if delta and x else ".3f").replace("-", "−") for x in numbers]
        return "| " + " | ".join([label, *vals]) + " |"

    lines = [
        "# Which pages account for the native import cost?",
        "",
        f"**The SDIM extension loader used {old[2][0]:.3f} MiB more resident memory than Stim.** "
        f"SDIM mapped {old[2][2]:.3f} MiB more file-backed extension pages. It used "
        f"{-old[2][1]:.3f} MiB less anonymous memory and {-old[2][3]:.3f} MiB less file-backed interpreter memory.",
        "",
        "## Matched comparison",
        "",
        "These are the same 12 pairs as the packed one-shot frame comparison in the compiled memory study. "
        "Rotated distances 3, 5 and 11 each contributed four pairs. Each pair ran on one core. "
        "Entries are means in MiB. We subtract before rounding.",
        "",
        "| Tool | Total | Anonymous | Extension file | Interpreter file | Other files |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
        memrow("SDIM", old[0]), memrow("Stim", old[1]), memrow("SDIM minus Stim", old[2], True),
        "",
        "The [paired data](paired.csv) sum the changes during each extension loader's `create_module` and "
        "`exec_module` callbacks, including initialization. SDIM used its AVX2 backend. Stim 1.16.0 "
        "loaded its architecture helper and SSE2 extension. The rest of package import falls outside these intervals.",
        "",
        "## Fresh SDIM imports",
        "",
        "A separate experiment used 36 fresh workers on one pinned CPU. Each of the six possible orders "
        "of three import modes ran twice. Plain used the ordinary loaders. Split recorded the native "
        "loader callbacks during ordinary backend selection. Direct loaded the native extension before "
        "importing the backend. Each row gives component medians across 12 workers in MiB. "
        "Component medians can differ from the median total.",
        "",
        "| Interval | Total | Anonymous | Extension file | Interpreter file | Other files |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for mode, step, label in (
        ("plain", "full", "Plain, after NumPy through backend selection"),
        ("split", "full", "Split, after NumPy through backend selection"),
        ("direct", "full", "Direct, after NumPy through backend selection"),
        ("split", "create", "Split, module creation"),
        ("split", "exec", "Split, module execution"),
        ("split", "loader", "Split, both callbacks"),
        ("direct", "loader", "Direct, both callbacks"),
    ):
        lines.append(memrow(label, new[mode, step]))
    lines.extend([
        "",
        "The [import endpoints](imports.csv) stop before version discovery, circuit setup and sampling. "
        "The loader intervals sit inside the full import interval. These measurements describe resident "
        "pages at checkpoints. They cannot determine peak memory or speed.",
        "",
        "## Where the SDIM shared library was resident",
        "",
        "After each callback the parent read the present and file-backed flags for pages in the SDIM "
        "library mappings. We intersected their file ranges with the ELF sections. "
        "The table gives cumulative medians in MiB, plus counts of contiguous resident file ranges and "
        "occupied 1 MiB bins. The [section data](sections.csv) use zero-based file offsets. For example, "
        "`mib_4_kib` counts KiB resident from byte 4 MiB up to 5 MiB. A page crossing two sections contributes "
        "only its overlapping bytes to each.",
        "",
        "| Mode and endpoint | File | Code (.text) | Constants (.rodata) | Remaining | Ranges | Bins |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for mode, label in (("split", "Split"), ("direct", "Direct")):
        for stage, phase in (("end0", "creation"), ("end1", "execution")):
            file, text, rodata, rest, spans, bins = mapped[mode, stage]
            lines.append(f"| {label}, {phase} | {file:.3f} | {text:.3f} | {rodata:.3f} | {rest:.3f} | {spans:g} | {bins:g} |")
    lines.extend([
        "",
        "Code pages account for most of the SDIM library footprint. Linux can map neighboring pages "
        "when handling a fault. Residency alone cannot identify executed functions or predict the "
        "saving from moving initialization code together.",
        "",
        "## Source imports and objects",
        "",
        "Two additional SDIM workers recorded [nested imports](source.csv). One measured anonymous "
        "page changes. The other used `tracemalloc` for net Python-traced bytes. These are single "
        "observations from separate processes. Each row includes nested imports, so adding rows "
        "would double count child modules. The parent index is −1 for a top-level callback.",
        "",
        "| SDIM module or callback | Anonymous KiB | Python-traced bytes |",
        "| --- | ---: | ---: |",
    ])
    for name, delta, trace in modules:
        lines.append(f"| `{name}` | {delta:,} | {trace:,} |")
    lines.extend([
        "",
        f"After native selection, [all 38 workers](bindings.csv) counted {types} types, {functions} module "
        f"callables, {other} other module objects, {members} callable type members and {attrs} other type "
        f"members. The census counted each object once and found {aliases} aliases. Its shallow "
        f"`sys.getsizeof` sum was {shallow:,} bytes. The census skips double-underscore module names and "
        "the standard class dictionary, weak reference, documentation and module attributes. "
        "It omits referenced storage and underlying C++ allocations. Its bytes may already contribute "
        "to the resident and traced totals.",
        "",
        "## Method and replay",
        "",
        "Both experiments used Linux x86-64 with 4 KiB pages, CPython 3.12.15, NumPy 2.5.5 and a single "
        "thread per worker. The SDIM revision was `3def83e362389202f3b4f41a23c0149e8bb8426f`. "
        "The grid revision was `3183f292114a6513f854a1379b9302ac9192cd43`. The compiled Python file "
        "inventory was checked before and after the fresh imports. Results depend on the build, "
        "architecture, runtime, import order and kernel paging behavior.",
        "",
        "At each checkpoint the child paused while its parent summed Linux `smaps` resident sizes. "
        "Each file contributes resident size less anonymous pages. The anonymous column includes private "
        "copies of file-backed pages. One KiB is 1,024 bytes and one MiB is 1,048,576 bytes.",
        "",
        "Run `python3.11 -IB verify.py` in this directory. The standard-library verifier checks the "
        "five CSVs, rebuilds this report and checks the file digests. Replay requires no simulator "
        "or machine-specific files.",
        "",
    ])
    return "\n".join(lines).encode("utf-8")


def verify():
    check(report() == (ROOT / "README.md").read_bytes(), "Report differs")
    manifest = {}
    for line in (ROOT / "SHA256SUMS").read_text(encoding="ascii").splitlines():
        h, name = line.split("  ", 1)
        check(name not in manifest, "Duplicate digest")
        manifest[name] = h
    check(set(manifest) == FILES, "Digest inventory")
    for name, h in manifest.items():
        check(hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == h, f"Digest {name}")
    print("Verified 12 paired comparisons, 38 fresh imports, 48 ELF snapshots and 7 digests.")


if __name__ == "__main__":
    verify()
