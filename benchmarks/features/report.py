"""
Writes docs/feature-comparison.md and .tsv from results.json, the output of compare.py.

    python report.py
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import held

HERE = Path(__file__).resolve().parent
PAGE = HERE.parent.parent / "docs" / "feature-comparison.md"
STATUS = {"same": "same", "diff": "differs", "missing": "missing", "unwanted": "not wanted"}
# Missing entries grouped by what a user would ask for. The first pattern that matches wins.
FEATURES = (
    (r"PauliString\.(after|before)|Tableau\.__call__", "Conjugate a Pauli string by a circuit or tableau"),
    (r"PauliString", "Pauli string (Weyl operator) type"),
    (r"stim\.Flow|flow", "Stabilizer flows"),
    (r"detecting_regions|diagram|to_tableau|GateData\.tableau", "Diagrams, detecting regions and tableaus of circuits"),
    (r"shortest|search_for_undetectable|likeliest|sat_problem|search", "Shortest error and undetectable error search"),
    (r"decompose|target_separator|target_groups|separator|ignore_decomposition",
     "Graphlike decomposition of errors"),
    (r"m2d|measurements_to_detection|MeasurementsToDetection", "Measurements to detection events"),
    (r"shot_data_file|sample_write|convert|stim-format|sample\.--out|sample_dem\.--|\.--obs_out_format",
     "Shot data files and formats"),
    (r"stim-generated|command\.gen|generated", "Code circuit generators"),
    (r"CircuitRepeatBlock|fold_loops|flattened|DemRepeatBlock|repeat", "Loops kept folded"),
    (r"missing_detectors", "Detectors found without annotations"),
    (r"HERALDED", "Heralded noise"),
    (r"postselect|set_state_from", "Post-selection and state set-up in the interactive simulator"),
    (r"TableauSimulator", "Interactive tableau simulator"),
    (r"FlipSimulator", "Interactive frame simulator"),
    (r"Tableau", "Clifford tableau algebra"),
    (r"CliffordString", "Clifford string type"),
    (r"gpu|device|fast_dual", "GPU sampling"),
    (r"explain|CircuitError|ExplainedError|FlippedMeasurement", "Explaining errors"),
    (r"stim-command|xtim-command", "Command line"),
    (r"GateData|GateTarget|CircuitTargetsInside|DemTarget|DemInstruction|CircuitInstruction|sweep|tag",
     "Fields of gate, instruction and target objects"),
    (r"^xtim\.", "Smaller xtim result fields and reports"),
)


# Work assigned after the comparison was first made, by feature group.
ASSIGNED = {
    "Measurements to detection events": "shot files and detection events",
    "Shot data files and formats": "shot files and detection events",
    "Code circuit generators": "code circuits with noise",
    "Graphlike decomposition of errors": "graphlike splitting",
    "Heralded noise": "heralded noise",
    "Pauli string (Weyl operator) type": "Pauli strings and symbolic outcomes",
    "Conjugate a Pauli string by a circuit or tableau": "Pauli strings and symbolic outcomes",
    "Clifford tableau algebra": "Pauli strings and symbolic outcomes",
    "Post-selection and state set-up in the interactive simulator": "Pauli strings and symbolic outcomes",
    "Stabilizer flows": "error search, regions and flows",
    "Diagrams, detecting regions and tableaus of circuits": "error search, regions and flows",
    "Shortest error and undetectable error search": "error search, regions and flows",
    "GPU sampling": "not planned for now",
}
# Assigned by entry rather than by group.  The first pattern that matches wins.
BY_ENTRY = (
    (r"FlipSimulator|Circuit\.inverse$|approx_equals|rounded|explain|Explained|FlippedMeasurement|CircuitErrorLocation",
     "error search, regions and flows"),
    (r"with_inlined_feedback|without_feedback", "record feedback"),
    (r"sweep|tag|I_ERROR|II_ERROR|pauli-observable|gauge_detectors", "heralded noise"),
    (r"XtimGpu", "not planned for now"),
    (r"GateData|GateTarget|CircuitTargetsInside|TargetWithCoords|DemTarget|CircuitInstruction\.num_measurements"
     r"|Sampler\.__repr__|sample\.--skip_reference_sample|reference_detector_and_observable_signs"
     r"|DemInstruction\.type", "gate and target data"),
    (r"CliffordString|TableauSimulator\.(current_inverse_tableau|set_inverse_tableau|do_tableau|measure_kickback)$",
     "Pauli strings and symbolic outcomes"),
)
SEVERITY = {"silent": "wrong result, no error", "error": "raises", "name": "other name or form"}


def task_name(row: dict) -> str:
    if row["task"] != "none":
        return row["task"]
    if row["status"] != "missing":
        return "none"
    if row["id"].startswith("xtim") and "gpu" not in row["id"].lower() and feature(row["id"]) not in ASSIGNED:
        return "missing-xtim-features"
    for pattern, name in BY_ENTRY:
        if re.search(pattern, row["id"]):
            return name
    return ASSIGNED.get(feature(row["id"]), "none")


def feature(ident: str) -> str:
    for pattern, name in FEATURES:
        if re.search(pattern, ident):
            return name
    return "Other circuit and model methods"


def holder(row: dict) -> str:
    """The branch that holds a missing entry, else the task it is assigned to."""
    found = held.held(row["id"]) if row["status"] == "missing" else None
    return f"{found[0]} ({found[1]})" if found else task_name(row)


def holdings(rows: list) -> list:
    """The missing entries by task, and how many a pushed branch holds."""
    groups: dict = {}
    for row in rows:
        if row["status"] == "missing":
            tally = groups.setdefault(row["task_name"], [0, 0, set()])
            found = held.held(row["id"])
            tally[0] += 1
            if found:
                tally[1] += 1
                tally[2].add(found[0])
    part = [[task, n, k, n - k, ", ".join(sorted(b)) or "none"] for task, (n, k, b) in groups.items()]
    total = [sum(row[i] for row in part) for i in (1, 2, 3)]
    return ["## Held by a pushed branch", "",
            "These entries are missing here and are not merged. `held.py` says which branch has a call for each, "
            "and whether a user can reach it there. It says that the call exists, not that its values match.", "",
            *table(["task", "missing", "held", "not held", "branches"],
                   sorted(part, key=lambda r: (-r[3], r[0])) + [["all", *total, "all above"]])]


def cell(value) -> str:
    text = str(value).strip() or "none"
    return " ".join(text.split()).replace("|", "\\|")


def table(head: list, rows: list) -> list:
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    out += ["| " + " | ".join(cell(v) for v in row) + " |" for row in rows]
    return out + [""]


def summary(rows: list) -> list:
    out = []
    for tool in ("stim", "xtim"):
        part = [r for r in rows if r["id"].startswith(tool)]
        out.append([tool, len(part)] + [sum(r["status"] == s for r in part) for s in STATUS])
    out.append(["both", len(rows)] + [sum(r["status"] == s for r in rows) for s in STATUS])
    return out


def missing(rows: list) -> list:
    groups: dict = {}
    for row in rows:
        if row["status"] == "missing":
            groups.setdefault(feature(row["id"]), []).append(row)
    out = []
    for name, part in groups.items():
        top = max(r["use"] for r in part)
        work = max((r["work"] for r in part), key="SML".index)
        tasks = sorted({r["task_name"] for r in part} - {"none"})
        most = [r["id"] for r in part if r["use"] == top]
        shown = ", ".join(f"`{i}`" for i in most[:3]) + (f" and {len(most) - 3} more" if len(most) > 3 else "")
        out.append([name, top, work, ", ".join(tasks) or "none", len(part), shown])
    return sorted(out, key=lambda row: (-row[1], row[3] != "none", -row[4], row[0]))


def descriptions() -> dict:
    """What each entry does, from the wheels' docstrings, else from the class it belongs to."""
    items = {}
    for path in sorted((HERE / "inventory").glob("*.json")):
        items.update({item["id"]: item for item in json.loads(path.read_text())["items"]})
    out = {}
    for ident, item in items.items():
        owner, _, name = ident.rpartition(".")
        about = item["doc"]
        if not about:
            of = items.get(owner, {}).get("doc", "")
            about = f"{item['kind'].capitalize()} {name} of {owner}, which has no docstring of its own in the wheel. {of}"
        out[ident] = about
    return out


def write_table(rows: list) -> None:
    """docs/feature-comparison.tsv: one line for each entry."""
    about = descriptions()
    head = ["name", "tool", "what it does", "state in sdim", "sdim name", "work", "task or branch",
            "what a user sees", "difference or reason"]
    lines = ["\t".join(head)]
    for row in rows:
        tool = "xtim" if row["id"].startswith("xtim") else "stim"
        values = [row["id"], tool, about[row["id"]], STATUS[row["status"]], row["sdim"], row["work"] or "none",
                  holder(row), SEVERITY.get(row["severity"], "none"),
                  " ".join(v for v in (row["note"], row["severity_note"]) if v)]
        lines.append("\t".join(" ".join(str(v).split()) or "none" for v in values))
    PAGE.with_suffix(".tsv").write_text("\n".join(lines) + "\n")


def write_other_tools() -> None:
    """docs/feature-comparison-other-tools.md: fewer columns, and judged by reading, not by running."""
    scope: dict = {}
    exec((HERE / "others" / "state.py").read_text(), scope)
    states = ("has", "partly", "missing", "not wanted")
    counts, parts = [], []
    for path in sorted((HERE / "others").glob("*.json")):
        data = json.loads(path.read_text())
        tool, rows = data["tool"], []
        for item in data["items"]:
            found = next((r for r in scope["RULES"] if r[0] == tool and re.search(r[1], item["id"])), None)
            if found is None:
                raise SystemExit(f"{item['id']}: no rule in others/state.py")
            rows.append([f"`{item['id']}`", found[2], found[3], found[4]])
        counts.append([tool, data["version"], len(rows)] + [sum(r[1] == s for r in rows) for s in states])
        rows.sort(key=lambda r: (states.index(r[1]), r[0]))
        parts += [f"## {tool} {data['version']}", "", *table(["name", "state", "sdim name", "note"], rows)]
    lines = ["# ultsim and five more tools", "",
             "Public names of PyMatching, QuickQudits, Clifft, Tsim and lagsim, listed from their wheels by "
             "`benchmarks/features/inventory.py`, with what sdim has for each. Unlike the Stim and xtim rows, "
             "these were judged by reading signatures and docstrings, not by running both.",
             "", "A name under shepherd is in the companion package `shepherd/`.", "",
             *table(["tool", "version", "names", *states], counts), *parts]
    lines += ultsim()
    PAGE.with_name("feature-comparison-other-tools.md").write_text("\n".join(lines).rstrip() + "\n")


def ultsim() -> list:
    """The section on ultsim, which has no wheel to list here."""
    scope: dict = {}
    exec((HERE / "others" / "ultsim.py").read_text(), scope)
    states = ("has", "partly", "missing", "not wanted")
    rows = sorted(scope["ROWS"], key=lambda r: (states.index(r[1]), r[0]))
    for found in rows:
        path = found[3].split("::")
        if found[3] != "none" and not (PAGE.parent.parent / path[0]).exists():
            raise SystemExit(f"ultsim {found[0]}: no test file {path[0]}")
    absent = {r[0] for r in rows if r[1] == "missing"}
    there = []
    for branch, names in held.ULTSIM.items():
        if set(names) - absent:
            raise SystemExit(f"held.ULTSIM: not missing ultsim names {sorted(set(names) - absent)}")
        there.append(f"`{branch}` has a private call for {len(names)} of the {len(absent)} distinct missing names: "
                     + ", ".join(f"`{n}`" for n in names) + ". No pushed branch has the rest.")

    return ["", "## ultsim", "",
            "Exact, q = 2 only, no noise, at commit `bd94cf3b` (MIT). It is built from source and is not on PyPI, "
            "so these rows were judged from its public names and signatures and were not run against it. "
            "A leading dot is a method or attribute.", "", *there, "",
            *table(["state", "names"], [[s, sum(r[1] == s for r in rows)] for s in states]),
            *table(["name", "state", "sdim name", "test", "q", "work", "note"],
                   [[f"`{r[0]}`", *r[1:6], r[6] or "none"] for r in rows])]


def main() -> None:
    rows = json.loads((HERE / "results.json").read_text())
    for row in rows:
        if row["status"] == "missing" and held.not_wanted(row["id"]):
            row.update(status="unwanted", note=held.SHAPE_REASON)
        row["task_name"] = task_name(row)
    versions = {t: json.loads((HERE / "inventory" / f"{t}.json").read_text())["version"] for t in ("stim", "xtim")}
    served = [r for r in rows if r["status"] in ("same", "diff")]
    primes = sum(r["q"] == "every prime tried" for r in served)
    qubit = sum(r["q"].startswith("q=2 only") for r in served)
    partly = sum(r["q"].startswith("not at") for r in served)
    untested = sum(r["test"] == "none" for r in served)
    lines = [
        "# Stim and xtim, entry by entry",
        "",
        f"Every public name, signature, gate, noise channel, file format and command of Stim {versions['stim']} and "
        f"xtim {versions['xtim']}, with what sdim has for it. A script makes the list from the installed wheels, "
        "and each row was run.",
        "",
        "To make it again, for these versions or new ones, with one environment for each tool:",
        "",
        "```bash",
        "cd benchmarks/features",
        "venv-stim/bin/python inventory.py stim --out inventory/stim.json",
        "venv-xtim/bin/python inventory.py xtim --out inventory/xtim.json",
        "python compare.py --stim venv-stim/bin/python --xtim venv-xtim/bin/python --sdim venv-sdim/bin/python",
        "python report.py",
        "```",
        "",
        "[`feature-comparison.tsv`](feature-comparison.tsv) holds the same entries, one a line, with what each does.",
        "[`feature-traps.md`](feature-traps.md) lists the differences that give a Stim or xtim user a wrong result "
        "by design. [`feature-comparison-other-tools.md`](feature-comparison-other-tools.md) covers ultsim and five "
        "more tools.",
        "",
        "The xtim and sdim environments also hold Stim, since some of their calls return Stim objects. "
        "`compare.py` fails if an entry has no probe, a field is empty, two values that should be equal differ, "
        "or a named test does not exist.",
        "",
        "## How to read it",
        "",
        "- **same**: a snippet with each tool gave equal values.",
        "- **differs**: both snippets ran, and the last column says what differs. A second column says what a "
        "user of the other tool sees: a wrong result with no error, an error, or only another name or form.",
        "- **missing**: sdim has no equal. The reference snippet ran, and the sdim names were looked for.",
        "- **not wanted**: with the reason in the last column.",
        f"- **q**: the sdim snippet of a row that is same or differs was run again at q = 3, 5, 7, 65537 and "
        f"2147483629. {primes} of {len(served)} such rows ran at every one, {partly} failed at some and {qubit} "
        "work at q = 2 only. Running without an error shows that the call works there, not that its values are "
        "right. The rest do not depend on q, and the column says why.",
        f"- **test**: a test of sdim that covers the row. {untested} rows that are same or differ have none.",
        "- **grid**: the step of `benchmarks/grid` (on the `benchmark-grid` branch) that times it.",
        "- **use**: how often a person who runs codes needs it, 3 (often), 2 (sometimes), 1 (rarely). "
        "**work**: a guess, S (hours), M (a day), L (several days).",
        "",
        *table(["tool", "entries", "same", "differs", "missing", "not wanted"], summary(rows)),
        "## What is missing",
        "",
        "Grouped by feature, the most useful first. Use and work are the largest among a group's entries.",
        "",
        *table(["feature", "use", "work", "task", "entries", "most used"], missing(rows)),
        *holdings(rows),
    ]
    for tool in ("stim", "xtim"):
        part = [r for r in rows if r["id"].startswith(tool)]
        lines += [f"## {tool}: missing entries", ""]
        gone = sorted((r for r in part if r["status"] == "missing"), key=lambda r: (-r["use"], r["id"]))
        lines += table(["entry", "use", "work", "task", "test", "grid", "what it would do"],
                       [[f"`{r['id']}`", r["use"], r["work"], holder(r), r["test"], r["grid"], r["note"]]
                        for r in gone])
        order = list(SEVERITY)
        chosen = sorted((r for r in part if r["status"] == "diff"), key=lambda r: (order.index(r["severity"]), r["id"]))
        lines += [f"## {tool}: differs", ""]
        lines += table(["entry", "what a user sees", "sdim", "q", "test", "grid", "difference"],
                       [[f"`{r['id']}`", SEVERITY[r["severity"]], r["sdim"], r["q"], r["test"], r["grid"],
                         " ".join(v for v in (r["note"], r["severity_note"]) if v)] for r in chosen])
        for status in ("same", "unwanted"):
            chosen = [r for r in part if r["status"] == status]
            lines += [f"## {tool}: {STATUS[status]}", ""]
            last = {"same": "note", "unwanted": "reason"}[status]
            lines += table(["entry", "sdim", "q", "test", "grid", last],
                           [[f"`{r['id']}`", r["sdim"], r["q"], r["test"], r["grid"], r["note"]] for r in chosen])
    PAGE.write_text("\n".join(lines).rstrip() + "\n")
    write_table(rows)
    write_other_tools()
    print(PAGE, len(rows), "entries")


if __name__ == "__main__":
    main()
