"""
Writes docs/feature-gaps.md: what sdim still lacks against Stim, xtim and ultsim.

    python gaps.py          after compare.py has written results.json

results.json is the run on the base of the table.  An entry is closed only when it is in ROUND, the
merged branch of this count: FIXED holds what compare.py showed when it ran inside ROUND, and held.py's
rules are looked up in ROUND.  WAITING and PUSHED say which branch head has a call for an open entry.
The rules say that a call exists, not that its values match.
"""

from __future__ import annotations

import collections
import json
import re
import subprocess

import held
import report

ROUND = "2c2fc3ba"  # merged-upgrades
_SEPARATE = "Each copy of a circuit still numbers its observables anew, where Stim and xtim add them into one."

# entry: (status, severity, note), from the run inside ROUND.
FIXED = {
    "stim-gate.I_ERROR": ("same", "", "Read, checked and counted."),
    "stim-gate.II_ERROR": ("same", "", "Read, checked and counted."),
    "stim-gate.ELSE_CORRELATED_ERROR": ("same", "", "Long chains are read."),
    "stim.Tableau.__eq__": ("same", "", "Tableaus compare field by field."),
    "xtim.Circuit.__add__": ("diff", "silent", _SEPARATE), "xtim.Circuit.__iadd__": ("diff", "silent", _SEPARATE),
    "xtim.Circuit.__mul__": ("diff", "silent", _SEPARATE), "xtim.Circuit.__imul__": ("diff", "silent", _SEPARATE),
    "xtim.Circuit.__rmul__": ("diff", "silent", _SEPARATE), "stim.Circuit.__mul__": ("diff", "silent", _SEPARATE),
    "stim.Circuit.__imul__": ("diff", "silent", _SEPARATE), "stim.Circuit.__rmul__": ("diff", "silent", _SEPARATE),
    "stim-format.circuit-text(.stim)": ("diff", "silent", _SEPARATE + " At q > 2 DETECTOR, CX and CZ mean other "
                                        "things, and U+2028 ends a comment."),
    "xtim.XdemSampler.score": ("diff", "silent", "The default rule is 'frame', not 'r2b'."),
}

# Reviewed branches that wait for the next merge, and pushed branches that were not on that list.
WAITING = {"utilities": ("circuit-utilities", "c9d4242e"), "diagrams": ("more-diagrams", "251dc52a"),
           "errors": ("error-search-and-flows", "909bfcbb"), "codes": ("code-circuit-generators", "fda35fb3"),
           "pauli": ("pauli-strings-through-circuits", "8b595cd5"), "shots": ("shot-file-options", "d016c6c3")}
PUSHED = {"xtim": ("missing-xtim-features", "415fcd72"), "strings": ("clifford-string-algebra", "origin")}
BRANCHES = {**WAITING, **PUSHED}

# (pattern, key of BRANCHES, file, a string that must be in that file there).  The first match wins.
RULES = (
    (r"stim\.CliffordString", "pauli", "sdim/_clifford_string.py", "class CliffordString"),
    (r"stim\.(TableauIterator|Tableau\.(__add__|__iadd__|__pow__|iter_all|prepend|to_pauli_string|"
     r"inverse_[xyz]_output)$)", "pauli", "sdim/_clifford_tableau.py", "def inverse_x_output"),
    (r"stim\.TableauSimulator\.(current_inverse_tableau|do_tableau|measure_kickback|set_inverse_tableau)", "pauli",
     "sdim/_clifford_tableau.py", "def measure_kickback"),
    (r"stim\.PauliString(Iterator.*|\.iter_all)$", "pauli", "sdim/_pauli_string.py", "def iter_all"),
    (r"stim\.PauliString\.(__getitem__|__rmul__|__truediv__|__itruediv__|extended_product|from_unitary_matrix)$",
     "strings", "sdim/_pauli_items.py", "def extended_product"),
    (r"stim\.PauliString\.__setitem__$", "strings", "sdim/_pauli_string.py", "def __setitem__"),
    (r"stim\.Tableau\.inverse_[xyz]_output_pauli|stim\.Tableau\.from_state_vector", "strings",
     "sdim/_tableau_entries.py", "def from_state_vector"),
    (r"stim\.Circuit\.inverse$", "errors", "sdim/_inverse.py", "def inverse"),
    (r"approx_equals|\.rounded$", "errors", "sdim/_approx.py", "def rounded"),
    (r"time_reversed_for_flows", "errors", "sdim/_time_reverse.py", "def time_reversed_for_flows"),
    (r"sat_problem", "errors", "sdim/_sat.py", "def shortest_error_sat_problem"),
    (r"stim\.FlipSimulator\.(?!to_numpy)", "errors", "sdim/_flip_simulator.py", "class FlipSimulator"),
    (r"explain_errors|CircuitErrorLocation\.(flipped_measurement|tick_offset)$|"
     r"FlippedMeasurement(\.__init__|\.record_index)?$|TargetWithCoords|CircuitTargetsInsideInstruction(?!\.tag)",
     "errors", "sdim/_explain.py", "class FaultLocation"),
    (r"stim-diagram\.timeslice|diagram\.--remove_noise", "diagrams", "sdim/_diagram_slices.py", "def timeslice_svg"),
    (r"stim-diagram\.(timeline-3d|matchgraph-3d)", "diagrams", "sdim/_diagram_3d.py", "def matchgraph_3d_html"),
    (r"stim-diagram\.interactive", "diagrams", "sdim/_diagram_stepper.py", "def stepper_html"),
    (r"stim-generated\.|stim-command\.gen\.", "codes", "sdim/_codes.py", "def generated"),
    (r"m2d\.--(sweep|sweep_format|ran_without_feedback)$|stim-command\.convert\.--(circuit|types|obs_out|"
     r"obs_out_format)$|stim-command\.sample_dem\.", "shots", "sdim/_cli_shots.py", '"--ran_without_feedback"'),
    (r"CompiledDemSampler\.sample_write", "shots", "sdim/_dem_files.py", "def sample_write"),
    (r"ToDetectionEventsConverter\.(__repr__|convert_file)$", "shots", "sdim/_m2d.py", "def convert_file"),
    (r"num_sweep_bits", "shots", "sdim/circuit.py", "def num_sweep_bits"),
    (r"stim-syntax\.(tag|sweep-target)$|CircuitInstruction\.tag$|DemInstruction\.tag$", "shots", "sdim/_tags.py",
     "class TaggedModel"),
    (r"xtim\.Result\.group_plan_content", "xtim", "sdim/port.py", "def _group_plans"),
    (r"xtim\.Segment\.born_dec", "xtim", "sdim/_port_axes.py", "def decision_operators"),
    (r"xtim\.attempts\.segment_seed", "xtim", "sdim/attempts.py", "def _segment_seed"),
    # the rest of what the xtim branch had at the count before
    (r"^xtim(?!.*(gpu|Gpu|XdemSampler\.device|state_budget|live_state))", "xtim", "sdim/port.py", "def group_signs"),
)
# ultsim's missing names, judged by reading.  In ROUND:
_ULTSIM_IN = [n for n in held.ULTSIM["pauli-strings-through-circuits"] if n not in ("expectation", ".expectation")]
_ULTSIM = {
    "utilities": ".layers .depth .is_unitary .expand_to_generators .ops_array .pauli_arrays Circuit.from_qiskit "
                 ".to_qiskit .from_qiskit(p) .to_qiskit_label",
    "errors": ".inverse",
    "pauli": "expectation .expectation .is_hermitian .is_proper .adjoint_row .adjoint_symbols .row_symbols "
             ".row_with_outcomes .rows",
    "strings": ".from_codes",
}
# Old bundle of an entry, as docs/feature-gaps.md counted them at ba8f8136.
OLD = {"A": 66, "B": 54, "C": 9, "D": 22, "E": 17, "F": 5, "G": 5}
BUNDLES = {"A": "Pauli, Clifford and tableau algebra", "B": "errors, frames and utilities", "C": "diagrams",
           "D": "files, sweeps and tags", "E": "REPEAT block objects and folded models", "F": "xtim details",
           "G": "Qiskit"}
# (pattern on a Stim or xtim entry, bundle, group)
GROUPS = (
    (r"CliffordString", "A", "Clifford strings"), (r"TableauSimulator", "A", "interactive tableau calls"),
    (r"PauliString", "A", "Pauli string operators"), (r"Tableau(?!Simulator)", "A", "tableau operators"),
    (r"CircuitRepeatBlock|DemRepeatBlock|fold_loops", "E", "REPEAT block objects and folded models"),
    (r"stack_frames|CircuitErrorLocationStackFrame", "E", "stack frames of explained errors"),
    (r"FlipSimulator", "B", "interactive frame simulator"),
    (r"explain_errors|CircuitErrorLocation|FlippedMeasurement|TargetWithCoords|CircuitTargetsInside",
     "B", "explained errors"),
    (r"sat_problem", "B", "SAT problem files"),
    (r"approx_equals|rounded|Circuit\.inverse$|time_reversed|Flow\.__mul__|GateData\.flows", "B",
     "circuit, model and flow utilities"),
    (r"diagram", "C", "diagrams"), (r"sweep", "D", "sweep bits"), (r"\btag\b|\.tag$|noise_tag", "D", "tags"),
    (r"ran_without_feedback", "D", "conversion of feedback circuits"),
    (r"convert|sample_dem|CompiledDemSampler|ToDetectionEventsConverter", "D", "shot file options"),
    (r"stim-generated\.|stim-command\.gen\.", "codes", "code circuit generators"),
    (r"^xtim.*(gpu|Gpu|XdemSampler\.device)", "GPU", "GPU sampling"),
    (r"xtim\.(Result\.group_plan_content|Segment\.born_dec|attempts\.segment_seed|live_state_bytes|"
     r"state_budget_bytes)", "F", "state budget and attempt details"),
    (r"^xtim", "xtim", "other xtim features"),
)
ULTSIM_GROUPS = {
    "Circuit utilities.": ("B", "circuit utilities"),
    "Rows in the Heisenberg picture with outcome symbols.": ("A", "rows with outcome symbols"),
    "sdim converts to Cirq only.": ("G", "Qiskit conversion"),
    "Expectation values.": ("A", "expectation values and probabilities"),
    "Gates made on the fly.": ("A", "gates made on the fly"),
    "Pauli strings and symbolic outcomes, assigned.": ("A", "Pauli string operators"),
    "Pauli strings through a circuit.": ("A", "Pauli strings through a circuit"),
    "Outcomes as formulas. Pauli strings and symbolic outcomes, assigned.": ("A", "outcomes as formulas"),
    "Detectors found without annotations. Assigned to no one.": ("B", "detectors found without annotations"),
}
SIZE = {"S": "small", "M": "medium", "L": "large", "none": "small"}
USE = {3: "often", 2: "sometimes", 1: "rarely"}


def _file(key: str, path: str) -> str:
    branch, head = BRANCHES[key]
    head = f"origin/{branch}" if head == "origin" else head
    return subprocess.run(["git", "show", f"{head}:{path}"], capture_output=True, text=True, check=True,
                          cwd=report.HERE).stdout


def _in_round(ident: str) -> bool:
    """Whether held.py's rule for the entry finds its string in ROUND."""
    if ident.startswith("xtim"):
        return False  # the run inside ROUND found none of the xtim entries
    for pattern, branch, path, symbol, _ in held.RULES:
        if re.search(pattern, ident):
            if branch is None:
                return False
            done = subprocess.run(["git", "show", f"{ROUND}:{path}"], capture_output=True, text=True,
                                  cwd=report.HERE)
            return done.returncode == 0 and symbol in done.stdout
    return False


def where(ident: str) -> str:
    """"merged", a key of BRANCHES, or "none" for an entry that is missing on the base of the table."""
    if _in_round(ident):
        return "merged"
    for pattern, key, _, _ in RULES:
        if re.search(pattern, ident):
            return key
    return "none"


def group_of(row: dict) -> tuple:
    for pattern, bundle, group in GROUPS:
        if re.search(pattern, row["id"]):
            return bundle, group
    return "-", "no group"


def main() -> None:
    for pattern, key, path, symbol in RULES:
        assert symbol in _file(key, path), f"{pattern}: {symbol} is not in {path} of {BRANCHES[key]}"
    rows = json.loads((report.HERE / "results.json").read_text())
    scope: dict = {}
    exec((report.HERE / "others" / "ultsim.py").read_text(), scope)

    # every entry that is missing on the base: (id, tool, bundle, group, where, use, size, what it does)
    points = []
    for row in rows:
        if row["id"] in FIXED:
            status, severity, note = FIXED[row["id"]]
            was = row["status"]
            row.update(status=status, severity=severity, note=note, severity_note="")
            if was != "missing":
                continue
            points.append((row["id"], "stim", *group_of(row), "merged", row["use"], "small", note))
        elif row["status"] == "missing":
            if held.not_wanted(row["id"]):
                row.update(status="unwanted")
                continue
            does = re.split(r"(?<=[.!?]) (?=[A-Z])", " ".join(row["note"].split()))
            does = " ".join(does[1:] if does[0].startswith("With ") and len(does) > 1 else does)
            points.append((row["id"], row["id"][:4], *group_of(row), where(row["id"]), row["use"],
                           SIZE[row["work"] or "none"], does))
    ultsim = scope["ROWS"]
    for r in ultsim:
        if r[1] == "missing":
            key = "merged" if r[0] in _ULTSIM_IN else next(
                (k for k, names in _ULTSIM.items() if r[0] in names.split()), "none")
            if r[0] in (".detector", ".detectors"):
                key = "merged"
            bundle, group = ULTSIM_GROUPS[r[6]]
            points.append((f"ultsim {r[0]}", "ults", bundle, group, key, 1, SIZE[r[5]], r[6]))

    opened = [p for p in points if p[4] != "merged"]
    loose = [p[0] for p in opened if p[2] == "-"]
    assert not loose, f"open entries without a group: {loose}"
    for row in rows:
        if row["status"] == "missing":
            row["status"] = "open"
        if row["status"] == "open" and where(row["id"]) == "merged":
            row["status"] = "built"
    states = ("same", "diff", "built", "open", "unwanted")
    counts = [[tool] + [sum(r["status"] == s and r["id"].startswith(tool) for r in rows) for s in states]
              for tool in ("stim", "xtim")]
    counts.append(["ultsim", sum(r[1] == "has" for r in ultsim), sum(r[1] == "partly" for r in ultsim),
                   sum(p[1] == "ults" and p[4] == "merged" for p in points),
                   sum(p[1] == "ults" and p[4] != "merged" for p in points),
                   sum(r[1] == "not wanted" for r in ultsim)])

    names = {**BUNDLES, "codes": "code circuit generators", "xtim": "other xtim features", "GPU": "GPU sampling"}
    bundle_rows = []
    for key, label in names.items():
        mine = [p for p in opened if p[2] == key]
        waiting = sum(p[4] in WAITING for p in mine)
        pushed = sum(p[4] in PUSHED for p in mine)
        bundle_rows.append([f"{key}, {label}" if key in BUNDLES else label, OLD.get(key, 0), len(mine), waiting,
                            pushed, len(mine) - waiting - pushed])
    bundle_rows.append(["all"] + [sum(r[i] for r in bundle_rows) for i in range(1, 6)])

    lines = ["# What sdim still lacks against Stim, xtim and ultsim", "",
             f"Counted on `merged-upgrades` {ROUND}. A point is closed only when it is there. Built means that "
             "branch has a call for the entry, mostly private, and no value was compared. Same and differs "
             "come from runs of `compare.py`. The ultsim rows were judged by reading.", "",
             *report.table(["tool", "same", "differs", "built, not compared", "open", "not wanted"], counts),
             "## The bundles", "",
             "\"Before\" is the count of 2026-12-23, which took pushed branches as part of sdim. So an entry "
             "that was built then and is not merged now counts as open again.", "",
             *report.table(["bundle", "open before", "open now", "of these, on a reviewed branch",
                            "on another pushed branch", "on no branch"], bundle_rows)]

    lines += ["## Waiting on reviewed branches", ""]
    for key, (branch, head) in BRANCHES.items():
        if key == "xtim":
            lines += ["## On pushed branches that are not on the list for the next merge", ""]
        mine = [p for p in opened if p[4] == key]
        by_group = collections.Counter(p[3] for p in mine)
        head = "its head" if head == "origin" else head
        lines += [f"**`{branch}`**, {head}, {len(mine)} entries: "
                  + ", ".join(f"{g} {n}" for g, n in by_group.most_common()) + ".", "",
                  ", ".join(f"`{p[0]}`" for p in sorted(mine)) + ".", ""]

    nobody: dict = collections.defaultdict(list)
    for p in opened:
        if p[4] == "none":
            nobody[p[3]].append(p)
    order = sorted(nobody.items(), key=lambda kv: (-max(p[5] for p in kv[1]), kv[0] == "GPU sampling",
                                                   -len(kv[1]), kv[0]))
    largest = ("large", "medium", "small")
    lines += ["## On no branch", "",
              "What a user would miss first comes first. \"Missed\" and the size are the largest in a group, and "
              "both are estimates. GPU sampling is not planned.", "",
              *report.table(["group", "entries", "missed", "size"],
                            [[g, len(v), USE[max(p[5] for p in v)], next(s for s in largest
                                                                         if s in {p[6] for p in v})]
                             for g, v in order])]
    for group, entries in order:
        lines += [f"### {group.capitalize() if not group.startswith(('REPEAT', 'GPU')) else group}", "",
                  *report.table(["entry", "missed", "size", "what it does"],
                                [[f"`{p[0]}`", USE[p[5]], p[6], p[7]]
                                 for p in sorted(entries, key=lambda p: (-p[5], p[0]))])]

    differs = [r for r in rows if r["status"] == "diff"]
    silent = sorted((r for r in differs if r["severity"] == "silent"), key=lambda r: r["id"])
    lines += ["## Differs: what a user who comes from that tool sees", "",
              "No branch yet merges the observables of joined circuits.", "",
              *report.table(["tool", "wrong result, no error", "raises", "other name or form"],
                            [[tool] + [sum(r["severity"] == s and r["id"].startswith(tool) for r in differs)
                                       for s in report.SEVERITY] for tool in ("stim", "xtim")]),
              "### Wrong result, no error", "",
              *report.table(["entry", "why"],
                            [[f"`{r['id']}`", r.get("severity_note") or r["note"]] for r in silent])]
    for severity, title in (("error", "Raises"), ("name", "Other name or form")):
        lines += [f"### {title}", "",
                  ", ".join(f"`{r['id']}`" for r in sorted(differs, key=lambda r: r["id"])
                            if r["severity"] == severity) + ".", ""]
    lines += ["The reason for each of these is in [`feature-comparison.tsv`](feature-comparison.tsv)."]
    report.PAGE.with_name("feature-gaps.md").write_text("\n".join(lines).rstrip() + "\n")

    for row in counts + bundle_rows:
        print(*row, sep=" | ")
    for key in BRANCHES:
        print(key, sum(p[4] == key for p in opened))
    for g, v in order:
        print("NONE", g, len(v), USE[max(p[5] for p in v)], collections.Counter(p[6] for p in v),
              " ".join(p[0].replace("stim.", "").replace("stim-command.", "cmd ") for p in v)[:300])


if __name__ == "__main__":
    main()
