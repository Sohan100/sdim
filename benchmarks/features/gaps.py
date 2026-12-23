"""
Writes docs/feature-gaps.md: what sdim still lacks once a set of pushed branches counts as part of it.

    python gaps.py          after compare.py has written results.json

results.json is the run on the base of the table.  AFTER holds what changed when compare.py was run again
inside each branch head of HEADS, one head at a time.  held.py names the calls of the other missing entries,
which were not run.
"""

from __future__ import annotations

import collections
import json
import re
from pathlib import Path

import held
import report

HEADS = {
    "merged-upgrades": "5efbe42b", "missing-xtim-features": "12747c07", "heralded-noise": "7abb75a0",
    "shot-files-and-conversion": "b05eb5f8", "pauli-strings-through-circuits": "01e8e2c2",
    "error-search-and-flows": "19375271", "feedback-circuits-odd-q": "f51b0baf", "fewer-active-qubits": "ba5a43dc",
    "code-circuit-generators": "f2dc759c", "graphlike-error-splitting": "bc21e87e",
}
_SEPARATE = "Each copy of a circuit still numbers its observables anew, where Stim and xtim add them into one."

# entry: (status, severity, note).  A severity or note of None keeps the old one.
AFTER = {
    # equal values in a run
    "stim-gate.I_ERROR": ("same", "", "Read, checked and counted (heralded-noise)."),
    "stim-gate.II_ERROR": ("same", "", "Read, checked and counted (heralded-noise)."),
    "stim-gate.ELSE_CORRELATED_ERROR": ("same", "", "Long chains are read (heralded-noise)."),
    "stim.Tableau.__eq__": ("same", "", "Tableaus compare field by field (heralded-noise)."),
    "xtim-command.analyze_errors.--no-expectations": ("same", "", "missing-xtim-features."),
    "xtim.Circuit.__radd__": ("same", "", "missing-xtim-features."),
    "xtim.DemWithReject.dropped_expectation_columns": ("same", "", "missing-xtim-features."),
    "xtim.PostselectedLER.mode": ("same", "", "missing-xtim-features."),
    "xtim.PostselectedLER.p": ("same", "", "missing-xtim-features."),
    "xtim.RecordFidelity.clear": ("same", "", "missing-xtim-features."),
    "xtim.xdem.XdemLaw.dim": ("same", "", "missing-xtim-features."),
    # it runs, and the values are of another form
    "xtim.RecordFidelity.stats": ("diff", "name", "Other keys than xtim's (missing-xtim-features)."),
    "xtim.RecordFidelity.content_structures": ("diff", "name", "A list of dicts with other keys (missing-xtim-features)."),
    "xtim.attempts.AttemptProgram.text_sha256": ("diff", "name", "The digest of sdim's circuit text, which differs."),
    "xtim-gate.PAULI_EXPECTATION": ("diff", "name", "Read now. Its column is in sdim's model object."),
    "xtim.PostselectedLER": ("diff", "name", "mode and p exist now."),
    # still silent, for a narrower reason
    "xtim.Circuit.__add__": ("diff", "silent", _SEPARATE), "xtim.Circuit.__iadd__": ("diff", "silent", _SEPARATE),
    "xtim.Circuit.__mul__": ("diff", "silent", _SEPARATE), "xtim.Circuit.__imul__": ("diff", "silent", _SEPARATE),
    "xtim.Circuit.__rmul__": ("diff", "silent", _SEPARATE), "stim.Circuit.__mul__": ("diff", "silent", _SEPARATE),
    "stim.Circuit.__imul__": ("diff", "silent", _SEPARATE), "stim.Circuit.__rmul__": ("diff", "silent", _SEPARATE),
    "stim-format.circuit-text(.stim)": ("diff", "silent", _SEPARATE + " At q > 2 DETECTOR, CX and CZ mean other "
                                        "things, and U+2028 ends a comment."),
    "xtim.XdemSampler.score": ("diff", "silent", "The default rule is 'frame', not 'r2b'."),
}

# Groups of missing entries.  The first pattern that matches wins.
# (pattern, group, bundle, makes sense at q > 2, what it sits on)
GROUPS = (
    (r"CliffordString", "Clifford strings", "A", "yes", "_pauli_string.PauliString, _clifford_tableau"),
    (r"TableauSimulator", "Interactive tableau simulator calls", "A", "yes",
     "tableau_prime.ExtendedTableau, _clifford_tableau"),
    (r"PauliString", "Pauli string operators", "A", "yes", "_pauli_string.PauliString"),
    (r"Tableau(?!Simulator)", "Tableau operators and iterators", "A", "yes", "_clifford_tableau.CliffordTableau"),
    (r"CircuitRepeatBlock|DemRepeatBlock|fold_loops", "REPEAT block objects and folded models", "E", "yes",
     "circuit._OperationStore (repeat-blocks-in-circuits, which was not on the list of heads)"),
    (r"FlipSimulator", "Interactive frame simulator", "B", "yes", "the frame sampler in program.py"),
    (r"explain_errors|CircuitErrorLocation|FlippedMeasurement|TargetWithCoords|CircuitTargetsInside",
     "Explaining errors", "B", "yes", "dem.py mechanism sources, _error_search"),
    (r"sat_problem", "SAT problem files", "B", "q = 2 only as written", "_error_search"),
    (r"approx_equals|rounded|Circuit\.inverse$|time_reversed|Flow\.__mul__|GateData\.flows",
     "Circuit, model and flow utilities", "B", "yes", "circuit.py, dem.py, _flows"),
    (r"diagram", "Diagrams", "C", "yes", "_diagrams"),
    (r"sweep", "Sweep bits", "D", "yes, a sweep value is a digit mod q", "the sweep switch of gatedata, _m2d"),
    (r"\btag\b|\.tag$|noise_tag", "Tags", "D", "yes", "operation parameters, stim_io"),
    (r"ran_without_feedback", "Conversion of feedback circuits", "D", "yes", "_m2d, _feedback_rewrite"),
    (r"convert|sample_dem|CompiledDemSampler|ToDetectionEventsConverter", "Shot file options", "D", "yes",
     "_shots, _m2d, the model sampler"),
    (r"GateData|GateTarget|DemTarget|DemInstruction\.type|__repr__|skip_reference_sample",
     "Stim's own object shapes (we would mark them not wanted)", "-", "no meaning of its own", "_gate_facts"),
    (r"XtimGpu|gpu|\.device$", "GPU sampling (not planned)", "-", "yes", "nothing"),
    (r"^xtim", "State budget and attempt details", "F", "yes", "port.py, magic.py"),
)
ULTSIM_GROUPS = {
    "Circuit utilities.": ("Circuit utilities", "B", "yes", "circuit.py"),
    "Rows in the Heisenberg picture with outcome symbols.": ("Rows with outcome symbols", "A", "yes",
                                                             "_symbol_run, _pauli_run"),
    "sdim converts to Cirq only.": ("Qiskit conversion", "G", "no, Qiskit is qubits only", "cirq_interop"),
    "Expectation values.": ("Probability of an outcome", "A", "yes", "_expectation"),
    "Gates made on the fly.": ("Gates made on the fly", "A", "yes", "_pauli_run"),
    "Pauli strings and symbolic outcomes, assigned.": ("Pauli string operators", "A", "yes",
                                                       "_pauli_string.PauliString"),
}
BUNDLES = {"A": "Pauli, Clifford and tableau algebra", "B": "errors, frames and utilities", "C": "diagrams",
           "D": "files, sweeps and tags", "E": "repeat blocks", "F": "xtim details", "G": "Qiskit",
           "-": "not for building"}
SIZE = {"S": "small", "M": "medium", "L": "large", "none": "small"}


def status_after(rows: list) -> list:
    """The rows with their status once the branches count: "built" is a call that exists and was not compared."""
    out = []
    for row in rows:
        row = dict(row)
        if row["id"] in AFTER:
            status, severity, note = AFTER[row["id"]]
            row.update(status=status, severity=severity, note=note, severity_note="")
        elif row["status"] == "missing" and held.held(row["id"]):
            branch, visibility = held.held(row["id"])
            row.update(status="built", note=f"{branch} ({visibility})")
        out.append(row)
    return out


def group_of(row: dict) -> tuple:
    for pattern, *group in GROUPS:
        if re.search(pattern, row["id"]):
            return tuple(group)
    raise SystemExit(f"{row['id']}: no group")


def main() -> None:
    old = json.loads((report.HERE / "results.json").read_text())
    unknown = set(AFTER) - {r["id"] for r in old}
    assert not unknown, unknown
    rows = status_after(old)
    scope: dict = {}
    exec((report.HERE / "others" / "ultsim.py").read_text(), scope)
    ultsim = scope["ROWS"]
    built = {name for names in held.ULTSIM.values() for name in names}

    states = ("same", "diff", "built", "missing", "unwanted")
    counts = [[tool] + [sum(r["status"] == s and r["id"].startswith(tool) for r in rows) for s in states]
              for tool in ("stim", "xtim")]
    counts.append(["ultsim", sum(r[1] == "has" for r in ultsim), sum(r[1] == "partly" for r in ultsim),
                   sum(r[1] == "missing" and r[0] in built for r in ultsim),
                   sum(r[1] == "missing" and r[0] not in built for r in ultsim),
                   sum(r[1] == "not wanted" for r in ultsim)])
    groups: dict = collections.defaultdict(list)
    for row in rows:
        if row["status"] == "missing":
            name, bundle, qudit, base = group_of(row)
            does = re.split(r"(?<=[.!?]) (?=[A-Z])", " ".join(row["note"].split()))
            does = " ".join(does[1:] if does[0].startswith("With ") and len(does) > 1 else does)
            groups[bundle, name, qudit, base].append([f"`{row['id']}`", SIZE[row["work"] or "none"], does])
    for r in ultsim:
        if r[1] == "missing" and r[0] not in built:
            name, bundle, qudit, base = ULTSIM_GROUPS.get(r[6], (None,) * 4)
            assert name, r
            groups[bundle, name, qudit, base].append([f"ultsim `{r[0]}`", SIZE[r[5]], r[6]])

    lines = ["# What sdim still lacks against Stim, xtim and ultsim", "",
             "These branches count as part of sdim here, and none of them is merged by this page: "
             + ", ".join(f"`{b}` {h}" for b, h in HEADS.items()) + ". `feature-comparison` counts too, for gate "
             "data. Names are as they are on the branches, and nothing public changes.", "",
             "Same and differs come from runs, of `compare.py` inside each head for what a branch changed. "
             "Built means a branch has a call for the entry and no value was compared. Most of those calls are "
             "private. The ultsim rows were judged by reading.", "",
             *report.table(["tool", "same", "differs", "built, not compared", "missing", "not wanted"], counts),
             "## Missing", "",
             "One session could build each lettered bundle: " + ", ".join(f"{k}, {v}" for k, v in BUNDLES.items()
                                                                          if k != "-") + ".", ""]
    order = sorted(groups, key=lambda k: (k[0] == "-", k[0], k[1]))
    lines += report.table(["bundle", "group", "entries", "makes sense at q > 2", "sits on"],
                          [[b, name, len(groups[b, name, q, base]), q, base] for b, name, q, base in order])
    for key in order:
        bundle, name, qudit, base = key
        lines += [f"### {name}", "", f"Bundle {bundle if bundle != '-' else 'none'}. q > 2: {qudit}. "
                  f"Sits on {base}.", "", *report.table(["entry", "size", "what it does"], sorted(groups[key]))]

    differs = [r for r in rows if r["status"] == "diff"]
    silent = sorted((r for r in differs if r["severity"] == "silent"), key=lambda r: r["id"])
    lines += ["## Differs: what a user who comes from that tool sees", "",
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
    for row in counts:
        print(*row)
    print({k[1]: (k[0], len(v)) for k, v in groups.items()})
    print([sum(r["severity"] == s and r["id"].startswith(t) for r in differs) for t in ("stim", "xtim")
           for s in report.SEVERITY])


if __name__ == "__main__":
    main()
