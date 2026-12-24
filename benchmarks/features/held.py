"""
Which pushed branch holds an entry that the base of this table lacks.

Each rule is (pattern on the entry, branch, file, a string that must be in that file, visibility).
"public" means a user can call it on that branch.  "private" means it is in an underscore module or
behind a private switch.  "private, no command" is a Python call where the entry is a command or an
option of one.  The first rule that matches wins.  An entry no rule matches is held by no branch.
The rules say that the call exists, not that it gives the same values as the entry's tool.

    python held.py          checks every rule against origin/<branch> and prints the counts
"""
import collections
import json
import pathlib
import re
import subprocess

HERE = pathlib.Path(__file__).parent

_S, _SHOTS, _M2D = "shot-files-and-conversion", "sdim/_shots.py", "sdim/_m2d.py"
_E = "error-search-and-flows"
_P, _PS, _CT = "pauli-strings-through-circuits", "sdim/_pauli_string.py", "sdim/_clifford_tableau.py"
_G, _GS = "graphlike-error-splitting", "sdim/_graphlike.py"
_H, _C = "heralded-noise", "code-circuit-generators"
_F, _GF = "feature-comparison", "sdim/_gate_facts.py"
_X = "missing-xtim-features"
PUB, PRIV, NOCMD = "public", "private", "private, no command"

RULES = (
    # missing xtim features
    (r"xtim\.Circuit\.expectation_columns", _X, "sdim/_magic_columns.py", "def expectation_columns", PUB),
    (r"xtim\.Result\.(decisions|group_decisions|group_outcomes|group_prefix|group_signs|signs)$|"
     r"xtim\.Segment\.plan_structure", _X, "sdim/port.py", "def group_signs", PUB),
    (r"xtim\.(Consume\.decisions|RecordFidelity\.|attempts\.AttemptProgram\.|twirl\.PartitionedTwirlSampler\."
     r"record_report)", _X, "sdim/port.py", "def group_decisions", PUB),
    (r"xtim\.XtimDemWarning", _X, "sdim/magic.py", "DemWarning", PUB),
    (r"xtim\.xdem\.XdemCorrection\.late", _X, "sdim/_magic_correct.py", "late: dict", PUB),
    (r"xtim\.xdem\.XdemStatus\.num_cspaces", _X, "sdim/_magic_loop.py", "def spaces", PUB),
    # detectors that a circuit misses
    (r"Circuit\.missing_detectors", _P, "sdim/_fixed_records.py", "def missing_detectors", PRIV),
    # heralded noise
    (r"stim-gate\.HERALDED_", _H, "sdim/stim_io.py", "HERALDED_ERASE", "public, q=2"),
    (r"allow_gauge_detectors", _H, "sdim/dem.py", "def _dem_with_gauges", PRIV),
    (r"stim-syntax\.pauli-observable", _H, "sdim/stim_io.py", "def observable_pauli", PRIV),
    # shot files and detection events
    (r"m2d\.--(sweep|sweep_format|ran_without_feedback)$", None, None, None, None),
    (r"stim-command\.m2d(\.--skip_reference_sample)?$|stim-command\.m2d\.--(circuit|append_observables)$",
     _S, _M2D, "def compile_m2d_converter", NOCMD),
    (r"stim-command\.m2d\.--(in|out|obs_out)(_format)?$", _S, _SHOTS, "def read_shots", NOCMD),
    (r"compile_m2d_converter|CompiledMeasurementsToDetectionEventsConverter(\.(__init__|convert))?$",
     _S, _M2D, "def compile_m2d_converter", PRIV),
    (r"stim-command\.convert\.--(circuit|types|obs_out|obs_out_format)$", None, None, None, None),
    (r"stim-command\.convert", _S, _SHOTS, "def convert_shots", NOCMD),
    (r"stim-command\.(sample|detect)\.--(obs_out_format|out|out_format)$", _S, _SHOTS, "def sample_to_file", NOCMD),
    (r"Compiled(Measurement|Detector)Sampler\.sample_write", _S, _SHOTS, "def sample_to_file", PRIV),
    (r"read_shot_data_file", _S, _SHOTS, "def read_shots", PRIV),
    (r"write_shot_data_file", _S, _SHOTS, "def write_shots", PRIV),
    (r"stim-format\.(hits|ptb64)", _S, _SHOTS, '"ptb64"', PRIV),
    # graphlike splitting
    (r"analyze_errors\.--(decompose_errors|block_decompose|ignore_decomposition_failures)", _G, _GS,
     "def split_circuit", NOCMD),
    (r"DemTarget\.(is_separator|separator)$|DemInstruction\.target_groups|target_separator", _G, _GS,
     "class SplitModel", PRIV),
    # code circuits
    (r"stim-generated\.|stim-command\.gen\.", _C, "sdim/_codes.py", "def generated", PRIV),
    # record feedback
    (r"with_inlined_feedback", "feedback-circuits-odd-q", "sdim/_feedback_rewrite.py", "def rewrite", PRIV),
    # error search, regions, flows, diagrams
    (r"search_for_undetectable_logical_errors", _E, "sdim/_error_search.py", "def shortest_error", PRIV),
    (r"shortest_graphlike_error$", _E, "sdim/_error_search.py", "def shortest_graphlike_error", PRIV),
    (r"Flow\.__mul__|GateData\.flows|time_reversed", None, None, None, None),
    (r"Circuit\.has_flow|Circuit\.has_all_flows|Circuit\.flow_generators|solve_flow_measurements|stim\.Flow",
     _E, "sdim/_flows.py", "def flow_generators", PRIV),
    (r"stim-diagram\.(timeline-svg|matchgraph-svg)|DetectorErrorModel\.diagram", _E, "sdim/_diagrams.py",
     "def matchgraph_svg", PRIV),
    (r"stim-diagram\.detslice(-with-ops)?-(text|svg)|stim-command\.diagram\.--(tick|filter_coords)$", _E,
     "sdim/_diagrams.py", "def circuit_svg", PRIV),
    (r"Circuit\.detecting_regions", _E, "sdim/_regions.py", "def detecting_regions", PRIV),
    (r"from_unitary_matrix$(?<!PauliString\.from_unitary_matrix)", _E, "sdim/_clifford_unitary.py",
     "def tableau_from_unitary", PRIV),
    # Pauli strings and tableaus
    (r"PauliString\.(after|before)$", _P, _PS, "def after(", PRIV),
    (r"PauliString\.(__add__|__len__|__mul__|__iadd__|__imul__|random)$", _P, _PS, "def random(", PRIV),
    (r"PauliString\.commutes$", _P, _PS, "def commutes(", PRIV),
    (r"Tableau\.(__call__|__eq__|__mul__|then|inverse|to_circuit|from_stabilizers)$|Circuit\.to_tableau",
     _P, _CT, "def from_stabilizers", PRIV),
    (r"TableauSimulator\.postselect_", _P, _CT, "def postselect_observable", PRIV),
    (r"TableauSimulator\.set_state_from_stabilizers", _P, _CT, "def state_from_stabilizers", PRIV),
    (r"GateData\.tableau", _F, _GF, "x_images", PRIV),
    # gate and target data
    (r"reference_detector_and_observable_signs", _F, _GF, "def reference_values", PRIV),
    (r"CircuitInstruction\.num_measurements", _F, _GF, "def num_measurements", PRIV),
    (r"GateData\.(inverse|generalized_inverse|hadamard_conjugated|is_noisy_gate|is_reset|is_symmetric_gate|"
     r"is_unitary|produces_measurements)$", _F, _GF, "class GateFacts", PRIV),
)


# The ultsim names that are missing, judged by reading like the rest of their rows.
ULTSIM = {
    _P: (".apply .apply_gate .from_paulis .to_arrays .to_paulis PauliRows conjugate conjugate_many "
         ".commutes_with .identity .letters .sign .single .support .to_label .weight PauliString pauli "
         "pauli_product commutation_index .evaluate .expression .parity_symbols .record .symbolic "
         "MeasurementRecord .detector .detectors expectation .expectation").split(),
}


# Stim's own object shapes, which have no meaning of their own in sdim: not wanted.
_SHAPES = (r"stim\.GateData\.(num_parens_arguments_range|takes_measurement_record_targets|takes_pauli_targets)$",
           r"stim\.GateTarget\.(is_combiner|is_inverted_result_target|is_measurement_record_target|is_qubit_target|"
           r"is_x_target|is_y_target|is_z_target|pauli_type)$",
           r"stim\.DemTarget\.(__init__|__repr__)$", r"stim\.DemInstruction\.type$",
           r"stim\.Compiled(Detector|Measurement)Sampler\.__repr__$", r"sample\.--skip_reference_sample$")
SHAPE_REASON = "Stim's own object shape. sdim writes targets as integers and text."


def not_wanted(ident: str) -> bool:
    return any(re.search(pattern, ident) for pattern in _SHAPES)


def held(ident: str):
    """(branch, visibility) of an entry, or None where no branch holds it."""
    for pattern, branch, _, _, visibility in RULES:
        if re.search(pattern, ident):
            return None if branch is None else (branch, visibility)
    return None


def main() -> None:
    for pattern, branch, path, symbol, _ in RULES:
        if branch is None:
            continue
        text = subprocess.run(["git", "show", f"origin/{branch}:{path}"], capture_output=True, text=True,
                              check=True, cwd=HERE).stdout
        assert symbol in text, f"{pattern}: {symbol} is not in origin/{branch}:{path}"
    rows = json.loads((HERE / "results.json").read_text())
    gone = [r for r in rows if r["status"] == "missing"]
    for pattern, *_ in RULES:
        assert any(re.search(pattern, r["id"]) for r in gone), f"{pattern}: matches no missing entry"
    for tool in ("stim", "xtim"):
        part = [r["id"] for r in gone if r["id"].startswith(tool)]
        found = collections.Counter(held(i) for i in part)
        print(tool, "missing", len(part), "held", len(part) - found[None], "nobody", found[None])
        for key, count in sorted((k, v) for k, v in found.items() if k):
            print("   ", *key, count)


if __name__ == "__main__":
    main()
