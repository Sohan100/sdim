"""xtim's output-state tools, fidelity, post-selected rates, carried states, examples and engine constants."""

from . import DIFF, MISSING, SAME, UNWANTED, entry
from .xtim_common import SD, XT
from .xtim_circuit import STUB

PROBES = []

OUT_TEST = "tests/test_magic_output.py::{}"


def add(name, status, ref="", code="", grid="none", **kw):
    PROBES.append(entry(f"xtim.{name}", status, ref=XT + ref if ref else "",
                        code=SD + code if code else "", grid=grid, **kw))


def made_by(name, maker):
    add(name, UNWANTED, ref=f"out = {name!r}\n",
        note=f"The constructor of a result object, which only {maker} calls; a user reads the object and never "
             "builds one.")


# ── DEM with a reject list ───────────────────────────────────────────────────
# An X error before a CCZ leaves a CZ on an unread magic qubit: detected (M 3) but not Pauli-correctable.
REJ = "R 0 3\\nRX 1 2\\nT 2\\nX_ERROR(0.125) 0\\nCX 0 3\\nCCZ 0 1 2\\nMX 1\\nDETECTOR rec[-1]\\nM 3\\nDETECTOR rec[-1]\\n"
RREF = STUB + (f"T = '{REJ}'\nc = xtim.Circuit(T + 'PAULI_EXPECTATION(0) X2\\n')\n"
               "r = c.detector_error_model_with_reject()\n")
RCODE = STUB + (f"c = from_stim('{REJ}', q)\nr = M.detector_error_model_with_reject(c, clifford_cutoff=0, "
                "flag_unmodelled=True)\n")
RTEST = "tests/test_magic_dem_lines.py::test_reject_list"
FLAGS = ("xtim flags the faults that change a requested expectation; sdim has no expectation columns here and flags, "
         "with flag_unmodelled=True, the faults that its DEM does not model (same list on this circuit).")

add("DemWithReject", DIFF, ref=RREF + "out = [type(r).__name__, r.reject_detectors]\n",
    code=RCODE + "out = [type(r).__name__, r.reject_detectors]\n", sdim="sdim.magic.DemWithReject",
    note="Same role; no dropped_expectation_columns, and r.dem is an sdim DetectorErrorModel. " + FLAGS, test=RTEST,
    grid="dem")
made_by("DemWithReject.__init__", "detector_error_model_with_reject")
add("DemWithReject.__eq__", SAME, ref=RREF + "s = c.detector_error_model_with_reject()\nout = [r == r, r == s, r == 3]\n",
    code=RCODE + "s = M.detector_error_model_with_reject(c, clifford_cutoff=0, flag_unmodelled=True)\n"
                 "out = [r == r, r == s, r == 3]\n",
    sdim="DemWithReject ==", test="none", grid="dem")
add("DemWithReject.__repr__", DIFF, ref=RREF + "out = repr(r)\n", code=RCODE + "out = repr(r)\n",
    sdim="repr(DemWithReject)", note="Other fields are printed.", test="none")
add("DemWithReject.clifford_dropped_mass", SAME,
    ref=STUB + f"r = xtim.Circuit('{REJ}').detector_error_model_with_reject(clifford_cutoff=1, "
               "include_expectations=False)\nout = round(r.clifford_dropped_mass, 9)\n",
    code=STUB + f"c = from_stim('{REJ}', q)\nr = M.detector_error_model_with_reject(c, clifford_cutoff=1)\n"
                "out = round(r.clifford_dropped_mass, 9)\n",
    sdim="DemWithReject.clifford_dropped_mass", test=RTEST, grid="dem")
add("DemWithReject.clifford_faults", SAME,
    ref=STUB + f"r = xtim.Circuit('{REJ}').detector_error_model_with_reject(include_expectations=False)\n"
               "out = r.clifford_faults\n",
    code=STUB + f"r = M.detector_error_model_with_reject(from_stim('{REJ}', q))\nout = r.clifford_faults\n",
    sdim="DemWithReject.clifford_faults", test=RTEST, grid="dem")
add("DemWithReject.dem", DIFF, ref=RREF + "out = [type(r.dem).__name__, str(r.dem).split()]\n",
    code=RCODE + "out = [type(r.dem).__name__, str(r.to_stim()) if q == 2 else str(r.dem)]\n",
    sdim="DemWithReject.dem, .to_stim()",
    note="r.dem is an sdim DetectorErrorModel; r.to_stim() gives the stim object at q = 2 (needs stim).",
    test=RTEST, grid="dem")
add("DemWithReject.dropped_expectation_columns", MISSING,
    ref=STUB + f"r = xtim.Circuit('{REJ}PAULI_EXPECTATION(0) X2\\n').detector_error_model_with_reject("
               "include_expectations=False)\nout = [i for i, _ in r.dropped_expectation_columns]\n",
    code=RCODE + "out = r.dropped_expectation_columns\n", use=1, work="S",
    note="No report of expectation columns left out; ExpectationModel.to_dem has no list of them on a reject result.")
add("DemWithReject.keep_mask", SAME,
    ref=RREF + "out = r.keep_mask(np.array([[0, 0], [1, 0], [0, 1], [1, 1]], bool)).tolist()\n",
    code=RCODE + "out = r.keep_mask(np.array([[0, 0], [1, 0], [0, 1], [1, 1]])).tolist()\n",
    sdim="DemWithReject.keep_mask", test=RTEST, grid="dem")
add("DemWithReject.postselect_faults", DIFF,
    ref=RREF + "out = [[f.detectors, f.probability] for f in r.postselect_faults]\n",
    code=RCODE + "out = [[f.detectors, f.probability] for f in r.postselect_faults]\n",
    sdim="DemWithReject.postselect_faults", note=FLAGS, test=RTEST, grid="dem")
add("DemWithReject.reject_detectors", DIFF, ref=RREF + "out = r.reject_detectors\n",
    code=RCODE + "out = r.reject_detectors\n", sdim="DemWithReject.reject_detectors", note=FLAGS, test=RTEST,
    grid="dem")

add("PostselectFault", SAME, ref=RREF + "f = r.postselect_faults[0]\nout = [type(f).__name__, f.detectors, f.probability]\n",
    code=RCODE + "f = r.postselect_faults[0]\nout = [type(f).__name__, f.detectors, f.probability]\n",
    sdim="sdim.magic.PostselectFault", test=RTEST)
NEW = "f = {m}.PostselectFault([0, 2], 0.25)\n"
add("PostselectFault.__init__", SAME, ref="f = xtim.PostselectFault([0, 2], 0.25)\nout = [f.detectors, f.probability]\n",
    code="f = M.PostselectFault([0, 2], 0.25)\nout = [f.detectors, f.probability]\n", sdim="PostselectFault(...)",
    test=RTEST, q="detector indices and a probability")
add("PostselectFault.__eq__", SAME,
    ref="F = xtim.PostselectFault\nout = [F([0], 0.25) == F([0], 0.25), F([0], 0.25) == F([1], 0.25)]\n",
    code="F = M.PostselectFault\nout = [F([0], 0.25) == F([0], 0.25), F([0], 0.25) == F([1], 0.25)]\n",
    sdim="PostselectFault ==", test=RTEST, q="detector indices and a probability")
add("PostselectFault.__repr__", SAME, ref="out = repr(xtim.PostselectFault([0], 0.25))\n",
    code="out = repr(M.PostselectFault([0], 0.25))\n", sdim="repr(PostselectFault)", test="none",
    q="detector indices and a probability")
for field, value in (("detectors", "[0, 2]"), ("probability", "0.25")):
    add(f"PostselectFault.{field}", SAME, ref=RREF + f"out = r.postselect_faults[0].{field}\n",
        code=RCODE + f"out = r.postselect_faults[0].{field}\n", sdim=f"PostselectFault.{field}", test=RTEST)

# ── post-selected logical error rate ─────────────────────────────────────────
LER = "M 0 1\\nDETECTOR rec[-1]\\nOBSERVABLE_INCLUDE(0) rec[-2]\\n"
LREF = f"r = xtim.postselected_logical_error_rate(xtim.Circuit('{LER}'), shots=100, seed=1)\n"
LCODE = f"r = M.postselected_logical_error_rate(from_stim('{LER}', q), shots=100, seed=1)\n"
LTEST = "tests/test_magic_tools.py::test_postselected_rate_matches_the_exact_value"
FIELDS = "out = [r.value, r.sem, r.upper_bound, r.acceptance, r.kept, r.shots, len(r.warnings)]\n"

add("postselected_logical_error_rate", DIFF, ref=LREF + FIELDS, code=LCODE + FIELDS,
    sdim="sdim.magic.postselected_logical_error_rate(circuit, ...)",
    note="Takes a Circuit only (no text). The result has errors but no .mode and no .p.", test=LTEST, grid="one_shot")
add("PostselectedLER", DIFF, ref=LREF + "out = [type(r).__name__, hasattr(r, 'mode'), hasattr(r, 'errors')]\n",
    code=LCODE + "out = [type(r).__name__, hasattr(r, 'mode'), hasattr(r, 'errors')]\n",
    sdim="sdim.magic.PostselectedLER", note="No mode and no p field; it has errors.", test=LTEST, grid="one_shot")
made_by("PostselectedLER.__init__", "postselected_logical_error_rate")
add("PostselectedLER.__eq__", SAME, ref=LREF + LREF.replace("r =", "s =") + "out = [r == r, r == s]\n",
    code=LCODE + LCODE.replace("r =", "s =") + "out = [r == r, r == s]\n", sdim="PostselectedLER ==", test="none")
add("PostselectedLER.__repr__", DIFF, ref=LREF + "out = repr(r)\n", code=LCODE + "out = repr(r)\n",
    sdim="repr(PostselectedLER)", note="Other layout; the warnings are printed as a list.", test="none")
for field in ("value", "sem", "upper_bound", "acceptance", "kept", "shots"):
    add(f"PostselectedLER.{field}", SAME, ref=LREF + f"out = r.{field}\n", code=LCODE + f"out = r.{field}\n",
        sdim=f"PostselectedLER.{field}", test=LTEST, grid="one_shot")
add("PostselectedLER.warnings", DIFF, ref=LREF + "out = r.warnings\n", code=LCODE + "out = r.warnings\n",
    sdim="PostselectedLER.warnings", note="Same two findings, in other words.",
    test="tests/test_magic_tools.py::test_rescaling_and_warnings", grid="one_shot")
add("PostselectedLER.mode", MISSING, ref=LREF + "out = r.mode\n", code=LCODE + "out = r.mode\n", use=1, work="S",
    note="No .mode field (xtim says whether the rate is over observables or expectations).")
add("PostselectedLER.p", MISSING, ref=LREF + "out = r.p\n", code=LCODE + "out = r.p\n", use=1, work="S",
    note="The result does not keep the p it was run at.")

# ── output states ────────────────────────────────────────────────────────────
STATE_TEXT = "RX 0\\nT 0\\nH 1\\nCX 1 2\\nX 2"
OREF = f"s = xtim.output_state('{STATE_TEXT}\\nOUTPUT_QUBITS o 0 1 2', [0, 1, 2])\n"
OCODE = (f"c = from_stim('{STATE_TEXT}', q)\nc.add_gate('OUTPUT_QUBITS', name='o', qudits=[0, 1, 2])\n"
         "s = M.output_state(c, [0, 1, 2])\n")
# xtim writes a sign as +-1; sdim writes the exponent v of omega^v.
XSIGN = "def plain(v):\n    return [[p, int(x)] for p, x in v]\n"
SSIGN = "def plain(v):\n    return [[p, 1 - 2 * x if q == 2 else x] for p, x in v]\n"
OTEST = OUT_TEST.format("test_helpers_match_the_statevector")
SIGNS = "sdim gives each sign as an exponent v of omega^v (0 or 1 at q = 2) where xtim gives +1 or -1."

add("output_state", DIFF, ref=OREF + "out = [s.pauli_stabilizers, s.rotations]\n",
    code=OCODE + "out = [s.pauli_stabilizers, s.rotations]\n", sdim="sdim.magic.output_state(circuit, qudits)",
    note=SIGNS + " The field qubits is called qudits.", test=OTEST)
add("OutputState", DIFF, ref=OREF + "out = [type(s).__name__, s.pauli_stabilizers]\n",
    code=OCODE + "out = [type(s).__name__, s.pauli_stabilizers]\n", sdim="sdim.magic.OutputState",
    note=SIGNS + " The field qubits is called qudits.", test=OTEST)
made_by("OutputState.__init__", "output_state")
add("OutputState.__eq__", SAME, ref=OREF + "out = [s == s, s == 3]\n", code=OCODE + "out = [s == s, s == 3]\n",
    sdim="OutputState ==", test=OTEST)
add("OutputState.__repr__", DIFF, ref=OREF + "out = repr(s)\n", code=OCODE + "out = repr(s)\n",
    sdim="repr(OutputState)", note="qudits for qubits, exponents for signs.", test="none")
add("OutputState.qubits", SAME, ref=OREF + "out = list(s.qubits)\n", code=OCODE + "out = list(s.qudits)\n",
    sdim="OutputState.qudits", test=OTEST)
add("OutputState.rotations", SAME, ref=OREF + "out = [[p, int(k)] for p, k in s.rotations]\n",
    code=OCODE + "out = [[p, int(k)] for p, k in s.rotations]\n", sdim="OutputState.rotations", test=OTEST)
for field in ("pauli_stabilizers", "clifford_paulis"):
    add(f"OutputState.{field}", SAME, ref=OREF + XSIGN + f"out = plain(s.{field})\n",
        code=OCODE + SSIGN + f"out = plain(s.{field})\n", sdim=f"OutputState.{field} (signs as exponents)",
        test=OTEST)

add("output_candidates", SAME,
    ref="out = xtim.output_candidates('R 0 1 2\\nH 1\\nCX 1 2\\nM 0\\nOUTPUT_QUBITS o 1')\n",
    code="c = from_stim('R 0 1 2\\nH 1\\nCX 1 2\\nM 0', q)\nout = M.output_candidates(c)\n",
    sdim="sdim.magic.output_candidates", test=OUT_TEST.format("test_helpers_match_the_statevector"))

FB = "H 0\\nM 0\\nCX rec[-1] 3"
DREF = f"T = '{FB}\\nOUTPUT_QUBITS o 3 4 5'\n"
DCODE = (f"c = from_stim('{FB}\\nR 4 5', q)\nc.add_gate('OUTPUT_QUBITS', name='o', qudits=[3, 4, 5])\n")
add("output_is_deterministic", DIFF,
    ref=DREF + "out = [xtim.output_is_deterministic(T, [3, 4, 5]), "
               "xtim.output_is_deterministic(T, [3, 4, 5], explain=True)[1][:30]]\n",
    code=DCODE + "out = [M.output_is_deterministic(c, [3, 4, 5]), "
                 "M.output_is_deterministic(c, [3, 4, 5], explain=True)[1][:30]]\n",
    sdim="sdim.magic.output_is_deterministic(circuit, qudits, explain=)",
    note="The same verdict and refusal code; the explanation is worded differently and a Circuit is taken, not "
         "text.", test=OUT_TEST.format("test_helpers_match_the_statevector"))

add("extract_frame", DIFF, ref="out = xtim.extract_frame(xtim.Circuit('H 0\\nCX 0 1\\nM 0'), 'Z1')\n",
    code="out = M.extract_frame(from_stim('H 0\\nCX 0 1\\nM 0', q), 'Z1')\n", sdim="sdim.magic.extract_frame",
    note="sdim returns pairs (k, coefficient) where xtim returns the k of rec[-k]; on magic directions xtim gives "
         "an empty frame and sdim refuses (RF_NO_FRAME).",
    test=OUT_TEST.format("test_extract_frame_matches_the_statevector"))

# ── fidelity ─────────────────────────────────────────────────────────────────
XFID = ("def fid(noise):\n    s = xtim.compile_twirl_sampler('RX 0\\nT 0\\n' + noise + 'OUTPUT_QUBITS o 0')\n"
        "    F = xtim.RecordFidelity(s)\n    b = s.sample_barrier(3, seed=1)\n    return F, b\n")
SFID = ("def fid(noise):\n    c = from_stim('RX 0\\nT 0\\n' + noise, q)\n    c.add_gate('OUTPUT_QUBITS', name='o', "
        "qudits=[0])\n    f = M.compile_fidelity(c)\n    return M.RecordFidelity(f), f.sample(3, seed=1)\n")
BOTH = ("out = []\nfor noise in ('', 'Z_ERROR(1) 0\\n' if q == 2 else 'Z_ERROR(0.5) 0\\n'):\n"
        "    F, b = fid(noise)\n    out.append([round(float(v), 9) for v in F.evaluate(b)])\n")
XBOTH = BOTH.replace("'Z_ERROR(1) 0\\n' if q == 2 else 'Z_ERROR(0.5) 0\\n'", "'Z_ERROR(1) 0\\n'")
FTEST = OUT_TEST.format("test_record_fidelity_matches_the_statevector_given_every_record")

add("RecordFidelity", DIFF, ref=XFID + XBOTH, code=SFID + BOTH, sdim="sdim.magic.RecordFidelity",
    note="Same values. sdim wraps compile_fidelity(circuit) and its shots, not a twirl sampler and a barrier "
         "buffer, and has no clear, content_structures or stats.", test=FTEST, grid="one_shot")
add("RecordFidelity.__init__", DIFF,
    ref=XFID + "s = xtim.compile_twirl_sampler('RX 0\\nT 0\\nOUTPUT_QUBITS o 0')\n"
               "out = type(xtim.RecordFidelity(s, max_bytes=0, cache_budget=None)).__name__\n",
    code="c = from_stim('RX 0\\nT 0', q)\nc.add_gate('OUTPUT_QUBITS', name='o', qudits=[0])\n"
         "f = M.compile_fidelity(c)\ntry:\n    M.RecordFidelity(f, max_bytes=0, cache_budget=None)\n    out = 'taken'\n"
         "except TypeError:\n    out = type(M.RecordFidelity(f)).__name__ + ' without these arguments'\n",
    sdim="RecordFidelity(compile_fidelity(circuit))", note="No max_bytes or cache_budget argument.", test=FTEST)
add("RecordFidelity.evaluate", SAME, ref=XFID + XBOTH + "F, b = fid('')\nout.append(float(F.evaluate(b, 0)))\n",
    code=SFID + BOTH + "F, b = fid('')\nout.append(float(F.evaluate(b, 0)))\n",
    sdim="RecordFidelity.evaluate(shots, shot_index, correction=, keep_memo=, threads=)", test=FTEST,
    grid="one_shot")
EVAL = "F, b = fid('')\nF.evaluate(b)\n"
add("RecordFidelity.clear", MISSING, ref=XFID + EVAL + "out = F.clear()\n", code=SFID + EVAL + "out = F.clear()\n",
    use=1, work="S", note="No method that drops the memo.")
add("RecordFidelity.content_structures", MISSING, ref=XFID + EVAL + "out = len(F.content_structures())\n",
    code=SFID + EVAL + "out = F.content_structures()\n", use=1, work="M",
    note="No listing of the structures that the evaluator built.")
add("RecordFidelity.stats", MISSING, ref=XFID + EVAL + "out = sorted(F.stats())\n",
    code=SFID + EVAL + "out = F.stats()\n", use=1, work="S", note="No counters on the evaluator.")

XCORR = ("T = 'RX 0\\nT 0\\nR 1\\nM 1\\nOBSERVABLE_INCLUDE(0) rec[-1]'\n"
         "s = xtim.compile_twirl_sampler(T + '\\nOUTPUT_QUBITS o 0')\n"
         "out = xtim.correction_from_observables(s, np.array([[1], [0]], np.uint8), "
         "np.array([[[1], [1]]], np.uint8)).tolist()\n")
SCORR = ("c = from_stim('RX 0\\nT 0\\nR 1\\nM 1\\nOBSERVABLE_INCLUDE(0) rec[-1]', q)\n"
         "c.add_gate('OUTPUT_QUBITS', name='o', qudits=[0])\nf = M.compile_fidelity(c)\n"
         "out = M.correction_from_observables(f, np.array([[1], [0]]), np.array([[[1], [1]]])).tolist()\n")
add("correction_from_observables", SAME, ref=XCORR, code=SCORR,
    sdim="sdim.magic.correction_from_observables(compile_fidelity(c), predictions, duals)",
    test="tests/test_magic_output.py::test_correction_from_observables_and_the_xtim_names", grid="decode")

# ── scoring and noise scaling ────────────────────────────────────────────────
add("score_plain", DIFF,
    ref="obs = np.array([[2], [0], [1]], np.uint8)\n"
        "out = [xtim.score_plain(obs, np.zeros((3, 2), bool)).tolist(), "
        "xtim.score_plain(obs, np.zeros((3, 1), np.uint8), bit_packed=True).tolist()]\n",
    code="obs = np.array([[0, 1], [0, 0], [1, 0]])\nout = [M.score_plain(obs, np.zeros((3, 2), np.int64)).tolist()]\n"
         "try:\n    M.score_plain(obs, np.zeros((3, 2)), bit_packed=True)\nexcept TypeError:\n"
         "    out.append('no bit_packed')\n",
    sdim="sdim.magic.score_plain(observables, flips)",
    note="Same scores, but sdim takes one value per observable and has no bit-packed input (no bit_packed=).",
    test="tests/test_magic_decoder_loop.py::test_frame_rule_is_the_exact_corrector", grid="decode",
    q="the observables given are bits; values mod q need no circuit")
NT = "X_ERROR(0.001) 0\\nDEPOLARIZE2(0.002) 0 1\\nM(0.001) 0"
add("scale_noise", DIFF, ref=f"out = xtim.scale_noise('{NT}', 0.01).split()\n",
    code=f"d = M.scale_noise(from_stim('{NT}', q), 0.01)\nif q == 2:\n    out = to_stim(d).split()\n"
         "try:\n    M.scale_noise('X_ERROR(0.001) 0', 0.01)\nexcept Exception as e:\n    text_refused = type(e).__name__\n",
    sdim="sdim.magic.scale_noise(circuit, p, p0)",
    note="Takes and returns an sdim Circuit, not circuit text (a noisy measurement read from text becomes an "
         "ancilla, so the written text differs).",
    test="tests/test_magic_tools.py::test_rescaling_and_warnings", grid="build")

# ── carried states ───────────────────────────────────────────────────────────
PROD = "RX 0\\nT 0"
add("bare_state_of", DIFF,
    ref=f"b = xtim.bare_state_of('{PROD}\\nOUTPUT_QUBITS o 0')\nout = [type(b).__name__, b.n, b.k]\n",
    code=f"b = M.bare_state_of(from_stim('{PROD}', q))\nout = [type(b).__name__, b.num_ports]\n",
    sdim="sdim.magic.bare_state_of(producer, output_qudits)",
    note="sdim returns a CarriedState (the producer circuit and its output qudits), not a state object with "
         "amplitudes, overlap, measure_pauli or expectation methods.",
    test="tests/test_magic_branches.py::test_carried_state_law_matches_the_statevector")
add("input_state_of", DIFF,
    ref="b = xtim.input_state_of('R 0\\nOUTPUT_QUBITS o 0')\nout = [type(b).__name__, list(b.carried_wires)]\n",
    code="b = M.input_state_of(from_stim('R 0', q), [0])\nout = [type(b).__name__, list(b.output_qudits)]\n",
    sdim="sdim.magic.input_state_of(producer, output_qudits)",
    note="Takes a Circuit and the output qudits (no OUTPUT_QUBITS text) and returns a CarriedState.",
    test="tests/test_magic_branches.py::test_carried_state_law_matches_the_statevector")
FRAMES = "np.array([[0, 0], [1, 0], [0, 1], [1, 1]], np.uint8)"
add("compile_twirl_sampler_from_ideal_state", DIFF,
    ref="st = xtim.input_state_of('R 0\\nOUTPUT_QUBITS o 0')\n"
        "s = xtim.compile_twirl_sampler_from_ideal_state('INPUT_QUBITS a 0\\nM 0\\nDETECTOR rec[-1]', ideal_state=st)\n"
        f"out = s.sample(4, seed=1, input_pauli={FRAMES})[0].ravel().tolist()\n",
    code="from sdim import Circuit\nst = M.input_state_of(Circuit(1, q), [0])\nc = Circuit(1, q)\nc.add_gate('M', 0)\n"
         "c.add_gate('DETECTOR', expr='rec[-1]')\ns = M.compile_sampler_from_carried_state(c, st, [0], seed=1)\n"
         f"out = np.asarray(s.sample(4, input_frame={FRAMES})[0]).ravel().tolist()\n",
    sdim="sdim.magic.compile_sampler_from_carried_state(consumer, state, input_qudits, decisions, seed)",
    note="Same rows. No INPUT_QUBITS text: input_qudits is an argument; no selfcheck, p_factor or "
         "plan_payload_budget.", test="tests/test_magic_branches.py::test_carried_state_law_matches_the_statevector",
    grid="frame_setup")

# ── examples ─────────────────────────────────────────────────────────────────
OWN = "sdim ships its own example circuits under other names, built for a dimension argument, not xtim's."
add("list_examples", DIFF, ref="out = xtim.list_examples()\n",
    code="from sdim.examples import list_examples\nout = list_examples()\n", sdim="sdim.examples.list_examples",
    note=OWN, test="tests/test_examples.py::test_names_and_paths", q="it lists names")
add("load_example", DIFF, ref="c = xtim.load_example('cultivation_d3_rate')\nout = [type(c).__name__, c.num_detectors > 0]\n",
    code="from sdim.examples import load_example, list_examples\nc = load_example('magic_state_verification', dimension=q)\n"
         "out = [type(c).__name__, any(op.name == 'DETECTOR' for op in c.operations)]\n",
    sdim="sdim.examples.load_example(name, dimension=)", note=OWN, test="tests/test_examples.py::test_names_and_paths",
    grid="build")
add("example_path", DIFF, ref="p = xtim.example_path('cultivation_d3_rate')\nout = str(p).rsplit('.', 1)[1]\n",
    code="from sdim.examples import example_path\nout = str(example_path('magic_state_verification')).rsplit('.', 1)[1]\n",
    sdim="sdim.examples.example_path", note=OWN, test="tests/test_examples.py::test_names_and_paths",
    q="a path of a shipped file")

# ── engine ───────────────────────────────────────────────────────────────────
add("ENGINE_VERSION", DIFF, ref="out = xtim.ENGINE_VERSION\n", code="import sdim\nout = sdim.__version__\n",
    sdim="sdim.__version__", note="A package version; sdim names no engine or stream version.", test="none",
    q="a version string")
add("NOISELESS_PREFIX_CONTRACT", UNWANTED, ref="out = xtim.NOISELESS_PREFIX_CONTRACT\n",
    note="A version number of an internal engine contract that xtim's own modules check.")
add("live_state_bytes", MISSING, ref="out = xtim.live_state_bytes()\n", absent=("sdim.live_state_bytes",
    "sdim.magic.live_state_bytes"), use=1, work="M",
    note="sdim has no process-wide count of state memory (it stores no branch amplitudes).")
add("state_budget_bytes", MISSING, ref="out = xtim.state_budget_bytes()\n", absent=("sdim.state_budget_bytes",
    "sdim.magic.state_budget_bytes"), use=1, work="M",
    note="sdim has no process-wide memory budget (only line budgets of DEM export).")
