"""`xtim.Circuit`: its operators, methods and properties."""

from . import DIFF, MISSING, SAME, entry
from .xtim_common import LAW, SD, XT

PROBES = []

# A noisy circuit with a detector and an observable that reads relative records.
BASE = "X_ERROR(0.125) 0\nM 0\nDETECTOR rec[-1]\nOBSERVABLE_INCLUDE(0) rec[-1]\nR 0\n"
HEAD = f"BASE = {BASE!r}\n"
PREP = HEAD + LAW
# The law of a circuit's DEM: at q = 2 equal bit for bit, at odd q only required to build.
SD_DEM = SD + r'''
def dem(c):
    if q == 2:
        return law(M.detector_error_model_text(c))
    from sdim.dem import DetectorErrorModel
    return str(DetectorErrorModel.from_circuit(c))
'''
XT_DEM = XT + "def dem(c):\n    return law(c.detector_error_model_text())\n"

IO = "tests/test_stim_io.py::{}"
COORD_TEST = IO.format("test_coordinates_output_qubits_decisions_and_repeat")
BUILD_TEST = "tests/test_circuit.py::test_circuit_creation"


def add(name, status, ref, code, **kw):
    kw.setdefault("grid", "build")
    PROBES.append(entry(f"xtim.Circuit{name}", status, ref=XT_DEM + PREP + ref, code=SD_DEM + PREP + code, **kw))


add("", DIFF, "c = xtim.Circuit(BASE)\nout = [dem(c), str(type(c).__name__)]\n",
    "c = from_stim(BASE, q)\nout = [dem(c), type(c).__name__]\n",
    sdim="sdim.Circuit; sdim.stim_io.from_stim(text) for Stim text",
    note="The same law from the same text. sdim.Circuit takes (num_qudits, dimension) and is filled with add_gate; "
         "text is read by from_stim, which returns a flat list with no REPEAT blocks.", test=COORD_TEST)
add(".__init__", DIFF, "out = [dem(xtim.Circuit(BASE)), len(xtim.Circuit().text)]\n",
    "from sdim import Circuit\nout = [dem(from_stim(BASE, q)), len(to_stim(from_stim('', q))) if q == 2 else 0]\n"
    "Circuit(1, q)\n",
    sdim="from_stim(text, dimension); Circuit(num_qudits, dimension)",
    note="xtim.Circuit(text) and the empty xtim.Circuit() are from_stim(text) and from_stim(''). sdim.Circuit itself "
         "takes no text.", test=COORD_TEST)

ADD_NOTE = ("A circuit read by from_stim stores its DETECTOR and observable records as absolute indices, so after "
            "{} the added detectors and observables still read the first copy's records: the result is silently a "
            "different circuit from xtim's (rec[-k] stays relative there). Circuits built with "
            "add_gate(expr='rec[-1]') keep relative records.")
add(".__add__", DIFF, "c = xtim.Circuit(BASE)\nout = [dem(c + c), dem(c + 'M 0')]\n",
    "c = from_stim(BASE, q)\nout = [dem(c + c)]\ntry:\n    c + 'M 0'\n    out.append('added')\n"
    "except AttributeError as error:\n    out.append(str(error))\n",
    sdim="Circuit + Circuit", test="tests/test_stim_io.py::test_coordinates_output_qubits_decisions_and_repeat",
    note=ADD_NOTE.format("c1 + c2") + " sdim also takes no str on the right.")
add(".__iadd__", DIFF, "c = xtim.Circuit(BASE)\nc += xtim.Circuit(BASE)\nc += 'M 0'\nout = [dem(c), c.num_measurements]\n",
    "c = from_stim(BASE, q)\nc += from_stim(BASE, q)\nc += from_stim('M 0', q)\n"
    "out = [dem(c), sum(op.name == 'M' for op in c.operations)]\n",
    sdim="Circuit += Circuit", test="none",
    note=ADD_NOTE.format("c1 += c2") + " sdim also takes no str.")
add(".__radd__", MISSING, "c = xtim.Circuit(BASE)\nout = dem('M 0\\n' + c)\n",
    "c = from_stim(BASE, q)\nout = dem('M 0\\n' + c)\n", use=1, work="S",
    note="sdim cannot add Stim text on the left of a circuit (TypeError); write from_stim(text) + c.")
for op, body in ((".__mul__", "d = c * 3\n"), (".__rmul__", "d = 3 * c\n"), (".__imul__", "d = c\nd *= 3\n")):
    add(op, DIFF, "c = xtim.Circuit(BASE)\n" + body + "out = dem(d)\n",
        "c = from_stim(BASE, q)\n" + body + "out = dem(d)\n",
        sdim={".__mul__": "Circuit * n", ".__rmul__": "n * Circuit", ".__imul__": "Circuit *= n"}[op],
        note=ADD_NOTE.format("repetition") + " The copies are unrolled, not a REPEAT block.")
add(".__eq__", SAME,
    "a, b = xtim.Circuit(BASE), xtim.Circuit(BASE)\nc = xtim.Circuit(BASE.replace('0.125', '0.25'))\n"
    "out = [a == b, a == c, a != c, a == 3]\n",
    "a, b = from_stim(BASE, q), from_stim(BASE, q)\nc = from_stim(BASE.replace('0.125', '0.25'), q)\n"
    "out = [a == b, a == c, a != c, a == 3]\n", sdim="Circuit == Circuit",
    test="none")
add(".__len__", DIFF, "c = xtim.Circuit('REPEAT 3 {\\nH 0\\nH 0\\n}\\nH 0 1')\nout = len(c)\n",
    "c = from_stim('REPEAT 3 {\\nH 0\\nH 0\\n}\\nH 0\\nH 1', q)\nout = len(c.operations)\n",
    sdim="len(circuit.operations)",
    note="sdim.Circuit has no __len__. len(operations) counts flat one-target instructions; xtim counts top-level "
         "instructions and REPEAT blocks.")
add(".__repr__", DIFF, "out = repr(xtim.Circuit(BASE))\n", "out = repr(from_stim(BASE, q))[:60]\n",
    sdim="repr(circuit)",
    note="xtim gives the counts of qubits, records, detectors and observables; sdim gives the dataclass dump of "
         "every gate.", grid="none")
add(".__str__", DIFF, "out = str(xtim.Circuit('H 0\\nCX 0 1'))\n", "out = str(from_stim('H 0\\nCX 0 1', q))\n",
    sdim="str(circuit); to_stim(circuit) for Stim text",
    note="str(circuit) of sdim is a listing of gate numbers, not circuit text; to_stim gives the text (q = 2).",
    test=IO.format("test_xtim_gates_and_feedback_round_trip"), grid="none")

TEXT = "H 0\\nCX 0 1\\nX_ERROR(0.125) 0\\nM 0 1\\nDETECTOR rec[-1] rec[-2]\\n"
add(".text", DIFF, f"c = xtim.Circuit('{TEXT}')\nout = [c.text.split(), dem(xtim.Circuit(c.text))]\n",
    f"c = from_stim('{TEXT}', q)\nif q == 2:\n    out = [to_stim(c).split(), dem(from_stim(to_stim(c), q))]\n",
    sdim="sdim.stim_io.to_stim(circuit)",
    note="to_stim writes one instruction per gate in its own form, not the source text, and only at q = 2 (at odd q "
         "use sdim.write_circuit).", test=IO.format("test_written_text_has_the_same_law"), grid="read")
add(".to_file", DIFF,
    f"c = xtim.Circuit('{TEXT}')\nc.to_file('c.stim')\nout = dem(xtim.Circuit.from_file('c.stim'))\n",
    f"from pathlib import Path\nfrom sdim.stim_io import read_stim\nfrom sdim import read_circuit, write_circuit\n"
    f"c = from_stim('{TEXT}', q)\nif q == 2:\n    Path('c.stim').write_text(to_stim(c))\n"
    "    out = dem(read_stim('c.stim'))\nwrite_circuit(c, 'c.chp', directory='.')\nread_circuit('c.chp')\n",
    sdim="Path.write_text(to_stim(c)); sdim.write_circuit",
    note="No method writes Stim text to a path or file object: write to_stim(c) yourself, or write_circuit for "
         "sdim's .chp format (the form for odd q).", test=IO.format("test_written_text_has_the_same_law"),
    grid="read")
ONE = "X_ERROR(0.125) 0\\nM 0\\nDETECTOR rec[-1]\\n"
add(".from_file", SAME,
    f"open('c.stim', 'w').write('{ONE}')\nout = dem(xtim.Circuit.from_file('c.stim'))\n",
    f"from sdim.stim_io import read_stim\nopen('c.stim', 'w').write('{ONE}')\nout = dem(read_stim('c.stim', q))\n",
    sdim="sdim.stim_io.read_stim(path, dimension)", test=COORD_TEST, grid="read")
add(".copy", SAME,
    "a = xtim.Circuit(BASE)\nb = a.copy()\nb.append('X', [0])\nout = [a == xtim.Circuit(BASE), a == b, dem(a)]\n",
    "a = from_stim(BASE, q)\nb = a.copy()\nb.add_gate('X', 0)\nout = [a == from_stim(BASE, q), a == b, dem(a)]\n",
    sdim="Circuit.copy", test="tests/test_magic_tools.py::test_copy_is_independent")
add(".append", DIFF,
    "c = xtim.Circuit()\nc.append('H', [0])\nc.append('CX', [0, 1])\nc.append('X_ERROR', [0], 0.125)\n"
    "c.append('M', [0, 1])\nc.append('DETECTOR', ['rec[-1]', 'rec[-2]'])\nout = dem(c)\n",
    "from sdim import Circuit\nc = Circuit(2, q)\nc.add_gate('H', 0)\nc.add_gate('CNOT', 0, 1)\n"
    "c.add_gate('N1', 0, prob=0.125, noise_channel='f')\nc.add_gate('M', [0, 1])\n"
    "c.add_gate('DETECTOR', expr='rec[-1] - rec[-2]' if q != 2 else 'rec[-1] + rec[-2]')\nout = dem(c)\n",
    sdim="Circuit.add_gate(name, control, target, **params)",
    note="The same circuit, with sdim's signature: the number of qudits is fixed when the circuit is made, targets "
         "are control and target arguments instead of one list, noise is N1/N2 with keywords (there is no "
         "X_ERROR name and no positional arg), and a DETECTOR takes expr= instead of rec targets.",
    test="tests/test_circuit_bulk.py::test_add_gates_equals_add_gate")
add(".without_noise", SAME,
    "c = xtim.Circuit(BASE + 'DEPOLARIZE2(0.1) 0 1\\nE(0.1) X0 Z1\\n')\nd = c.without_noise()\n"
    "out = [dem(d), dem(c) != dem(d)]\n",
    "c = from_stim(BASE + 'DEPOLARIZE2(0.1) 0 1\\n' + ('E(0.1) X0 Z1\\n' if q == 2 else ''), q)\n"
    "d = c.without_noise()\nout = [dem(d), dem(c) != dem(d)]\n",
    sdim="Circuit.without_noise", test="tests/test_magic_tools.py::test_without_noise")

# Counts.
COUNTS = ("REPEAT 3 {\\nM 0 1 2\\nDETECTOR rec[-1]\\nDETECTOR rec[-2]\\n}\\nOBSERVABLE_INCLUDE(2) rec[-1]\\n")
for name, key in ((".num_measurements", "num_measurements"), (".num_detectors", "num_detectors"),
                  (".num_observables", "num_observables")):
    add(name, SAME, f"out = xtim.Circuit('{COUNTS}').{key}\n",
        f"c, info = from_stim('{COUNTS}', q, return_info=True)\nout = info.{key}\n",
        sdim=f"StimInfo.{key} (from_stim(..., return_info=True))", test=COORD_TEST, grid="read")
add(".num_qubits", DIFF, "out = xtim.Circuit('H 4\\nM(0.1) 2').num_qubits\n",
    "out = from_stim('H 4\\nM(0.1) 2' if q == 2 else 'H 4\\nM 2', q).num_qudits\n",
    sdim="Circuit.num_qudits",
    note="num_qudits of a circuit read from text counts the ancilla that from_stim adds for MPP, MXX/MYY/MZZ, MPAD "
         "and noisy measurements: one more than xtim's num_qubits here.", test=COORD_TEST, grid="read")
EXP = "PAULI_EXPECTATION(3) Z0"
add(".num_expectations", DIFF,
    "c = xtim.Circuit('H 0\\nPAULI_EXPECTATION(0) Z0\\nPAULI_EXPECTATION(3) X0')\nout = c.num_expectations\n",
    "c = from_stim('H 0', q)\nout = M.expectation_model(c, ['Z0', 'X0']).num_expectations\n",
    sdim="ExpectationModel.num_expectations",
    note="sdim circuits read from text hold no expectations: the declarations are a list given to "
         "expectation_model, and xtim's indices are their positions (xtim counts declared index 3 as 2 columns).",
    test="tests/test_magic_expectations.py::test_dem_columns")
add(".expectation_columns", MISSING,
    "c = xtim.Circuit('H 0\\nM 0\\nOBSERVABLE_INCLUDE(0) rec[-1]\\nPAULI_EXPECTATION(1) Z0\\n"
    "PAULI_EXPECTATION(4) X0')\nout = c.expectation_columns\nassert out == [1, 2], out\n",
    "from sdim import Circuit\nc = Circuit(1, q)\nm = M.expectation_model(c, ['Z0', 'X0'])\nout = m.expectation_columns\n",
    use=1, work="S",
    note="No attribute. The columns are those after the observables, in declaration order: compute "
         "range(O, O + ExpectationModel.num_expectations).")
add(".get_detector_coordinates", DIFF,
    "c = xtim.Circuit('SHIFT_COORDS(0, 10)\\nM 0\\nDETECTOR(1, 2) rec[-1]\\nDETECTOR rec[-1]')\n"
    "out = [c.get_detector_coordinates(), c.get_detector_coordinates([0])]\n",
    "c, info = from_stim('SHIFT_COORDS(0, 10)\\nM 0\\nDETECTOR(1, 2) rec[-1]\\nDETECTOR rec[-1]', q, "
    "return_info=True)\nout = [info.detector_coords, {0: info.detector_coords[0]}]\n",
    sdim="StimInfo.detector_coords",
    note="A stored attribute from from_stim(..., return_info=True), not a method: no only= argument.",
    test=COORD_TEST, grid="read")
add(".get_final_qubit_coordinates", SAME,
    "c = xtim.Circuit('QUBIT_COORDS(1, 2) 0\\nSHIFT_COORDS(5)\\nQUBIT_COORDS(3) 1\\nM 0')\n"
    "out = c.get_final_qubit_coordinates()\n",
    "c, info = from_stim('QUBIT_COORDS(1, 2) 0\\nSHIFT_COORDS(5)\\nQUBIT_COORDS(3) 1\\nM 0', q, return_info=True)\n"
    "out = info.qubit_coords\n",
    sdim="StimInfo.qubit_coords", test=COORD_TEST, grid="read")

# Sampling and models.
CERTAIN = "X_ERROR(1) 0\\nM 0 1\\nDETECTOR rec[-2]\\nDETECTOR rec[-1]\\nOBSERVABLE_INCLUDE(0) rec[-2]\\n"
add(".compile_detector_sampler", SAME,
    f"s = xtim.Circuit('{CERTAIN}').compile_detector_sampler(seed=3)\n"
    "det, obs = s.sample(4, separate_observables=True)\n"
    "out = [det.astype(int).tolist(), obs.astype(int).tolist(), s.seed]\n",
    f"c = from_stim('{CERTAIN}' if q == 2 else '{CERTAIN}'.replace('(1)', '(0.5)'), q)\n"
    "s = M.compile_sampler(c, seed=3)\ndet, obs = s.sample(4)\n"
    "out = [det.tolist(), obs.tolist(), s.seed]\n",
    sdim="sdim.magic.compile_sampler(circuit, seed)",
    test="tests/test_magic_sampler.py::test_t_free_circuits_give_the_rows_of_sdim_dem", grid="frame_setup")

STUB = 'import stim\n'
DEM_TEXT = "RX 0 1\\nX_ERROR(0.125) 0\\nZ_ERROR(0.0625) 1\\nMX 0 1\\nDETECTOR rec[-2]\\nDETECTOR rec[-1]\\n"
MISSING_ARGS = ("sdim lacks include_expectations and drop_gauge_observables (expectations are a separate model, "
                "ExpectationModel.to_dem), decompose_errors and ignore_decomposition_failures (no graphlike "
                "decomposition), and approximate_disjoint_errors takes a bool, not a threshold.")
add(".detector_error_model", DIFF,
    STUB + f"d = xtim.Circuit('{DEM_TEXT}').detector_error_model()\nout = [type(d).__name__, law(d)]\n",
    STUB + f"c = from_stim('{DEM_TEXT}', q)\nif q == 2:\n    d = M.detector_error_model(c)\n"
    "    out = [type(d).__name__, law(d)]\nelse:\n    M.detector_error_model_text(c)\n",
    sdim="sdim.magic.detector_error_model(circuit)",
    note="Returns a stim.DetectorErrorModel only where stim is installed and q = 2 (text otherwise). "
         + MISSING_ARGS + " It also lacks format= and require_canonical= (use the _text function).",
    test="tests/test_magic_dem_lines.py::test_stim_text_of_clifford_circuits_is_stims_dem", grid="dem")
TEXT_REF = (f"c = xtim.Circuit('{DEM_TEXT}')\nout = [law(c.detector_error_model_text()), "
            "c.detector_error_model_text(format='xdem').split()[:2]]\n"
            "try:\n    c.detector_error_model_text(decompose_errors=True)\n    out.append('decomposed')\n"
            "except Exception as e:\n    out.append(type(e).__name__)\n")
add(".detector_error_model_text", DIFF, TEXT_REF,
    f"c = from_stim('{DEM_TEXT}', q)\nif q == 2:\n    out = [law(M.detector_error_model_text(c)), "
    "M.detector_error_model_text(c, format='xdem').split()[:2]]\n"
    "    try:\n        M.detector_error_model_text(c, decompose_errors=True)\n"
    "    except TypeError:\n        out.append('no such argument')\n"
    "else:\n    M.detector_error_model_text(c)\n",
    sdim="sdim.magic.detector_error_model_text(circuit, ...)",
    note="Equal text law at q = 2; sdim's DEM syntax at odd q. " + MISSING_ARGS,
    test="tests/test_magic_dem_lines.py::test_circuit_text_is_xtims_at_q2", grid="dem")

# A T gate before an X error that a later detector reads: a Clifford residue on the flagged records.
REJECT = ("R 0\\nRX 1 2\\nX_ERROR(0.125) 0\\nCCZ 0 1 2\\nMX 1 2\\nDETECTOR rec[-2]\\nDETECTOR rec[-1]\\n")
add(".detector_error_model_with_reject", DIFF,
    STUB + f"r = xtim.Circuit('{REJECT}').detector_error_model_with_reject(clifford_cutoff=1)\n"
    "out = [law(r.dem), r.clifford_faults, round(r.clifford_dropped_mass, 9), r.reject_detectors, "
    "len(r.postselect_faults)]\n",
    STUB + f"c = from_stim('{REJECT}', q)\nr = M.detector_error_model_with_reject(c, clifford_cutoff=1)\n"
    "if q == 2:\n    out = [law(r.to_stim()), r.clifford_faults, round(r.clifford_dropped_mass, 9), r.reject_detectors, "
    "len(r.postselect_faults)]\n",
    sdim="sdim.magic.detector_error_model_with_reject(circuit)",
    note="The same fields; r.dem is an sdim DetectorErrorModel (xtim gives a stim one; r.to_stim() converts at q = 2), and the flags follow xtim's "
         "rule. " + MISSING_ARGS + " No format=, require_canonical=.",
    test="tests/test_magic_dem_lines.py::test_reject_list", grid="dem")

FRAME = "R 0 1\\nH 0\\nCX 0 1\\nMX 0\\nMX 1\\nRX 2\\nM 2\\nH 3\\nCX 3 4\\nMZZ 3 4\\nMXX 3 4\\n"
add(".extract_frame", DIFF,
    "c = xtim.Circuit('H 0\\nCX 0 1\\nM 0')\nout = c.extract_frame('Z1')\n",
    "out = M.extract_frame(from_stim('H 0\\nCX 0 1\\nM 0', q), 'Z1')\n",
    sdim="sdim.magic.extract_frame(circuit, pauli, minimal=)",
    note="Same records; sdim returns pairs (k, coefficient) where xtim returns the k of rec[-k]. On magic "
         "directions xtim gives an empty frame and sdim refuses (RF_NO_FRAME), and the minimal frame picked can "
         "differ.", test="tests/test_magic_output.py::test_extract_frame_matches_the_statevector", grid="none")

LER = "X_ERROR(1) 0\\nM 0 1\\nDETECTOR rec[-1]\\nOBSERVABLE_INCLUDE(0) rec[-2]\\n"
add(".postselected_logical_error_rate", DIFF,
    f"r = xtim.Circuit('{LER}').postselected_logical_error_rate(shots=100, seed=1)\n"
    "out = [r.value, r.acceptance, r.kept, r.shots, r.mode]\n",
    f"c = from_stim('{LER}' if q == 2 else '{LER}'.replace('(1)', '(0.5)'), q)\n"
    "r = M.postselected_logical_error_rate(c, shots=100, seed=1)\n"
    "out = [r.value, r.acceptance, r.kept, r.shots, hasattr(r, 'mode')]\n",
    sdim="sdim.magic.postselected_logical_error_rate(circuit, ...) (a function, not a method)",
    note="Same numbers. A function of sdim.magic instead of a Circuit method, and the result has no .mode or .p "
         "(it has .errors).", test="tests/test_magic_tools.py::test_postselected_rate_matches_the_exact_value",
    grid="one_shot")
