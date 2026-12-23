"""
Probes for Stim's circuit class and its parts, error explanations, gate targets, circuit syntax,
generated circuits, diagrams, the command line, shot data files and DEM instructions.
"""

from __future__ import annotations

from probes import DIFF, MISSING, SAME, UNWANTED, entry

PROBES = []


def add(ident, status, **kw):
    PROBES.append(entry(ident, status, **kw))


def missing(ident, use, work, note, ref, *, absent=(), code="", task="none"):
    add(ident, MISSING, use=use, work=work, note=note, ref=ref, absent=tuple(absent), code=code, task=task)


def unwanted(ident, note, ref=""):
    add(ident, UNWANTED, note=note, ref=ref)


# ---------------------------------------------------------------------------------------------- snippets

S = "import stim\n"

# The same small circuit on both sides.
BELL_REF = S + "c = stim.Circuit('H 0\\nCX 0 1\\nM 0 1')\n"
BELL = """from sdim import Circuit, Program
c = Circuit(2, q)
c.add_gate('H', 0)
c.add_gate('CNOT', 0, 1)
c.add_gate('M', [0, 1])
"""

# A noisy circuit whose shot is fixed: a certain flip, one detector, one observable.
DET_REF = S + ("c = stim.Circuit('X_ERROR(1) 0\\nM 0 1\\nDETECTOR rec[-2]\\nDETECTOR rec[-1]\\n"
               "OBSERVABLE_INCLUDE(0) rec[-2]')\n")
DET = """from sdim import Circuit, Program
from sdim.dem import DetectorErrorModel
c = Circuit(2, q)
c.add_gate('N1', 0, pauli_probs={'X': 1.0})
c.add_gate('M', [0, 1])
c.add_gate('DETECTOR', expr='rec[0]')
c.add_gate('DETECTOR', expr='rec[1]')
c.add_gate('LOGICAL_OBSERVABLE', expr='rec[0]')
"""

# The records of the M and M_X gates (sample_measurements also gives a column to each RESET).
RECORDS = """from sdim import Program
from sdim.stim_io import from_stim
def records(c, shots=1):
    kinds = [o.name for o in c.operations if o.name in ('M', 'M_X', 'RESET')]
    s = Program(c).sample_measurements(shots)
    return s[:, [i for i, n in enumerate(kinds) if n != 'RESET']].tolist()
"""

NOISY_REF = S + ("c = stim.Circuit('R 0\\nTICK\\nX_ERROR(0.125) 0\\nM 0\\nDETECTOR(1, 2) rec[-1]\\n"
                 "OBSERVABLE_INCLUDE(0) rec[-1]')\n")
NOISY = """from sdim import Circuit
c = Circuit(1, q)
c.add_gate('RESET', 0)
c.add_gate('TICK')
c.add_gate('N1', 0, noise_channel='f', prob=0.125)
c.add_gate('M', 0)
c.add_gate('DETECTOR', expr='rec[0]')
c.add_gate('LOGICAL_OBSERVABLE', expr='rec[0]')
"""

# ---------------------------------------------------------------------------------------------- stim.Circuit

add("stim.Circuit", DIFF, sdim="sdim.Circuit",
    ref=BELL_REF + "out = [c.num_qubits, c.num_measurements]",
    code=BELL + "out = [c.num_qudits, sum(o.name == 'M' for o in c.operations)]",
    note="Both hold a circuit. sdim's is a flat list of one instruction per gate and target at a declared number "
         "of qudits and dimension q: no REPEAT blocks, coordinates, tags or target fusion, and Stim text is read "
         "by sdim.stim_io.from_stim, not by the constructor.",
    test="tests/test_circuit.py::test_deutsch", grid="build")

add("stim.Circuit.__init__", DIFF, sdim="sdim.stim_io.from_stim",
    ref=S + "c = stim.Circuit('H 0\\nS 0\\nCX 0 1')\nout = [c.num_qubits, len(c)]",
    code="from sdim.stim_io import from_stim\nc = from_stim('H 0\\nS 0\\nCX 0 1', q)\n"
         "out = [c.num_qudits, [o.name for o in c.operations]]",
    note="Circuit(num_qudits, dimension=2, operations=None, gate_data=None) takes no stim_program_text; text goes "
         "through from_stim(text, dimension), which at odd q reads only gates with a qudit meaning and refuses "
         "sweep bits, heralded noise, tags and Pauli observables. Gate names become sdim's (P, CNOT).",
    test="tests/test_stim_io.py::test_odd_dimension_reads_the_qudit_instructions", grid="read")

for name, ref_body, body, test in (
        ("__add__", "a = stim.Circuit('H 0')\nb = stim.Circuit('CX 0 1')\nc = a + b\n"
                    "out = [[i.name for i in c], len(a), c.num_qubits]",
         "a = Circuit(1, q); a.add_gate('H', 0)\nb = Circuit(2, q); b.add_gate('CNOT', 0, 1)\nc = a + b\n"
         "out = [[{'CNOT': 'CX'}.get(o.name, o.name) for o in c.operations], len(a.operations), c.num_qudits]",
         "tests/test_circuit_store.py::test_terms_give_the_text_of_the_reader"),
        ("__iadd__", "a = stim.Circuit('H 0')\nd = a\na += stim.Circuit('CX 0 1')\n"
                     "out = [[i.name for i in a], a is d, a.num_qubits]",
         "a = Circuit(1, q); a.add_gate('H', 0)\nb = Circuit(2, q); b.add_gate('CNOT', 0, 1)\nd = a\na += b\n"
         "out = [[{'CNOT': 'CX'}.get(o.name, o.name) for o in a.operations], a is d, a.num_qudits]",
         "none")):
    add(f"stim.Circuit.{name}", SAME, sdim=f"Circuit.{name}", ref=S + ref_body,
        code="from sdim import Circuit\n" + body, test=test)

for name, expr in (("__mul__", "c = a * 3"), ("__rmul__", "c = 3 * a"), ("__imul__", "c = a; c *= 3")):
    add(f"stim.Circuit.{name}", DIFF, sdim=f"Circuit.{name}",
        ref=S + f"a = stim.Circuit('H 0\\nM 0')\n{expr}\nout = [len(c), c[0].name]",
        code=f"from sdim import Circuit\na = Circuit(1, q); a.add_gate('H', 0); a.add_gate('M', 0)\n{expr}\n"
             "out = [len(c.operations), c.operations[0].name]",
        note="Same instructions when run, but Stim keeps one REPEAT block of the body and sdim copies the body "
             "repetitions times (memory and text grow with the count).",
        test="tests/test_program_api.py::test_circuit_repetition_returns_a_new_circuit", task="loops kept folded")

add("stim.Circuit.__eq__", SAME, sdim="Circuit.__eq__",
    ref=S + "a = stim.Circuit('X_ERROR(0.25) 0\\nM 0')\nout = [a == stim.Circuit('X_ERROR(0.25) 0\\nM 0'), "
            "a == stim.Circuit('X_ERROR(0.5) 0\\nM 0'), a != stim.Circuit('M 0')]",
    code="from sdim import Circuit\ndef make(p):\n    c = Circuit(1, q)\n"
         "    c.add_gate('N1', 0, noise_channel='f', prob=p)\n    c.add_gate('M', 0)\n    return c\n"
         "a = make(0.25)\nm = Circuit(1, q); m.add_gate('M', 0)\nout = [a == make(0.25), a == make(0.5), a != m]")

add("stim.Circuit.__getitem__", DIFF, sdim="Circuit.operations[i]",
    ref=S + "c = stim.Circuit('H 0\\nS 1\\nM 0')\nout = [c[1].name, type(c[0:2]).__name__, len(c[0:2])]",
    code="from sdim import Circuit\nc = Circuit(2, q); c.add_gate('H', 0); c.add_gate('P', 1); c.add_gate('M', 0)\n"
         "out = [c.operations[1].name, type(c.operations[0:2]).__name__, len(c.operations[0:2])]",
    note="Circuit is not subscriptable. c.operations[i] gives a CircuitInstruction and a slice gives a plain list, "
         "not a Circuit; there are no REPEAT blocks.")

add("stim.Circuit.__len__", DIFF, sdim="len(Circuit.operations)",
    ref=S + "out = len(stim.Circuit('H 0 1 2\\nM 0 1'))",
    code="from sdim import Circuit\nc = Circuit(3, q); c.add_gate('H', [0, 1, 2]); c.add_gate('M', [0, 1])\n"
         "out = len(c.operations)",
    note="Circuit has no len(). len(c.operations) counts one instruction per gate and target (5), Stim one per "
         "fused instruction (2).")

add("stim.Circuit.__str__", DIFF, sdim="str(circuit)",
    ref=S + "out = str(stim.Circuit('H 0\\nCX 0 1\\nM 0 1'))",
    code=BELL + "out = str(c)",
    note="sdim prints 'gate_id qudit target' lines that no reader accepts. Readable text comes from "
         "sdim.circuit_io.write_circuit (.chp file, every q) or sdim.stim_io.to_stim (q = 2).")

add("stim.Circuit.__repr__", DIFF, sdim="repr(circuit)",
    ref=S + "c = stim.Circuit('H 0')\nout = [repr(c), eval(repr(c)) == c]",
    code="from sdim import Circuit\nc = Circuit(1, q); c.add_gate('H', 0)\nout = [repr(c)[:40], len(repr(c)) > 1000]",
    note="sdim's repr is the dataclass dump with the whole gate table in every instruction; it is not short and "
         "cannot be evaluated back.")

add("stim.Circuit.append", DIFF, sdim="Circuit.add_gate",
    ref=S + "c = stim.Circuit()\nc.append('H', [0])\nc.append('CX', [0, 1])\nc.append('X_ERROR', [0], 0.25)\n"
            "c.append(stim.CircuitInstruction('M', [0]))\nout = [i.name for i in c]",
    code="from sdim import Circuit\nc = Circuit(2, q)\nc.add_gate('H', 0)\nc.add_gate('CNOT', 0, 1)\n"
         "c.add_gate('N1', 0, noise_channel='f', prob=0.25)\nc.add_gate('M', 0)\nout = [o.name for o in c.operations]",
    note="add_gate(name, control, target, **params): two-qudit targets are two arguments, not one flat list; arg "
         "is a named parameter (prob=, pauli_probs=, expr=); no tag parameter; an instruction or a circuit cannot "
         "be passed (use c.operations.append or +=); the qudit count is fixed at construction.",
    test="tests/test_circuit.py::test_gate_parameter_validation", grid="build")

add("stim.Circuit.append_from_stim_program_text", DIFF, sdim="c += sdim.stim_io.from_stim(text, q)",
    ref=S + "c = stim.Circuit('H 0')\nc.append_from_stim_program_text('CX 0 1\\nM 0 1')\nout = [i.name for i in c]",
    code="from sdim import Circuit\nfrom sdim.stim_io import from_stim\nc = Circuit(1, q); c.add_gate('H', 0)\n"
         "c += from_stim('CX 0 1\\nM 0 1', q)\nout = [o.name for o in c.operations]",
    note="No method: the new text is read on its own and added, so rec[-k] in it cannot reach records of the "
         "circuit before it, its observables are not merged with earlier ones, and its ancilla (noisy or product "
         "measurements) is placed from the text alone.")

unwanted("stim.Circuit.append_operation", "A deprecated alias of append, kept by Stim for old code; sdim has add_gate.",
         S + "c = stim.Circuit()\nc.append_operation('H', [0])\nout = str(c)")

missing("stim.Circuit.approx_equals", 1, "S", "Equality up to atol on noise probabilities (same gates and qudits, "
        "every probability of pauli_probs/prob within atol).",
        S + "a = stim.Circuit('X_ERROR(0.1) 0')\nout = a.approx_equals(stim.Circuit('X_ERROR(0.1000001) 0'), atol=1e-3)",
        absent=("sdim.Circuit.approx_equals",))

add("stim.Circuit.clear", DIFF, sdim="Circuit.operations.clear()",
    ref=BELL_REF + "a = len(c)\nc.clear()\nout = [a > 0, len(c), c.num_qubits]",
    code=BELL + "a = len(c.operations)\nc.operations.clear()\nout = [a > 0, len(c.operations), c.num_qudits]",
    note="No method; emptying the operation list keeps num_qudits, which Stim resets to 0.")

add("stim.Circuit.compile_detector_sampler", DIFF, sdim="DetectorErrorModel.from_circuit(c).compile_sampler",
    ref=DET_REF + "det = c.compile_detector_sampler(seed=3).sample(2)\nout = det.astype(int).tolist()",
    code=DET + "det, obs = DetectorErrorModel.from_circuit(c).compile_sampler(seed=3).sample(2)\n"
               "out = det.tolist()",
    note="Two calls (model, then sampler), or Program(c).sample_detectors. sample returns (detectors, observables) "
         "as residues mod q, not booleans; q must be prime and detectors linear and deterministic. seed= is "
         "there but draws another stream than Stim's.",
    test="tests/test_dem_sampler_compiled.py::test_sample_returns_what_it_did", grid="dem_setup")

missing("stim.Circuit.compile_m2d_converter", 2, "M", "Turn measurement records that were sampled elsewhere (for "
        "example by hardware) into detector and observable shifts mod q against the reference sample, with "
        "skip_reference_sample.",
        S + "c = stim.Circuit('X 0\\nM 0\\nDETECTOR rec[-1]')\nimport numpy as np\n"
            "conv = c.compile_m2d_converter()\n"
            "out = conv.convert(measurements=np.array([[False], [True]]), append_observables=False).tolist()",
        absent=("sdim.Circuit.compile_m2d_converter", "sdim.dem.compile_m2d_converter"))

add("stim.Circuit.compile_sampler", DIFF, sdim="sdim.Program(c).sample_measurements",
    ref=S + "c = stim.Circuit('X 0\\nM 0 1')\nout = c.compile_sampler(seed=1).sample(3).astype(int).tolist()",
    code="from sdim import Circuit, Program\nc = Circuit(2, q); c.add_gate('X', 0); c.add_gate('M', [0, 1])\n"
         "out = Program(c).sample_measurements(3).tolist()",
    note="No compiled sampler object with a seed: randomness comes from the global random and np.random states. "
         "No seed=, skip_reference_sample= or reference_sample= parameters (reference= picks the reference "
         "engine). RESET also gets a column.",
    test="tests/test_frame_arrays.py::test_random_programs_match_simulate", grid="measure_sample")

add("stim.Circuit.copy", SAME, sdim="Circuit.copy",
    ref=S + "a = stim.Circuit('H 0')\nb = a.copy()\nb.append('M', [0])\nout = [len(a), len(b), a is b]",
    code="from sdim import Circuit\na = Circuit(1, q); a.add_gate('H', 0)\nb = a.copy()\nb.add_gate('M', 0)\n"
         "out = [len(a.operations), len(b.operations), a is b]",
    test="tests/test_magic_tools.py::test_copy_is_independent")

add("stim.Circuit.count_determined_measurements", DIFF, sdim="sum(r.deterministic for r in Program(c).simulate())",
    ref=S + "c = stim.Circuit('H 0\\nCX 0 1\\nM 0 1')\nout = c.count_determined_measurements()",
    code=BELL + "out = int(sum(bool(r.deterministic) for r in Program(c).simulate()))",
    note="No method: count the deterministic flags of one noiseless shot (use c.without_noise() for a noisy "
         "circuit). The unknown_input= parameter is missing, and only computational-basis starts are covered.",
    grid="one_shot")

add("stim.Circuit.decomposed", DIFF, sdim="sdim.stim_io.to_stim(from_stim(text))",
    ref=S + "d = stim.Circuit('SQRT_X 0\\nMXX 0 1').decomposed()\n"
            "out = sorted({i.name for i in d})",
    code="from sdim.stim_io import from_stim, to_stim\n"
         "t = to_stim(from_stim('SQRT_X 0\\nMXX 0 1', q))\nout = sorted({l.split()[0] for l in t.splitlines()})",
    note="No method. from_stim rewrites every instruction into sdim's gates (MPP and noisy measurements through "
         "an extra ancilla, unlike Stim) and to_stim writes them; q = 2 only, and the base set differs (it also "
         "uses CZ, SWAP, X, Z).",
    test="tests/test_stim_io.py::test_written_text_has_the_same_law")

missing("stim.Circuit.detecting_regions", 2, "M", "For each detector/observable and tick, the Pauli (Weyl) "
        "operator on the qudits whose sensitivity it holds; targets= and ticks= filters.",
        S + "c = stim.Circuit('R 0\\nTICK\\nM 0\\nDETECTOR rec[-1]')\n"
            "out = [str(k) + ':' + str(v[0]) for k, v in c.detecting_regions().items()]",
        absent=("sdim.Circuit.detecting_regions",), task="error search, regions and flows")

add("stim.Circuit.detector_error_model", DIFF, sdim="sdim.dem.DetectorErrorModel.from_circuit / "
    "sdim.magic.detector_error_model_text",
    ref=NOISY_REF + "l = [x for x in str(c.detector_error_model()).splitlines() if x.startswith('error')]\nout = l",
    code=NOISY + "from sdim.magic import detector_error_model_text\n"
                 "out = [x for x in detector_error_model_text(c).splitlines() if x.lower().startswith('error')]",
    note="Stim's text only at q = 2 (sdim's ERROR syntax at q > 2). Missing parameters: decompose_errors, "
         "flatten_loops (sdim has no loops, the model is always flat), allow_gauge_detectors, "
         "ignore_decomposition_failures, block_decomposition_from_introducing_remnant_edges. "
         "approximate_disjoint_errors= is on detector_error_model_text, as a bool. No DetectorErrorModel object "
         "of Stim's kind unless stim is installed (sdim.magic.detector_error_model, q = 2).",
    test="tests/test_cli.py::test_analyze_errors_writes_xtims_dem_text", grid="dem")

add("stim.Circuit.diagram", DIFF, sdim="sdim.circuit_to_cirq_circuit",
    ref=BELL_REF + "out = str(c.diagram('timeline-text'))",
    code=BELL + "from sdim import circuit_to_cirq_circuit\nout = str(circuit_to_cirq_circuit(c, measurement=True))",
    note="Only a text timeline, through cirq; noise, detectors, observables and ticks are not drawn. No type= "
         "(SVG, 3D, detector slice, match graph), tick=, filter_coords= or rows=.",
    test="tests/test_circuit_io.py::test_cirq_conversion_handles_every_gate_but_noise", task="error search, regions and flows")

add("stim.Circuit.explain_detector_error_model_errors", DIFF, sdim="sdim.dem.compile_unit_responses",
    ref=NOISY_REF + "e = c.explain_detector_error_model_errors()[0]\nloc = e.circuit_error_locations[0]\n"
                    "out = [str(loc.flipped_pauli_product[0]), loc.instruction_targets.gate]",
    code=NOISY + "from sdim.dem import compile_unit_responses\nloc = compile_unit_responses(c).locations[0]\n"
                 "out = [loc.source, list(loc.qudits), loc.responses]",
    note="Gives, per noise gate, its instruction index, qudits, channel and the detectors each unit fault flips; "
         "DEM lines carry the gate names as comments. No map from a DEM error to locations, no ticks, "
         "coordinates, loop stack or measurement-record flips, and no dem_filter= or "
         "reduce_to_one_representative_error=.",
    test="none")

add("stim.Circuit.flattened", SAME, sdim="sdim.stim_io.from_stim",
    ref=S + "c = stim.Circuit('REPEAT 3 {\\n H 0\\n M 0\\n}').flattened()\n"
            "out = [[i.name, [t.value]] for i in c for t in i.targets_copy()]",
    code="from sdim.stim_io import from_stim\nc = from_stim('REPEAT 3 {\\n H 0\\n M 0\\n}', q)\n"
         "out = [[o.name, [o.qudit_index]] for o in c.operations]",
    test="tests/test_stim_io.py::test_coordinates_output_qubits_decisions_and_repeat", grid="read")

add("stim.Circuit.flattened_operations", DIFF, sdim="Circuit.operations",
    ref=S + "out = str(stim.Circuit('REPEAT 2 {\\n CX 0 1\\n}').flattened_operations())",
    code="from sdim import Circuit\nc = Circuit(2, q); c.add_gate('CNOT', 0, 1); c *= 2\n"
         "out = [[o.name, o.qudit_index, o.target_index] for o in c.operations]",
    note="CircuitInstruction objects (name, qudit_index, target_index, params), one per target pair, not Stim's "
         "(name, targets, arg) tuples.")

FLOW_REF = S + "c = stim.Circuit('CX 0 1')\n"
missing("stim.Circuit.flow_generators", 2, "M", "Generators of the stabilizer flows P -> Q xor records of a circuit "
        "(Weyl operators and residues mod q).", FLOW_REF + "out = [str(f) for f in c.flow_generators()]",
        absent=("sdim.Circuit.flow_generators",), task="error search, regions and flows")
missing("stim.Circuit.has_flow", 2, "M", "Check that a circuit implements one flow, with unsigned=.",
        FLOW_REF + "out = c.has_flow(stim.Flow('X_ -> XX'))", absent=("sdim.Circuit.has_flow",), task="error search, regions and flows")
missing("stim.Circuit.has_all_flows", 2, "M", "Check a list of flows at once.",
        FLOW_REF + "out = c.has_all_flows([stim.Flow('X_ -> XX'), stim.Flow('_Z -> ZZ')])",
        absent=("sdim.Circuit.has_all_flows",), task="error search, regions and flows")
missing("stim.Circuit.solve_flow_measurements", 1, "M", "Find the records that complete each given Pauli flow.",
        S + "c = stim.Circuit('M 0')\nout = c.solve_flow_measurements([stim.Flow('Z -> 1')])",
        absent=("sdim.Circuit.solve_flow_measurements",), task="error search, regions and flows")
missing("stim.Circuit.time_reversed_for_flows", 1, "L", "Time-reverse a circuit so that it implements the reversed "
        "flows, turning measurements into resets.",
        S + "c, f = stim.Circuit('R 0').time_reversed_for_flows([stim.Flow('1 -> Z')])\nout = [str(c), str(f[0])]",
        absent=("sdim.Circuit.time_reversed_for_flows",), task="error search, regions and flows")

add("stim.Circuit.from_file", SAME, sdim="sdim.stim_io.read_stim",
    ref=S + "open('a.stim', 'w').write('H 0\\nCX 0 1\\n')\nc = stim.Circuit.from_file('a.stim')\n"
            "out = [c.num_qubits, [i.name for i in c]]",
    code="from sdim.stim_io import read_stim\nopen('a.stim', 'w').write('H 0\\nCX 0 1\\n')\n"
         "c = read_stim('a.stim', q)\n"
         "out = [c.num_qudits, [{'CNOT': 'CX'}.get(o.name, o.name) for o in c.operations]]",
    grid="read")

add("stim.Circuit.generated", DIFF, sdim="sdim.examples.surface_memory_t_layer(q, clifford=True)",
    ref=S + "c = stim.Circuit.generated('surface_code:rotated_memory_z', distance=3, rounds=3, "
            "after_clifford_depolarization=0.001)\nout = [c.num_detectors, c.num_observables]",
    code="from sdim.examples import surface_memory_t_layer\nfrom sdim.dem import DetectorErrorModel\n"
         "c = surface_memory_t_layer(q, distance=3, rounds=3, p=0.001, clifford=True)\n"
         "d = DetectorErrorModel.from_circuit(c)\nout = [d.num_detectors, d.num_observables]",
    note="One family only: the rotated surface code Z memory (odd distance, rounds >= 2), with an extra P, P_INV "
         "layer after round 0 and one noise strength p after every gate and before every measurement. No "
         "code_task, repetition, unrotated, X-memory or colour code, and none of the four separate noise "
         "parameters.",
    test="none", grid="build")

add("stim.Circuit.get_detector_coordinates", DIFF, sdim="from_stim(..., return_info=True)[1].detector_coords",
    ref=S + "c = stim.Circuit('M 0\\nDETECTOR(1, 2) rec[-1]\\nSHIFT_COORDS(0, 1)\\nDETECTOR(1, 2) rec[-1]')\n"
            "out = list(c.get_detector_coordinates().values())",
    code="from sdim.stim_io import from_stim\n"
         "c, info = from_stim('M 0\\nDETECTOR(1, 2) rec[-1]\\nSHIFT_COORDS(0, 1)\\nDETECTOR(1, 2) rec[-1]', q, "
         "return_info=True)\nout = [list(x) for x in info.detector_coords]",
    note="Only for circuits read from Stim text (an sdim Circuit holds no coordinates), a list instead of a dict, "
         "and no only= parameter.",
    test="tests/test_stim_io.py::test_coordinates_output_qubits_decisions_and_repeat")

add("stim.Circuit.get_final_qubit_coordinates", DIFF, sdim="from_stim(..., return_info=True)[1].qubit_coords",
    ref=S + "c = stim.Circuit('QUBIT_COORDS(1, 2) 0\\nSHIFT_COORDS(0, 5)\\nQUBIT_COORDS(3, 4) 1')\n"
            "out = {k: v for k, v in c.get_final_qubit_coordinates().items()}",
    code="from sdim.stim_io import from_stim\n"
         "c, info = from_stim('QUBIT_COORDS(1, 2) 0\\nSHIFT_COORDS(0, 5)\\nQUBIT_COORDS(3, 4) 1', q, "
         "return_info=True)\nout = {k: list(v) for k, v in info.qubit_coords.items()}",
    note="Same values, but only from the StimInfo of a circuit read from Stim text; a Circuit built with add_gate "
         "has no coordinates.",
    test="tests/test_stim_io.py::test_coordinates_output_qubits_decisions_and_repeat")

add("stim.Circuit.insert", DIFF, sdim="Circuit.operations.insert",
    ref=S + "c = stim.Circuit('H 0\\nM 0')\nc.insert(1, stim.CircuitInstruction('X', [0]))\nout = [i.name for i in c]",
    code="from sdim import Circuit\nc = Circuit(1, q); c.add_gate('H', 0); c.add_gate('M', 0)\n"
         "x = Circuit(1, q); x.add_gate('X', 0)\nc.operations.insert(1, x.operations[0])\n"
         "out = [o.name for o in c.operations]",
    note="No method: insert a CircuitInstruction into the operation list (made by building a scratch circuit). "
         "Inserting a whole circuit needs slice assignment.")

missing("stim.Circuit.inverse", 2, "S", "The inverse of a unitary circuit: reversed order, each gate replaced by its "
        "_INV (and noise kept), refusing measurements and resets.",
        S + "out = str(stim.Circuit('H 0\\nS 0\\nCX 0 1').inverse())", absent=("sdim.Circuit.inverse",))

SAT_REF = S + ("c = stim.Circuit.generated('repetition_code:memory', distance=3, rounds=2, "
               "before_round_data_depolarization=0.01)\n")
missing("stim.Circuit.likeliest_error_sat_problem", 1, "M", "Write the maxSAT problem whose solution is the most "
        "likely undetectable logical error.", SAT_REF + "out = c.likeliest_error_sat_problem()[:8]",
        absent=("sdim.Circuit.likeliest_error_sat_problem",), task="error search, regions and flows")
missing("stim.Circuit.shortest_error_sat_problem", 1, "M", "Write the maxSAT problem of the minimum-weight "
        "undetectable logical error.", SAT_REF + "out = c.shortest_error_sat_problem()[:8]",
        absent=("sdim.Circuit.shortest_error_sat_problem",), task="error search, regions and flows")
missing("stim.Circuit.search_for_undetectable_logical_errors", 2, "M", "Heuristic search for a small set of "
        "circuit faults that flips a logical and no detector (the circuit distance).",
        SAT_REF + "out = len(c.search_for_undetectable_logical_errors(dont_explore_detection_event_sets_with_size_above"
                  "=4, dont_explore_edges_with_degree_above=4, dont_explore_edges_increasing_symptom_degree=False))",
        absent=("sdim.Circuit.search_for_undetectable_logical_errors",), task="error search, regions and flows")
missing("stim.Circuit.shortest_graphlike_error", 3, "M", "Minimum number of graphlike faults that flip a logical "
        "and no detector: the distance check every code experiment needs.",
        SAT_REF + "out = len(c.shortest_graphlike_error())",
        absent=("sdim.Circuit.shortest_graphlike_error",), task="error search, regions and flows")

missing("stim.Circuit.missing_detectors", 2, "M", "Return the detectors that the circuit's deterministic parities "
        "allow but no DETECTOR declares.",
        S + "out = str(stim.Circuit('R 0\\nM 0').missing_detectors())",
        absent=("sdim.Circuit.missing_detectors",), task="detectors found without annotations")

add("stim.Circuit.num_qubits", DIFF, sdim="Circuit.num_qudits",
    ref=S + "out = stim.Circuit('H 0\\nM 0 4').num_qubits",
    code="from sdim import Circuit\nc = Circuit(5, q); c.add_gate('H', 0); c.add_gate('M', [0, 4])\n"
         "out = c.num_qudits",
    note="Declared at construction, not the largest index used; from_stim adds one ancilla qudit for noisy or "
         "Pauli-product measurements (the Stim count is StimInfo.num_qubits).")

add("stim.Circuit.num_measurements", DIFF, sdim="count of M and M_X in Circuit.operations",
    ref=S + "out = stim.Circuit('M 0 1\\nMX 0\\nR 0').num_measurements",
    code="from sdim import Circuit\nc = Circuit(2, q); c.add_gate('M', [0, 1]); c.add_gate('M_X', 0); "
         "c.add_gate('RESET', 0)\nout = sum(o.name in ('M', 'M_X') for o in c.operations)",
    note="Circuit has no property; count the instructions, or take StimInfo.num_measurements of a Stim circuit.")

for name in ("num_detectors", "num_observables"):
    add(f"stim.Circuit.{name}", DIFF, sdim=f"DetectorErrorModel.from_circuit(c).{name}",
        ref=DET_REF + f"out = c.{name}",
        code=DET + f"out = DetectorErrorModel.from_circuit(c).{name}",
        note="Circuit has no property; the count is on the model (needs prime q and deterministic detectors) or on "
             "StimInfo for a Stim circuit.",
        test="tests/test_stim_io.py::test_coordinates_output_qubits_decisions_and_repeat")

add("stim.Circuit.num_ticks", DIFF, sdim="count of TICK in Circuit.operations",
    ref=S + "out = stim.Circuit('REPEAT 3 {\\n TICK\\n}').num_ticks",
    code="from sdim import Circuit\nc = Circuit(1, q); c.add_gate('TICK'); c *= 3\n"
         "out = sum(o.name == 'TICK' for o in c.operations)",
    note="Circuit has no property; count the TICK instructions.")

missing("stim.Circuit.num_sweep_bits", 1, "M", "sdim has no sweep bits (per-shot classical controls), so no count.",
        S + "out = stim.Circuit('CX sweep[2] 0').num_sweep_bits", absent=("sdim.Circuit.num_sweep_bits",))

add("stim.Circuit.pop", DIFF, sdim="Circuit.operations.pop",
    ref=S + "c = stim.Circuit('H 0\\nS 0\\nM 0')\na = c.pop().name\nb = c.pop(0).name\nout = [a, b, len(c)]",
    code="from sdim import Circuit\nc = Circuit(1, q); c.add_gate('H', 0); c.add_gate('P', 0); c.add_gate('M', 0)\n"
         "a = c.operations.pop().name\nb = c.operations.pop(0).name\nout = [a, b, len(c.operations)]",
    note="No method on Circuit; the list pops one gate on one target, not a fused instruction or REPEAT block.")

missing("stim.Circuit.reference_detector_and_observable_signs", 1, "S", "The noiseless value of every detector and "
        "observable (residues mod q; sdim reports only shifts from them), with bit_packed=.",
        S + "d, o = stim.Circuit('X 0\\nM 0\\nDETECTOR rec[-1]').reference_detector_and_observable_signs()\n"
            "out = d.astype(int).tolist()",
        absent=("sdim.Circuit.reference_detector_and_observable_signs",))

add("stim.Circuit.reference_sample", DIFF, sdim="Program(c.without_noise()).simulate()",
    ref=S + "out = stim.Circuit('X 0\\nX_ERROR(1) 1\\nM 0 1').reference_sample().astype(int).tolist()",
    code="from sdim import Circuit, Program\nc = Circuit(2, q); c.add_gate('X', 0)\n"
         "c.add_gate('N1', 1, pauli_probs={'X': 1.0}); c.add_gate('M', [0, 1])\n"
         "out = [r.measurement_value for r in Program(c.without_noise()).simulate()]",
    note="One noiseless tableau shot: random outcomes are drawn at random, where Stim's reference fixes each to 0, "
         "so it is not a reproducible reference. No bit_packed=.",
    grid="one_shot")

URL_NOTE = ("A link to {0}, a browser tool that simulates qubits only: a qudit circuit has no form there. A q = 2 "
            "circuit can be pasted there as the text of sdim.stim_io.to_stim.")
unwanted("stim.Circuit.to_crumble_url", URL_NOTE.format("Crumble"),
         S + "out = stim.Circuit('H 0').to_crumble_url()")
unwanted("stim.Circuit.to_quirk_url", URL_NOTE.format("Quirk"), S + "out = stim.Circuit('H 0').to_quirk_url()")

add("stim.Circuit.to_file", DIFF, sdim="sdim.write_circuit",
    ref=S + "stim.Circuit('H 0\\nCX 0 1\\nM 0 1').to_file('a.stim')\n"
            "out = [i.name for i in stim.Circuit.from_file('a.stim')]",
    code=BELL + "from sdim import read_circuit, write_circuit\nwrite_circuit(c, 'a.chp', directory='.')\n"
                "out = [o.name for o in read_circuit('a.chp').operations]",
    note="Writes sdim's .chp format (every q); Stim text needs to_stim(c) and a file write, q = 2 only. No file "
         "object argument (a file name and directory).",
    test="tests/test_circuit_io.py::test_round_trip_simulates_identically")

add("stim.Circuit.to_qasm", DIFF, sdim="circuit_to_cirq_circuit(c).to_qasm()",
    ref=S + "t = stim.Circuit('H 0\\nCX 0 1\\nM 0 1').to_qasm(open_qasm_version=2)\n"
            "out = [t.splitlines()[0], 'qreg q[2]' in t]",
    code=BELL + "from sdim import circuit_to_cirq_circuit\n"
                "t = circuit_to_cirq_circuit(c, measurement=True).to_qasm()\n"
                "out = ['OPENQASM 2.0' in t, 'qreg q[2]' in t]",
    note="Through cirq: q = 2 only, OpenQASM 2 only (no open_qasm_version=3), no skip_dets_and_obs= (detectors, "
         "observables and noise are always dropped), and gates come out as u3 decompositions.")

missing("stim.Circuit.to_tableau", 2, "M", "The Clifford tableau (images of every X and Z) of a unitary circuit, "
        "with ignore_noise/ignore_measurement/ignore_reset. sdim's tableau is that of the state, not of the map.",
        S + "t = stim.Circuit('H 0\\nCX 0 1').to_tableau()\nout = [str(t.x_output(0)), str(t.z_output(0))]",
        absent=("sdim.Circuit.to_tableau",), task="error search, regions and flows")

missing("stim.Circuit.with_inlined_feedback", 1, "M", "Rewrite record-controlled Paulis into changes of the "
        "detectors and observables. sdim.magic does this internally but returns no circuit.",
        S + "out = str(stim.Circuit('M 0\\nCX rec[-1] 1\\nM 1\\nDETECTOR rec[-1]').with_inlined_feedback())",
        absent=("sdim.Circuit.with_inlined_feedback",))

add("stim.Circuit.without_noise", SAME, sdim="Circuit.without_noise",
    ref=S + "c = stim.Circuit('H 0\\nX_ERROR(0.1) 0\\nDEPOLARIZE2(0.1) 0 1\\nM 0')\n"
            "out = [i.name for i in c.without_noise()]",
    code="from sdim import Circuit\nc = Circuit(2, q); c.add_gate('H', 0)\n"
         "c.add_gate('N1', 0, noise_channel='f', prob=0.1); c.add_gate('N2', 0, 1, prob=0.1); c.add_gate('M', 0)\n"
         "out = [o.name for o in c.without_noise().operations]",
    test="tests/test_magic_tools.py::test_without_noise")

unwanted("stim.Circuit.without_tags", "sdim instructions carry no tags (from_stim refuses them), so there is nothing "
         "to strip; it would come with tag support.",
         S + "out = str(stim.Circuit('H[a] 0').without_tags())")

# ---------------------------------------------------------------------------- instructions and REPEAT blocks

INST_REF = S + "i = stim.Circuit('X_ERROR(0.25) 3')[0]\n"
INST = "from sdim import Circuit\nc = Circuit(4, q); c.add_gate('N1', 3, noise_channel='f', prob=0.25)\ni = c.operations[0]\n"

add("stim.CircuitInstruction", DIFF, sdim="sdim.circuit.CircuitInstruction",
    ref=INST_REF + "out = [i.name, [t.value for t in i.targets_copy()], i.gate_args_copy()]",
    code=INST + "out = [i.name, i.qudit_index, i.params]",
    note="One gate on one qudit or pair, with qudit_index, target_index and a params dict; no target list, "
         "gate_args list, tag or measurement count.")

add("stim.CircuitInstruction.__init__", DIFF, sdim="sdim.circuit.CircuitInstruction(...)",
    ref=S + "i = stim.CircuitInstruction('CX', [0, 1])\nout = str(i)",
    code="from sdim.circuit import CircuitInstruction\nfrom sdim.gatedata import GateData\n"
         "i = CircuitInstruction(GateData(q), 'CX', 0, 1)\nout = [i.name, i.qudit_index, i.target_index]",
    note="CircuitInstruction(gate_data, gate_name, qudit_index, target_index, params=): needs a GateData, takes one "
         "target pair, no gate_args list, tag or stim text form, and does not check the arguments.")

add("stim.CircuitInstruction.__eq__", SAME, sdim="CircuitInstruction.__eq__",
    ref=S + "c = stim.Circuit('X_ERROR(0.25) 0\\nH 0\\nX_ERROR(0.25) 0')\n"
            "out = [c[0] == c[2], c[0] == c[1], c[0] != c[1]]",
    code="from sdim import Circuit\nc = Circuit(1, q)\nc.add_gate('N1', 0, noise_channel='f', prob=0.25)\n"
         "c.add_gate('H', 0)\nc.add_gate('N1', 0, noise_channel='f', prob=0.25)\no = c.operations\n"
         "out = [o[0] == o[2], o[0] == o[1], o[0] != o[1]]")

add("stim.CircuitInstruction.__repr__", DIFF, sdim="repr(instruction)",
    ref=INST_REF + "out = repr(i)",
    code=INST + "out = [repr(i)[:30], len(repr(i)) > 1000]",
    note="A dataclass dump that includes the whole gate table, not a short expression that evaluates back.")

add("stim.CircuitInstruction.__str__", DIFF, sdim="str(instruction)",
    ref=INST_REF + "out = str(i)",
    code=INST + "out = str(i)",
    note="sdim prints 'gate_id qudit target' without the parameters; it is not circuit text.")

add("stim.CircuitInstruction.gate_args_copy", DIFF, sdim="CircuitInstruction.params",
    ref=INST_REF + "out = i.gate_args_copy()",
    code=INST + "out = dict(i.params)",
    note="Named parameters (prob, noise_channel, pauli_probs, expr) instead of a list of numbers, and the dict is "
         "not a copy.")

add("stim.CircuitInstruction.name", DIFF, sdim="CircuitInstruction.name",
    ref=S + "c = stim.Circuit('CX 0 1\\nS 0\\nMX 0\\nR 0')\nout = [i.name for i in c]",
    code="from sdim import Circuit\nc = Circuit(2, q); c.add_gate('CX', 0, 1); c.add_gate('S', 0); "
         "c.add_gate('MX', 0); c.add_gate('RESET', 0)\nout = [o.name for o in c.operations]",
    note="Canonical names differ: CNOT, P, M_X, RESET, N1, N2 for Stim's CX, S, MX, R and the noise channels.")

missing("stim.CircuitInstruction.num_measurements", 1, "S", "The number of records an instruction adds.",
        S + "out = stim.Circuit('M 0 1 2')[0].num_measurements",
        absent=("sdim.circuit.CircuitInstruction.num_measurements",))
missing("stim.CircuitInstruction.tag", 1, "S", "A free-text tag on an instruction, kept by text input and output.",
        S + "out = stim.Circuit('H[abc] 0')[0].tag", absent=("sdim.circuit.CircuitInstruction.tag",))

add("stim.CircuitInstruction.target_groups", DIFF, sdim="(qudit_index, target_index)",
    ref=S + "out = [[t.value for t in g] for g in stim.Circuit('CX 0 1 2 3')[0].target_groups()]",
    code="from sdim import Circuit\nc = Circuit(4, q); c.add_gate('CNOT', [0, 2], [1, 3])\n"
         "out = [[o.qudit_index, o.target_index] for o in c.operations]",
    note="Each sdim instruction is already one group; there is no method, and Pauli-product groups are text in "
         "params['pauli'].")

add("stim.CircuitInstruction.targets_copy", DIFF, sdim="CircuitInstruction.qudit_index / target_index",
    ref=S + "out = [t.value for t in stim.Circuit('CX 0 1')[0].targets_copy()]",
    code="from sdim import Circuit\nc = Circuit(2, q); c.add_gate('CNOT', 0, 1)\no = c.operations[0]\n"
         "out = [o.qudit_index, o.target_index]",
    note="Two integers, not a list of GateTarget; records sit in params (rec, expr) and Pauli products in "
         "params['pauli'].")

REPEAT_REF = S + "c = stim.Circuit('REPEAT 5 {\\n M 0\\n}')\nb = c[0]\n"
for ident, expr, use, note in (
        ("stim.CircuitRepeatBlock", "[type(b).__name__, len(c)]", 2,
         "A REPEAT block kept as one object in the circuit, so long memory experiments stay small."),
        ("stim.CircuitRepeatBlock.__init__", "str(stim.CircuitRepeatBlock(3, stim.Circuit('H 0')))", 2,
         "Build a loop from a count and a body."),
        ("stim.CircuitRepeatBlock.__eq__", "b == c[0]", 1, "Compare two loops by count and body."),
        ("stim.CircuitRepeatBlock.__repr__", "repr(b)", 1, "Printable form of a loop."),
        ("stim.CircuitRepeatBlock.body_copy", "str(b.body_copy())", 2, "The loop body as a circuit."),
        ("stim.CircuitRepeatBlock.name", "b.name", 1, "'REPEAT', to walk a circuit uniformly."),
        ("stim.CircuitRepeatBlock.num_measurements", "b.num_measurements", 1, "Records added by the whole loop."),
        ("stim.CircuitRepeatBlock.repeat_count", "b.repeat_count", 2, "The number of iterations."),
        ("stim.CircuitRepeatBlock.tag", "stim.Circuit('REPEAT[abc] 2 {\\n H 0\\n}')[0].tag", 1,
         "A tag on a loop.")):
    missing(ident, use, "L" if ident == "stim.CircuitRepeatBlock" else "S",
            note + " sdim unrolls REPEAT and has no loop object.", REPEAT_REF + f"out = {expr}",
            absent=("sdim.circuit.CircuitRepeatBlock",), task="loops kept folded")

# ------------------------------------------------------------------------------------------ error explanation

EX_REF = S + ("c = stim.Circuit('QUBIT_COORDS(4, 5) 0\\nTICK\\nREPEAT 1 {\\n X_ERROR[nt](0.125) 0\\n}\\n"
              "M 0\\nDETECTOR rec[-1]')\n"
              "e = c.explain_detector_error_model_errors()[0]\nl = e.circuit_error_locations[0]\n")
EX = """from sdim import Circuit
from sdim.dem import DetectorErrorModel, compile_unit_responses
c = Circuit(1, q)
c.add_gate('TICK')
c.add_gate('N1', 0, noise_channel='f', prob=0.125)
c.add_gate('M', 0)
c.add_gate('DETECTOR', expr='rec[0]')
loc = compile_unit_responses(c).locations[0]
"""
FM_REF = S + ("c = stim.Circuit('M(0.125) 0\\nDETECTOR rec[-1]')\n"
              "l = c.explain_detector_error_model_errors()[0].circuit_error_locations[0]\n")
NOCLS = "sdim has no such object. "

add("stim.ExplainedError", DIFF, sdim="sdim.dem.ErrorMechanism",
    ref=EX_REF + "out = [str(e.dem_error_terms[0]), l.instruction_targets.gate]",
    code=EX + "m = DetectorErrorModel.from_circuit(c).mechanisms[0]\nout = [m.generators, m.source]",
    note="A DEM mechanism has its detector/observable vectors and the noise gates' names as a string; it has no "
         "list of circuit locations with ticks, coordinates, Paulis or loop positions.")

add("stim.ExplainedError.__init__", DIFF, sdim="sdim.dem.ErrorMechanism(...)",
    ref=S + "e = stim.ExplainedError(dem_error_terms=[], circuit_error_locations=[])\nout = len(e.dem_error_terms)",
    code="from sdim.dem import ErrorMechanism\nm = ErrorMechanism(0.125, [{0: q - 1}], 'N1@1:q0')\n"
         "out = [m.probability, m.rank, m.source]",
    note="ErrorMechanism(probability, generators, source, table): no dem_error_terms or circuit_error_locations "
         "arguments.")

add("stim.ExplainedError.circuit_error_locations", DIFF, sdim="ErrorMechanism.source",
    ref=EX_REF + "out = [len(e.circuit_error_locations), l.instruction_targets.gate]",
    code=EX + "out = DetectorErrorModel.from_circuit(c).mechanisms[0].source",
    note="A string such as 'N1@1:q0' (gate, instruction index, qudit), joined with '+' for merged mechanisms, not "
         "location objects.",
    test="none")

add("stim.ExplainedError.dem_error_terms", DIFF, sdim="ErrorMechanism.generators",
    ref=EX_REF + "out = [[str(t.dem_target), list(t.coords)] for t in e.dem_error_terms]",
    code=EX + "out = DetectorErrorModel.from_circuit(c).mechanisms[0].generators",
    note="Sparse vectors {target index: coefficient mod q} with observables numbered after detectors, without "
         "coordinates.")

add("stim.CircuitErrorLocation", DIFF, sdim="sdim.dem.NoiseLocation",
    ref=EX_REF + "out = [l.tick_offset, l.instruction_targets.gate]",
    code=EX + "out = [type(loc).__name__, loc.ir_index, list(loc.qudits), loc.source]",
    note="One entry per noise gate with all its unit faults, not one per Pauli fault; no tick, coordinates, tag, "
         "loop stack or measurement flip.")

add("stim.CircuitErrorLocation.__init__", DIFF, sdim="sdim.dem.NoiseLocation(...)",
    ref=EX_REF + "n = stim.CircuitErrorLocation(tick_offset=1, flipped_pauli_product=[], flipped_measurement=None, "
                 "instruction_targets=l.instruction_targets, stack_frames=[])\nout = n.tick_offset",
    code=EX + "from sdim.dem import NoiseLocation\n"
              "n = NoiseLocation(1, loc.gate_id, (0,), 'f', 0.125, 0.25, [{0: q - 1}], 'N1')\nout = n.ir_index",
    note="Different fields (ir_index, gate_id, qudits, channel, probability, responses, source); none of Stim's "
         "arguments.")

missing("stim.CircuitErrorLocation.flipped_measurement", 1, "S", NOCLS + "Which record a measurement error flips "
        "(with the measured product); sdim models M(p) as a flip on an ancilla.",
        FM_REF + "out = l.flipped_measurement.record_index", absent=("sdim.dem.NoiseLocation.flipped_measurement",))

add("stim.CircuitErrorLocation.flipped_pauli_product", DIFF, sdim="NoiseLocation.channel / responses",
    ref=EX_REF + "out = [str(t.gate_target) for t in l.flipped_pauli_product]",
    code=EX + "out = [loc.channel, list(loc.qudits), len(loc.responses)]",
    note="The channel letter ('f' shift, 'p' phase, 'd') and one detector response per unit X and Z fault, not the "
         "Pauli product that one explained error applied; no coordinates.")

add("stim.CircuitErrorLocation.instruction_targets", DIFF, sdim="NoiseLocation.qudits",
    ref=EX_REF + "t = l.instruction_targets\nout = [t.gate, t.args, [x.gate_target.value for x in t.targets_in_range]]",
    code=EX + "out = [loc.source, list(loc.qudits), loc.probability]",
    note="Gate name inside the source string, qudits and probability; no target range within a fused instruction "
         "and no coordinates.")

missing("stim.CircuitErrorLocation.noise_tag", 1, "S", NOCLS + "The tag of the noise instruction.",
        EX_REF + "out = l.noise_tag", absent=("sdim.dem.NoiseLocation.noise_tag",))
missing("stim.CircuitErrorLocation.stack_frames", 1, "S", NOCLS + "Where the gate sits inside nested REPEAT blocks "
        "(sdim has none).", EX_REF + "out = len(l.stack_frames)",
        absent=("sdim.dem.NoiseLocation.stack_frames",), task="loops kept folded")
missing("stim.CircuitErrorLocation.tick_offset", 2, "S", "The number of TICKs before the fault, to find it in "
        "time; today one must count TICKs up to NoiseLocation.ir_index by hand.", EX_REF + "out = l.tick_offset",
        absent=("sdim.dem.NoiseLocation.tick_offset",))

for ident, expr, note in (
        ("stim.CircuitErrorLocationStackFrame", "type(l.stack_frames[0]).__name__",
         "One level of the REPEAT stack of an error location."),
        ("stim.CircuitErrorLocationStackFrame.__init__",
         "stim.CircuitErrorLocationStackFrame(instruction_offset=1, iteration_index=0, "
         "instruction_repetitions_arg=0).instruction_offset", "Construct a stack frame."),
        ("stim.CircuitErrorLocationStackFrame.instruction_offset", "l.stack_frames[0].instruction_offset",
         "Index of the instruction in its block; NoiseLocation.ir_index is only the flat index."),
        ("stim.CircuitErrorLocationStackFrame.instruction_repetitions_arg",
         "l.stack_frames[0].instruction_repetitions_arg", "The repeat count of the block at this level."),
        ("stim.CircuitErrorLocationStackFrame.iteration_index", "l.stack_frames[-1].iteration_index",
         "Which iteration of the loop the fault is in.")):
    missing(ident, 1, "S", NOCLS + note, EX_REF + f"out = {expr}",
            absent=("sdim.dem.CircuitErrorLocationStackFrame",), task="loops kept folded")

for ident, expr, note in (
        ("stim.CircuitTargetsInsideInstruction", "type(l.instruction_targets).__name__",
         "The gate, arguments and target range of a fault inside a fused instruction."),
        ("stim.CircuitTargetsInsideInstruction.__init__",
         "stim.CircuitTargetsInsideInstruction(gate='H', args=[], target_range_start=0, target_range_end=1, "
         "targets_in_range=[]).gate", "Construct one."),
        ("stim.CircuitTargetsInsideInstruction.args", "l.instruction_targets.args",
         "The noise instruction's arguments; NoiseLocation.probability holds one number."),
        ("stim.CircuitTargetsInsideInstruction.gate", "l.instruction_targets.gate",
         "The noise gate's name; sdim has it only inside NoiseLocation.source."),
        ("stim.CircuitTargetsInsideInstruction.tag", "l.instruction_targets.tag", "The instruction's tag."),
        ("stim.CircuitTargetsInsideInstruction.target_range_start", "l.instruction_targets.target_range_start",
         "First target of the range; sdim instructions have one target each."),
        ("stim.CircuitTargetsInsideInstruction.target_range_end", "l.instruction_targets.target_range_end",
         "End of the target range."),
        ("stim.CircuitTargetsInsideInstruction.targets_in_range",
         "[x.gate_target.value for x in l.instruction_targets.targets_in_range]",
         "The targets with coordinates; sdim has NoiseLocation.qudits without coordinates.")):
    missing(ident, 1, "S", NOCLS + note, EX_REF + f"out = {expr}",
            absent=("sdim.dem.CircuitTargetsInsideInstruction",))

for ident, expr, note in (
        ("stim.FlippedMeasurement", "type(l.flipped_measurement).__name__", "A flipped record of an explained error."),
        ("stim.FlippedMeasurement.__init__",
         "stim.FlippedMeasurement(record_index=2, observable=[]).record_index",
         "Construct one."),
        ("stim.FlippedMeasurement.observable", "[str(t.gate_target) for t in l.flipped_measurement.observable]",
         "The Pauli product that the flipped measurement measured."),
        ("stim.FlippedMeasurement.record_index", "l.flipped_measurement.record_index", "Which record flips.")):
    missing(ident, 1, "S", NOCLS + note, FM_REF + f"out = {expr}", absent=("sdim.dem.FlippedMeasurement",))

# ------------------------------------------------------------------------------------------------ targets

T_NOTE = "sdim has no target objects: "

add("stim.GateTarget", DIFF, sdim="int, 'rec[-k]', 'X0*Y1'",
    ref=S + "t = [stim.GateTarget(3), stim.target_rec(-1), stim.target_x(2)]\nout = [x.value for x in t]",
    code="from sdim import Circuit\nc = Circuit(4, q); c.add_gate('M', 3); c.add_gate('CNOT', 'rec[-1]', 2); "
         "c.add_gate('SPP', 'X0*Y1')\nout = [[o.name, o.qudit_index, o.params] for o in c.operations]",
    note=T_NOTE + "a qudit is an int, a record control a string rec[-k], a Pauli product a string, and records of "
         "detectors an expression.",
    test="tests/test_stim_io.py::test_xtim_gates_and_feedback_round_trip")

add("stim.GateTarget.__init__", DIFF, sdim="int",
    ref=S + "out = str(stim.Circuit('H 0')[0].targets_copy()[0] == stim.GateTarget(0))",
    code="from sdim import Circuit\nc = Circuit(1, q); c.add_gate('H', 0)\nout = str(c.operations[0].qudit_index == 0)",
    note=T_NOTE + "a qudit target is a plain int.")

add("stim.GateTarget.__eq__", DIFF, sdim="==",
    ref=S + "out = [stim.GateTarget(1) == stim.GateTarget(1), stim.target_x(1) == stim.target_z(1)]",
    code="from sdim import Circuit\nc = Circuit(2, q); c.add_gate('SPP', ['X1', 'Z1', 'X1'])\n"
         "p = [o.params['pauli'] for o in c.operations]\nout = [p[0] == p[2], p[0] == p[1]]",
    note=T_NOTE + "ints and strings are compared.")

add("stim.GateTarget.__repr__", DIFF, sdim="repr of int or str",
    ref=S + "out = repr(stim.target_rec(-2))",
    code="from sdim import Circuit\nc = Circuit(1, q); c.add_gate('SPP', 'X0')\nout = repr(c.operations[0].params['pauli'])",
    note=T_NOTE + "the repr is that of an int or str and does not say what kind of target it is.")

add("stim.GateTarget.value", DIFF, sdim="CircuitInstruction.qudit_index",
    ref=S + "out = [t.value for t in stim.Circuit('M 0\\nCX rec[-1] 3')[1].targets_copy()]",
    code="from sdim import Circuit\nc = Circuit(4, q); c.add_gate('M', 0); c.add_gate('CNOT', 'rec[-1]', 3)\n"
         "o = c.operations[1]\nout = [o.params['rec'], o.qudit_index]",
    note=T_NOTE + "the qudit is qudit_index and a record index params['rec'].")

add("stim.GateTarget.qubit_value", DIFF, sdim="CircuitInstruction.qudit_index",
    ref=S + "out = stim.target_x(5).qubit_value",
    code="from sdim import Circuit\nc = Circuit(6, q); c.add_gate('H', 5)\nout = c.operations[0].qudit_index",
    note=T_NOTE + "a target in a Pauli product is only text in params['pauli'].")

for ident, expr in (("is_combiner", "stim.target_combiner().is_combiner"),
                    ("is_inverted_result_target", "stim.target_inv(0).is_inverted_result_target"),
                    ("is_measurement_record_target", "stim.target_rec(-1).is_measurement_record_target"),
                    ("is_qubit_target", "stim.GateTarget(0).is_qubit_target"),
                    ("is_sweep_bit_target", "stim.target_sweep_bit(0).is_sweep_bit_target"),
                    ("is_x_target", "stim.target_x(0).is_x_target"),
                    ("is_y_target", "stim.target_y(0).is_y_target"),
                    ("is_z_target", "stim.target_z(0).is_z_target"),
                    ("pauli_type", "stim.target_y(0).pauli_type")):
    missing(f"stim.GateTarget.{ident}", 1, "S", T_NOTE + "code that walks a circuit must tell target kinds apart "
            "from the gate name and params.", S + f"out = {expr}", absent=(f"sdim.circuit.GateTarget",))

for ident, expr, note in (
        ("stim.GateTargetWithCoords", "type(t).__name__", "A target with its qubit coordinates."),
        ("stim.GateTargetWithCoords.__init__",
         "stim.GateTargetWithCoords(gate_target=stim.GateTarget(0), coords=[1.0]).coords", "Construct one."),
        ("stim.GateTargetWithCoords.coords", "t.coords",
         "Coordinates of a fault's qubit; sdim has StimInfo.qubit_coords to look up by hand."),
        ("stim.GateTargetWithCoords.gate_target", "t.gate_target.value", "The target itself.")):
    missing(ident, 1, "S", NOCLS + note, EX_REF + "t = l.flipped_pauli_product[0]\n" + f"out = {expr}",
            absent=("sdim.dem.GateTargetWithCoords",))

SPP_TEST = "tests/test_stim_io.py::test_pauli_product_rotations_are_read_as_sdim_gates"
for ident, ref_expr, text, note in (
        ("stim.target_x", "stim.target_x(3)", "X3", "'X3' inside a product"),
        ("stim.target_y", "stim.target_y(3)", "Y3", "'Y3' inside a product"),
        ("stim.target_z", "stim.target_z(3)", "Z3", "'Z3' inside a product"),
        ("stim.target_pauli", "stim.target_pauli(3, 'X')", "X3", "a letter and index inside a product"),
        ("stim.target_combiner", "stim.target_combiner()", "X0*Z3", "'*' inside a product"),
        ("stim.target_combined_paulis", "stim.target_combined_paulis(stim.PauliString('X_Z'))", "X0*Z2",
         "a product string")):
    add(ident, DIFF, sdim="Pauli product text of SPP/TPP",
        ref=S + f"out = str({ref_expr})",
        code=f"from sdim import Circuit\nc = Circuit(4, q); c.add_gate('SPP', '{text}')\nout = c.operations[0].params['pauli']",
        note=f"Written as {note}, taken by SPP, TPP and their inverses only (add_gate has no MPP, correlated error or "
             "Pauli observable; from_stim lowers those at q = 2). No invert= argument ('!' at q = 2), and no "
             "PauliString input.",
        test=SPP_TEST)

add("stim.target_inv", DIFF, sdim="'!X0' in SPP/TPP text; 'M !0' in from_stim",
    ref=S + "c = stim.Circuit()\nc.append('M', [stim.target_inv(0)])\nout = c.compile_sampler().sample(1).astype(int).tolist()",
    code=RECORDS + "c = from_stim('M !0', q)\nout = records(c)",
    note="No inverted targets in add_gate: only Stim text (M !0) and '!' in Pauli products, both q = 2 only.",
    test="tests/test_stim_io.py::test_random_noisy_circuits_have_stims_law")

add("stim.target_rec", DIFF, sdim="'rec[-k]'",
    ref=S + "c = stim.Circuit()\nc.append('X', [0])\nc.append('M', [0])\nc.append('CX', [stim.target_rec(-1), 1])\n"
            "c.append('M', [1])\nout = c.compile_sampler().sample(1).astype(int).tolist()",
    code="from sdim import Circuit\nfrom sdim.magic import compile_sampler\nc = Circuit(2, q)\n"
         "c.add_gate('N1', 0, pauli_probs={'X': 1.0})\nc.add_gate('M', 0)\nc.add_gate('CNOT', 'rec[-1]', 1)\n"
         "c.add_gate('M', 1)\nc.add_gate('DETECTOR', expr='rec[-1]')\n"
         "det, obs = compile_sampler(c, seed=1).sample(1)\nout = det.tolist()",
    note="The string rec[-k] given as the control of CNOT, CZ or CY (run only by sdim.magic), or written in a "
         "detector expression; no target object.",
    test="tests/test_stim_io.py::test_xtim_gates_and_feedback_round_trip")

missing("stim.target_sweep_bit", 1, "M", "A per-shot classical control bit sweep[k] (for q: a residue per shot).",
        S + "out = str(stim.target_sweep_bit(2))", absent=("sdim.circuit.target_sweep_bit",))

DEMT = EX + "d = DetectorErrorModel.from_circuit(c)\n"
add("stim.target_relative_detector_id", DIFF, sdim="int key of ErrorMechanism.generators",
    ref=S + "d = stim.DetectorErrorModel()\nd.append('error', [0.125], [stim.target_relative_detector_id(0)])\n"
            "out = str(d)",
    code="from sdim.dem import DetectorErrorModel, ErrorMechanism\n"
         "d = DetectorErrorModel(q, 1, 0, [ErrorMechanism(0.125, [{0: 1}])])\nout = str(d)",
    note="A detector target is its index as a dict key; no relative ids (sdim models have no shift_detectors).",
    test="tests/test_dem_tables.py::test_round_trip_of_a_hand_built_model")

add("stim.target_logical_observable_id", DIFF, sdim="key num_detectors + k of ErrorMechanism.generators",
    ref=S + "d = stim.DetectorErrorModel()\nd.append('error', [0.125], [stim.target_logical_observable_id(0)])\n"
            "out = str(d)",
    code="from sdim.dem import DetectorErrorModel, ErrorMechanism\n"
         "d = DetectorErrorModel(q, 1, 1, [ErrorMechanism(0.125, [{1: 1}])])\nout = str(d)",
    note="Observable k is the integer num_detectors + k in a generator (written Lk in the file).",
    test="tests/test_dem_tables.py::test_round_trip_of_a_hand_built_model")

missing("stim.target_separator", 2, "M", "The '^' that splits an error into graphlike parts for matching decoders; "
        "read_xdem accepts it in text but drops the split, and no sdim model holds or writes one.",
        S + "d = stim.DetectorErrorModel()\nd.append('error', [0.1], [stim.target_relative_detector_id(0), "
            "stim.target_separator(), stim.target_relative_detector_id(1)])\nout = str(d)",
        absent=("sdim.dem.target_separator",))

# ------------------------------------------------------------------------------------------------- syntax

add("stim-syntax.coordinates", SAME, sdim="from_stim(..., return_info=True)",
    ref=S + "c = stim.Circuit('M 0\\nDETECTOR(1,2) rec[-1]\\nSHIFT_COORDS(0,1)\\nDETECTOR(1,2) rec[-1]')\n"
            "out = [list(v) for v in c.get_detector_coordinates().values()]",
    code="from sdim.stim_io import from_stim\n"
         "c, info = from_stim('M 0\\nDETECTOR(1,2) rec[-1]\\nSHIFT_COORDS(0,1)\\nDETECTOR(1,2) rec[-1]', q, "
         "return_info=True)\nout = [list(v) for v in info.detector_coords]",
    test="tests/test_stim_io.py::test_coordinates_output_qubits_decisions_and_repeat")


def syntax(ident, text, test, *, noise_p=False):
    """A Stim text whose records are fixed, sampled on both sides."""
    add(ident, SAME, sdim="sdim.stim_io.from_stim",
        ref=S + f"c = stim.Circuit({text!r})\nout = c.compile_sampler().sample(1).astype(int).tolist()",
        code=RECORDS + f"c = from_stim({text!r}, q)\nout = records(c)", test=test)


syntax("stim-syntax.inverted-pauli-product", "RX 0\nR 1\nMPP !X0*Z1",
       "tests/test_stim_io.py::test_random_noisy_circuits_have_stims_law")
syntax("stim-syntax.inverted-result", "M !0",
       "tests/test_stim_io.py::test_random_noisy_circuits_have_stims_law")
syntax("stim-syntax.pauli-product", "R 0 1\nX 1\nMPP Z0*Z1", "tests/test_stim_io.py::test_random_noisy_circuits_have_stims_law")
syntax("stim-syntax.separator-in-correlated-error", "E(1) X0 Y1\nM 0 1",
       "tests/test_stim_io.py::test_correlated_error_chains_and_pauli_channels")

add("stim-syntax.noisy-result", SAME, sdim="sdim.stim_io.from_stim",
    ref=S + "c = stim.Circuit('M(1) 0')\nout = c.compile_sampler().sample(1).astype(int).tolist()",
    code=RECORDS + "c = from_stim('M(%s) 0' % (1 if q == 2 else 0.5), q)\nout = records(c)",
    test="tests/test_stim_io.py::test_probabilities_above_one_half_and_repeated_qubits_are_stims")

add("stim-syntax.record-target", SAME, sdim="sdim.stim_io.from_stim + sdim.magic",
    ref=S + "c = stim.Circuit('X_ERROR(1) 0\\nM 0\\nCX rec[-1] 1\\nM 1\\nDETECTOR rec[-1]')\n"
            "out = c.compile_detector_sampler().sample(2).astype(int).tolist()",
    code="from sdim.stim_io import from_stim\nfrom sdim.magic import compile_sampler\n"
         "c = from_stim('X_ERROR(%s) 0\\nM 0\\nCX rec[-1] 1\\nM 1\\nDETECTOR rec[-1]' % (1 if q == 2 else 0.5), q)\n"
         "det, obs = compile_sampler(c, seed=1).sample(2)\nout = det.tolist()",
    test="tests/test_stim_io.py::test_xtim_gates_and_feedback_round_trip")

add("stim-syntax.repeat-block", DIFF, sdim="sdim.stim_io.from_stim",
    ref=S + "c = stim.Circuit('REPEAT 2 {\\n H 0\\n}')\nout = [len(c), type(c[0]).__name__]",
    code="from sdim.stim_io import from_stim\nc = from_stim('REPEAT 2 {\\n H 0\\n}', q)\n"
         "out = [len(c.operations), c.operations[0].name]",
    note="Read and unrolled at once (refused past stim_io.MAX_INSTRUCTIONS); the loop is not kept, and sdim has no "
         "REPEAT in its own format.",
    test="tests/test_stim_io.py::test_coordinates_output_qubits_decisions_and_repeat", grid="read", task="loops kept folded")

missing("stim-syntax.pauli-observable", 2, "M", "An observable that includes a Pauli on a qudit at the end of the "
        "circuit (OBSERVABLE_INCLUDE(0) X0), not only records; from_stim refuses it.",
        S + "c = stim.Circuit('OBSERVABLE_INCLUDE(0) X0\\nZ_ERROR(1) 0\\nOBSERVABLE_INCLUDE(0) X0')\n"
            "out = c.compile_detector_sampler().sample(1, separate_observables=True)[1].astype(int).tolist()",
        code="from sdim.stim_io import from_stim\nout = from_stim('OBSERVABLE_INCLUDE(0) X0', q)")

missing("stim-syntax.sweep-target", 1, "M", "Per-shot classical controls sweep[k]; from_stim refuses them.",
        S + "import numpy as np\nc = stim.Circuit('CX sweep[0] 0\\nM 0\\nDETECTOR rec[-1]')\n"
            "conv = c.compile_m2d_converter()\nout = conv.convert(measurements=np.array([[True]]), "
            "sweep_bits=np.array([[True]]), append_observables=False).astype(int).tolist()",
        code="from sdim.stim_io import from_stim\nout = from_stim('CX sweep[0] 0', q)")

missing("stim-syntax.tag", 1, "S", "Tags in square brackets on instructions; from_stim refuses a tagged line.",
        S + "out = stim.Circuit('H[mytag] 0')[0].tag",
        code="from sdim.stim_io import from_stim\nout = from_stim('H[mytag] 0', q)")

# --------------------------------------------------------------------------------------------- generated codes

for task, use, note in (
        ("color_code:memory_xyz", 2, "A colour code memory circuit at any distance and rounds (qudit version: CSS "
                                     "checks mod q on a 2D colour code)."),
        ("repetition_code:memory", 3, "A repetition code memory circuit with noise knobs. shepherd (a separate "
                                      "project in the repository, not installed with sdim) can build one."),
        ("surface_code:rotated_memory_x", 2, "The rotated surface code X memory; sdim.examples has only the Z memory."),
        ("surface_code:unrotated_memory_x", 2, "The unrotated surface code X memory. shepherd (separate project) has "
                                               "the code, not sdim."),
        ("surface_code:unrotated_memory_z", 2, "The unrotated surface code Z memory. shepherd (separate project) has "
                                               "the code, not sdim.")):
    missing(f"stim-generated.{task}", use, "S", note,
            S + f"c = stim.Circuit.generated({task!r}, distance=3, rounds=2)\n"
                "out = [c.num_qubits, c.num_detectors]",
            absent=("sdim.examples.repetition_memory", "sdim.examples.color_code_memory",
                    "sdim.examples.surface_memory_x", "sdim.examples.generated"))

add("stim-generated.surface_code:rotated_memory_z", DIFF, sdim="sdim.examples.surface_memory_t_layer(clifford=True)",
    ref=S + "c = stim.Circuit.generated('surface_code:rotated_memory_z', distance=3, rounds=3)\n"
            "out = [c.num_detectors, c.num_observables]",
    code="from sdim.examples import surface_memory_t_layer\nfrom sdim.dem import DetectorErrorModel\n"
         "c = surface_memory_t_layer(q, distance=3, rounds=3, clifford=True)\n"
         "d = DetectorErrorModel.from_circuit(c)\nout = [d.num_detectors, d.num_observables]",
    note="The same code and detector count, but with a P, P_INV layer after round 0, one noise strength p for all "
         "noise (no separate after-Clifford, before-round, before-measure, after-reset knobs), rounds >= 2 and odd "
         "distance.")

# ------------------------------------------------------------------------------------------------ diagrams

DIAG = S + ("c = stim.Circuit.generated('repetition_code:memory', distance=3, rounds=2, "
            "before_round_data_depolarization=0.01)\n")
for name, use, what in (
        ("detslice-svg", 2, "SVG of the detecting regions at a tick"),
        ("detslice-svg-html", 1, "the detector slice SVG wrapped in HTML"),
        ("detslice-text", 2, "text drawing of the detecting regions at a tick"),
        ("detslice-with-ops-svg", 2, "SVG of the gates and detecting regions of each tick"),
        ("detslice-with-ops-svg-html", 1, "the detector-and-gate slice wrapped in HTML"),
        ("interactive", 1, "interactive Crumble editor of the circuit"),
        ("interactive-html", 1, "interactive Crumble editor as HTML"),
        ("matchgraph-3d", 1, "3D model (glTF) of the matching graph"),
        ("matchgraph-3d-html", 1, "3D matching graph viewer page"),
        ("matchgraph-svg", 2, "SVG of the matching graph"),
        ("matchgraph-svg-html", 1, "the matching graph SVG wrapped in HTML"),
        ("timeline-3d", 1, "3D model (glTF) of the circuit over time"),
        ("timeline-3d-html", 1, "3D timeline viewer page"),
        ("timeline-svg", 2, "SVG circuit diagram over time"),
        ("timeline-svg-html", 1, "the timeline SVG wrapped in HTML"),
        ("timeslice-svg", 2, "SVG of the gates of each tick laid out by qubit coordinates"),
        ("timeslice-svg-html", 1, "the time slice SVG wrapped in HTML")):
    work = "M" if name.endswith(("svg", "text")) else "S"
    if name.startswith(("interactive", "matchgraph-3d", "timeline-3d")):
        work = "L"
    missing(f"stim-diagram.{name}", use, work, f"Draw: {what}; qudit circuits and Weyl operators as labels.",
            DIAG + f"s = str(c.diagram({name!r}))\nout = [s[:12], len(s) > 100]",
            absent=("sdim.Circuit.diagram",), task="error search, regions and flows")

add("stim-diagram.timeline-text", DIFF, sdim="sdim.circuit_to_cirq_circuit",
    ref=BELL_REF + "out = str(c.diagram('timeline-text'))",
    code=BELL + "from sdim import circuit_to_cirq_circuit\nout = str(circuit_to_cirq_circuit(c, measurement=True))",
    note="Cirq's text diagram: noise, detectors, observables and tick boundaries are left out, and records are not "
         "labelled rec[k].",
    test="tests/test_circuit_io.py::test_cirq_conversion_handles_every_gate_but_noise", task="error search, regions and flows")

# ------------------------------------------------------------------------------------------- shot data files

# A circuit file whose detectors are fixed at q = 2 and a flip of probability 0.5 at odd q.
TEXT = ("open('c.stim', 'w').write('X_ERROR(%s) 0\\nM 0 1\\nDETECTOR rec[-2]\\nDETECTOR rec[-1]\\n"
        "OBSERVABLE_INCLUDE(0) rec[-2]\\n' % P)\n")


def cli_ref(args, show, *, text=True, p=1):
    head = S + (f"P = {p}\n" + TEXT if text else "")
    return head + f"assert stim.main(command_line_args={args!r}) == 0\n" + f"out = {show}\n"


def cli(args, show, *, text=True, p="1 if q == 2 else 0.5"):
    head = "from sdim.__main__ import main\n" + (f"P = {p}\n" + TEXT if text else "")
    return head + f"assert main({args} + ['--dimension', str(q)]) == 0\n" + f"out = {show}\n"


DETECT = ["detect", "--in", "c.stim", "--shots", "3", "--out", "d.txt"]
FMT_TEST = "tests/test_cli.py::test_bit_formats_match_stims_writer"

add("stim.main", DIFF, sdim="sdim.__main__.main",
    ref=cli_ref(DETECT, "open('d.txt').read()"), code=cli(DETECT, "open('d.txt').read()"),
    note="main(argv), not command_line_args=; only the verbs detect and analyze_errors (no sample, sample_dem, "
         "m2d, convert, gen, diagram, explain_errors, repl, help), and a --dimension option.",
    test="tests/test_cli.py::test_runs_as_a_module")

READ_REF = S + ("import numpy as np\nopen('s.01', 'w').write('101\\n010\\n')\n"
                "out = stim.read_shot_data_file(path='s.01', format='01', num_measurements=3).astype(int).tolist()")
missing("stim.read_shot_data_file", 2, "S", "Read shot files (01, b8, r8, hits, dets, ptb64; residues mod q need a "
        "text form) into arrays, with bit_packed= and separate_observables=. sdim has no reader.",
        READ_REF, absent=("sdim.read_shot_data_file", "sdim.reports.read_shot_data_file",
                          "sdim.stim_io.read_shot_data_file"))
missing("stim.write_shot_data_file", 2, "S", "A public function that writes a shot array to a file in a chosen "
        "format; only python -m sdim detect writes formats (its helper is private).",
        S + "import numpy as np\nstim.write_shot_data_file(data=np.array([[1, 0, 1]], dtype=bool), path='s.dets', "
            "format='dets', num_measurements=3)\nout = open('s.dets').read()",
        absent=("sdim.write_shot_data_file", "sdim.reports.write_shot_data_file",
                "sdim.stim_io.write_shot_data_file", "sdim.__main__.write_shot_data_file"))

for fmt, show in (("01", "open('d.txt').read()"), ("b8", "list(open('d.txt', 'rb').read())"),
                  ("r8", "list(open('d.txt', 'rb').read())"), ("dets", "open('d.txt').read()")):
    args = DETECT + ["--out_format", fmt]
    add(f"stim-format.{fmt}", DIFF, sdim=f"python -m sdim detect --out_format {fmt}",
        ref=cli_ref(args, show), code=cli(args, show),
        note="Written by sdim detect with Stim's bytes for detector or observable data only; no reader, no writer "
             "function, no measurement records. " + ("stim detect --out_format dets also writes the observables (L0) "
                                                     "into the same line, sdim does not. At q > 2 it writes "
                                                     "D<k>=<value>, a form Stim cannot read."
                                                     if fmt == "dets" else "Bits only: refused at q > 2."),
        test=FMT_TEST)

for fmt, use, what in (("hits", 1, "comma-separated indices of the set bits, one line per shot"),
                       ("ptb64", 1, "bits transposed in groups of 64 shots")):
    args = ["detect", "--in", "c.stim", "--shots", "64", "--out", "d.txt", "--out_format", fmt]
    missing(f"stim-format.{fmt}", use, "S", f"The {fmt} format ({what}); sdim detect has no such --out_format.",
            cli_ref(args, "list(open('d.txt', 'rb').read())[:16]"),
            code="from sdim.__main__ import main\nP = 1 if q == 2 else 0.5\n" + TEXT +
                 f"assert main({args!r} + ['--dimension', str(q)]) == 0\nout = 1")

add("stim-format.circuit-text(.stim)", DIFF, sdim="sdim.stim_io.from_stim / to_stim",
    ref=S + "out = str(stim.Circuit('H 0\\nCX 0 1\\nM 0 1'))",
    code="from sdim.stim_io import from_stim, to_stim\nc = from_stim('H 0\\nCX 0 1\\nM 0 1', q)\n"
         "out = to_stim(c)",
    note="Read at q = 2 (a qudit subset at odd q) with REPEAT unrolled; sweep bits, tags, heralded noise, Pauli "
         "observables and E chains over more than two qubits are refused; written back (to_stim) at q = 2 "
         "only, without REPEAT and with one line per gate and target.",
    test="tests/test_stim_io.py::test_written_text_has_the_same_law", grid="read")

add("stim-format.detector-error-model-text(.dem)", DIFF, sdim="sdim.magic.detector_error_model_text / read_xdem",
    ref=S + "d = stim.DetectorErrorModel('error(0.125) D0 L0\\ndetector(1, 2) D0')\n"
            "out = [d.num_detectors, d.num_observables]",
    code="from sdim.magic import detector_error_model_text, read_xdem\n" + NOISY +
         "d = read_xdem(detector_error_model_text(c, detector_coordinates=[(1, 2)]))\n"
         "out = [d.num_detectors, d.num_observables]",
    note="Written and read at q = 2 (read as a sampling model, not an editable model); at q > 2 sdim writes and "
         "reads its own ERROR syntax. No repeat or shift_detectors on output and no '^' decompositions.",
    test="tests/test_magic_xdem_q2.py::test_plain_dem_reads_as_lines", grid="dem")

# ----------------------------------------------------------------------------------------- DEM instructions

add("stim-dem-instruction.error", SAME, sdim="sdim.magic.detector_error_model_text",
    ref=NOISY_REF + "l = [x for x in str(c.detector_error_model()).splitlines() if x.startswith('error')][0]\n"
                    "out = [float(l.split('(')[1].split(')')[0]), 'D0' in l, 'L0' in l]",
    code=NOISY + "from sdim.magic import detector_error_model_text\n"
                 "l = [x for x in detector_error_model_text(c).splitlines() if x.lower().startswith('error')][0]\n"
                 "out = [float(l.split('(')[1].split(')')[0]), 'D0' in l, 'L0' in l]",
    test="tests/test_cli.py::test_analyze_errors_writes_xtims_dem_text", grid="dem")

add("stim-dem-instruction.detector", DIFF, sdim="detector_error_model_text(detector_coordinates=)",
    ref=NOISY_REF + "out = [x for x in str(c.detector_error_model()).splitlines() if x.startswith('detector')]",
    code=NOISY + "from sdim.magic import detector_error_model_text\n"
                 "t = detector_error_model_text(c, detector_coordinates=[(1, 2)])\n"
                 "out = [x for x in t.splitlines() if x.startswith('detector')]\nassert out, 'no detector lines'",
    note="detector(...) lines with coordinates at q = 2 only (the coordinates are passed in by the caller); at "
         "q > 2 the text has no coordinates, only DETECTOR Dk \"label\" lines for labelled detectors.",
    test="tests/test_magic_xdem_q2.py::test_plain_dem_coordinates_are_stims")

add("stim-dem-instruction.logical_observable", DIFF, sdim="detector_error_model_text",
    ref=S + "c = stim.Circuit('M 0\\nOBSERVABLE_INCLUDE(0) rec[-1]')\n"
            "out = str(c.detector_error_model()).split()",
    code="from sdim import Circuit\nfrom sdim.magic import detector_error_model_text\n"
         "c = Circuit(1, q); c.add_gate('M', 0); c.add_gate('LOGICAL_OBSERVABLE', expr='rec[0]')\n"
         "out = detector_error_model_text(c).split()\nassert 'logical_observable' in out, out",
    note="The same logical_observable Lk line at q = 2; at q > 2 the text only counts observables "
         "(OBSERVABLES n).")

XD = "from sdim.magic import read_xdem\n"
for name, text, expr_ref, expr, note in (
        ("repeat", "error(0.1) D0\nrepeat 3 {\n    error(0.2) D0 D1\n    shift_detectors 1\n}\n",
         "[d.num_detectors, d.num_errors]", "[d.num_detectors, d.num_lines]",
         "read_xdem reads repeat blocks (unrolled); sdim never writes them and its own .qdem format has none."),
        ("shift_detectors", "shift_detectors(1, 0) 2\ndetector(0, 0) D0\nerror(0.1) D0\n",
         "[d.num_detectors, d.get_detector_coordinates()[2]]", "[d.num_detectors, [float(x) for x in d.detector_coords[2].split(',')]]",
         "read_xdem applies the shifts to indices and coordinates; sdim never writes shift_detectors and .qdem has "
         "none."),
        ("separator", "error(0.1) D0 ^ D1 L0\n", "[d.num_detectors, d.num_observables, d.num_errors]",
         "[d.num_detectors, d.num_observables, d.num_lines]",
         "read_xdem accepts '^' and merges the parts into one line, so the decomposition is lost; nothing writes "
         "it.")):
    add(f"stim-dem-instruction.{name}", DIFF, sdim="sdim.magic.read_xdem",
        ref=S + f"d = stim.DetectorErrorModel({text!r})\nout = {expr_ref}",
        code=XD + f"d = read_xdem({text!r})\nout = {expr}",
        note=note + " Qubit (Stim/xdem) text only.",
        q="Stim DEM text is a qubit format; read_xdem has no dimension",
        test="tests/test_magic_xdem_q2.py::test_plain_dem_reads_as_lines", grid="read")

# ------------------------------------------------------------------------------------------- command line

ANALYZE = ["analyze_errors", "--in", "c.stim", "--out", "m.dem"]
ERRS = "[x.split()[0][:5].lower() for x in open('m.dem').read().splitlines() if x.lower().startswith('error')]"
AN_TEST = "tests/test_cli.py::test_analyze_errors_writes_xtims_dem_text"
C = "stim-command."

add(C + "detect", DIFF, sdim="python -m sdim detect", ref=cli_ref(DETECT, "open('d.txt').read()"),
    code=cli(DETECT, "open('d.txt').read()"),
    note="No --append_observables, --obs_out_format or --skip_reference_sample; --out_format lacks ptb64 and hits "
         "and at q > 2 is txt or dets; in dets without --obs_out Stim also writes the observables and sdim does "
         "not; extra --dimension.",
    test="tests/test_cli.py::test_detect_rows_are_the_samplers_rows", grid="one_shot")

add(C + "detect.--in", SAME, sdim="detect --in", ref=cli_ref(DETECT, "open('d.txt').read()"),
    code="from sdim.__main__ import main\nP = 1\n" + TEXT.replace("% P", "% (1 if q == 2 else 0.5)") +
    "assert main(['detect', '--in', 'c.stim', '--shots', '3', '--out', 'd.txt', '--dimension', str(q)]) == 0\n"
    "out = open('d.txt').read()",
    test="tests/test_cli.py::test_detect_rows_are_the_samplers_rows")
add(C + "detect.--out", SAME, sdim="detect --out", ref=cli_ref(DETECT, "open('d.txt').read()"),
    code=cli(DETECT, "open('d.txt').read()"), test="tests/test_cli.py::test_detect_rows_are_the_samplers_rows")
add(C + "detect.--shots", SAME, sdim="detect --shots",
    ref=cli_ref(["detect", "--in", "c.stim", "--shots", "7", "--out", "d.txt"], "len(open('d.txt').readlines())"),
    code=cli(["detect", "--in", "c.stim", "--shots", "7", "--out", "d.txt"], "len(open('d.txt').readlines())"),
    test="tests/test_cli.py::test_detect_rows_are_the_samplers_rows")

SEEDS = ("def run(seed, name):\n    args = ['detect', '--in', 'c.stim', '--shots', '64', '--seed', seed, "
         "'--out', name]\n    assert {0} == 0\n    return open(name).read()\n"
         "a, b, d = run('5', 'a'), run('5', 'b'), run('6', 'd')\nout = [a == b, a == d]\n")
add(C + "detect.--seed", SAME, sdim="detect --seed",
    ref=S + "P = 0.5\n" + TEXT + SEEDS.format("stim.main(command_line_args=args)"),
    code="from sdim.__main__ import main\nP = 0.5\n" + TEXT + SEEDS.format("main(args + ['--dimension', str(q)])"),
    test="tests/test_cli.py::test_detect_rows_are_the_samplers_rows")

OBS = DETECT + ["--obs_out", "o.txt"]
add(C + "detect.--obs_out", SAME, sdim="detect --obs_out", ref=cli_ref(OBS, "open('o.txt').read()"),
    code=cli(OBS, "open('o.txt').read()"), test="tests/test_cli.py::test_detect_rows_are_the_samplers_rows")

add(C + "detect.--out_format", DIFF, sdim="detect --out_format",
    ref=cli_ref(DETECT + ["--out_format", "dets"], "open('d.txt').read()"),
    code=cli(DETECT + ["--out_format", "dets"], "open('d.txt').read()"),
    note="01, b8, dets, r8 and txt; no hits or ptb64. At q > 2 only txt and dets. In dets, stim detect without "
         "--obs_out writes the observables too (L0 before D0); sdim writes detectors only.", test=FMT_TEST)

missing(C + "detect.--obs_out_format", 2, "S", "A separate format for the observable file; sdim uses --out_format "
        "for both.",
        cli_ref(OBS + ["--obs_out_format", "dets"], "open('o.txt').read()"),
        code=cli(OBS + ["--obs_out_format", "dets"], "open('o.txt').read()"))

add(C + "detect.--append_observables", DIFF, sdim="sdim.magic sampler append_observables=True",
    ref=cli_ref(DETECT + ["--append_observables"], "open('d.txt').read().split()"),
    code="from sdim import Circuit\nfrom sdim.magic import compile_sampler\nc = Circuit(2, q)\n"
         "c.add_gate('N1', 0, pauli_probs={'X': 1.0}); c.add_gate('M', [0, 1])\n"
         "c.add_gate('DETECTOR', expr='rec[0]'); c.add_gate('DETECTOR', expr='rec[1]')\n"
         "c.add_gate('LOGICAL_OBSERVABLE', expr='rec[0]')\n"
         "a = compile_sampler(c, seed=1).sample(3, append_observables=True)[0]\n"
         "out = [''.join(str(v) for v in r) for r in a.tolist()]",
    note="No such option on the command line; only the Python sampler of sdim.magic appends observables.",
    test="tests/test_cli.py::test_detect_rows_are_the_samplers_rows")

add(C + "analyze_errors", DIFF, sdim="python -m sdim analyze_errors", ref=cli_ref(ANALYZE, ERRS, p=0.125),
    code=cli(ANALYZE, ERRS, p="0.125"),
    note="No --allow_gauge_detectors, --approximate_disjoint_errors, --block_decompose_from_introducing_remnant_edges,"
         " --decompose_errors, --fold_loops or --ignore_decomposition_failures; adds --dimension, "
         "--clifford-cutoff, --erasure and --format. At q > 2 the text is sdim's ERROR syntax.",
    test=AN_TEST, grid="dem")
add(C + "analyze_errors.--in", SAME, sdim="analyze_errors --in",
    ref=cli_ref(ANALYZE, "len(" + ERRS + ")", p=0.125), code=cli(ANALYZE, "len(" + ERRS + ")", p="0.125"),
    test=AN_TEST)
add(C + "analyze_errors.--out", SAME, sdim="analyze_errors --out",
    ref=cli_ref(ANALYZE, "len(" + ERRS + ")", p=0.125), code=cli(ANALYZE, "len(" + ERRS + ")", p="0.125"),
    test=AN_TEST)

PC = ("open('c.stim', 'w').write('R 0\\nPAULI_CHANNEL_1(0.1, 0.2, 0.3) 0\\nM 0\\nDETECTOR rec[-1]\\n')\n")
add(C + "analyze_errors.--approximate_disjoint_errors", DIFF,
    sdim="detector_error_model_text(approximate_disjoint_errors=True)",
    ref=S + PC + "assert stim.main(command_line_args=['analyze_errors', '--in', 'c.stim', '--out', 'm.dem', "
                 "'--approximate_disjoint_errors']) == 0\nout = open('m.dem').read().split()[0]",
    code="from sdim import Circuit\nfrom sdim.magic import detector_error_model_text\nc = Circuit(1, q)\n"
         "c.add_gate('RESET', 0)\nc.add_gate('N1', 0, pauli_probs={'X': 0.1, 'XZ': 0.2, 'Z': 0.3})\n"
         "c.add_gate('M', 0)\nc.add_gate('DETECTOR', expr='rec[0]')\n"
         "out = detector_error_model_text(c, approximate_disjoint_errors=True).split()[0]",
    note="Python only (python -m sdim analyze_errors has no such flag), a bool with no probability threshold.")

GAUGE = "open('c.stim', 'w').write('R 0\\nH 0\\nCX 0 1\\nM 0 1\\nDETECTOR rec[-1]\\nDETECTOR rec[-2]\\n')\n"
missing(C + "analyze_errors.--allow_gauge_detectors", 2, "M", "Accept detectors that are random without noise and "
        "add the gauge mechanism (uniform over Z_q) instead of refusing.",
        S + GAUGE + "assert stim.main(command_line_args=['analyze_errors', '--in', 'c.stim', '--out', 'm.dem', "
                    "'--allow_gauge_detectors']) == 0\nout = open('m.dem').read()",
        code="from sdim.__main__ import main\n" + GAUGE +
             "assert main(['analyze_errors', '--in', 'c.stim', '--out', 'm.dem', '--dimension', str(q)]) == 0\nout = 1")

SURF = ("stim.Circuit.generated('surface_code:rotated_memory_z', distance=3, rounds=2, "
        "after_clifford_depolarization=0.001).to_file('c.stim')\n")


def dem_flag(flag, use, work, note, task="none", setup=SURF, show="'^' in open('m.dem').read()", extra=()):
    args = ["analyze_errors", "--in", "c.stim", "--out", "m.dem", *extra, "--" + flag]
    missing(C + "analyze_errors.--" + flag, use, work, note,
            S + setup + f"assert stim.main(command_line_args={args!r}) == 0\nout = {show}",
            code="from sdim.__main__ import main\nopen('c.stim', 'w').write('R 0\\nM 0\\nDETECTOR rec[-1]\\n')\n"
                 f"assert main({args!r} + ['--dimension', str(q)]) == 0\nout = 1", task=task)


dem_flag("decompose_errors", 3, "L", "Split hyperedge errors into graphlike parts joined by '^', which matching "
         "decoders need (at q > 2: parts with at most two detectors each).")
dem_flag("ignore_decomposition_failures", 2, "S", "Keep errors that cannot be decomposed instead of failing.",
         extra=("--decompose_errors",))
dem_flag("block_decompose_from_introducing_remnant_edges", 1, "S", "Forbid decompositions that need new edges.",
         extra=("--decompose_errors",))
dem_flag("fold_loops", 2, "L", "Write repeat blocks in the model for circuits with REPEAT.", task="loops kept folded",
         setup="open('c.stim', 'w').write('R 0\\nREPEAT 100 {\\n X_ERROR(0.1) 0\\n MR 0\\n DETECTOR rec[-1]\\n}\\n')\n",
         show="'repeat' in open('m.dem').read()")

# -- convert: sdim has no format converter

CONV = ["convert", "--in", "a.01", "--in_format", "01", "--out", "b.txt", "--out_format", "dets",
        "--num_measurements", "3", "--types", "M"]
CONV_REF = S + ("open('a.01', 'w').write('101\\n')\n"
                f"assert stim.main(command_line_args={CONV!r}) == 0\nout = open('b.txt').read()")
CONV_SDIM = ("from sdim.__main__ import main\nopen('a.01', 'w').write('101\\n')\n"
             f"assert main({CONV!r}) == 0\nout = open('b.txt').read()")
BITS = ("open('a.01', 'w').write('1010\\n')\n"
        "assert stim.main(command_line_args=['convert', '--in', 'a.01', '--in_format', '01', '--out', 'b.r8', "
        "'--out_format', 'r8', '--bits_per_shot', '4']) == 0\nout = list(open('b.r8', 'rb').read())")
missing(C + "convert", 2, "S", "Convert shot data files between formats (residues mod q in text forms).", CONV_REF,
        code=CONV_SDIM)
TYPED = ["convert", "--in", "a.dets", "--in_format", "dets", "--out", "b.01", "--out_format", "01",
         "--num_detectors", "2", "--num_observables", "1", "--obs_out", "o.01", "--obs_out_format", "01"]
TYPED_REF = S + ("open('a.dets', 'w').write('shot D1 L0\\n')\n"
                 f"assert stim.main(command_line_args={TYPED!r}) == 0\n"
                 "out = [open('b.01').read(), open('o.01').read()]")
DEMFILE = "open('m.dem', 'w').write('error(0.1) D0 D1 L0\\n')\n"
for flag, ref in (
        ("--bits_per_shot", S + BITS),
        ("--circuit", S + "open('c.stim', 'w').write('M 0 1 2\\n')\nopen('a.01', 'w').write('101\\n')\n"
                      "assert stim.main(command_line_args=['convert', '--circuit', 'c.stim', '--types', 'M', '--in', "
                      "'a.01', '--in_format', '01', '--out', 'b.dets', '--out_format', 'dets']) == 0\nout = open('b.dets').read()"),
        ("--in", CONV_REF), ("--in_format", CONV_REF), ("--num_measurements", CONV_REF), ("--out", CONV_REF),
        ("--out_format", CONV_REF), ("--types", CONV_REF), ("--num_detectors", TYPED_REF),
        ("--num_observables", TYPED_REF), ("--obs_out", TYPED_REF), ("--obs_out_format", TYPED_REF)):
    missing(C + "convert." + flag, 1, "S", f"Part of the missing convert command ({flag}).", ref,
            code=CONV_SDIM)

# -- m2d

M2D = ["m2d", "--in", "m.01", "--in_format", "01", "--circuit", "c.stim", "--out", "d.01", "--out_format", "01"]
M2D_SET = ("open('c.stim', 'w').write('X 0\\nM 0\\nDETECTOR rec[-1]\\nOBSERVABLE_INCLUDE(0) rec[-1]\\n')\n"
           "open('m.01', 'w').write('0\\n1\\n')\n")


def m2d_ref(extra, show="open('d.01').read()", setup=M2D_SET):
    return S + setup + f"assert stim.main(command_line_args={M2D + extra!r}) == 0\nout = {show}"


M2D_SDIM = "from sdim.__main__ import main\n" + M2D_SET + f"assert main({M2D!r}) == 0\nout = open('d.01').read()"
SWEEP_SET = ("open('c.stim', 'w').write('CX sweep[0] 0\\nM 0\\nDETECTOR rec[-1]\\n')\n"
             "open('m.01', 'w').write('1\\n')\nopen('w.01', 'w').write('1\\n')\n")
missing(C + "m2d", 2, "M", "Turn a file of measurement records into detection events and observable flips using "
        "a circuit (mod q), for data from hardware or another sampler.", m2d_ref([]), code=M2D_SDIM)
for flag, ref, use in (
        ("--append_observables", m2d_ref(["--append_observables"]), 1),
        ("--circuit", m2d_ref([]), 2),
        ("--in", m2d_ref([]), 2),
        ("--in_format", m2d_ref([]), 1),
        ("--obs_out", m2d_ref(["--obs_out", "o.01"], "open('o.01').read()"), 2),
        ("--obs_out_format", m2d_ref(["--obs_out", "o.01", "--obs_out_format", "dets"], "open('o.01').read()"), 1),
        ("--out", m2d_ref([]), 2),
        ("--out_format", m2d_ref([]), 1),
        ("--ran_without_feedback", m2d_ref(["--ran_without_feedback"]), 1),
        ("--skip_reference_sample", m2d_ref(["--skip_reference_sample"]), 1),
        ("--sweep", m2d_ref(["--sweep", "w.01"], setup=SWEEP_SET), 1),
        ("--sweep_format", m2d_ref(["--sweep", "w.01", "--sweep_format", "01"], setup=SWEEP_SET), 1)):
    missing(C + "m2d." + flag, use, "S", f"Part of the missing m2d command ({flag}).", ref, code=M2D_SDIM)

# -- sample

SAMPLE_REF = S + ("open('c.stim', 'w').write('X 0\\nM 0 1\\n')\n"
                  "assert stim.main(command_line_args=['sample', '--in', 'c.stim', '--shots', '3', '--out', 's.01']) "
                  "== 0\nout = open('s.01').read()")
SAMPLE = ("from sdim import Program\nfrom sdim.stim_io import read_stim\n"
          "open('c.stim', 'w').write('X 0\\nM 0 1\\n')\n"
          "rows = Program(read_stim('c.stim', q)).sample_measurements({n})\n")
ROWS = "out = ''.join(''.join(str(v) for v in r) + '\\n' for r in rows.tolist())"
NO_CLI = "No sample verb in python -m sdim; "
add(C + "sample", DIFF, sdim="Program(read_stim(path, q)).sample_measurements", ref=SAMPLE_REF,
    code=SAMPLE.format(n=3) + ROWS,
    note=NO_CLI + "read the file and call sample_measurements in Python, then write the array yourself. No --seed, "
         "--out_format or --skip_reference_sample equivalents as options.",
    test="tests/test_frame_arrays.py::test_random_programs_match_simulate", grid="measure_sample")
for flag, what in (("--in", "read_stim(path, q) or read_circuit(path)"),
                   ("--shots", "the shots argument of sample_measurements")):
    add(C + "sample." + flag, DIFF, sdim=what, ref=SAMPLE_REF, code=SAMPLE.format(n=3) + ROWS,
        note=NO_CLI + f"only {what} in Python.")
add(C + "sample.--seed", DIFF, sdim="random.seed and np.random.seed",
    ref=S + "open('c.stim', 'w').write('H 0 1 2 3 4 5 6 7\\nM 0 1 2 3 4 5 6 7\\n')\n"
            "def run(n):\n    assert stim.main(command_line_args=['sample', '--in', 'c.stim', '--shots', '4', "
            "'--seed', '5', '--out', n]) == 0\n    return open(n).read()\nout = run('a') == run('b')",
    code="import random\nimport numpy as np\nfrom sdim import Circuit, Program\n"
         "def run():\n    random.seed(5); np.random.seed(5)\n    c = Circuit(8, q)\n"
         "    c.add_gate('H', list(range(8))); c.add_gate('M', list(range(8)))\n"
         "    return Program(c).sample_measurements(4).tolist()\nout = run() == run()",
    note=NO_CLI + "Python seeds the two global generators; no seed argument.")
for flag, ref in (("--out", SAMPLE_REF),
                  ("--out_format", SAMPLE_REF.replace("'s.01']", "'s.01', '--out_format', 'dets']"))):
    missing(C + "sample." + flag, 2, "S", "Write measurement records (residues mod q) to a file in a chosen "
            "format; sdim returns arrays and writes only detector data from the command line.", ref,
            code="from sdim.__main__ import main\nopen('c.stim', 'w').write('X 0\\nM 0 1\\n')\n"
                 "assert main(['sample', '--in', 'c.stim', '--shots', '3', '--out', 's.01', '--dimension', str(q)]) "
                 "== 0\nout = 1")
unwanted(C + "sample.--skip_loop_folding", "Turns off Stim's loop folding; sdim unrolls REPEAT and folds nothing, so "
         "there is nothing to turn off.",
         SAMPLE_REF.replace("'s.01']", "'s.01', '--skip_loop_folding']"))
missing(C + "sample.--skip_reference_sample", 1, "S", "Skip the noiseless reference shot and report flips relative "
        "to it (cheap for large circuits); sample_measurements always runs it.",
        SAMPLE_REF.replace("'s.01']", "'s.01', '--skip_reference_sample']"),
        code=SAMPLE.format(n=3).replace("sample_measurements(3)", "sample_measurements(3, skip_reference_sample=True)")
        + ROWS)

# -- sample_dem

SD_SET = "open('m.dem', 'w').write('error(1) D0 L0\\nerror(0) D1\\n')\n"
SD = ["sample_dem", "--in", "m.dem", "--shots", "2", "--out", "d.01"]


def sd_ref(extra, show="open('d.01').read()", setup=SD_SET):
    return S + setup + f"assert stim.main(command_line_args={SD + extra!r}) == 0\nout = {show}"


SD_SDIM = """from sdim.dem import DetectorErrorModel, ErrorMechanism
DetectorErrorModel(q, 2, 1, [ErrorMechanism(1.0, [{0: 1, 2: 1}])]).write_to_file('m.qdem')
model = DetectorErrorModel.read_from_file('m.qdem')
det, obs, fired = model.compile_sampler(seed=5).sample(64, return_fired=True)
"""
SD_NOTE = "No sample_dem verb; DetectorErrorModel.read_from_file (or read_xdem at q = 2) and its sampler in Python. "
for flag, ref, code, note in (
        ("", sd_ref([]), "out = [int((det != 0).any()), list(det.shape)]", "Files are read in sdim's .qdem form."),
        (".--in", sd_ref([]), "out = [model.num_detectors, model.num_observables]", "Reads .qdem (every q) or "
                                                                                    "Stim DEM text (q = 2)."),
        (".--shots", sd_ref([]), "out = len(det)", "The shots argument."),
        (".--seed", sd_ref(["--seed", "5"]), "out = (det == model.compile_sampler(seed=5).sample(64)[0]).all().item()",
         "seed= of compile_sampler."),
        (".--obs_out", sd_ref(["--obs_out", "o.01"], "open('o.01').read()"), "out = obs[:2].tolist()",
         "The observables are returned as an array, not written."),
        (".--err_out", sd_ref(["--err_out", "e.01"], "open('e.01').read()"),
         "out = fired.mechanism_index[:2].tolist()",
         "return_fired=True gives the fired mechanisms and their coefficients as arrays, not a file."),
        (".--replay_err_in",
         S + SD_SET + "open('e.01', 'w').write('01\\n')\nassert stim.main(command_line_args=['sample_dem', '--in', "
                      "'m.dem', '--shots', '1', '--out', 'd.01', '--replay_err_in', 'e.01']) == 0\n"
                      "out = open('d.01').read()",
         "r_det, r_obs = model.apply_fired(fired)\nout = bool((r_det == det).all())",
         "model.apply_fired replays fired lists held in memory; no file form.")):
    add(C + "sample_dem" + flag, DIFF, sdim="DetectorErrorModel.read_from_file(...).compile_sampler", ref=ref,
        code=SD_SDIM + code, note=SD_NOTE + note,
        test="tests/test_dem_tables.py::test_round_trip_of_compiled_models" if flag in ("", ".--in") else "none",
        grid="dem_sample" if not flag else "none")

SD_CLI = ("from sdim.__main__ import main\n" + SD_SET + f"assert main({SD!r}) == 0\nout = open('d.01').read()")
for flag, ref, use in (
        ("--out", sd_ref([]), 2),
        ("--out_format", sd_ref(["--out_format", "dets"]), 1),
        ("--obs_out_format", sd_ref(["--obs_out", "o.01", "--obs_out_format", "dets"], "open('o.01').read()"), 1),
        ("--err_out_format", sd_ref(["--err_out", "e.01", "--err_out_format", "hits"], "open('e.01').read()"), 1),
        ("--replay_err_in_format",
         S + SD_SET + "open('e.01', 'w').write('1\\n')\nassert stim.main(command_line_args=['sample_dem', '--in', "
                      "'m.dem', '--shots', '1', '--out', 'd.01', '--replay_err_in', 'e.01', "
                      "'--replay_err_in_format', 'hits']) == 0\nout = open('d.01').read()", 1)):
    missing(C + "sample_dem." + flag, use, "S", f"File output/input of sample_dem ({flag}); sdim returns arrays "
            "and has no file writer for DEM samples.", ref, code=SD_CLI)
# -- diagram

DG = ["diagram", "--in", "c.stim", "--type", "timeline-text", "--out", "g.txt"]
DG_SET = "open('c.stim', 'w').write('H 0\\nCX 0 1\\nM 0 1\\n')\n"
DG_REF = S + DG_SET + f"assert stim.main(command_line_args={DG!r}) == 0\nout = open('g.txt', encoding='utf-8').read()"
DG_SDIM = ("from sdim import circuit_to_cirq_circuit\nfrom sdim.stim_io import read_stim\n" + DG_SET +
           "text = str(circuit_to_cirq_circuit(read_stim('c.stim', q), measurement=True))\n"
           "open('g.txt', 'w', encoding='utf-8').write(text)\nout = open('g.txt', encoding='utf-8').read()")
for flag, note in (("", "Only a text timeline through cirq, without noise or annotations."),
                   (".--type", "Only the equivalent of timeline-text; no other type."),
                   (".--in", "read_stim in Python."), (".--out", "Write the string yourself.")):
    add(C + "diagram" + flag, DIFF, sdim="circuit_to_cirq_circuit(read_stim(path, q))", ref=DG_REF, code=DG_SDIM,
        note="No diagram verb in python -m sdim. " + note, task="error search, regions and flows")

DG_GEN = ("stim.Circuit.generated('repetition_code:memory', distance=3, rounds=2, "
          "before_round_data_depolarization=0.01).to_file('c.stim')\n")
DG_CLI = ("from sdim.__main__ import main\n" + DG_SET + f"assert main({DG!r}) == 0\nout = 1")
for flag, extra, type_, use, note in (
        ("--filter_coords", ["--filter_coords", "D0"], "detslice-svg", 1, "Show only chosen detectors."),
        ("--tick", ["--tick", "1"], "detslice-svg", 2, "Draw one tick or a tick range."),
        ("--remove_noise", ["--remove_noise"], "timeline-text", 1, "Draw without noise (cirq export always drops "
                                                                  "noise and cannot keep it).")):
    args = ["diagram", "--in", "c.stim", "--type", type_, "--out", "g.txt", *extra]
    missing(C + "diagram." + flag, use, "S", note,
            S + DG_GEN + f"assert stim.main(command_line_args={args!r}) == 0\nout = open('g.txt', encoding='utf-8')"
                         ".read()[:30]", code=DG_CLI, task="error search, regions and flows")
# -- explain_errors

EE = ["explain_errors", "--in", "c.stim", "--out", "e.txt"]
EE_SET = ("open('c.stim', 'w').write('X_ERROR(0.125) 0\\nZ_ERROR(0.1) 0\\nX_ERROR(0.1) 0\\nM 0\\n"
          "DETECTOR rec[-1]\\n')\n")


def ee_ref(extra, setup=EE_SET):
    return S + setup + f"assert stim.main(command_line_args={EE + extra!r}) == 0\nout = open('e.txt').read()[:200]"


EE_SDIM = ("from sdim.__main__ import main\n" + EE_SET +
           "assert main(['analyze_errors', '--in', 'c.stim', '--format', 'qxdem', '--out', 'e.txt', '--dimension', "
           "str(q)]) == 0\nout = [x.split('#')[1].strip() for x in open('e.txt').read().splitlines() "
           "if x.startswith('ERROR') and '#' in x]")
for flag, note in (("", "Only the noise gates' names per DEM line."), (".--in", "The circuit file."),
                   (".--out", "The output file.")):
    add(C + "explain_errors" + flag, DIFF, sdim="python -m sdim analyze_errors --format qxdem", ref=ee_ref([]),
        code=EE_SDIM,
        note="No explain_errors verb. analyze_errors --format qxdem writes each error line with a comment naming "
             "its noise gates (name, instruction index, qudit); no ticks, coordinates, flipped Paulis or loop "
             "stack. " + note)
for flag, extra, setup, use, note in (
        ("--dem_filter", ["--dem_filter", "f.dem"], EE_SET + "open('f.dem', 'w').write('error(1) D0\\n')\n", 2,
         "Explain only the errors listed in a DEM file."),
        ("--single", ["--single"], EE_SET, 1, "One representative circuit location per error.")):
    missing(C + "explain_errors." + flag, use, "S", note, ee_ref(extra, setup),
            code="from sdim.__main__ import main\n" + setup +
                 f"assert main({['analyze_errors', '--in', 'c.stim', '--format', 'qxdem', *extra]!r}) == 0\nout = 1")

# -- gen

G_REF = S + ("assert stim.main(command_line_args=['gen', '--code', 'surface_code', '--task', 'rotated_memory_z', "
             "'--distance', '3', '--rounds', '3', '--out', 'g.stim']) == 0\n"
             "c = stim.Circuit.from_file('g.stim')\nout = [c.num_detectors, c.num_observables]")
G_SDIM = ("from sdim import read_circuit, write_circuit\nfrom sdim.dem import DetectorErrorModel\n"
          "from sdim.examples import surface_memory_t_layer\n"
          "write_circuit(surface_memory_t_layer(q, distance=3, rounds=3, clifford=True), 'g.chp', directory='.')\n"
          "d = DetectorErrorModel.from_circuit(read_circuit('g.chp'))\nout = [d.num_detectors, d.num_observables]")
for flag, note in (("", "One circuit family (rotated surface code Z memory)."),
                   (".--code", "surface_code only, chosen by calling the builder."),
                   (".--task", "rotated_memory_z only."),
                   (".--distance", "distance= (odd, at least 3)."), (".--rounds", "rounds= (at least 2)."),
                   (".--out", "write_circuit writes .chp, not Stim text (to_stim works at q = 2).")):
    add(C + "gen" + flag, DIFF, sdim="sdim.examples.surface_memory_t_layer + write_circuit", ref=G_REF, code=G_SDIM,
        note="No gen verb; a Python builder. " + note)
for flag, use in (("after_clifford_depolarization", 3), ("after_reset_flip_probability", 2),
                  ("before_measure_flip_probability", 2), ("before_round_data_depolarization", 2)):
    missing(C + "gen.--" + flag, use, "S", "A separate noise strength of this kind in the circuit builder; "
            "sdim.examples has one p for all noise.",
            S + "assert stim.main(command_line_args=['gen', '--code', 'repetition_code', '--task', 'memory', "
                f"'--distance', '3', '--rounds', '2', '--{flag}', '0.01', '--out', 'g.stim']) == 0\n"
                "out = '0.01' in open('g.stim').read()",
            code="from sdim.examples import surface_memory_t_layer\n"
                 f"out = str(surface_memory_t_layer(q, clifford=True, {flag}=0.01))")

# -- help and repl

add(C + "help", DIFF, sdim="python -m sdim --help",
    ref="import subprocess, sys\nr = subprocess.run([sys.executable, '-c', \"import stim; "
        "stim.main(command_line_args=['help'])\"], capture_output=True, text=True)\nout = 'detect' in r.stdout",
    code="import subprocess, sys\nr = subprocess.run([sys.executable, '-m', 'sdim', '--help'], capture_output=True, "
         "text=True)\nout = 'detect' in r.stdout",
    note="argparse help of two verbs (--help); no help topics for gates, formats or flags.",
    q="help text does not depend on the dimension")

add(C + "repl", DIFF, sdim="Python prompt with Program.apply_gate",
    ref="import subprocess, sys\nr = subprocess.run([sys.executable, '-c', \"import stim; "
        "stim.main(command_line_args=['repl'])\"], input='X 0\\nM 0\\n', capture_output=True, text=True)\n"
        "out = r.stdout.split()",
    code="from sdim import Circuit, Program\nc = Circuit(1, q); c.add_gate('X', 0); c.add_gate('M', 0)\n"
         "p = Program(Circuit(1, q))\nr = [p.apply_gate(op) for op in c.operations]\n"
         "out = [str(r[-1].measurement_value)]",
    note="No command that reads circuit lines and prints records; gates are applied one at a time from Python.",
    grid="one_shot")
