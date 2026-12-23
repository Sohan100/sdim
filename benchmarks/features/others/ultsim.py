"""
ultsim's public names, at commit bd94cf3bca7cc99a901e1ce87ffa7eef307deae3 (MIT), and what sdim has.

The names and signatures come from its built package and README, the descriptions are ours.  ultsim is
not on PyPI, and these rows are judged from that list, not run against ultsim.  Each row is
(names, state, sdim name, test, q, work, note), with the states of state.py.
"""

PRIME = "every prime"
NA = "not applicable"


def row(names, state, sdim="none", test="none", q=NA, work="none", note=""):
    return [(name, state, sdim, test, q, work, note) for name in names.split()]


SIM = "Pauli strings and symbolic outcomes, assigned"
ROWS = [
    *row("Circuit(n) .h .s .x .z .cx .cz .swap .append", "has", "sdim.Circuit.add_gate",
         "tests/test_circuit.py::test_qudit_swap_computational_basis", PRIME, note="One name for every gate."),
    *row(".sdg", "has", "add_gate('P_INV')", "tests/test_stim_io.py", PRIME, note="Other name."),
    *row(".y", "partly", "sdim.stim_io.from_stim('Y 0')", "tests/test_stim_io.py", "q=2 only", "S",
         "No Y gate by name in Circuit."),
    *row(".measure", "has", "add_gate('M'), ExtendedTableau.measure", "tests/test_circuit.py", PRIME,
         note="Returns a MeasurementResult, not an int."),
    *row(".reset", "partly", "add_gate('RESET')", "tests/test_circuit.py", PRIME, "S",
         "Reset in a circuit returns no outcome."),
    *row(".cpauli", "partly", "a record control such as add_gate('CNOT', 'rec[-1]', q), run by sdim.magic",
         "tests/test_stim_io.py::test_xtim_gates_and_feedback_round_trip", PRIME, "M",
         "Program and the DEM refuse it."),
    *row(".extend", "has", "Circuit.__iadd__", "tests/test_program_api.py", PRIME, note="c += d."),
    *row(".copy", "has", "Circuit.copy", "tests/test_program_api.py", PRIME,
         note="Instruction parameters are shared, unlike a new circuit."),
    *row(".operations .to_instructions", "has", "Circuit.operations", "tests/test_circuit_io.py", PRIME),
    *row(".num_gates", "has", "len(Circuit.operations)", "tests/test_circuit_io.py", PRIME),
    *row("Circuit.from_instructions", "has", "add_gate in a loop", "tests/test_circuit.py", PRIME),
    *row(".inverse .layers .depth .is_unitary .expand_to_generators .ops_array .pauli_arrays", "missing",
         work="S", note="Circuit utilities."),
    *row("Circuit.random", "partly", "sdim.random_circuit.generate_random_clifford_circuit",
         "tests/test_cleanup.py::test_random_circuits_place_swap_and_n2_on_two_qudits", PRIME, "S",
         "No measurement or correction probability."),
    *row("Circuit.random_stream conjugate_random", "missing", work="M", note="Gates made on the fly."),
    *row("Circuit.from_stim .to_stim", "partly", "sdim.stim_io.from_stim, to_stim", "tests/test_stim_io.py",
         "text at every prime, to_stim at q=2", "S", "Text, not stim.Circuit objects."),
    *row("Circuit.from_qiskit .to_qiskit .from_qiskit(p) .to_qiskit .to_qiskit_label", "missing", work="M",
         note="sdim converts to Cirq only."),
    *row("simulate", "partly", "Program(c).simulate()", "tests/test_circuit.py", PRIME,
         "L", "Outcomes are drawn. No symbolic run. " + SIM + "."),
    *row(".outcomes .values .num_measurements .num_random", "partly", "the MeasurementResult list",
         "tests/test_circuit.py", PRIME, "S", "deterministic and measurement_value on each result."),
    *row(".sample", "has", "Program.sample_measurements", "tests/test_frame_arrays.py", PRIME,
         note="Drawn by the frame simulator, not from a record."),
    *row(".evaluate .symbolic .record MeasurementRecord .expression .parity_symbols", "missing", work="L",
         note="Outcomes as formulas. " + SIM + "."),
    *row(".detectors .detector", "missing", work="M",
         note="Detectors found without annotations. Assigned to no one."),
    *row("PauliString .from_codes .identity .single .letters .sign .support .weight .is_hermitian .commutes_with "
         ".to_label pauli pauli_product commutation_index", "missing", work="M", note=SIM + "."),
    *row("conjugate conjugate_many PauliRows .from_paulis .apply .apply_gate .to_paulis .to_arrays",
         "missing", work="M", note="Pauli strings through a circuit."),
    *row("stabilizer_generators parent_hamiltonian", "partly", "ExtendedTableau.x_block, z_block",
         "tests/test_circuit.py", PRIME, "S", "Read from the tableau of a Program, with no string type."),
    *row("expectation .expectation .probability", "missing", work="M", note="Expectation values."),
    *row("StabilizerConfiguration .run", "has", "sdim.Program", "tests/test_circuit.py", PRIME),
    *row(".apply_pauli_correction", "partly", "Program.apply_gate", "tests/test_program_api.py", PRIME, "S",
         "The caller reads the outcome first."),
    *row(".row .destabilizer .stabilizer .stabilizers .destabilizers", "partly",
         "ExtendedTableau blocks, destab_tableau", "tests/test_circuit.py", PRIME, "S", "Arrays, not strings."),
    *row(".is_proper .adjoint_row .adjoint_symbols .tau_mask .row_symbols .row_with_outcomes .rows", "missing",
         work="M", note="Rows in the Heisenberg picture with outcome symbols."),
    *row("HeisenbergDiagram .normal_form .rewrite .draw RewriteStep RewriteResult .total_rewrites .report "
         "TABLE1 RULES GENERATOR_DECOMPOSITION", "not wanted",
         note="The rewrite rules of ultsim's paper, shown step by step. Not a use of a simulator."),
    *row("Operation", "has", "sdim.circuit.CircuitInstruction", "tests/test_circuit_io.py", PRIME),
    *row("set_threads get_threads", "partly", "NUMBA_NUM_THREADS", q=PRIME, work="S",
         note="An environment variable, no call."),
    *row("BACKEND set_backend", "partly", "SDIM_NO_NATIVE=1", "tests/test_jit_modes.py", PRIME,
         note="An environment variable, no call."),
    *row("build_kernels build_extension", "not wanted", note="sdim ships compiled wheels."),
]
