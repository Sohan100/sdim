"""What sdim has for each public name of pymatching, quickqudits, clifft, tsim and lagsim.

RULES = [(tool, regex_on_id, state, sdim_name, note), ...]; the first match wins.
state is "has", "partly", "missing" or "not wanted"; sdim_name is "none" when there is none.
Names under shepherd are in the companion package shepherd/, not installed with sdim.
"""
RULES = []


def rule(tool, pattern, state, name, note):
    """One rule for the ids <tool>.<pattern>, matched in full."""
    RULES.append((tool, rf"^{tool}\.(?:{pattern})$", state, name, note))


DEM = "sdim.dem.DetectorErrorModel"
CDEM = "sdim.dem.CompiledDemSampler"
CIRC = "sdim.Circuit"
OPS = "sdim.Circuit.operations"
ADD = "sdim.Circuit.add_gate"
STIM = "sdim.stim_io.from_stim"
PROG = "sdim.Program"
MEAS = "sdim.Program.sample_measurements"
CIRQ = "sdim.circuit_io.circuit_to_cirq_circuit"
SV = "sdim.circuit_io.cirq_statevector_from_circuit"
MSAMP = "sdim.magic.MagicSampler"
MDEM = "sdim.magic.MagicDetectorErrorModel"
NOISE = "shepherd.noise_model.NoiseModel"
UF = "shepherd.decoders.union_find.QuditUnionFindDecoder"
CUF = "shepherd.decoders.union_find.CompiledUnionFind"
PM_MOD = "shepherd.decoders.pymatching_binarized_qudit_syndromes"
PM = PM_MOD + ".MatchingDecoder"
CPM = PM_MOD + ".CompiledMatchingDecoder"
UNITARY = "sdim.unitary"

# ---------------------------------------------------------------- gates and instructions
# One table for clifft.GateType, tsim.core.instructions and quickqudits' gate names.
# name -> (state, sdim name, note)
STIM_HAS = "read from Stim text and run as sdim gates (equal up to global phase)"
GATES = {}


def gate(names, state, name, note):
    for n in names.split():
        GATES[n] = (state, name, note)


gate("i ii", "has", ADD, "identity")
gate("x z", "has", ADD, "X and Z gates")
gate("y", "partly", STIM, "no Y gate: read from Stim as X then Z, which differs by a phase")
gate("h", "has", ADD, "H gate")
gate("s s_dag", "has", ADD, "P and P_INV (alias S)")
gate("cx cnot cz swap", "has", ADD, "CNOT, CZ, SWAP")
gate("t t_dag", "has", ADD, "T and T_INV, sampled by sdim.magic")
gate("ch", "has", ADD, "CH, sampled by sdim.magic")
gate("ccz", "has", ADD, "CCZ, sampled by sdim.magic")
gate("spp spp_dag tpp tpp_dag", "has", ADD, "Pauli-product gates, sampled by sdim.magic")
gate("h_xy h_yz h_nxy h_nxz h_nyz sqrt_x sqrt_x_dag sqrt_y sqrt_y_dag c_xyz c_zyx c_nxyz c_nzyx "
     "c_xnyz c_xynz c_znyx c_zynx iswap iswap_dag cxswap swapcx czswap swapcz cy xcx xcy xcz ycx ycy ycz "
     "sqrt_xx sqrt_xx_dag sqrt_yy sqrt_yy_dag sqrt_zz sqrt_zz_dag", "has", STIM, STIM_HAS)
gate("m mx", "has", ADD, "M and M_X")
gate("r", "has", ADD, "RESET")
gate("my mr mrx mry rx ry", "has", STIM, "read from Stim text as basis changes, M and RESET")
gate("mxx myy mzz mpp", "partly", STIM, "read from Stim text through an added ancilla; no native product measurement")
gate("mpad", "partly", STIM, "read from Stim text through an added ancilla; no padding record gate")
gate("tick", "has", ADD, "TICK")
gate("detector", "has", ADD, "DETECTOR")
gate("observable_include", "partly", ADD, "LOGICAL_OBSERVABLE over records; Pauli targets are refused")
gate("x_error z_error depolarize1 pauli_channel_1", "has", ADD, "N1 with noise_channel or pauli_probs")
gate("depolarize2 pauli_channel_2", "has", ADD, "N2 with prob or pauli_probs")
gate("y_error", "has", STIM, "read from Stim as N1 between basis changes")
gate("correlated_error else_correlated_error", "partly", STIM,
     "chains on one or two qubits become N1/N2; no general multi-qudit correlated error gate")
gate("i_error ii_error", "has", STIM, "accepted and dropped (no effect)")
gate("depolarize3 pauli_channel_3", "missing", "none", "no three-qudit noise channel")
gate("heralded_erase heralded_pauli_channel_1", "missing", "none", "no heralded noise; from_stim refuses it")
gate("readout_noise", "partly", STIM, "Stim M(p) is read as noise on an ancilla copy; no record-flip gate")
gate("leakage level_transition leakage_interaction herald_leakage_event loss loss_interaction herald_loss_event",
     "missing", "none", "no leakage or loss levels")
gate("exp_val", "partly", "sdim.magic.expectation_model",
     "exact Pauli expectations by a Python call, not a circuit instruction; limited at q=2")
gate("cspp cspp_dag", "missing", "none", "no controlled Pauli-product phase gate")
gate("ccx", "partly", ADD, "no CCX gate; H, CCZ, H_INV on the target does it")
gate("r_x r_y r_z r_xx r_yy r_zz r_pauli u3 cr_pauli", "missing", "none",
     "no arbitrary-angle rotations; non-Clifford gates are the T family")

# clifft.GateType members that are not gates
rule("clifft", r"GateType\.(?:CONTROL_TABLE|UNKNOWN|__repr__|__str__)", "not wanted", "none",
     "parser placeholder or dunder of clifft's enum")
rule("clifft", r"GateType\.(?:MCONTROL|MPARITY)", "partly", ADD,
     "clifft-internal op: records controlling Paulis (FEEDBACK) and record parities (DETECTOR) exist")
rule("clifft", r"GateType", "partly", ADD, "gate name list: sdim.gatedata holds sdim's")
for _g, _v in GATES.items():
    if _g not in ("cnot", "tick", "detector", "observable_include", "correlated_error", "else_correlated_error",
                  "i_error", "ii_error", "depolarize3", "pauli_channel_3", "readout_noise", "leakage",
                  "level_transition", "leakage_interaction", "herald_leakage_event", "loss", "loss_interaction",
                  "herald_loss_event", "exp_val", "cspp", "cspp_dag", "ccx", "r_xx", "r_yy", "r_zz", "cr_pauli",
                  "cx", "ch", "ccz", "spp_dag", "tpp_dag"):
        rule("tsim", rf"core\.instructions\.{_g}", *_v)
    if _g == "cnot":
        rule("tsim", r"core\.instructions\.cnot", *_v)
    elif _g not in ("swapcz", "heralded_erase", "heralded_pauli_channel_1"):
        rule("clifft", rf"GateType\.{_g.upper()}", *_v)

rule("clifft", r".*\.__(?:repr|str|eq|getstate)__", "not wanted", "none", "dunder of a clifft object (printing, equality, pickling)")

# ---------------------------------------------------------------- pymatching
_t = "pymatching"
rule(_t, r"Matching", "partly", PM,
     "shepherd wraps PyMatching for a sdim DEM (values mod q, lifted); no graph object of sdim's own")
rule(_t, r"Matching\.__init__", "partly", PM, "built from a sdim DEM only, not from a matrix or graph")
rule(_t, r"Matching\.__repr__", "not wanted", "none", "repr of pymatching's object")
rule(_t, r"Matching\.(?:from_check_matrix|load_from_check_matrix)", "partly", DEM,
     "no check-matrix constructor: build ErrorMechanisms from the columns by hand, then decode")
rule(_t, r"Matching\.add_(?:boundary_)?edge", "partly", "sdim.dem.ErrorMechanism",
     "add a mechanism to the DEM; weight comes from its probability, not set directly")
rule(_t, r"Matching\.from_detector_error_model(?:_file)?", "partly", PM,
     "takes a sdim DEM (read_from_file); no stim DEM with ^ parts at q>2 and no enable_correlations")
rule(_t, r"Matching\.from_stim_circuit(?:_file)?", "partly", PM,
     "sdim.stim_io reads the circuit, then from_circuit and compile_decoder_for_dem; no correlated matching")
rule(_t, r"Matching\.(?:from_networkx|load_from_networkx|load_from_retworkx|load_from_rustworkx|"
         r"to_networkx|to_retworkx|to_rustworkx)", "missing", "none", "no graph import or export")
rule(_t, r"Matching\.draw", "missing", "none", "no matching-graph drawing")
rule(_t, r"Matching\.add_noise", "has", DEM + ".sample", "samples errors' syndromes and observables from the DEM")
rule(_t, r"Matching\.decode", "partly", CPM + ".decode_shots",
     "batch call only; no return_weight (soft output) and no enable_correlations")
rule(_t, r"Matching\.decode_batch", "partly", CPM + ".decode_shots",
     "predictions only: no return_weights, correlations or bit-packed rows; union_find is the qudit decoder")
rule(_t, r"Matching\.decode_to_edges_array", "partly", CPM + ".decode_shots_with_lines",
     "names the DEM lines behind each prediction rather than detector pairs")
rule(_t, r"Matching\.decode_to_matched_dets_(?:array|dict)", "missing", "none",
     "matched detector pairs are not returned")
rule(_t, r"Matching\.(?:edges|get_edge_data|get_boundary_edge_data|has_edge|has_boundary_edge|num_edges)",
     "partly", DEM + ".to_lines", "the DEM's line mechanisms can be inspected, not the matching graph's edges and weights")
rule(_t, r"Matching\.num_(?:detectors|nodes|fault_ids)", "has", DEM, "num_detectors and num_observables")
rule(_t, r"Matching\.(?:ensure_num_fault_ids|set_boundary_nodes|boundary)", "not wanted", "none",
     "bookkeeping of pymatching's graph; a sdim DEM states its sizes and has one boundary")
rule(_t, r"cli", "missing", "none", "no command that decodes a shot file (predict / count mistakes)")
rule(_t, r"set_seed", "has", DEM + ".compile_sampler", "seed argument of the samplers")
rule(_t, r"rand_float|randomize", "not wanted", "none", "pymatching's internal random numbers")

# ---------------------------------------------------------------- quickqudits
_t = "quickqudits"
rule(_t, r"CompositeTableau(?:\.measure|\.measure_all)?", "has", "sdim.WeylTableau",
     "composite-dimension tableau, run through Program")
rule(_t, r"CompositeTableau\.sample_measurements(?:_noisy_pf)?", "has", MEAS, "composite q included")
rule(_t, r"QuantumCircuit", "has", CIRC, "circuit container")
rule(_t, r"QuantumCircuit\.__init__", "has", CIRC, "Circuit(num_qudits, dimension)")
for _n, _g in [("CNOT|CX", "cx"), ("CZ", "cz"), ("H", "h"), ("I|Idag", "i"), ("M", "m"), ("S|Sdag", "s"),
               ("SWAP|SWAPdag", "swap"), ("X|Xdag", "x"), ("Z|Zdag", "z")]:
    rule(_t, rf"QuantumCircuit\.(?:{_n})", *GATES[_g])
rule(_t, r"QuantumCircuit\.(?:CNOTdag|CXdag|CZdag|Hdag)", "has", ADD, "CNOT_INV, CZ_INV, H_INV")
rule(_t, r"QuantumCircuit\.(?:Y|Ydag|W|Wdag)", "partly", ADD,
     "no Y or Weyl gate: repeat X and Z (a phase differs)")
rule(_t, r"QuantumCircuit\.(?:P|Pdag|GROUP)", "not wanted", "none",
     "placeholder boxes with no action (for drawing); not sdim's P gate")
rule(_t, r"QuantumCircuit\.__copy__|QuantumCircuit\.copy", "has", CIRC + ".copy", "copy")
rule(_t, r"QuantumCircuit\.(?:__getitem__|__iter__|__len__|ops)", "partly", OPS,
     "indexed through the operations list; Circuit itself is not a sequence")
rule(_t, r"QuantumCircuit\.__(?:repr|str)__", "has", CIRC, "text form")
rule(_t, r"QuantumCircuit\.add_noise_channel", "has", ADD, "N1 with prob or pauli_probs")
rule(_t, r"QuantumCircuit\.add_noise_(?:global|layer)|QuantumCircuit\.insert_noise_at_coords", "partly",
     NOISE + ".apply", "shepherd adds noise by gate type and idling, not at chosen columns")
rule(_t, r"QuantumCircuit\.(?:insert_noise_channel|replace_noise_channel)", "partly", OPS,
     "edit the operations list by index; no (qudit, column) coordinates")
rule(_t, r"QuantumCircuit\.clear_noise", "has", CIRC + ".without_noise", "returns a copy")
rule(_t, r"QuantumCircuit\.push_noise", "missing", "none", "no pass that moves noise to the start or end")
rule(_t, r"QuantumCircuit\.realize_noise", "missing", "none",
     "no call that returns the circuit with one sampled Pauli per noise gate")
rule(_t, r"QuantumCircuit\.append", "has", ADD, "append a gate")
rule(_t, r"QuantumCircuit\.compose", "has", CIRC + ".__add__", "c1 + c2 and +=")
rule(_t, r"QuantumCircuit\.compose_vertical", "missing", "none", "no side-by-side composition that relabels qudits")
rule(_t, r"QuantumCircuit\.(?:delete|delete_at_position|insert|insert_at_position|replace|replace_at_position|find)",
     "partly", OPS, "plain list operations on operations; no column scheduling")
rule(_t, r"QuantumCircuit\.depth", "missing", "none", "no depth or layer scheduling")
rule(_t, r"QuantumCircuit\.size", "partly", OPS, "len of the list, which counts measurements and annotations too")
rule(_t, r"QuantumCircuit\.draw", "partly", CIRQ, "cirq text diagram without noise or annotations")
rule(_t, r"QuantumCircuit\.execute", "partly", SV, "dense noiseless state from |0>; no initial state argument")
rule(_t, r"QuantumCircuit\.execute_density_matrix", "missing", "none", "no density-matrix simulation")
rule(_t, r"QuantumCircuit\.get_unitary", "partly", CIRQ, "cirq.unitary of the exported circuit; not a sdim call")
rule(_t, r"QuantumCircuit\.(?:measure|measure_all)", "has", ADD, "M on the listed qudits")
rule(_t, r"QuantumCircuit\.reverse", "missing", "none", "no circuit inverse")
rule(_t, r"QuantumCircuit\.sample", "partly", MEAS, "samples measurement records; no initial state vector")
rule(_t, r"QuantumCircuit\.change_dim|Tableau\.change_dim", "partly", CIRC + ".from_operation_list",
     "rebuild the circuit at another dimension; a tableau is not converted")

rule(_t, r"Tableau", "has", "sdim.ExtendedTableau", "stabilizer tableau (WeylTableau at composite q)")
rule(_t, r"Tableau\.(?:X|Z|tau_exp|get_row|__getitem__)", "partly", "sdim.ExtendedTableau",
     "x_block, z_block and phase_vector arrays; no row accessor")
rule(_t, r"Tableau\.__eq__", "missing", "none", "tableaus cannot be compared (== on the dataclass raises)")
rule(_t, r"Tableau\.(?:__init__|from_rows)", "partly", "sdim.ExtendedTableau",
     "constructor takes blocks, in sdim's prime-dimension form")
rule(_t, r"Tableau\.__(?:repr|str)__|Tableau\.(?:pretty|print_stabilizers)", "has",
     "sdim.ExtendedTableau.print_tableau", "text form of the tableau")
rule(_t, r"Tableau\.apply_circuit", "has", PROG + ".append_circuit", "Program holds the tableau")
rule(_t, r"Tableau\.apply_gate", "has", PROG + ".apply_gate", "one gate on the tableau")
rule(_t, r"Tableau\.clean_run", "not wanted", "none", "cache step of quickqudits' noisy sampler")
rule(_t, r"Tableau\.copy", "partly", "sdim.ExtendedTableau", "no copy method; copy.deepcopy works")
rule(_t, r"Tableau\.(?:d|n)", "has", "sdim.ExtendedTableau", "dimension and num_qudits")
rule(_t, r"Tableau\.(?:mod_d|mod_2d|full|normalize)", "not wanted", "none", "internal representation details")
rule(_t, r"Tableau\.enumerate_outcomes", "missing", "none", "no list of all possible outcomes of a state")
rule(_t, r"Tableau\.(?:full_state|zero_state)", "has", PROG, "a new Program starts in |0...0>")
rule(_t, r"Tableau\.(?:measure|measure_all)", "partly", PROG + ".simulate",
     "measures; a desired outcome cannot be forced")
rule(_t, r"Tableau\.measurement_kinds", "partly", "sdim.program.MeasurementResult",
     "deterministic flag after measuring; no query that leaves the state alone")
rule(_t, r"Tableau\.post_measure", "missing", "none", "no forced outcome or reduced tableau without the measured qudits")
rule(_t, r"Tableau\.random_tableau", "missing", "none", "no random tableau generator")
rule(_t, r"Tableau\.sample_measurements(?:_noise_push|_noisy_naive|_noisy_pf)?", "has", MEAS,
     "noisy sampling with the frame or tableau method")
rule(_t, r"Tableau\.to_probvector(?:_noise_push|_noisy_naive|_noisy_pf)?", "partly", MEAS,
     "histogram the samples; no probability-vector call")
rule(_t, r"Tableau\.to_probvector_exact", "partly", SV,
     "|amplitudes|^2 of the noiseless circuit's state; nothing from a tableau")
rule(_t, r"Tableau\.to_statevector", "partly", SV, "from the circuit, not from a tableau")
rule(_t, r"Tableau\.to_statevector_universal", "missing", "none", "no Choi state of a circuit")

rule(_t, r"backend\..*", "not wanted", "none", "quickqudits' own precision and backend switches")
rule(_t, r"gate_class\.Gate", "partly", "sdim.gatedata.Gate", "sdim's gate records; no user-defined matrix gates")
rule(_t, r"gate_class\.Gate\.__(?:copy|init|repr|str)__|gate_class\.Gate\.copy", "not wanted", "none",
     "user-defined matrix gates cannot run in a stabilizer simulator")
rule(_t, r"gate_class\.Gate\.(?:apply|apply_density)", "not wanted", "none",
     "statevector/density kernel of one gate; cirq does this for sdim's gates")
rule(_t, r"gate_class\.Gate\.matrix", "partly", UNITARY, "generate_*_matrix functions and cirq gates")
rule(_t, r"gate_class\.NoiseChannel(?:\.__init__)?", "has", ADD, "N1 and N2")
rule(_t, r"gate_class\.NoiseChannel\.apply_density", "missing", "none", "no density-matrix simulation")
for _n, _f in [("H", "generate_h_matrix"), ("I|I_dag", "generate_identity_matrix"), ("S", "generate_p_matrix"),
               ("X", "generate_x_matrix"), ("Z", "generate_z_matrix"), ("CNOT", "generate_cnot_matrix")]:
    rule(_t, rf"gates\.(?:{_n})", "has", f"{UNITARY}.{_f}", "matrix of the gate")
rule(_t, r"gates\.W|gates\.W_dag", "partly", UNITARY + ".weyl_matrix",
     "Weyl matrix; its phase convention may differ")
rule(_t, r"gates\.(?:CZ|SWAP|SWAP_dag|CNOT_dag|CZ_dag|H_dag|S_dag|X_dag|Z_dag|Y|Y_dag)", "partly", CIRQ,
     "no matrix function: cirq.unitary of a one-gate circuit (Y only as X and Z)")
rule(_t, r"gates\.apply_.*_reshape_idx|gates\.clear_cache", "not wanted", "none",
     "statevector kernels and cache of quickqudits")
rule(_t, r"gates\.(?:omega|tau)", "not wanted", "none", "one-line roots of unity")
rule(_t, r"io\.circuit_io\.load_circuit", "has", "sdim.read_circuit", ".chp files (not quickqudits' format)")
rule(_t, r"io\.circuit_io\.save_circuit", "has", "sdim.write_circuit", ".chp files (not quickqudits' format)")
rule(_t, r"io\.tableau_io\..*", "missing", "none", "no tableau file format (pickle only)")
for _n, _g in [("CNOT", "cx"), ("CZ", "cz"), ("H", "h"), ("I", "i"), ("M", "m"), ("S", "s"), ("SWAP", "swap"),
               ("X", "x"), ("Y", "y"), ("Z", "z")]:
    rule(_t, rf"predefined_gates\.{_n}_gate", *GATES[_g])
rule(_t, r"predefined_gates\.NOISE_gate", "has", ADD, "N1")
rule(_t, r"predefined_gates\.W_gate", "partly", ADD, "no Weyl gate: repeat X and Z")
rule(_t, r"predefined_gates\.(?:P|GROUP)_gate", "not wanted", "none", "placeholder boxes with no action")
rule(_t, r"tableau\.choose_signed_dtype_for", "not wanted", "none", "internal dtype helper")
rule(_t, r"utils\.circuit_utils\.encoding_circuit", "partly", "shepherd.qecc.QECC.encoding",
     "encoder of a shepherd code by stabilizer projection, not this article's circuit")
rule(_t, r"utils\.circuit_utils\.univ_input_state_circuit", "not wanted", "none",
     "a few H and CNOT gates, for quickqudits' own universal-state route")
rule(_t, r"utils\.density\..*", "not wanted", "none",
     "NumPy helpers for density matrices, which sdim does not simulate")
rule(_t, r"utils\.entanglement\..*", "missing", "none", "no entanglement rank of a stabilizer state across a cut")
rule(_t, r"utils\.fidelity\..*", "partly", "sdim.magic.compile_fidelity",
     "exact fidelity of an unmeasured output register (prime q); not computational-basis fidelity")
rule(_t, r"utils\.random_circuits\.random_circuit", "has", "sdim.generate_random_clifford_circuit",
     "random Clifford circuits")
rule(_t, r"utils\.statevector\..*", "not wanted", "none",
     "NumPy helpers on state vectors; sdim hands its state to NumPy or cirq")
rule(_t, r"utils\.tableau_utils\.check_symplectic_structure", "not wanted", "none", "debug check of tableau internals")
rule(_t, r"utils\.tableau_utils\.warmup_numba", "has", "sdim.precompile.precompile", "fills the numba cache")

# ---------------------------------------------------------------- clifft
_t = "clifft"
rule(_t, r"ActiveWidthSchedulePass(?:\..*)?|StatevectorSqueezePass(?:\..*)?", "not wanted", "none",
     "reorders work to shrink clifft's active statevector, which sdim does not have")
rule(_t, r"HirPass(?:\..*)?|HirPassManager(?:\..*)?|default_hir_pass_manager", "not wanted", "none",
     "plumbing of clifft's compiler passes")
rule(_t, r"(?:PeepholeFusionPass)(?:\..*)?", "partly", "sdim.magic.analyze",
     "merges and cancels T gates about one axis inside the analysis; returns no optimised circuit")
rule(_t, r"(?:PhasePolynomialPass|RotationSimplificationPass)(?:\..*)?", "missing", "none",
     "no T-count or rotation optimisation pass that rewrites a circuit")
rule(_t, r"RemoveNoisePass(?:\..*)?", "has", CIRC + ".without_noise", "drops noise gates")
rule(_t, r"DropNonUnitaryPass(?:\..*)?", "missing", "none",
     "no call that strips measurements and resets (only inside the cirq export)")
rule(_t, r"AstNode\.__(?:init|repr)__", "not wanted", "none", "dunders of clifft's parse node")
rule(_t, r"AstNode\.source_line", "missing", "none", "instructions do not keep their source line")
rule(_t, r"AstNode\.tag", "missing", "none", "instructions have no tags")
rule(_t, r"AstNode(?:\..*)?", "has", "sdim.circuit.CircuitInstruction",
     "gate name, qudits and params")
rule(_t, r"Target\.__(?:init|repr)__", "not wanted", "none", "dunders of clifft's target")
rule(_t, r"Target(?:\..*)?", "partly", "sdim.circuit.CircuitInstruction",
     "targets are qudit indices and params (rec, pauli), not target objects")
rule(_t, r"BasisBitstrings|MeasurementRecords", "not wanted", "none", "type alias")
rule(_t, r"basis_probabilities", "missing", "none", "no exact probability of chosen basis strings")
rule(_t, r"record_probabilities", "missing", "none", "no exact probability of a chosen measurement record")
rule(_t, r"get_statevector", "partly", SV, "noiseless circuit only; measurements are left out, not projected")
rule(_t, r"compute_reference_syndrome", "partly", "sdim.magic.analyze", "analysis.reference; no Clifford-only call")
rule(_t, r"active_width_trace", "not wanted", "none", "size of clifft's active statevector")
rule(_t, r"trace|lower", "not wanted", "none", "internal compiler stages")
rule(_t, r"compile", "has", "sdim.magic.compile_sampler", "compile once, sample many")
rule(_t, r"parse", "has", STIM, "Stim text with T gates")
rule(_t, r"parse_file", "has", "sdim.stim_io.read_stim", "Stim file")
rule(_t, r"parse_qasm2(?:_file)?|Qasm2Import(?:\..*)?", "missing", "none", "no OpenQASM import")
rule(_t, r"ParseError", "partly", STIM, "ValueError with the line number; no own exception class")
rule(_t, r"Circuit(?:\.__init__|\.__repr__)?", "has", CIRC, "circuit container")
rule(_t, r"Circuit\.__len__|Circuit\.nodes", "partly", OPS, "len and iterate the operations list")
rule(_t, r"Circuit\.num_qubits", "has", CIRC, "num_qudits")
rule(_t, r"Circuit\.num_measurements", "partly", "sdim.stim_io.StimInfo", "counted for Stim imports, not on Circuit")
rule(_t, r"sample", "partly", "sdim.magic.compile_sampler",
     "raw records only for Clifford circuits (Program); Clifford+T gives detectors, observables, decisions")
rule(_t, r"sample_detectors", "has", MSAMP + ".sample", "also DetectorErrorModel.sample")
rule(_t, r"sample_survivors", "has", MSAMP + ".sample", "postselect=, counts=True; also the DEM sampler")
rule(_t, r"sample_k(?:_survivors)?", "partly", CDEM + ".sample_with_fault_count",
     "fixed fault count for Clifford DEMs only, not for circuits with T gates")
rule(_t, r"SampleResult(?:\.__init__|\.__repr__|\.__iter__)?", "partly", MSAMP + ".sample",
     "samplers return arrays, not a result object")
rule(_t, r"SampleResult\.(?:detectors|observables)", "has", MSAMP + ".sample", "returned arrays")
rule(_t, r"SampleResult\.measurements", "partly", MEAS, "Clifford circuits only")
rule(_t, r"SampleResult\.exp_vals", "partly", "sdim.magic.expectation_model",
     "exact value per fault set, not a sampled column")
rule(_t, r"SampleResult\.(?:passed_shots|retained_shots|total_shots|discards)", "partly", MSAMP + ".sample",
     "counts=True dict of attempted, passed and discarded")
rule(_t, r"SampleResult\.(?:logical_errors|observable_ones)", "partly", "sdim.magic.postselected_logical_error_rate",
     "a rate after post-selection; per-observable counts are summed by hand")
rule(_t, r"SampleResult\.bit_packed", "partly", CDEM + ".sample", "bit_packed at q=2")
rule(_t, r"SampleResult\.(?:execution|batch_tuning)|BatchTuning(?:Report|Trial)(?:\..*)?|SamplingExecution(?:\..*)?|"
         r"NoisePreparation(?:\..*)?|runtime_isa|Target", "not wanted", "none",
     "clifft's tuning and execution settings")
rule(_t, r"version", "has", "sdim.__version__", "version string")
rule(_t, r"(?:HeisenbergOp|OpType|HirModule|PlanView)(?:\..*)?", "not wanted", "none",
     "clifft's internal representation and execution plan")
rule(_t, r"Program(?:\.__init__|\.__repr__)?", "has", MSAMP, "compiled sampler")
rule(_t, r"Program\.(?:num_detectors|num_observables)", "has", MSAMP, "same properties")
rule(_t, r"Program\.num_(?:measurements|qubits|exp_vals|hidden_measurements|actions)", "partly",
     "sdim.reports.report", "sizes of models and samplers; not all of these counts")
rule(_t, r"Program\.has_postselection", "not wanted", "none", "sdim post-selects at sample time")
rule(_t, r"Program\.noise_site_probabilities", "partly", "sdim.magic.MagicModel",
     "per-mechanism table of the model, not a per-site array call")
rule(_t, r"Program\.(?:peak_active_width|peak_rank|original_plan|sampling_plan|runtime_frame_fallback_reason|"
         r"inspect|inspect_action)", "not wanted", "none", "inspection of clifft's execution plan")

rule(_t, r"experimental\.(?:cuda|hip)\.(?:compile|Sampler(?:\.__init__|\.sample|\.sample_survivors)?|"
         r"Program|is_available|is_built)", "missing", "none", "no GPU sampling")
rule(_t, r"experimental\.(?:cuda|hip)\.(?:Sampler\.replay_shot|ReplayResult(?:\..*)?)", "missing", "none",
     "no replay of one shot with forced records and its probability")
rule(_t, r"experimental\.(?:cuda|hip)(?:\..*)?", "not wanted", "none",
     "GPU backend's device, tier, memory and size fields")

rule(_t, r"noncomp\.(?:compile|sample|Model(?:\.__init__)?|NonComputationalProgram(?:\.__init__|\.sample)?)",
     "missing", "none", "no leakage and loss model")
rule(_t, r"noncomp\.(?:Classifier|InteractionRule|Level|QubitStatus|PartnerEffect)(?:\..*)?", "missing", "none",
     "no leakage/loss levels, partner errors or readout classifier")
rule(_t, r"noncomp\.NonComputationalSample(?:\..*)?", "missing", "none", "no leakage samples or herald columns")
rule(_t, r"noncomp\.(?:Model\.__repr__|NonComputationalProgram\.(?:explain|strategy)|NonComputationalStats(?:\..*)?)",
     "not wanted", "none", "execution statistics of clifft's leakage sampler")

# ---------------------------------------------------------------- tsim
_t = "tsim"
rule(_t, r"Circuit(?:\.__init__)?", "has", STIM, "Stim text with T gates")
rule(_t, r"Circuit\.(?:__add__|__iadd__)", "has", CIRC + ".__add__", "same dimension")
rule(_t, r"Circuit\.__(?:mul|rmul|imul)__", "has", CIRC + ".__mul__", "repeat the circuit")
rule(_t, r"Circuit\.__eq__", "has", CIRC + ".__eq__", "dataclass equality")
rule(_t, r"Circuit\.(?:__getitem__|__len__|pop)", "partly", OPS, "through the operations list")
rule(_t, r"Circuit\.__(?:repr|str)__", "partly", CIRC, "str writes instructions; repr does not rebuild it from Stim")
rule(_t, r"Circuit\.append", "has", ADD, "append a gate")
rule(_t, r"Circuit\.(?:append_from_stim_program_text|from_stim_program)", "has", STIM, "from_stim, then +=")
rule(_t, r"Circuit\.from_file", "has", "sdim.stim_io.read_stim", "Stim file")
rule(_t, r"Circuit\.stim_circuit", "partly", "sdim.stim_io.to_stim", "Stim text for what Stim can express")
rule(_t, r"Circuit\.approx_equals", "missing", "none", "no comparison with a tolerance on probabilities")
rule(_t, r"Circuit\.compile_detector_sampler", "has", "sdim.magic.compile_sampler",
     "exact for commuting T axes; Clifford circuits also have Program and DEM samplers")
rule(_t, r"Circuit\.compile_sampler", "partly", MEAS, "raw measurements for Clifford circuits only, not with T gates")
rule(_t, r"Circuit\.compile_m2d_converter", "missing", "none", "no measurements-to-detection-events converter")
rule(_t, r"Circuit\.copy", "has", CIRC + ".copy", "copy")
rule(_t, r"Circuit\.detector_error_model", "partly", DEM + ".from_circuit",
     "no decompose_errors; T circuits use sdim.magic.to_dem")
rule(_t, r"Circuit\.diagram", "partly", CIRQ, "cirq text timeline only, without noise or annotations")
rule(_t, r"Circuit\.flattened", "has", STIM, "sdim circuits are always flat")
rule(_t, r"Circuit\.(?:get_graph|get_sampling_graph)", "not wanted", "none", "ZX graph, tsim's own method")
rule(_t, r"Circuit\.inverse", "missing", "none", "no circuit inverse")
rule(_t, r"Circuit\.is_clifford", "missing", "none", "no public test (sdim.dem refuses non-Clifford gates)")
rule(_t, r"Circuit\.num_(?:detectors|measurements|observables)", "partly", "sdim.stim_io.StimInfo",
     "counted for Stim imports, not properties of Circuit")
rule(_t, r"Circuit\.num_qubits", "has", CIRC, "num_qudits")
rule(_t, r"Circuit\.num_ticks", "missing", "none", "no tick count")
rule(_t, r"Circuit\.tcount", "partly", "sdim.magic.analyze", "num_axes, after merging, for accepted circuits only")
rule(_t, r"Circuit\.to_tensor", "partly", CIRQ, "cirq.unitary of unitary circuits; no channel tensor")
rule(_t, r"Circuit\.without_annotations", "missing", "none", "no call that drops detectors and observables")
rule(_t, r"Circuit\.without_noise", "has", CIRC + ".without_noise", "copy without noise")
rule(_t, r"CompiledMeasurementSampler(?:\.__init__|\.sample)?", "partly", MEAS, "Clifford circuits only")
rule(_t, r"CompiledDetectorSampler(?:\.__init__|\.sample)?", "has", MSAMP + ".sample",
     "append_observables and seeds; dense arrays, no GPU")
rule(_t, r"experimental\.CompiledStateProbs(?:\..*)?", "missing", "none",
     "no probability of a given measurement result for given errors")
rule(_t, r"experimental\.(?:ColorEncoder5|SteaneEncoder)(?:\..*)?|utils\.encoder\.TransversalEncoder(?:\..*)?",
     "partly", "shepherd.qecc.QECC.encoding",
     "encoders by stabilizer projection for CSS codes; no transversal-logical circuit builder or colour code")
rule(_t, r"utils\.encoder\.broadcast_targets", "not wanted", "none", "helper of the encoder")
rule(_t, r"noise\.dem\.get_detector_error_model", "partly", DEM + ".from_circuit", "no decompose_errors")
rule(_t, r"compile\..*", "not wanted", "none", "data classes and steps of tsim's ZX-to-scalar compiler")
rule(_t, r"core\.(?:builder|exact_scalar|graph|params|parse|tags|types)\..*", "not wanted", "none",
     "internals of tsim's ZX graph construction and parsing")
rule(_t, r"noise\.channels\..*", "not wanted", "none",
     "internal noise-channel tables and samplers; the channels are judged as instructions")
rule(_t, r"sampler\..*", "not wanted", "none", "internal sampling loop and its statistics")
rule(_t, r"statevector\..*", "not wanted", "none",
     "internals of tsim's statevector sampling backend (plans, tapes, GPU kernels)")
rule(_t, r"utils\.(?:clifford|cuda_helpers|diagram|kernels|linalg|program_text|rng)\..*", "not wanted", "none",
     "internal helpers behind the Circuit methods")

# ---------------------------------------------------------------- lagsim
_t = "lagsim"
rule(_t, r"AffFrame(?:\.__init__|\.__repr__)?", "has", MEAS, "batch sampling of measurement records")
rule(_t, r"(?:AffFrame|PauliFrame|TableauSim)\.lazy_modulo", "not wanted", "none", "internal overflow handling")
rule(_t, r"AffFrame\.m", "partly", PROG + ".sample_measurements", "whole circuits only; no interactive frame")
for _cls in ["AffFrame", "TableauSim"]:
    _state = "partly" if _cls == "AffFrame" else "has"
    _where = ADD
    _note = "gate of a circuit; no interactive batch frame" if _cls == "AffFrame" else "gate, or Program.apply_gate"
    rule(_t, rf"{_cls}\.(?:h|s|c|x|z)", _state, _where, _note)
    rule(_t, rf"{_cls}\.(?:s_a|c_a|x_a|z_a)", "partly", ADD,
         "no power argument: repeat the gate or wrap it in MUL; no per-shot powers")
rule(_t, r"Circuit(?:\.__init__)?", "has", CIRC, "qudit Clifford circuit")
rule(_t, r"Circuit\.__len__", "partly", OPS, "len of the operations list")
rule(_t, r"Circuit\.__(?:repr|str)__", "has", CIRC, "text form")
rule(_t, r"Circuit\.(?:addGate|c|h|m|s|x|z)", "has", ADD, "add_gate")
rule(_t, r"Circuit\.(?:c_a|s_a|x_a|z_a)", "partly", ADD, "no power argument: repeat the gate or use MUL")
rule(_t, r"Circuit\.applyGate", "has", PROG + ".apply_gate", "one gate on the simulator state")
rule(_t, r"Circuit\.random", "has", "sdim.generate_random_clifford_circuit", "random Clifford circuit")
rule(_t, r"Circuit\.removeParams", "not wanted", "none", "rewrites lagsim's own parametrised gates")
rule(_t, r"Circuit\.(?:runAff|runPauli)", "has", MEAS, "frame and other batch methods")
rule(_t, r"Circuit\.(?:runN|runTableau)", "has", PROG + ".simulate", "tableau shots")
rule(_t, r"Circuit\.toCirq", "has", CIRQ, "cirq export")
rule(_t, r"Circuit\.toSdim", "not wanted", "none", "conversion to sdim itself")
rule(_t, r"Gate(?:\..*)?", "has", "sdim.circuit.CircuitInstruction", "one instruction of a circuit")
rule(_t, r"GateType\.has_multi_index|GateType\.has_param|GateType\.quantum", "not wanted", "none",
     "flags of lagsim's enum")
rule(_t, r"GateType\.(?:CA|SA|XA|ZA)", "partly", ADD, "no power argument: repeat the gate or use MUL")
rule(_t, r"GateType(?:\.(?:C|H|M|S|X|Z))?", "has", ADD, "gate names")
rule(_t, r"PauliFrame(?:\.__init__)?", "has", MEAS, "method='frame' is a Pauli frame simulator")
rule(_t, r"PauliFrame\.(?:apply_gate|measure)", "partly", PROG + ".sample_measurements",
     "whole circuits only; no interactive frame")
rule(_t, r"TableauSim(?:\.__init__|\.__repr__)?", "has", PROG, "tableau simulator")
rule(_t, r"TableauSim\.(?:measure|detMeasure)", "has", PROG + ".simulate", "outcome and a deterministic flag")
rule(_t, r"utils\..*", "not wanted", "none", "argument checks")
