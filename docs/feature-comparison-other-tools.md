# ultsim and five more tools

Public names of PyMatching, QuickQudits, Clifft, Tsim and lagsim, listed from their wheels by `benchmarks/features/inventory.py`, with what sdim has for each. Unlike the Stim and xtim rows, these were judged by reading signatures and docstrings, not by running both.

A name under shepherd is in the companion package `shepherd/`.

| tool | version | names | has | partly | missing | not wanted |
|---|---|---|---|---|---|---|
| clifft | 0.15.0 | 514 | 95 | 53 | 129 | 237 |
| lagsim | 0.1.0 | 81 | 44 | 25 | 0 | 12 |
| pymatching | 2.4.0 | 41 | 5 | 19 | 11 | 6 |
| quickqudits | 1.0.1 | 198 | 74 | 64 | 16 | 44 |
| tsim | 1.1.0 | 654 | 86 | 34 | 16 | 518 |

## clifft 0.15.0

| name | state | sdim name | note |
|---|---|---|---|
| `clifft.AstNode.arg` | has | sdim.circuit.CircuitInstruction | gate name, qudits and params |
| `clifft.AstNode.args` | has | sdim.circuit.CircuitInstruction | gate name, qudits and params |
| `clifft.AstNode.gate` | has | sdim.circuit.CircuitInstruction | gate name, qudits and params |
| `clifft.AstNode.targets` | has | sdim.circuit.CircuitInstruction | gate name, qudits and params |
| `clifft.AstNode` | has | sdim.circuit.CircuitInstruction | gate name, qudits and params |
| `clifft.Circuit.__init__` | has | sdim.Circuit | circuit container |
| `clifft.Circuit.num_qubits` | has | sdim.Circuit | num_qudits |
| `clifft.Circuit` | has | sdim.Circuit | circuit container |
| `clifft.GateType.CCZ` | has | sdim.Circuit.add_gate | CCZ, sampled by sdim.magic |
| `clifft.GateType.CH` | has | sdim.Circuit.add_gate | CH, sampled by sdim.magic |
| `clifft.GateType.CXSWAP` | has | sdim.stim_io.from_stim | read from Stim text and run as sdim gates (equal up to global phase) |
| `clifft.GateType.CX` | has | sdim.Circuit.add_gate | CNOT, CZ, SWAP |
| `clifft.GateType.CY` | has | sdim.stim_io.from_stim | read from Stim text and run as sdim gates (equal up to global phase) |
| `clifft.GateType.CZSWAP` | has | sdim.stim_io.from_stim | read from Stim text and run as sdim gates (equal up to global phase) |
| `clifft.GateType.CZ` | has | sdim.Circuit.add_gate | CNOT, CZ, SWAP |
| `clifft.GateType.C_NXYZ` | has | sdim.stim_io.from_stim | read from Stim text and run as sdim gates (equal up to global phase) |
| `clifft.GateType.C_NZYX` | has | sdim.stim_io.from_stim | read from Stim text and run as sdim gates (equal up to global phase) |
| `clifft.GateType.C_XNYZ` | has | sdim.stim_io.from_stim | read from Stim text and run as sdim gates (equal up to global phase) |
| `clifft.GateType.C_XYNZ` | has | sdim.stim_io.from_stim | read from Stim text and run as sdim gates (equal up to global phase) |
| `clifft.GateType.C_XYZ` | has | sdim.stim_io.from_stim | read from Stim text and run as sdim gates (equal up to global phase) |
| `clifft.GateType.C_ZNYX` | has | sdim.stim_io.from_stim | read from Stim text and run as sdim gates (equal up to global phase) |
| `clifft.GateType.C_ZYNX` | has | sdim.stim_io.from_stim | read from Stim text and run as sdim gates (equal up to global phase) |
| `clifft.GateType.C_ZYX` | has | sdim.stim_io.from_stim | read from Stim text and run as sdim gates (equal up to global phase) |
| `clifft.GateType.DEPOLARIZE1` | has | sdim.Circuit.add_gate | N1 with noise_channel or pauli_probs |
| `clifft.GateType.DEPOLARIZE2` | has | sdim.Circuit.add_gate | N2 with prob or pauli_probs |
| `clifft.GateType.DETECTOR` | has | sdim.Circuit.add_gate | DETECTOR |
| `clifft.GateType.H_NXY` | has | sdim.stim_io.from_stim | read from Stim text and run as sdim gates (equal up to global phase) |
| `clifft.GateType.H_NXZ` | has | sdim.stim_io.from_stim | read from Stim text and run as sdim gates (equal up to global phase) |
| `clifft.GateType.H_NYZ` | has | sdim.stim_io.from_stim | read from Stim text and run as sdim gates (equal up to global phase) |
| `clifft.GateType.H_XY` | has | sdim.stim_io.from_stim | read from Stim text and run as sdim gates (equal up to global phase) |
| `clifft.GateType.H_YZ` | has | sdim.stim_io.from_stim | read from Stim text and run as sdim gates (equal up to global phase) |
| `clifft.GateType.H` | has | sdim.Circuit.add_gate | H gate |
| `clifft.GateType.II_ERROR` | has | sdim.stim_io.from_stim | accepted and dropped (no effect) |
| `clifft.GateType.II` | has | sdim.Circuit.add_gate | identity |
| `clifft.GateType.ISWAP_DAG` | has | sdim.stim_io.from_stim | read from Stim text and run as sdim gates (equal up to global phase) |
| `clifft.GateType.ISWAP` | has | sdim.stim_io.from_stim | read from Stim text and run as sdim gates (equal up to global phase) |
| `clifft.GateType.I_ERROR` | has | sdim.stim_io.from_stim | accepted and dropped (no effect) |
| `clifft.GateType.I` | has | sdim.Circuit.add_gate | identity |
| `clifft.GateType.MRX` | has | sdim.stim_io.from_stim | read from Stim text as basis changes, M and RESET |
| `clifft.GateType.MRY` | has | sdim.stim_io.from_stim | read from Stim text as basis changes, M and RESET |
| `clifft.GateType.MR` | has | sdim.stim_io.from_stim | read from Stim text as basis changes, M and RESET |
| `clifft.GateType.MX` | has | sdim.Circuit.add_gate | M and M_X |
| `clifft.GateType.MY` | has | sdim.stim_io.from_stim | read from Stim text as basis changes, M and RESET |
| `clifft.GateType.M` | has | sdim.Circuit.add_gate | M and M_X |
| `clifft.GateType.PAULI_CHANNEL_1` | has | sdim.Circuit.add_gate | N1 with noise_channel or pauli_probs |
| `clifft.GateType.PAULI_CHANNEL_2` | has | sdim.Circuit.add_gate | N2 with prob or pauli_probs |
| `clifft.GateType.RX` | has | sdim.stim_io.from_stim | read from Stim text as basis changes, M and RESET |
| `clifft.GateType.RY` | has | sdim.stim_io.from_stim | read from Stim text as basis changes, M and RESET |
| `clifft.GateType.R` | has | sdim.Circuit.add_gate | RESET |
| `clifft.GateType.SPP_DAG` | has | sdim.Circuit.add_gate | Pauli-product gates, sampled by sdim.magic |
| `clifft.GateType.SPP` | has | sdim.Circuit.add_gate | Pauli-product gates, sampled by sdim.magic |
| `clifft.GateType.SQRT_XX_DAG` | has | sdim.stim_io.from_stim | read from Stim text and run as sdim gates (equal up to global phase) |
| `clifft.GateType.SQRT_XX` | has | sdim.stim_io.from_stim | read from Stim text and run as sdim gates (equal up to global phase) |
| `clifft.GateType.SQRT_X_DAG` | has | sdim.stim_io.from_stim | read from Stim text and run as sdim gates (equal up to global phase) |
| `clifft.GateType.SQRT_X` | has | sdim.stim_io.from_stim | read from Stim text and run as sdim gates (equal up to global phase) |
| `clifft.GateType.SQRT_YY_DAG` | has | sdim.stim_io.from_stim | read from Stim text and run as sdim gates (equal up to global phase) |
| `clifft.GateType.SQRT_YY` | has | sdim.stim_io.from_stim | read from Stim text and run as sdim gates (equal up to global phase) |
| `clifft.GateType.SQRT_Y_DAG` | has | sdim.stim_io.from_stim | read from Stim text and run as sdim gates (equal up to global phase) |
| `clifft.GateType.SQRT_Y` | has | sdim.stim_io.from_stim | read from Stim text and run as sdim gates (equal up to global phase) |
| `clifft.GateType.SQRT_ZZ_DAG` | has | sdim.stim_io.from_stim | read from Stim text and run as sdim gates (equal up to global phase) |
| `clifft.GateType.SQRT_ZZ` | has | sdim.stim_io.from_stim | read from Stim text and run as sdim gates (equal up to global phase) |
| `clifft.GateType.SWAPCX` | has | sdim.stim_io.from_stim | read from Stim text and run as sdim gates (equal up to global phase) |
| `clifft.GateType.SWAP` | has | sdim.Circuit.add_gate | CNOT, CZ, SWAP |
| `clifft.GateType.S_DAG` | has | sdim.Circuit.add_gate | P and P_INV (alias S) |
| `clifft.GateType.S` | has | sdim.Circuit.add_gate | P and P_INV (alias S) |
| `clifft.GateType.TICK` | has | sdim.Circuit.add_gate | TICK |
| `clifft.GateType.TPP_DAG` | has | sdim.Circuit.add_gate | Pauli-product gates, sampled by sdim.magic |
| `clifft.GateType.TPP` | has | sdim.Circuit.add_gate | Pauli-product gates, sampled by sdim.magic |
| `clifft.GateType.T_DAG` | has | sdim.Circuit.add_gate | T and T_INV, sampled by sdim.magic |
| `clifft.GateType.T` | has | sdim.Circuit.add_gate | T and T_INV, sampled by sdim.magic |
| `clifft.GateType.XCX` | has | sdim.stim_io.from_stim | read from Stim text and run as sdim gates (equal up to global phase) |
| `clifft.GateType.XCY` | has | sdim.stim_io.from_stim | read from Stim text and run as sdim gates (equal up to global phase) |
| `clifft.GateType.XCZ` | has | sdim.stim_io.from_stim | read from Stim text and run as sdim gates (equal up to global phase) |
| `clifft.GateType.X_ERROR` | has | sdim.Circuit.add_gate | N1 with noise_channel or pauli_probs |
| `clifft.GateType.X` | has | sdim.Circuit.add_gate | X and Z gates |
| `clifft.GateType.YCX` | has | sdim.stim_io.from_stim | read from Stim text and run as sdim gates (equal up to global phase) |
| `clifft.GateType.YCY` | has | sdim.stim_io.from_stim | read from Stim text and run as sdim gates (equal up to global phase) |
| `clifft.GateType.YCZ` | has | sdim.stim_io.from_stim | read from Stim text and run as sdim gates (equal up to global phase) |
| `clifft.GateType.Y_ERROR` | has | sdim.stim_io.from_stim | read from Stim as N1 between basis changes |
| `clifft.GateType.Z_ERROR` | has | sdim.Circuit.add_gate | N1 with noise_channel or pauli_probs |
| `clifft.GateType.Z` | has | sdim.Circuit.add_gate | X and Z gates |
| `clifft.Program.__init__` | has | sdim.magic.MagicSampler | compiled sampler |
| `clifft.Program.num_detectors` | has | sdim.magic.MagicSampler | same properties |
| `clifft.Program.num_observables` | has | sdim.magic.MagicSampler | same properties |
| `clifft.Program` | has | sdim.magic.MagicSampler | compiled sampler |
| `clifft.RemoveNoisePass.__init__` | has | sdim.Circuit.without_noise | drops noise gates |
| `clifft.RemoveNoisePass` | has | sdim.Circuit.without_noise | drops noise gates |
| `clifft.SampleResult.detectors` | has | sdim.magic.MagicSampler.sample | returned arrays |
| `clifft.SampleResult.observables` | has | sdim.magic.MagicSampler.sample | returned arrays |
| `clifft.compile` | has | sdim.magic.compile_sampler | compile once, sample many |
| `clifft.parse_file` | has | sdim.stim_io.read_stim | Stim file |
| `clifft.parse` | has | sdim.stim_io.from_stim | Stim text with T gates |
| `clifft.sample_detectors` | has | sdim.magic.MagicSampler.sample | also DetectorErrorModel.sample |
| `clifft.sample_survivors` | has | sdim.magic.MagicSampler.sample | postselect=, counts=True; also the DEM sampler |
| `clifft.version` | has | sdim.__version__ | version string |
| `clifft.Circuit.__len__` | partly | sdim.Circuit.operations | len and iterate the operations list |
| `clifft.Circuit.nodes` | partly | sdim.Circuit.operations | len and iterate the operations list |
| `clifft.Circuit.num_measurements` | partly | sdim.stim_io.StimInfo | counted for Stim imports, not on Circuit |
| `clifft.GateType.CCX` | partly | sdim.Circuit.add_gate | no CCX gate; H, CCZ, H_INV on the target does it |
| `clifft.GateType.CORRELATED_ERROR` | partly | sdim.stim_io.from_stim | chains on one or two qubits become N1/N2; no general multi-qudit correlated error gate |
| `clifft.GateType.ELSE_CORRELATED_ERROR` | partly | sdim.stim_io.from_stim | chains on one or two qubits become N1/N2; no general multi-qudit correlated error gate |
| `clifft.GateType.EXP_VAL` | partly | sdim.magic.expectation_model | exact Pauli expectations by a Python call, not a circuit instruction; limited at q=2 |
| `clifft.GateType.MCONTROL` | partly | sdim.Circuit.add_gate | clifft-internal op: records controlling Paulis (FEEDBACK) and record parities (DETECTOR) exist |
| `clifft.GateType.MPAD` | partly | sdim.stim_io.from_stim | read from Stim text through an added ancilla; no padding record gate |
| `clifft.GateType.MPARITY` | partly | sdim.Circuit.add_gate | clifft-internal op: records controlling Paulis (FEEDBACK) and record parities (DETECTOR) exist |
| `clifft.GateType.MPP` | partly | sdim.stim_io.from_stim | read from Stim text through an added ancilla; no native product measurement |
| `clifft.GateType.MXX` | partly | sdim.stim_io.from_stim | read from Stim text through an added ancilla; no native product measurement |
| `clifft.GateType.MYY` | partly | sdim.stim_io.from_stim | read from Stim text through an added ancilla; no native product measurement |
| `clifft.GateType.MZZ` | partly | sdim.stim_io.from_stim | read from Stim text through an added ancilla; no native product measurement |
| `clifft.GateType.OBSERVABLE_INCLUDE` | partly | sdim.Circuit.add_gate | LOGICAL_OBSERVABLE over records; Pauli targets are refused |
| `clifft.GateType.READOUT_NOISE` | partly | sdim.stim_io.from_stim | Stim M(p) is read as noise on an ancilla copy; no record-flip gate |
| `clifft.GateType.Y` | partly | sdim.stim_io.from_stim | no Y gate: read from Stim as X then Z, which differs by a phase |
| `clifft.GateType` | partly | sdim.Circuit.add_gate | gate name list: sdim.gatedata holds sdim's |
| `clifft.ParseError` | partly | sdim.stim_io.from_stim | ValueError with the line number; no own exception class |
| `clifft.PeepholeFusionPass.__init__` | partly | sdim.magic.analyze | merges and cancels T gates about one axis inside the analysis; returns no optimised circuit |
| `clifft.PeepholeFusionPass.cancellations` | partly | sdim.magic.analyze | merges and cancels T gates about one axis inside the analysis; returns no optimised circuit |
| `clifft.PeepholeFusionPass.fusions` | partly | sdim.magic.analyze | merges and cancels T gates about one axis inside the analysis; returns no optimised circuit |
| `clifft.PeepholeFusionPass` | partly | sdim.magic.analyze | merges and cancels T gates about one axis inside the analysis; returns no optimised circuit |
| `clifft.Program.noise_site_probabilities` | partly | sdim.magic.MagicModel | per-mechanism table of the model, not a per-site array call |
| `clifft.Program.num_actions` | partly | sdim.reports.report | sizes of models and samplers; not all of these counts |
| `clifft.Program.num_exp_vals` | partly | sdim.reports.report | sizes of models and samplers; not all of these counts |
| `clifft.Program.num_hidden_measurements` | partly | sdim.reports.report | sizes of models and samplers; not all of these counts |
| `clifft.Program.num_measurements` | partly | sdim.reports.report | sizes of models and samplers; not all of these counts |
| `clifft.Program.num_qubits` | partly | sdim.reports.report | sizes of models and samplers; not all of these counts |
| `clifft.SampleResult.__init__` | partly | sdim.magic.MagicSampler.sample | samplers return arrays, not a result object |
| `clifft.SampleResult.__iter__` | partly | sdim.magic.MagicSampler.sample | samplers return arrays, not a result object |
| `clifft.SampleResult.bit_packed` | partly | sdim.dem.CompiledDemSampler.sample | bit_packed at q=2 |
| `clifft.SampleResult.discards` | partly | sdim.magic.MagicSampler.sample | counts=True dict of attempted, passed and discarded |
| `clifft.SampleResult.exp_vals` | partly | sdim.magic.expectation_model | exact value per fault set, not a sampled column |
| `clifft.SampleResult.logical_errors` | partly | sdim.magic.postselected_logical_error_rate | a rate after post-selection; per-observable counts are summed by hand |
| `clifft.SampleResult.measurements` | partly | sdim.Program.sample_measurements | Clifford circuits only |
| `clifft.SampleResult.observable_ones` | partly | sdim.magic.postselected_logical_error_rate | a rate after post-selection; per-observable counts are summed by hand |
| `clifft.SampleResult.passed_shots` | partly | sdim.magic.MagicSampler.sample | counts=True dict of attempted, passed and discarded |
| `clifft.SampleResult.retained_shots` | partly | sdim.magic.MagicSampler.sample | counts=True dict of attempted, passed and discarded |
| `clifft.SampleResult.total_shots` | partly | sdim.magic.MagicSampler.sample | counts=True dict of attempted, passed and discarded |
| `clifft.SampleResult` | partly | sdim.magic.MagicSampler.sample | samplers return arrays, not a result object |
| `clifft.Target.has_pauli` | partly | sdim.circuit.CircuitInstruction | targets are qudit indices and params (rec, pauli), not target objects |
| `clifft.Target.is_inverted` | partly | sdim.circuit.CircuitInstruction | targets are qudit indices and params (rec, pauli), not target objects |
| `clifft.Target.is_rec` | partly | sdim.circuit.CircuitInstruction | targets are qudit indices and params (rec, pauli), not target objects |
| `clifft.Target.pauli_char` | partly | sdim.circuit.CircuitInstruction | targets are qudit indices and params (rec, pauli), not target objects |
| `clifft.Target.pauli` | partly | sdim.circuit.CircuitInstruction | targets are qudit indices and params (rec, pauli), not target objects |
| `clifft.Target.value` | partly | sdim.circuit.CircuitInstruction | targets are qudit indices and params (rec, pauli), not target objects |
| `clifft.Target` | partly | sdim.circuit.CircuitInstruction | targets are qudit indices and params (rec, pauli), not target objects |
| `clifft.compute_reference_syndrome` | partly | sdim.magic.analyze | analysis.reference; no Clifford-only call |
| `clifft.get_statevector` | partly | sdim.circuit_io.cirq_statevector_from_circuit | noiseless circuit only; measurements are left out, not projected |
| `clifft.sample_k_survivors` | partly | sdim.dem.CompiledDemSampler.sample_with_fault_count | fixed fault count for Clifford DEMs only, not for circuits with T gates |
| `clifft.sample_k` | partly | sdim.dem.CompiledDemSampler.sample_with_fault_count | fixed fault count for Clifford DEMs only, not for circuits with T gates |
| `clifft.sample` | partly | sdim.magic.compile_sampler | raw records only for Clifford circuits (Program); Clifford+T gives detectors, observables, decisions |
| `clifft.AstNode.source_line` | missing | none | instructions do not keep their source line |
| `clifft.AstNode.tag` | missing | none | instructions have no tags |
| `clifft.DropNonUnitaryPass.__init__` | missing | none | no call that strips measurements and resets (only inside the cirq export) |
| `clifft.DropNonUnitaryPass` | missing | none | no call that strips measurements and resets (only inside the cirq export) |
| `clifft.GateType.CR_PAULI` | missing | none | no arbitrary-angle rotations; non-Clifford gates are the T family |
| `clifft.GateType.CSPP_DAG` | missing | none | no controlled Pauli-product phase gate |
| `clifft.GateType.CSPP` | missing | none | no controlled Pauli-product phase gate |
| `clifft.GateType.DEPOLARIZE3` | missing | none | no three-qudit noise channel |
| `clifft.GateType.HERALD_LEAKAGE_EVENT` | missing | none | no leakage or loss levels |
| `clifft.GateType.HERALD_LOSS_EVENT` | missing | none | no leakage or loss levels |
| `clifft.GateType.LEAKAGE_INTERACTION` | missing | none | no leakage or loss levels |
| `clifft.GateType.LEAKAGE` | missing | none | no leakage or loss levels |
| `clifft.GateType.LEVEL_TRANSITION` | missing | none | no leakage or loss levels |
| `clifft.GateType.LOSS_INTERACTION` | missing | none | no leakage or loss levels |
| `clifft.GateType.LOSS` | missing | none | no leakage or loss levels |
| `clifft.GateType.PAULI_CHANNEL_3` | missing | none | no three-qudit noise channel |
| `clifft.GateType.R_PAULI` | missing | none | no arbitrary-angle rotations; non-Clifford gates are the T family |
| `clifft.GateType.R_XX` | missing | none | no arbitrary-angle rotations; non-Clifford gates are the T family |
| `clifft.GateType.R_X` | missing | none | no arbitrary-angle rotations; non-Clifford gates are the T family |
| `clifft.GateType.R_YY` | missing | none | no arbitrary-angle rotations; non-Clifford gates are the T family |
| `clifft.GateType.R_Y` | missing | none | no arbitrary-angle rotations; non-Clifford gates are the T family |
| `clifft.GateType.R_ZZ` | missing | none | no arbitrary-angle rotations; non-Clifford gates are the T family |
| `clifft.GateType.R_Z` | missing | none | no arbitrary-angle rotations; non-Clifford gates are the T family |
| `clifft.GateType.U3` | missing | none | no arbitrary-angle rotations; non-Clifford gates are the T family |
| `clifft.PhasePolynomialPass.__init__` | missing | none | no T-count or rotation optimisation pass that rewrites a circuit |
| `clifft.PhasePolynomialPass.applied` | missing | none | no T-count or rotation optimisation pass that rewrites a circuit |
| `clifft.PhasePolynomialPass.blocks_reduced` | missing | none | no T-count or rotation optimisation pass that rewrites a circuit |
| `clifft.PhasePolynomialPass.input_t_count` | missing | none | no T-count or rotation optimisation pass that rewrites a circuit |
| `clifft.PhasePolynomialPass.output_t_count` | missing | none | no T-count or rotation optimisation pass that rewrites a circuit |
| `clifft.PhasePolynomialPass.pauli_pullbacks` | missing | none | no T-count or rotation optimisation pass that rewrites a circuit |
| `clifft.PhasePolynomialPass.wide_attempts` | missing | none | no T-count or rotation optimisation pass that rewrites a circuit |
| `clifft.PhasePolynomialPass.wide_budget_exhausted` | missing | none | no T-count or rotation optimisation pass that rewrites a circuit |
| `clifft.PhasePolynomialPass.wide_rewrites` | missing | none | no T-count or rotation optimisation pass that rewrites a circuit |
| `clifft.PhasePolynomialPass.wide_work` | missing | none | no T-count or rotation optimisation pass that rewrites a circuit |
| `clifft.PhasePolynomialPass` | missing | none | no T-count or rotation optimisation pass that rewrites a circuit |
| `clifft.Qasm2Import.__init__` | missing | none | no OpenQASM import |
| `clifft.Qasm2Import.__len__` | missing | none | no OpenQASM import |
| `clifft.Qasm2Import.circuit` | missing | none | no OpenQASM import |
| `clifft.Qasm2Import.global_phase_half_turns` | missing | none | no OpenQASM import |
| `clifft.Qasm2Import.num_qubits` | missing | none | no OpenQASM import |
| `clifft.Qasm2Import` | missing | none | no OpenQASM import |
| `clifft.RotationSimplificationPass.__init__` | missing | none | no T-count or rotation optimisation pass that rewrites a circuit |
| `clifft.RotationSimplificationPass.applied` | missing | none | no T-count or rotation optimisation pass that rewrites a circuit |
| `clifft.RotationSimplificationPass.regions_capped` | missing | none | no T-count or rotation optimisation pass that rewrites a circuit |
| `clifft.RotationSimplificationPass.regions_examined` | missing | none | no T-count or rotation optimisation pass that rewrites a circuit |
| `clifft.RotationSimplificationPass.regions_reduced` | missing | none | no T-count or rotation optimisation pass that rewrites a circuit |
| `clifft.RotationSimplificationPass.rotations_removed` | missing | none | no T-count or rotation optimisation pass that rewrites a circuit |
| `clifft.RotationSimplificationPass` | missing | none | no T-count or rotation optimisation pass that rewrites a circuit |
| `clifft.basis_probabilities` | missing | none | no exact probability of chosen basis strings |
| `clifft.experimental.cuda.Program` | missing | none | no GPU sampling |
| `clifft.experimental.cuda.ReplayResult.__init__` | missing | none | no replay of one shot with forced records and its probability |
| `clifft.experimental.cuda.ReplayResult.log_probability` | missing | none | no replay of one shot with forced records and its probability |
| `clifft.experimental.cuda.ReplayResult.outputs` | missing | none | no replay of one shot with forced records and its probability |
| `clifft.experimental.cuda.ReplayResult.reachable` | missing | none | no replay of one shot with forced records and its probability |
| `clifft.experimental.cuda.ReplayResult.survived` | missing | none | no replay of one shot with forced records and its probability |
| `clifft.experimental.cuda.ReplayResult` | missing | none | no replay of one shot with forced records and its probability |
| `clifft.experimental.cuda.Sampler.__init__` | missing | none | no GPU sampling |
| `clifft.experimental.cuda.Sampler.replay_shot` | missing | none | no replay of one shot with forced records and its probability |
| `clifft.experimental.cuda.Sampler.sample_survivors` | missing | none | no GPU sampling |
| `clifft.experimental.cuda.Sampler.sample` | missing | none | no GPU sampling |
| `clifft.experimental.cuda.Sampler` | missing | none | no GPU sampling |
| `clifft.experimental.cuda.compile` | missing | none | no GPU sampling |
| `clifft.experimental.cuda.is_available` | missing | none | no GPU sampling |
| `clifft.experimental.cuda.is_built` | missing | none | no GPU sampling |
| `clifft.experimental.hip.Program` | missing | none | no GPU sampling |
| `clifft.experimental.hip.ReplayResult.__init__` | missing | none | no replay of one shot with forced records and its probability |
| `clifft.experimental.hip.ReplayResult.log_probability` | missing | none | no replay of one shot with forced records and its probability |
| `clifft.experimental.hip.ReplayResult.outputs` | missing | none | no replay of one shot with forced records and its probability |
| `clifft.experimental.hip.ReplayResult.reachable` | missing | none | no replay of one shot with forced records and its probability |
| `clifft.experimental.hip.ReplayResult.survived` | missing | none | no replay of one shot with forced records and its probability |
| `clifft.experimental.hip.ReplayResult` | missing | none | no replay of one shot with forced records and its probability |
| `clifft.experimental.hip.Sampler.__init__` | missing | none | no GPU sampling |
| `clifft.experimental.hip.Sampler.replay_shot` | missing | none | no replay of one shot with forced records and its probability |
| `clifft.experimental.hip.Sampler.sample_survivors` | missing | none | no GPU sampling |
| `clifft.experimental.hip.Sampler.sample` | missing | none | no GPU sampling |
| `clifft.experimental.hip.Sampler` | missing | none | no GPU sampling |
| `clifft.experimental.hip.compile` | missing | none | no GPU sampling |
| `clifft.experimental.hip.is_available` | missing | none | no GPU sampling |
| `clifft.experimental.hip.is_built` | missing | none | no GPU sampling |
| `clifft.noncomp.Classifier.__init__` | missing | none | no leakage/loss levels, partner errors or readout classifier |
| `clifft.noncomp.Classifier.matrix` | missing | none | no leakage/loss levels, partner errors or readout classifier |
| `clifft.noncomp.Classifier` | missing | none | no leakage/loss levels, partner errors or readout classifier |
| `clifft.noncomp.InteractionRule.__init__` | missing | none | no leakage/loss levels, partner errors or readout classifier |
| `clifft.noncomp.InteractionRule.effect` | missing | none | no leakage/loss levels, partner errors or readout classifier |
| `clifft.noncomp.InteractionRule.gate` | missing | none | no leakage/loss levels, partner errors or readout classifier |
| `clifft.noncomp.InteractionRule.source_operand` | missing | none | no leakage/loss levels, partner errors or readout classifier |
| `clifft.noncomp.InteractionRule.source_status` | missing | none | no leakage/loss levels, partner errors or readout classifier |
| `clifft.noncomp.InteractionRule` | missing | none | no leakage/loss levels, partner errors or readout classifier |
| `clifft.noncomp.Level.E` | missing | none | no leakage/loss levels, partner errors or readout classifier |
| `clifft.noncomp.Level.G` | missing | none | no leakage/loss levels, partner errors or readout classifier |
| `clifft.noncomp.Level.LEAK_E` | missing | none | no leakage/loss levels, partner errors or readout classifier |
| `clifft.noncomp.Level.LEAK_G` | missing | none | no leakage/loss levels, partner errors or readout classifier |
| `clifft.noncomp.Level.LOST` | missing | none | no leakage/loss levels, partner errors or readout classifier |
| `clifft.noncomp.Level` | missing | none | no leakage/loss levels, partner errors or readout classifier |
| `clifft.noncomp.Model.__init__` | missing | none | no leakage and loss model |
| `clifft.noncomp.Model` | missing | none | no leakage and loss model |
| `clifft.noncomp.NonComputationalProgram.__init__` | missing | none | no leakage and loss model |
| `clifft.noncomp.NonComputationalProgram.sample` | missing | none | no leakage and loss model |
| `clifft.noncomp.NonComputationalProgram` | missing | none | no leakage and loss model |
| `clifft.noncomp.NonComputationalSample.__init__` | missing | none | no leakage samples or herald columns |
| `clifft.noncomp.NonComputationalSample.__iter__` | missing | none | no leakage samples or herald columns |
| `clifft.noncomp.NonComputationalSample.batch_tuning` | missing | none | no leakage samples or herald columns |
| `clifft.noncomp.NonComputationalSample.detectors` | missing | none | no leakage samples or herald columns |
| `clifft.noncomp.NonComputationalSample.final_status` | missing | none | no leakage samples or herald columns |
| `clifft.noncomp.NonComputationalSample.heralds` | missing | none | no leakage samples or herald columns |
| `clifft.noncomp.NonComputationalSample.measurements` | missing | none | no leakage samples or herald columns |
| `clifft.noncomp.NonComputationalSample.num_detectors` | missing | none | no leakage samples or herald columns |
| `clifft.noncomp.NonComputationalSample.num_measurements` | missing | none | no leakage samples or herald columns |
| `clifft.noncomp.NonComputationalSample.num_observables` | missing | none | no leakage samples or herald columns |
| `clifft.noncomp.NonComputationalSample.num_qubits` | missing | none | no leakage samples or herald columns |
| `clifft.noncomp.NonComputationalSample.observables` | missing | none | no leakage samples or herald columns |
| `clifft.noncomp.NonComputationalSample.shots` | missing | none | no leakage samples or herald columns |
| `clifft.noncomp.NonComputationalSample.stats` | missing | none | no leakage samples or herald columns |
| `clifft.noncomp.NonComputationalSample.symbols` | missing | none | no leakage samples or herald columns |
| `clifft.noncomp.NonComputationalSample` | missing | none | no leakage samples or herald columns |
| `clifft.noncomp.PartnerEffect.__init__` | missing | none | no leakage/loss levels, partner errors or readout classifier |
| `clifft.noncomp.PartnerEffect.pauli` | missing | none | no leakage/loss levels, partner errors or readout classifier |
| `clifft.noncomp.PartnerEffect.spread_probability` | missing | none | no leakage/loss levels, partner errors or readout classifier |
| `clifft.noncomp.PartnerEffect` | missing | none | no leakage/loss levels, partner errors or readout classifier |
| `clifft.noncomp.QubitStatus.COMPUTATIONAL` | missing | none | no leakage/loss levels, partner errors or readout classifier |
| `clifft.noncomp.QubitStatus.LEAK_E` | missing | none | no leakage/loss levels, partner errors or readout classifier |
| `clifft.noncomp.QubitStatus.LEAK_G` | missing | none | no leakage/loss levels, partner errors or readout classifier |
| `clifft.noncomp.QubitStatus.LOST` | missing | none | no leakage/loss levels, partner errors or readout classifier |
| `clifft.noncomp.QubitStatus` | missing | none | no leakage/loss levels, partner errors or readout classifier |
| `clifft.noncomp.compile` | missing | none | no leakage and loss model |
| `clifft.noncomp.sample` | missing | none | no leakage and loss model |
| `clifft.parse_qasm2_file` | missing | none | no OpenQASM import |
| `clifft.parse_qasm2` | missing | none | no OpenQASM import |
| `clifft.record_probabilities` | missing | none | no exact probability of a chosen measurement record |
| `clifft.ActiveWidthSchedulePass.__init__` | not wanted | none | reorders work to shrink clifft's active statevector, which sdim does not have |
| `clifft.ActiveWidthSchedulePass.__repr__` | not wanted | none | dunder of a clifft object (printing, equality, pickling) |
| `clifft.ActiveWidthSchedulePass.applied` | not wanted | none | reorders work to shrink clifft's active statevector, which sdim does not have |
| `clifft.ActiveWidthSchedulePass.classification_probes` | not wanted | none | reorders work to shrink clifft's active statevector, which sdim does not have |
| `clifft.ActiveWidthSchedulePass.incumbent_dense_work` | not wanted | none | reorders work to shrink clifft's active statevector, which sdim does not have |
| `clifft.ActiveWidthSchedulePass.incumbent_peak` | not wanted | none | reorders work to shrink clifft's active statevector, which sdim does not have |
| `clifft.ActiveWidthSchedulePass.result_dense_work` | not wanted | none | reorders work to shrink clifft's active statevector, which sdim does not have |
| `clifft.ActiveWidthSchedulePass.result_peak` | not wanted | none | reorders work to shrink clifft's active statevector, which sdim does not have |
| `clifft.ActiveWidthSchedulePass.swept_ops` | not wanted | none | reorders work to shrink clifft's active statevector, which sdim does not have |
| `clifft.ActiveWidthSchedulePass` | not wanted | none | reorders work to shrink clifft's active statevector, which sdim does not have |
| `clifft.AstNode.__init__` | not wanted | none | dunders of clifft's parse node |
| `clifft.AstNode.__repr__` | not wanted | none | dunder of a clifft object (printing, equality, pickling) |
| `clifft.BasisBitstrings` | not wanted | none | type alias |
| `clifft.BatchTuningReport.__init__` | not wanted | none | clifft's tuning and execution settings |
| `clifft.BatchTuningReport.__repr__` | not wanted | none | dunder of a clifft object (printing, equality, pickling) |
| `clifft.BatchTuningReport.baseline_batch_size` | not wanted | none | clifft's tuning and execution settings |
| `clifft.BatchTuningReport.batch_size` | not wanted | none | clifft's tuning and execution settings |
| `clifft.BatchTuningReport.elapsed_seconds` | not wanted | none | clifft's tuning and execution settings |
| `clifft.BatchTuningReport.group_by_noise` | not wanted | none | clifft's tuning and execution settings |
| `clifft.BatchTuningReport.intra_shot_workers` | not wanted | none | clifft's tuning and execution settings |
| `clifft.BatchTuningReport.noise_preparation` | not wanted | none | clifft's tuning and execution settings |
| `clifft.BatchTuningReport.sharing` | not wanted | none | clifft's tuning and execution settings |
| `clifft.BatchTuningReport.shot_workers` | not wanted | none | clifft's tuning and execution settings |
| `clifft.BatchTuningReport.stop_reason` | not wanted | none | clifft's tuning and execution settings |
| `clifft.BatchTuningReport.sufficient_measurements` | not wanted | none | clifft's tuning and execution settings |
| `clifft.BatchTuningReport.trial_shots` | not wanted | none | clifft's tuning and execution settings |
| `clifft.BatchTuningReport.trials` | not wanted | none | clifft's tuning and execution settings |
| `clifft.BatchTuningReport` | not wanted | none | clifft's tuning and execution settings |
| `clifft.BatchTuningTrial.__init__` | not wanted | none | clifft's tuning and execution settings |
| `clifft.BatchTuningTrial.__repr__` | not wanted | none | dunder of a clifft object (printing, equality, pickling) |
| `clifft.BatchTuningTrial.batch_size` | not wanted | none | clifft's tuning and execution settings |
| `clifft.BatchTuningTrial.elapsed_seconds` | not wanted | none | clifft's tuning and execution settings |
| `clifft.BatchTuningTrial.group_by_noise` | not wanted | none | clifft's tuning and execution settings |
| `clifft.BatchTuningTrial.noise_preparation` | not wanted | none | clifft's tuning and execution settings |
| `clifft.BatchTuningTrial.setup_seconds` | not wanted | none | clifft's tuning and execution settings |
| `clifft.BatchTuningTrial.sharing` | not wanted | none | clifft's tuning and execution settings |
| `clifft.BatchTuningTrial.shot_workers` | not wanted | none | clifft's tuning and execution settings |
| `clifft.BatchTuningTrial.shots_per_second` | not wanted | none | clifft's tuning and execution settings |
| `clifft.BatchTuningTrial.shots` | not wanted | none | clifft's tuning and execution settings |
| `clifft.BatchTuningTrial.used_warmup` | not wanted | none | clifft's tuning and execution settings |
| `clifft.BatchTuningTrial.warmup_seconds` | not wanted | none | clifft's tuning and execution settings |
| `clifft.BatchTuningTrial.warmup_shots` | not wanted | none | clifft's tuning and execution settings |
| `clifft.BatchTuningTrial` | not wanted | none | clifft's tuning and execution settings |
| `clifft.Circuit.__repr__` | not wanted | none | dunder of a clifft object (printing, equality, pickling) |
| `clifft.GateType.CONTROL_TABLE` | not wanted | none | parser placeholder or dunder of clifft's enum |
| `clifft.GateType.UNKNOWN` | not wanted | none | parser placeholder or dunder of clifft's enum |
| `clifft.GateType.__repr__` | not wanted | none | parser placeholder or dunder of clifft's enum |
| `clifft.GateType.__str__` | not wanted | none | parser placeholder or dunder of clifft's enum |
| `clifft.HeisenbergOp.__init__` | not wanted | none | clifft's internal representation and execution plan |
| `clifft.HeisenbergOp.__repr__` | not wanted | none | dunder of a clifft object (printing, equality, pickling) |
| `clifft.HeisenbergOp.__str__` | not wanted | none | dunder of a clifft object (printing, equality, pickling) |
| `clifft.HeisenbergOp.as_dict` | not wanted | none | clifft's internal representation and execution plan |
| `clifft.HeisenbergOp.is_dagger` | not wanted | none | clifft's internal representation and execution plan |
| `clifft.HeisenbergOp.is_hidden` | not wanted | none | clifft's internal representation and execution plan |
| `clifft.HeisenbergOp.op_type` | not wanted | none | clifft's internal representation and execution plan |
| `clifft.HeisenbergOp.pauli_string` | not wanted | none | clifft's internal representation and execution plan |
| `clifft.HeisenbergOp.sign` | not wanted | none | clifft's internal representation and execution plan |
| `clifft.HeisenbergOp` | not wanted | none | clifft's internal representation and execution plan |
| `clifft.HirModule.__getitem__` | not wanted | none | clifft's internal representation and execution plan |
| `clifft.HirModule.__init__` | not wanted | none | clifft's internal representation and execution plan |
| `clifft.HirModule.__iter__` | not wanted | none | clifft's internal representation and execution plan |
| `clifft.HirModule.__len__` | not wanted | none | clifft's internal representation and execution plan |
| `clifft.HirModule.__repr__` | not wanted | none | dunder of a clifft object (printing, equality, pickling) |
| `clifft.HirModule.__str__` | not wanted | none | dunder of a clifft object (printing, equality, pickling) |
| `clifft.HirModule.as_dict` | not wanted | none | clifft's internal representation and execution plan |
| `clifft.HirModule.expected_detectors` | not wanted | none | clifft's internal representation and execution plan |
| `clifft.HirModule.expected_observables` | not wanted | none | clifft's internal representation and execution plan |
| `clifft.HirModule.num_detectors` | not wanted | none | clifft's internal representation and execution plan |
| `clifft.HirModule.num_exp_vals` | not wanted | none | clifft's internal representation and execution plan |
| `clifft.HirModule.num_measurements` | not wanted | none | clifft's internal representation and execution plan |
| `clifft.HirModule.num_observables` | not wanted | none | clifft's internal representation and execution plan |
| `clifft.HirModule.num_ops` | not wanted | none | clifft's internal representation and execution plan |
| `clifft.HirModule.num_qubits` | not wanted | none | clifft's internal representation and execution plan |
| `clifft.HirModule.num_t_gates` | not wanted | none | clifft's internal representation and execution plan |
| `clifft.HirModule.postselection_mask` | not wanted | none | clifft's internal representation and execution plan |
| `clifft.HirModule.source_map` | not wanted | none | clifft's internal representation and execution plan |
| `clifft.HirModule` | not wanted | none | clifft's internal representation and execution plan |
| `clifft.HirPass.__init__` | not wanted | none | plumbing of clifft's compiler passes |
| `clifft.HirPassManager.__init__` | not wanted | none | plumbing of clifft's compiler passes |
| `clifft.HirPassManager.add` | not wanted | none | plumbing of clifft's compiler passes |
| `clifft.HirPassManager.run` | not wanted | none | plumbing of clifft's compiler passes |
| `clifft.HirPassManager` | not wanted | none | plumbing of clifft's compiler passes |
| `clifft.HirPass` | not wanted | none | plumbing of clifft's compiler passes |
| `clifft.MeasurementRecords` | not wanted | none | type alias |
| `clifft.NoisePreparation.DENSE` | not wanted | none | clifft's tuning and execution settings |
| `clifft.NoisePreparation.SITE_ROWS` | not wanted | none | clifft's tuning and execution settings |
| `clifft.NoisePreparation.SITE_SPARSE` | not wanted | none | clifft's tuning and execution settings |
| `clifft.NoisePreparation.SPARSE` | not wanted | none | clifft's tuning and execution settings |
| `clifft.NoisePreparation.__repr__` | not wanted | none | dunder of a clifft object (printing, equality, pickling) |
| `clifft.NoisePreparation.__str__` | not wanted | none | dunder of a clifft object (printing, equality, pickling) |
| `clifft.NoisePreparation` | not wanted | none | clifft's tuning and execution settings |
| `clifft.OpType.CONDITIONAL_CLIFFORD` | not wanted | none | clifft's internal representation and execution plan |
| `clifft.OpType.CONDITIONAL_PAULI` | not wanted | none | clifft's internal representation and execution plan |
| `clifft.OpType.CONDITIONAL_ROTATION` | not wanted | none | clifft's internal representation and execution plan |
| `clifft.OpType.DETECTOR` | not wanted | none | clifft's internal representation and execution plan |
| `clifft.OpType.EXP_VAL` | not wanted | none | clifft's internal representation and execution plan |
| `clifft.OpType.INSTRUMENT` | not wanted | none | clifft's internal representation and execution plan |
| `clifft.OpType.MEASURE` | not wanted | none | clifft's internal representation and execution plan |
| `clifft.OpType.NOISE` | not wanted | none | clifft's internal representation and execution plan |
| `clifft.OpType.OBSERVABLE` | not wanted | none | clifft's internal representation and execution plan |
| `clifft.OpType.PHASE_ROTATION` | not wanted | none | clifft's internal representation and execution plan |
| `clifft.OpType.READOUT_NOISE` | not wanted | none | clifft's internal representation and execution plan |
| `clifft.OpType.RECORD_PARITY` | not wanted | none | clifft's internal representation and execution plan |
| `clifft.OpType.RECORD_TABLE` | not wanted | none | clifft's internal representation and execution plan |
| `clifft.OpType.T_GATE` | not wanted | none | clifft's internal representation and execution plan |
| `clifft.OpType.__repr__` | not wanted | none | dunder of a clifft object (printing, equality, pickling) |
| `clifft.OpType.__str__` | not wanted | none | dunder of a clifft object (printing, equality, pickling) |
| `clifft.OpType` | not wanted | none | clifft's internal representation and execution plan |
| `clifft.PeepholeFusionPass.__repr__` | not wanted | none | dunder of a clifft object (printing, equality, pickling) |
| `clifft.PhasePolynomialPass.__repr__` | not wanted | none | dunder of a clifft object (printing, equality, pickling) |
| `clifft.PlanView.__init__` | not wanted | none | clifft's internal representation and execution plan |
| `clifft.PlanView.__repr__` | not wanted | none | dunder of a clifft object (printing, equality, pickling) |
| `clifft.PlanView.fallback_reason` | not wanted | none | clifft's internal representation and execution plan |
| `clifft.PlanView.inspect_action` | not wanted | none | clifft's internal representation and execution plan |
| `clifft.PlanView.inspect` | not wanted | none | clifft's internal representation and execution plan |
| `clifft.PlanView.num_actions` | not wanted | none | clifft's internal representation and execution plan |
| `clifft.PlanView.peak_active_width` | not wanted | none | clifft's internal representation and execution plan |
| `clifft.PlanView.reconstruction_selected` | not wanted | none | clifft's internal representation and execution plan |
| `clifft.PlanView.uses_runtime_frame` | not wanted | none | clifft's internal representation and execution plan |
| `clifft.PlanView` | not wanted | none | clifft's internal representation and execution plan |
| `clifft.Program.__repr__` | not wanted | none | dunder of a clifft object (printing, equality, pickling) |
| `clifft.Program.has_postselection` | not wanted | none | sdim post-selects at sample time |
| `clifft.Program.inspect_action` | not wanted | none | inspection of clifft's execution plan |
| `clifft.Program.inspect` | not wanted | none | inspection of clifft's execution plan |
| `clifft.Program.original_plan` | not wanted | none | inspection of clifft's execution plan |
| `clifft.Program.peak_active_width` | not wanted | none | inspection of clifft's execution plan |
| `clifft.Program.peak_rank` | not wanted | none | inspection of clifft's execution plan |
| `clifft.Program.runtime_frame_fallback_reason` | not wanted | none | inspection of clifft's execution plan |
| `clifft.Program.sampling_plan` | not wanted | none | inspection of clifft's execution plan |
| `clifft.Qasm2Import.__repr__` | not wanted | none | dunder of a clifft object (printing, equality, pickling) |
| `clifft.SampleResult.__repr__` | not wanted | none | dunder of a clifft object (printing, equality, pickling) |
| `clifft.SampleResult.batch_tuning` | not wanted | none | clifft's tuning and execution settings |
| `clifft.SampleResult.execution` | not wanted | none | clifft's tuning and execution settings |
| `clifft.SamplingExecution.__eq__` | not wanted | none | dunder of a clifft object (printing, equality, pickling) |
| `clifft.SamplingExecution.__init__` | not wanted | none | clifft's tuning and execution settings |
| `clifft.SamplingExecution.__repr__` | not wanted | none | dunder of a clifft object (printing, equality, pickling) |
| `clifft.SamplingExecution.batch_size` | not wanted | none | clifft's tuning and execution settings |
| `clifft.SamplingExecution.bit_packed` | not wanted | none | clifft's tuning and execution settings |
| `clifft.SamplingExecution.executor` | not wanted | none | clifft's tuning and execution settings |
| `clifft.SamplingExecution.group_by_noise` | not wanted | none | clifft's tuning and execution settings |
| `clifft.SamplingExecution.intra_shot_workers` | not wanted | none | clifft's tuning and execution settings |
| `clifft.SamplingExecution.keep_records` | not wanted | none | clifft's tuning and execution settings |
| `clifft.SamplingExecution.max_worker_state_bytes` | not wanted | none | clifft's tuning and execution settings |
| `clifft.SamplingExecution.noise_preparation` | not wanted | none | clifft's tuning and execution settings |
| `clifft.SamplingExecution.sharing` | not wanted | none | clifft's tuning and execution settings |
| `clifft.SamplingExecution.shot_workers` | not wanted | none | clifft's tuning and execution settings |
| `clifft.SamplingExecution` | not wanted | none | clifft's tuning and execution settings |
| `clifft.StatevectorSqueezePass.__init__` | not wanted | none | reorders work to shrink clifft's active statevector, which sdim does not have |
| `clifft.StatevectorSqueezePass` | not wanted | none | reorders work to shrink clifft's active statevector, which sdim does not have |
| `clifft.Target.__init__` | not wanted | none | dunders of clifft's target |
| `clifft.Target.__repr__` | not wanted | none | dunder of a clifft object (printing, equality, pickling) |
| `clifft.active_width_trace` | not wanted | none | size of clifft's active statevector |
| `clifft.default_hir_pass_manager` | not wanted | none | plumbing of clifft's compiler passes |
| `clifft.experimental.cuda.Precision` | not wanted | none | GPU backend's device, tier, memory and size fields |
| `clifft.experimental.cuda.Program.__init__` | not wanted | none | GPU backend's device, tier, memory and size fields |
| `clifft.experimental.cuda.Program.__repr__` | not wanted | none | dunder of a clifft object (printing, equality, pickling) |
| `clifft.experimental.cuda.Program.has_postselection` | not wanted | none | GPU backend's device, tier, memory and size fields |
| `clifft.experimental.cuda.Program.inspect` | not wanted | none | GPU backend's device, tier, memory and size fields |
| `clifft.experimental.cuda.Program.num_actions` | not wanted | none | GPU backend's device, tier, memory and size fields |
| `clifft.experimental.cuda.Program.num_detectors` | not wanted | none | GPU backend's device, tier, memory and size fields |
| `clifft.experimental.cuda.Program.num_exp_vals` | not wanted | none | GPU backend's device, tier, memory and size fields |
| `clifft.experimental.cuda.Program.num_measurements` | not wanted | none | GPU backend's device, tier, memory and size fields |
| `clifft.experimental.cuda.Program.num_observables` | not wanted | none | GPU backend's device, tier, memory and size fields |
| `clifft.experimental.cuda.Program.num_records` | not wanted | none | GPU backend's device, tier, memory and size fields |
| `clifft.experimental.cuda.Program.packed_bytes` | not wanted | none | GPU backend's device, tier, memory and size fields |
| `clifft.experimental.cuda.Program.peak_active_width` | not wanted | none | GPU backend's device, tier, memory and size fields |
| `clifft.experimental.cuda.ReplayResult.__eq__` | not wanted | none | dunder of a clifft object (printing, equality, pickling) |
| `clifft.experimental.cuda.ReplayResult.__repr__` | not wanted | none | dunder of a clifft object (printing, equality, pickling) |
| `clifft.experimental.cuda.Sampler.allocated_device_bytes` | not wanted | none | GPU backend's device, tier, memory and size fields |
| `clifft.experimental.cuda.Sampler.max_batch_shots` | not wanted | none | GPU backend's device, tier, memory and size fields |
| `clifft.experimental.cuda.Sampler.max_concurrent_shots` | not wanted | none | GPU backend's device, tier, memory and size fields |
| `clifft.experimental.cuda.Sampler.precision` | not wanted | none | GPU backend's device, tier, memory and size fields |
| `clifft.experimental.cuda.Sampler.program` | not wanted | none | GPU backend's device, tier, memory and size fields |
| `clifft.experimental.cuda.Sampler.tier` | not wanted | none | GPU backend's device, tier, memory and size fields |
| `clifft.experimental.cuda.Tier` | not wanted | none | GPU backend's device, tier, memory and size fields |
| `clifft.experimental.cuda.backend_info` | not wanted | none | GPU backend's device, tier, memory and size fields |
| `clifft.experimental.cuda.lower` | not wanted | none | GPU backend's device, tier, memory and size fields |
| `clifft.experimental.cuda.selected_tier` | not wanted | none | GPU backend's device, tier, memory and size fields |
| `clifft.experimental.hip.Program.__init__` | not wanted | none | GPU backend's device, tier, memory and size fields |
| `clifft.experimental.hip.Program.__repr__` | not wanted | none | dunder of a clifft object (printing, equality, pickling) |
| `clifft.experimental.hip.Program.has_postselection` | not wanted | none | GPU backend's device, tier, memory and size fields |
| `clifft.experimental.hip.Program.inspect` | not wanted | none | GPU backend's device, tier, memory and size fields |
| `clifft.experimental.hip.Program.num_actions` | not wanted | none | GPU backend's device, tier, memory and size fields |
| `clifft.experimental.hip.Program.num_detectors` | not wanted | none | GPU backend's device, tier, memory and size fields |
| `clifft.experimental.hip.Program.num_exp_vals` | not wanted | none | GPU backend's device, tier, memory and size fields |
| `clifft.experimental.hip.Program.num_measurements` | not wanted | none | GPU backend's device, tier, memory and size fields |
| `clifft.experimental.hip.Program.num_observables` | not wanted | none | GPU backend's device, tier, memory and size fields |
| `clifft.experimental.hip.Program.num_records` | not wanted | none | GPU backend's device, tier, memory and size fields |
| `clifft.experimental.hip.Program.packed_bytes` | not wanted | none | GPU backend's device, tier, memory and size fields |
| `clifft.experimental.hip.Program.peak_active_width` | not wanted | none | GPU backend's device, tier, memory and size fields |
| `clifft.experimental.hip.ReplayResult.__eq__` | not wanted | none | dunder of a clifft object (printing, equality, pickling) |
| `clifft.experimental.hip.ReplayResult.__repr__` | not wanted | none | dunder of a clifft object (printing, equality, pickling) |
| `clifft.experimental.hip.Sampler.allocated_device_bytes` | not wanted | none | GPU backend's device, tier, memory and size fields |
| `clifft.experimental.hip.Sampler.max_batch_shots` | not wanted | none | GPU backend's device, tier, memory and size fields |
| `clifft.experimental.hip.Sampler.precision` | not wanted | none | GPU backend's device, tier, memory and size fields |
| `clifft.experimental.hip.Sampler.program` | not wanted | none | GPU backend's device, tier, memory and size fields |
| `clifft.experimental.hip.Sampler.tier` | not wanted | none | GPU backend's device, tier, memory and size fields |
| `clifft.experimental.hip.backend_info` | not wanted | none | GPU backend's device, tier, memory and size fields |
| `clifft.experimental.hip.lower` | not wanted | none | GPU backend's device, tier, memory and size fields |
| `clifft.experimental.hip.selected_tier` | not wanted | none | GPU backend's device, tier, memory and size fields |
| `clifft.lower` | not wanted | none | internal compiler stages |
| `clifft.noncomp.InteractionRule.__eq__` | not wanted | none | dunder of a clifft object (printing, equality, pickling) |
| `clifft.noncomp.InteractionRule.__getstate__` | not wanted | none | dunder of a clifft object (printing, equality, pickling) |
| `clifft.noncomp.InteractionRule.__repr__` | not wanted | none | dunder of a clifft object (printing, equality, pickling) |
| `clifft.noncomp.Model.__repr__` | not wanted | none | dunder of a clifft object (printing, equality, pickling) |
| `clifft.noncomp.NonComputationalProgram.explain` | not wanted | none | execution statistics of clifft's leakage sampler |
| `clifft.noncomp.NonComputationalProgram.strategy` | not wanted | none | execution statistics of clifft's leakage sampler |
| `clifft.noncomp.NonComputationalSample.__repr__` | not wanted | none | dunder of a clifft object (printing, equality, pickling) |
| `clifft.noncomp.NonComputationalStats.__eq__` | not wanted | none | dunder of a clifft object (printing, equality, pickling) |
| `clifft.noncomp.NonComputationalStats.__getstate__` | not wanted | none | dunder of a clifft object (printing, equality, pickling) |
| `clifft.noncomp.NonComputationalStats.__init__` | not wanted | none | execution statistics of clifft's leakage sampler |
| `clifft.noncomp.NonComputationalStats.__repr__` | not wanted | none | dunder of a clifft object (printing, equality, pickling) |
| `clifft.noncomp.NonComputationalStats.batch_size` | not wanted | none | execution statistics of clifft's leakage sampler |
| `clifft.noncomp.NonComputationalStats.continuation_compilations` | not wanted | none | execution statistics of clifft's leakage sampler |
| `clifft.noncomp.NonComputationalStats.fallback_reason` | not wanted | none | execution statistics of clifft's leakage sampler |
| `clifft.noncomp.NonComputationalStats.fixed_shots` | not wanted | none | execution statistics of clifft's leakage sampler |
| `clifft.noncomp.NonComputationalStats.initial_compilations` | not wanted | none | execution statistics of clifft's leakage sampler |
| `clifft.noncomp.NonComputationalStats.online_shots` | not wanted | none | execution statistics of clifft's leakage sampler |
| `clifft.noncomp.NonComputationalStats.online_state_growths` | not wanted | none | execution statistics of clifft's leakage sampler |
| `clifft.noncomp.NonComputationalStats.packed_batches` | not wanted | none | execution statistics of clifft's leakage sampler |
| `clifft.noncomp.NonComputationalStats.packed_classical_shots` | not wanted | none | execution statistics of clifft's leakage sampler |
| `clifft.noncomp.NonComputationalStats.packed_shots` | not wanted | none | execution statistics of clifft's leakage sampler |
| `clifft.noncomp.NonComputationalStats.packed_worker_bytes` | not wanted | none | execution statistics of clifft's leakage sampler |
| `clifft.noncomp.NonComputationalStats.peak_active_width` | not wanted | none | execution statistics of clifft's leakage sampler |
| `clifft.noncomp.NonComputationalStats.preparation_compilations` | not wanted | none | execution statistics of clifft's leakage sampler |
| `clifft.noncomp.NonComputationalStats.preparation_seconds` | not wanted | none | execution statistics of clifft's leakage sampler |
| `clifft.noncomp.NonComputationalStats.sampling_seconds` | not wanted | none | execution statistics of clifft's leakage sampler |
| `clifft.noncomp.NonComputationalStats.scalar_shots` | not wanted | none | execution statistics of clifft's leakage sampler |
| `clifft.noncomp.NonComputationalStats.strategy` | not wanted | none | execution statistics of clifft's leakage sampler |
| `clifft.noncomp.NonComputationalStats.trajectory_shots` | not wanted | none | execution statistics of clifft's leakage sampler |
| `clifft.noncomp.NonComputationalStats.workers` | not wanted | none | execution statistics of clifft's leakage sampler |
| `clifft.noncomp.NonComputationalStats` | not wanted | none | execution statistics of clifft's leakage sampler |
| `clifft.noncomp.PartnerEffect.__eq__` | not wanted | none | dunder of a clifft object (printing, equality, pickling) |
| `clifft.noncomp.PartnerEffect.__getstate__` | not wanted | none | dunder of a clifft object (printing, equality, pickling) |
| `clifft.noncomp.PartnerEffect.__repr__` | not wanted | none | dunder of a clifft object (printing, equality, pickling) |
| `clifft.runtime_isa` | not wanted | none | clifft's tuning and execution settings |
| `clifft.trace` | not wanted | none | internal compiler stages |

## lagsim 0.1.0

| name | state | sdim name | note |
|---|---|---|---|
| `lagsim.AffFrame.__init__` | has | sdim.Program.sample_measurements | batch sampling of measurement records |
| `lagsim.AffFrame.__repr__` | has | sdim.Program.sample_measurements | batch sampling of measurement records |
| `lagsim.AffFrame` | has | sdim.Program.sample_measurements | batch sampling of measurement records |
| `lagsim.Circuit.__init__` | has | sdim.Circuit | qudit Clifford circuit |
| `lagsim.Circuit.__repr__` | has | sdim.Circuit | text form |
| `lagsim.Circuit.__str__` | has | sdim.Circuit | text form |
| `lagsim.Circuit.addGate` | has | sdim.Circuit.add_gate | add_gate |
| `lagsim.Circuit.applyGate` | has | sdim.Program.apply_gate | one gate on the simulator state |
| `lagsim.Circuit.c` | has | sdim.Circuit.add_gate | add_gate |
| `lagsim.Circuit.h` | has | sdim.Circuit.add_gate | add_gate |
| `lagsim.Circuit.m` | has | sdim.Circuit.add_gate | add_gate |
| `lagsim.Circuit.random` | has | sdim.generate_random_clifford_circuit | random Clifford circuit |
| `lagsim.Circuit.runAff` | has | sdim.Program.sample_measurements | frame and other batch methods |
| `lagsim.Circuit.runN` | has | sdim.Program.simulate | tableau shots |
| `lagsim.Circuit.runPauli` | has | sdim.Program.sample_measurements | frame and other batch methods |
| `lagsim.Circuit.runTableau` | has | sdim.Program.simulate | tableau shots |
| `lagsim.Circuit.s` | has | sdim.Circuit.add_gate | add_gate |
| `lagsim.Circuit.toCirq` | has | sdim.circuit_io.circuit_to_cirq_circuit | cirq export |
| `lagsim.Circuit.x` | has | sdim.Circuit.add_gate | add_gate |
| `lagsim.Circuit.z` | has | sdim.Circuit.add_gate | add_gate |
| `lagsim.Circuit` | has | sdim.Circuit | qudit Clifford circuit |
| `lagsim.Gate.__init__` | has | sdim.circuit.CircuitInstruction | one instruction of a circuit |
| `lagsim.Gate.__repr__` | has | sdim.circuit.CircuitInstruction | one instruction of a circuit |
| `lagsim.Gate.__str__` | has | sdim.circuit.CircuitInstruction | one instruction of a circuit |
| `lagsim.GateType.C` | has | sdim.Circuit.add_gate | gate names |
| `lagsim.GateType.H` | has | sdim.Circuit.add_gate | gate names |
| `lagsim.GateType.M` | has | sdim.Circuit.add_gate | gate names |
| `lagsim.GateType.S` | has | sdim.Circuit.add_gate | gate names |
| `lagsim.GateType.X` | has | sdim.Circuit.add_gate | gate names |
| `lagsim.GateType.Z` | has | sdim.Circuit.add_gate | gate names |
| `lagsim.GateType` | has | sdim.Circuit.add_gate | gate names |
| `lagsim.Gate` | has | sdim.circuit.CircuitInstruction | one instruction of a circuit |
| `lagsim.PauliFrame.__init__` | has | sdim.Program.sample_measurements | method='frame' is a Pauli frame simulator |
| `lagsim.PauliFrame` | has | sdim.Program.sample_measurements | method='frame' is a Pauli frame simulator |
| `lagsim.TableauSim.__init__` | has | sdim.Program | tableau simulator |
| `lagsim.TableauSim.__repr__` | has | sdim.Program | tableau simulator |
| `lagsim.TableauSim.c` | has | sdim.Circuit.add_gate | gate, or Program.apply_gate |
| `lagsim.TableauSim.detMeasure` | has | sdim.Program.simulate | outcome and a deterministic flag |
| `lagsim.TableauSim.h` | has | sdim.Circuit.add_gate | gate, or Program.apply_gate |
| `lagsim.TableauSim.measure` | has | sdim.Program.simulate | outcome and a deterministic flag |
| `lagsim.TableauSim.s` | has | sdim.Circuit.add_gate | gate, or Program.apply_gate |
| `lagsim.TableauSim.x` | has | sdim.Circuit.add_gate | gate, or Program.apply_gate |
| `lagsim.TableauSim.z` | has | sdim.Circuit.add_gate | gate, or Program.apply_gate |
| `lagsim.TableauSim` | has | sdim.Program | tableau simulator |
| `lagsim.AffFrame.c_a` | partly | sdim.Circuit.add_gate | no power argument: repeat the gate or wrap it in MUL; no per-shot powers |
| `lagsim.AffFrame.c` | partly | sdim.Circuit.add_gate | gate of a circuit; no interactive batch frame |
| `lagsim.AffFrame.h` | partly | sdim.Circuit.add_gate | gate of a circuit; no interactive batch frame |
| `lagsim.AffFrame.m` | partly | sdim.Program.sample_measurements | whole circuits only; no interactive frame |
| `lagsim.AffFrame.s_a` | partly | sdim.Circuit.add_gate | no power argument: repeat the gate or wrap it in MUL; no per-shot powers |
| `lagsim.AffFrame.s` | partly | sdim.Circuit.add_gate | gate of a circuit; no interactive batch frame |
| `lagsim.AffFrame.x_a` | partly | sdim.Circuit.add_gate | no power argument: repeat the gate or wrap it in MUL; no per-shot powers |
| `lagsim.AffFrame.x` | partly | sdim.Circuit.add_gate | gate of a circuit; no interactive batch frame |
| `lagsim.AffFrame.z_a` | partly | sdim.Circuit.add_gate | no power argument: repeat the gate or wrap it in MUL; no per-shot powers |
| `lagsim.AffFrame.z` | partly | sdim.Circuit.add_gate | gate of a circuit; no interactive batch frame |
| `lagsim.Circuit.__len__` | partly | sdim.Circuit.operations | len of the operations list |
| `lagsim.Circuit.c_a` | partly | sdim.Circuit.add_gate | no power argument: repeat the gate or use MUL |
| `lagsim.Circuit.s_a` | partly | sdim.Circuit.add_gate | no power argument: repeat the gate or use MUL |
| `lagsim.Circuit.x_a` | partly | sdim.Circuit.add_gate | no power argument: repeat the gate or use MUL |
| `lagsim.Circuit.z_a` | partly | sdim.Circuit.add_gate | no power argument: repeat the gate or use MUL |
| `lagsim.GateType.CA` | partly | sdim.Circuit.add_gate | no power argument: repeat the gate or use MUL |
| `lagsim.GateType.SA` | partly | sdim.Circuit.add_gate | no power argument: repeat the gate or use MUL |
| `lagsim.GateType.XA` | partly | sdim.Circuit.add_gate | no power argument: repeat the gate or use MUL |
| `lagsim.GateType.ZA` | partly | sdim.Circuit.add_gate | no power argument: repeat the gate or use MUL |
| `lagsim.PauliFrame.apply_gate` | partly | sdim.Program.sample_measurements | whole circuits only; no interactive frame |
| `lagsim.PauliFrame.measure` | partly | sdim.Program.sample_measurements | whole circuits only; no interactive frame |
| `lagsim.TableauSim.c_a` | partly | sdim.Circuit.add_gate | no power argument: repeat the gate or wrap it in MUL; no per-shot powers |
| `lagsim.TableauSim.s_a` | partly | sdim.Circuit.add_gate | no power argument: repeat the gate or wrap it in MUL; no per-shot powers |
| `lagsim.TableauSim.x_a` | partly | sdim.Circuit.add_gate | no power argument: repeat the gate or wrap it in MUL; no per-shot powers |
| `lagsim.TableauSim.z_a` | partly | sdim.Circuit.add_gate | no power argument: repeat the gate or wrap it in MUL; no per-shot powers |
| `lagsim.AffFrame.lazy_modulo` | not wanted | none | internal overflow handling |
| `lagsim.Circuit.removeParams` | not wanted | none | rewrites lagsim's own parametrised gates |
| `lagsim.Circuit.toSdim` | not wanted | none | conversion to sdim itself |
| `lagsim.GateType.has_multi_index` | not wanted | none | flags of lagsim's enum |
| `lagsim.GateType.has_param` | not wanted | none | flags of lagsim's enum |
| `lagsim.GateType.quantum` | not wanted | none | flags of lagsim's enum |
| `lagsim.PauliFrame.lazy_modulo` | not wanted | none | internal overflow handling |
| `lagsim.TableauSim.lazy_modulo` | not wanted | none | internal overflow handling |
| `lagsim.utils.assureOddPrime` | not wanted | none | argument checks |
| `lagsim.utils.assureValidIndex` | not wanted | none | argument checks |
| `lagsim.utils.isDim` | not wanted | none | argument checks |
| `lagsim.utils.isInteger` | not wanted | none | argument checks |

## pymatching 2.4.0

| name | state | sdim name | note |
|---|---|---|---|
| `pymatching.Matching.add_noise` | has | sdim.dem.DetectorErrorModel.sample | samples errors' syndromes and observables from the DEM |
| `pymatching.Matching.num_detectors` | has | sdim.dem.DetectorErrorModel | num_detectors and num_observables |
| `pymatching.Matching.num_fault_ids` | has | sdim.dem.DetectorErrorModel | num_detectors and num_observables |
| `pymatching.Matching.num_nodes` | has | sdim.dem.DetectorErrorModel | num_detectors and num_observables |
| `pymatching.set_seed` | has | sdim.dem.DetectorErrorModel.compile_sampler | seed argument of the samplers |
| `pymatching.Matching.__init__` | partly | shepherd.decoders.pymatching_binarized_qudit_syndromes.MatchingDecoder | built from a sdim DEM only, not from a matrix or graph |
| `pymatching.Matching.add_boundary_edge` | partly | sdim.dem.ErrorMechanism | add a mechanism to the DEM; weight comes from its probability, not set directly |
| `pymatching.Matching.add_edge` | partly | sdim.dem.ErrorMechanism | add a mechanism to the DEM; weight comes from its probability, not set directly |
| `pymatching.Matching.decode_batch` | partly | shepherd.decoders.pymatching_binarized_qudit_syndromes.CompiledMatchingDecoder.decode_shots | predictions only: no return_weights, correlations or bit-packed rows; union_find is the qudit decoder |
| `pymatching.Matching.decode_to_edges_array` | partly | shepherd.decoders.pymatching_binarized_qudit_syndromes.CompiledMatchingDecoder.decode_shots_with_lines | names the DEM lines behind each prediction rather than detector pairs |
| `pymatching.Matching.decode` | partly | shepherd.decoders.pymatching_binarized_qudit_syndromes.CompiledMatchingDecoder.decode_shots | batch call only; no return_weight (soft output) and no enable_correlations |
| `pymatching.Matching.edges` | partly | sdim.dem.DetectorErrorModel.to_lines | the DEM's line mechanisms can be inspected, not the matching graph's edges and weights |
| `pymatching.Matching.from_check_matrix` | partly | sdim.dem.DetectorErrorModel | no check-matrix constructor: build ErrorMechanisms from the columns by hand, then decode |
| `pymatching.Matching.from_detector_error_model_file` | partly | shepherd.decoders.pymatching_binarized_qudit_syndromes.MatchingDecoder | takes a sdim DEM (read_from_file); no stim DEM with ^ parts at q>2 and no enable_correlations |
| `pymatching.Matching.from_detector_error_model` | partly | shepherd.decoders.pymatching_binarized_qudit_syndromes.MatchingDecoder | takes a sdim DEM (read_from_file); no stim DEM with ^ parts at q>2 and no enable_correlations |
| `pymatching.Matching.from_stim_circuit_file` | partly | shepherd.decoders.pymatching_binarized_qudit_syndromes.MatchingDecoder | sdim.stim_io reads the circuit, then from_circuit and compile_decoder_for_dem; no correlated matching |
| `pymatching.Matching.from_stim_circuit` | partly | shepherd.decoders.pymatching_binarized_qudit_syndromes.MatchingDecoder | sdim.stim_io reads the circuit, then from_circuit and compile_decoder_for_dem; no correlated matching |
| `pymatching.Matching.get_boundary_edge_data` | partly | sdim.dem.DetectorErrorModel.to_lines | the DEM's line mechanisms can be inspected, not the matching graph's edges and weights |
| `pymatching.Matching.get_edge_data` | partly | sdim.dem.DetectorErrorModel.to_lines | the DEM's line mechanisms can be inspected, not the matching graph's edges and weights |
| `pymatching.Matching.has_boundary_edge` | partly | sdim.dem.DetectorErrorModel.to_lines | the DEM's line mechanisms can be inspected, not the matching graph's edges and weights |
| `pymatching.Matching.has_edge` | partly | sdim.dem.DetectorErrorModel.to_lines | the DEM's line mechanisms can be inspected, not the matching graph's edges and weights |
| `pymatching.Matching.load_from_check_matrix` | partly | sdim.dem.DetectorErrorModel | no check-matrix constructor: build ErrorMechanisms from the columns by hand, then decode |
| `pymatching.Matching.num_edges` | partly | sdim.dem.DetectorErrorModel.to_lines | the DEM's line mechanisms can be inspected, not the matching graph's edges and weights |
| `pymatching.Matching` | partly | shepherd.decoders.pymatching_binarized_qudit_syndromes.MatchingDecoder | shepherd wraps PyMatching for a sdim DEM (values mod q, lifted); no graph object of sdim's own |
| `pymatching.Matching.decode_to_matched_dets_array` | missing | none | matched detector pairs are not returned |
| `pymatching.Matching.decode_to_matched_dets_dict` | missing | none | matched detector pairs are not returned |
| `pymatching.Matching.draw` | missing | none | no matching-graph drawing |
| `pymatching.Matching.from_networkx` | missing | none | no graph import or export |
| `pymatching.Matching.load_from_networkx` | missing | none | no graph import or export |
| `pymatching.Matching.load_from_retworkx` | missing | none | no graph import or export |
| `pymatching.Matching.load_from_rustworkx` | missing | none | no graph import or export |
| `pymatching.Matching.to_networkx` | missing | none | no graph import or export |
| `pymatching.Matching.to_retworkx` | missing | none | no graph import or export |
| `pymatching.Matching.to_rustworkx` | missing | none | no graph import or export |
| `pymatching.cli` | missing | none | no command that decodes a shot file (predict / count mistakes) |
| `pymatching.Matching.__repr__` | not wanted | none | repr of pymatching's object |
| `pymatching.Matching.boundary` | not wanted | none | bookkeeping of pymatching's graph; a sdim DEM states its sizes and has one boundary |
| `pymatching.Matching.ensure_num_fault_ids` | not wanted | none | bookkeeping of pymatching's graph; a sdim DEM states its sizes and has one boundary |
| `pymatching.Matching.set_boundary_nodes` | not wanted | none | bookkeeping of pymatching's graph; a sdim DEM states its sizes and has one boundary |
| `pymatching.rand_float` | not wanted | none | pymatching's internal random numbers |
| `pymatching.randomize` | not wanted | none | pymatching's internal random numbers |

## quickqudits 1.0.1

| name | state | sdim name | note |
|---|---|---|---|
| `quickqudits.CompositeTableau.measure_all` | has | sdim.WeylTableau | composite-dimension tableau, run through Program |
| `quickqudits.CompositeTableau.measure` | has | sdim.WeylTableau | composite-dimension tableau, run through Program |
| `quickqudits.CompositeTableau.sample_measurements_noisy_pf` | has | sdim.Program.sample_measurements | composite q included |
| `quickqudits.CompositeTableau.sample_measurements` | has | sdim.Program.sample_measurements | composite q included |
| `quickqudits.CompositeTableau` | has | sdim.WeylTableau | composite-dimension tableau, run through Program |
| `quickqudits.QuantumCircuit.CNOT` | has | sdim.Circuit.add_gate | CNOT, CZ, SWAP |
| `quickqudits.QuantumCircuit.CNOTdag` | has | sdim.Circuit.add_gate | CNOT_INV, CZ_INV, H_INV |
| `quickqudits.QuantumCircuit.CX` | has | sdim.Circuit.add_gate | CNOT, CZ, SWAP |
| `quickqudits.QuantumCircuit.CXdag` | has | sdim.Circuit.add_gate | CNOT_INV, CZ_INV, H_INV |
| `quickqudits.QuantumCircuit.CZ` | has | sdim.Circuit.add_gate | CNOT, CZ, SWAP |
| `quickqudits.QuantumCircuit.CZdag` | has | sdim.Circuit.add_gate | CNOT_INV, CZ_INV, H_INV |
| `quickqudits.QuantumCircuit.H` | has | sdim.Circuit.add_gate | H gate |
| `quickqudits.QuantumCircuit.Hdag` | has | sdim.Circuit.add_gate | CNOT_INV, CZ_INV, H_INV |
| `quickqudits.QuantumCircuit.I` | has | sdim.Circuit.add_gate | identity |
| `quickqudits.QuantumCircuit.Idag` | has | sdim.Circuit.add_gate | identity |
| `quickqudits.QuantumCircuit.M` | has | sdim.Circuit.add_gate | M and M_X |
| `quickqudits.QuantumCircuit.SWAP` | has | sdim.Circuit.add_gate | CNOT, CZ, SWAP |
| `quickqudits.QuantumCircuit.SWAPdag` | has | sdim.Circuit.add_gate | CNOT, CZ, SWAP |
| `quickqudits.QuantumCircuit.S` | has | sdim.Circuit.add_gate | P and P_INV (alias S) |
| `quickqudits.QuantumCircuit.Sdag` | has | sdim.Circuit.add_gate | P and P_INV (alias S) |
| `quickqudits.QuantumCircuit.X` | has | sdim.Circuit.add_gate | X and Z gates |
| `quickqudits.QuantumCircuit.Xdag` | has | sdim.Circuit.add_gate | X and Z gates |
| `quickqudits.QuantumCircuit.Z` | has | sdim.Circuit.add_gate | X and Z gates |
| `quickqudits.QuantumCircuit.Zdag` | has | sdim.Circuit.add_gate | X and Z gates |
| `quickqudits.QuantumCircuit.__copy__` | has | sdim.Circuit.copy | copy |
| `quickqudits.QuantumCircuit.__init__` | has | sdim.Circuit | Circuit(num_qudits, dimension) |
| `quickqudits.QuantumCircuit.__repr__` | has | sdim.Circuit | text form |
| `quickqudits.QuantumCircuit.__str__` | has | sdim.Circuit | text form |
| `quickqudits.QuantumCircuit.add_noise_channel` | has | sdim.Circuit.add_gate | N1 with prob or pauli_probs |
| `quickqudits.QuantumCircuit.append` | has | sdim.Circuit.add_gate | append a gate |
| `quickqudits.QuantumCircuit.clear_noise` | has | sdim.Circuit.without_noise | returns a copy |
| `quickqudits.QuantumCircuit.compose` | has | sdim.Circuit.__add__ | c1 + c2 and += |
| `quickqudits.QuantumCircuit.copy` | has | sdim.Circuit.copy | copy |
| `quickqudits.QuantumCircuit.measure_all` | has | sdim.Circuit.add_gate | M on the listed qudits |
| `quickqudits.QuantumCircuit.measure` | has | sdim.Circuit.add_gate | M on the listed qudits |
| `quickqudits.QuantumCircuit` | has | sdim.Circuit | circuit container |
| `quickqudits.Tableau.__repr__` | has | sdim.ExtendedTableau.print_tableau | text form of the tableau |
| `quickqudits.Tableau.__str__` | has | sdim.ExtendedTableau.print_tableau | text form of the tableau |
| `quickqudits.Tableau.apply_circuit` | has | sdim.Program.append_circuit | Program holds the tableau |
| `quickqudits.Tableau.apply_gate` | has | sdim.Program.apply_gate | one gate on the tableau |
| `quickqudits.Tableau.d` | has | sdim.ExtendedTableau | dimension and num_qudits |
| `quickqudits.Tableau.full_state` | has | sdim.Program | a new Program starts in \|0...0> |
| `quickqudits.Tableau.n` | has | sdim.ExtendedTableau | dimension and num_qudits |
| `quickqudits.Tableau.pretty` | has | sdim.ExtendedTableau.print_tableau | text form of the tableau |
| `quickqudits.Tableau.print_stabilizers` | has | sdim.ExtendedTableau.print_tableau | text form of the tableau |
| `quickqudits.Tableau.sample_measurements_noise_push` | has | sdim.Program.sample_measurements | noisy sampling with the frame or tableau method |
| `quickqudits.Tableau.sample_measurements_noisy_naive` | has | sdim.Program.sample_measurements | noisy sampling with the frame or tableau method |
| `quickqudits.Tableau.sample_measurements_noisy_pf` | has | sdim.Program.sample_measurements | noisy sampling with the frame or tableau method |
| `quickqudits.Tableau.sample_measurements` | has | sdim.Program.sample_measurements | noisy sampling with the frame or tableau method |
| `quickqudits.Tableau.zero_state` | has | sdim.Program | a new Program starts in \|0...0> |
| `quickqudits.Tableau` | has | sdim.ExtendedTableau | stabilizer tableau (WeylTableau at composite q) |
| `quickqudits.gate_class.NoiseChannel.__init__` | has | sdim.Circuit.add_gate | N1 and N2 |
| `quickqudits.gate_class.NoiseChannel` | has | sdim.Circuit.add_gate | N1 and N2 |
| `quickqudits.gates.CNOT` | has | sdim.unitary.generate_cnot_matrix | matrix of the gate |
| `quickqudits.gates.H` | has | sdim.unitary.generate_h_matrix | matrix of the gate |
| `quickqudits.gates.I_dag` | has | sdim.unitary.generate_identity_matrix | matrix of the gate |
| `quickqudits.gates.I` | has | sdim.unitary.generate_identity_matrix | matrix of the gate |
| `quickqudits.gates.S` | has | sdim.unitary.generate_p_matrix | matrix of the gate |
| `quickqudits.gates.X` | has | sdim.unitary.generate_x_matrix | matrix of the gate |
| `quickqudits.gates.Z` | has | sdim.unitary.generate_z_matrix | matrix of the gate |
| `quickqudits.io.circuit_io.load_circuit` | has | sdim.read_circuit | .chp files (not quickqudits' format) |
| `quickqudits.io.circuit_io.save_circuit` | has | sdim.write_circuit | .chp files (not quickqudits' format) |
| `quickqudits.predefined_gates.CNOT_gate` | has | sdim.Circuit.add_gate | CNOT, CZ, SWAP |
| `quickqudits.predefined_gates.CZ_gate` | has | sdim.Circuit.add_gate | CNOT, CZ, SWAP |
| `quickqudits.predefined_gates.H_gate` | has | sdim.Circuit.add_gate | H gate |
| `quickqudits.predefined_gates.I_gate` | has | sdim.Circuit.add_gate | identity |
| `quickqudits.predefined_gates.M_gate` | has | sdim.Circuit.add_gate | M and M_X |
| `quickqudits.predefined_gates.NOISE_gate` | has | sdim.Circuit.add_gate | N1 |
| `quickqudits.predefined_gates.SWAP_gate` | has | sdim.Circuit.add_gate | CNOT, CZ, SWAP |
| `quickqudits.predefined_gates.S_gate` | has | sdim.Circuit.add_gate | P and P_INV (alias S) |
| `quickqudits.predefined_gates.X_gate` | has | sdim.Circuit.add_gate | X and Z gates |
| `quickqudits.predefined_gates.Z_gate` | has | sdim.Circuit.add_gate | X and Z gates |
| `quickqudits.utils.random_circuits.random_circuit` | has | sdim.generate_random_clifford_circuit | random Clifford circuits |
| `quickqudits.utils.tableau_utils.warmup_numba` | has | sdim.precompile.precompile | fills the numba cache |
| `quickqudits.QuantumCircuit.W` | partly | sdim.Circuit.add_gate | no Y or Weyl gate: repeat X and Z (a phase differs) |
| `quickqudits.QuantumCircuit.Wdag` | partly | sdim.Circuit.add_gate | no Y or Weyl gate: repeat X and Z (a phase differs) |
| `quickqudits.QuantumCircuit.Y` | partly | sdim.Circuit.add_gate | no Y or Weyl gate: repeat X and Z (a phase differs) |
| `quickqudits.QuantumCircuit.Ydag` | partly | sdim.Circuit.add_gate | no Y or Weyl gate: repeat X and Z (a phase differs) |
| `quickqudits.QuantumCircuit.__getitem__` | partly | sdim.Circuit.operations | indexed through the operations list; Circuit itself is not a sequence |
| `quickqudits.QuantumCircuit.__iter__` | partly | sdim.Circuit.operations | indexed through the operations list; Circuit itself is not a sequence |
| `quickqudits.QuantumCircuit.__len__` | partly | sdim.Circuit.operations | indexed through the operations list; Circuit itself is not a sequence |
| `quickqudits.QuantumCircuit.add_noise_global` | partly | shepherd.noise_model.NoiseModel.apply | shepherd adds noise by gate type and idling, not at chosen columns |
| `quickqudits.QuantumCircuit.add_noise_layer` | partly | shepherd.noise_model.NoiseModel.apply | shepherd adds noise by gate type and idling, not at chosen columns |
| `quickqudits.QuantumCircuit.change_dim` | partly | sdim.Circuit.from_operation_list | rebuild the circuit at another dimension; a tableau is not converted |
| `quickqudits.QuantumCircuit.delete_at_position` | partly | sdim.Circuit.operations | plain list operations on operations; no column scheduling |
| `quickqudits.QuantumCircuit.delete` | partly | sdim.Circuit.operations | plain list operations on operations; no column scheduling |
| `quickqudits.QuantumCircuit.draw` | partly | sdim.circuit_io.circuit_to_cirq_circuit | cirq text diagram without noise or annotations |
| `quickqudits.QuantumCircuit.execute` | partly | sdim.circuit_io.cirq_statevector_from_circuit | dense noiseless state from \|0>; no initial state argument |
| `quickqudits.QuantumCircuit.find` | partly | sdim.Circuit.operations | plain list operations on operations; no column scheduling |
| `quickqudits.QuantumCircuit.get_unitary` | partly | sdim.circuit_io.circuit_to_cirq_circuit | cirq.unitary of the exported circuit; not a sdim call |
| `quickqudits.QuantumCircuit.insert_at_position` | partly | sdim.Circuit.operations | plain list operations on operations; no column scheduling |
| `quickqudits.QuantumCircuit.insert_noise_at_coords` | partly | shepherd.noise_model.NoiseModel.apply | shepherd adds noise by gate type and idling, not at chosen columns |
| `quickqudits.QuantumCircuit.insert_noise_channel` | partly | sdim.Circuit.operations | edit the operations list by index; no (qudit, column) coordinates |
| `quickqudits.QuantumCircuit.insert` | partly | sdim.Circuit.operations | plain list operations on operations; no column scheduling |
| `quickqudits.QuantumCircuit.ops` | partly | sdim.Circuit.operations | indexed through the operations list; Circuit itself is not a sequence |
| `quickqudits.QuantumCircuit.replace_at_position` | partly | sdim.Circuit.operations | plain list operations on operations; no column scheduling |
| `quickqudits.QuantumCircuit.replace_noise_channel` | partly | sdim.Circuit.operations | edit the operations list by index; no (qudit, column) coordinates |
| `quickqudits.QuantumCircuit.replace` | partly | sdim.Circuit.operations | plain list operations on operations; no column scheduling |
| `quickqudits.QuantumCircuit.sample` | partly | sdim.Program.sample_measurements | samples measurement records; no initial state vector |
| `quickqudits.QuantumCircuit.size` | partly | sdim.Circuit.operations | len of the list, which counts measurements and annotations too |
| `quickqudits.Tableau.X` | partly | sdim.ExtendedTableau | x_block, z_block and phase_vector arrays; no row accessor |
| `quickqudits.Tableau.Z` | partly | sdim.ExtendedTableau | x_block, z_block and phase_vector arrays; no row accessor |
| `quickqudits.Tableau.__getitem__` | partly | sdim.ExtendedTableau | x_block, z_block and phase_vector arrays; no row accessor |
| `quickqudits.Tableau.__init__` | partly | sdim.ExtendedTableau | constructor takes blocks, in sdim's prime-dimension form |
| `quickqudits.Tableau.change_dim` | partly | sdim.Circuit.from_operation_list | rebuild the circuit at another dimension; a tableau is not converted |
| `quickqudits.Tableau.copy` | partly | sdim.ExtendedTableau | no copy method; copy.deepcopy works |
| `quickqudits.Tableau.from_rows` | partly | sdim.ExtendedTableau | constructor takes blocks, in sdim's prime-dimension form |
| `quickqudits.Tableau.get_row` | partly | sdim.ExtendedTableau | x_block, z_block and phase_vector arrays; no row accessor |
| `quickqudits.Tableau.measure_all` | partly | sdim.Program.simulate | measures; a desired outcome cannot be forced |
| `quickqudits.Tableau.measure` | partly | sdim.Program.simulate | measures; a desired outcome cannot be forced |
| `quickqudits.Tableau.measurement_kinds` | partly | sdim.program.MeasurementResult | deterministic flag after measuring; no query that leaves the state alone |
| `quickqudits.Tableau.tau_exp` | partly | sdim.ExtendedTableau | x_block, z_block and phase_vector arrays; no row accessor |
| `quickqudits.Tableau.to_probvector_exact` | partly | sdim.circuit_io.cirq_statevector_from_circuit | \|amplitudes\|^2 of the noiseless circuit's state; nothing from a tableau |
| `quickqudits.Tableau.to_probvector_noise_push` | partly | sdim.Program.sample_measurements | histogram the samples; no probability-vector call |
| `quickqudits.Tableau.to_probvector_noisy_naive` | partly | sdim.Program.sample_measurements | histogram the samples; no probability-vector call |
| `quickqudits.Tableau.to_probvector_noisy_pf` | partly | sdim.Program.sample_measurements | histogram the samples; no probability-vector call |
| `quickqudits.Tableau.to_probvector` | partly | sdim.Program.sample_measurements | histogram the samples; no probability-vector call |
| `quickqudits.Tableau.to_statevector` | partly | sdim.circuit_io.cirq_statevector_from_circuit | from the circuit, not from a tableau |
| `quickqudits.gate_class.Gate.matrix` | partly | sdim.unitary | generate_*_matrix functions and cirq gates |
| `quickqudits.gate_class.Gate` | partly | sdim.gatedata.Gate | sdim's gate records; no user-defined matrix gates |
| `quickqudits.gates.CNOT_dag` | partly | sdim.circuit_io.circuit_to_cirq_circuit | no matrix function: cirq.unitary of a one-gate circuit (Y only as X and Z) |
| `quickqudits.gates.CZ_dag` | partly | sdim.circuit_io.circuit_to_cirq_circuit | no matrix function: cirq.unitary of a one-gate circuit (Y only as X and Z) |
| `quickqudits.gates.CZ` | partly | sdim.circuit_io.circuit_to_cirq_circuit | no matrix function: cirq.unitary of a one-gate circuit (Y only as X and Z) |
| `quickqudits.gates.H_dag` | partly | sdim.circuit_io.circuit_to_cirq_circuit | no matrix function: cirq.unitary of a one-gate circuit (Y only as X and Z) |
| `quickqudits.gates.SWAP_dag` | partly | sdim.circuit_io.circuit_to_cirq_circuit | no matrix function: cirq.unitary of a one-gate circuit (Y only as X and Z) |
| `quickqudits.gates.SWAP` | partly | sdim.circuit_io.circuit_to_cirq_circuit | no matrix function: cirq.unitary of a one-gate circuit (Y only as X and Z) |
| `quickqudits.gates.S_dag` | partly | sdim.circuit_io.circuit_to_cirq_circuit | no matrix function: cirq.unitary of a one-gate circuit (Y only as X and Z) |
| `quickqudits.gates.W_dag` | partly | sdim.unitary.weyl_matrix | Weyl matrix; its phase convention may differ |
| `quickqudits.gates.W` | partly | sdim.unitary.weyl_matrix | Weyl matrix; its phase convention may differ |
| `quickqudits.gates.X_dag` | partly | sdim.circuit_io.circuit_to_cirq_circuit | no matrix function: cirq.unitary of a one-gate circuit (Y only as X and Z) |
| `quickqudits.gates.Y_dag` | partly | sdim.circuit_io.circuit_to_cirq_circuit | no matrix function: cirq.unitary of a one-gate circuit (Y only as X and Z) |
| `quickqudits.gates.Y` | partly | sdim.circuit_io.circuit_to_cirq_circuit | no matrix function: cirq.unitary of a one-gate circuit (Y only as X and Z) |
| `quickqudits.gates.Z_dag` | partly | sdim.circuit_io.circuit_to_cirq_circuit | no matrix function: cirq.unitary of a one-gate circuit (Y only as X and Z) |
| `quickqudits.predefined_gates.W_gate` | partly | sdim.Circuit.add_gate | no Weyl gate: repeat X and Z |
| `quickqudits.predefined_gates.Y_gate` | partly | sdim.stim_io.from_stim | no Y gate: read from Stim as X then Z, which differs by a phase |
| `quickqudits.utils.circuit_utils.encoding_circuit` | partly | shepherd.qecc.QECC.encoding | encoder of a shepherd code by stabilizer projection, not this article's circuit |
| `quickqudits.utils.fidelity.fidelity_np` | partly | sdim.magic.compile_fidelity | exact fidelity of an unmeasured output register (prime q); not computational-basis fidelity |
| `quickqudits.utils.fidelity.fidelity_pf` | partly | sdim.magic.compile_fidelity | exact fidelity of an unmeasured output register (prime q); not computational-basis fidelity |
| `quickqudits.QuantumCircuit.compose_vertical` | missing | none | no side-by-side composition that relabels qudits |
| `quickqudits.QuantumCircuit.depth` | missing | none | no depth or layer scheduling |
| `quickqudits.QuantumCircuit.execute_density_matrix` | missing | none | no density-matrix simulation |
| `quickqudits.QuantumCircuit.push_noise` | missing | none | no pass that moves noise to the start or end |
| `quickqudits.QuantumCircuit.realize_noise` | missing | none | no call that returns the circuit with one sampled Pauli per noise gate |
| `quickqudits.QuantumCircuit.reverse` | missing | none | no circuit inverse |
| `quickqudits.Tableau.__eq__` | missing | none | tableaus cannot be compared (== on the dataclass raises) |
| `quickqudits.Tableau.enumerate_outcomes` | missing | none | no list of all possible outcomes of a state |
| `quickqudits.Tableau.post_measure` | missing | none | no forced outcome or reduced tableau without the measured qudits |
| `quickqudits.Tableau.random_tableau` | missing | none | no random tableau generator |
| `quickqudits.Tableau.to_statevector_universal` | missing | none | no Choi state of a circuit |
| `quickqudits.gate_class.NoiseChannel.apply_density` | missing | none | no density-matrix simulation |
| `quickqudits.io.tableau_io.load_tableau` | missing | none | no tableau file format (pickle only) |
| `quickqudits.io.tableau_io.save_tableau` | missing | none | no tableau file format (pickle only) |
| `quickqudits.utils.entanglement.schmidt_rank_vector` | missing | none | no entanglement rank of a stabilizer state across a cut |
| `quickqudits.utils.entanglement.schmidt_rank` | missing | none | no entanglement rank of a stabilizer state across a cut |
| `quickqudits.QuantumCircuit.GROUP` | not wanted | none | placeholder boxes with no action (for drawing); not sdim's P gate |
| `quickqudits.QuantumCircuit.P` | not wanted | none | placeholder boxes with no action (for drawing); not sdim's P gate |
| `quickqudits.QuantumCircuit.Pdag` | not wanted | none | placeholder boxes with no action (for drawing); not sdim's P gate |
| `quickqudits.Tableau.clean_run` | not wanted | none | cache step of quickqudits' noisy sampler |
| `quickqudits.Tableau.full` | not wanted | none | internal representation details |
| `quickqudits.Tableau.mod_2d` | not wanted | none | internal representation details |
| `quickqudits.Tableau.mod_d` | not wanted | none | internal representation details |
| `quickqudits.Tableau.normalize` | not wanted | none | internal representation details |
| `quickqudits.backend.set_precision` | not wanted | none | quickqudits' own precision and backend switches |
| `quickqudits.backend.show_backend_info` | not wanted | none | quickqudits' own precision and backend switches |
| `quickqudits.gate_class.Gate.__copy__` | not wanted | none | user-defined matrix gates cannot run in a stabilizer simulator |
| `quickqudits.gate_class.Gate.__init__` | not wanted | none | user-defined matrix gates cannot run in a stabilizer simulator |
| `quickqudits.gate_class.Gate.__repr__` | not wanted | none | user-defined matrix gates cannot run in a stabilizer simulator |
| `quickqudits.gate_class.Gate.__str__` | not wanted | none | user-defined matrix gates cannot run in a stabilizer simulator |
| `quickqudits.gate_class.Gate.apply_density` | not wanted | none | statevector/density kernel of one gate; cirq does this for sdim's gates |
| `quickqudits.gate_class.Gate.apply` | not wanted | none | statevector/density kernel of one gate; cirq does this for sdim's gates |
| `quickqudits.gate_class.Gate.copy` | not wanted | none | user-defined matrix gates cannot run in a stabilizer simulator |
| `quickqudits.gates.apply_CNOT_reshape_idx` | not wanted | none | statevector kernels and cache of quickqudits |
| `quickqudits.gates.apply_CZ_reshape_idx` | not wanted | none | statevector kernels and cache of quickqudits |
| `quickqudits.gates.apply_SWAP_reshape_idx` | not wanted | none | statevector kernels and cache of quickqudits |
| `quickqudits.gates.apply_W_reshape_idx` | not wanted | none | statevector kernels and cache of quickqudits |
| `quickqudits.gates.clear_cache` | not wanted | none | statevector kernels and cache of quickqudits |
| `quickqudits.gates.omega` | not wanted | none | one-line roots of unity |
| `quickqudits.gates.tau` | not wanted | none | one-line roots of unity |
| `quickqudits.predefined_gates.GROUP_gate` | not wanted | none | placeholder boxes with no action |
| `quickqudits.predefined_gates.P_gate` | not wanted | none | placeholder boxes with no action |
| `quickqudits.tableau.choose_signed_dtype_for` | not wanted | none | internal dtype helper |
| `quickqudits.utils.circuit_utils.univ_input_state_circuit` | not wanted | none | a few H and CNOT gates, for quickqudits' own universal-state route |
| `quickqudits.utils.density.density_matrix_to_probvector` | not wanted | none | NumPy helpers for density matrices, which sdim does not simulate |
| `quickqudits.utils.density.get_zero_density_matrix` | not wanted | none | NumPy helpers for density matrices, which sdim does not simulate |
| `quickqudits.utils.density.is_valid_density_matrix` | not wanted | none | NumPy helpers for density matrices, which sdim does not simulate |
| `quickqudits.utils.density.purity` | not wanted | none | NumPy helpers for density matrices, which sdim does not simulate |
| `quickqudits.utils.statevector.apply_unitary` | not wanted | none | NumPy helpers on state vectors; sdim hands its state to NumPy or cirq |
| `quickqudits.utils.statevector.collapse_universal_to_basis` | not wanted | none | NumPy helpers on state vectors; sdim hands its state to NumPy or cirq |
| `quickqudits.utils.statevector.compare_statevectors` | not wanted | none | NumPy helpers on state vectors; sdim hands its state to NumPy or cirq |
| `quickqudits.utils.statevector.entangle_input` | not wanted | none | NumPy helpers on state vectors; sdim hands its state to NumPy or cirq |
| `quickqudits.utils.statevector.flip_endianness_statevector` | not wanted | none | NumPy helpers on state vectors; sdim hands its state to NumPy or cirq |
| `quickqudits.utils.statevector.get_projected_state_multi` | not wanted | none | NumPy helpers on state vectors; sdim hands its state to NumPy or cirq |
| `quickqudits.utils.statevector.get_projected_state` | not wanted | none | NumPy helpers on state vectors; sdim hands its state to NumPy or cirq |
| `quickqudits.utils.statevector.get_zero_vector` | not wanted | none | NumPy helpers on state vectors; sdim hands its state to NumPy or cirq |
| `quickqudits.utils.statevector.measureall` | not wanted | none | NumPy helpers on state vectors; sdim hands its state to NumPy or cirq |
| `quickqudits.utils.statevector.nonzero_dary_indices` | not wanted | none | NumPy helpers on state vectors; sdim hands its state to NumPy or cirq |
| `quickqudits.utils.statevector.norm_diff` | not wanted | none | NumPy helpers on state vectors; sdim hands its state to NumPy or cirq |
| `quickqudits.utils.tableau_utils.check_symplectic_structure` | not wanted | none | debug check of tableau internals |

## tsim 1.1.0

| name | state | sdim name | note |
|---|---|---|---|
| `tsim.Circuit.__add__` | has | sdim.Circuit.__add__ | same dimension |
| `tsim.Circuit.__eq__` | has | sdim.Circuit.__eq__ | dataclass equality |
| `tsim.Circuit.__iadd__` | has | sdim.Circuit.__add__ | same dimension |
| `tsim.Circuit.__imul__` | has | sdim.Circuit.__mul__ | repeat the circuit |
| `tsim.Circuit.__init__` | has | sdim.stim_io.from_stim | Stim text with T gates |
| `tsim.Circuit.__mul__` | has | sdim.Circuit.__mul__ | repeat the circuit |
| `tsim.Circuit.__rmul__` | has | sdim.Circuit.__mul__ | repeat the circuit |
| `tsim.Circuit.append_from_stim_program_text` | has | sdim.stim_io.from_stim | from_stim, then += |
| `tsim.Circuit.append` | has | sdim.Circuit.add_gate | append a gate |
| `tsim.Circuit.compile_detector_sampler` | has | sdim.magic.compile_sampler | exact for commuting T axes; Clifford circuits also have Program and DEM samplers |
| `tsim.Circuit.copy` | has | sdim.Circuit.copy | copy |
| `tsim.Circuit.flattened` | has | sdim.stim_io.from_stim | sdim circuits are always flat |
| `tsim.Circuit.from_file` | has | sdim.stim_io.read_stim | Stim file |
| `tsim.Circuit.from_stim_program` | has | sdim.stim_io.from_stim | from_stim, then += |
| `tsim.Circuit.num_qubits` | has | sdim.Circuit | num_qudits |
| `tsim.Circuit.without_noise` | has | sdim.Circuit.without_noise | copy without noise |
| `tsim.Circuit` | has | sdim.stim_io.from_stim | Stim text with T gates |
| `tsim.CompiledDetectorSampler.__init__` | has | sdim.magic.MagicSampler.sample | append_observables and seeds; dense arrays, no GPU |
| `tsim.CompiledDetectorSampler.sample` | has | sdim.magic.MagicSampler.sample | append_observables and seeds; dense arrays, no GPU |
| `tsim.CompiledDetectorSampler` | has | sdim.magic.MagicSampler.sample | append_observables and seeds; dense arrays, no GPU |
| `tsim.core.instructions.c_nxyz` | has | sdim.stim_io.from_stim | read from Stim text and run as sdim gates (equal up to global phase) |
| `tsim.core.instructions.c_nzyx` | has | sdim.stim_io.from_stim | read from Stim text and run as sdim gates (equal up to global phase) |
| `tsim.core.instructions.c_xnyz` | has | sdim.stim_io.from_stim | read from Stim text and run as sdim gates (equal up to global phase) |
| `tsim.core.instructions.c_xynz` | has | sdim.stim_io.from_stim | read from Stim text and run as sdim gates (equal up to global phase) |
| `tsim.core.instructions.c_xyz` | has | sdim.stim_io.from_stim | read from Stim text and run as sdim gates (equal up to global phase) |
| `tsim.core.instructions.c_znyx` | has | sdim.stim_io.from_stim | read from Stim text and run as sdim gates (equal up to global phase) |
| `tsim.core.instructions.c_zynx` | has | sdim.stim_io.from_stim | read from Stim text and run as sdim gates (equal up to global phase) |
| `tsim.core.instructions.c_zyx` | has | sdim.stim_io.from_stim | read from Stim text and run as sdim gates (equal up to global phase) |
| `tsim.core.instructions.cnot` | has | sdim.Circuit.add_gate | CNOT, CZ, SWAP |
| `tsim.core.instructions.cxswap` | has | sdim.stim_io.from_stim | read from Stim text and run as sdim gates (equal up to global phase) |
| `tsim.core.instructions.cy` | has | sdim.stim_io.from_stim | read from Stim text and run as sdim gates (equal up to global phase) |
| `tsim.core.instructions.cz` | has | sdim.Circuit.add_gate | CNOT, CZ, SWAP |
| `tsim.core.instructions.czswap` | has | sdim.stim_io.from_stim | read from Stim text and run as sdim gates (equal up to global phase) |
| `tsim.core.instructions.depolarize1` | has | sdim.Circuit.add_gate | N1 with noise_channel or pauli_probs |
| `tsim.core.instructions.depolarize2` | has | sdim.Circuit.add_gate | N2 with prob or pauli_probs |
| `tsim.core.instructions.h_nxy` | has | sdim.stim_io.from_stim | read from Stim text and run as sdim gates (equal up to global phase) |
| `tsim.core.instructions.h_nxz` | has | sdim.stim_io.from_stim | read from Stim text and run as sdim gates (equal up to global phase) |
| `tsim.core.instructions.h_nyz` | has | sdim.stim_io.from_stim | read from Stim text and run as sdim gates (equal up to global phase) |
| `tsim.core.instructions.h_xy` | has | sdim.stim_io.from_stim | read from Stim text and run as sdim gates (equal up to global phase) |
| `tsim.core.instructions.h_yz` | has | sdim.stim_io.from_stim | read from Stim text and run as sdim gates (equal up to global phase) |
| `tsim.core.instructions.h` | has | sdim.Circuit.add_gate | H gate |
| `tsim.core.instructions.i` | has | sdim.Circuit.add_gate | identity |
| `tsim.core.instructions.ii` | has | sdim.Circuit.add_gate | identity |
| `tsim.core.instructions.iswap_dag` | has | sdim.stim_io.from_stim | read from Stim text and run as sdim gates (equal up to global phase) |
| `tsim.core.instructions.iswap` | has | sdim.stim_io.from_stim | read from Stim text and run as sdim gates (equal up to global phase) |
| `tsim.core.instructions.m` | has | sdim.Circuit.add_gate | M and M_X |
| `tsim.core.instructions.mr` | has | sdim.stim_io.from_stim | read from Stim text as basis changes, M and RESET |
| `tsim.core.instructions.mrx` | has | sdim.stim_io.from_stim | read from Stim text as basis changes, M and RESET |
| `tsim.core.instructions.mry` | has | sdim.stim_io.from_stim | read from Stim text as basis changes, M and RESET |
| `tsim.core.instructions.mx` | has | sdim.Circuit.add_gate | M and M_X |
| `tsim.core.instructions.my` | has | sdim.stim_io.from_stim | read from Stim text as basis changes, M and RESET |
| `tsim.core.instructions.pauli_channel_1` | has | sdim.Circuit.add_gate | N1 with noise_channel or pauli_probs |
| `tsim.core.instructions.pauli_channel_2` | has | sdim.Circuit.add_gate | N2 with prob or pauli_probs |
| `tsim.core.instructions.r` | has | sdim.Circuit.add_gate | RESET |
| `tsim.core.instructions.rx` | has | sdim.stim_io.from_stim | read from Stim text as basis changes, M and RESET |
| `tsim.core.instructions.ry` | has | sdim.stim_io.from_stim | read from Stim text as basis changes, M and RESET |
| `tsim.core.instructions.s_dag` | has | sdim.Circuit.add_gate | P and P_INV (alias S) |
| `tsim.core.instructions.s` | has | sdim.Circuit.add_gate | P and P_INV (alias S) |
| `tsim.core.instructions.spp` | has | sdim.Circuit.add_gate | Pauli-product gates, sampled by sdim.magic |
| `tsim.core.instructions.sqrt_x_dag` | has | sdim.stim_io.from_stim | read from Stim text and run as sdim gates (equal up to global phase) |
| `tsim.core.instructions.sqrt_x` | has | sdim.stim_io.from_stim | read from Stim text and run as sdim gates (equal up to global phase) |
| `tsim.core.instructions.sqrt_xx_dag` | has | sdim.stim_io.from_stim | read from Stim text and run as sdim gates (equal up to global phase) |
| `tsim.core.instructions.sqrt_xx` | has | sdim.stim_io.from_stim | read from Stim text and run as sdim gates (equal up to global phase) |
| `tsim.core.instructions.sqrt_y_dag` | has | sdim.stim_io.from_stim | read from Stim text and run as sdim gates (equal up to global phase) |
| `tsim.core.instructions.sqrt_y` | has | sdim.stim_io.from_stim | read from Stim text and run as sdim gates (equal up to global phase) |
| `tsim.core.instructions.sqrt_yy_dag` | has | sdim.stim_io.from_stim | read from Stim text and run as sdim gates (equal up to global phase) |
| `tsim.core.instructions.sqrt_yy` | has | sdim.stim_io.from_stim | read from Stim text and run as sdim gates (equal up to global phase) |
| `tsim.core.instructions.sqrt_zz_dag` | has | sdim.stim_io.from_stim | read from Stim text and run as sdim gates (equal up to global phase) |
| `tsim.core.instructions.sqrt_zz` | has | sdim.stim_io.from_stim | read from Stim text and run as sdim gates (equal up to global phase) |
| `tsim.core.instructions.swap` | has | sdim.Circuit.add_gate | CNOT, CZ, SWAP |
| `tsim.core.instructions.swapcx` | has | sdim.stim_io.from_stim | read from Stim text and run as sdim gates (equal up to global phase) |
| `tsim.core.instructions.swapcz` | has | sdim.stim_io.from_stim | read from Stim text and run as sdim gates (equal up to global phase) |
| `tsim.core.instructions.t_dag` | has | sdim.Circuit.add_gate | T and T_INV, sampled by sdim.magic |
| `tsim.core.instructions.t` | has | sdim.Circuit.add_gate | T and T_INV, sampled by sdim.magic |
| `tsim.core.instructions.tpp` | has | sdim.Circuit.add_gate | Pauli-product gates, sampled by sdim.magic |
| `tsim.core.instructions.x_error` | has | sdim.Circuit.add_gate | N1 with noise_channel or pauli_probs |
| `tsim.core.instructions.x` | has | sdim.Circuit.add_gate | X and Z gates |
| `tsim.core.instructions.xcx` | has | sdim.stim_io.from_stim | read from Stim text and run as sdim gates (equal up to global phase) |
| `tsim.core.instructions.xcy` | has | sdim.stim_io.from_stim | read from Stim text and run as sdim gates (equal up to global phase) |
| `tsim.core.instructions.xcz` | has | sdim.stim_io.from_stim | read from Stim text and run as sdim gates (equal up to global phase) |
| `tsim.core.instructions.y_error` | has | sdim.stim_io.from_stim | read from Stim as N1 between basis changes |
| `tsim.core.instructions.ycx` | has | sdim.stim_io.from_stim | read from Stim text and run as sdim gates (equal up to global phase) |
| `tsim.core.instructions.ycy` | has | sdim.stim_io.from_stim | read from Stim text and run as sdim gates (equal up to global phase) |
| `tsim.core.instructions.ycz` | has | sdim.stim_io.from_stim | read from Stim text and run as sdim gates (equal up to global phase) |
| `tsim.core.instructions.z_error` | has | sdim.Circuit.add_gate | N1 with noise_channel or pauli_probs |
| `tsim.core.instructions.z` | has | sdim.Circuit.add_gate | X and Z gates |
| `tsim.Circuit.__getitem__` | partly | sdim.Circuit.operations | through the operations list |
| `tsim.Circuit.__len__` | partly | sdim.Circuit.operations | through the operations list |
| `tsim.Circuit.__repr__` | partly | sdim.Circuit | str writes instructions; repr does not rebuild it from Stim |
| `tsim.Circuit.__str__` | partly | sdim.Circuit | str writes instructions; repr does not rebuild it from Stim |
| `tsim.Circuit.compile_sampler` | partly | sdim.Program.sample_measurements | raw measurements for Clifford circuits only, not with T gates |
| `tsim.Circuit.detector_error_model` | partly | sdim.dem.DetectorErrorModel.from_circuit | no decompose_errors; T circuits use sdim.magic.to_dem |
| `tsim.Circuit.diagram` | partly | sdim.circuit_io.circuit_to_cirq_circuit | cirq text timeline only, without noise or annotations |
| `tsim.Circuit.num_detectors` | partly | sdim.stim_io.StimInfo | counted for Stim imports, not properties of Circuit |
| `tsim.Circuit.num_measurements` | partly | sdim.stim_io.StimInfo | counted for Stim imports, not properties of Circuit |
| `tsim.Circuit.num_observables` | partly | sdim.stim_io.StimInfo | counted for Stim imports, not properties of Circuit |
| `tsim.Circuit.pop` | partly | sdim.Circuit.operations | through the operations list |
| `tsim.Circuit.stim_circuit` | partly | sdim.stim_io.to_stim | Stim text for what Stim can express |
| `tsim.Circuit.tcount` | partly | sdim.magic.analyze | num_axes, after merging, for accepted circuits only |
| `tsim.Circuit.to_tensor` | partly | sdim.circuit_io.circuit_to_cirq_circuit | cirq.unitary of unitary circuits; no channel tensor |
| `tsim.CompiledMeasurementSampler.__init__` | partly | sdim.Program.sample_measurements | Clifford circuits only |
| `tsim.CompiledMeasurementSampler.sample` | partly | sdim.Program.sample_measurements | Clifford circuits only |
| `tsim.CompiledMeasurementSampler` | partly | sdim.Program.sample_measurements | Clifford circuits only |
| `tsim.core.instructions.mpad` | partly | sdim.stim_io.from_stim | read from Stim text through an added ancilla; no padding record gate |
| `tsim.core.instructions.mpp` | partly | sdim.stim_io.from_stim | read from Stim text through an added ancilla; no native product measurement |
| `tsim.core.instructions.mxx` | partly | sdim.stim_io.from_stim | read from Stim text through an added ancilla; no native product measurement |
| `tsim.core.instructions.myy` | partly | sdim.stim_io.from_stim | read from Stim text through an added ancilla; no native product measurement |
| `tsim.core.instructions.mzz` | partly | sdim.stim_io.from_stim | read from Stim text through an added ancilla; no native product measurement |
| `tsim.core.instructions.y` | partly | sdim.stim_io.from_stim | no Y gate: read from Stim as X then Z, which differs by a phase |
| `tsim.experimental.ColorEncoder5.__init__` | partly | shepherd.qecc.QECC.encoding | encoders by stabilizer projection for CSS codes; no transversal-logical circuit builder or colour code |
| `tsim.experimental.ColorEncoder5` | partly | shepherd.qecc.QECC.encoding | encoders by stabilizer projection for CSS codes; no transversal-logical circuit builder or colour code |
| `tsim.experimental.SteaneEncoder.__init__` | partly | shepherd.qecc.QECC.encoding | encoders by stabilizer projection for CSS codes; no transversal-logical circuit builder or colour code |
| `tsim.experimental.SteaneEncoder` | partly | shepherd.qecc.QECC.encoding | encoders by stabilizer projection for CSS codes; no transversal-logical circuit builder or colour code |
| `tsim.noise.dem.get_detector_error_model` | partly | sdim.dem.DetectorErrorModel.from_circuit | no decompose_errors |
| `tsim.utils.encoder.TransversalEncoder.__init__` | partly | shepherd.qecc.QECC.encoding | encoders by stabilizer projection for CSS codes; no transversal-logical circuit builder or colour code |
| `tsim.utils.encoder.TransversalEncoder.diagram` | partly | shepherd.qecc.QECC.encoding | encoders by stabilizer projection for CSS codes; no transversal-logical circuit builder or colour code |
| `tsim.utils.encoder.TransversalEncoder.encode_transversally` | partly | shepherd.qecc.QECC.encoding | encoders by stabilizer projection for CSS codes; no transversal-logical circuit builder or colour code |
| `tsim.utils.encoder.TransversalEncoder.encoding_flow_generators` | partly | shepherd.qecc.QECC.encoding | encoders by stabilizer projection for CSS codes; no transversal-logical circuit builder or colour code |
| `tsim.utils.encoder.TransversalEncoder.initialize` | partly | shepherd.qecc.QECC.encoding | encoders by stabilizer projection for CSS codes; no transversal-logical circuit builder or colour code |
| `tsim.utils.encoder.TransversalEncoder` | partly | shepherd.qecc.QECC.encoding | encoders by stabilizer projection for CSS codes; no transversal-logical circuit builder or colour code |
| `tsim.Circuit.approx_equals` | missing | none | no comparison with a tolerance on probabilities |
| `tsim.Circuit.compile_m2d_converter` | missing | none | no measurements-to-detection-events converter |
| `tsim.Circuit.inverse` | missing | none | no circuit inverse |
| `tsim.Circuit.is_clifford` | missing | none | no public test (sdim.dem refuses non-Clifford gates) |
| `tsim.Circuit.num_ticks` | missing | none | no tick count |
| `tsim.Circuit.without_annotations` | missing | none | no call that drops detectors and observables |
| `tsim.core.instructions.heralded_erase` | missing | none | no heralded noise; from_stim refuses it |
| `tsim.core.instructions.heralded_pauli_channel_1` | missing | none | no heralded noise; from_stim refuses it |
| `tsim.core.instructions.r_pauli` | missing | none | no arbitrary-angle rotations; non-Clifford gates are the T family |
| `tsim.core.instructions.r_x` | missing | none | no arbitrary-angle rotations; non-Clifford gates are the T family |
| `tsim.core.instructions.r_y` | missing | none | no arbitrary-angle rotations; non-Clifford gates are the T family |
| `tsim.core.instructions.r_z` | missing | none | no arbitrary-angle rotations; non-Clifford gates are the T family |
| `tsim.core.instructions.u3` | missing | none | no arbitrary-angle rotations; non-Clifford gates are the T family |
| `tsim.experimental.CompiledStateProbs.__init__` | missing | none | no probability of a given measurement result for given errors |
| `tsim.experimental.CompiledStateProbs.probability_of` | missing | none | no probability of a given measurement result for given errors |
| `tsim.experimental.CompiledStateProbs` | missing | none | no probability of a given measurement result for given errors |
| `tsim.Circuit.get_graph` | not wanted | none | ZX graph, tsim's own method |
| `tsim.Circuit.get_sampling_graph` | not wanted | none | ZX graph, tsim's own method |
| `tsim.compile.compile.CompiledScalarGraphs.__init__` | not wanted | none | data classes and steps of tsim's ZX-to-scalar compiler |
| `tsim.compile.compile.CompiledScalarGraphs.float_terms` | not wanted | none | data classes and steps of tsim's ZX-to-scalar compiler |
| `tsim.compile.compile.CompiledScalarGraphs.has_float_terms` | not wanted | none | data classes and steps of tsim's ZX-to-scalar compiler |
| `tsim.compile.compile.CompiledScalarGraphs.n_params` | not wanted | none | data classes and steps of tsim's ZX-to-scalar compiler |
| `tsim.compile.compile.CompiledScalarGraphs.node_phases` | not wanted | none | data classes and steps of tsim's ZX-to-scalar compiler |
| `tsim.compile.compile.CompiledScalarGraphs.num_graphs` | not wanted | none | data classes and steps of tsim's ZX-to-scalar compiler |
| `tsim.compile.compile.CompiledScalarGraphs.phase_pairs` | not wanted | none | data classes and steps of tsim's ZX-to-scalar compiler |
| `tsim.compile.compile.CompiledScalarGraphs.phase_terms` | not wanted | none | data classes and steps of tsim's ZX-to-scalar compiler |
| `tsim.compile.compile.CompiledScalarGraphs.pi_products` | not wanted | none | data classes and steps of tsim's ZX-to-scalar compiler |
| `tsim.compile.compile.CompiledScalarGraphs.prefactor` | not wanted | none | data classes and steps of tsim's ZX-to-scalar compiler |
| `tsim.compile.compile.CompiledScalarGraphs` | not wanted | none | data classes and steps of tsim's ZX-to-scalar compiler |
| `tsim.compile.compile.compile_scalars` | not wanted | none | data classes and steps of tsim's ZX-to-scalar compiler |
| `tsim.compile.evaluate.evaluate` | not wanted | none | data classes and steps of tsim's ZX-to-scalar compiler |
| `tsim.compile.pipeline.classify_direct` | not wanted | none | data classes and steps of tsim's ZX-to-scalar compiler |
| `tsim.compile.pipeline.compile_program` | not wanted | none | data classes and steps of tsim's ZX-to-scalar compiler |
| `tsim.compile.terms.FloatTerms.__init__` | not wanted | none | data classes and steps of tsim's ZX-to-scalar compiler |
| `tsim.compile.terms.FloatTerms.a_params` | not wanted | none | data classes and steps of tsim's ZX-to-scalar compiler |
| `tsim.compile.terms.FloatTerms.b_params` | not wanted | none | data classes and steps of tsim's ZX-to-scalar compiler |
| `tsim.compile.terms.FloatTerms.evaluate` | not wanted | none | data classes and steps of tsim's ZX-to-scalar compiler |
| `tsim.compile.terms.FloatTerms.table` | not wanted | none | data classes and steps of tsim's ZX-to-scalar compiler |
| `tsim.compile.terms.FloatTerms` | not wanted | none | data classes and steps of tsim's ZX-to-scalar compiler |
| `tsim.compile.terms.NodePhases.__init__` | not wanted | none | data classes and steps of tsim's ZX-to-scalar compiler |
| `tsim.compile.terms.NodePhases.counts` | not wanted | none | data classes and steps of tsim's ZX-to-scalar compiler |
| `tsim.compile.terms.NodePhases.evaluate` | not wanted | none | data classes and steps of tsim's ZX-to-scalar compiler |
| `tsim.compile.terms.NodePhases.params` | not wanted | none | data classes and steps of tsim's ZX-to-scalar compiler |
| `tsim.compile.terms.NodePhases.phases` | not wanted | none | data classes and steps of tsim's ZX-to-scalar compiler |
| `tsim.compile.terms.NodePhases` | not wanted | none | data classes and steps of tsim's ZX-to-scalar compiler |
| `tsim.compile.terms.PhasePairs.__init__` | not wanted | none | data classes and steps of tsim's ZX-to-scalar compiler |
| `tsim.compile.terms.PhasePairs.alpha_params` | not wanted | none | data classes and steps of tsim's ZX-to-scalar compiler |
| `tsim.compile.terms.PhasePairs.alpha` | not wanted | none | data classes and steps of tsim's ZX-to-scalar compiler |
| `tsim.compile.terms.PhasePairs.beta_params` | not wanted | none | data classes and steps of tsim's ZX-to-scalar compiler |
| `tsim.compile.terms.PhasePairs.beta` | not wanted | none | data classes and steps of tsim's ZX-to-scalar compiler |
| `tsim.compile.terms.PhasePairs.counts` | not wanted | none | data classes and steps of tsim's ZX-to-scalar compiler |
| `tsim.compile.terms.PhasePairs.evaluate` | not wanted | none | data classes and steps of tsim's ZX-to-scalar compiler |
| `tsim.compile.terms.PhasePairs` | not wanted | none | data classes and steps of tsim's ZX-to-scalar compiler |
| `tsim.compile.terms.PhaseTerms.__init__` | not wanted | none | data classes and steps of tsim's ZX-to-scalar compiler |
| `tsim.compile.terms.PhaseTerms.coeffs` | not wanted | none | data classes and steps of tsim's ZX-to-scalar compiler |
| `tsim.compile.terms.PhaseTerms.evaluate` | not wanted | none | data classes and steps of tsim's ZX-to-scalar compiler |
| `tsim.compile.terms.PhaseTerms.params` | not wanted | none | data classes and steps of tsim's ZX-to-scalar compiler |
| `tsim.compile.terms.PhaseTerms` | not wanted | none | data classes and steps of tsim's ZX-to-scalar compiler |
| `tsim.compile.terms.PiProducts.__init__` | not wanted | none | data classes and steps of tsim's ZX-to-scalar compiler |
| `tsim.compile.terms.PiProducts.evaluate` | not wanted | none | data classes and steps of tsim's ZX-to-scalar compiler |
| `tsim.compile.terms.PiProducts.phi_params` | not wanted | none | data classes and steps of tsim's ZX-to-scalar compiler |
| `tsim.compile.terms.PiProducts.psi_params` | not wanted | none | data classes and steps of tsim's ZX-to-scalar compiler |
| `tsim.compile.terms.PiProducts` | not wanted | none | data classes and steps of tsim's ZX-to-scalar compiler |
| `tsim.compile.terms.ScalarPrefactor.__init__` | not wanted | none | data classes and steps of tsim's ZX-to-scalar compiler |
| `tsim.compile.terms.ScalarPrefactor.approximate_floatfactors` | not wanted | none | data classes and steps of tsim's ZX-to-scalar compiler |
| `tsim.compile.terms.ScalarPrefactor.floatfactor` | not wanted | none | data classes and steps of tsim's ZX-to-scalar compiler |
| `tsim.compile.terms.ScalarPrefactor.has_approximate_floatfactors` | not wanted | none | data classes and steps of tsim's ZX-to-scalar compiler |
| `tsim.compile.terms.ScalarPrefactor.power2` | not wanted | none | data classes and steps of tsim's ZX-to-scalar compiler |
| `tsim.compile.terms.ScalarPrefactor` | not wanted | none | data classes and steps of tsim's ZX-to-scalar compiler |
| `tsim.core.builder.GraphBuilder.__init__` | not wanted | none | internals of tsim's ZX graph construction and parsing |
| `tsim.core.builder.GraphBuilder.add_channel` | not wanted | none | internals of tsim's ZX graph construction and parsing |
| `tsim.core.builder.GraphBuilder.add_detector` | not wanted | none | internals of tsim's ZX graph construction and parsing |
| `tsim.core.builder.GraphBuilder.advance` | not wanted | none | internals of tsim's ZX graph construction and parsing |
| `tsim.core.builder.GraphBuilder.build` | not wanted | none | internals of tsim's ZX graph construction and parsing |
| `tsim.core.builder.GraphBuilder.channel_probs` | not wanted | none | internals of tsim's ZX graph construction and parsing |
| `tsim.core.builder.GraphBuilder.correlated_error` | not wanted | none | internals of tsim's ZX graph construction and parsing |
| `tsim.core.builder.GraphBuilder.cx` | not wanted | none | internals of tsim's ZX graph construction and parsing |
| `tsim.core.builder.GraphBuilder.cz` | not wanted | none | internals of tsim's ZX graph construction and parsing |
| `tsim.core.builder.GraphBuilder.detectors` | not wanted | none | internals of tsim's ZX graph construction and parsing |
| `tsim.core.builder.GraphBuilder.finalize_correlated_error` | not wanted | none | internals of tsim's ZX graph construction and parsing |
| `tsim.core.builder.GraphBuilder.graph` | not wanted | none | internals of tsim's ZX graph construction and parsing |
| `tsim.core.builder.GraphBuilder.hadamard` | not wanted | none | internals of tsim's ZX graph construction and parsing |
| `tsim.core.builder.GraphBuilder.include_observable` | not wanted | none | internals of tsim's ZX graph construction and parsing |
| `tsim.core.builder.GraphBuilder.measure` | not wanted | none | internals of tsim's ZX graph construction and parsing |
| `tsim.core.builder.GraphBuilder.num_error_bits` | not wanted | none | internals of tsim's ZX graph construction and parsing |
| `tsim.core.builder.GraphBuilder.observables` | not wanted | none | internals of tsim's ZX graph construction and parsing |
| `tsim.core.builder.GraphBuilder.records` | not wanted | none | internals of tsim's ZX graph construction and parsing |
| `tsim.core.builder.GraphBuilder.reset` | not wanted | none | internals of tsim's ZX graph construction and parsing |
| `tsim.core.builder.GraphBuilder.spider` | not wanted | none | internals of tsim's ZX graph construction and parsing |
| `tsim.core.builder.GraphBuilder.swap` | not wanted | none | internals of tsim's ZX graph construction and parsing |
| `tsim.core.builder.GraphBuilder.tick` | not wanted | none | internals of tsim's ZX graph construction and parsing |
| `tsim.core.builder.GraphBuilder` | not wanted | none | internals of tsim's ZX graph construction and parsing |
| `tsim.core.builder.error_phase` | not wanted | none | internals of tsim's ZX graph construction and parsing |
| `tsim.core.exact_scalar.ExactScalarArray.__init__` | not wanted | none | internals of tsim's ZX graph construction and parsing |
| `tsim.core.exact_scalar.ExactScalarArray.__mul__` | not wanted | none | internals of tsim's ZX graph construction and parsing |
| `tsim.core.exact_scalar.ExactScalarArray.coeffs` | not wanted | none | internals of tsim's ZX graph construction and parsing |
| `tsim.core.exact_scalar.ExactScalarArray.power` | not wanted | none | internals of tsim's ZX graph construction and parsing |
| `tsim.core.exact_scalar.ExactScalarArray.prod` | not wanted | none | internals of tsim's ZX graph construction and parsing |
| `tsim.core.exact_scalar.ExactScalarArray.sum` | not wanted | none | internals of tsim's ZX graph construction and parsing |
| `tsim.core.exact_scalar.ExactScalarArray.to_complex` | not wanted | none | internals of tsim's ZX graph construction and parsing |
| `tsim.core.exact_scalar.ExactScalarArray` | not wanted | none | internals of tsim's ZX graph construction and parsing |
| `tsim.core.graph.prepare_graph` | not wanted | none | internals of tsim's ZX graph construction and parsing |
| `tsim.core.graph.transform_error_basis` | not wanted | none | internals of tsim's ZX graph construction and parsing |
| `tsim.core.params.ParamLayout.__eq__` | not wanted | none | internals of tsim's ZX graph construction and parsing |
| `tsim.core.params.ParamLayout.__init__` | not wanted | none | internals of tsim's ZX graph construction and parsing |
| `tsim.core.params.ParamLayout.__repr__` | not wanted | none | internals of tsim's ZX graph construction and parsing |
| `tsim.core.params.ParamLayout.basis_index` | not wanted | none | internals of tsim's ZX graph construction and parsing |
| `tsim.core.params.ParamLayout.basis` | not wanted | none | internals of tsim's ZX graph construction and parsing |
| `tsim.core.params.ParamLayout.error` | not wanted | none | internals of tsim's ZX graph construction and parsing |
| `tsim.core.params.ParamLayout.kind` | not wanted | none | internals of tsim's ZX graph construction and parsing |
| `tsim.core.params.ParamLayout.name` | not wanted | none | internals of tsim's ZX graph construction and parsing |
| `tsim.core.params.ParamLayout.names` | not wanted | none | internals of tsim's ZX graph construction and parsing |
| `tsim.core.params.ParamLayout.num_errors` | not wanted | none | internals of tsim's ZX graph construction and parsing |
| `tsim.core.params.ParamLayout.output` | not wanted | none | internals of tsim's ZX graph construction and parsing |
| `tsim.core.params.ParamLayout` | not wanted | none | internals of tsim's ZX graph construction and parsing |
| `tsim.core.parse.parse_parametric_tag` | not wanted | none | internals of tsim's ZX graph construction and parsing |
| `tsim.core.parse.parse_stim_circuit` | not wanted | none | internals of tsim's ZX graph construction and parsing |
| `tsim.core.tags.decode_t_user_tag` | not wanted | none | internals of tsim's ZX graph construction and parsing |
| `tsim.core.tags.encode_t_tag` | not wanted | none | internals of tsim's ZX graph construction and parsing |
| `tsim.core.tags.format_parametric_tag` | not wanted | none | internals of tsim's ZX graph construction and parsing |
| `tsim.core.tags.is_t_tag` | not wanted | none | internals of tsim's ZX graph construction and parsing |
| `tsim.core.tags.parse_parametric_tag_text` | not wanted | none | internals of tsim's ZX graph construction and parsing |
| `tsim.core.types.CompiledComponent.__init__` | not wanted | none | internals of tsim's ZX graph construction and parsing |
| `tsim.core.types.CompiledComponent.compiled_scalar_graphs` | not wanted | none | internals of tsim's ZX graph construction and parsing |
| `tsim.core.types.CompiledComponent.f_selection` | not wanted | none | internals of tsim's ZX graph construction and parsing |
| `tsim.core.types.CompiledComponent.norm_warning_threshold` | not wanted | none | internals of tsim's ZX graph construction and parsing |
| `tsim.core.types.CompiledComponent.output_indices` | not wanted | none | internals of tsim's ZX graph construction and parsing |
| `tsim.core.types.CompiledComponent` | not wanted | none | internals of tsim's ZX graph construction and parsing |
| `tsim.core.types.CompiledProgram.__eq__` | not wanted | none | internals of tsim's ZX graph construction and parsing |
| `tsim.core.types.CompiledProgram.__init__` | not wanted | none | internals of tsim's ZX graph construction and parsing |
| `tsim.core.types.CompiledProgram.__repr__` | not wanted | none | internals of tsim's ZX graph construction and parsing |
| `tsim.core.types.CompiledProgram.components` | not wanted | none | internals of tsim's ZX graph construction and parsing |
| `tsim.core.types.CompiledProgram.direct_f_indices` | not wanted | none | internals of tsim's ZX graph construction and parsing |
| `tsim.core.types.CompiledProgram.direct_flips` | not wanted | none | internals of tsim's ZX graph construction and parsing |
| `tsim.core.types.CompiledProgram.num_detectors` | not wanted | none | internals of tsim's ZX graph construction and parsing |
| `tsim.core.types.CompiledProgram.num_outputs` | not wanted | none | internals of tsim's ZX graph construction and parsing |
| `tsim.core.types.CompiledProgram.output_order` | not wanted | none | internals of tsim's ZX graph construction and parsing |
| `tsim.core.types.CompiledProgram.output_reindex` | not wanted | none | internals of tsim's ZX graph construction and parsing |
| `tsim.core.types.CompiledProgram` | not wanted | none | internals of tsim's ZX graph construction and parsing |
| `tsim.core.types.SamplingGraph.__eq__` | not wanted | none | internals of tsim's ZX graph construction and parsing |
| `tsim.core.types.SamplingGraph.__init__` | not wanted | none | internals of tsim's ZX graph construction and parsing |
| `tsim.core.types.SamplingGraph.__repr__` | not wanted | none | internals of tsim's ZX graph construction and parsing |
| `tsim.core.types.SamplingGraph.channel_probs` | not wanted | none | internals of tsim's ZX graph construction and parsing |
| `tsim.core.types.SamplingGraph.error_transform` | not wanted | none | internals of tsim's ZX graph construction and parsing |
| `tsim.core.types.SamplingGraph.graph` | not wanted | none | internals of tsim's ZX graph construction and parsing |
| `tsim.core.types.SamplingGraph.layout` | not wanted | none | internals of tsim's ZX graph construction and parsing |
| `tsim.core.types.SamplingGraph.num_detectors` | not wanted | none | internals of tsim's ZX graph construction and parsing |
| `tsim.core.types.SamplingGraph.num_outputs` | not wanted | none | internals of tsim's ZX graph construction and parsing |
| `tsim.core.types.SamplingGraph` | not wanted | none | internals of tsim's ZX graph construction and parsing |
| `tsim.noise.channels.Channel.__eq__` | not wanted | none | internal noise-channel tables and samplers; the channels are judged as instructions |
| `tsim.noise.channels.Channel.__init__` | not wanted | none | internal noise-channel tables and samplers; the channels are judged as instructions |
| `tsim.noise.channels.Channel.__repr__` | not wanted | none | internal noise-channel tables and samplers; the channels are judged as instructions |
| `tsim.noise.channels.Channel.num_bits` | not wanted | none | internal noise-channel tables and samplers; the channels are judged as instructions |
| `tsim.noise.channels.Channel.probs` | not wanted | none | internal noise-channel tables and samplers; the channels are judged as instructions |
| `tsim.noise.channels.Channel.unique_col_ids` | not wanted | none | internal noise-channel tables and samplers; the channels are judged as instructions |
| `tsim.noise.channels.ChannelSampler.__init__` | not wanted | none | internal noise-channel tables and samplers; the channels are judged as instructions |
| `tsim.noise.channels.ChannelSampler.block_seeds` | not wanted | none | internal noise-channel tables and samplers; the channels are judged as instructions |
| `tsim.noise.channels.ChannelSampler.sample_screened_words` | not wanted | none | internal noise-channel tables and samplers; the channels are judged as instructions |
| `tsim.noise.channels.ChannelSampler.sample_words` | not wanted | none | internal noise-channel tables and samplers; the channels are judged as instructions |
| `tsim.noise.channels.ChannelSampler.sample` | not wanted | none | internal noise-channel tables and samplers; the channels are judged as instructions |
| `tsim.noise.channels.ChannelSampler.word_tables` | not wanted | none | internal noise-channel tables and samplers; the channels are judged as instructions |
| `tsim.noise.channels.ChannelSampler` | not wanted | none | internal noise-channel tables and samplers; the channels are judged as instructions |
| `tsim.noise.channels.Channel` | not wanted | none | internal noise-channel tables and samplers; the channels are judged as instructions |
| `tsim.noise.channels.WordTables.__repr__` | not wanted | none | internal noise-channel tables and samplers; the channels are judged as instructions |
| `tsim.noise.channels.WordTables.mask` | not wanted | none | internal noise-channel tables and samplers; the channels are judged as instructions |
| `tsim.noise.channels.WordTables.start` | not wanted | none | internal noise-channel tables and samplers; the channels are judged as instructions |
| `tsim.noise.channels.WordTables.word` | not wanted | none | internal noise-channel tables and samplers; the channels are judged as instructions |
| `tsim.noise.channels.WordTables` | not wanted | none | internal noise-channel tables and samplers; the channels are judged as instructions |
| `tsim.noise.channels.absorb_subset_channels` | not wanted | none | internal noise-channel tables and samplers; the channels are judged as instructions |
| `tsim.noise.channels.chain_error_probs` | not wanted | none | internal noise-channel tables and samplers; the channels are judged as instructions |
| `tsim.noise.channels.channel_num_bits` | not wanted | none | internal noise-channel tables and samplers; the channels are judged as instructions |
| `tsim.noise.channels.correlated_error_probs` | not wanted | none | internal noise-channel tables and samplers; the channels are judged as instructions |
| `tsim.noise.channels.error_probs` | not wanted | none | internal noise-channel tables and samplers; the channels are judged as instructions |
| `tsim.noise.channels.expand_channel` | not wanted | none | internal noise-channel tables and samplers; the channels are judged as instructions |
| `tsim.noise.channels.fold_duplicate_channel_bits` | not wanted | none | internal noise-channel tables and samplers; the channels are judged as instructions |
| `tsim.noise.channels.heralded_pauli_channel_1_probs` | not wanted | none | internal noise-channel tables and samplers; the channels are judged as instructions |
| `tsim.noise.channels.merge_identical_channels` | not wanted | none | internal noise-channel tables and samplers; the channels are judged as instructions |
| `tsim.noise.channels.normalize_channels` | not wanted | none | internal noise-channel tables and samplers; the channels are judged as instructions |
| `tsim.noise.channels.pauli_channel_1_probs` | not wanted | none | internal noise-channel tables and samplers; the channels are judged as instructions |
| `tsim.noise.channels.pauli_channel_2_probs` | not wanted | none | internal noise-channel tables and samplers; the channels are judged as instructions |
| `tsim.noise.channels.reduce_null_bits` | not wanted | none | internal noise-channel tables and samplers; the channels are judged as instructions |
| `tsim.noise.channels.simplify_channels` | not wanted | none | internal noise-channel tables and samplers; the channels are judged as instructions |
| `tsim.noise.channels.unique_columns` | not wanted | none | internal noise-channel tables and samplers; the channels are judged as instructions |
| `tsim.noise.channels.xor_convolve` | not wanted | none | internal noise-channel tables and samplers; the channels are judged as instructions |
| `tsim.sampler.SamplerStats.__eq__` | not wanted | none | internal sampling loop and its statistics |
| `tsim.sampler.SamplerStats.__init__` | not wanted | none | internal sampling loop and its statistics |
| `tsim.sampler.SamplerStats.__repr__` | not wanted | none | internal sampling loop and its statistics |
| `tsim.sampler.SamplerStats.active_width` | not wanted | none | internal sampling loop and its statistics |
| `tsim.sampler.SamplerStats.compiled_bytes` | not wanted | none | internal sampling loop and its statistics |
| `tsim.sampler.SamplerStats.component_widths` | not wanted | none | internal sampling loop and its statistics |
| `tsim.sampler.SamplerStats.device` | not wanted | none | internal sampling loop and its statistics |
| `tsim.sampler.SamplerStats.error_channel_bits` | not wanted | none | internal sampling loop and its statistics |
| `tsim.sampler.SamplerStats.num_actions` | not wanted | none | internal sampling loop and its statistics |
| `tsim.sampler.SamplerStats.num_components` | not wanted | none | internal sampling loop and its statistics |
| `tsim.sampler.SamplerStats.num_direct_outputs` | not wanted | none | internal sampling loop and its statistics |
| `tsim.sampler.SamplerStats.peak_bytes_per_shot` | not wanted | none | internal sampling loop and its statistics |
| `tsim.sampler.SamplerStats` | not wanted | none | internal sampling loop and its statistics |
| `tsim.sampler.sample_component` | not wanted | none | internal sampling loop and its statistics |
| `tsim.sampler.sample_program` | not wanted | none | internal sampling loop and its statistics |
| `tsim.statevector.gpu.noise.NoiseGroups.__eq__` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.gpu.noise.NoiseGroups.__init__` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.gpu.noise.NoiseGroups.__repr__` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.gpu.noise.NoiseGroups.faults` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.gpu.noise.NoiseGroups.max_events` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.gpu.noise.NoiseGroups.records` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.gpu.noise.NoiseGroups.segments` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.gpu.noise.NoiseGroups` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.gpu.noise.NoiseTables.__eq__` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.gpu.noise.NoiseTables.__init__` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.gpu.noise.NoiseTables.__repr__` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.gpu.noise.NoiseTables.block_shots` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.gpu.noise.NoiseTables.groups` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.gpu.noise.NoiseTables.num_words` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.gpu.noise.NoiseTables.outcome_start` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.gpu.noise.NoiseTables.overflow` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.gpu.noise.NoiseTables.p_fire` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.gpu.noise.NoiseTables.records` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.gpu.noise.NoiseTables.shared_bytes` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.gpu.noise.NoiseTables.shared_words` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.gpu.noise.NoiseTables.subset` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.gpu.noise.NoiseTables` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.gpu.noise.deferred_channels` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.gpu.noise.keep_threshold` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.gpu.noise.noise_tables` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.gpu.noise.pass_rate` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.gpu.noise.screen_pass_rate` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.gpu.noise.split` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.gpu.noise.words_fit` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.gpu.rows.select` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.gpu.tape.Dialect.__eq__` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.gpu.tape.Dialect.__init__` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.gpu.tape.Dialect.__repr__` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.gpu.tape.Dialect.amplitude_chunk` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.gpu.tape.Dialect.constant` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.gpu.tape.Dialect.deviation` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.gpu.tape.Dialect.float2` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.gpu.tape.Dialect.fmax` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.gpu.tape.Dialect.goto` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.gpu.tape.Dialect.hex64` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.gpu.tape.Dialect.inline` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.gpu.tape.Dialect.lane_mask` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.gpu.tape.Dialect.noinline` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.gpu.tape.Dialect.pair_projections` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.gpu.tape.Dialect.private` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.gpu.tape.Dialect.row_parity` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.gpu.tape.Dialect.rsqrt` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.gpu.tape.Dialect.shuffle1` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.gpu.tape.Dialect.shuffle2` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.gpu.tape.Dialect.u64` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.gpu.tape.Dialect` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.gpu.tape.TapeKernel.__eq__` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.gpu.tape.TapeKernel.__init__` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.gpu.tape.TapeKernel.__repr__` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.gpu.tape.TapeKernel.calls` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.gpu.tape.TapeKernel.functions` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.gpu.tape.TapeKernel.hits` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.gpu.tape.TapeKernel.psm_words` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.gpu.tape.TapeKernel.seeds` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.gpu.tape.TapeKernel.stores` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.gpu.tape.TapeKernel` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.gpu.tape.deviation` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.gpu.tape.f32` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.gpu.tape.loops` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.gpu.tape.rarest_branch` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.gpu.tape.supports` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.gpu.tape.tape_function` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.gpu.tape.tape_kernel` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.gpu.tape.threads_per_shot` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.metal.kernels.names` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.metal.kernels.source` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.metal.noise.noise_tables` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.metal.noise.source` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.metal.runtime.Buffer.__eq__` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.metal.runtime.Buffer.__init__` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.metal.runtime.Buffer.__repr__` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.metal.runtime.Buffer.array` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.metal.runtime.Buffer.handle` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.metal.runtime.Buffer` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.metal.runtime.CompileError` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.metal.runtime.Encoder.__init__` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.metal.runtime.Encoder.commit` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.metal.runtime.Encoder.dispatch` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.metal.runtime.Encoder` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.metal.runtime.Library.__init__` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.metal.runtime.Library.pipeline` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.metal.runtime.Library` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.metal.runtime.available` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.metal.runtime.buffer` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.metal.runtime.check_device` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.metal.runtime.device` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.metal.runtime.forked_after_init` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.metal.runtime.lanes_in_order` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.metal.runtime.metal` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.metal.runtime.queue` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.metal.runtime.unavailable` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.metal.runtime.upload` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.metal.runtime.wait` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.metal.sampler.MetalShotSampler.__init__` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.metal.sampler.MetalShotSampler.bytes_per_shot` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.metal.sampler.MetalShotSampler.device` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.metal.sampler.MetalShotSampler.direct_bools` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.metal.sampler.MetalShotSampler.layout` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.metal.sampler.MetalShotSampler.plan` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.metal.sampler.MetalShotSampler.reference` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.metal.sampler.MetalShotSampler.sample_accepted` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.metal.sampler.MetalShotSampler.sample` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.metal.sampler.MetalShotSampler.supports` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.metal.sampler.MetalShotSampler` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.metal.shot_sampler` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.pbc.ComponentLayout.__eq__` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.pbc.ComponentLayout.__init__` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.pbc.ComponentLayout.__repr__` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.pbc.ComponentLayout.f_position` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.pbc.ComponentLayout.f_selection` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.pbc.ComponentLayout.of` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.pbc.ComponentLayout.output_indices` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.pbc.ComponentLayout` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.pbc.PauliOps.__eq__` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.pbc.PauliOps.__init__` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.pbc.PauliOps.__repr__` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.pbc.PauliOps.angle` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.pbc.PauliOps.kind` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.pbc.PauliOps.num_f` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.pbc.PauliOps.num_lines` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.pbc.PauliOps.num_ops` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.pbc.PauliOps.num_outputs` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.pbc.PauliOps.sign` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.pbc.PauliOps.slot` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.pbc.PauliOps.take` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.pbc.PauliOps.x` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.pbc.PauliOps.z` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.pbc.PauliOps` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.pbc.anticommute` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.pbc.read_pauli_ops` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.plan.AffineRow.__eq__` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.plan.AffineRow.__init__` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.plan.AffineRow.__repr__` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.plan.AffineRow.constant` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.plan.AffineRow.evaluate` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.plan.AffineRow.terms` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.plan.AffineRow` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.plan.MeasureActive.__eq__` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.plan.MeasureActive.__init__` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.plan.MeasureActive.__repr__` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.plan.MeasureActive.branch` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.plan.MeasureActive.pivot` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.plan.MeasureActive.x` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.plan.MeasureActive.z` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.plan.MeasureActive` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.plan.MeasureDormant.__eq__` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.plan.MeasureDormant.__init__` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.plan.MeasureDormant.__repr__` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.plan.MeasureDormant.branch` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.plan.MeasureDormant` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.plan.Plan.__eq__` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.plan.Plan.__init__` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.plan.Plan.__repr__` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.plan.Plan.actions` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.plan.Plan.num_branches` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.plan.Plan.num_f` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.plan.Plan.num_symbols` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.plan.Plan.outputs` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.plan.Plan.width` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.plan.Plan` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.plan.Rotate.__eq__` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.plan.Rotate.__init__` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.plan.Rotate.__repr__` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.plan.Rotate.angle` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.plan.Rotate.sign` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.plan.Rotate.x` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.plan.Rotate.z` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.plan.Rotate` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.plan.plan` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.program.StatevectorComponent.__init__` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.program.StatevectorComponent.__repr__` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.program.StatevectorComponent.norm_warning_threshold` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.program.StatevectorComponent.num_actions` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.program.StatevectorComponent.num_outputs` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.program.StatevectorComponent.num_symbols` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.program.StatevectorComponent.output_indices` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.program.StatevectorComponent.tape` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.program.StatevectorComponent.width` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.program.StatevectorComponent` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.program.Tape.__repr__` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.program.Tape.branch` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.program.Tape.cos` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.program.Tape.extent` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.program.Tape.f_selection` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.program.Tape.kind` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.program.Tape.output_const` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.program.Tape.output_row` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.program.Tape.pivot` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.program.Tape.sign_const` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.program.Tape.sign_row` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.program.Tape.sin` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.program.Tape.x_mask` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.program.Tape.z_mask` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.program.Tape` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.program.compile_statevector_component` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.program.lower` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.program.plan_component` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.schedule.Schedule.__eq__` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.schedule.Schedule.__init__` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.schedule.Schedule.__repr__` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.schedule.Schedule.order` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.schedule.Schedule.width` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.schedule.Schedule` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.schedule.StabilizerGroup.__init__` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.schedule.StabilizerGroup.anticommuting` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.schedule.StabilizerGroup.contains` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.schedule.StabilizerGroup.copy` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.schedule.StabilizerGroup.measure` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.schedule.StabilizerGroup.rotate` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.schedule.StabilizerGroup.width` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.schedule.StabilizerGroup` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.schedule.anticommutation` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.schedule.schedule` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.shared.KeyBasis.__repr__` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.shared.KeyBasis.rows` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.shared.KeyBasis.sign_coords` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.shared.KeyBasis` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.shared.LaneProgram.__repr__` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.shared.LaneProgram.branch_row` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.shared.LaneProgram.branch` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.shared.LaneProgram.coin_pattern` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.shared.LaneProgram.cos` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.shared.LaneProgram.coupling` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.shared.LaneProgram.extent` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.shared.LaneProgram.factor` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.shared.LaneProgram.i_power` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.shared.LaneProgram.key_start` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.shared.LaneProgram.key_words` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.shared.LaneProgram.kind` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.shared.LaneProgram.lane_words` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.shared.LaneProgram.out_words` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.shared.LaneProgram.output_bit` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.shared.LaneProgram.output_word` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.shared.LaneProgram.pivot` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.shared.LaneProgram.prune_first` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.shared.LaneProgram.prune_outputs` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.shared.LaneProgram.prune_row` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.shared.LaneProgram.pruned` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.shared.LaneProgram.ps_mask` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.shared.LaneProgram.ps_word` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.shared.LaneProgram.ready` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.shared.LaneProgram.sign_const` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.shared.LaneProgram.sign_row` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.shared.LaneProgram.splits` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.shared.LaneProgram.width` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.shared.LaneProgram.x_mask` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.shared.LaneProgram.z_mask` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.shared.LaneProgram` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.shared.common_prefix` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.shared.key_basis` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.shared.lane_bytes` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.shared.lane_program` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.shared.max_lane_words` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.shared.pack_bits` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.shots.ShotLayout.__init__` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.shots.ShotLayout.__repr__` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.shots.ShotLayout.components` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.shots.ShotLayout.constant` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.shots.ShotLayout.direct_f` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.shots.ShotLayout.direct` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.shots.ShotLayout.key_starts` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.shots.ShotLayout.keys` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.shots.ShotLayout.noise` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.shots.ShotLayout.num_outputs` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.shots.ShotLayout.num_words` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.shots.ShotLayout.output_words` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.shots.ShotLayout` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.shots.ShotPlan.__init__` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.shots.ShotPlan.__repr__` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.shots.ShotPlan.programs` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.shots.ShotPlan.rejected` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.shots.ShotPlan.screen` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.shots.ShotPlan` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.shots.ShotSampler.__getstate__` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.shots.ShotSampler.__init__` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.shots.ShotSampler.bytes_per_shot` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.shots.ShotSampler.device` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.shots.ShotSampler.direct_bools` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.shots.ShotSampler.layout` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.shots.ShotSampler.plan` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.shots.ShotSampler.reference` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.shots.ShotSampler.sample` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.shots.ShotSampler` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.shots.bool_outputs` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.shots.memory_budget` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.shots.packed_outputs` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.shots.read_outputs` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.shots.shot_layout` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.statevector.shots.shot_plan` | not wanted | none | internals of tsim's statevector sampling backend (plans, tapes, GPU kernels) |
| `tsim.utils.clifford.expand_clifford_rotations` | not wanted | none | internal helpers behind the Circuit methods |
| `tsim.utils.clifford.is_clifford` | not wanted | none | internal helpers behind the Circuit methods |
| `tsim.utils.clifford.parametric_to_clifford_gates` | not wanted | none | internal helpers behind the Circuit methods |
| `tsim.utils.cuda_helpers.alloc_pinned_numpy` | not wanted | none | internal helpers behind the Circuit methods |
| `tsim.utils.cuda_helpers.copy_d2h` | not wanted | none | internal helpers behind the Circuit methods |
| `tsim.utils.diagram.Diagram.__init__` | not wanted | none | internal helpers behind the Circuit methods |
| `tsim.utils.diagram.Diagram.__str__` | not wanted | none | internal helpers behind the Circuit methods |
| `tsim.utils.diagram.Diagram` | not wanted | none | internal helpers behind the Circuit methods |
| `tsim.utils.diagram.GateLabel.__eq__` | not wanted | none | internal helpers behind the Circuit methods |
| `tsim.utils.diagram.GateLabel.__init__` | not wanted | none | internal helpers behind the Circuit methods |
| `tsim.utils.diagram.GateLabel.__repr__` | not wanted | none | internal helpers behind the Circuit methods |
| `tsim.utils.diagram.GateLabel.annotation` | not wanted | none | internal helpers behind the Circuit methods |
| `tsim.utils.diagram.GateLabel.label` | not wanted | none | internal helpers behind the Circuit methods |
| `tsim.utils.diagram.GateLabel` | not wanted | none | internal helpers behind the Circuit methods |
| `tsim.utils.diagram.draw_zx` | not wanted | none | internal helpers behind the Circuit methods |
| `tsim.utils.diagram.placeholders_to_t` | not wanted | none | internal helpers behind the Circuit methods |
| `tsim.utils.diagram.render_svg` | not wanted | none | internal helpers behind the Circuit methods |
| `tsim.utils.diagram.tagged_gates_to_placeholder` | not wanted | none | internal helpers behind the Circuit methods |
| `tsim.utils.diagram.wrap_svg_zoomable` | not wanted | none | internal helpers behind the Circuit methods |
| `tsim.utils.diagram.wrap_svg` | not wanted | none | internal helpers behind the Circuit methods |
| `tsim.utils.encoder.broadcast_targets` | not wanted | none | helper of the encoder |
| `tsim.utils.kernels.jit` | not wanted | none | internal helpers behind the Circuit methods |
| `tsim.utils.kernels.kernel` | not wanted | none | internal helpers behind the Circuit methods |
| `tsim.utils.kernels.run_tasks` | not wanted | none | internal helpers behind the Circuit methods |
| `tsim.utils.linalg.SparseGF2Matrix.__init__` | not wanted | none | internal helpers behind the Circuit methods |
| `tsim.utils.linalg.SparseGF2Matrix.columns` | not wanted | none | internal helpers behind the Circuit methods |
| `tsim.utils.linalg.SparseGF2Matrix.from_dense` | not wanted | none | internal helpers behind the Circuit methods |
| `tsim.utils.linalg.SparseGF2Matrix.shape` | not wanted | none | internal helpers behind the Circuit methods |
| `tsim.utils.linalg.SparseGF2Matrix.toarray` | not wanted | none | internal helpers behind the Circuit methods |
| `tsim.utils.linalg.SparseGF2Matrix` | not wanted | none | internal helpers behind the Circuit methods |
| `tsim.utils.linalg.find_basis_sparse` | not wanted | none | internal helpers behind the Circuit methods |
| `tsim.utils.linalg.find_basis` | not wanted | none | internal helpers behind the Circuit methods |
| `tsim.utils.linalg.matmul_gf2` | not wanted | none | internal helpers behind the Circuit methods |
| `tsim.utils.program_text.controlled_gate_decomposition_lines` | not wanted | none | internal helpers behind the Circuit methods |
| `tsim.utils.program_text.enriched_stim_error` | not wanted | none | internal helpers behind the Circuit methods |
| `tsim.utils.program_text.shorthand_to_stim` | not wanted | none | internal helpers behind the Circuit methods |
| `tsim.utils.program_text.stim_to_shorthand` | not wanted | none | internal helpers behind the Circuit methods |
| `tsim.utils.rng.log1m` | not wanted | none | internal helpers behind the Circuit methods |
| `tsim.utils.rng.next_skip` | not wanted | none | internal helpers behind the Circuit methods |
| `tsim.utils.rng.next_uniform` | not wanted | none | internal helpers behind the Circuit methods |
| `tsim.utils.rng.splitmix64` | not wanted | none | internal helpers behind the Circuit methods |


## ultsim

Exact, q = 2 only, no noise, at commit `bd94cf3b` (MIT). It is built from source and is not on PyPI, so these rows were judged from its public names and signatures and were not run against it. A leading dot is a method or attribute.

`pauli-strings-through-circuits` has a private call for 30 of the 53 distinct missing names: `.apply`, `.apply_gate`, `.from_paulis`, `.to_arrays`, `.to_paulis`, `PauliRows`, `conjugate`, `conjugate_many`, `.commutes_with`, `.identity`, `.letters`, `.sign`, `.single`, `.support`, `.to_label`, `.weight`, `PauliString`, `pauli`, `pauli_product`, `commutation_index`, `.evaluate`, `.expression`, `.parity_symbols`, `.record`, `.symbolic`, `MeasurementRecord`, `.detector`, `.detectors`, `expectation`, `.expectation`. No pushed branch has the rest.

| state | names |
|---|---|
| has | 21 |
| partly | 23 |
| missing | 54 |
| not wanted | 13 |

| name | state | sdim name | test | q | work | note |
|---|---|---|---|---|---|---|
| `.append` | has | sdim.Circuit.add_gate | tests/test_circuit.py::test_qudit_swap_computational_basis | every prime | none | One name for every gate. |
| `.copy` | has | Circuit.copy | tests/test_program_api.py | every prime | none | Instruction parameters are shared, unlike a new circuit. |
| `.cx` | has | sdim.Circuit.add_gate | tests/test_circuit.py::test_qudit_swap_computational_basis | every prime | none | One name for every gate. |
| `.cz` | has | sdim.Circuit.add_gate | tests/test_circuit.py::test_qudit_swap_computational_basis | every prime | none | One name for every gate. |
| `.extend` | has | Circuit.__iadd__ | tests/test_program_api.py | every prime | none | c += d. |
| `.h` | has | sdim.Circuit.add_gate | tests/test_circuit.py::test_qudit_swap_computational_basis | every prime | none | One name for every gate. |
| `.measure` | has | add_gate('M'), ExtendedTableau.measure | tests/test_circuit.py | every prime | none | Returns a MeasurementResult, not an int. |
| `.num_gates` | has | len(Circuit.operations) | tests/test_circuit_io.py | every prime | none | none |
| `.operations` | has | Circuit.operations | tests/test_circuit_io.py | every prime | none | none |
| `.run` | has | sdim.Program | tests/test_circuit.py | every prime | none | none |
| `.s` | has | sdim.Circuit.add_gate | tests/test_circuit.py::test_qudit_swap_computational_basis | every prime | none | One name for every gate. |
| `.sample` | has | Program.sample_measurements | tests/test_frame_arrays.py | every prime | none | Drawn by the frame simulator, not from a record. |
| `.sdg` | has | add_gate('P_INV') | tests/test_stim_io.py | every prime | none | Other name. |
| `.swap` | has | sdim.Circuit.add_gate | tests/test_circuit.py::test_qudit_swap_computational_basis | every prime | none | One name for every gate. |
| `.to_instructions` | has | Circuit.operations | tests/test_circuit_io.py | every prime | none | none |
| `.x` | has | sdim.Circuit.add_gate | tests/test_circuit.py::test_qudit_swap_computational_basis | every prime | none | One name for every gate. |
| `.z` | has | sdim.Circuit.add_gate | tests/test_circuit.py::test_qudit_swap_computational_basis | every prime | none | One name for every gate. |
| `Circuit(n)` | has | sdim.Circuit.add_gate | tests/test_circuit.py::test_qudit_swap_computational_basis | every prime | none | One name for every gate. |
| `Circuit.from_instructions` | has | add_gate in a loop | tests/test_circuit.py | every prime | none | none |
| `Operation` | has | sdim.circuit.CircuitInstruction | tests/test_circuit_io.py | every prime | none | none |
| `StabilizerConfiguration` | has | sdim.Program | tests/test_circuit.py | every prime | none | none |
| `.apply_pauli_correction` | partly | Program.apply_gate | tests/test_program_api.py | every prime | S | The caller reads the outcome first. |
| `.cpauli` | partly | a record control such as add_gate('CNOT', 'rec[-1]', q), run by sdim.magic | tests/test_stim_io.py::test_xtim_gates_and_feedback_round_trip | every prime | M | Program and the DEM refuse it. |
| `.destabilizer` | partly | ExtendedTableau blocks, destab_tableau | tests/test_circuit.py | every prime | S | Arrays, not strings. |
| `.destabilizers` | partly | ExtendedTableau blocks, destab_tableau | tests/test_circuit.py | every prime | S | Arrays, not strings. |
| `.num_measurements` | partly | the MeasurementResult list | tests/test_circuit.py | every prime | S | deterministic and measurement_value on each result. |
| `.num_random` | partly | the MeasurementResult list | tests/test_circuit.py | every prime | S | deterministic and measurement_value on each result. |
| `.outcomes` | partly | the MeasurementResult list | tests/test_circuit.py | every prime | S | deterministic and measurement_value on each result. |
| `.reset` | partly | add_gate('RESET') | tests/test_circuit.py | every prime | S | Reset in a circuit returns no outcome. |
| `.row` | partly | ExtendedTableau blocks, destab_tableau | tests/test_circuit.py | every prime | S | Arrays, not strings. |
| `.stabilizer` | partly | ExtendedTableau blocks, destab_tableau | tests/test_circuit.py | every prime | S | Arrays, not strings. |
| `.stabilizers` | partly | ExtendedTableau blocks, destab_tableau | tests/test_circuit.py | every prime | S | Arrays, not strings. |
| `.to_stim` | partly | sdim.stim_io.from_stim, to_stim | tests/test_stim_io.py | text at every prime, to_stim at q=2 | S | Text, not stim.Circuit objects. |
| `.values` | partly | the MeasurementResult list | tests/test_circuit.py | every prime | S | deterministic and measurement_value on each result. |
| `.y` | partly | sdim.stim_io.from_stim('Y 0') | tests/test_stim_io.py | q=2 only | S | No Y gate by name in Circuit. |
| `BACKEND` | partly | SDIM_NO_NATIVE=1 | tests/test_jit_modes.py | every prime | none | An environment variable, no call. |
| `Circuit.from_stim` | partly | sdim.stim_io.from_stim, to_stim | tests/test_stim_io.py | text at every prime, to_stim at q=2 | S | Text, not stim.Circuit objects. |
| `Circuit.random` | partly | sdim.random_circuit.generate_random_clifford_circuit | tests/test_cleanup.py::test_random_circuits_place_swap_and_n2_on_two_qudits | every prime | S | No measurement or correction probability. |
| `get_threads` | partly | NUMBA_NUM_THREADS | none | every prime | S | An environment variable, no call. |
| `parent_hamiltonian` | partly | ExtendedTableau.x_block, z_block | tests/test_circuit.py | every prime | S | Read from the tableau of a Program, with no string type. |
| `set_backend` | partly | SDIM_NO_NATIVE=1 | tests/test_jit_modes.py | every prime | none | An environment variable, no call. |
| `set_threads` | partly | NUMBA_NUM_THREADS | none | every prime | S | An environment variable, no call. |
| `simulate` | partly | Program(c).simulate() | tests/test_circuit.py | every prime | L | Outcomes are drawn. No symbolic run. Pauli strings and symbolic outcomes, assigned. |
| `stabilizer_generators` | partly | ExtendedTableau.x_block, z_block | tests/test_circuit.py | every prime | S | Read from the tableau of a Program, with no string type. |
| `.adjoint_row` | missing | none | none | not applicable | M | Rows in the Heisenberg picture with outcome symbols. |
| `.adjoint_symbols` | missing | none | none | not applicable | M | Rows in the Heisenberg picture with outcome symbols. |
| `.apply` | missing | none | none | not applicable | M | Pauli strings through a circuit. |
| `.apply_gate` | missing | none | none | not applicable | M | Pauli strings through a circuit. |
| `.commutes_with` | missing | none | none | not applicable | M | Pauli strings and symbolic outcomes, assigned. |
| `.depth` | missing | none | none | not applicable | S | Circuit utilities. |
| `.detector` | missing | none | none | not applicable | M | Detectors found without annotations. Assigned to no one. |
| `.detectors` | missing | none | none | not applicable | M | Detectors found without annotations. Assigned to no one. |
| `.evaluate` | missing | none | none | not applicable | L | Outcomes as formulas. Pauli strings and symbolic outcomes, assigned. |
| `.expand_to_generators` | missing | none | none | not applicable | S | Circuit utilities. |
| `.expectation` | missing | none | none | not applicable | M | Expectation values. |
| `.expression` | missing | none | none | not applicable | L | Outcomes as formulas. Pauli strings and symbolic outcomes, assigned. |
| `.from_codes` | missing | none | none | not applicable | M | Pauli strings and symbolic outcomes, assigned. |
| `.from_paulis` | missing | none | none | not applicable | M | Pauli strings through a circuit. |
| `.from_qiskit(p)` | missing | none | none | not applicable | M | sdim converts to Cirq only. |
| `.identity` | missing | none | none | not applicable | M | Pauli strings and symbolic outcomes, assigned. |
| `.inverse` | missing | none | none | not applicable | S | Circuit utilities. |
| `.is_hermitian` | missing | none | none | not applicable | M | Pauli strings and symbolic outcomes, assigned. |
| `.is_proper` | missing | none | none | not applicable | M | Rows in the Heisenberg picture with outcome symbols. |
| `.is_unitary` | missing | none | none | not applicable | S | Circuit utilities. |
| `.layers` | missing | none | none | not applicable | S | Circuit utilities. |
| `.letters` | missing | none | none | not applicable | M | Pauli strings and symbolic outcomes, assigned. |
| `.ops_array` | missing | none | none | not applicable | S | Circuit utilities. |
| `.parity_symbols` | missing | none | none | not applicable | L | Outcomes as formulas. Pauli strings and symbolic outcomes, assigned. |
| `.pauli_arrays` | missing | none | none | not applicable | S | Circuit utilities. |
| `.probability` | missing | none | none | not applicable | M | Expectation values. |
| `.record` | missing | none | none | not applicable | L | Outcomes as formulas. Pauli strings and symbolic outcomes, assigned. |
| `.row_symbols` | missing | none | none | not applicable | M | Rows in the Heisenberg picture with outcome symbols. |
| `.row_with_outcomes` | missing | none | none | not applicable | M | Rows in the Heisenberg picture with outcome symbols. |
| `.rows` | missing | none | none | not applicable | M | Rows in the Heisenberg picture with outcome symbols. |
| `.sign` | missing | none | none | not applicable | M | Pauli strings and symbolic outcomes, assigned. |
| `.single` | missing | none | none | not applicable | M | Pauli strings and symbolic outcomes, assigned. |
| `.support` | missing | none | none | not applicable | M | Pauli strings and symbolic outcomes, assigned. |
| `.symbolic` | missing | none | none | not applicable | L | Outcomes as formulas. Pauli strings and symbolic outcomes, assigned. |
| `.tau_mask` | missing | none | none | not applicable | M | Rows in the Heisenberg picture with outcome symbols. |
| `.to_arrays` | missing | none | none | not applicable | M | Pauli strings through a circuit. |
| `.to_label` | missing | none | none | not applicable | M | Pauli strings and symbolic outcomes, assigned. |
| `.to_paulis` | missing | none | none | not applicable | M | Pauli strings through a circuit. |
| `.to_qiskit` | missing | none | none | not applicable | M | sdim converts to Cirq only. |
| `.to_qiskit` | missing | none | none | not applicable | M | sdim converts to Cirq only. |
| `.to_qiskit_label` | missing | none | none | not applicable | M | sdim converts to Cirq only. |
| `.weight` | missing | none | none | not applicable | M | Pauli strings and symbolic outcomes, assigned. |
| `Circuit.from_qiskit` | missing | none | none | not applicable | M | sdim converts to Cirq only. |
| `Circuit.random_stream` | missing | none | none | not applicable | M | Gates made on the fly. |
| `MeasurementRecord` | missing | none | none | not applicable | L | Outcomes as formulas. Pauli strings and symbolic outcomes, assigned. |
| `PauliRows` | missing | none | none | not applicable | M | Pauli strings through a circuit. |
| `PauliString` | missing | none | none | not applicable | M | Pauli strings and symbolic outcomes, assigned. |
| `commutation_index` | missing | none | none | not applicable | M | Pauli strings and symbolic outcomes, assigned. |
| `conjugate` | missing | none | none | not applicable | M | Pauli strings through a circuit. |
| `conjugate_many` | missing | none | none | not applicable | M | Pauli strings through a circuit. |
| `conjugate_random` | missing | none | none | not applicable | M | Gates made on the fly. |
| `expectation` | missing | none | none | not applicable | M | Expectation values. |
| `pauli` | missing | none | none | not applicable | M | Pauli strings and symbolic outcomes, assigned. |
| `pauli_product` | missing | none | none | not applicable | M | Pauli strings and symbolic outcomes, assigned. |
| `.draw` | not wanted | none | none | not applicable | none | The rewrite rules of ultsim's paper, shown step by step. Not a use of a simulator. |
| `.normal_form` | not wanted | none | none | not applicable | none | The rewrite rules of ultsim's paper, shown step by step. Not a use of a simulator. |
| `.report` | not wanted | none | none | not applicable | none | The rewrite rules of ultsim's paper, shown step by step. Not a use of a simulator. |
| `.rewrite` | not wanted | none | none | not applicable | none | The rewrite rules of ultsim's paper, shown step by step. Not a use of a simulator. |
| `.total_rewrites` | not wanted | none | none | not applicable | none | The rewrite rules of ultsim's paper, shown step by step. Not a use of a simulator. |
| `GENERATOR_DECOMPOSITION` | not wanted | none | none | not applicable | none | The rewrite rules of ultsim's paper, shown step by step. Not a use of a simulator. |
| `HeisenbergDiagram` | not wanted | none | none | not applicable | none | The rewrite rules of ultsim's paper, shown step by step. Not a use of a simulator. |
| `RULES` | not wanted | none | none | not applicable | none | The rewrite rules of ultsim's paper, shown step by step. Not a use of a simulator. |
| `RewriteResult` | not wanted | none | none | not applicable | none | The rewrite rules of ultsim's paper, shown step by step. Not a use of a simulator. |
| `RewriteStep` | not wanted | none | none | not applicable | none | The rewrite rules of ultsim's paper, shown step by step. Not a use of a simulator. |
| `TABLE1` | not wanted | none | none | not applicable | none | The rewrite rules of ultsim's paper, shown step by step. Not a use of a simulator. |
| `build_extension` | not wanted | none | none | not applicable | none | sdim ships compiled wheels. |
| `build_kernels` | not wanted | none | none | not applicable | none | sdim ships compiled wheels. |
