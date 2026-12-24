# What sdim still lacks against Stim, xtim and ultsim

Counted on `merged-upgrades` 2c2fc3ba. A point is closed only when it is there. Built means that branch has a call for the entry, mostly private, and no value was compared. Same and differs come from runs of `compare.py`. The ultsim rows were judged by reading.

| tool | same | differs | built, not compared | open | not wanted |
|---|---|---|---|---|---|
| stim | 124 | 258 | 107 | 158 | 23 |
| xtim | 206 | 124 | 0 | 34 | 139 |
| ultsim | 21 | 23 | 28 | 26 | 13 |

## The bundles

"Before" is the count of 2026-12-23, which took pushed branches as part of sdim. So an entry that was built then and is not merged now counts as open again.

| bundle | open before | open now | of these, on a reviewed branch | on another pushed branch | on no branch |
|---|---|---|---|---|---|
| A, Pauli, Clifford and tableau algebra | 66 | 68 | 50 | 12 | 6 |
| B, errors, frames and utilities | 54 | 48 | 42 | 0 | 6 |
| C, diagrams | 9 | 9 | 9 | 0 | 0 |
| D, files, sweeps and tags | 22 | 22 | 20 | 0 | 2 |
| E, REPEAT block objects and folded models | 17 | 23 | 0 | 0 | 23 |
| F, xtim details | 5 | 5 | 0 | 3 | 2 |
| G, Qiskit | 5 | 5 | 5 | 0 | 0 |
| code circuit generators | 0 | 9 | 9 | 0 | 0 |
| other xtim features | 0 | 25 | 0 | 25 | 0 |
| GPU sampling | 0 | 4 | 0 | 0 | 4 |
| all | 178 | 218 | 135 | 40 | 43 |

## Waiting on reviewed branches

**`circuit-utilities`**, c9d4242e, 11 entries: circuit utilities 6, Qiskit conversion 5.

`ultsim .depth`, `ultsim .expand_to_generators`, `ultsim .from_qiskit(p)`, `ultsim .is_unitary`, `ultsim .layers`, `ultsim .ops_array`, `ultsim .pauli_arrays`, `ultsim .to_qiskit`, `ultsim .to_qiskit`, `ultsim .to_qiskit_label`, `ultsim Circuit.from_qiskit`.

**`more-diagrams`**, 251dc52a, 9 entries: diagrams 9.

`stim-command.diagram.--remove_noise`, `stim-diagram.interactive`, `stim-diagram.interactive-html`, `stim-diagram.matchgraph-3d`, `stim-diagram.matchgraph-3d-html`, `stim-diagram.timeline-3d`, `stim-diagram.timeline-3d-html`, `stim-diagram.timeslice-svg`, `stim-diagram.timeslice-svg-html`.

**`error-search-and-flows`**, 909bfcbb, 36 entries: explained errors 22, interactive frame simulator 6, circuit, model and flow utilities 5, SAT problem files 2, circuit utilities 1.

`stim-command.explain_errors.--dem_filter`, `stim-command.explain_errors.--single`, `stim.Circuit.approx_equals`, `stim.Circuit.inverse`, `stim.Circuit.likeliest_error_sat_problem`, `stim.Circuit.shortest_error_sat_problem`, `stim.Circuit.time_reversed_for_flows`, `stim.CircuitErrorLocation.flipped_measurement`, `stim.CircuitErrorLocation.tick_offset`, `stim.CircuitTargetsInsideInstruction`, `stim.CircuitTargetsInsideInstruction.__init__`, `stim.CircuitTargetsInsideInstruction.args`, `stim.CircuitTargetsInsideInstruction.gate`, `stim.CircuitTargetsInsideInstruction.target_range_end`, `stim.CircuitTargetsInsideInstruction.target_range_start`, `stim.CircuitTargetsInsideInstruction.targets_in_range`, `stim.DemTargetWithCoords`, `stim.DemTargetWithCoords.__init__`, `stim.DemTargetWithCoords.coords`, `stim.DemTargetWithCoords.dem_target`, `stim.DetectorErrorModel.approx_equals`, `stim.DetectorErrorModel.rounded`, `stim.FlipSimulator.append_measurement_flips`, `stim.FlipSimulator.broadcast_pauli_errors`, `stim.FlipSimulator.clear`, `stim.FlipSimulator.copy`, `stim.FlipSimulator.peek_pauli_flips`, `stim.FlipSimulator.set_pauli_flip`, `stim.FlippedMeasurement`, `stim.FlippedMeasurement.__init__`, `stim.FlippedMeasurement.record_index`, `stim.GateTargetWithCoords`, `stim.GateTargetWithCoords.__init__`, `stim.GateTargetWithCoords.coords`, `stim.GateTargetWithCoords.gate_target`, `ultsim .inverse`.

**`code-circuit-generators`**, fda35fb3, 9 entries: code circuit generators 9.

`stim-command.gen.--after_clifford_depolarization`, `stim-command.gen.--after_reset_flip_probability`, `stim-command.gen.--before_measure_flip_probability`, `stim-command.gen.--before_round_data_depolarization`, `stim-generated.color_code:memory_xyz`, `stim-generated.repetition_code:memory`, `stim-generated.surface_code:rotated_memory_x`, `stim-generated.surface_code:unrotated_memory_x`, `stim-generated.surface_code:unrotated_memory_z`.

**`pauli-strings-through-circuits`**, 8b595cd5, 50 entries: Clifford strings 21, tableau operators 12, rows with outcome symbols 6, Pauli string operators 5, interactive tableau calls 4, expectation values and probabilities 2.

`stim.CliffordString`, `stim.CliffordString.__add__`, `stim.CliffordString.__eq__`, `stim.CliffordString.__getitem__`, `stim.CliffordString.__iadd__`, `stim.CliffordString.__imul__`, `stim.CliffordString.__init__`, `stim.CliffordString.__ipow__`, `stim.CliffordString.__len__`, `stim.CliffordString.__mul__`, `stim.CliffordString.__pow__`, `stim.CliffordString.__repr__`, `stim.CliffordString.__rmul__`, `stim.CliffordString.__setitem__`, `stim.CliffordString.__str__`, `stim.CliffordString.all_cliffords_string`, `stim.CliffordString.copy`, `stim.CliffordString.random`, `stim.CliffordString.x_outputs`, `stim.CliffordString.y_outputs`, `stim.CliffordString.z_outputs`, `stim.PauliString.iter_all`, `stim.PauliStringIterator`, `stim.PauliStringIterator.__iter__`, `stim.PauliStringIterator.__next__`, `stim.Tableau.__add__`, `stim.Tableau.__iadd__`, `stim.Tableau.__pow__`, `stim.Tableau.inverse_x_output`, `stim.Tableau.inverse_y_output`, `stim.Tableau.inverse_z_output`, `stim.Tableau.iter_all`, `stim.Tableau.prepend`, `stim.Tableau.to_pauli_string`, `stim.TableauIterator`, `stim.TableauIterator.__iter__`, `stim.TableauIterator.__next__`, `stim.TableauSimulator.current_inverse_tableau`, `stim.TableauSimulator.do_tableau`, `stim.TableauSimulator.measure_kickback`, `stim.TableauSimulator.set_inverse_tableau`, `ultsim .adjoint_row`, `ultsim .adjoint_symbols`, `ultsim .expectation`, `ultsim .is_hermitian`, `ultsim .is_proper`, `ultsim .row_symbols`, `ultsim .row_with_outcomes`, `ultsim .rows`, `ultsim expectation`.

**`shot-file-options`**, d016c6c3, 20 entries: shot file options 12, sweep bits 4, tags 3, conversion of feedback circuits 1.

`stim-command.convert.--circuit`, `stim-command.convert.--obs_out`, `stim-command.convert.--obs_out_format`, `stim-command.convert.--types`, `stim-command.m2d.--ran_without_feedback`, `stim-command.m2d.--sweep`, `stim-command.m2d.--sweep_format`, `stim-command.sample_dem.--err_out_format`, `stim-command.sample_dem.--obs_out_format`, `stim-command.sample_dem.--out`, `stim-command.sample_dem.--out_format`, `stim-command.sample_dem.--replay_err_in_format`, `stim-syntax.sweep-target`, `stim-syntax.tag`, `stim.Circuit.num_sweep_bits`, `stim.CircuitInstruction.tag`, `stim.CompiledDemSampler.sample_write`, `stim.CompiledMeasurementsToDetectionEventsConverter.__repr__`, `stim.CompiledMeasurementsToDetectionEventsConverter.convert_file`, `stim.DemInstruction.tag`.

## On pushed branches that are not on the list for the next merge

**`missing-xtim-features`**, 415fcd72, 28 entries: other xtim features 25, state budget and attempt details 3.

`xtim-command.analyze_errors.--no-expectations`, `xtim.Circuit.__radd__`, `xtim.Circuit.expectation_columns`, `xtim.Consume.decisions`, `xtim.DemWithReject.dropped_expectation_columns`, `xtim.PostselectedLER.mode`, `xtim.PostselectedLER.p`, `xtim.RecordFidelity.clear`, `xtim.RecordFidelity.content_structures`, `xtim.RecordFidelity.stats`, `xtim.Result.decisions`, `xtim.Result.group_decisions`, `xtim.Result.group_outcomes`, `xtim.Result.group_plan_content`, `xtim.Result.group_prefix`, `xtim.Result.group_signs`, `xtim.Result.signs`, `xtim.Segment.born_dec`, `xtim.Segment.plan_structure`, `xtim.XtimDemWarning`, `xtim.attempts.AttemptProgram.decisions`, `xtim.attempts.AttemptProgram.p_factor`, `xtim.attempts.AttemptProgram.text_sha256`, `xtim.attempts.segment_seed`, `xtim.twirl.PartitionedTwirlSampler.record_report`, `xtim.xdem.XdemCorrection.late`, `xtim.xdem.XdemLaw.dim`, `xtim.xdem.XdemStatus.num_cspaces`.

**`clifford-string-algebra`**, its head, 12 entries: Pauli string operators 8, tableau operators 4.

`stim.PauliString.__getitem__`, `stim.PauliString.__itruediv__`, `stim.PauliString.__rmul__`, `stim.PauliString.__setitem__`, `stim.PauliString.__truediv__`, `stim.PauliString.extended_product`, `stim.PauliString.from_unitary_matrix`, `stim.Tableau.from_state_vector`, `stim.Tableau.inverse_x_output_pauli`, `stim.Tableau.inverse_y_output_pauli`, `stim.Tableau.inverse_z_output_pauli`, `ultsim .from_codes`.

## On no branch

What a user would miss first comes first. "Missed" and the size are the largest in a group, and both are estimates. GPU sampling is not planned.

| group | entries | missed | size |
|---|---|---|---|
| REPEAT block objects and folded models | 17 | sometimes | large |
| circuit, model and flow utilities | 2 | sometimes | medium |
| GPU sampling | 4 | sometimes | large |
| stack frames of explained errors | 6 | rarely | small |
| explained errors | 3 | rarely | small |
| gates made on the fly | 2 | rarely | medium |
| state budget and attempt details | 2 | rarely | medium |
| sweep bits | 2 | rarely | medium |
| Pauli string operators | 1 | rarely | medium |
| expectation values and probabilities | 1 | rarely | medium |
| interactive frame simulator | 1 | rarely | medium |
| interactive tableau calls | 1 | rarely | medium |
| rows with outcome symbols | 1 | rarely | medium |

### REPEAT block objects and folded models

| entry | missed | size | what it does |
|---|---|---|---|
| `stim-command.analyze_errors.--fold_loops` | sometimes | large | Write repeat blocks in the model for circuits with REPEAT. |
| `stim.CircuitRepeatBlock` | sometimes | large | A REPEAT block kept as one object in the circuit, so long memory experiments stay small. sdim unrolls REPEAT and has no loop object. |
| `stim.CircuitRepeatBlock.__init__` | sometimes | small | Build a loop from a count and a body. sdim unrolls REPEAT and has no loop object. |
| `stim.CircuitRepeatBlock.body_copy` | sometimes | small | The loop body as a circuit. sdim unrolls REPEAT and has no loop object. |
| `stim.CircuitRepeatBlock.repeat_count` | sometimes | small | The number of iterations. sdim unrolls REPEAT and has no loop object. |
| `stim.DemRepeatBlock` | sometimes | medium | A repeated block inside a model, so that r rounds cost one block of memory; sdim models are flat lists (read_xdem unrolls repeat blocks). Same for qudits. |
| `stim.DemRepeatBlock.repeat_count` | sometimes | small | The number of repetitions; sdim models are flat lists (read_xdem unrolls repeat blocks). Same for qudits. |
| `stim.CircuitRepeatBlock.__eq__` | rarely | small | Compare two loops by count and body. sdim unrolls REPEAT and has no loop object. |
| `stim.CircuitRepeatBlock.__repr__` | rarely | small | Printable form of a loop. sdim unrolls REPEAT and has no loop object. |
| `stim.CircuitRepeatBlock.name` | rarely | small | 'REPEAT', to walk a circuit uniformly. sdim unrolls REPEAT and has no loop object. |
| `stim.CircuitRepeatBlock.num_measurements` | rarely | small | Records added by the whole loop. sdim unrolls REPEAT and has no loop object. |
| `stim.CircuitRepeatBlock.tag` | rarely | small | A tag on a loop. sdim unrolls REPEAT and has no loop object. |
| `stim.DemRepeatBlock.__eq__` | rarely | small | Equality of repeat blocks; sdim models are flat lists (read_xdem unrolls repeat blocks). Same for qudits. |
| `stim.DemRepeatBlock.__init__` | rarely | small | Builds a repeat block; sdim models are flat lists (read_xdem unrolls repeat blocks). Same for qudits. |
| `stim.DemRepeatBlock.__repr__` | rarely | small | repr of a repeat block; sdim models are flat lists (read_xdem unrolls repeat blocks). Same for qudits. |
| `stim.DemRepeatBlock.body_copy` | rarely | small | The block's body as a model; sdim models are flat lists (read_xdem unrolls repeat blocks). Same for qudits. |
| `stim.DemRepeatBlock.type` | rarely | small | The kind 'repeat'; sdim models are flat lists (read_xdem unrolls repeat blocks). Same for qudits. |

### Circuit, model and flow utilities

| entry | missed | size | what it does |
|---|---|---|---|
| `stim.Flow.__mul__` | sometimes | medium | Product of two flows. |
| `stim.GateData.flows` | rarely | medium | The stabilizer flows of a gate (X -> Z, ...), for qudits Weyl operator images with phases. |

### GPU sampling

| entry | missed | size | what it does |
|---|---|---|---|
| `xtim.XdemSampler.device` | sometimes | large | sdim has no GPU sampling: no device= argument and no .device (xtim samples and scores on CUDA or Metal). |
| `xtim.gpu.available` | sometimes | large | sdim has no GPU sampling, so nothing says whether a GPU is usable. |
| `xtim.gpu.supports` | sometimes | large | sdim has no GPU sampling, so nothing says whether a GPU can serve a model. |
| `xtim.XtimGpuError` | rarely | small | sdim has no GPU sampler, so nothing raises a GPU error. It comes with GPU sampling. |

### Stack frames of explained errors

| entry | missed | size | what it does |
|---|---|---|---|
| `stim.CircuitErrorLocation.stack_frames` | rarely | small | sdim has no such object. Where the gate sits inside nested REPEAT blocks (sdim has none). |
| `stim.CircuitErrorLocationStackFrame` | rarely | small | sdim has no such object. One level of the REPEAT stack of an error location. |
| `stim.CircuitErrorLocationStackFrame.__init__` | rarely | small | sdim has no such object. Construct a stack frame. |
| `stim.CircuitErrorLocationStackFrame.instruction_offset` | rarely | small | sdim has no such object. Index of the instruction in its block; NoiseLocation.ir_index is only the flat index. |
| `stim.CircuitErrorLocationStackFrame.instruction_repetitions_arg` | rarely | small | sdim has no such object. The repeat count of the block at this level. |
| `stim.CircuitErrorLocationStackFrame.iteration_index` | rarely | small | sdim has no such object. Which iteration of the loop the fault is in. |

### Explained errors

| entry | missed | size | what it does |
|---|---|---|---|
| `stim.CircuitErrorLocation.noise_tag` | rarely | small | sdim has no such object. The tag of the noise instruction. |
| `stim.CircuitTargetsInsideInstruction.tag` | rarely | small | sdim has no such object. The instruction's tag. |
| `stim.FlippedMeasurement.observable` | rarely | small | sdim has no such object. The Pauli product that the flipped measurement measured. |

### Gates made on the fly

| entry | missed | size | what it does |
|---|---|---|---|
| `ultsim Circuit.random_stream` | rarely | medium | Gates made on the fly. |
| `ultsim conjugate_random` | rarely | medium | Gates made on the fly. |

### State budget and attempt details

| entry | missed | size | what it does |
|---|---|---|---|
| `xtim.live_state_bytes` | rarely | medium | sdim has no process-wide count of state memory (it stores no branch amplitudes). |
| `xtim.state_budget_bytes` | rarely | medium | sdim has no process-wide memory budget (only line budgets of DEM export). |

### Sweep bits

| entry | missed | size | what it does |
|---|---|---|---|
| `stim.GateTarget.is_sweep_bit_target` | rarely | small | sdim has no target objects: code that walks a circuit must tell target kinds apart from the gate name and params. |
| `stim.target_sweep_bit` | rarely | medium | A per-shot classical control bit sweep[k] (for q: a residue per shot). |

### Pauli string operators

| entry | missed | size | what it does |
|---|---|---|---|
| `stim.PauliString.to_tableau` | rarely | medium | The tableau of the Pauli (with stim.Tableau). |

### Expectation values and probabilities

| entry | missed | size | what it does |
|---|---|---|---|
| `ultsim .probability` | rarely | medium | Expectation values. |

### Interactive frame simulator

| entry | missed | size | what it does |
|---|---|---|---|
| `stim.FlipSimulator.to_numpy` | rarely | medium | Export the frames and record flips as arrays. |

### Interactive tableau calls

| entry | missed | size | what it does |
|---|---|---|---|
| `stim.TableauSimulator.set_state_from_state_vector` | rarely | medium | Would recognise a stabilizer state vector and build its tableau (with stim.Tableau.from_state_vector). |

### Rows with outcome symbols

| entry | missed | size | what it does |
|---|---|---|---|
| `ultsim .tau_mask` | rarely | medium | Rows in the Heisenberg picture with outcome symbols. |

## Differs: what a user who comes from that tool sees

No branch yet merges the observables of joined circuits.

| tool | wrong result, no error | raises | other name or form |
|---|---|---|---|
| stim | 28 | 22 | 208 |
| xtim | 26 | 55 | 43 |

### Wrong result, no error

| entry | why |
|---|---|
| `stim-command.detect` | With --out_format dets and no --obs_out, sdim omits the observables; --obs_out follows --out_format, not 01. Missing flags are refused. |
| `stim-command.detect.--out_format` | 01, b8 and r8 detector bytes match; dets drops L records, and --obs_out takes this format where Stim uses 01; hits and ptb64 are refused. |
| `stim-format.circuit-text(.stim)` | Each copy of a circuit still numbers its observables anew, where Stim and xtim add them into one. At q > 2 DETECTOR, CX and CZ mean other things, and U+2028 ends a comment. |
| `stim-format.dets` | detect --out_format dets without --obs_out omits the L records that Stim writes on the same line. |
| `stim-gate.CX` | Same at q = 2; at q > 2 CX has order q and record feedback applies X^+k, so Stim's undo and correction idioms give other results without warning. |
| `stim-gate.CZ` | Same at q = 2; at q > 2 CZ has order q, so applying it twice does not undo it. |
| `stim-gate.OBSERVABLE_INCLUDE` | + and * append new observables instead of merging by index; at q > 2 records are summed with coefficient 1. Pauli targets raise. |
| `stim.Circuit` | Empty circuit is true and str() drops parameters; text given to the constructor raises. |
| `stim.Circuit.__imul__` | Each copy of a circuit still numbers its observables anew, where Stim and xtim add them into one. |
| `stim.Circuit.__len__` | len(c) raises, but bool(c) of an empty circuit is True where Stim's is False. |
| `stim.Circuit.__mul__` | Each copy of a circuit still numbers its observables anew, where Stim and xtim add them into one. |
| `stim.Circuit.__rmul__` | Each copy of a circuit still numbers its observables anew, where Stim and xtim add them into one. |
| `stim.Circuit.__str__` | str() omits probabilities and detector expressions, so different circuits print alike. |
| `stim.CircuitInstruction.__str__` | str() gives 'gate_id qudit target' without the parameters. |
| `stim.CircuitInstruction.name` | .name exists with other values (CNOT, P, M_X, RESET, N1), so comparisons with Stim names are False. |
| `stim.CompiledDemSampler` | sample() returns int64 residues where Stim returns bool arrays. |
| `stim.CompiledDemSampler.sample` | int64 instead of bool changes ~ and mask indexing; return_errors and the third result raise. |
| `stim.CompiledMeasurementSampler.sample` | The translated call on the same Stim text has extra columns for every RESET. |
| `stim.CompiledMeasurementSampler.sample_bit_packed` | bit_packed=True packs the extra RESET columns too, shifting later bits. |
| `stim.DetectorErrorModel` | Stim text given to the constructor makes an empty model; str() doubles probabilities; == depends on sources. |
| `stim.DetectorErrorModel.__init__` | DetectorErrorModel(text) is accepted and gives an empty model (text stored as the dimension). |
| `stim.DetectorErrorModel.__len__` | len() raises, but bool() of an empty model is True where Stim's is False. |
| `stim.DetectorErrorModel.__str__` | Another text, with probabilities twice Stim's at q=2. |
| `stim.GateData.name` | .name exists with other values (CNOT, P, M_X). |
| `stim.PauliString` | The PauliProduct tuple answers len, +, *, iteration and == with tuple meanings. |
| `stim.PauliString.__eq__` | == depends on the order the factors were written in. |
| `stim.PauliString.__str__` | str() gives the tuple repr, not the Pauli string. |
| `stim.TableauSimulator` | ExtendedTableau.measure(q), same name, returns an object that is true even for outcome 0. |
| `xtim.Circuit.__add__` | Each copy of a circuit still numbers its observables anew, where Stim and xtim add them into one. |
| `xtim.Circuit.__iadd__` | Each copy of a circuit still numbers its observables anew, where Stim and xtim add them into one. |
| `xtim.Circuit.__imul__` | Each copy of a circuit still numbers its observables anew, where Stim and xtim add them into one. |
| `xtim.Circuit.__mul__` | Each copy of a circuit still numbers its observables anew, where Stim and xtim add them into one. |
| `xtim.Circuit.__rmul__` | Each copy of a circuit still numbers its observables anew, where Stim and xtim add them into one. |
| `xtim.Circuit.__str__` | str(c) is not circuit text and omits noise probabilities. |
| `xtim.Circuit.detector_error_model` | sdim.magic's function drops coordinates and reads a float approximate_disjoint_errors threshold as True. |
| `xtim.Circuit.detector_error_model_text` | Drops detector coordinates; a float approximate_disjoint_errors threshold is read as True. |
| `xtim.Circuit.detector_error_model_with_reject` | Same two problems; the flags and reject list agree. |
| `xtim.Consume` | Keywords raise, but positional flags change meaning (decisions -> observables). |
| `xtim.Consume.__init__` | Consume(True, True) declares observables where xtim declares decisions. |
| `xtim.DemWithReject.dem` | sdim DetectorErrorModel: other text and API, and probabilities in the uniform-draw convention (0.4 for a flip probability of 0.2). |
| `xtim.OutputState` | Signs are 0/1 exponents, not +1/-1 (and qubits is called qudits). |
| `xtim.Result.group_keys` | Opaque keys of another partition of the shots (documented). |
| `xtim.TwirlDetectorSampler` | sample() returns a tuple of integer arrays. |
| `xtim.TwirlDetectorSampler.sample` | Returns (detectors, observables) as int64, also with append_observables (a 1-tuple). |
| `xtim.XdemSampler` | compile_loop/XdemModel reuse sample, score, infidelity and counters with other return values and types. |
| `xtim.XdemSampler.counters` | counters()['shots'] leaves out infidelity's shots; other keys differ. |
| `xtim.XdemSampler.infidelity` | The decoder gets int64 detectors, not bool. |
| `xtim.XdemSampler.sample` | XdemModel.sample returns (detectors, observables), not (b8, status). |
| `xtim.XdemSampler.score` | The default rule is 'frame', not 'r2b'. |
| `xtim.extract_frame` | Pairs (k, coefficient) instead of k, and other answers on magic directions. |
| `xtim.output_state` | Signs are 0/1, not +1/-1. |
| `xtim.xdem.XdemStatus` | len() and fired mean other things. |
| `xtim.xdem.XdemStatus.__len__` | Known: 8, the number of fields. |
| `xtim.xdem.XdemStatus.fired` | Mechanism indices of sdim's model, not xdem line ids. |

### Raises

`stim-command.analyze_errors`, `stim-command.analyze_errors.--approximate_disjoint_errors`, `stim-command.detect.--append_observables`, `stim-gate.CY`, `stim-gate.DEPOLARIZE1`, `stim-gate.DEPOLARIZE2`, `stim-gate.SPP`, `stim-gate.SPP_DAG`, `stim-gate.XCZ`, `stim-gate.YCZ`, `stim.Circuit.__getitem__`, `stim.Circuit.__init__`, `stim.CircuitInstruction.__init__`, `stim.DetectorErrorModel.__add__`, `stim.DetectorErrorModel.__getitem__`, `stim.DetectorErrorModel.__iadd__`, `stim.DetectorErrorModel.__imul__`, `stim.DetectorErrorModel.__mul__`, `stim.DetectorErrorModel.__rmul__`, `stim.GateData.__init__`, `stim.PauliString.__neg__`, `stim.main`, `xtim-format.circuit-text(extended Stim)`, `xtim-gate.DECISION`, `xtim-gate.ELSE_CORRELATED_ERROR`, `xtim-gate.IF`, `xtim-gate.INPUT_BITS`, `xtim-gate.INPUT_QUBITS`, `xtim-gate.PAULI_EXPECTATION`, `xtim-gate.XCZ`, `xtim-gate.YCZ`, `xtim.Circuit.__init__`, `xtim.Circuit.__len__`, `xtim.Circuit.append`, `xtim.Circuit.extract_frame`, `xtim.Circuit.get_detector_coordinates`, `xtim.Circuit.num_expectations`, `xtim.Circuit.num_qubits`, `xtim.Circuit.text`, `xtim.Circuit.to_file`, `xtim.Consume.residual_law`, `xtim.ENGINE_VERSION`, `xtim.PostselectedLER`, `xtim.RecordFidelity.__init__`, `xtim.Result.group_plan`, `xtim.TwirlClass`, `xtim.TwirlDetectorSampler.engine_report`, `xtim.TwirlDetectorSampler.record_report`, `xtim.XtimDemError`, `xtim.XtimError`, `xtim.XtimFidelityRefusal`, `xtim.XtimParseError`, `xtim.XtimRejectError`, `xtim.XtimStimMissingError`, `xtim.XtimTwirlRefusal`, `xtim.XtimWarning`, `xtim.XtimXdemError`, `xtim.attempts.AttemptProgram.__copy__`, `xtim.attempts.AttemptProgram.__deepcopy__`, `xtim.attempts.AttemptProgram.classify`, `xtim.attempts.AttemptProgram.sampler`, `xtim.attempts.XtimAttemptRefusal`, `xtim.compile_segment`, `xtim.scale_noise`, `xtim.score_plain`, `xtim.twirl.PartitionedTwirlSampler`, `xtim.twirl.PartitionedTwirlSampler.num_decisions`, `xtim.twirl.PartitionedTwirlSampler.num_detectors`, `xtim.twirl.PartitionedTwirlSampler.sample`, `xtim.xdem.XdemCorrection.axes`, `xtim.xdem.XdemCorrection.c`, `xtim.xdem.XdemCorrection.frame`, `xtim.xdem.XdemCorrection.late_tau`, `xtim.xdem.XdemCorrection.pivots`, `xtim.xdem.XdemCorrection.y`, `xtim.xdem.XdemStatus.cspace`, `xtim.xdem.XdemStatus.cspaces`.

### Other name or form

`stim-command.diagram`, `stim-command.diagram.--in`, `stim-command.diagram.--out`, `stim-command.diagram.--type`, `stim-command.explain_errors`, `stim-command.explain_errors.--in`, `stim-command.explain_errors.--out`, `stim-command.gen`, `stim-command.gen.--code`, `stim-command.gen.--distance`, `stim-command.gen.--out`, `stim-command.gen.--rounds`, `stim-command.gen.--task`, `stim-command.help`, `stim-command.repl`, `stim-command.sample`, `stim-command.sample.--in`, `stim-command.sample.--seed`, `stim-command.sample.--shots`, `stim-command.sample_dem`, `stim-command.sample_dem.--err_out`, `stim-command.sample_dem.--in`, `stim-command.sample_dem.--obs_out`, `stim-command.sample_dem.--replay_err_in`, `stim-command.sample_dem.--seed`, `stim-command.sample_dem.--shots`, `stim-dem-instruction.detector`, `stim-dem-instruction.logical_observable`, `stim-dem-instruction.repeat`, `stim-dem-instruction.separator`, `stim-dem-instruction.shift_detectors`, `stim-diagram.timeline-text`, `stim-format.01`, `stim-format.b8`, `stim-format.detector-error-model-text(.dem)`, `stim-format.r8`, `stim-gate.REPEAT`, `stim-generated.surface_code:rotated_memory_z`, `stim-syntax.repeat-block`, `stim.Circuit.__repr__`, `stim.Circuit.append`, `stim.Circuit.append_from_stim_program_text`, `stim.Circuit.clear`, `stim.Circuit.compile_detector_sampler`, `stim.Circuit.compile_sampler`, `stim.Circuit.count_determined_measurements`, `stim.Circuit.decomposed`, `stim.Circuit.detector_error_model`, `stim.Circuit.diagram`, `stim.Circuit.explain_detector_error_model_errors`, `stim.Circuit.flattened_operations`, `stim.Circuit.generated`, `stim.Circuit.get_detector_coordinates`, `stim.Circuit.get_final_qubit_coordinates`, `stim.Circuit.insert`, `stim.Circuit.num_detectors`, `stim.Circuit.num_measurements`, `stim.Circuit.num_observables`, `stim.Circuit.num_qubits`, `stim.Circuit.num_ticks`, `stim.Circuit.pop`, `stim.Circuit.reference_sample`, `stim.Circuit.to_file`, `stim.Circuit.to_qasm`, `stim.CircuitErrorLocation`, `stim.CircuitErrorLocation.__init__`, `stim.CircuitErrorLocation.flipped_pauli_product`, `stim.CircuitErrorLocation.instruction_targets`, `stim.CircuitInstruction`, `stim.CircuitInstruction.__repr__`, `stim.CircuitInstruction.gate_args_copy`, `stim.CircuitInstruction.target_groups`, `stim.CircuitInstruction.targets_copy`, `stim.CompiledDetectorSampler`, `stim.CompiledDetectorSampler.__init__`, `stim.CompiledDetectorSampler.sample`, `stim.CompiledDetectorSampler.sample_bit_packed`, `stim.CompiledMeasurementSampler`, `stim.CompiledMeasurementSampler.__init__`, `stim.DemInstruction`, `stim.DemInstruction.__init__`, `stim.DemInstruction.__str__`, `stim.DemInstruction.args_copy`, `stim.DemInstruction.targets_copy`, `stim.DemTarget`, `stim.DemTarget.__str__`, `stim.DemTarget.is_logical_observable_id`, `stim.DemTarget.is_relative_detector_id`, `stim.DemTarget.logical_observable_id`, `stim.DemTarget.relative_detector_id`, `stim.DemTarget.val`, `stim.DetectorErrorModel.append`, `stim.DetectorErrorModel.clear`, `stim.DetectorErrorModel.copy`, `stim.DetectorErrorModel.flattened`, `stim.DetectorErrorModel.from_file`, `stim.DetectorErrorModel.get_detector_coordinates`, `stim.DetectorErrorModel.num_errors`, `stim.DetectorErrorModel.to_file`, `stim.DetectorErrorModel.without_tags`, `stim.ExplainedError`, `stim.ExplainedError.__init__`, `stim.ExplainedError.circuit_error_locations`, `stim.ExplainedError.dem_error_terms`, `stim.FlipSimulator`, `stim.FlipSimulator.__init__`, `stim.FlipSimulator.batch_size`, `stim.FlipSimulator.do`, `stim.FlipSimulator.get_detector_flips`, `stim.FlipSimulator.get_measurement_flips`, `stim.FlipSimulator.get_observable_flips`, `stim.FlipSimulator.num_detectors`, `stim.FlipSimulator.num_measurements`, `stim.FlipSimulator.num_observables`, `stim.FlipSimulator.num_qubits`, `stim.GateData`, `stim.GateData.__str__`, `stim.GateData.aliases`, `stim.GateData.is_single_qubit_gate`, `stim.GateData.is_two_qubit_gate`, `stim.GateData.unitary_matrix`, `stim.GateTarget`, `stim.GateTarget.__eq__`, `stim.GateTarget.__init__`, `stim.GateTarget.__repr__`, `stim.GateTarget.qubit_value`, `stim.GateTarget.value`, `stim.PauliString.__init__`, `stim.PauliString.__repr__`, `stim.PauliString.copy`, `stim.PauliString.from_numpy`, `stim.PauliString.pauli_indices`, `stim.PauliString.sign`, `stim.PauliString.to_numpy`, `stim.PauliString.weight`, `stim.Tableau`, `stim.Tableau.__repr__`, `stim.Tableau.__str__`, `stim.Tableau.append`, `stim.Tableau.from_circuit`, `stim.Tableau.from_conjugated_generators`, `stim.Tableau.from_named_gate`, `stim.Tableau.from_numpy`, `stim.Tableau.random`, `stim.Tableau.to_numpy`, `stim.Tableau.to_stabilizers`, `stim.Tableau.to_state_vector`, `stim.Tableau.to_unitary_matrix`, `stim.Tableau.x_output`, `stim.Tableau.x_output_pauli`, `stim.Tableau.x_sign`, `stim.Tableau.y_output`, `stim.Tableau.y_output_pauli`, `stim.Tableau.y_sign`, `stim.Tableau.z_output`, `stim.Tableau.z_output_pauli`, `stim.Tableau.z_sign`, `stim.TableauSimulator.__init__`, `stim.TableauSimulator.c_xyz`, `stim.TableauSimulator.c_zyx`, `stim.TableauSimulator.canonical_stabilizers`, `stim.TableauSimulator.copy`, `stim.TableauSimulator.current_measurement_record`, `stim.TableauSimulator.cy`, `stim.TableauSimulator.do`, `stim.TableauSimulator.do_circuit`, `stim.TableauSimulator.do_pauli_string`, `stim.TableauSimulator.h_xy`, `stim.TableauSimulator.h_yz`, `stim.TableauSimulator.iswap`, `stim.TableauSimulator.iswap_dag`, `stim.TableauSimulator.measure_many`, `stim.TableauSimulator.measure_observable`, `stim.TableauSimulator.peek_bloch`, `stim.TableauSimulator.peek_observable_expectation`, `stim.TableauSimulator.peek_x`, `stim.TableauSimulator.peek_y`, `stim.TableauSimulator.peek_z`, `stim.TableauSimulator.reset`, `stim.TableauSimulator.reset_x`, `stim.TableauSimulator.reset_y`, `stim.TableauSimulator.reset_z`, `stim.TableauSimulator.set_num_qubits`, `stim.TableauSimulator.sqrt_x`, `stim.TableauSimulator.sqrt_x_dag`, `stim.TableauSimulator.sqrt_y`, `stim.TableauSimulator.sqrt_y_dag`, `stim.TableauSimulator.state_vector`, `stim.TableauSimulator.xcx`, `stim.TableauSimulator.xcy`, `stim.TableauSimulator.xcz`, `stim.TableauSimulator.y`, `stim.TableauSimulator.y_error`, `stim.TableauSimulator.ycx`, `stim.TableauSimulator.ycy`, `stim.TableauSimulator.ycz`, `stim.TableauSimulator.zcy`, `stim.gate_data`, `stim.target_combined_paulis`, `stim.target_combiner`, `stim.target_inv`, `stim.target_logical_observable_id`, `stim.target_pauli`, `stim.target_rec`, `stim.target_relative_detector_id`, `stim.target_x`, `stim.target_y`, `stim.target_z`, `xtim-gate.REPEAT`, `xtim.Circuit`, `xtim.Circuit.__repr__`, `xtim.Circuit.postselected_logical_error_rate`, `xtim.Consume.__repr__`, `xtim.DemWithReject`, `xtim.DemWithReject.__repr__`, `xtim.DemWithReject.postselect_faults`, `xtim.DemWithReject.reject_detectors`, `xtim.OutputState.__repr__`, `xtim.PostselectedLER.__repr__`, `xtim.PostselectedLER.warnings`, `xtim.RecordFidelity`, `xtim.Result`, `xtim.Result.__repr__`, `xtim.Segment`, `xtim.Segment.__repr__`, `xtim.TwirlDetectorSampler.__repr__`, `xtim.XdemSampler.__init__`, `xtim.XdemSampler.__repr__`, `xtim.XdemSampler.correction`, `xtim.XtimCapacityError`, `xtim.attempts.AttemptProgram`, `xtim.attempts.AttemptProgram.__repr__`, `xtim.attempts.sample_until_accept`, `xtim.bare_state_of`, `xtim.compile_twirl_sampler`, `xtim.compile_twirl_sampler_from_ideal_state`, `xtim.example_path`, `xtim.input_state_of`, `xtim.list_examples`, `xtim.load_example`, `xtim.output_is_deterministic`, `xtim.postselected_logical_error_rate`, `xtim.twirl.TwirlBatch`, `xtim.twirl.TwirlBatch.__repr__`, `xtim.xdem.InfidelityResult`, `xtim.xdem.InfidelityResult.__repr__`, `xtim.xdem.XdemCorrection`, `xtim.xdem.XdemCorrection.__repr__`, `xtim.xdem.XdemCorrection.applied`, `xtim.xdem.XdemLaw.__repr__`, `xtim.xdem.XdemStatus.__repr__`.

The reason for each of these is in [`feature-comparison.tsv`](feature-comparison.tsv).
