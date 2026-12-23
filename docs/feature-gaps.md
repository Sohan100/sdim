# What sdim still lacks against Stim, xtim and ultsim

These branches count as part of sdim here, and none of them is merged by this page: `merged-upgrades` 5efbe42b, `missing-xtim-features` 12747c07, `heralded-noise` 7abb75a0, `shot-files-and-conversion` b05eb5f8, `pauli-strings-through-circuits` 01e8e2c2, `error-search-and-flows` 19375271, `feedback-circuits-odd-q` f51b0baf, `fewer-active-qubits` ba5a43dc, `code-circuit-generators` f2dc759c, `graphlike-error-splitting` bc21e87e. `feature-comparison` counts too, for gate data. Names are as they are on the branches, and nothing public changes.

Same and differs come from runs, of `compare.py` inside each head for what a branch changed. Built means a branch has a call for the entry and no value was compared. Most of those calls are private. The ultsim rows were judged by reading.

| tool | same | differs | built, not compared | missing | not wanted |
|---|---|---|---|---|---|
| stim | 124 | 258 | 116 | 166 | 6 |
| xtim | 213 | 127 | 15 | 9 | 139 |
| ultsim | 21 | 23 | 30 | 24 | 13 |

## Missing

One session could build each lettered bundle: A, Pauli, Clifford and tableau algebra, B, errors, frames and utilities, C, diagrams, D, files, sweeps and tags, E, repeat blocks, F, xtim details, G, Qiskit.

| bundle | group | entries | makes sense at q > 2 | sits on |
|---|---|---|---|---|
| A | Clifford strings | 21 | yes | _pauli_string.PauliString, _clifford_tableau |
| A | Gates made on the fly | 2 | yes | _pauli_run |
| A | Interactive tableau simulator calls | 5 | yes | tableau_prime.ExtendedTableau, _clifford_tableau |
| A | Pauli string operators | 14 | yes | _pauli_string.PauliString |
| A | Probability of an outcome | 1 | yes | _expectation |
| A | Rows with outcome symbols | 7 | yes | _symbol_run, _pauli_run |
| A | Tableau operators and iterators | 16 | yes | _clifford_tableau.CliffordTableau |
| B | Circuit utilities | 7 | yes | circuit.py |
| B | Circuit, model and flow utilities | 7 | yes | circuit.py, dem.py, _flows |
| B | Explaining errors | 31 | yes | dem.py mechanism sources, _error_search |
| B | Interactive frame simulator | 7 | yes | the frame sampler in program.py |
| B | SAT problem files | 2 | q = 2 only as written | _error_search |
| C | Diagrams | 9 | yes | _diagrams |
| D | Conversion of feedback circuits | 1 | yes | _m2d, _feedback_rewrite |
| D | Shot file options | 12 | yes | _shots, _m2d, the model sampler |
| D | Sweep bits | 6 | yes, a sweep value is a digit mod q | the sweep switch of gatedata, _m2d |
| D | Tags | 3 | yes | operation parameters, stim_io |
| E | REPEAT block objects and folded models | 17 | yes | circuit._OperationStore (repeat-blocks-in-circuits, which was not on the list of heads) |
| F | State budget and attempt details | 5 | yes | port.py, magic.py |
| G | Qiskit conversion | 5 | no, Qiskit is qubits only | cirq_interop |
| - | GPU sampling (not planned) | 4 | yes | nothing |
| - | Stim's own object shapes (we would mark them not wanted) | 17 | no meaning of its own | _gate_facts |

### Clifford strings

Bundle A. q > 2: yes. Sits on _pauli_string.PauliString, _clifford_tableau.

| entry | size | what it does |
|---|---|---|
| `stim.CliffordString.__add__` | small | Concatenate. |
| `stim.CliffordString.__eq__` | small | Equality. |
| `stim.CliffordString.__getitem__` | small | One gate or a slice. |
| `stim.CliffordString.__iadd__` | small | Concatenate in place. |
| `stim.CliffordString.__imul__` | small | Composition in place. |
| `stim.CliffordString.__init__` | small | Construct from a length, names or a circuit. |
| `stim.CliffordString.__ipow__` | small | Powers in place. |
| `stim.CliffordString.__len__` | small | Length. |
| `stim.CliffordString.__mul__` | small | Qudit-wise composition. |
| `stim.CliffordString.__pow__` | small | Qudit-wise powers. |
| `stim.CliffordString.__repr__` | small | Text form that rebuilds it. |
| `stim.CliffordString.__rmul__` | small | Repeat. |
| `stim.CliffordString.__setitem__` | small | Replace gates. |
| `stim.CliffordString.__str__` | small | Text form. |
| `stim.CliffordString.all_cliffords_string` | small | All one-qudit Cliffords (q^3 (q^2 - 1) of them mod phase, so only small q). |
| `stim.CliffordString.copy` | small | Copy. |
| `stim.CliffordString.random` | small | Uniform random one-qudit Cliffords. |
| `stim.CliffordString.x_outputs` | small | Images of X on every qudit. |
| `stim.CliffordString.y_outputs` | small | Images of Y on every qudit. |
| `stim.CliffordString.z_outputs` | small | Images of Z on every qudit. |
| `stim.CliffordString` | small | A string of one-qudit Cliffords, each a SL(2, Z_q) matrix and a Pauli. |

### Gates made on the fly

Bundle A. q > 2: yes. Sits on _pauli_run.

| entry | size | what it does |
|---|---|---|
| ultsim `Circuit.random_stream` | medium | Gates made on the fly. |
| ultsim `conjugate_random` | medium | Gates made on the fly. |

### Interactive tableau simulator calls

Bundle A. q > 2: yes. Sits on tableau_prime.ExtendedTableau, _clifford_tableau.

| entry | size | what it does |
|---|---|---|
| `stim.TableauSimulator.current_inverse_tableau` | medium | sdim stores the forward tableau (destabilizers, stabilizers) and has no inversion (with stim.Tableau). |
| `stim.TableauSimulator.do_tableau` | medium | Would apply an arbitrary Clifford tableau over Z_q to chosen qudits of the state (with stim.Tableau). |
| `stim.TableauSimulator.measure_kickback` | small | Would also return the Pauli that relates the two outcomes of a random measurement: the stabilizer that was replaced, a Weyl product at prime q whose power k shifts the outcome by k. |
| `stim.TableauSimulator.set_inverse_tableau` | medium | Would set the state from an inverse tableau. Program(circuit, tableau) takes forward arrays only. |
| `stim.TableauSimulator.set_state_from_state_vector` | medium | Would recognise a stabilizer state vector and build its tableau (with stim.Tableau.from_state_vector). |

### Pauli string operators

Bundle A. q > 2: yes. Sits on _pauli_string.PauliString.

| entry | size | what it does |
|---|---|---|
| `stim.PauliString.__getitem__` | medium | Read one qudit's (x, z) or a slice. |
| `stim.PauliString.__itruediv__` | small | In-place division by a phase. |
| `stim.PauliString.__rmul__` | small | Phase times a Pauli string. |
| `stim.PauliString.__setitem__` | medium | Set one qudit's Pauli. |
| `stim.PauliString.__truediv__` | small | Divide by a phase. |
| `stim.PauliString.extended_product` | small | Product and phase returned separately. |
| `stim.PauliString.from_unitary_matrix` | small | Recognise a Weyl operator given as a matrix. |
| `stim.PauliString.iter_all` | small | Enumerate Pauli strings by weight. |
| `stim.PauliString.to_tableau` | medium | The tableau of the Pauli (with stim.Tableau). |
| `stim.PauliStringIterator.__iter__` | small | With stim.PauliString.iter_all: iterator over Pauli strings. |
| `stim.PauliStringIterator.__next__` | small | With stim.PauliString.iter_all: iterator over Pauli strings. |
| `stim.PauliStringIterator` | small | With stim.PauliString.iter_all: iterator over Pauli strings. |
| ultsim `.from_codes` | medium | Pauli strings and symbolic outcomes, assigned. |
| ultsim `.is_hermitian` | medium | Pauli strings and symbolic outcomes, assigned. |

### Probability of an outcome

Bundle A. q > 2: yes. Sits on _expectation.

| entry | size | what it does |
|---|---|---|
| ultsim `.probability` | medium | Expectation values. |

### Rows with outcome symbols

Bundle A. q > 2: yes. Sits on _symbol_run, _pauli_run.

| entry | size | what it does |
|---|---|---|
| ultsim `.adjoint_row` | medium | Rows in the Heisenberg picture with outcome symbols. |
| ultsim `.adjoint_symbols` | medium | Rows in the Heisenberg picture with outcome symbols. |
| ultsim `.is_proper` | medium | Rows in the Heisenberg picture with outcome symbols. |
| ultsim `.row_symbols` | medium | Rows in the Heisenberg picture with outcome symbols. |
| ultsim `.row_with_outcomes` | medium | Rows in the Heisenberg picture with outcome symbols. |
| ultsim `.rows` | medium | Rows in the Heisenberg picture with outcome symbols. |
| ultsim `.tau_mask` | medium | Rows in the Heisenberg picture with outcome symbols. |

### Tableau operators and iterators

Bundle A. q > 2: yes. Sits on _clifford_tableau.CliffordTableau.

| entry | size | what it does |
|---|---|---|
| `stim.Tableau.__add__` | medium | Direct sum of two tableaus. |
| `stim.Tableau.__iadd__` | medium | In-place direct sum. |
| `stim.Tableau.__pow__` | medium | Integer powers, negative included. |
| `stim.Tableau.from_state_vector` | medium | Would build the tableau of a stabilizer state vector over qudits. |
| `stim.Tableau.inverse_x_output_pauli` | small | One entry of the image of X under the inverse. |
| `stim.Tableau.inverse_x_output` | small | Image of X under the inverse. |
| `stim.Tableau.inverse_y_output_pauli` | small | One entry of the image of Y under the inverse. |
| `stim.Tableau.inverse_y_output` | small | Image of Y under the inverse. |
| `stim.Tableau.inverse_z_output_pauli` | small | One entry of the image of Z under the inverse. |
| `stim.Tableau.inverse_z_output` | small | Image of Z under the inverse. |
| `stim.Tableau.iter_all` | medium | Would enumerate all n-qudit Cliffords (the number grows fast with q). |
| `stim.Tableau.prepend` | medium | Apply a gate before the Clifford. |
| `stim.Tableau.to_pauli_string` | small | Would return the Pauli that a Pauli tableau stands for (read from the signs). |
| `stim.TableauIterator.__iter__` | medium | With stim.Tableau.iter_all: iterator over all Cliffords. |
| `stim.TableauIterator.__next__` | medium | With stim.Tableau.iter_all: iterator over all Cliffords. |
| `stim.TableauIterator` | medium | With stim.Tableau.iter_all: iterator over all Cliffords. |

### Circuit utilities

Bundle B. q > 2: yes. Sits on circuit.py.

| entry | size | what it does |
|---|---|---|
| ultsim `.depth` | small | Circuit utilities. |
| ultsim `.expand_to_generators` | small | Circuit utilities. |
| ultsim `.inverse` | small | Circuit utilities. |
| ultsim `.is_unitary` | small | Circuit utilities. |
| ultsim `.layers` | small | Circuit utilities. |
| ultsim `.ops_array` | small | Circuit utilities. |
| ultsim `.pauli_arrays` | small | Circuit utilities. |

### Circuit, model and flow utilities

Bundle B. q > 2: yes. Sits on circuit.py, dem.py, _flows.

| entry | size | what it does |
|---|---|---|
| `stim.Circuit.approx_equals` | small | Equality up to atol on noise probabilities (same gates and qudits, every probability of pauli_probs/prob within atol). |
| `stim.Circuit.inverse` | small | The inverse of a unitary circuit: reversed order, each gate replaced by its _INV (and noise kept), refusing measurements and resets. |
| `stim.Circuit.time_reversed_for_flows` | large | Time-reverse a circuit so that it implements the reversed flows, turning measurements into resets. |
| `stim.DetectorErrorModel.approx_equals` | small | Equality with a probability tolerance; == on sdim models is exact. For qudits also compare the generator coefficients up to a unit of Z_q. |
| `stim.DetectorErrorModel.rounded` | small | A copy with probabilities rounded to n digits, for comparing models and for files. |
| `stim.Flow.__mul__` | medium | Product of two flows. |
| `stim.GateData.flows` | medium | The stabilizer flows of a gate (X -> Z, ...), for qudits Weyl operator images with phases. |

### Explaining errors

Bundle B. q > 2: yes. Sits on dem.py mechanism sources, _error_search.

| entry | size | what it does |
|---|---|---|
| `stim-command.explain_errors.--dem_filter` | small | Explain only the errors listed in a DEM file. |
| `stim-command.explain_errors.--single` | small | One representative circuit location per error. |
| `stim.CircuitErrorLocation.flipped_measurement` | small | sdim has no such object. Which record a measurement error flips (with the measured product); sdim models M(p) as a flip on an ancilla. |
| `stim.CircuitErrorLocation.noise_tag` | small | sdim has no such object. The tag of the noise instruction. |
| `stim.CircuitErrorLocation.stack_frames` | small | sdim has no such object. Where the gate sits inside nested REPEAT blocks (sdim has none). |
| `stim.CircuitErrorLocation.tick_offset` | small | The number of TICKs before the fault, to find it in time; today one must count TICKs up to NoiseLocation.ir_index by hand. |
| `stim.CircuitErrorLocationStackFrame.__init__` | small | sdim has no such object. Construct a stack frame. |
| `stim.CircuitErrorLocationStackFrame.instruction_offset` | small | sdim has no such object. Index of the instruction in its block; NoiseLocation.ir_index is only the flat index. |
| `stim.CircuitErrorLocationStackFrame.instruction_repetitions_arg` | small | sdim has no such object. The repeat count of the block at this level. |
| `stim.CircuitErrorLocationStackFrame.iteration_index` | small | sdim has no such object. Which iteration of the loop the fault is in. |
| `stim.CircuitErrorLocationStackFrame` | small | sdim has no such object. One level of the REPEAT stack of an error location. |
| `stim.CircuitTargetsInsideInstruction.__init__` | small | sdim has no such object. Construct one. |
| `stim.CircuitTargetsInsideInstruction.args` | small | sdim has no such object. The noise instruction's arguments; NoiseLocation.probability holds one number. |
| `stim.CircuitTargetsInsideInstruction.gate` | small | sdim has no such object. The noise gate's name; sdim has it only inside NoiseLocation.source. |
| `stim.CircuitTargetsInsideInstruction.tag` | small | sdim has no such object. The instruction's tag. |
| `stim.CircuitTargetsInsideInstruction.target_range_end` | small | sdim has no such object. End of the target range. |
| `stim.CircuitTargetsInsideInstruction.target_range_start` | small | sdim has no such object. First target of the range; sdim instructions have one target each. |
| `stim.CircuitTargetsInsideInstruction.targets_in_range` | small | sdim has no such object. The targets with coordinates; sdim has NoiseLocation.qudits without coordinates. |
| `stim.CircuitTargetsInsideInstruction` | small | sdim has no such object. The gate, arguments and target range of a fault inside a fused instruction. |
| `stim.DemTargetWithCoords.__init__` | small | A target with its coordinates, as error explanations report it. sdim has the coordinates only as StimInfo.detector_coords[i] and no error explanation that pairs them. Same for qudits. |
| `stim.DemTargetWithCoords.coords` | small | A target with its coordinates, as error explanations report it. sdim has the coordinates only as StimInfo.detector_coords[i] and no error explanation that pairs them. Same for qudits. |
| `stim.DemTargetWithCoords.dem_target` | small | A target with its coordinates, as error explanations report it. sdim has the coordinates only as StimInfo.detector_coords[i] and no error explanation that pairs them. Same for qudits. |
| `stim.DemTargetWithCoords` | small | A target with its coordinates, as error explanations report it. sdim has the coordinates only as StimInfo.detector_coords[i] and no error explanation that pairs them. Same for qudits. |
| `stim.FlippedMeasurement.__init__` | small | sdim has no such object. Construct one. |
| `stim.FlippedMeasurement.observable` | small | sdim has no such object. The Pauli product that the flipped measurement measured. |
| `stim.FlippedMeasurement.record_index` | small | sdim has no such object. Which record flips. |
| `stim.FlippedMeasurement` | small | sdim has no such object. A flipped record of an explained error. |
| `stim.GateTargetWithCoords.__init__` | small | sdim has no such object. Construct one. |
| `stim.GateTargetWithCoords.coords` | small | sdim has no such object. Coordinates of a fault's qubit; sdim has StimInfo.qubit_coords to look up by hand. |
| `stim.GateTargetWithCoords.gate_target` | small | sdim has no such object. The target itself. |
| `stim.GateTargetWithCoords` | small | sdim has no such object. A target with its qubit coordinates. |

### Interactive frame simulator

Bundle B. q > 2: yes. Sits on the frame sampler in program.py.

| entry | size | what it does |
|---|---|---|
| `stim.FlipSimulator.append_measurement_flips` | medium | Inject record flips computed outside. |
| `stim.FlipSimulator.broadcast_pauli_errors` | medium | Apply X^a Z^b to the frames selected by a (qudit, shot) mask; an N1 gate cannot choose shots. |
| `stim.FlipSimulator.clear` | medium | Reset the frames and records for reuse. |
| `stim.FlipSimulator.copy` | medium | Copy a simulator mid-circuit. |
| `stim.FlipSimulator.peek_pauli_flips` | medium | Read the Pauli frame of each shot between instructions. |
| `stim.FlipSimulator.set_pauli_flip` | medium | Set one frame entry (x, z mod q). |
| `stim.FlipSimulator.to_numpy` | medium | Export the frames and record flips as arrays. |

### SAT problem files

Bundle B. q > 2: q = 2 only as written. Sits on _error_search.

| entry | size | what it does |
|---|---|---|
| `stim.Circuit.likeliest_error_sat_problem` | medium | Write the maxSAT problem whose solution is the most likely undetectable logical error. |
| `stim.Circuit.shortest_error_sat_problem` | medium | Write the maxSAT problem of the minimum-weight undetectable logical error. |

### Diagrams

Bundle C. q > 2: yes. Sits on _diagrams.

| entry | size | what it does |
|---|---|---|
| `stim-command.diagram.--remove_noise` | small | Draw without noise (cirq export always drops noise and cannot keep it). |
| `stim-diagram.interactive-html` | large | Draw: interactive Crumble editor as HTML; qudit circuits and Weyl operators as labels. |
| `stim-diagram.interactive` | large | Draw: interactive Crumble editor of the circuit; qudit circuits and Weyl operators as labels. |
| `stim-diagram.matchgraph-3d-html` | large | Draw: 3D matching graph viewer page; qudit circuits and Weyl operators as labels. |
| `stim-diagram.matchgraph-3d` | large | Draw: 3D model (glTF) of the matching graph; qudit circuits and Weyl operators as labels. |
| `stim-diagram.timeline-3d-html` | large | Draw: 3D timeline viewer page; qudit circuits and Weyl operators as labels. |
| `stim-diagram.timeline-3d` | large | Draw: 3D model (glTF) of the circuit over time; qudit circuits and Weyl operators as labels. |
| `stim-diagram.timeslice-svg-html` | small | Draw: the time slice SVG wrapped in HTML; qudit circuits and Weyl operators as labels. |
| `stim-diagram.timeslice-svg` | medium | Draw: SVG of the gates of each tick laid out by qubit coordinates; qudit circuits and Weyl operators as labels. |

### Conversion of feedback circuits

Bundle D. q > 2: yes. Sits on _m2d, _feedback_rewrite.

| entry | size | what it does |
|---|---|---|
| `stim-command.m2d.--ran_without_feedback` | small | Part of the missing m2d command (--ran_without_feedback). |

### Shot file options

Bundle D. q > 2: yes. Sits on _shots, _m2d, the model sampler.

| entry | size | what it does |
|---|---|---|
| `stim-command.convert.--circuit` | small | Part of the missing convert command (--circuit). |
| `stim-command.convert.--obs_out_format` | small | Part of the missing convert command (--obs_out_format). |
| `stim-command.convert.--obs_out` | small | Part of the missing convert command (--obs_out). |
| `stim-command.convert.--types` | small | Part of the missing convert command (--types). |
| `stim-command.sample_dem.--err_out_format` | small | File output/input of sample_dem (--err_out_format); sdim returns arrays and has no file writer for DEM samples. |
| `stim-command.sample_dem.--obs_out_format` | small | File output/input of sample_dem (--obs_out_format); sdim returns arrays and has no file writer for DEM samples. |
| `stim-command.sample_dem.--out_format` | small | File output/input of sample_dem (--out_format); sdim returns arrays and has no file writer for DEM samples. |
| `stim-command.sample_dem.--out` | small | File output/input of sample_dem (--out); sdim returns arrays and has no file writer for DEM samples. |
| `stim-command.sample_dem.--replay_err_in_format` | small | File output/input of sample_dem (--replay_err_in_format); sdim returns arrays and has no file writer for DEM samples. |
| `stim.CompiledDemSampler.sample_write` | small | Samples straight to det/obs/error files (01, b8, r8, dets) and replays errors from a file. For qudits the formats need values mod q (csv or uint8/16/32 rows); numpy.save covers part of it by hand. |
| `stim.CompiledMeasurementsToDetectionEventsConverter.__repr__` | small | repr of the converter object. |
| `stim.CompiledMeasurementsToDetectionEventsConverter.convert_file` | small | The same conversion from file to file, with sweep bits and observable files. |

### Sweep bits

Bundle D. q > 2: yes, a sweep value is a digit mod q. Sits on the sweep switch of gatedata, _m2d.

| entry | size | what it does |
|---|---|---|
| `stim-command.m2d.--sweep_format` | small | Part of the missing m2d command (--sweep_format). |
| `stim-command.m2d.--sweep` | small | Part of the missing m2d command (--sweep). |
| `stim-syntax.sweep-target` | medium | Per-shot classical controls sweep[k]; from_stim refuses them. |
| `stim.Circuit.num_sweep_bits` | medium | sdim has no sweep bits (per-shot classical controls), so no count. |
| `stim.GateTarget.is_sweep_bit_target` | small | sdim has no target objects: code that walks a circuit must tell target kinds apart from the gate name and params. |
| `stim.target_sweep_bit` | medium | A per-shot classical control bit sweep[k] (for q: a residue per shot). |

### Tags

Bundle D. q > 2: yes. Sits on operation parameters, stim_io.

| entry | size | what it does |
|---|---|---|
| `stim-syntax.tag` | small | Tags in square brackets on instructions; from_stim refuses a tagged line. |
| `stim.CircuitInstruction.tag` | small | A free-text tag on an instruction, kept by text input and output. |
| `stim.DemInstruction.tag` | small | A user string on each instruction; source is a comment that names the noise gate. |

### REPEAT block objects and folded models

Bundle E. q > 2: yes. Sits on circuit._OperationStore (repeat-blocks-in-circuits, which was not on the list of heads).

| entry | size | what it does |
|---|---|---|
| `stim-command.analyze_errors.--fold_loops` | large | Write repeat blocks in the model for circuits with REPEAT. |
| `stim.CircuitRepeatBlock.__eq__` | small | Compare two loops by count and body. sdim unrolls REPEAT and has no loop object. |
| `stim.CircuitRepeatBlock.__init__` | small | Build a loop from a count and a body. sdim unrolls REPEAT and has no loop object. |
| `stim.CircuitRepeatBlock.__repr__` | small | Printable form of a loop. sdim unrolls REPEAT and has no loop object. |
| `stim.CircuitRepeatBlock.body_copy` | small | The loop body as a circuit. sdim unrolls REPEAT and has no loop object. |
| `stim.CircuitRepeatBlock.name` | small | 'REPEAT', to walk a circuit uniformly. sdim unrolls REPEAT and has no loop object. |
| `stim.CircuitRepeatBlock.num_measurements` | small | Records added by the whole loop. sdim unrolls REPEAT and has no loop object. |
| `stim.CircuitRepeatBlock.repeat_count` | small | The number of iterations. sdim unrolls REPEAT and has no loop object. |
| `stim.CircuitRepeatBlock.tag` | small | A tag on a loop. sdim unrolls REPEAT and has no loop object. |
| `stim.CircuitRepeatBlock` | large | A REPEAT block kept as one object in the circuit, so long memory experiments stay small. sdim unrolls REPEAT and has no loop object. |
| `stim.DemRepeatBlock.__eq__` | small | Equality of repeat blocks; sdim models are flat lists (read_xdem unrolls repeat blocks). Same for qudits. |
| `stim.DemRepeatBlock.__init__` | small | Builds a repeat block; sdim models are flat lists (read_xdem unrolls repeat blocks). Same for qudits. |
| `stim.DemRepeatBlock.__repr__` | small | repr of a repeat block; sdim models are flat lists (read_xdem unrolls repeat blocks). Same for qudits. |
| `stim.DemRepeatBlock.body_copy` | small | The block's body as a model; sdim models are flat lists (read_xdem unrolls repeat blocks). Same for qudits. |
| `stim.DemRepeatBlock.repeat_count` | small | The number of repetitions; sdim models are flat lists (read_xdem unrolls repeat blocks). Same for qudits. |
| `stim.DemRepeatBlock.type` | small | The kind 'repeat'; sdim models are flat lists (read_xdem unrolls repeat blocks). Same for qudits. |
| `stim.DemRepeatBlock` | medium | A repeated block inside a model, so that r rounds cost one block of memory; sdim models are flat lists (read_xdem unrolls repeat blocks). Same for qudits. |

### State budget and attempt details

Bundle F. q > 2: yes. Sits on port.py, magic.py.

| entry | size | what it does |
|---|---|---|
| `xtim.Result.group_plan_content` | large | No plan bytes; a group is described by group_law(g) and group_totals(g). |
| `xtim.Segment.born_dec` | large | No table of the Born-measured DECISION operators. |
| `xtim.attempts.segment_seed` | small | sdim's stream is derived inside its sampler; no function gives the seed of a stream segment. |
| `xtim.live_state_bytes` | medium | sdim has no process-wide count of state memory (it stores no branch amplitudes). |
| `xtim.state_budget_bytes` | medium | sdim has no process-wide memory budget (only line budgets of DEM export). |

### Qiskit conversion

Bundle G. q > 2: no, Qiskit is qubits only. Sits on cirq_interop.

| entry | size | what it does |
|---|---|---|
| ultsim `.from_qiskit(p)` | medium | sdim converts to Cirq only. |
| ultsim `.to_qiskit_label` | medium | sdim converts to Cirq only. |
| ultsim `.to_qiskit` | medium | sdim converts to Cirq only. |
| ultsim `.to_qiskit` | medium | sdim converts to Cirq only. |
| ultsim `Circuit.from_qiskit` | medium | sdim converts to Cirq only. |

### GPU sampling (not planned)

Bundle none. q > 2: yes. Sits on nothing.

| entry | size | what it does |
|---|---|---|
| `xtim.XdemSampler.device` | large | sdim has no GPU sampling: no device= argument and no .device (xtim samples and scores on CUDA or Metal). |
| `xtim.XtimGpuError` | small | sdim has no GPU sampler, so nothing raises a GPU error. It comes with GPU sampling. |
| `xtim.gpu.available` | large | sdim has no GPU sampling, so nothing says whether a GPU is usable. |
| `xtim.gpu.supports` | large | sdim has no GPU sampling, so nothing says whether a GPU can serve a model. |

### Stim's own object shapes (we would mark them not wanted)

Bundle none. q > 2: no meaning of its own. Sits on _gate_facts.

| entry | size | what it does |
|---|---|---|
| `stim-command.sample.--skip_reference_sample` | small | Skip the noiseless reference shot and report flips relative to it (cheap for large circuits); sample_measurements always runs it. |
| `stim.CompiledDetectorSampler.__repr__` | small | repr of the sampler object; sdim has no detector sampler object for a circuit. |
| `stim.CompiledMeasurementSampler.__repr__` | small | repr of the sampler object; sdim has no measurement sampler object. |
| `stim.DemInstruction.type` | small | The instruction kind; sdim has only errors, so there is nothing to tell apart. |
| `stim.DemTarget.__init__` | small | Parses 'D3', 'L0' or '^' into a target; sdim has only ints, whose meaning depends on num_detectors. |
| `stim.DemTarget.__repr__` | small | repr of a typed target; an int does not say detector or observable. |
| `stim.GateData.num_parens_arguments_range` | small | How many numeric arguments the gate takes. |
| `stim.GateData.takes_measurement_record_targets` | small | Flag: accepts rec[-k] targets. |
| `stim.GateData.takes_pauli_targets` | small | Flag: takes Pauli-product targets. |
| `stim.GateTarget.is_combiner` | small | sdim has no target objects: code that walks a circuit must tell target kinds apart from the gate name and params. |
| `stim.GateTarget.is_inverted_result_target` | small | sdim has no target objects: code that walks a circuit must tell target kinds apart from the gate name and params. |
| `stim.GateTarget.is_measurement_record_target` | small | sdim has no target objects: code that walks a circuit must tell target kinds apart from the gate name and params. |
| `stim.GateTarget.is_qubit_target` | small | sdim has no target objects: code that walks a circuit must tell target kinds apart from the gate name and params. |
| `stim.GateTarget.is_x_target` | small | sdim has no target objects: code that walks a circuit must tell target kinds apart from the gate name and params. |
| `stim.GateTarget.is_y_target` | small | sdim has no target objects: code that walks a circuit must tell target kinds apart from the gate name and params. |
| `stim.GateTarget.is_z_target` | small | sdim has no target objects: code that walks a circuit must tell target kinds apart from the gate name and params. |
| `stim.GateTarget.pauli_type` | small | sdim has no target objects: code that walks a circuit must tell target kinds apart from the gate name and params. |

## Differs: what a user who comes from that tool sees

| tool | wrong result, no error | raises | other name or form |
|---|---|---|---|
| stim | 28 | 22 | 208 |
| xtim | 26 | 53 | 48 |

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

`stim-command.analyze_errors`, `stim-command.analyze_errors.--approximate_disjoint_errors`, `stim-command.detect.--append_observables`, `stim-gate.CY`, `stim-gate.DEPOLARIZE1`, `stim-gate.DEPOLARIZE2`, `stim-gate.SPP`, `stim-gate.SPP_DAG`, `stim-gate.XCZ`, `stim-gate.YCZ`, `stim.Circuit.__getitem__`, `stim.Circuit.__init__`, `stim.CircuitInstruction.__init__`, `stim.DetectorErrorModel.__add__`, `stim.DetectorErrorModel.__getitem__`, `stim.DetectorErrorModel.__iadd__`, `stim.DetectorErrorModel.__imul__`, `stim.DetectorErrorModel.__mul__`, `stim.DetectorErrorModel.__rmul__`, `stim.GateData.__init__`, `stim.PauliString.__neg__`, `stim.main`, `xtim-format.circuit-text(extended Stim)`, `xtim-gate.DECISION`, `xtim-gate.ELSE_CORRELATED_ERROR`, `xtim-gate.IF`, `xtim-gate.INPUT_BITS`, `xtim-gate.INPUT_QUBITS`, `xtim-gate.XCZ`, `xtim-gate.YCZ`, `xtim.Circuit.__init__`, `xtim.Circuit.__len__`, `xtim.Circuit.append`, `xtim.Circuit.extract_frame`, `xtim.Circuit.get_detector_coordinates`, `xtim.Circuit.num_expectations`, `xtim.Circuit.num_qubits`, `xtim.Circuit.text`, `xtim.Circuit.to_file`, `xtim.Consume.residual_law`, `xtim.ENGINE_VERSION`, `xtim.RecordFidelity.__init__`, `xtim.Result.group_plan`, `xtim.TwirlClass`, `xtim.TwirlDetectorSampler.engine_report`, `xtim.TwirlDetectorSampler.record_report`, `xtim.XtimDemError`, `xtim.XtimError`, `xtim.XtimFidelityRefusal`, `xtim.XtimParseError`, `xtim.XtimRejectError`, `xtim.XtimStimMissingError`, `xtim.XtimTwirlRefusal`, `xtim.XtimWarning`, `xtim.XtimXdemError`, `xtim.attempts.AttemptProgram.__copy__`, `xtim.attempts.AttemptProgram.__deepcopy__`, `xtim.attempts.AttemptProgram.classify`, `xtim.attempts.AttemptProgram.sampler`, `xtim.attempts.XtimAttemptRefusal`, `xtim.compile_segment`, `xtim.scale_noise`, `xtim.score_plain`, `xtim.twirl.PartitionedTwirlSampler`, `xtim.twirl.PartitionedTwirlSampler.num_decisions`, `xtim.twirl.PartitionedTwirlSampler.num_detectors`, `xtim.twirl.PartitionedTwirlSampler.sample`, `xtim.xdem.XdemCorrection.axes`, `xtim.xdem.XdemCorrection.c`, `xtim.xdem.XdemCorrection.frame`, `xtim.xdem.XdemCorrection.late_tau`, `xtim.xdem.XdemCorrection.pivots`, `xtim.xdem.XdemCorrection.y`, `xtim.xdem.XdemStatus.cspace`, `xtim.xdem.XdemStatus.cspaces`.

### Other name or form

`stim-command.diagram`, `stim-command.diagram.--in`, `stim-command.diagram.--out`, `stim-command.diagram.--type`, `stim-command.explain_errors`, `stim-command.explain_errors.--in`, `stim-command.explain_errors.--out`, `stim-command.gen`, `stim-command.gen.--code`, `stim-command.gen.--distance`, `stim-command.gen.--out`, `stim-command.gen.--rounds`, `stim-command.gen.--task`, `stim-command.help`, `stim-command.repl`, `stim-command.sample`, `stim-command.sample.--in`, `stim-command.sample.--seed`, `stim-command.sample.--shots`, `stim-command.sample_dem`, `stim-command.sample_dem.--err_out`, `stim-command.sample_dem.--in`, `stim-command.sample_dem.--obs_out`, `stim-command.sample_dem.--replay_err_in`, `stim-command.sample_dem.--seed`, `stim-command.sample_dem.--shots`, `stim-dem-instruction.detector`, `stim-dem-instruction.logical_observable`, `stim-dem-instruction.repeat`, `stim-dem-instruction.separator`, `stim-dem-instruction.shift_detectors`, `stim-diagram.timeline-text`, `stim-format.01`, `stim-format.b8`, `stim-format.detector-error-model-text(.dem)`, `stim-format.r8`, `stim-gate.REPEAT`, `stim-generated.surface_code:rotated_memory_z`, `stim-syntax.repeat-block`, `stim.Circuit.__repr__`, `stim.Circuit.append`, `stim.Circuit.append_from_stim_program_text`, `stim.Circuit.clear`, `stim.Circuit.compile_detector_sampler`, `stim.Circuit.compile_sampler`, `stim.Circuit.count_determined_measurements`, `stim.Circuit.decomposed`, `stim.Circuit.detector_error_model`, `stim.Circuit.diagram`, `stim.Circuit.explain_detector_error_model_errors`, `stim.Circuit.flattened_operations`, `stim.Circuit.generated`, `stim.Circuit.get_detector_coordinates`, `stim.Circuit.get_final_qubit_coordinates`, `stim.Circuit.insert`, `stim.Circuit.num_detectors`, `stim.Circuit.num_measurements`, `stim.Circuit.num_observables`, `stim.Circuit.num_qubits`, `stim.Circuit.num_ticks`, `stim.Circuit.pop`, `stim.Circuit.reference_sample`, `stim.Circuit.to_file`, `stim.Circuit.to_qasm`, `stim.CircuitErrorLocation`, `stim.CircuitErrorLocation.__init__`, `stim.CircuitErrorLocation.flipped_pauli_product`, `stim.CircuitErrorLocation.instruction_targets`, `stim.CircuitInstruction`, `stim.CircuitInstruction.__repr__`, `stim.CircuitInstruction.gate_args_copy`, `stim.CircuitInstruction.target_groups`, `stim.CircuitInstruction.targets_copy`, `stim.CompiledDetectorSampler`, `stim.CompiledDetectorSampler.__init__`, `stim.CompiledDetectorSampler.sample`, `stim.CompiledDetectorSampler.sample_bit_packed`, `stim.CompiledMeasurementSampler`, `stim.CompiledMeasurementSampler.__init__`, `stim.DemInstruction`, `stim.DemInstruction.__init__`, `stim.DemInstruction.__str__`, `stim.DemInstruction.args_copy`, `stim.DemInstruction.targets_copy`, `stim.DemTarget`, `stim.DemTarget.__str__`, `stim.DemTarget.is_logical_observable_id`, `stim.DemTarget.is_relative_detector_id`, `stim.DemTarget.logical_observable_id`, `stim.DemTarget.relative_detector_id`, `stim.DemTarget.val`, `stim.DetectorErrorModel.append`, `stim.DetectorErrorModel.clear`, `stim.DetectorErrorModel.copy`, `stim.DetectorErrorModel.flattened`, `stim.DetectorErrorModel.from_file`, `stim.DetectorErrorModel.get_detector_coordinates`, `stim.DetectorErrorModel.num_errors`, `stim.DetectorErrorModel.to_file`, `stim.DetectorErrorModel.without_tags`, `stim.ExplainedError`, `stim.ExplainedError.__init__`, `stim.ExplainedError.circuit_error_locations`, `stim.ExplainedError.dem_error_terms`, `stim.FlipSimulator`, `stim.FlipSimulator.__init__`, `stim.FlipSimulator.batch_size`, `stim.FlipSimulator.do`, `stim.FlipSimulator.get_detector_flips`, `stim.FlipSimulator.get_measurement_flips`, `stim.FlipSimulator.get_observable_flips`, `stim.FlipSimulator.num_detectors`, `stim.FlipSimulator.num_measurements`, `stim.FlipSimulator.num_observables`, `stim.FlipSimulator.num_qubits`, `stim.GateData`, `stim.GateData.__str__`, `stim.GateData.aliases`, `stim.GateData.is_single_qubit_gate`, `stim.GateData.is_two_qubit_gate`, `stim.GateData.unitary_matrix`, `stim.GateTarget`, `stim.GateTarget.__eq__`, `stim.GateTarget.__init__`, `stim.GateTarget.__repr__`, `stim.GateTarget.qubit_value`, `stim.GateTarget.value`, `stim.PauliString.__init__`, `stim.PauliString.__repr__`, `stim.PauliString.copy`, `stim.PauliString.from_numpy`, `stim.PauliString.pauli_indices`, `stim.PauliString.sign`, `stim.PauliString.to_numpy`, `stim.PauliString.weight`, `stim.Tableau`, `stim.Tableau.__repr__`, `stim.Tableau.__str__`, `stim.Tableau.append`, `stim.Tableau.from_circuit`, `stim.Tableau.from_conjugated_generators`, `stim.Tableau.from_named_gate`, `stim.Tableau.from_numpy`, `stim.Tableau.random`, `stim.Tableau.to_numpy`, `stim.Tableau.to_stabilizers`, `stim.Tableau.to_state_vector`, `stim.Tableau.to_unitary_matrix`, `stim.Tableau.x_output`, `stim.Tableau.x_output_pauli`, `stim.Tableau.x_sign`, `stim.Tableau.y_output`, `stim.Tableau.y_output_pauli`, `stim.Tableau.y_sign`, `stim.Tableau.z_output`, `stim.Tableau.z_output_pauli`, `stim.Tableau.z_sign`, `stim.TableauSimulator.__init__`, `stim.TableauSimulator.c_xyz`, `stim.TableauSimulator.c_zyx`, `stim.TableauSimulator.canonical_stabilizers`, `stim.TableauSimulator.copy`, `stim.TableauSimulator.current_measurement_record`, `stim.TableauSimulator.cy`, `stim.TableauSimulator.do`, `stim.TableauSimulator.do_circuit`, `stim.TableauSimulator.do_pauli_string`, `stim.TableauSimulator.h_xy`, `stim.TableauSimulator.h_yz`, `stim.TableauSimulator.iswap`, `stim.TableauSimulator.iswap_dag`, `stim.TableauSimulator.measure_many`, `stim.TableauSimulator.measure_observable`, `stim.TableauSimulator.peek_bloch`, `stim.TableauSimulator.peek_observable_expectation`, `stim.TableauSimulator.peek_x`, `stim.TableauSimulator.peek_y`, `stim.TableauSimulator.peek_z`, `stim.TableauSimulator.reset`, `stim.TableauSimulator.reset_x`, `stim.TableauSimulator.reset_y`, `stim.TableauSimulator.reset_z`, `stim.TableauSimulator.set_num_qubits`, `stim.TableauSimulator.sqrt_x`, `stim.TableauSimulator.sqrt_x_dag`, `stim.TableauSimulator.sqrt_y`, `stim.TableauSimulator.sqrt_y_dag`, `stim.TableauSimulator.state_vector`, `stim.TableauSimulator.xcx`, `stim.TableauSimulator.xcy`, `stim.TableauSimulator.xcz`, `stim.TableauSimulator.y`, `stim.TableauSimulator.y_error`, `stim.TableauSimulator.ycx`, `stim.TableauSimulator.ycy`, `stim.TableauSimulator.ycz`, `stim.TableauSimulator.zcy`, `stim.gate_data`, `stim.target_combined_paulis`, `stim.target_combiner`, `stim.target_inv`, `stim.target_logical_observable_id`, `stim.target_pauli`, `stim.target_rec`, `stim.target_relative_detector_id`, `stim.target_x`, `stim.target_y`, `stim.target_z`, `xtim-gate.PAULI_EXPECTATION`, `xtim-gate.REPEAT`, `xtim.Circuit`, `xtim.Circuit.__repr__`, `xtim.Circuit.postselected_logical_error_rate`, `xtim.Consume.__repr__`, `xtim.DemWithReject`, `xtim.DemWithReject.__repr__`, `xtim.DemWithReject.postselect_faults`, `xtim.DemWithReject.reject_detectors`, `xtim.OutputState.__repr__`, `xtim.PostselectedLER`, `xtim.PostselectedLER.__repr__`, `xtim.PostselectedLER.warnings`, `xtim.RecordFidelity`, `xtim.RecordFidelity.content_structures`, `xtim.RecordFidelity.stats`, `xtim.Result`, `xtim.Result.__repr__`, `xtim.Segment`, `xtim.Segment.__repr__`, `xtim.TwirlDetectorSampler.__repr__`, `xtim.XdemSampler.__init__`, `xtim.XdemSampler.__repr__`, `xtim.XdemSampler.correction`, `xtim.XtimCapacityError`, `xtim.attempts.AttemptProgram`, `xtim.attempts.AttemptProgram.__repr__`, `xtim.attempts.AttemptProgram.text_sha256`, `xtim.attempts.sample_until_accept`, `xtim.bare_state_of`, `xtim.compile_twirl_sampler`, `xtim.compile_twirl_sampler_from_ideal_state`, `xtim.example_path`, `xtim.input_state_of`, `xtim.list_examples`, `xtim.load_example`, `xtim.output_is_deterministic`, `xtim.postselected_logical_error_rate`, `xtim.twirl.TwirlBatch`, `xtim.twirl.TwirlBatch.__repr__`, `xtim.xdem.InfidelityResult`, `xtim.xdem.InfidelityResult.__repr__`, `xtim.xdem.XdemCorrection`, `xtim.xdem.XdemCorrection.__repr__`, `xtim.xdem.XdemCorrection.applied`, `xtim.xdem.XdemLaw.__repr__`, `xtim.xdem.XdemStatus.__repr__`.

The reason for each of these is in [`feature-comparison.tsv`](feature-comparison.tsv).
