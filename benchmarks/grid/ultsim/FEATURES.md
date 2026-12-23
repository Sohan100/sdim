# Public functions of ultsim

From the README and docstrings of ultsim at `bd94cf3bca7cc99a901e1ce87ffa7eef307deae3` (MIT). Where a
function has no docstring the line says what its name and README use show. It is exact at q = 2 and has
no noise.

## Building circuits
- `Circuit(n)`: a Clifford circuit on n qubits.
- `Circuit.h`, `s`, `sdg`, `x`, `y`, `z`, `cx`, `cz`, `swap`: append one gate.
- `Circuit.append(name, *qubits)`: append a gate by name.
- `Circuit.measure(q)`: measure in the computational basis and return the outcome number.
- `Circuit.cpauli(Q, k)`: apply the Pauli string Q if outcome k is 1.
- `Circuit.reset(q)`: measure and apply X if the outcome is 1.
- `Circuit.extend(other)`: append another circuit's operations.
- `Circuit.copy()`, `inverse()`: a copy; the inverse of a unitary circuit.
- `Circuit.expand_to_generators()`: the same circuit over H, S and CX.
- `Circuit.layers()`, `depth()`: as-soon-as-possible layers and depth.
- `Circuit.num_gates`, `is_unitary()`: gate count; whether it has no measurements or corrections.
- `Circuit.operations`, `ops_array()`, `pauli_arrays()`, `to_instructions()`: the circuit as objects, arrays or a list.
- `Circuit.from_instructions(n, list)`: build from a list of (name, qubits).
- `Circuit.random(n, gates, ...)`: a random Clifford circuit, optionally with measurements and corrections.
- `Circuit.random_stream(n, gates, ...)`: the circuit that the on-the-fly Pauli run generates.
- `Circuit.from_stim`, `to_stim`: Stim circuits in and out, with M/R/MR in the X, Y and Z bases and feedback. Noise is refused.
- `Circuit.from_qiskit`, `to_qiskit`: Qiskit circuits in and out.

## Running
- `simulate(circuit, symbolic=True, seed=None)`: one run from |0...0>, with outcomes kept as symbols or drawn.
- `SimulationResult.sample(shots, seed)`: shots of all measurements from the symbolic record.
- `SimulationResult.evaluate(bits)`: all outcomes for given values of the random ones.
- `SimulationResult.detectors`: the parity checks that the run found.
- `SimulationResult.outcomes`, `values`, `num_measurements`, `num_random`, `record`, `symbolic`: the results of the run.
- `Outcome.expression()`, `detector()`, `parity_symbols`: one outcome as an expression over the random ones.

## Pauli strings
- `PauliString`, `pauli("-XIZ")`: a signed Pauli string.
- `PauliString.from_codes`, `identity`, `single`: constructors.
- `PauliString.weight()`, `support()`, `letters`, `sign`, `num_qubits`, `is_hermitian()`, `commutes_with()`, `copy()`, `to_label()`: properties.
- `PauliString.to_qiskit`, `from_qiskit`, `to_qiskit_label`: Qiskit forms.
- `pauli_product(D, E)`: the product and its phase. `commutation_index(D, E)`: whether they commute.
- `conjugate(Q, circuit, adjoint=False)`: U Q U† (or U† Q U).
- `conjugate_many(strings, circuit)`: the same for many strings in one pass.
- `conjugate_random(Q, gates, ...)`: run Q through random gates made on the fly, without building the circuit.
- `PauliRows(n, rows)`, `from_paulis`, `apply(circuit)`, `apply_gate`, `row`, `to_paulis`, `to_arrays`: many strings, bit-packed.

## States
- `stabilizer_generators(circuit)`: U Z_j U† for every j.
- `expectation(Q, circuit)`: <0|U† Q U|0>, which is 1, -1 or 0.
- `parent_hamiltonian(circuit)`: a gapped Hamiltonian whose ground state the circuit prepares.
- `StabilizerConfiguration(n)`: the full state of 2n rows. `run(circuit)`, `measure(q)`, `apply_pauli_correction(Q, k)`.
- `StabilizerConfiguration.stabilizers()`, `destabilizers()`, `stabilizer(i)`, `destabilizer(i)`, `row(r)`, `to_paulis()`, `to_arrays()`: rows.
- `StabilizerConfiguration.adjoint_row(q, pauli)`, `adjoint_symbols`: U† Z_q U or U† X_q U.
- `StabilizerConfiguration.expectation(Q, outcomes)`, `probability(q, value)`: with no change to the state.
- `StabilizerConfiguration.row_symbols`, `tau_mask`, `row_with_outcomes`, `outcomes`: how rows depend on outcomes.
- `StabilizerConfiguration.copy()`, `is_proper()`.

## Showing the rewriting
- `HeisenbergDiagram`, `rewrite()`, `normal_form()`, `draw()`: the diagram of U Q U† rewritten rule by rule, as text.
- `RewriteStep`, `RewriteResult.report()`: the applied rules.
- `TABLE1`, `RULES`, `GENERATOR_DECOMPOSITION`: the rule tables.

## Settings
- `set_threads(k)`, `get_threads()`: threads of the C kernels, also `ULTSIM_THREADS`.
- `BACKEND`, `set_backend("c" or "python")`, `build_kernels()`, `build_extension()`: the compiled kernels.
- `NonCliffordGateError`, `Operation`: the error for a non-Clifford gate and one stored operation.
