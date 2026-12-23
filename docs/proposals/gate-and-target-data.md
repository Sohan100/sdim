# Gate and target data

A proposal. The code is in `sdim/_gate_facts.py` and is not public. q is the qudit dimension.

**What a user can't get today, and now can from the private module.**

| Stim | here | at q > 2 |
|---|---|---|
| `GateData.inverse`, `generalized_inverse` | `gate_facts(name, q).inverse` | `H_INV`, `P_INV`, `CNOT_INV` and so on. `CCZ` and `CH` have none. |
| `GateData.is_unitary`, `is_reset`, `is_noisy_gate`, `produces_measurements`, `is_symmetric_gate` | fields of the same meaning | `CS` is symmetric at q = 2 only. |
| `GateData.hadamard_conjugated` | `hadamard_conjugated` | `Z` becomes `X_INV`. A reversed `CNOT` is no sdim gate. |
| `GateData.tableau` | `x_images`, `z_images` | strings such as `w^2*X0*Z1^4`, as the Pauli type writes them. |
| not in Stim | `order` | H has order 4, P and CNOT order q. |
| `CircuitInstruction.num_measurements` | `num_measurements(op)` | 1 for `M` and `M_X`. `RESET` has a column in `sample_measurements` and no `rec`. |
| `Circuit.reference_detector_and_observable_signs` | `reference_values(circuit)` | values mod q in place of signs. |

**Stim's own shape, which we would not copy.** `GateTarget` and its flags, since sdim writes a qudit as an integer, a
record as `rec[-k]` and a Pauli product as text. `DemTarget`, `DemInstruction.type` and target separators, since an
sdim model is a list of mechanisms and not of instructions. `GateTargetWithCoords`, `DemTargetWithCoords` and
`CircuitTargetsInsideInstruction`, which only explain errors, so they belong with that feature if it wants them.
`takes_pauli_targets`, `takes_measurement_record_targets` and `num_parens_arguments_range` describe Stim's text.
The `repr` of a compiled sampler, and `sample --skip_reference_sample`, since `sample_detectors` already returns shifts
from the noiseless values.

**To decide.** The public names, for example `sdim.gate_facts`, and whether `Gate` objects of `sdim.gatedata` should
carry these fields instead.
