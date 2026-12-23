# Where a Stim or xtim user gets a wrong result by design

These are differences that raise no error and that are not plain bugs. Each row has a run behind it in [`feature-comparison.md`](feature-comparison.md). The last column says whether the documentation warns a user, as opposed to only stating the behaviour. Nothing here is decided. The recommendation is a proposal.

q is the qudit dimension.

## The larger ones

| trap | a Stim user expects | sdim does | a change would break | recommendation | warned |
|---|---|---|---|---|---|
| `det, obs = dem.sample(n)`, then `x[~det[:, 0]]` | bool arrays | returns int64 values mod q. `~det` gives -1 and -2, and the index picks the last rows, not a mask | code that does arithmetic on the arrays, and a dtype that would depend on q | Keep int64. Add a bool dtype at q = 2 and say in the docs to use `!= 0` as a mask. | no, the dtype is stated |
| `if sim.measure(0):` | a bool, false for outcome 0 | returns a `MeasurementResult`, which is true for every outcome. The value is `.measurement_value` | code that uses the object's truth to mean "there is a result" | Make `bool(result)` raise a `TypeError` that names `.measurement_value`. A loud failure is safer than picking a meaning for q > 2. | no |
| `infidelity(shots, decoder)` with an xtim decoder | the decoder gets bool rows | passes int64, so a decoder that masks with them is scored wrong (0.25 where xtim gives 0.0) | a decoder written against sdim that relies on int64 | Pass bool at q = 2. This is the one row where an xtim decoder runs unchanged and scores wrong. | no |
| the probability printed in a DEM | `error(0.125)` is the chance of a flip | `ERROR(0.25)` is the chance of adding a uniform multiple, zero included | the DEM file format and every saved file | Keep. It is the convention that works at every q. | yes, in `dem.md` |
| `sample_measurements` columns after `R` | one column for each measurement | one column for each `M`, `M_X` and reset, so later columns shift. `rec[...]` in a detector doesn't count resets | code that indexes the columns of this array | Keep. Add an option that returns measurement columns only. | stated in `dem.md` |
| `add_gate('R', ...)` | R is a reset | `R` is another name for `H` | circuits that use `R` for the Fourier gate | Warn on the name `R`, then remove it. `DFT` already names the gate. | no |
| `str(circuit)` | circuit text that reads back | a listing without noise probabilities or detector expressions, so different circuits print the same | code that compares printed output | Print the parameters. Point to `to_stim` and `write_circuit` for text that reads back. | no |

## From Stim text at q > 2

`from_stim(text, dimension=q)` reads a qubit circuit as qudit gates. The qubit idioms that rest on 2 being 0 stop holding.

| trap | a Stim user expects | sdim does | a change would break | recommendation | warned |
|---|---|---|---|---|---|
| `DETECTOR rec[-1] rec[-3]` | a comparison of two rounds | a sum, so a persistent error fires it in every later round | circuits read today, and detectors that are meant as sums | Say so in the documentation and send users to circuits written for q levels. | yes, in the docstring of `from_stim` |
| `CX rec[-1] q` as a correction | the qubit returns to 0 | applies X^{+k} and leaves 2k | the meaning of record control, shared with `sdim.magic` | Document. Use `R` or `MR` to reset. | no |
| `CX`, `CZ` or `H` twice | the identity | the gate squared, because it has order q (H has order 4) | nothing to change, this is the qudit gate | Document. | no |

The first row in numbers, on Stim's `repetition_code:memory` circuit at d = 3 with 5 rounds, every noise probability 0.001 and q = 3. "Sum" is `from_stim` as it is, and "difference" subtracts the earlier record.

| | sum | difference | q = 2 |
|---|---|---|---|
| detectors fired per error | 3.72 | 1.75 | 1.69 |
| largest number of detectors on one mechanism | 12 | 3 | 2 |
| detectors fired per shot | 0.203 | 0.096 | 0.087 |
| logical error rate, exact maximum likelihood | 9.50e-5 | 9.50e-5 | 1.08e-4 |
| logical error rate, `union_find`, 2,000,000 shots | 2.09e-4 | 1.42e-4 | 1.30e-4 |
| logical error rate, `pymatching`, 2,000,000 shots | 1.52e-3 | 2.26e-3 | 1.17e-4 |

No information is lost, since each set of detectors can be computed from the other. The cost is sparsity, which decoders depend on. At probability 0.01 the exact rate is 9.22e-3 for both, `union_find` gives 1.72e-2 and 1.18e-2, and `pymatching` gives 3.23e-2 and 3.22e-2. Both decoders are well above the exact rate at q = 3.

## Smaller ones

| trap | example | a user expects | sdim does | recommendation | warned |
|---|---|---|---|---|---|
| `compile_sampler(c).sample(n)` | `len(s.sample(10))` is 2 | the detector array | the pair (detectors, observables), so `len` is 2 | Keep and document. | stated |
| `output_state(...).pauli_stabilizers` | `X 0` then ask for Z: xtim -1, sdim 1 | signs +1 and -1 | exponents 0 and 1 | Keep, since signs do not exist at q > 2. Document. | no |
| `extract_frame` | `H`, `T`, `CX`, then `M` on the second qubit: xtim `[]`, sdim `[(1, 1)]` | record indices | pairs (record, coefficient) | Keep for the same reason. Document. | no |
| `python -m sdim detect` without `--seed` | two runs differ, xtim's are equal | the same output each time, as in xtim | random output, as in Stim | Keep. | no |
| `Consume(True, True)` | fields `detectors`, `observables` | (detectors, decisions) | (detectors, observables) | Accept these by keyword only. | no |
| `status.fired` | `[0.4]` where xtim lists `[0.2]` | xdem line numbers | numbers of sdim's own mechanisms | Document. | no |
| `counters()['shots']` | 1000 shots of `infidelity`: xtim 1000, sdim 0 | counts the shots of `infidelity` | stays 0 | Count them. | no |
| `group_id` | xtim 4 groups, sdim 2 | xtim's grouping | groups by detector and axis totals | Keep. | stated |
| `op.name` | `op.name == 'CX'` is False | `CX`, `R`, `MX` | `CNOT`, `RESET`, `M_X` | Keep and give a table of the names. | no |
| `PauliProduct` | `len(p)` is 3 for `X0*Z1` | a Pauli string | a named tuple, so `len` is 3, `+` joins fields and `==` depends on the order written | Replace with the Pauli string type when it exists. | no |
| `if circuit:` or `if not dem:` | `bool(Circuit(1, 2))` is True | false when empty | always true | Add `__len__`. | no |
| `dem_a == dem_b` | two gates in another order: False | equal error models compare equal | also compares source comments and the order of mechanisms | Compare mechanisms as a set. | no |
