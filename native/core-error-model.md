# The error model from the circuit object

`native/src/core_errors.cpp` makes the model of `DetectorErrorModel.from_circuit` from the circuit object (circuit-core.md), with
`sdim/_core_errors.py` as its private call. It never raises for a circuit. For anything it doesn't cover, errors included, it
gives None, and `sdim.dem` runs as before and words the error.

## What the walk keeps

It goes backwards over the rows once.

- For each qudit two sets of detectors and observables with their coefficients, one for an X and one for a Z at this place. A set
  never changes, so qudits and noise gates share sets, each with a factor. These are the sets of `sdim.dem._backward_kernel`.
- For each record that a detector names and the walk hasn't reached, the detectors that name it. A measurement turns them into a
  set.
- For each noise gate the sets right after it.
- How many records, detectors, observables and operations are left in front.

The noise gates and their responses then go to `model_columns_of_rows` of `dem_build.cpp`, which today's way uses too, so merging,
sources and order are the same code. Its arrays are the `ModelStore` that the sampler and `to_lines` read. No text is written and no
object is made for a line.

From `dem_walk.cpp` nothing is reused, since that file is the walk of the sampler. The set sums are those of `BackwardSweep` in
`dem_core.cpp`, written again here so that sets for records are made when the walk reaches them and dropped when nothing holds them.

## Loops

Not folded yet. The walk goes through every round.

A repeat will be found between rounds of a loop. The state is what is listed above without the noise gates. Two rounds repeat when
their states are equal after the targets are moved by the detectors of the rounds between them. A hash of the state picks the
candidates, and the states are compared in full. From then on the rounds give the same mechanisms with moved targets until the walk
is near the start of the loop, where a detector or a record of the rounds before changes the state.

What the folded form is returned as is still to be agreed, since another branch has a `FoldedErrorModel` of its own.

## Left to `from_circuit`

A dimension that isn't prime, T gates, FEEDBACK, heralds, detectors that are not sums of
records counted from their place, and every error.

For a gate with `pauli_probs` or `prob_dist` the tables are read by `sdim.dem._noise_rows` in one call, and `sdim.dem` makes the
mechanisms from the arrays of the walk.
