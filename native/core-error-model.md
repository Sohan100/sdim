# The error model from the circuit object

`native/src/core_errors.cpp` with `error_walk.hpp` makes the model of `DetectorErrorModel.from_circuit` from the circuit object (circuit-core.md), with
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

The state of the walk is what is listed above without the noise gates. After each round of a loop of 8 rounds or more, it is
compared with the state at a mark, which moves at 1, 2, 4, 8, ... rounds (Brent's cycle search). Detector numbers are taken from
the place of the walk. When the two are equal, the rounds between them repeat: they are written down once as a block, with its
number of passes and the shift of its detectors, and the walk jumps over the rest and goes on with what is left. Loops inside the
body do the same for themselves. A body with an observable or with a detector of canceled records is walked round by round.

The walk's detector numbers leave the skipped rounds out, so they stay small in 32 bits however many rounds a loop has, and writing
a block out adds the rounds back as 64-bit offsets. A circuit too large to write out is refused once its sets have more than 2^26
entries or the walk more than 2^24 steps, which a loop that never repeats would reach.

Comparing states reads every map and every record back to the last one that waits, after every round. The walk counts that, and
when it is far more than the walk's own steps and set entries it stops looking and walks the rounds.

The walk and `unroll()` run without the GIL. The walk and the writing out of its gates ask for pending signals every few
milliseconds, so Ctrl+C stops them. Merging them into lines afterwards, in `model_columns_of_rows` as for `from_circuit`, does not
ask, and a signal that comes then is heard when the model is made.

`FoldedErrorModel` keeps the walk in that form, and `unroll()` writes it out. What it keeps are noise gates with their responses,
not lines: a line can merge gates of different rounds, and one that names only observables merges all of them. `unroll()` raises a
ValueError for more than 2^25 detectors and observables or 2^27 operations.

## Lines of a folded model

`native/src/error_lines.hpp` makes `line_sections()`: lines before, a block of lines with a count and a shift, lines between,
the next block, and lines behind. Each is an ordinary `DetectorErrorModel` with the detector numbers of the whole model, and
together they are the lines of `unroll()` in another order.

It writes out a few passes of each block (8, then twice as many while that is too few) and merges them into lines as always. A
line of one block whose gates and targets come back one pass later, over most of the written passes, belongs to the block, and
is kept once. Every other line stays in front of the block or behind it, moved by the passes that were not written. A rank-1 line
that every pass of a block adds to, which has only observables or a block without detectors, gets its probability for the real
number of passes. Top-level loops are blocks. A loop inside a loop is written out within its round. None comes back where the
passes can't be told apart or are too large to write.

`with_passes(block, k)` is the written-out walk with another number of passes of one block, lines in the order of
`from_circuit`.

## Left to `from_circuit`

A dimension that isn't prime, T gates, FEEDBACK, heralds, detectors that are not sums of
records counted from their place, and every error.

Lines that share a Stim observable index are one observable, and the circuit object does not hold the index yet.
`FoldedErrorModel.from_circuit` refuses such a circuit. `from_core` can't tell, so its caller has to.

For a gate with `pauli_probs` or `prob_dist` the tables are read by `sdim.dem._noise_rows` in one call, and `sdim.dem` makes the
mechanisms from the arrays of the walk.
