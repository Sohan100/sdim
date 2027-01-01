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

Where the body of a loop names fewer qudits than the circuit has, a comparison reads only the maps of those. The rounds don't
change the others. If one of the others names a detector, which the walk looks up once for each loop, two states are equal only if
no detector lies between them. Where all gates of a circuit name far fewer qudits than it has, nothing goes over the rest.

The walk and `unroll()` run without the GIL. The walk and the writing out of its gates ask for pending signals every few
milliseconds, so Ctrl+C stops them. Merging them into lines afterwards, in `model_columns_of_rows` as for `from_circuit`, does not
ask, and a signal that comes then is heard when the model is made.

`FoldedErrorModel` keeps the walk in that form, and `unroll()` writes it out. What it keeps are noise gates with their responses,
not lines: a line can merge gates of different rounds, and one that names only observables merges all of them. `unroll()` raises a
ValueError for more than 2^25 detectors and observables or 2^27 operations.

## Lines written out when they are read

`DetectorErrorModel.from_circuit` runs this walk itself (`_repeated_model` in `sdim/dem.py`) for a circuit that still has its
loops, and for a text that nobody has read into instructions. The dimension has to be prime. If the walk found a block, the
model holds the walk instead of its lines. `FoldedLines` in `sdim/_model_store.py` has the walk, and a `ModelStore` made by
`ModelStore.folded` has no arrays until one of them is read. The first read calls `columns`, which gives the lines in the order
of the circuit. Without a block the lines are written out in the call.

- The walk makes all checks, so an error comes in the call. The call also refuses what `columns` would refuse later, more than
  2^27 operations or 2^25 detectors and observables, and leaves such a circuit to the way without folding.
- The walk holds its own circuit object, and a change of the circuit makes a new object. Later edits of the circuit or its
  params therefore don't reach the model. Labels are copied in the call.
- The arrays go into the store only when all of them are there. A read that Ctrl+C or missing memory stops leaves the walk in
  place for the next read. Threads that read at the same time get the same arrays.
- A second call on the same circuit keeps the walk for the calls after it. The first call keeps nothing. A later call takes the
  kept walk only if the store of the circuit has not changed, and if every table still has the same keys and values. It checks
  that before it reads anything else (`_kept_model`).

Circuits with labels or with noise tables of class keys take this way too from 6,144 calls on, loops written out. Below that
the modules that read these params take longer to load than the walk saves. The object that a circuit keeps for its samplers
has no labels, so a call for a circuit with labels makes one of its own, up to the call that keeps the walk.

These go the way without folding:

- a short circuit without a loop of 8 rounds or more, as no loop of it can fold
- a built circuit whose loops save fewer than 128 calls, since the walk and the later writing have a fixed cost
- a built circuit whose loops save fewer than 8 calls for each entry of its params, such as one with a label or a rate of its own
  for each gate in front of a loop. The walk reads each entry in Python, and that would take longer than the loops save.
- a table of Pauli keys or a `prob_dist`, as a `ModelStore` can't hold its mechanism
- a label that is not a `str`
- a detector text that is no plain sum of records, such as `rec[-1]*2`, or has a factor of 0 mod q, since its loops are walked
  round by round
- a circuit whose instructions somebody has read, since the caller can change their params in place
- everything under "Left to `from_circuit`" below

## Lines of a folded model

`native/src/error_lines.hpp` makes `line_sections()`: lines before, a block of lines with a count and a shift, lines between,
the next block, and lines behind. Each is an ordinary `DetectorErrorModel` with the detector numbers of the whole model, and
together they are the lines of `unroll()` in another order.

It writes out w + 1 passes of each block, w being its `spans` entry (all passes where there are no more), and merges them
into lines as always. Each line with a detector goes where its lowest detector lies: in front of the first w passes, into the
block for the pass after them, and behind for the rest, moved by the passes that were not written. A rank-1 line that every
pass of a block adds to, which has only observables or a block without detectors, gets its probability for the real number of
passes. A mechanism of rank 2 or more that every pass repeats goes into the block. Top-level loops are blocks. A loop inside a
loop is written out within its pass. None comes back where w + 1 passes of the blocks are too large to write.

`with_passes(block, k)` is the written-out walk with another number of passes of one block, lines in the order of
`from_circuit`.

## Why the passes of a block give the same lines

A folded model stands on one claim: every pass of a block gives the lines of the pass that was walked, its detectors moved.
This section argues it. A pass here is one pass of a block, `since` rounds of the loop, where `since` is what the cycle
search found.

### 1. What the walk holds when it enters a pass

The walk goes backwards, so it enters a pass at its end in the circuit, holding what the rows behind have left:

1. For each qudit, the set for an X and the set for a Z. A set is a list of targets, each with a coefficient mod q. A target
   is a detector or an observable.
2. The records that wait: those that a detector or observable behind names and that the walk hasn't reached. For each, how
   many records back from here it lies, and the targets and coefficients that name it.
3. Counters: the next detector number, the number of records in front, the number of operations in front.

Call (1) and (2) the state. The sets of the noise gates behind are output. No row reads them.

### 2. When two states are equal

Let `front` be the last detector number given out. Two states are equal when, for every qudit, both sets have the same size,
the same detector targets counted from `front`, the same observable targets as they are, and the same coefficients, and the
waiting records lie the same numbers of records back and have the same targets (detectors counted from `front`) and
coefficients. The entries of a record are compared sorted and not summed, so two states that mean the same can read as
different. Then the rounds are walked, which is slow and not wrong.

There is no gauge choice to compare. The walk makes none. What is random without noise has to reach no detector: a
measurement in Z needs an empty X set, one in X an empty Z set, a reset an empty Z set, and at the start of the circuit
every Z set is empty. Each of these reads the state alone, so it comes out the same for equal states.

The counters are not compared. A row reads the detector counter only to number its detector, which gives the shift. It reads
the record counter to turn a lookback into a place, which counted from here is the same, and to refuse a record before the
circuit, which the walk checks again for every waiting record after a skip. The operation counter goes only into the
sources of the lines.

Rounds with an observable, or with a detector whose text the object holds no records for, are never compared: an observable
is a new target each round, and such a text depends on how many records lie in front.

### 3. Why the next pass gives the same lines

What the walk does in the rows of a pass is a function of the state. Its output is the next state, and for each noise gate
the sets right after it. Adding s to every detector number in the input, the counter included, adds s to every detector
number in the output and changes nothing else: the sums of sets go by the order of targets, and a shift keeps the order of
detectors among themselves and below the observables. So when the state after a pass equals the state before it, up to the
shift, the next pass in front gives the same gates with the same responses, moved by one shift, and again an equal state. By
induction this holds for every further pass of the same rows.

A pass with blocks inside is such a function too, since an inner fold gives what walking its rounds would give. Whether an
inner loop is folded can differ from pass to pass, as the search gives up by cost, but the result can't. One point needs
care. The walk's numbers leave out the rounds that an inner block skipped, so a detector counted from `front` in these
numbers could differ from the same count in the circuit. It doesn't, because every detector in a state after an inner skip
moves with the inner passes: one that stayed behind would have changed its distance to `front` from round to round, and the
inner states would not have been equal.

The circuit with K passes of the block has the same rows behind the block and in front of it, so its walk enters the block
with the same state and leaves it with the same state up to the shift, for every K >= 1. `with_passes(block, K)` writes out K
copies of the walked pass between the same rows. It is therefore the model of the circuit with K passes, merged by the same
code as for `from_circuit`, and at K = count it is the model of the circuit itself.

### 4. Lines across the border of a pass

A line is what `model_columns_of_rows` merges: all rank-1 gate copies with the same targets and coefficients up to a factor,
anywhere in the circuit, in the order of the circuit. A mechanism of rank 2 or more belongs to one gate copy.

Let s > 0 be the detectors of a pass and `farthest` one more than the largest distance from `front` of a detector in the
state. `spans[block]`, written w, is `farthest / s` rounded up. A noise gate of pass p (counted in the order of the circuit)
reaches detectors of passes p to p + w only, a gate in front of the block reaches no further than pass w - 1, and no gate
reaches a detector that lies in front of it.

Take K >= max(w, 1) and a line with a detector (w is 0 where nothing carries into the next pass). All its gate copies have
the same detectors, so each lies in front of the lowest one and at most w passes before it.

- Lowest detector in front of the block, or in a pass below w: its gates are in front of the block and in passes below w.
  They are the same for every such K.
- Lowest detector in a pass p >= w: its gates are in passes p - w to p. All of these exist and are alike, so it is the line of
  pass w moved by p - w shifts, bit for bit.
- Lowest detector behind the block: its gates are behind, or in the last w passes. None is in front of the block, as K >= w.
  One more pass moves the line by one shift and changes nothing else.

So for every K >= max(w, 1) the model of K + 1 passes is that of K with one more pass of lines, those behind moved along.
Below w the model is still the model of the circuit with K passes (part 3), but a gate in front of the block and a gate
behind it can reach the same detectors and share a line, and the law need not hold. A caller that compares the models of K
and K + 1 and goes on from there has to take K >= max(w, 1).

A decoder needs more passes than that, as it also reads the order of the lines and splits a line on many detectors into
edges that lie next to it. An edge whose lowest detector is in pass i has its probability from lines of passes i - 2w to
i + w. These are alike from pass w on, so the edges of passes 3w to K - 1 - w are alike, and two such passes show the period.
The decoder made from a circuit takes K = max(12, 4w + 4) (`short_passes` in `shepherd/src/shepherd/decoders/_from_circuit.py`).
It still compares K with K + 1 passes bit for bit, and a difference sends it to the written-out model.

Two kinds of lines don't follow the law at any K:

- A line with only observables takes a gate from every pass, so its probability changes with K. A decoder can't correct such
  an error, but it counts towards the logical error rate, so it has to be taken from the model with the real count.
- A block with s = 0 has no detector of its own. Its gates reach the same targets from every pass, so every one of their
  lines changes with K. There is nothing to repeat.

`line_sections()` is this law read off the circuit with K = w + 1 passes. A line with a detector is in front of the block if
its lowest detector is, or lies in a pass below w. The lines with their lowest detector in pass w are the block, K' - w times
in a circuit with K' passes, each time one shift further. The rest lies behind, moved by K' - w - 1 shifts. No pass is
compared with another, so nothing is guessed. With several blocks the law holds for one block whatever the number of passes of
the others, as long as each has one. The two kinds of lines above don't follow it, and are handled as "Lines of a folded model" says.

### 5. Where the states don't become equal

The rounds are then walked one by one and no block is made, so the model is written out. That is the case for rounds with an
observable or a text without records, for loops of fewer than 8 rounds, for a state that keeps a detector behind the loop (a
record that is never reset carries it), and when the search costs far more than the walk. A circuit too large to write out is
refused at 2^26 set entries or 2^24 steps, and `FoldedErrorModel.from_circuit` gives None. A caller of the folded decoders has
to take the flat path when there is no block, when s is 0, or when the count is not above w.

## Left to `from_circuit`

A dimension that isn't prime, T gates, FEEDBACK, heralds, detectors that are not sums of
records counted from their place, and every error.

Lines that share a Stim observable index are one observable, and the circuit object does not hold the index yet.
`FoldedErrorModel.from_circuit` refuses such a circuit. `from_core` can't tell, so its caller has to.

For a gate with `pauli_probs` or `prob_dist` the tables are read by `sdim.dem._noise_rows` in one call, and `sdim.dem` makes the
mechanisms from the arrays of the walk.
