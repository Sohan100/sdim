# The forward frame sampler

This page is for work on the native code of the forward frame sampler. The law and the random draws are in `docs/design/frame-events.md`, and that page decides when the two differ. `Program` uses the sampler when `sdim._streams.EVENTS` is true.

| File | Contents |
|---|---|
| `sdim/_frame_draws.py` | the constants of the draws |
| `sdim/_frame_forward.py` | kinds of noise gates, blocks, the reader for circuits that are lists, `PendingFrame`, the threads |
| `native/src/frame_forward.cpp` | the class `FrameForward`: the reader of a store, the draws, the gates, the output |
| `native/src/frame_small.cpp` | the class `SmallCalls`: calls for a few shots from the store or the plan to the finished rows |
| `native/src/frame_counts.hpp` | the number of candidates of a block, with the sums of the last means kept |
| `sdim/_frame_forward_kernel.py` | the numba twin, for installs without the extension |
| `tests/_frame_reference.py` | the draws in plain Python, forwards and backwards |
| `benchmarks/bench_small_calls.py` | calls for a few shots on small codes against Stim, and the parts of a new circuit |

## From a circuit to a plan

`FrameForward.read` goes through the rows of the store once. It keeps the gates in runs of one code with 8 bytes for each gate, the noise gates in one `Group` for each form and rate class, and the terms of the detectors. A row of noise gates is one run in its group, so a group has 8 bytes for each gate and 16 for each row.

`FrameForward.read_plain` is for circuits whose noise is all uniform Paulis with rates below 1/2. It asks `_plain_rate` for the rate of each new channel and probability, and a thread keeps the last answers. `prepare` then makes the tiles, blocks and means in integers of 192 bits. For any other noise it stops, and `read` starts again on a new object. There `kind_of` is Python code, called once for each new pair of a gate and its parameters, and `ForwardPlan` makes the blocks. A test compares the blocks of both ways. The rates are integers from `sdim/_poisson_rates.py`.

The reader returns false for what it does not know: odd rows, an index outside the qudits, a record that does not exist, or a detector that is not a sum of `rec[k]` with integer factors. `_read_operations` then reads the list of operations. If that finds something it cannot run, the call goes to the default sampler, which also raises the errors.

The text of a detector is compared with the one that came after the text before it the last time. Each round of a memory circuit has the texts of the round before, so few of them are parsed. A thread keeps copies of the short texts and what they gave, up to 512 KiB, so a new circuit of the same kind compares its texts as well. They hold for one q.

`Program` must not call `block_arrays` before the first shot. It makes a dict for each call of the circuit, which takes longer than the shot.

A thread keeps the empty arrays of the last circuit it has let go of, up to 16 MiB, and the next reader fills them again. The first touch of new pages was a fourth of the time to the first shot at distance 21.

## A plan that is kept

A `Program` keeps its plan while nothing can have changed: the same open store with as many rows, and no dict of a noise table, which its owner can change. For a circuit that is a list, or has such a table, `_kept_plan` copies the instructions at the second call and compares them with the copy at every later one. The copy takes about as long as the plan, so the first call makes none.

## A run

A run takes W words of 64 shots through the gates, with W = 1, 2, 4, 8 or 16. It draws the events of its tiles, sorts them by their place, and runs the gates up to the next event. Fills are made 1,024 at a time. A call for a few shots of a tile runs only the words that hold them and drops the events of other shots. Up to 8 shots in one word also have only their own fills drawn at q > 2.

The arrays of a run stay with the thread, up to 4 MiB, since the pages of new ones cost a small circuit more than one shot.

## A call for a few shots

`Program.sample_detectors` hands calls of at most 512 shots to `few_detectors`, which skips the general sampler and gives the same rows. It makes one call into the extension. `SmallCalls.first` takes the lock of the store, reads it, prepares the plan, draws the seed, makes the two arrays and fills them. It returns the plan as well, which `Program` keeps. `SmallCalls.again` does the last three steps for a plan that is there. `first` returns 0 or 2 when `read_plain` stops, and `few_detectors` then goes the longer way. The extension holds the GIL while it reads and gives it back for the run.

Both draw the seed from the bit generator of NumPy through its capsule, with the value that `np.random.randint` would give. Arrays below 64 KiB come from `np.empty`, and larger ones from the output pool. Nothing else is allocated once the arrays of the thread have their size. `ForwardPlan.of_prepared` looks up the attributes of a plan when somebody asks for them.

A run for part of a tile picks the candidates in its shots with one mask for each group of 32 and goes through those in their order. It writes up to 8 shots at q = 2 bit by bit, since turning squares of 64 by 64 bits around takes longer. `KeptCounts` gives the count of `quick_count`, whose sums took a fourth of a shot at distance 3.

On a new circuit of distance 3 the times on a Xeon at 2.8 GHz are about 1.4 microseconds for `Program(circuit)`, 2.2 for the reader, 1.4 for the shot and 5 for the rest, with a new plan object, two arrays and the reference shot that waits.

`Bits`, `Trits` and `Residues` are the three ways to hold a row. At q > 3 a value has 1, 2 or 4 bytes, and a sum of two values must fit, so the limits are q = 128 and 32,768.

## The table

For many shots `make_table` goes backwards through the gates once and finds the columns that each X and Z of a noise gate reaches. `ForwardShots` asks for it from 256 shots on, or 64 at q > 2. Then `scatter` adds the events of the same draws to the rows, and no gate is run. Tests compare the rows of both ways with each other and with the plain Python reference, so the choice changes the time only.

`Sweep` keeps a set and a factor for each X and Z of a qudit. A set never changes once it is made. H, SWAP and MUL move or scale these pairs and copy no set. A CNOT makes a new set only if both of its inputs have one. So the table has about two places for each gate of a surface code circuit.

In a dense circuit a fault reaches about half of the detectors. At q = 2 a row of at most 4 words is always kept as bits. Wider rows start with places, and the sweep stops when the sets have more than 16 places on average, or more than a row has words. It then starts again with a row of bits for each set, if a row has at most 64 words. A CNOT then costs one XOR of two rows, and so does each X or Z of an event.

At q > 2 long sets become rows of residues (`LongRows`, see [event-sampler.md](event-sampler.md)). There `table_cost` estimates the time of the events with the table, and `run_cost` that of the gates. The table is used only if it is estimated to take less. The constants of both come from timings with AVX2. A wrong estimate costs time only, since the rows are the same.

If the output has rows of 1,024 bytes or more and few events reach each, `scatter_apart` makes a few rows at a time in 16 KB, and `scatter_out` adds the events straight into a cleared row of the output. This leaves out the tile of all rows, which is larger than the cache there.

At q = 2 the table can also give the places of a whole Pauli at once. For at least 512 detectors, or for rows of more than four words where the noise is frequent, `short_paulis` makes one word for each Pauli of a source: up to five places of 12 bits and their number. A group with more places gets words for each pair of an X and a Z in place of that, with two places of 15 bits for each. Together they take at most 2 MiB, and a group that has no room, or a longer set, keeps the ordinary sets. Making the words takes about as long as they save on 2 to 12 events per place of noise. So `set_combine` lets one call make them that draws at least 6,144 shots in whole tiles and 12 events for each place of noise. Shorter calls make them once they have drawn 64 events for each place together, when the cost is a few percent of the time they took. A table that is asked for again while the same thread still builds it, as by a signal handler, leaves that call to the gates.

First events at q = 2 have to skip a gate and shot that an earlier event took. A block with enough events marks them in a bitmap of at most 128 KiB, and any other block keeps the hash table. Neither choice changes a draw.

There is no table for the records of `sample_measurements`, since a fault reaches every later record of its check. There is none either if the fills reach more than one place for each 16 gates, which happens when many detectors are random without noise, or if the table has more than $2^{22}$ places or words and 32 for each gate. Then every shot runs through the gates.

At q = 2 `scatter_bits` takes the events of uniform noise in steps without branches. The four bits of a two-qudit Pauli are random, so a branch on each would be wrong half of the time.

Every kernel is compiled for five ring types, five run widths and three instruction sets. `scatter` takes the width at run time, because the file took more than three minutes to compile otherwise.

## The numba twin

`write_rows` draws the same events and takes the same choice between the gates and the table. At q = 2 a run has 64 shots to a word, and at other q one int64 for each value. There is no table of bits, so a dense circuit goes through the gates. `_read_operations` reads an open store from its arrays and leaves it open. It knows the text of a detector by how far each record looks back, so it parses each text once.

On one core of a Xeon at 2.1 GHz, without the extension, a call with the option takes the following part of the time of the default sampler. The circuits are surface codes, and "first" is a new circuit with one shot.

| Circuit | first | 1 shot | 64 shots | 1,024 shots | 65,536 shots |
|---|---|---|---|---|---|
| d = 5, q = 2 | 0.94 | 0.84 | 0.90 | 0.77 | 0.83 |
| d = 11, q = 2 | 0.80 | 0.82 | 0.79 | 0.83 | 0.95 |
| d = 21, q = 2 | 0.83 | 0.84 | 0.76 | 0.92 | 0.98 |
| d = 5, q = 3 | 1.09 | 1.30 | 0.69 | 0.45 | 0.16 |
| d = 5, q = 65537 | 1.01 | 1.45 | 0.83 | 0.31 | 0.21 |

## Why there is no cut in the middle

A cut would take each fault forwards to the middle and each detector backwards to it, and join the two there. It was considered for dense circuits and long memories, and it was left out without a prototype.

- In a long memory a fault reaches a few detectors that are near it. The table has two places for each gate, and a cut has nothing to save.
- In a dense circuit an event costs one or two XORs of a row from the table. With a cut it costs at least one such XOR for each row of the frame that the fault has at the middle, which is about n rows for n qudits.
- A run through the gates up to the middle and a product with a matrix there still needs all gates of its part, for every shot.

The table of bits took the place of the experiment. The circuits below are random Clifford circuits followed by their inverse, with depolarizing noise after each layer and one detector for each qudit. The times are in microseconds for a shot, from 8,192 shots on one core of a Xeon at 2.1 GHz.

| Qudits | Gates | Events in a shot | Through the gates | Table of places | Table of bits |
|---|---|---|---|---|---|
| 20 | 1,220 | 21.5 | 1.15 | 0.79 | not chosen |
| 100 | 7,600 | 13.3 | 0.72 | 1.28 | 0.20 |
| 100 | 60,100 | 107 | 5.96 | 16.6 | 1.84 |
| 400 | 60,400 | 107 | 5.86 | too large | 2.41 |
