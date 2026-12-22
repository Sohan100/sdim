# The forward frame sampler

This page is for work on the native code of the forward frame sampler. The law and the random draws are in `docs/frame-events.md`, and that page decides when the two differ. `Program` uses the sampler with `SDIM_FRAME_EVENTS=1`.

| File | Contents |
|---|---|
| `sdim/_frame_draws.py` | the constants of the draws |
| `sdim/_frame_forward.py` | kinds of noise gates, blocks, the reader for circuits that are lists, `PendingFrame`, the threads |
| `native/src/frame_forward.cpp` | the class `FrameForward`: the reader of a store, the draws, the gates, the output |
| `sdim/_frame_forward_kernel.py` | the numba twin, one int64 for each value |
| `tests/_frame_reference.py` | the draws in plain Python, forwards and backwards |

## From a circuit to a plan

`FrameForward.read` goes through the rows of the store once. It keeps the gates in runs of one code with 8 bytes for each gate, the noise gates in one `Group` for each form and rate class, and the terms of the detectors. A row of noise gates is one run in its group, so a group has 8 bytes for each gate and 16 for each row.

`kind_of` is Python code. The reader calls it once for each new pair of a gate and its parameters, and compares floats by their bits after that. The rates are integers from `sdim/_poisson_rates.py`.

The reader returns false for what it does not know: odd rows, an index outside the qudits, a record that does not exist, or a detector that is not a sum of `rec[k]` with integer factors. `_read_operations` then reads the list of operations. If that finds something it cannot run, the call goes to the default sampler, which also raises the errors.

The text of a detector is compared with the one that came after the text before it the last time. Each round of a memory circuit has the texts of the round before, so few of them are parsed.

`Program` must not call `block_arrays` before the first shot. It makes a dict for each call of the circuit, which takes longer than the shot.

## A run

A run takes W words of 64 shots through the gates, with W = 1, 2, 4, 8 or 16 and at least one tile. It draws the events of its tiles, sorts them by their place, and runs the gates up to the next event. Fills are made 1,024 at a time. A few shots of a tile use the same run and drop the events of other shots.

`Bits`, `Trits` and `Residues` are the three ways to hold a row. At q > 3 a value has 1, 2 or 4 bytes, and a sum of two values must fit, so the limits are q = 128 and 32,768.

## The table

For many shots `make_table` goes backwards through the gates once and finds the columns that each X and Z of a noise gate reaches. `ForwardShots` asks for it from 512 shots on, or 128 at q > 2. Then `scatter` adds the events of the same draws to the rows, and no gate is run. Tests compare the rows of both ways with each other and with the plain Python reference, so the choice changes the time only.

`Sweep` keeps a set and a factor for each X and Z of a qudit. A set never changes once it is made. H, SWAP and MUL move or scale these pairs and copy no set. A CNOT makes a new set only if both of its inputs have one. So the table has about two places for each gate of a surface code circuit.

There is no table for the records of `sample_measurements`, since a fault reaches every later record of its check. There is none either if the fills reach more than one place for each 16 gates, which happens when many detectors are random without noise, or if there are more than $2^{22}$ places and 32 for each gate. The sweep stops as soon as it knows.

At q = 2 `scatter_bits` takes the events of uniform noise in steps without branches. The four bits of a two-qudit Pauli are random, so a branch on each would be wrong half of the time.

Every kernel is compiled for five ring types, five run widths and three instruction sets. `scatter` takes the width at run time, because the file took more than three minutes to compile otherwise.
