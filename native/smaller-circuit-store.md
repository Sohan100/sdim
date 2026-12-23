# A smaller circuit store

This is a proposal. Nothing of it is in the library. [circuit-store.md](circuit-store.md) describes the store of today, which
takes 32 bytes for a call and 16 for each of its operations, so 48 for a gate added alone.

**Recommendation.** Use an 8-byte row with int32 operands (layout D), but not before the readers have settled. It takes a
single gate from 48 to 12 or 16 bytes, and a Pauli string through 690,000 new gates from about 3 ms to 1.1 ms. It gains
almost nothing for `from_stim`, the frame plan or the error model. A small change to a reader comes first (last section).

## The layouts

| | row | operands |
| --- | --- | --- |
| A | 32 bytes, as today | two int64 per operation |
| B | 32 bytes, as today | two int32 per operation |
| C | 16 bytes: a code, `end` as uint32, `param` | int32, a target only where the gate has one |
| D | 8 bytes: 40 bits of `end`, 24 bits of code | as C, and the `param` of a row that has one is its first entry |
| E | as D, with neighbouring equal calls in one row | as D |
| F | none | 12 bytes per operation: code, qudit, target |

A code is the number of a (`head`, `kind`, has a `param`) triple in a table. The gate id comes from the same table.

## Measurements

The prototype is a C++ program outside the library that reads the arrays of real circuits. Times are in ms, one thread, the
best of 40 or 60 runs, as ranges over two or three starts. "New" means that the arrays were written just before, as in a new
circuit. "Memory" means that they were flushed from the caches.

The string case takes one Pauli string through 690,000 random `H`, `P` and `CNOT` on 30,000 qubits, one gate per call. All
layouts use one table step without a jump on the gate.

| | bytes per gate | new | in cache | memory |
| --- | --- | --- | --- | --- |
| A | 48 | 2.6 to 3.5 | 1.8 to 2.0 | 3.3 to 4.1 |
| A, reader with prefetch | 48 | 1.8 to 1.9 | 1.4 to 1.7 | 1.9 to 2.5 |
| B | 40 | 1.9 to 3.1 | 1.5 to 1.7 | 2.3 to 3.7 |
| C | 21.3 | 1.5 to 1.7 | 1.4 to 1.6 | 3.2 to 3.6 |
| D | 13.3 | 1.1 | 1.1 | 2.1 to 2.5 |
| F | 12 | 1.2 to 1.4 | 1.1 to 1.4 | 2.1 to 2.9 |

With a jump on the gate every layout takes 4 to 6.5 ms, because the jumps are mispredicted. So the size of the rows only
matters to a reader without such jumps. E takes 10.7 bytes here. I did not time it with the table step.

The surface code has d = 21, 21 rounds and 147,293 operations, with its loops written out. The kernel jumps on the gate once
per row. "Calls" is the circuit as `from_stim` makes it, with many qudits in a call. "Single" has one operation per call.

| | calls: bytes | new | memory | single: bytes | new | memory |
| --- | --- | --- | --- | --- | --- | --- |
| A | 22.1 | 0.13 to 0.14 | 0.30 to 0.31 | 48 | 0.29 to 0.30 | 0.73 to 0.78 |
| B | 14.1 | 0.10 to 0.11 | 0.26 to 0.27 | 40 | 0.33 to 0.37 | 0.91 to 0.97 |
| C | 8.7 | 0.10 to 0.11 | 0.17 to 0.19 | 21.7 | 0.32 to 0.39 | 0.40 to 0.72 |
| D | 7.5 | 0.10 | 0.22 to 0.26 | 15.9 | 0.24 to 0.30 | 0.56 to 0.60 |
| E | 7.5 | 0.10 | 0.25 | 13.4 | 0.21 to 0.23 | 0.46 to 0.51 |
| F | 12 | 0.13 to 0.15 | 0.19 to 0.22 | 12 | 0.13 to 0.14 | 0.20 |

## Which one keeps the rest cheap

- **B** changes least and gains least.
- **C** keeps `param` in the row, so joins and edits stay as they are. It is the choice if D turns out to be too much work.
- **D** keeps one row per call. `circuit.operations`, the shared rounds of loops and the numbering of rows (`odd`, `nodes`,
  `body`) keep their meaning. A join still copies the arrays, adds an offset to each `end` and maps the codes. Three things
  get harder:
  - Reading the `params` of a call without parameters gives its row a slot in place today. D has no room for it, so these
    slots need a dict from row to slot.
  - A join has to find the entries that are slots of `params` or blocks of `terms`. The code of the row tells which are.
  - A loop keeps its body and its int64 count in three entries, so `*=` also has to add 3 to each `end`.
- **E** cannot join every pair of equal calls. The operations of one call share a `params` dict, and those of two calls do
  not. It would need a mark at each boundary. I would leave it out.
- **F** is the fastest for single gates but has no calls. A `REPEAT` body of 2,692 rows becomes 16,421, and the sharing of
  `params` and the numbering of rows need a new design.

## The readers

- C++ files that read or write fields of a row: `circuit_store.cpp`, `circuit_loops.cpp`, `loop_prep.cpp`, `store_detectors.cpp`,
  `stim_read.cpp` and `chp_text.cpp` (about 280 lines, more than half in the first two). Other branches add
  `frame_forward.cpp`, `periods.cpp` and `pauli_store.cpp`.
- Python files: `circuit.py` (about 50 lines, the store without the extension included), `program.py` (the snapshot in the frame
  samplers' cache), `_folded_reference.py` and `_loop_text.py`. Tests that look at `rows` change too.
- Everything else reads `block_arrays()`, and that view can stay. Making its arrays from D took 5.5 to 6.5 ms for the string
  case in the prototype. `block_arrays()` takes 13 to 15 ms there and fills the same arrays, so I expect no loss.
- The C++ readers cannot keep `StoreRow` over the new arrays without a copy. A cursor that gives gate, kind, param and the
  operands of the next row would let them change one at a time, on today's layout first.

## Large numbers

- **Qudit indices.** Today an index up to $2^{63} - 1$ is in the arrays and a larger one makes the row odd. With int32 entries
  an index of $2^{31}$ or more makes the row odd. It still works, on the slower path. Simulating such a circuit already fails
  for lack of memory (16 GiB for one array), and Stim text stops at index 16,777,215.
- **Records.** They are int64 pairs in `terms`, apart from the operands, and stay so. Nothing changes above $2^{31}$.
- **Rows, slots and blocks.** A circuit holds at most $2^{31} - 1$ rows today, and slots and blocks are no more than that, so
  they fit in int32.
- **Entries and codes.** 40 bits hold $10^{12}$ entries. More than $2^{24}$ different codes would have to go to odd rows.

## What it gains

| | today | with D |
| --- | --- | --- |
| Pauli string, 690,000 new gates | 2.6 to 3.5 ms | 1.1 ms |
| memory of these gates | 33 MB | 9 MB |
| memory of d = 21 with its loop, any number of rounds | 0.35 MB | about 0.12 MB |
| `from_stim` of these 690,000 gates as text | 134 ms | at most 2 ms less |
| `from_stim` of d = 21 with its loop | 0.7 to 1.0 ms | no change to speak of |
| first detector sample, d = 21 | 13 ms, 17 ms without loops | at most 0.1 ms less |
| error model, d = 21 | 45 ms | at most 0.1 ms less |

The right column is an estimate from the prototype, not a measurement in the library.

## Order of work

1. Prefetch in the reader of the Pauli strings. In the prototype this brought A to 1.8 to 1.9 ms. No layout changes.
2. Done: `block_arrays()` no longer makes a Python list of all `ends`, does not set its new arrays to zero first and
   fills the list of params in one pass. It takes 13 to 15 ms for the string case, before 31 to 36. About half of the rest is
   the kernel handing out 27 MB of new memory. Views of `qudits` and `targets` in place of copies would save an
   estimated 3 ms, but then the readers and the store would share arrays that the store changes.
3. The cursor for the C++ readers, on today's layout, once the branches that add readers are merged.
4. Layout D behind the cursor, in C++ and in the store without the extension, with the tests of the store, joins and loops in
   both and the failing-allocation runs again.

Step 1 is small and needs no decision on the layout. Steps 3 and 4 touch the files named above and pay off for readers of
long flat circuits and for memory. If those don't matter for the next release, stop after step 1.
