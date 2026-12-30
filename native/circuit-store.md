# How a circuit keeps its operations

A new `sdim.Circuit` keeps what `add_gate` and `add_gates` append in a few flat arrays, with one row per
call. It makes the list of `CircuitInstruction` objects when `Circuit.operations` is first read, and that
list then replaces the arrays. The arrays belong to `sdim.circuit._OperationStore`. C++ reads and fills
them through `native/src/circuit_store.hpp`. They are private and may change between releases.

## The arrays

`rows` is a `bytearray` of 32-byte rows in the byte order of the machine.

| field | type | in the row of a call | in the row of a loop |
| --- | --- | --- | --- |
| `gate` | int32 | the gate id, or -2 where only the odd tuple has it | -1 |
| `head` | int32 | index into `heads` | 0 |
| `end` | int64 | end of the call's entries in `qudits` and `targets` | the end of the row before |
| `param` | int64 | slot in `params`, -1 for a call without parameters, or `-2 - t` for block `t` of `terms` | the number of repetitions |
| `kind` | int32 | 1 if it has qudits, 2 if it has targets, 4 for an odd row, 16 for terms that are lookbacks, 32 where each operation gets a params dict of its own, 64 where it gets copies of the lists and numpy arrays in it too | 8 if its rounds share their instructions, else 0 |
| `body` | int32 | 0, or 1 + the Stim index of an observable that `from_stim` read | the number of rows in its body, nested loops included |

The index in `body` goes with the row through every copy and join. An index that occurs more than once in a
circuit, a loop included, is one observable. `sdim/_observable_sums.py` finds that out and adds the lines up
for whatever reads the circuit. Instructions carry the index as the private attribute `_stim_index`.

The entries of a row start at the `end` of the row before it.

`qudits` and `targets` are `bytearray`s of int64 with one entry per operation in each. An entry is 0
where the gate has no qudit or no target. `item_size` is the number of bytes per entry. It is 8 today,
and C++ reads the entries only through `Operands::at`, so a smaller size can come later.

`heads` is a list of what calls of one kind share: the gate table, the gate id, the gate table's name of
the gate, the gate name of the call, a tuple of the parameter names, and a tuple of fixed
values, which is empty except for calls with terms.

`params` is a list of parameter values. A slot holds the value itself for a call with one parameter, or
a tuple of the values in the order of the names. Calls with the same values can share a slot. Once code
has asked for the `params` dict of a call, the call has a slot of its own that holds the dict, and the
dict is what counts from then on. A dict whose names are not interned strings is kept from the start.
The compile passes read one empty dict, `sdim.circuit._EMPTY`, for all calls without parameters.

`terms` and `term_ends` are `bytearray`s of int64 that hold sums of measurement records as numbers.
`terms` is a list of pairs, a record and its coefficient, and block `t` ends at pair `term_ends[t]`. In a
block the records increase and the coefficients are in [1, q), so a sum that cancels has no pair. A
record is negative and counts back from the row. The head of such a call has one fixed value per parameter name, with None in the place of
the value that the terms give. That value is the text of the sum for the name `expr`, such as
`rec[-7] + 2*rec[-3]`, or `0` for an empty sum. For any other name it is the number of the one record. The
text is made when code asks for the call's params. Calls made with `add_gate` keep the text they were
given.

`odd` maps the number of a row to the tuple of its call, `(qudits, targets, gate id, kind, params,
gate data, upper-case name, name)`. A call is odd when the arrays cannot hold it, such as one with an
index outside int64, or when its tuple has been read through `blocks` and its lists may have changed.
The tuple is what counts then, and the row's entries in `qudits` and `targets` are not used.

Without the extension, `add_gate` puts the tuple of each call in the list `pending`. The first read of
the arrays packs them all at once, because a row at a time costs more in Python than the tuple did. Those
calls keep the params dict they came with, in a slot each. Code that reads the arrays asks `_packed()`
for the number of rows, which packs what is pending and writes the loops out.

## Loops

A loop is a row followed by its body. There is no row at the end of a loop: the next row after the loop
in row `i` is `i + 1 + body`. The `end` fields count the entries that are stored, not the ones that run.
Loops nest, and a loop can have an empty body or 0 repetitions.

`StoreWriter::open_loop` and `close_loop` make them, and `_open_loop` and `_close_loop` in Python.
`count()` and `_packed()` write the loops out in place. Each
round then has rows and params dicts of its own. Writing out refuses more than 2^31 - 1 rows with an
OverflowError and leaves the store as it was. `folded` tells whether there is a loop to write out.

The arrays with the loops stay in `short` when they are written out. Code that reads loops asks
`folded_store()` for a store that has them, and the rows appended since. What it returns is the state of
that moment, which later changes do not reach. `written_store()` returns the same with the loops written out. The store itself is still in that state while its `version` and
the length of its `rows` are the same. All other code gets the
written-out rows and never sees a loop. `runs_gate()` looks for gate ids without writing anything out,
which is all that `Program(circuit)` does.

All rounds of a loop written out share the block of terms of a row, since its lookbacks count from where the
round stands. The gates M and M_X leave one record per qudit, and no other gate leaves one. RESET leaves none,
also when it is called MR. A lookback past the first record is a ValueError.

The Stim reader makes a loop for each `REPEAT` block.

Four readers in C++ take the rows with their loops:

- `store_length` counts the operations as they would be written out. `len()` of a store uses it.
- `store_sums_in_range` checks the records of the detectors. It reads each row once, since a later round has
  at least the records of the first one before it. In rounds that share their instructions a lookback may not
  leave the round.
- `store_sums` (without loops) and `loop_reference_prep` give the detectors as offsets, records and
  coefficients. No text is made of a row that holds its terms as numbers. A text that was given is
  parsed once per row.
- `loop_reference_prep` also makes the frame plan and the noise rows of the first sampling call. It runs the
  passes of `frame_reference_prep` on the rows, each once, and copies the result out per round.

`block_arrays(False)` gives the arrays with None for the params of the detectors held as numbers. A pass that
reads the params of the other rows alone asks for it.

The frame samplers' cache keeps the rows of a store with loops and a list of its params dicts
(`_LoopSnapshot` in `sdim/program.py`). A later call compares these, and no loop is written out. When other
code writes the loops out, the next call makes the cache again.

## Circuits that share their instructions

`c * n`, `a + b`, `a += b`, `c *= n` and `c.copy()` hold the instruction objects of the circuits they are
made of. While no list has been made, they join the arrays and not the lists.
Without the extension, circuits of a few operations are joined as lists all the same, since that takes less time
(`_SMALL_CALLS` in `sdim/circuit.py`), and `a += b` joins arrays only where one of the two holds a loop. A loop
that is joined to a list is written out.

- `share()` puts the calls that the store has so far in a `_Shared`, which the store and every circuit
  joined from it point to. Its calls never change. The C++ `circuit_again` gives it the arrays alone, and
  `_Shared.store` makes a store of them when it is first asked for.
- `a + b` and `c.copy()` copy the arrays of the first circuit whole (`circuit_again` for one without loops, else
  `start_with`), so they take time in proportion to
  its calls. Only `a += b` takes time in proportion to `b`.
- A join that runs out of memory leaves the calls as they were. What can fail comes first, and `store_cut`
  takes out what was appended without a use of the allocator.
- A join looks up each head of the new calls in a hash table that the store keeps (`_head_table`, and in
  Python `_known_heads`), so it takes as long with many heads as with few. Two heads are one only if they
  hold the same gate table object, since an instruction shows the gate table of the circuit it was added to.
  `store_heads_compared` counts the comparisons, for the tests.
- A slice of some rows has the heads of those rows only.
- `nodes` lists what the first `covered` rows of a store are made of. A node is a `_Shared`, or a pair
  of nodes and a number of repetitions.
- `c * n` is one loop with `kind` bit 8, whose rounds share their instruction objects. `a += b` for a `b`
  that `a` already ends with makes such a loop, or raises its number of repetitions.
- When a list is first read, each `_Shared` in it makes its instructions, once, and the list is put
  together from them. Every circuit has a list of its own, so a deletion stays in that circuit.
- Code can change an instruction it has been given. From then on `exposed()` is true for every store
  that shares it, and those circuits are read through `Circuit.operations`.
  `operations_of`, `sdim._backend.compile_operations` and `sdim.program._open_store` check it. Code that
  takes the store from a circuit itself has to check it too.
- A lookback counts back from its row wherever that stands, so it means the same record of its own circuit when
  another one is put in front. It may not reach further back than the start of the text it is from. So in a
  loop with `kind` bit 8 the check counts from the first record of the round, and the nearest such loop
  around a row is the one that counts. A joined store wraps the rows of a text with loops in one with 1
  repetition where records can come before them.
- The ancilla that `from_stim` measures through stays the same in all rounds of `c * n`. `sdim._ancilla.repeat`
  counts its uses from the rows and keeps the loop.
- Rows of one shared call can have one slot of `params` in common, also where it holds a dict.

## Rules for code that appends or reads

- Append through `StoreWriter`. Ask `ready()` first. When it is false, another thread's `Program` reads
  the store, or the list has been made, and the tuple goes to the store's Python method `append`.
- The entries are written first and the row last, so a failed append leaves no call behind.
- A pointer into a buffer holds until Python code runs or something is appended.
- A buffer that something views cannot grow. The append then puts a copy in its place, and the view keeps
  the old one. Views start at a multiple of 8 bytes. Nothing removes bytes from the front of a buffer.
- A circuit holds at most 2^31 - 1 rows.
- `StoreWriter::rows` appends many rows of one operand each that share a head and a slot, which the Stim
  reader does for a line that names many qubits.
- `StoreWriter::terms_row` appends a DETECTOR or LOGICAL_OBSERVABLE from numbers, in any order and with
  repeats. `StoreWriter::record_row` appends a FEEDBACK or DECISION. Both take lookbacks, inside and
  outside loops. `_append_terms` is both of them in Python. `_append_sums` appends many detectors from arrays
  of lookbacks, ends and coefficients.
- Do not open a loop in a store that has `nodes`.
- A row of `add_gate` or `add_gates` on several qudits gives all its instructions one params dict. A row of
  the Stim reader holds a whole source line, which the Python reader reads as one call per operation, so it
  has `kind` bit 32. Each of its instructions then gets a params dict of its own when the instructions are
  made, with its own copy of a Pauli table. The compile passes only read the values and use one dict per row.
  A row with a Pauli table has the bit even with one operation, because rows can share a slot's table.

The bits of `kind` are 1 (qudits), 2 (targets), 4 (odd row), 8 (rounds that share their instructions), 16 (terms
that are lookbacks), 32 (a params dict for each operation) and 64 (only with 32, copies of the lists in that dict,
set by `scale_noise` for a `prob_dist`). The `.chp` reader gives several gates one list, so its rows lack bit 64.
A new bit needs a new form number in pickles once a release writes form 1.

## Text and files

- `to_stim` and `write_circuit` read the rows with their loops. C++ makes the lines of a loop's body once and copies
  them for each round, and changes only what depends on the round, such as a record counted from the start. The
  file is written in pieces, after everything that can fail.
- `read_circuit` finds repeats in the text of a large file, from 2^20 bytes or 2^16 lines on, and stores a
  part that repeats as a loop with its count.

## In a pickle

A circuit with loops, or with many calls, whose list has not been made is pickled as its arrays if all its rounds
together have at least 65,536 operations. `copy.deepcopy` takes the same way. All other circuits are pickled with
their list, in the bytes they always had, and so is a circuit with an odd call.

`_OperationStore.listed` gives the list for code that only reads it, with the same objects in it more than once as in
`Circuit.operations`. It is made anew and not kept, so a circuit keeps its loops when it is pickled, copied, or given to
`without_noise` or `scale_noise`.

`pickle` stores a call of `sdim.circuit._circuit_saved_by_sdim_2_1`. sdim 2.0.2 and older do not have it, so they stop
with an AttributeError that shows the name. The state is the circuit's `__dict__` with this tuple as `operations`,
made and read by `sdim/_circuit_pickle.py`.

| place | content |
| --- | --- |
| 0 | the number of the form, 1 |
| 1 | `rows`, little-endian |
| 2, 3 | `qudits` and `targets` |
| 4 | `heads` |
| 5 | the slots of `params` that a row names |
| 6, 7 | `terms` and `term_ends`, the blocks that a row names |
| 8 | `nodes`, four numbers each |

Places 2, 3, 6, 7 and 8 are pairs, the bytes per number and the little-endian numbers, with the fewest bytes
that hold all of them. A node is `0, number of the _Shared, first row, rows` or `1, repetitions, row of the loop,
children`, and its children follow it. So the circuit that is loaded shares instructions where the first one did.

The loader does not trust the file. Before it makes a store it checks the sizes, that `end` grows and stops at the
last operand, that heads, slots and terms exist and fit each other, that a gate id is the one in its gate table, that a
loop ends inside the loop around it, that no lookback goes past the first record, and that nodes lie on
equal rows. It refuses unknown bits of `kind`, other form numbers and more than 256 loops inside each other. The error is a ValueError.

## Comparing and changing without a list

`==` compares two stores by the numbers of their operations (`sdim/_circuit_equal.py`). Where both sides are in a loop
with bodies of m and n operations, the first m + n - gcd(m, n) of them tell the rest. So circuits
whose loops are cut in different ways are compared without writing the rounds out. A circuit read from text with the
rounds written out has no loops, and the comparison reads all its operations.

`without_noise` and `scale_noise` change the rows (`sdim/_circuit_noise.py`). Each different gate and parameter goes
through `add_gate` once. Gates that would then share a list, such as a `prob_dist` in a loop, get kind bit 64, and
each has its own copy in the list of operations. A circuit with loops and fewer than 300 gates, the rounds not counted,
gets each of these gates by `add_gate`, once for all rounds, which is faster there. This border and the one for pickles
are `_FEW_CALLS` and `_FEW_PICKLED` in `sdim/circuit.py`.

`copy.copy` makes the list before copying the circuit. Both circuits then read and edit the same list,
including when one of them replaces or deletes an instruction. This writes out any remaining loops.
Internal readers that replace the instructions use `_copy_with_operations`, so a temporary circuit can
have its own instructions while the original keeps its loops.

## Times

First call in a new process, on a rotated surface code with distance 71 and 71 rounds at q = 2, on one core of a 2.3 GHz
Xeon. The peak memory is what the call adds. Stim 1.16 is there for comparison.

| call | sdim before | sdim | Stim |
| --- | --- | --- | --- |
| text with the rounds written out | 34.7 s, 2.1 GB | 30 to 34 ms, 108 MB | 306 ms |
| text with `REPEAT` | | 11 ms, 10.5 MB | 10.4 ms |
| pickle and unpickle | 14.7 s, 4.8 GB | 18 to 20 ms, 13 MB | 17 ms, 4 MB |
| `write_circuit` | 10 s, 1.3 GB | 109 ms, 8 MB | |
| `read_circuit` | 11 s, 5.3 GB | 120 ms, 143 MB | |

`to_stim` writes the rounds out, so its time is the one to compare with 306 ms. A pickle holds the loops, as Stim's does.
With the rounds written out in the circuit itself, 5.7 million rows, a pickle takes about 2 s in each direction.
