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
| `kind` | int32 | 1 if it has qudits, 2 if it has targets, 4 for an odd row, 16 for terms whose lookbacks come out as absolute record numbers, 32 where each operation gets a params dict of its own | 8 if its rounds share their instructions, else 0 |
| `body` | int32 | 0 | the number of rows in its body, nested loops included |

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
record of 0 or more is an absolute number. A negative one counts back from the row, and only a row in a
loop has one. The head of such a call has one fixed value per parameter name, with None in the place of
the value that the terms give. That value is the text of the sum for the name `expr`, such as
`rec[3] + 2*rec[7]`, or `0` for an empty sum. For any other name it is the number of the one record. The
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
`folded_store()` for a store that has them, and the rows appended since. All other code gets the
written-out rows and never sees a loop. `runs_gate()` looks for gate ids without writing anything out,
which is all that `Program(circuit)` does.

Writing a loop out gives each round its own block of terms, with the absolute number of every record.
The gates M and M_X leave one record per qudit, and no other gate leaves one. RESET leaves none, also
when it is called MR. A lookback past the first record is a ValueError.

The Stim reader makes a loop for each `REPEAT` block.

Four readers in C++ take the rows with their loops:

- `store_length` counts the operations as they would be written out. `len()` of a store uses it.
- `store_sums_in_range` checks the records of the detectors. It reads each row once, since a later round has
  at least the records of the first one before it.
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
`c.copy()` and small products of circuits of a few operations are made as lists all the same, since that takes less
time (`_SMALL_CALLS` in `sdim/circuit.py`). `a + b` does so only without the extension. Without the extension `a += b` joins arrays only where one of the two holds a loop.

- `share()` puts the calls that the store has so far in a `_Shared`, which the store and every circuit
  joined from it point to. Its calls never change, and its instructions are made from a copy of them. The C++ `circuit_again` gives it the arrays alone, and
  `_Shared.store` makes a store of them when it is first asked for.
- `c.copy()` and most sums copy the arrays of the first circuit whole (`start_with`), since most programs read or
  change the new circuit next. Three joins copy no calls until something reads the new circuit:
  - a sum whose first circuit is itself a sum that nobody has changed (`grown` still is the length of its
    `rows`). This keeps a loop of `c = c + p` linear.
  - `c * n` for a circuit of more than 4,096 rows, or of several nodes and more than 512 rows.
  - a copy of a circuit that nothing has read yet.
- Such a store has only `later`, what it is made of: a frozen copy of the first circuit (or its nodes, if they are
  few), how often it runs, and a list of the pieces behind it, which the sums that go on from it share. The other
  slots are not set. `__getattr__`, and `check_store` in C++, call `_fill` when something asks for one of them. It
  joins the pieces to a copy of the frozen arrays with `store_join_items`, in a new store that nobody else has,
  and then takes all its arrays in one assignment. Nothing changes a frozen copy. Signal handlers run between
  two bytecodes, so a circuit can be read in the middle of its own first read. The assignment is on one line,
  behind a check that `later` is still the same. CPython runs no handler between the two. `_unfold` puts its
  arrays in place in the same way. `tests/signals_in_joins.py` tries this with real signals for as long as asked.
- A program that reads the circuit after every `c = c + p` copies the calls one to two times per sum.
- As the list of pieces is shared, a circuit that is kept and that nothing reads also keeps the pieces that
  longer sums made from it have added. Reading it once lets go of them.
- Code that reads `circuit.__dict__["operations"]` need not know of `later`. A C++ function that takes a store has to
  call `check_store(store)` before `StoreView::read`, which refuses a store whose slots are not set with a TypeError.
  `periods_maybe` in `periods.cpp` and `read_store` in `frame_forward.cpp` need that line,
  `check_store(store);`, as their first when they are merged with this.
- A join that runs out of memory leaves the calls as they were. What can fail comes first, and `store_cut`
  takes out what was appended without a use of the allocator. With three or more failures in a row a
  join can be complete, or without the extension partly done, and still raise `MemoryError`. The lock of a circuit
  can then also stay held, and other threads that use the circuit wait.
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
- The numbers in a text do not move when another circuit is put in front, as they never have. So in a
  loop with `kind` bit 8 a lookback counts from the first record of the round, and the nearest such
  loop around a row is the one that counts. A joined store wraps the rows of a text with loops in one with
  1 repetition where records can come before them.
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
