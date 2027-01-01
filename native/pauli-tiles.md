# Many Pauli strings through a circuit, and runs with symbols

This page says how the C++ kernels for these two jobs work, and which test checks each of them against
something independent. All of them give the same bits as the Python code, with every instruction set.
`SDIM_NATIVE_ISA` chooses one of those that the machine has. The functions named here are private.

## Reading the circuit

`pauli_store.cpp` reads the arrays of a circuit (see [circuit-store.md](circuit-store.md)) and writes one
word of 64 bits per gate. At q = 2 one-qubit gates get no word. They are collected in the class of their
qubit, one of 24, and the next two-qubit gate of that qubit takes the class into its word. A single string
goes through the circuit without words.

The reader asks for memory ahead, for the rows and for both arrays of operands.

## Strings in tiles

A tile is a block of strings that goes through the whole circuit before the next one. The strings of a
tile lie across the rows, so that one gate works on one or two rows of bits or digits.

| q | file | strings in a tile | a row holds |
| --- | --- | --- | --- |
| 2, 3 | `pauli_tiles.cpp` | 512 | one or two planes of bits |
| 5 to 32,749 | `pauli_digits.cpp` | 128 | uint8 below 2^7, else uint16 |
| above | `pauli_digits.cpp` | 64 | uint32 |

At q = 2 a tile turns its strings in squares of 512 by 512 bits. Up to 384 qubits a row has
at most six words and doesn't fill such a square. There each word of the rows goes in a square of 64
lines instead, which was faster at 100 and 300 qubits.

The last strings, if they are few, go in tiles of one cache line. The phase of the letters (the Weyl
operator) follows from the counts that the last pass of a tile has anyway, so the kernels write it next to
the phase of X^x Z^z.

Tiles don't share anything that they write. The result is therefore the same for any number of threads.

## Runs with symbols

`symbol_run.cpp` keeps a column of integers mod q for each generator. A column starts with only those cache
lines that have an entry. Codes stay in this form.

When half of the lines are filled, and from the start when a column fits one line, the columns become flat.
One line in 20 is enough once the outcomes since the last pass went into more than n columns. Flat columns
therefore take at most about 20 times the memory of the filled lines.
This is so for every q but 3. A random outcome is then noted, and 60 of them go into all columns that need
them in one pass. `symbol_panel.cpp` does it at q = 2 with ten tables of 64 sums. `symbol_digit_panel.cpp`
does it at q > 3. It adds products without reducing them for as long as the sums fit.

A random outcome changes every column with an entry in its pivot row. The pivot can be any entry of the
measured column, and the records don't depend on it. For a column with at most 8 entries the run takes the row
that the fewest columns have, by a count that it keeps from pivot to pivot and that gates do not update. With
the first entry instead, n parity checks in a chain change about n^2 / 2 columns.
It does so only if more than 32 columns have the row of the first entry. In a surface code none has so many,
and other pivots made d = 21 at q = 2 up to 40 % slower.

### One shot

`_symbol_run.one_shot` runs a circuit with a value for each symbol, so no record has terms. The values are
those that shot s of `SymbolRun.sample` gives to the symbols, through `SymbolDraws` in `symbol_shots.cpp`. Both
return the same bytes. The kernel reads the gates in place from the flat arrays of the circuit. A circuit with
MUL, FEEDBACK or an error goes through int64 arrays made in Python. A random outcome of a RESET without a record stays a symbol until a record shows it.

The fourth `one_shot` of a circuit also makes its forms and keeps them with the store of the circuit, unless they have
more than 65,536 terms and more than 4 for each gate. Later calls draw the symbols and add up the terms, with the same
records. A change of the circuit ends that, and a copy starts without forms. For the surface codes with d = 5 and 9 a
later call takes 1.7 and 3.2 us in place of 24 and 92.

At q = 2 a circuit whose forms are too large gets a frame (`kept_frame.cpp`), up to 16,384 qubits. The frame has the
records of one shot whose random outcomes are all 0. For each random outcome it has a stabilizer of the state before
it that does not commute with the measured Z. This string turns the outcome over and changes nothing else. A later
call takes a Pauli frame through all gates, draws each random outcome, and multiplies the frame by the string when the
outcome has to change. The records are the same bytes again. A circuit with a random RESET that leaves no record has
no frame. Neither has one that keeps more than the largest of 4 MB, twice the arrays of the circuit, and n^2 / 2 bytes
up to 64 MB. The full tableau of a run takes about n^2 / 2 bytes at each call, so the frame keeps no more than that.
For 8,192 data qubits it is 33 MB.

Dense strings take long to find, 20 times as long as a shot for a repetition code with 3,000 data qubits. So call 8
makes the frame only if that takes no longer than 4 shots. Otherwise it stops and estimates the whole, from the number
of gates and random outcomes and the length of the strings that it has seen. If the frame takes as long as F shots,
call F makes it, and call 16 at the earliest. It estimates the memory too, and no call tries again if that is more
than twice the limit. So the frame takes about as long as the calls before it. The clock decides only which call makes
the frame, and every call gives the same shots with it and without. The reading lets Python handle signals, as a run
does. With the frame a repetition code with 3,000 data qubits takes 2.2 ms in place of 17, and a random circuit with
3,000 qubits and 690,000 gates 1.7 ms in place of 61.

Such a run leaves out repeated rounds. `repeated_rows.cpp` looks at the row where each layer of measurements
begins, and guesses a period from layers with the same rows before them. After the first round the run saves
the state, and compares it after one round more and after two. If it is the same and no outcome in between was
random, later rounds give the same records as those one or two rounds. The run copies the records of as many
rounds as have the same operations, every one compared, and goes on behind them. A FEEDBACK may read older
records, so those must be equal too. After two attempts that fail the run goes through the stretch as usual,
and the second one waits for a round without a random outcome.

At q = 2 the comparison is of all columns, phases and constants. In a surface code they are back after two
rounds.

At odd q the columns of ancillas are not back for q rounds or more, though the state is. So the run compares
stabilizers. It writes those of the first state as products of Weyl operators from the entries of the
alphas, and checks that each product has alpha 0 in the later columns and the same value. This needs no
phases of products, since W(v) goes to omega^l(v) W(M v) with a linear l at odd q. The products are the
stabilizers only if the columns of all qudits are up to date. So the run also updates qudits that nothing
uses again, until it has no comparison left to make. The comparison is skipped when a round has other
records than the one before, and with fewer than 20 rounds the state is saved only after two equal rounds.
An attempt that fails then costs about 3 %. An ancilla that is measured and not reset counts up from round
to round, so its state is back after q rounds only, and nothing is left out.

## Tableaus from stabilizers

`tableau_algebra.cpp` turns each string into Z_i with one step per string, and takes X_i back through the
steps. The choice of the images of X_i is that of the Python code. Z_i comes back as the string itself, so
the kernel copies it.

## Tests

| path | checked against | test |
| --- | --- | --- |
| words and single strings | the packing of the Python code, all q | `test_pauli_direct.py::test_words_and_single_strings_equal_the_longer_way` |
| class tables at q = 2 | the tables made in Python | `test_pauli_direct.py::test_the_tables_of_the_extension_are_those_of_python` |
| tiles, and letters | the older kernel in `pauli_rows.cpp`, and the definition of the letters | `test_pauli_direct.py::test_tiles_equal_the_older_kernel`, `test_sums_of_the_largest_digits` |
| strings and tableaus | small matrices | `test_pauli_direct.py::test_strings_and_tableaus_equal_matrices`, `test_clifford_tableau.py::test_tableaus_are_the_conjugation_by_matrices` |
| tableaus at q = 2 | Stim | `test_clifford_tableau.py::test_tableaus_are_those_of_stim` |
| forms of the records | the numba kernel | `test_symbol_run.py::test_native_and_numba_agree` |
| flat columns and panels | the numba kernel, on each instruction set | `test_symbol_run.py::test_flat_columns_on_every_instruction_set`, `test_flat_columns_of_digits_on_every_instruction_set` |
| entries of the columns after a panel | the numba kernel, with fixed records after the inverse gates | `test_symbol_run.py::test_records_after_the_way_back_on_every_instruction_set` |
| one shot from the arrays of a circuit | the first shot of many | `test_symbol_run.py::test_one_shot_from_the_store_of_a_circuit` |
| nearly empty columns | a limit of bytes a gate | `test_symbol_run.py::test_nearly_empty_columns_stay_small` |
| forms of the records | the law of the records from a state vector, q = 2, 3, 5 | `test_symbol_run.py::test_forms_are_the_law_of_the_records` |
| one shot | the same shot from the forms, all q | `test_symbol_run.py::test_one_shot_is_the_first_of_many`, `test_one_shot_of_wide_circuits` |
| repeated rounds | the same, with rounds that differ in one gate, target, phase or record | `test_symbol_run.py::test_repeated_rounds_are_left_out` and the tests after it |
| repeated rounds after qudits drop out | the first shot of many | `test_symbol_run.py::test_rounds_after_random_qudits_drop_out` |
| kept forms or frame of a circuit | the shots of a run, forms at all q and frames at q = 2, also after a change, in copies and with several threads | `test_kept_shots.py` |
| one run on several threads | the same run on one thread, bytes, for 1, 2, 3, 4 and 7 threads | `test_threads_in_one_run.py` |
| tableaus from stabilizers | the Python elimination, and Stim at q = 2 | `test_clifford_tableau.py::test_kernels_give_what_numpy_gives`, `test_the_same_states_as_stim` |
