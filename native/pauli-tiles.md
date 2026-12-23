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
| forms of the records | the law of the records from a state vector, q = 2, 3, 5 | `test_symbol_run.py::test_forms_are_the_law_of_the_records` |
| tableaus from stabilizers | the Python elimination, and Stim at q = 2 | `test_clifford_tableau.py::test_kernels_give_what_numpy_gives`, `test_the_same_states_as_stim` |
