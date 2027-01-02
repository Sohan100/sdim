# A circuit as one C++ object

The names are private. `native/src/circuit_core.hpp` has the class, `circuit_core.cpp` the reader of Stim's text, `circuit_walk.hpp` the walk through loops, `core_engines.hpp` the engines, `noisy_shot.cpp` the shot with noise, `core_string.cpp` one Pauli string, `core_of_store.cpp` and `chp_core.cpp` make an object from a store and from a `.chp` file, `sdim/_circuit_object.py` gives the object that a circuit keeps, and `sdim/_circuit_core.py` has the calls. [circuit-store.md](circuit-store.md) describes the store that the library uses.

## Which public calls use it

- `read_circuit` reads a `.chp` file into an object. `from_stim` does the same for Stim text without tags. The store of such a circuit keeps the text and the object, and it has no arrays yet. The first use of the instructions reads the text with the reader of the store, so messages and results stay the same. Text that the object can't hold goes to that reader at once (see below).
- `sample_detectors` for few shots runs on the object when the samplers draw noise events (`EVENTS` in `sdim/_streams.py`) and the circuit has not been read further, or has loops and at least 512 rows. From 2^20 operations on, and for packed rows with more than 2^20 entries, these calls draw blocks of columns from the object, as calls of many shots do. Calls of at least 256 shots at q = 2, or 64 above, do that when the circuit has more than 2^26 operations. For a shorter circuit that has only been read from a text, they make the table of `FrameForward` from the object, which keeps it for later calls (`text_frame`). `iter_detectors` draws its pieces from the same table. In other cases `FrameForward` reads the arrays, as it is as fast there. The rule for blocks needs the numbers of operations, detectors and observables of an open store. `store_counts` in `native/src/loop_prep.cpp` counts them in its rows and makes no object. The store keeps an object made from its arrays until the circuit changes.
- `simulate(1)` and `sample_measurements(1, method="tableau")` run `tableau_shot` in `sdim/_object_shot.py` for a circuit with noise, with loops, or fresh from a file. The draws, the rows, the results, the tableau and both generators are those of the shot without the object. Circuits without noise or loops keep the shot that reads the arrays, and so does a `Program` with its own gates or its own start. At q = 2 and d = 21 a later call went from 199 to 3.0 ms, at q = 3 from 914 to 63 ms, and at d = 3 from 0.61 to 0.03 ms.
- The first shot of a circuit without noise that has only been read from a text is one call of the extension, from the object to the row. `program_records` in `native/src/tableau_run.cpp` does it for `simulate(1)`, `program_shot` for `sample_measurements(1, method="tableau")` and `text_row` in `native/src/text_shot.cpp` for `sample_measurements(1)` at q = 2. The text stays unread, `numpy.random` is not loaded, and the tableau is made when somebody reads it. `text_row` gives the row that a plan would give for the same seed. It counts the terms of the records during the shot and gives up when there would be no plan, because other circuits draw in another way. For a circuit with dense records it stops after a few hundred random records. The second call makes the plan. On a surface code with d = 11, reading the text and the first row of `sample_measurements(1)` went from 3.7 to 0.8 ms. On one with d = 3 they went from 0.57 to 0.26 ms, but the first two calls of a small text together take 10 to 30 % longer than before, because the second one makes the plan. From 1,024 qubits on the short way is only for texts whose terms have a small enough bound before the shot. From 32 qubits on, `program_shot` runs a text with a gate such as Y by columns unless it has many rounds or, above 8,192 qubits, mostly records that don't measure a qubit after an H. From 32 to 1,500 qubits, it runs any other text on qubits by columns (`native/src/column_shot.cpp`) if at least a quarter of its records measure a qubit after an H, and up to 8,192 qubits if nearly all of them do and there is at most one for each qubit. Columns write out every round of a loop, and symbols leave out the rounds that repeat. So a text with a loop and without a gate such as Y only goes to them for its first shot below 256 qubits and with at most 12 operations for each word of the text, where the later shots go to them too. That bounds the memory by the length of the text. Up to 192 qubits, and there also below 32, a text without a loop goes to columns whenever more than 512 of its layers have such a record, whatever else it measures. Unless a quarter of its records are random and these layers have at least four of them on average, such layers have to be all over the text, in at least three of eight places of a few rows each, since symbols leave out what a code repeats after a random start. Neighbouring lines of one gate count as one layer, so a text with one gate for each line goes the same way as one with whole layers. Above 192 qubits they collect 64 random records for one pass over all strings, and a qubit that is measured again before needs the pass at once. So with more than 512 layers of fewer than four random records on average, a text goes to them if such passes, times the qubits, are at most 10 for each random record, or 21 if it has as many gates on two qubits. Near these limits the other way can be faster. The shot holds the GIL for its draws and lets other threads run every 5 ms.
- `python -m sdim sample` for one shot of a Stim text without noise takes `sdim/_first_sample.py`, which needs neither NumPy nor `argparse`. The command takes about 20 ms instead of 115, and Python alone takes 16 of them. After the shot is written it ends the process without the clean-up of Python's modules, unless a profiler, an exit handler or another caller waits for the end. With `--seed`, noise, tags, sweep values or inverted targets it runs as before.
- `sample_measurements` with `EVENTS` runs on the object at prime q for circuits with more than 2^20 operations, for any number of shots. Shorter ones go to `sdim/_measurement_records.py`, whose tables are faster for many shots. The rule only counts operations, since the two ways draw other rows for a seed (`is_long` in `sdim/_frame_forward.py`). `object_plan` in `sdim/_circuit_core.py` makes the plan, which stays with the object. `reference_records` gives the outcomes of the reference shot as an array, with the draws of the tableau, and the results and the tableau wait until somebody reads them. The records come out in blocks of 4,096 columns, so a run holds no more than that and the events of its shots. Detectors come out in the same way. The rows and both generators are those of `FrameForward` on the arrays. A circuit made in Python with a table in its noise keeps that way, since the table can change.
- `sample_measurements` for a shorter circuit at prime q makes its plan from the object, for circuits from a text and for those built in Python (`_core_plan` in `sdim/_measurement_records.py`). `planned_records` in `native/src/core_records.cpp` reads the noise, writes the gates out, searches for the relations between the records and fills the two samplers, without the GIL and without arrays of Python. A text stays unread, and the store keeps its loops. The rates of uniform noise come from `native/src/noise_rates.cpp`, which gives what `_plain_rate` in `sdim/_frame_forward.py` gives. Python still makes the tables for noise with `pauli_probs` or large rates, after the search. The program keeps the plan until the circuit changes, and compares the tables of a circuit built in Python with copies. A detector that isn't a sum of records and a start other than |0> go through the arrays, and so does a circuit without noise at q = 2 that is large enough for its forms.
- `python -m sdim detect` asks `has_fixed_detectors` (`native/src/fixed_detectors.cpp`) whether every detector and observable has a fixed value without noise. It walks back through the runs with the Pauli of each one, as `_backwards` in `sdim/_time_reverse.py` does. Where it says no, or can't tell, as for noise with a table, `DetectorErrorModel.from_circuit` decides and words the refusal.
- `python -m sdim sample` asks the object for its gates, its numbers of records and the places of the M and M_X records among those of RESET (`measured_columns`). It makes no instructions. A circuit with sweep values, with FEEDBACK or without an object is still read from its instructions.
- The reference shot of a `sample_detectors` call on the object is `PendingShot` in `sdim/_object_shot.py`. It runs when somebody asks for the results or the tableau.

From a `.chp` file in a new process, at q = 2 on one core of a shared machine, in ms without the import of sdim. The circuit is a surface code memory with d rounds and noise after each step, and the samplers draw noise events. Medians of 7.

| d | step | store | object |
|---|---|---|---|
| 3 | `read_circuit` | 4.0 | 4.4 |
| 3 | first `sample_detectors(1)` | 6.7 | 5.4 |
| 21 | `read_circuit` | 320 | 12 |
| 21 | first `sample_detectors(1)` | 164 | 6.9 |
| 21 | peak memory of the process in MB | 164 | 48 |

Raw records at q = 2 with `EVENTS`, from a circuit with a loop for its rounds, one thread. Time of the first `sample_measurements` call and peak memory of the process.

| d | rounds | shots | without the object | with it |
|---|---|---|---|---|
| 71 | 71 | 1 | 5.4 s, 4.0 GB | 0.10 s, 0.08 GB |
| 71 | 71 | 1,000 | | 0.58 s, 0.25 GB |
| 11 | 100,000 | 1 | over 10 GB | 0.88 s, 0.53 GB |
| 11 | 100,000 | 1,024 | over 10 GB | 15.2 s, output 3.1 GB |

`sample_detectors` for d = 11 and 100,000 rounds took 3.1 s and 5.1 GB for one shot from the arrays, and takes 0.65 s and 0.19 GB from the object. 1,024 shots take 12 s and 1.9 GB, of which 1.5 GB are the output. A run keeps the records that a later lookback can reach and drops the others, and it holds the runs of a round once for all rounds.

## Text without an object

A gate that sdim writes as several gates, such as `Y`, `CY`, `SQRT_XX` or `MRY`, has them in the table of names in `circuit_core.cpp`. They go in for one target after another, as in the other reader. `test_every_name_gives_an_object_or_is_known_not_to` goes through all names that `from_stim` takes. A text with one of these has no object:

| Instruction | What is missing |
|---|---|
| `MXX`, `MYY`, `MZZ` | the reader has to take a pair of qubits as a product of two Paulis, as in `MPP` |
| `MPAD` | its targets are values, and each one is a record of the ancilla |
| `PAULI_CHANNEL_1`, `PAULI_CHANNEL_2` | a noise gate with a table of probabilities. The object can hold one, but only with a Python dict next to it |
| `HERALDED_ERASE`, `HERALDED_PAULI_CHANNEL_1` | the same table on the ancilla and a qubit |
| `E`, `ELSE_CORRELATED_ERROR` | Pauli products as targets of noise, and a chain of lines that becomes one table |
| `I_ERROR`, `II_ERROR` | a check of any number of probabilities |
| `PAULI_EXPECTATION` | a row that holds a Pauli product and records |
| `MR(p)`, `MRX(p)`, `MRY(p)`, `MY(p)` | the measurement through the ancilla for these names. `M(p)` and `MX(p)` have it |
| `!` in front of a qubit | an X or Z around the measurement |

A name in small letters, records and qubits together on one line, and most tags with a backslash or a bracket go to the other reader too, and so does a text that is refused.

## The object

- A row is 8 bytes. 40 bits are the end of its words and 24 bits its kind. The words of all rows are one array of int32.
- A kind has the gate id, the channel and probability of N1 and N2, the scalar of MUL and its inverse, and a tag. Equal kinds are stored once, so rows have no parameter of their own.
- A gate on one qudit has one word for each operation, and a gate on two qudits has two. MR is one row, which counts as an M and a RESET for each qudit in turn.
- A detector or observable has its lookbacks as words, with coefficients only where one of them isn't 1. An observable from Stim's text has its number there in its kind, plus 1. Joined circuits can have several lines with one number, which are one observable. The frames refuse such a circuit, and `sdim/_observable_sums.py` adds the lines up before they run.
- Gates that only `sdim.magic` runs have their numbers in the words, so an engine in C++ can read them. T, CS, CH and their inverses are gates on one or two qudits. A CCZ has three words for each operation. A TPP or SPP has its sign and then a qudit and the powers of X and Z of each factor. FEEDBACK has pairs of a record and a qudit, DECISION its index and record, and OUTPUT_QUBITS its qudits.
- A loop is a row with the number of rounds and of the rows in its body, which follow it. Loops nest.
- The object counts operations, records, detectors and observables for all rounds. A lookback is checked when it is added, in the first round, which has the fewest records before it.

The noisy surface code with d = 21 takes 932 rows and 183 KB, for any number of rounds. The store of today takes 377 KB.

Every change is one call that checks first and writes after that. No Python code runs in between, so no reader sees half of a change. Copies share the object until one of them changes. An engine holds it while it runs without the GIL, so an append from another thread makes a copy and the engine goes on with the old one.

A failed allocation raises `MemoryError` and leaves the object as it was. One case is outside of our code. nanobind 3.1 keeps a table of all instances and lets it grow inside a `noexcept` function (`nb_type_put`, `inst_new_int`, `rehash_impl`). If that allocation fails, the process ends. It can happen to any call of the extension that makes such an object.

## How the engines run it

`list_runs` gives an engine one entry for each row that runs, with a pointer to its words. The rounds of a loop get the same pointers, and no operation is copied.

A tableau shot without noise doesn't write the rounds out. It asks for a folded list, where a loop is one entry in front of its body, and reads it through `RunPlaces` (`native/src/run_places.hpp`), which finds the entry at any place as if all rounds were there. From 65,536 records on, the records stay in `FoldedRecords` (`native/src/folded_records.hpp`) with their flags, in 1, 2 or 4 bytes each. Rounds that repeat are kept once with their number, and rounds that differ from an earlier one in a few records only with those records. A loop with at most 64 operations in all its rounds, where a measurement or reset counts as seven if none is likely random, is still written out, as keeping it takes longer. So the memory of a shot depends on one pass of a loop, the qudits, the random outcomes and the records that change from round to round. A record that gets another value in each round, such as one of X 0 and M 0 at a large q, is kept each time, in at most half of the memory of the row. The row that the call returns still has every record. Qudits that no gate takes out of |0>, such as those that a text only measures, share one qudit (`native/src/idle_qudits.cpp`). A long text without loops on few qudits and with few random outcomes stays as it is, since writing its rows again takes longer than it saves. `_keeps_loops` in `sdim/program.py` says when the store of a circuit that was not read by the extension stays folded for such a shot. A shot with noise still writes its rounds out.

- **Noiseless shot.** `core_shot` runs the kernel of `symbol_run.cpp` on these entries. It knows the rounds from the loops and leaves out those that repeat. The records are those of `one_shot`.
- **Frames.** `core_frame` counts the noise gates of each kind, makes the tiles and blocks as `FrameForward` does, draws the events and runs the gates. The rows are those of `FrameForward` for the same seed, for any number of shots. Large rates and noise with a table need tables that Python makes. For them `_plan_of` in `sdim/_circuit_core.py` lets `ForwardPlan` make its plan from the noise of the object, and the object runs its own rows with it. The gates and the kernel are the same.
- **Shot with noise.** `noisy_records` runs the noiseless kernel, and the errors go through the circuit as one Pauli next to it. Pauli errors don't change which outcomes are random. Such a record is the number drawn. The kernel goes on with that number minus the shift of the errors at that place, so later records that depend on it are right. The records and both generators after it are those of a tableau shot.
- **One Pauli string.** `core_string` takes a string through the gates at q = 2, forwards or backwards. It runs for a circuit that has its object already, as one from a `.chp` file or from a text. For other circuits the arrays of the store are read, since making an object takes longer than the string. At q > 2 `pauli_string_qudits` does the same while the text has not been read further. Later the arrays are as fast. Rows of up to four operations go in groups of 64 (`core_groups.hpp`) without a branch on the gate. The first call at q = 2 reads the gates inside loops once for all rounds and writes short loops out (`read_loops` in `core_parts.hpp`). The object keeps that until the circuit changes. It takes 12 bytes for each operation that is written out, and short loops add at most about 2^18 operations plus twice the words of the circuit. A loop around annotations only is left out. A PauliRun uses the same at q = 2. At q > 2 it copies the words of a round.
- **Words of a `PauliRun`.** `core_words` in `native/src/pauli_store.cpp` writes the words that many strings or all generators go through, for a circuit that has its object already. They equal the words made from the arrays. `circuit_words` and `circuit_string` take the object or the arrays, whichever the circuit has, in one call without Python between. A circuit with more than 2^27 operations goes the older way.
- **Error model.** It still needs a reader for the entries. It goes backwards, so it takes the list from the end.

What the frames need besides the rows is small. The size of a group of noise gates is a count for each kind. Record offsets, the place of a source in its group and detector numbers are counters that go up during the run. A lookback is counted from the record counter, so a body has the same words in every round. The list of entries is made once for a body and copied for its other rounds, at 32 bytes an entry.

`circuit_walk.hpp` also visits each stored row once, forwards or backwards, for checks and for passes that go over a body until nothing changes. A loop around nothing ends after its first round, so a long one takes no time.

Both engines return None for what they don't know, such as a gate of `sdim.magic`, and the frames also for a noise gate with a table and for a detector whose text isn't a sum. The present ways then take the call. OUTPUT_QUBITS and DECISION do nothing in a run and are left out.

The numbers of the shot with noise come from one class. `ShotDraws` makes the draws of sdim 2.0's tableau, N1 and outcomes from Python's `random` and N2 from NumPy's global generator. It is there for the tests against 2.0. It asks for the words that it needs as bytes, one block after the other, and never sets a state, since another thread can draw in between. Each random outcome is a call into Python, so it is slow for circuits with many of them.

A second class, `CounterDraws`, takes its numbers from one 64-bit seed and draws nothing from the two generators. `counted_records` in `sdim/_circuit_core.py` runs it. The errors are those of shot 0 of `FrameForward`, from the stream $D = 1$. Random outcome $f$ of the circuit is shot 0 of fill $f$, from the stream $D = 2$, with the outcomes of RESET counted. The fills of the frames are not drawn, since the run knows which outcomes are random. So the shot is row 0 of a batch of records with the same seed. Tables and rates near 1 take a `ForwardPlan` made from the object's noise. No call of `Program` uses this shot yet.

A noise gate with a `pauli_probs` table or a `prob_dist` needs its params, which Python has. They go into the call as integer bounds on the same 53 bits. A table that isn't valid gives None, with nothing drawn, and the older way raises its error.

The shot keeps its outcomes and errors, 24 bytes for an error, and shares the object. `LazyTableau` runs it again on the tableau when somebody reads that, and checks that the outcomes and flags are the same. The circuit can change in between, since a change copies the object first. The start is the default tableau. A shot from another one takes the older way, and so does a draw that raises.

What the object keeps for later noiseless shots of a circuit that has only been read from a text:

- **`simulate()`.** The first three shots run on the columns of `native/src/column_shot.cpp` at q = 2 below 256 qudits, unless the circuit has many rounds, and else with symbols. The fourth call asks `sdim._symbol_run.keep_forms` for the records as sums of random outcomes, which come from the object, or from arrays where threads share the work. The eighth or a later one asks for a Pauli frame if those are too large, and it comes from arrays. The object holds them, and at 1,000 qubits a later shot takes 0.13 instead of 3 ms.
- **`sample_measurements(1, method="tableau")`.** The first shot of a text chooses by what the text says (`first_by_columns` in `native/src/text_shot.cpp`, see above). The later ones at q = 2 run on the same columns as `simulate()` below 256 qubits, and at any size for a text with a gate such as Y that sdim writes as others. They don't if the circuit has many rounds, or if it has more than 8,192 qubits and fewer than a quarter of the records of its first shot were random. Else `worth_columns` chooses for them by the repeated rounds, the qubits, the operations and the random outcomes. Columns need n^2 / 2 bytes, so other texts on more than 4096 qubits stay with symbols. At odd q the second call makes the arrays of the circuit once, for `tableau_runner.flat_shot`.

The operations that the columns read (`FlatOps`) and the qudits of the records stay with the object until the circuit changes, the operations at most until the forms are there. The arrays are the object's own (`arrays_of`), and those for the tableau shots go when the store is read. The store of the circuit stays unread, so that the samplers keep to the object. Circuits whose repeated rounds can mostly be left out go on as before, and no arrays are made above $2^{24}$ operations.

## Running first, analysing later

The first shots run through the gates. A call of at least 256 shots at q = 2, or 64 above, makes the table of the frame sampler from the circuit with its loops written out. That takes the memory of `FrameForward`, so a circuit with more than 2^26 operations runs through the gates in every call, with its loops as blocks. Both ways use the same draws, so the rows agree. A large call is spread over threads by the rule of `ForwardShots.fill`. A text that nobody has read into arrays and that has more than 2^20 operations stays on the object at any number of shots, since reading it takes longer than the shots.

The object keeps its table, and copies share it until one of them changes. Any change of the circuit drops it. Calls with few shots keep their plan without a table, and the object counts their shots. The call in which the sum since the last change passes the limit makes the table. `table_bytes()` says how much memory plan and table take. A second call of 1,024 shots then takes as long as one with a kept `ForwardPlan`:

| d | rounds | p | object, 1 thread | FrameForward, 1 thread | object, 2 threads | FrameForward, 2 threads | table in MB |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 11 | 11 | 0.001 | 0.26 | 0.28 | 0.46 | 0.44 | 0.4 |
| 21 | 21 | 0.001 | 2.3 | 2.1 | 1.7 | 1.8 | 2.5 |
| 21 | 100 | 0.01 | 81 | 82 | 57 | 59 | 11 |
| 21 | 1,000 | 0.01 | 1,114 | 1,120 | 641 | 633 | 105 |

One more shot after such a call takes 2 µs at d = 11 and 5 µs at d = 21.

With one thread and rounds = d, in µs, for noise that needs a plan. "Large rates" are p = 0.4 before each measurement, "table" is one N1 gate with `pauli_probs`, both next to p = 0.001.

| d | noise | first 1,024 shots, object / FrameForward | the next 1,024 | one shot | one more shot |
| --- | --- | --- | --- | --- | --- |
| 5 | large rates | 1,364 / 1,370 | 1,200 / 1,184 | 158 / 209 | 57 / 82 |
| 5 | table | 415 / 508 | 94 / 135 | 300 / 367 | 35 / 69 |
| 11 | large rates | 11,304 / 11,559 | 10,684 / 10,993 | 371 / 491 | 194 / 231 |
| 11 | table | 1,071 / 1,151 | 399 / 420 | 396 / 577 | 87 / 109 |
| 21 | large rates | 81,203 / 81,460 | 77,253 / 77,407 | 1,681 / 2,314 | 1,165 / 1,213 |
| 21 | table | 5,078 / 6,027 | 2,142 / 2,556 | 1,031 / 2,181 | 381 / 406 |

The last column has a kept `ForwardPlan` on the right side.

1,000 calls of one shot each at q = 2 and p = 0.001 with one thread, from the object or the `Circuit`:

| d | rounds | object, ms | kept `ForwardPlan`, ms | plan in MB | with table |
| --- | --- | --- | --- | --- | --- |
| 5 | 5 | 2.9 | 11.1 | 0.02 | 0.03 |
| 11 | 11 | 9.3 | 49.7 | 0.12 | 0.35 |
| 21 | 21 | 55.8 | 327 | 0.80 | 2.5 |
| 21 | 100 | 259 | 1,554 | 3.2 | 11 |

From the object or the `Circuit` to 1,024 detector shots at q = 2, in ms, each program timed alone. `FrameForward` makes its table too.

| d | rounds | p | object, 1 thread | FrameForward, 1 thread | object, 2 threads | FrameForward, 2 threads |
| --- | --- | --- | --- | --- | --- | --- |
| 11 | 11 | 0.001 | 0.52 | 0.58 | 0.77 | 0.88 |
| 21 | 21 | 0.001 | 3.5 | 4.5 | 3.7 | 4.6 |
| 21 | 100 | 0.01 | 90 | 102 | 57 | 65 |
| 21 | 1,000 | 0.01 | 1,260 | 1,259 | 710 | 849 |

The default sampler draws other numbers than the forward one. A default call keeps its seeded values only if the default sampler reads the object too, or if the owner accepts new values.

## What stays as it is

- `circuit.operations` makes the list of instructions when it is first read. From then on the list counts, as today. An edit of the list or of a `params` dict has to be seen, so such a circuit goes through the list or is read into a new object.
- Parameters that are Python objects stay in Python, in a list that `HeldCircuit` of `sdim/_circuit_core.py` keeps next to the object. A kind names the slot of its `params` there. A `pauli_probs` table, a `prob_dist` and a text that isn't a sum need one. So does a call whose `params` aren't the ones that its numbers stand for, such as `prob=0` as an int, another order of the keys, or `rec[-1]+rec[-2]` without spaces. The engines still read the numbers of such a call.
- A pickle keeps the format of today, which is the list of operations. `circuit_of` writes it and `held_of` reads a circuit with a list. The bytes are those of today, with two exceptions. A text that several calls got as the same Python object is written out again for each of them. The `qudits` tuple of a CCZ or OUTPUT_QUBITS in a REPEAT is one object for all rounds from `from_stim`, and one for each round here.
- Circuits that `copy`, `+` and `*` make share their instructions, as today. The rows of a circuit go into a part that all of them hold, and a part makes its instructions once. After that `exposed()` is true for each circuit with this part, and its list counts.
- The engines read the rows and the params that they get, and can't see that somebody has changed an instruction or its params in place. So whoever calls them has to ask `exposed()` first, each time, and take the list of instructions if it is true. This holds for every entry: `noiseless_shot`, `noisy_records` and `noisy_shot`, `counted_records` and `counted_shot`, and `frame_shots`, also when the object has kept a plan or a table. The dicts in `HeldCircuit.objects` belong to the object, and nobody may hand them out in another way.
- The object can't hold a negative qudit index, a gate that isn't in the usual table, and numbers beyond int32. Such a circuit stays in the store.
- The gate table of the user, the checks of `add_gate` and all messages stay in Python. The C++ call takes what it knows and leaves the rest.
- Without the extension the Python store stays, with the same results.

## Measurements

Microseconds on one core of a Xeon at 2.1 GHz. Each call has a new circuit. The values are medians of 6 rounds that take sdim and Stim 1.16.0 in turn, in the other order every second round. The circuits are Stim's rotated surface codes with d rounds. Noise has p = 0.001.

| d | text, object / Stim | first detector shot | text and detector shot | noiseless shot | text and noiseless shot |
| --- | --- | --- | --- | --- | --- |
| 3 | 6.5 / 16.8 | 5.9 / 12.9 | 12.4 / 28.2 | 8.4 / 21.9 | 11.8 / 32.7 |
| 5 | 15.1 / 38.1 | 10.8 / 23.7 | 25.2 / 59.6 | 31.3 / 44.9 | 40.1 / 67.7 |
| 9 | 49.2 / 116 | 29.1 / 72.3 | 78.1 / 178 | 127 / 225 | 163 / 302 |
| 11 | 73.2 / 167 | 47.4 / 110 | 117 / 271 | 215 / 435 | 273 / 550 |
| 21 | 247 / 583 | 250 / 598 | 465 / 1216 | 1270 / 4311 | 1427 / 4691 |

That table compares unlike builds. The Stim wheel on this machine has only its SSE2 build, and the object ran its AVX-512 kernels. The same with `SDIM_NATIVE_ISA=sse2`, medians of 4 rounds:

| d | text, object / Stim | first detector shot | text and detector shot | noiseless shot | text and noiseless shot |
| --- | --- | --- | --- | --- | --- |
| 3 | 6.7 / 16.6 | 6.1 / 13.5 | 12.0 / 28.1 | 10.0 / 22.3 | 13.5 / 32.6 |
| 5 | 14.6 / 38.0 | 11.1 / 24.5 | 23.6 / 60.3 | 38.4 / 44.9 | 47.6 / 70.4 |
| 9 | 45.1 / 114 | 26.5 / 71.1 | 69.9 / 179 | 149 / 213 | 177 / 292 |
| 11 | 69.3 / 172 | 45.8 / 115 | 109 / 273 | 259 / 433 | 303 / 549 |
| 21 | 231 / 590 | 224 / 610 | 438 / 1202 | 1274 / 4345 | 1434 / 4709 |

With the scalar kernels every value is below Stim's too. The closest is the noiseless shot at d = 5 with 39.6 / 45.3. One call of 1,024 detector shots at d = 11 takes 520, and Stim about 3,600.

Stim's noiseless shot is a `TableauSimulator`. Its detector sampler has a seed, since it asks the system for one otherwise. Its smallest run has more than one shot.

The shot with noise against a `TableauSimulator`, medians of 7 rounds:

| d | shot, AVX-512 | text and shot, AVX-512 | shot, SSE2 | text and shot, SSE2 |
| --- | --- | --- | --- | --- |
| 3 | 23 / 23 | 30 / 39 | 25 / 24 | 32 / 40 |
| 5 | 63 / 48 | 78 / 83 | 69 / 48 | 87 / 83 |
| 7 | 132 / 129 | 162 / 195 | 147 / 129 | 178 / 196 |
| 9 | 215 / 225 | 265 / 332 | 243 / 222 | 293 / 332 |
| 11 | 360 / 438 | 426 / 597 | 386 / 439 | 458 / 602 |
| 21 | 1763 / 4362 | 1953 / 4929 | 1698 / 4414 | 1928 / 4992 |

With the counter based numbers, in another run on the same machine when everything took 7 to 13 percent longer:

| d | shot, AVX-512 | text and shot, AVX-512 | shot, SSE2 | text and shot, SSE2 |
| --- | --- | --- | --- | --- |
| 3 | 16 / 27 | 21 / 45 | 17 / 25 | 25 / 48 |
| 5 | 42 / 53 | 59 / 92 | 49 / 53 | 74 / 93 |
| 7 | 83 / 145 | 119 / 219 | 109 / 138 | 133 / 235 |
| 9 | 160 / 235 | 221 / 376 | 209 / 250 | 254 / 384 |
| 11 | 278 / 470 | 350 / 642 | 312 / 476 | 397 / 669 |
| 21 | 1648 / 4918 | 1910 / 5510 | 1574 / 4930 | 1999 / 5589 |

With the draws of 2.0, at q = 3 on the same circuits (whose checks don't commute at odd q, so every round has random outcomes) it takes 104, 300 and 4675 at d = 3, 5 and 11, medians of 5 calls. `sample_measurements(1, method="tableau")` takes 1774, 4639 and 62041 on this branch. The branch with the noisy shot in C++ isn't in it.

At q = 3 on qutrit surface codes without loops, the first detector shot takes 11, 23, 96, 152 and 813, and the noiseless one 21, 76, 368, 590 and 4260. `one_shot` on the store of today takes 61, 171, 757, 1315 and 9156.

The kernel leaves out rounds that repeat (native/pauli-tiles.md), and takes them from the loops of the object. Errors never enter it, so it does this with noise too, and the errors go through the gates of every round. From the object to the records of one counter based shot with p = 0.001, on codes whose checks commute, in µs, AVX-512, medians of 4 to 10 runs. "Before" compares the columns only, which are not back at odd q. The rounds right before a loop that equal its own belong to the stretch too, such as the first one of a memory.

| q | | d = 5 | 9 | 11 | 21 | 21, 60 rounds | 21, 1,000 rounds |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2 | before | 39 | 145 | 244 | 1,706 | 1,799 | |
| 2 | now | 34 | 119 | 191 | 1,464 | 1,779 | 12,041 |
| 3 | before | 59 | 271 | 463 | 3,750 | 9,401 | |
| 3 | now | 55 | 183 | 305 | 1,448 | 1,938 | 15,411 |
| 5 | before | 57 | 517 | 1,005 | 6,942 | 17,374 | |
| 5 | now | 57 | 319 | 659 | 2,276 | 2,972 | 16,839 |

Without a number the columns have d rounds. A round with a random outcome that anything else depends on is never left out. At odd q a stretch needs 6 rounds. 

The first noisy shot of a circuit at q = 2 and p = 0.001 against `TableauSimulator` of Stim 1.16, in µs. Stim's surface code memory, each number the median of five new processes by turns. A process first runs 20 shots at d = 3 and then times one. The wheel of Stim is built for SSE2.

| d | rounds | circuit | object, SSE2 | object, AVX-512 | Stim |
| --- | --- | --- | --- | --- | --- |
| 5 | 5 | built | 61 | 57 | 45 |
| 5 | 5 | from text | 90 | 80 | 88 |
| 11 | 11 | built | 256 | 259 | 437 |
| 11 | 11 | from text | 377 | 335 | 617 |
| 21 | 21 | built | 1,538 | 1,534 | 4,504 |
| 21 | 21 | from text | 1,856 | 1,873 | 5,037 |
| 21 | 60 | built | 2,299 | 1,945 | 8,938 |
| 21 | 60 | from text | 2,635 | 2,125 | 9,598 |
| 21 | 1,000 | built | 17,023 | 16,792 | 117,227 |
| 21 | 1,000 | from text | 17,478 | 14,697 | 118,008 |

At d = 5 Stim is faster for the first shot of a circuit of this size in a process. From the fifth on the object takes 32 to 40 with SSE2, and Stim 40.

A RESET of a qudit in a state of its own has a random outcome that only its record shows, as after an `M_X` of the same ancilla. The run then goes on as after a 0, and draws the value for the record all the same. In rounds that it leaves out it draws the values of these records anew, in their order, so the rows are those of a run through every round. With `M_X` instead of `H_INV` and `M` for the X checks, in µs:

| q | | d = 5 | 9 | 11 | 21 | 21, 60 rounds | 21, 1,000 rounds |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2 | with a random outcome in each round | 52 | 437 | 1,010 | 9,553 | 24,543 | |
| 2 | now | 53 | 240 | 430 | 2,955 | 3,859 | 15,740 |
| 3 | with a random outcome in each round | 83 | 587 | 1,195 | 9,618 | 25,459 | |
| 3 | now | 82 | 295 | 490 | 2,015 | 2,588 | 15,316 |
| 5 | with a random outcome in each round | 68 | 669 | 1,524 | 11,155 | 29,848 | |
| 5 | now | 67 | 456 | 768 | 2,526 | 3,190 | 16,268 |

## A script from Stim text

`from_stim` and one call, in µs, with `EVENTS` off. "Before" is the commit before the engines took objects (`44f58080`). Rotated surface codes with d rounds and the repetition code with 9 rounds at d = 9, q = 2, with noise of 0.001 on every step, best of two runs.

| Circuit | `Program` | `simulate(1)` | `sample_detectors(1)` | `sample_measurements(1)` | error model |
| --- | --- | --- | --- | --- | --- |
| repetition, d = 9 | 43 to 21 | 1381 to 86 | 372 to 369 | 338 to 335 | 269 to 255 |
| d = 3 | 53 to 24 | 760 to 79 | 345 to 319 | 324 to 301 | 137 to 124 |
| d = 5 | 78 to 34 | 3265 to 148 | 536 to 506 | 521 to 480 | 534 to 499 |
| d = 11 | 233 to 98 | 35549 to 1022 | 3167 to 3003 | 3144 to 2948 | 4107 to 4009 |
| d = 21 | 793 to 318 | 258592 to 6354 | 14237 to 13036 | 13420 to 13288 | not measured |

The last three calls still need the arrays, and `read_core_arrays` fills them from the object. Object and arrays together take about 35 µs for the repetition code and 153 µs at d = 11, where the reader that fills the arrays from the text takes 27 and 220. The text is read again only for tags, Pauli products, registers, decisions and detectors that name a record twice.

The same sums in 2.0.2 and now, best of four processes each:

| Circuit | `simulate(1)` | `sample_detectors(1)` | `sample_measurements(1)` | error model |
| --- | --- | --- | --- | --- |
| repetition, d = 3 | 603 to 54 | 461 to 231 | 434 to 210 | 313 to 74 |
| repetition, d = 9 | 3159 to 84 | 2103 to 340 | 2084 to 316 | 2086 to 251 |
| d = 3 | 2269 to 77 | 1181 to 311 | 1156 to 288 | 1093 to 122 |
| d = 5 | 6948 to 147 | 4045 to 473 | 4016 to 450 | 4381 to 474 |
| d = 11 | 81441 to 979 | 44493 to 2881 | 44985 to 2868 | 48367 to 3843 |

## Ctrl+C

A `SignalWatch` (`signal_watch.hpp`) in the loops of the engines runs the signal handlers of Python about 20 times a second. A handler that raises ends the run with its exception. One that returns doesn't change the circuit or the tableau of the run, even if it runs other shots. Those draw from the same generator, so the rest of the stopped shot gets other outcomes than without them, also where the run has a private generator that is set for the whole thread. Its outcomes are still those of a valid shot. Small circuits never read the clock, and the count costs at most about 1% of a shot. `symbol_run.cpp` has a check of its own, about 10 times a second, which also lets a handler fork while threads share the work. The frame samplers' passes over a long circuit don't have it yet and hold a signal for up to about 1.5 s at 170 million operations.

## Order of work

Each step can be merged alone.

| Step | What it gains |
| --- | --- |
| 1. The object and its tests, private | nothing by itself |
| 2. `from_stim` fills the object, and the store is made from it when something asks | reading text at d = 11 from 240 to about 75, and none of it for a caller that needs the store |
| 3. The forward frame sampler and the noiseless shot take the object | first detector shot at d = 11 from 232 to about 50 with the option, noiseless shot from 1005 (`one_shot`) to 215 |
| 4. `add_gate`, `add_gates`, joins, repeats and copies change the object | about 0.2 instead of 0.4 for a gate on one qudit without the checks of names, a copy at d = 11 from 7.6 to 0.2 |
| 5. The default frame sampler and the noisy tableau shot read the object | about 1,500 of 3,200 for the default first detector shot at d = 11, the part that translates the store. This is an estimate |
| 6. The error model reads the object | an estimate of 15 to 25% of its time, which is what its arrays and parameters take |
| 7. The old arrays go, where the extension is there | less code, no time |

Step 4 has to fold joins as the store does. `c += c` forty times is one loop there, but the object copies the rows each time.

## Circuits with T gates

This comes after `Program` has moved to the object, and nothing of it is built. The reader today is `magic_store` in `native/src/magic_compile.cpp`. It runs once for each model and took about 111 of 290 µs for a plain distillation circuit when it was last timed in parts, more than any other part.

It reads the operations in the order of the circuit, with loops written out. Each one needs the gate, the qudit, the target or none, the parameters of its row, and its instruction number. That number counts all operations with the identity, and it is in messages and in the names of mechanisms. A noise gate also needs the number of operations before it without the identity.

| Kind | What the reader takes |
| --- | --- |
| Clifford gates and MUL | qudit, target, scalar |
| M, M_X, RESET | the qudit. The order of M and M_X gives the records their numbers |
| T, T_INV | the qudit, and the T gate before it on the same qudit since the last RESET |
| CS, CS_INV, CH, CCZ, TPP and others that split | the gate, all qudits (three for a CCZ), the Pauli string, and the weight, which is 1 if absent |
| FEEDBACK | the record as written, where a negative one counts back from the records so far, and the powers of X and Z mod q |
| noise | the gate, qudit and target, its channel as `sdim.dem._noise_rows` gives it for a row, and so the row of each operation |
| DETECTOR, OBSERVABLE_INCLUDE | the records with coefficients mod q, the index and the label |

Gates that split go through the Python function `expand` today. The object can do without it.

The reader gives these arrays, and with them the rest of `magic_compile` stays as it is.

- The gate, both qudits, the scalar, its inverse and the instruction number as int64, one for each operation that acts.
- The T gates with their operation, sign, name, qudit and the T gate before.
- The noise rows with their instruction, the operations before them and their index, and the channels.
- The counts and labels of the detectors and observables, and their (record, target, coefficient), sorted by target with a stable sort.

Python takes over in these cases today and raises. The new reader has to leave them to Python too, or raise with the same text.

- A noise table with Paulis as keys.
- A gate in `_STORE_REFUSED`.
- A qudit out of range.
- A noise gate on two qudits that names one qudit twice.
- A FEEDBACK on a record that isn't measured yet.
- A parameter of another type.

## Where it gains nothing

- Samplers and models that are prepared, and calls with many shots. Their time is in the kernels.
- The error model against Stim. It is 1.3 to 13 times faster already.
- Installs without the extension.
- The import. It takes 157 ms, of which NumPy is about 140. Stim takes 6 and loads NumPy at its first sample.
- Code that reads `circuit.operations`. The list costs what it costs today.
- The default detector call, as long as its seeded values stay. The largest gain there is the choice of the forward sampler, which takes 232 instead of 3,233 at d = 11 on the store of today.
- A noiseless shot whose rounds never repeat. Then all of the time is in the kernel.
