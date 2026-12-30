# Loop objects

A proposal, as Stim's `CircuitRepeatBlock` and `DemRepeatBlock`, for every qudit dimension q. All names are
private until the owner has seen them.

**Circuit block.** `sdim._repeat.CircuitRepeatBlock(repeat_count, body, tag="")`
- `body` is a `Circuit`. The block stores a copy, and `body_copy()` returns a new one. Loops in it stay loops.
- `repeat_count` is at least 1. `name` is `"REPEAT"`. `num_measurements` counts the records of the whole loop.
- `==` compares count, tag and body item by item, so a loop is not equal to its unrolled form. `repr` shows all three.

**Walk.** `walk(circuit)` yields `CircuitInstruction`s and `CircuitRepeatBlock`s in order, without unrolling.
`circuit.operations` stays the full list.
- What it yields are copies. Changing one does not change the circuit.
- Written out, the walk is `circuit.operations` item by item, also after an instruction was changed in place.
- Reading `circuit.operations` ends the loops of the circuit, and of circuits that share its instructions (`copy()`,
  `+`), except the loops of `c * n`. `CircuitRepeatBlock(1, circuit)` holds a copy that shares nothing.
- `copy.copy` writes out the loops to give both circuits the same editable instruction list.
- `repr`, `==`, `copy()`, `+`, `*`, `without_noise`, `to_stim`, `write_circuit`, sampling and error models
  keep the loops. `pickle` and `copy.deepcopy` keep them for a circuit of many operations only.
- Without the C++ extension `from_stim` unrolls `REPEAT`, and sdim writes out `c * n` of a small circuit (at most
  64 operations), so there is no loop to show.

**Append.** `append_repeat(circuit, block)` adds the loop at the end. Blocks nest through the body.
- `circuit.operations` afterwards holds every round, each with its own instructions.
- A circuit whose list was already read gets the rounds written into the list.
- A record `rec[-k]` in the body may reach back before the loop, as in Stim.
- Other dimensions are a `ValueError`.
- Tags on a loop are refused on append, although Stim takes them on `REPEAT`. The store can't hold one. The row of a
  loop has no field for a tag, and its unused `head` field has to be 0 (large pickles check that). Dropping the tag
  silently would be wrong. Keeping it needs a change of the store, decided together with the names.
  `from_stim` drops a tag on `REPEAT` while tags are off.

**One item.** `sdim._repeat.append(circuit, item)` appends an instruction or block of a walk, so that
`for item in walk(c): append(new, item)` gives the same circuit, the ancilla of Stim text included. A block whose
ancilla collides moves it as `+=` does. The proposed public name is `Circuit.append`.

**Error model block**, on the folded model of `error-model-from-circuit-core`.
`DemRepeatBlock(repeat_count, body, shift_detectors)` with `type` `"repeat"`, `body_copy()`, `==` and `repr`. `body` is a
model, and round i adds `i * shift_detectors` to its detectors. Walking the folded model yields mechanisms and blocks.

**Command.** `python -m sdim analyze_errors --fold_loops` writes the folded model, in Stim's spelling:
`repeat n {`, the body with `error(p) D0 ...`, `shift_detectors k`, `}`. Without the flag the output is unchanged byte for byte. The text is
fixed after the folded model's interface is known.

**Public names to decide.** `sdim.CircuitRepeatBlock`, `Circuit.walk`, `Circuit.append_repeat`, `Circuit.append`,
`DemRepeatBlock`, and whether tags on `REPEAT` should be kept and read from Stim text.
