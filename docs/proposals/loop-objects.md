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
- It shows the loops the circuit still keeps. Once `circuit.operations` has been read, the circuit is that list, and
  the walk yields its instructions one by one. `len(circuit.operations)`, `==` and pickling read it too.
- If instructions that another circuit shares were handed out and changed, the walk shows the change and keeps the loops.
- `c * n` of a very small circuit is written out by sdim, so it has no loop to show.

**Append.** `append_repeat(circuit, block)` adds the loop at the end. Blocks nest through the body.
- `circuit.operations` afterwards holds every round, each with its own instructions.
- A circuit whose list was already read gets the rounds written into the list.
- A record `rec[-k]` in the body may reach back before the loop, as in Stim.
- Other dimensions are a `ValueError`. So is a tag, since the store has no place for it yet and dropping it silently
  would be wrong.

**Error model block**, on the folded model of `error-model-from-circuit-core`.
`DemRepeatBlock(repeat_count, body, shift_detectors)` with `type` `"repeat"`, `body_copy()`, `==` and `repr`. `body` is a
model, and round i adds `i * shift_detectors` to its detectors. Walking the folded model yields mechanisms and blocks.

**Command.** `python -m sdim analyze_errors --fold_loops` writes the folded model. In the text a block is
`REPEAT n {`, the body, `SHIFT_DETECTORS k`, `}`. Without the flag the output is unchanged byte for byte. The text is
fixed after the folded model's interface is known.

**Public names to decide.** `sdim.CircuitRepeatBlock`, `Circuit.walk`, `Circuit.append_repeat` (or `Circuit.append`),
`DemRepeatBlock`, and whether tags on `REPEAT` should be kept and read from Stim text.
