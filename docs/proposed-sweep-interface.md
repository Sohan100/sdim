# Interface for one native sweep over a circuit

`time_reversed_for_flows` and `explain_errors` both walk a circuit backwards once and keep, for every
qudit, what each detector and observable still needs there. One C++ sweep can serve both. It should be
written after loops and late joins are in the circuit store, and it needs the following from the store.

## Reading

The sweep calls `check_store(store)` before it reads, and respects `exposed()`: a store whose
instructions have been handed out as a list is read from that list, not from the arrays.

1. A walk over the instructions in reverse order, with loops either already merged or unfolded by the
   walk itself. Each step gives the gate id, the qudit and the target.
2. The parameters of the step. Noise gates need their probability, channel or table. `MUL` needs its
   scalar.
3. The terms of each `DETECTOR` and `LOGICAL_OBSERVABLE` as pairs (absolute record, coefficient mod q),
   so that no expression text is parsed. An annotation that is not a plain sum is reported as such and
   the caller takes the Python path.
4. The number of measurements before the step, or the total, so that records can be counted backwards.

In a repeated block the records of the terms differ from round to round. The walk gives them per round,
as `terms_row` writes them.

## Writing

One bulk append to a new store takes the arrays (gate id, qudit, target), one slot of params for each
row, and the terms of the annotation rows with their coefficients. Rows with equal gate and params may
be joined by the caller. The append keeps the invariants of `StoreWriter`, so that the reversed circuit
is an ordinary circuit.

## Results

`explain_errors` returns arrays (instruction, tick, powers, record, value) with one slice per error.
`ExplainedError` and `FaultLocation` objects are made when someone reads them.
