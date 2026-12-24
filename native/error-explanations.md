# Explained errors on the circuit object

`native/src/error_explain.cpp` finds the faults that cause given errors, for `sdim._explain.explain_errors`, with
`sdim/_error_index.py` as its private call. It gives None for a circuit or errors that it doesn't cover, errors that raise included,
and `sdim._explain._explain` answers then. Both give equal objects.

## The gates of a target

The walk of `error_walk.hpp` (core-error-model.md) gives each noise gate the detectors and observables that a unit X and a unit Z on
each of its qudits flip. Alike rounds of a loop are one block of that walk. `ErrorIndex` lists the gates of the circuit without its
blocks, and those of each block, by the targets that they reach. A block stays one list for all of its rounds.

An error is solved for at the gates that reach the one of its targets with the fewest gates. In a block, the number of a detector
says which rounds can reach it. An observable, or a detector that no round moves, is reached from every round of the block
alike, so the gates are solved once and their locations are written for each round. The memory for locations therefore grows with the
answer and not with the circuit.

A gate with 32 entries or more also has a sketch, a few random sums mod q of each of its columns. An error that the gate causes is a
combination of the columns, so its sums are the same combination of theirs. Nearly every gate that doesn't fit fails this, and its
entries aren't looked at. A gate that passes is solved for as before, so the sketch never decides that a gate fits. Without it,
errors that flip a detector in every later round took a time that grows with the cube of the rounds.

## The fault of a gate

At q = 2 without a table, the fault is the first subset of the unit errors, counted in binary, that flips exactly the error. In all
other cases the unit responses form a linear system mod q with at most four unknowns, whose solution has 0 for the free ones. A gate with class keys takes the first
solution whose nonzero places are those of a listed class. A gate with listed Paulis gives each of them that adds a nonzero multiple
of the error. This is the order of `sdim._explain`.

## Places

The walk counts operations without the identity. `CircuitPlaces` turns such a number into the number of the instruction, the
TICKs in front of it, and the record of the measurement that follows on a qudit. It keeps the counts of one round of each loop.

## Objects

`_ExplainedErrors` holds arrays with one slice per error. `ObjectMaker` makes the objects of the errors that somebody reads and
writes the fields into their slots. Locations of one gate in one round share their qudits, their source and their Paulis.
`ExplainedErrors` in Python makes them 128 errors at a time and asks for a small garbage collection after each part. Without it
the collector would look at all objects made so far, again and again.

## Limits

Stim is faster for errors that flip a detector in thousands of later rounds, as an error on a qudit does that is never reset. With one
such error in each of 4,000 rounds at q = 2, Stim takes 0.2 seconds and this code 1.2. On surface and repetition code memories this
code is faster than Stim, apart from first calls on the smallest ones.

Ctrl+C ends the search within 50 ms. The walk before it can take longer to stop when its sets fill gigabytes
(see regions.md). Threads can share one result, and all of them get the same object for an error. A failed
memory request raises MemoryError.
