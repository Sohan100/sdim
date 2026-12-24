# Detecting regions on the circuit object

`native/src/regions.cpp` makes the regions of `sdim._regions.detecting_regions`, with `sdim/_region_index.py` as its private call.
It gives None for a circuit that it doesn't cover, one that raises an error included, and `sdim._regions` answers then.

The walk of `error_walk.hpp` (core-error-model.md) runs with `ticks` on. It passes over noise. At each TICK it keeps, for every qudit
that a target sees, the sets that a unit X and a unit Z there flip. If an X changes a target by b and a Z changes it by c, the region
has the Pauli W(-c, b) on that qudit. `ErrorIndex` (error-explanations.md) lists these places by target, and `RegionMaker` makes the
Paulis of a target when somebody reads it.

Alike rounds of a loop are walked and kept once. When all detectors are asked for, detectors are counted from the place of the walk,
so rounds are alike when their detectors move with them. When only some targets are asked for, the walk leaves the others out and
detectors keep their numbers. Rounds are then alike if none of the detectors in them is asked for, and the walk stops
jumping in front of the next one that is.

With `ignore_anticommutation_errors` the walk drops what a random outcome reaches. Without it the walk gives up there, and
`sdim._regions` finds the target and words the error.

Ctrl+C ends the walk, which looks for signals every few milliseconds. When the sets outgrow their memory, they move to a larger
place, and that isn't interrupted. Most of it is the filling of the new memory with zeros. With 3 GB of sets it took 2 seconds.
