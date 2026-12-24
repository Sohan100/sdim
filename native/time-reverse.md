# Time reversal on the circuit object

`native/src/time_reverse.cpp` answers `time_reversed_for_flows` of `sdim._time_reverse`. It gives None for a circuit or a flow that it
doesn't cover, one that raises an error included, and Python answers then. The circuits and flows are equal, with the names and
the parameters of every instruction.

It reads a circuit object and the store that has the same operations. The gates, records and sums come from the object. The names and
parameters of noise come from the store, since the object doesn't keep all of them, such as `prob=0` as an int. Parameters that somebody can
change, such as a table, are copied. The noise instructions of the reverse are new objects. In Python they are those of the circuit.

One walk goes from the end of the circuit to its start. For each qudit it has a list of the detectors, observables and flows with a
Pauli there, by rising number. A detector adds its terms to the records in front of it, and the measurement of a record takes them
out. The rules for measurements and resets are those of the Python function.

The reverse goes into the store of a new circuit. Neighbours with one gate are one row. The detectors and observables stand at the
end, so their records are counted when the walk is done.

A loop without detectors in it can stay a loop. When all Paulis are again what they were some rounds ago, and neither a record was
needed since then nor one is needed ahead, the rounds in between are written once with a number of repetitions. A loop with
detectors is written out, since the reverse has all of its detectors behind it.

The coefficients that a detector has for one record are added up before the measurement is reversed. A record whose coefficients
cancel isn't needed afterwards, but the detector has named it, so its measurement can still become a reset. Stim does the same.
`from_stim` cancels such terms while it reads the text, so a circuit from there doesn't name the record any more. Its reverse is
right, but can have one more measurement where Stim has a reset.
