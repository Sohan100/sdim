# Flows on the circuit object

`native/src/flows.cpp` answers `has_flow`, `has_all_flows`, `flow_generators` and `solve_flow_measurements` of `sdim._flows`. Each of
its functions gives None for a circuit or a flow that it doesn't cover, one that raises an error included, and `sdim._flows` answers
then. Results are equal, the order of the generators included.

`Backwards` carries a state from the end of the circuit to its start. Noise, TICKs, detectors and observables are passed over. The
gates and their phases are those of `_one_qudit` and `_two_qudit` in Python.

## Given flows

The state starts with the outputs. A record that a flow names adds its operator at the measurement. A flow fails when its Pauli
doesn't commute with a measurement or a reset, or when it isn't its input at the start. The walk ends at the first failure, since
only the answer for all flows together is asked for. At q = 2 a flow is one bit in the words of each qudit. At other q each qudit has a
list of the flows that act on it.

The rounds of a loop are jumped over when the Paulis are again what they were some rounds ago and no flow names a record in the
rounds ahead. Those rounds add the same phases each time.

## Generators

The state starts with the X and Z of each qudit. A measurement adds a row for its record. A measurement or reset that doesn't
commute with some rows removes one of them and multiplies the others by a power of it. It removes the shortest, and of equally
short ones the one with the lowest number. Python follows the same rule.

Rows with the same product at the current place are one group, which holds the product and a phase once. A check that is measured
in every round has one row for each record, and all of them are carried through the gates as one. Groups are compared after a reset
and for a new row, which is where such rows become equal.

## Records for given Paulis

The generators are reduced against each other, short ones first, so that each has a first factor of its own. A flow is then divided by
the generators until no Pauli is left. The records that remain, negated, are the answer.
