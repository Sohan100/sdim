# Detectors that nobody wrote down

Status: a proposal with a working prototype. sdim has no function for it yet.

A detector is a combination of records $\sum_r a_r m_r$ that has the same value mod $q$ in every noiseless shot. We want a basis of all of them for a circuit, at every prime $q$, in which each detector is local in time.

## What Stim has

`stim.Circuit.missing_detectors(unknown_input=False)` returns `DETECTOR` lines that complete those of a circuit. Its documentation says that it finds uncovered degrees of freedom and is not meant for finding the detectors of a circuit, because the result is not optimized to have low weight or to be matchable. It is for qubits.

## What we would add

One run with symbols (see [SYMBOLIC.md](SYMBOLIC.md)) writes each record as an affine form in the random outcomes. Each symbol is itself a record. So every record that is not random gives one relation, and these are a basis of all relations. We make them local as follows:

1. We put `M_X` and `M` on a qudit wherever a $|0\rangle$ is prepared, at the start and at each `RESET`. The outcome of that `M` is a known digit with a time.
2. We run the circuit once with symbols and take the relation of each record that is not random. Relations end at different records.
3. We go through them in the order of time. While an earlier relation starts at the same record or digit, we subtract the multiple of it that cancels this start. At the end all starts differ too, so no combination of relations has a shorter span than its longest member. This is the minimal span form of a linear code [1].
4. We drop the known digits and take the constants from the original circuit.

Step 1 matters. Without it the $Z$ checks of a memory that starts in $|0\rangle$ are detectors on their own in every round, and each of them reacts to every earlier error. With it we get the differences between two rounds.

## What the prototype finds

We ran it on rotated surface code memories and compared with the detectors that our generator writes. A match means the same records with the same coefficients, up to a factor.

| $d$ | $q$ | relations | written detectors | found among ours | time after the run |
|---|---|---|---|---|---|
| 3 | 2, 3, 5 | 25 | 24 | 24 | 0.2 ms |
| 5 | 2, 3, 5 | 121 | 120 | 120 | 0.6 ms |
| 11 | 2, 3, 5 | 1,321 | 1,320 | 1,320 | 11 to 16 ms |

The one relation left over is the logical observable, times checks of the first and the last round. We cannot tell an observable from a detector by the records alone. A user has to name it, or we report the relation with the longest span.

## Limits

* A short span is not the same as few records. On codes where checks are not measured in every round, or where many checks share a time, the basis can have heavier detectors than one written by hand. We have tested surface codes only.
* The form depends on the order of the records within a round.

## Next steps

1. A function that returns the basis for a circuit, and one that returns only what the declared detectors and observables do not cover. The second should span the same space as `missing_detectors` at $q=2$, which gives a test.
2. Tests on color codes, on circuits with feedback and on random circuits at every prime.
3. A second pass that lowers the number of records among relations of about the same span.

## References

1. F. R. Kschischang and V. Sorokine, "On the trellis structure of block codes", IEEE Transactions on Information Theory 41, 1924 (1995).
