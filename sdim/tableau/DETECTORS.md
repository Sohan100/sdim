# Detectors that nobody wrote down

Status: `sdim/_fixed_records.py`, internal. `FixedRecords(circuit)` is the basis and `missing_detectors(circuit)` the part that a circuit does not declare.

A detector is a combination of records $\sum_r a_r m_r$ that has the same value mod $q$ in every noiseless shot. We want a basis of all of them for a circuit, at every prime $q$, in which each detector is local in time.

## What Stim has

`stim.Circuit.missing_detectors(unknown_input=False)` returns `DETECTOR` lines that complete those of a circuit. Its documentation says that it finds uncovered degrees of freedom and is not meant for finding the detectors of a circuit, because the result is not optimized to have low weight or to be matchable. It is for qubits.

## What we add

One run with symbols (see [SYMBOLIC.md](SYMBOLIC.md)) writes each record as an affine form in the random outcomes. Each symbol is itself a record. So every record that is not random gives one relation, and these are a basis of all relations. We make them local as follows:

1. We add `M_X` and `M` behind every $|0\rangle$ that the circuit prepares, at the start and in each `RESET`. The outcome of that `M` is a known digit with a time. The `RESET` itself stays, so that the `M_X` never measures a qudit that is entangled with others.
2. We run the circuit once with symbols and take the relation of each record that is not random. Relations end at different records.
3. We go through them in the order of time. While an earlier relation starts at the same record or digit, we subtract the multiple of it that cancels this start. At the end all starts differ too, so no combination of relations has a shorter span than its longest member. This is the minimal span form of a linear code [1].
4. We drop the known digits and take the constants from the original circuit.

Step 1 matters. Without it the $Z$ checks of a memory that starts in $|0\rangle$ are detectors on their own in every round, and each of them reacts to every earlier error. With it we get the differences between two rounds.

## What it finds

The tests compare it with a linear solve over sampled records, on repetition, surface and color codes, random stabilizer rounds and random circuits with resets, feedback and repeated records, at $q=2,3,5,7$. At $q=2$ `missing_detectors` spans the same space as the method in Stim, with known and with unknown input. We also ran it on rotated surface code memories and compared with the detectors that our generator writes. A match means the same records with the same coefficients, up to a factor.

| $d$ | $q$ | relations | written detectors | found among ours |
|---|---|---|---|---|
| 3 | 2, 3, 5 | 25 | 24 | 24 |
| 5 | 2, 3, 5 | 121 | 120 | 120 |
| 11 | 2, 3, 5 | 1,321 | 1,320 | 1,320 |

At $q=2$ `missing_detectors` takes 31 ms at $d=11$ and 0.27 s at $d=21$ (9,681 records), where the method in Stim takes 104 ms and 3.1 s. At $d=5$ it takes 5.4 ms and Stim 2.2 ms.

The one relation left over is the logical observable, times checks of the first and the last round. We cannot tell an observable from a detector by the records alone. A user has to name it, or we report the relation with the longest span.

## Limits

* A short span is not the same as few records. On codes where checks are not measured in every round, or where many checks share a time, the basis can have heavier detectors than one written by hand.
* The form depends on the order of the records within a round.

## Next step

A second pass could lower the number of records among relations of about the same span.

## References

1. F. R. Kschischang and V. Sorokine, "On the trellis structure of block codes", IEEE Transactions on Information Theory 41, 1924 (1995).
