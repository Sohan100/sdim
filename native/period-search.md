# Finding loops in circuits written without REPEAT

`sdim._periods.find_periods` returns the rows of a circuit that are one body written several times.
It is internal. `native/src/periods.cpp` is a screen in front of it: it says in one pass whether
there can be a loop at all. Only the Python search reports loops. It compares every row before it
does, so a loop it returns is right.

A LOGICAL_OBSERVABLE is never in a loop body. Circuits below 1,000 rows (10,000 without
`sdim._native`) aren't searched, since a folded error model takes about as long as the written-out
one there.

## Time where a circuit has no loop

The time of the search as a share of `DetectorErrorModel.from_circuit`. The limit we set is 5 %.
Measured on a 4-core cloud container, Python 3.13, NumPy 2.5.3, Numba 0.68.1.

With `sdim._native`, 24 circuits from 500 to 324,000 rows (random circuits with and without
detectors, surface codes with extra random gates, and surface codes where every probability
differs) took 0.9 to 4.5 %, apart from one. A random circuit with detectors and 100,000 rows took
6.1 %.

Without `sdim._native`, on 10,000 to 324,000 rows:

| Circuit | Rows | Search | Error model | Share |
|---|---|---|---|---|
| random with detectors | 10,000 | 2.2 ms | 28.8 ms | 7.7 % |
| random with detectors | 100,000 | 17.0 ms | 277 ms | 6.1 % |
| surface d = 11, r = 11, extra gates | 18,305 | 3.7 ms | 66 ms | 5.7 % |
| surface d = 11, r = 11, own probabilities | 18,161 | 4.0 ms | 67 ms | 5.9 % |
| surface d = 5, r = 100, extra gates | 31,572 | 6.6 ms | 121 ms | 5.4 % |
| surface d = 11, r = 200, extra gates | 324,134 | 52 ms | 1.42 s | 3.7 % |
| surface d = 11, r = 200, own probabilities | 321,884 | 60 ms | 1.36 s | 4.4 % |

## Loops it misses

A loop must leave out at least an eighth of the rows around it, and at least 8. Against a brute
force over every period length, on Stim's repetition and surface codes (d = 3 and 5, 6 to 30
rounds, 120 circuits for each number of changed lines), it missed 0 of 120, 0 of 174, 1 of 204 and
0 of 206 such stretches with 0 to 3 lines changed.

Without `sdim._native`, where no noise row of a sample equals the row one period later, the search
stops before it compares rows one by one. A loop in a small part of such a circuit can be missed.
