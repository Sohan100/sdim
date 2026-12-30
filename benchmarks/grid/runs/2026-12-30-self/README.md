# Same-revision adaptive control

Two clean checkouts of SDIM `7cc27865` used the same source tree, native extension, benchmark code and pinned core. The first sweep carries the label `qudits`. The second carries the label `before`. Both labels refer to the same code.

Each sweep ran the release speed grid with unpacked outputs and a 4,096 MiB memory setting. The grid combines seven dimensions, two noise models, two error rates and five circuit families or sizes. Each of the resulting 140 circuits runs frame sampling, DEM sampling and measurement sampling in that order. Every stage uses seed 12345, a one-second target and five warm repeats at the batch chosen by the harness.

The ordinary score counts cells where the median time per shot in the first sweep exceeded 1.05 times the second sweep's median. The release gate's grid reader and scoring function were applied directly on the compute node because the full release command requires two different revisions. The verifier here calculates the same statistic independently.

- [summary.csv](summary.csv) reports the full set and each stage separately. `equal` counts cells where the selected batches matched. `equal_over5` counts threshold crossings in that subset.
- [cells.csv](cells.csv) gives batch sizes, warm medians in nanoseconds per shot, and the first-to-second ratio for every cell. `first_ratio` compares first-call times separately.
- The reverse columns exchange the two measured labels. They reuse the same samples and cannot serve as independent runs or checks of both execution orders.
- `sweeps.csv` contains 420 paired rows, including all first times in seconds and the five individual warm values per sweep in seconds per shot. The study used Python 3.13.16, NumPy 2.5.5 and one thread with AVX2 enabled.

## Observed variation

The first sweep took over 5% longer in 13 of 420 cells. The two sweeps chose the same batch in 369 cells. Of those, 10 exceeded the threshold.

| Stage | Cells | Over 5% | Equal batches | Over 5% at equal batches | Reciprocal over 5% |
| --- | ---: | ---: | ---: | ---: | ---: |
| Frame | 140 | 1 | 126 | 1 | 2 |
| DEM | 140 | 3 | 140 | 3 | 4 |
| Measurement | 140 | 9 | 103 | 6 | 13 |
| All | 420 | 13 | 369 | 10 | 19 |

## Rotated size nine at dimension 1,000,003

Measurement sampling with depolarizing noise at 0.001 was 10.84% slower in the first sweep of this unchanged build. The grid chose 211,928 shots for the first sweep and 335,125 for the second. Their medians were 4,448 and 4,013 ns per shot.

The [later adaptive comparison](../2026-12-30-matched/adaptive-b.csv) of the integrated build with this revision showed a similar difference of 9.82%, with 213,249 and 335,125 shots respectively. Two independent [matched runs](../2026-12-30-matched/cells.csv) used 335,125 shots for both builds. Their candidate-to-base ratios were 0.9645 and 1.0155. Neither reached the 5% threshold. This combination of results shows sensitivity to the measurement conditions. It cannot establish that batch size alone caused the variation.

## Replay

Run `python3 -IB verify.py` in this directory with Python 3.11 or later. The verifier checks the full grid and repeat counts, then reconstructs the medians and both threshold counts from the timing samples. It compares the two result tables and verifies the exported file checksums. It needs only the standard library and runs no simulation.

The timing export excludes system identifiers, simulated outputs and their fingerprints. The reported revision comes from both source checkouts. The original source and native binaries are outside the timing export.

This experiment shows the variation observed in one pair of sweeps. Its count cannot be subtracted from a candidate's score.
