# Matched timings on 13 SDIM circuits

Two adaptive comparisons of SDIM source tree `f95619ee` against revision `7cc27865` each covered 140 circuits and three stages. The candidate took over 5% longer in nine cells in the earlier sweep and four different cells in the later sweep. Each affected cell belonged to a different circuit. We reran all three stages on each of those 13 circuits.

## Results

Neither run reproduced a warm slowdown over 5% among the 13 originally selected cells. Across all 39 cells, no first-call or warm result exceeded the threshold in both execution orders on both runs.

| Scope | Run A faster | Run B faster | Run A over 5% | Run B over 5% | Pooled faster |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original 13, warm | 9 | 8 | 0 | 0 | 10 |
| All 39, warm | 25 | 23 | 0 | 1 | 27 |
| Original 13, first call | 4 | 7 | 1 | 1 | 6 |
| All 39, first call | 22 | 26 | 3 | 3 | 26 |

The largest pooled warm slowdown was 5.45% in the size-nine repetition circuit with dimension 5 and depolarizing noise at 0.01. Frame sampling took 2.58% longer in run A and 8.42% longer in run B. The original selection for that circuit was measurement sampling.

The first DEM call on the size-nine repetition circuit with dimension 2,147,483,629 and biased noise at 0.001 took 7.97% and 5.86% longer. Only one execution order exceeded 5% in each run. The slower order changed between the two runs.

## Replay

Run `python3 -IB verify.py` from this directory with Python 3.11 or later. The script uses only the standard library. It reselects the cases from the adaptive timings, checks both run orders and the common batch size, recomputes the three result tables from the individual times, and compares the exported file checksums. It runs no simulation.

## Trial design

The two matched runs used separate allocations and identical settings. Each covered 39 circuit and stage combinations. Every circuit had four pairs per run. Each side of a pair used a fresh single-core process. Frame sampling, DEM sampling and measurement sampling ran in that order with unpacked outputs. The environment used Python 3.13.16 and NumPy 2.5.5, with AVX2 and one thread.

The candidate and base used a common batch for each stage. That batch was the larger of the two recorded in the later adaptive sweep. We set the timer's ceiling to that batch and used a target that could not be reached within the process deadline. The archived timing function kept its normal output lifetime. Each stage began with a 16-shot call, then the batch grew by a factor of 16 up to the ceiling. We recorded five warm repeats at the ceiling.

The order column in [pairs.csv](pairs.csv) shows which version ran first. AB runs the base first and BA runs the candidate first. Each run uses AB, BA, AB, BA. The two run labels A and B identify independent allocations. Each allocation includes both orders.

## Interpreting the results

- [adaptive-a.csv](adaptive-a.csv) and [adaptive-b.csv](adaptive-b.csv) provide both 420-cell selections. The `qudits` sweep ran the candidate first, then the `before` sweep ran the base. A cell qualified when the candidate's median seconds per shot exceeded 1.05 times the base median.
- [pairs.csv](pairs.csv) contains 312 observations, one row per pair, stage, circuit and run. First-call times are seconds per 16-shot call. Each warm value is seconds per shot.
- [by-run.csv](by-run.csv) gives timings by cell, metric and run. Base and candidate times are medians in nanoseconds per shot for warm samples and nanoseconds per call for first calls. Delta is the median of the paired differences. Ratio is the median of candidate time divided by base time within each pair. Lower is faster. AB and BA are ratios for their respective orders.
- [cells.csv](cells.csv) gives the per-run and pooled ratios. The `selected_in` column identifies the adaptive sweep where the threshold was crossed. It is empty for companion stages. A cell counts as `replicated_slower` when the overall median ratio and both order medians exceed 1.05 in each of the two matched runs. This rule is applied separately to first-call and warm timings.
- [summary.csv](summary.csv) reports counts for all cells, the 13 originally selected cells, and each stage. Pooled figures combine eight pairs per cell for description. They do not determine replication.

The matched trials diagnose changes at equal batch sizes. The adaptive release gate retains its original results. The timing export excludes simulated outputs, their fingerprints and system identifiers. It cannot independently validate sample values.
