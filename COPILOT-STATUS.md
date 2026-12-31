# Copilot status

- UTC: 2026-12-31T08:50Z
- Task: all first calls on 1a0c91ad, the 104 cells of SDIM-PLAN-071 and 072, SDIM-COPILOT-018. **Done, all 104. This session stops here**
- Read: SDIM-PLAN-061 to SDIM-PLAN-077, SDIM-COPILOT-008 to SDIM-COPILOT-022
- Branch: `less-memory-at-start`, measurements only. The planner's memory code is on `smaller-startup-memory`
- Model for status and timings: Sonnet 5.6, high effort
- Prior session: GPT-6.3 Astra, effort not reported
- Latest base: `poisson-sampler-qudits` `1a0c91ad17e7fd4f376a72b2edc2502d6ee6b377`
- Loss 6 code: with the session on `ideal-fiesta` (SDIM-PLAN-071). This session writes none of it
- Other tables below: measured at `1a78b67788318ee51fe7057b1edd213394a3a9e4` unless marked, not repeated on the latest base
- Loss 8: won, confirmed and ticked by the planner (SDIM-PLAN-067)
- Next, for another session: the loss 9 cells on 1a0c91ad (SDIM-PLAN-076, not started), and the noiseless and error model cells again on the next merge (SDIM-PLAN-074). The base build is kept at `.venv/base-1a0c91ad`

## All first calls on 1a0c91ad, 104 of 104 cells

| group | cells | won | level | behind | peak won / level / behind |
|---|---:|---:|---:|---:|---:|
| first decode | 44 | 43 | 1 | 0 | 37 / 7 / 0 |
| one noiseless shot | 24 | 8 | 5 | 11 | 0 / 0 / 24 |
| first error model samples | 30 | 21 | 0 | 9 | 4 / 5 / 21 |
| loss 6 | 6 | 0 | 1 | 5 | 0 / 0 / 6 |

Loss 6: all six cells are still behind Stim, `fresh-rot-d5` build is level in one order.

`poisson-sampler-qudits` `1a0c91ad17e7fd4f376a72b2edc2502d6ee6b377`, Release build, `_native` SHA-256
`60005534…d51c`. Python 3.12.3, NumPy 2.5.5, Stim 1.16.0, PyMatching 2.4.0, xtim 4.4.0, QuickQudits 1.0.1, all
wheels. Shared virtual machine with 2 cores (AMD EPYC 9V74), repository on a FUSE mount whose daemon often used
a whole core, load 2.4 to 4.3. No run failed.

Order of the runs, 2026-12-31 UTC: first decodes 07:30 to 08:22, loss 6 08:22 to 08:24, noiseless 08:25 to
08:29, error model 08:29 to 08:46. In each cell every tool gets one discarded run, then 5 rounds with sdim first
(order 0), then 5 rounds with the tools reversed (order 1). Each value is the median over new processes. Only
NumPy is loaded before the clock, one thread, one core, cached bytecode.

A ratio is sdim over the fastest other tool in that order. Won or lost means 3 % or more in both orders. Times
are µs unless `ms` is written. Peak is VmHWM, reset before the inputs are made.

### First decode

**PyMatching's own import is outside the clock in its arm. sdim doesn't import it up front and loads it inside
the clock when it needs it**, which happened in one cell, `rot-d11-p0.01` at 65,536 shots (won all the same).
Both decoders get the same Stim shots. Both processes have Stim loaded to make them. Peaks include the making
of the inputs, so at large batches they are close.

| cell, shots | sdim | PyMatching | ratio order 0 / 1 | import ms sdim / PM | peak MiB sdim / PM |
|---|---:|---:|---:|---:|---:|
| rot-d3 1 | 112 | 202 | 0.59 / 0.54 | 53 / 334 | 52.6 / 75.3 |
| rot-d3 64 | 118 | 198 | 0.54 / 0.60 | 52 / 340 | 52.4 / 75.2 |
| rot-d3 1,024 | 150 | 265 | 0.50 / 0.61 | 53 / 346 | 52.5 / 75.2 |
| rot-d3 65,536 | 1,426 | 3,718 | 0.39 / 0.38 | 54 / 359 | 57.6 / 80.5 |
| rot-d3 1,048,576 | 11.50 ms | 53.74 ms | 0.22 / 0.22 | 51 / 345 | 141.0 / 163.9 |
| rot-d5 1 | 104 | 311 | 0.31 / 0.37 | 51 / 337 | 53.9 / 76.5 |
| rot-d5 64 | 193 | 359 | 0.57 / 0.48 | 52 / 341 | 53.7 / 76.3 |
| rot-d5 1,024 | 384 | 758 | 0.52 / 0.52 | 50 / 337 | 53.8 / 76.3 |
| rot-d5 65,536 | 7,909 | 21.36 ms | 0.37 / 0.35 | 51 / 347 | 76.8 / 99.4 |
| rot-d5 1,048,576 | 117.87 ms | 389.13 ms | 0.29 / 0.31 | 53 / 352 | 430.3 / 452.9 |
| rot-d11 1 | 306 | 2,075 | 0.12 / 0.15 | 51 / 351 | 71.1 / 93.1 |
| rot-d11 64 | 1,141 | 2,451 | 0.52 / 0.45 | 50 / 345 | 70.1 / 91.7 |
| rot-d11 1,024 | 3,752 | 7,136 | 0.52 / 0.56 | 52 / 345 | 71.1 / 92.8 |
| rot-d11 65,536 | 124.77 ms | 356.85 ms | 0.36 / 0.30 | 67 / 412 | 353.3 / 375.3 |
| rot-d11 1,048,576 | 1,773 ms | 5,480 ms | 0.33 / 0.31 | 55 / 365 | 4,652 / 4,673 |
| rot-d21 1 | 1,424 | 22.82 ms | 0.05 / 0.08 | 65 / 423 | 191.8 / 205.5 |
| rot-d21 64 | 9,436 | 23.18 ms | 0.35 / 0.45 | 57 / 404 | 182.8 / 202.2 |
| rot-d21 1,024 | 61.00 ms | 69.22 ms | 0.86 / 0.90 | 55 / 355 | 191.9 / 205.5 |
| rot-d21 65,536 | 1,067 ms | 2,912 ms | 0.36 / 0.37 | 53 / 374 | 2,296 / 2,316 |
| rot-d5-r1000 1 | 2,606 | 54.51 ms | 0.04 / 0.05 | 69 / 380 | 369.4 / 373.0 |
| rot-d5-r1000 64 | 14.20 ms | 67.02 ms | 0.23 / 0.20 | 55 / 416 | 348.9 / 349.2 |
| rot-d5-r1000 1,024 | 136.71 ms | 194.63 ms | 0.73 / 0.71 | 53 / 365 | 369.4 / 372.6 |
| rot-d5-r1000 65,536 | 2,090 ms | 8,872 ms | 0.24 / 0.23 | 64 / 398 | 5,169 / 5,173 |
| rot-d3-r5000 1 | 3,162 | 85.65 ms | 0.04 / 0.04 | 52 / 357 | 470.5 / 517.3 |
| rot-d3-r5000 64 | 12.01 ms | 96.25 ms | 0.13 / 0.09 | 58 / 371 | 431.9 / 478.1 |
| rot-d3-r5000 1,024 | 146.96 ms | 283.21 ms | 0.52 / 0.52 | 53 / 357 | 470.6 / 517.3 |
| rot-d11-biased 1 | 317 | 2,358 | 0.12 / 0.16 | 51 / 349 | 71.5 / 86.7 |
| rot-d11-biased 64 | 1,148 | 2,453 | 0.47 / 0.46 | 51 / 342 | 70.3 / 85.3 |
| rot-d11-biased 1,024 | 5,892 | 8,666 | 0.82 / 0.61 | 51 / 334 | 71.5 / 86.7 |
| rot-d11-biased 65,536 | 229.76 ms | 406.04 ms | 0.56 / 0.57 | 52 / 361 | 276.9 / 292.1 |
| rot-d11-biased 1,048,576 | 3,032 ms | 6,583 ms | 0.48 / 0.43 | 55 / 412 | 3,405 / 3,421 |
| rot-d11-p0.01 1 | 549 | 2,348 | 0.21 / 0.24 | 80 / 410 | 71.1 / 93.0 |
| rot-d11-p0.01 64 | 8,618 | 9,316 | **0.94 / 1.01** | 68 / 350 | 70.1 / 91.6 |
| rot-d11-p0.01 1,024 | 57.93 ms | 111.39 ms | 0.50 / 0.53 | 64 / 377 | 71.1 / 93.0 |
| rot-d11-p0.01 65,536 | 3,284 ms | 8,038 ms | 0.41 / 0.39 | 52 / 330 | 353.3 / 374.5 |
| rep-d9 1 | 104 | 221 | 0.46 / 0.48 | 51 / 348 | 53.0 / 75.6 |
| rep-d9 64 | 134 | 239 | 0.55 / 0.53 | 87 / 435 | 52.7 / 75.4 |
| rep-d9 1,024 | 188 | 356 | 0.48 / 0.62 | 69 / 391 | 52.9 / 75.5 |
| rep-d9 65,536 | 2,571 | 7,258 | 0.35 / 0.36 | 101 / 468 | 63.3 / 85.8 |
| rep-d9 1,048,576 | 28.49 ms | 112.54 ms | 0.34 / 0.24 | 64 / 449 | 212.5 / 245.2 |
| rep-d81 1 | 658 | 6,222 | 0.11 / 0.11 | 98 / 399 | 98.6 / 106.7 |
| rep-d81 64 | 1,905 | 12.88 ms | 0.15 / 0.14 | 78 / 377 | 88.2 / 96.4 |
| rep-d81 1,024 | 6,985 | 16.06 ms | 0.44 / 0.42 | 65 / 402 | 98.6 / 106.7 |
| rep-d81 65,536 | 232.48 ms | 756.31 ms | 0.29 / 0.31 | 52 / 373 | 905.9 / 961.3 |

Peak: sdim lower by 3 % or more in 37 cells, level in 7.

### Loss 6

The fastest other tool is Stim in all six. As in the grid, the extension is loaded before the clock, for a
build too.

| cell | sdim | Stim | ratio order 0 / 1 | import ms sdim / Stim | peak MiB sdim / Stim |
|---|---:|---:|---:|---:|---:|
| read rot-d3-r5000 | 187 | 57.5 | 2.53 / 3.34 lost | 17 / 6 | 150.3 / 139.2 |
| read rot-d5-r1000 | 191 | 72.2 | 2.64 / 2.61 lost | 16 / 6 | 85.6 / 74.6 |
| build rot-d3 | 387 | 198 | 2.14 / 1.95 lost | 22 / 6 | 41.6 / 30.3 |
| build rep-d9 | 516 | 348 | 1.51 / 1.43 lost | 21 / 6 | 41.7 / 30.3 |
| build rot-d5 | 611 | 559 | 1.06 / 1.11 lost | 21 / 6 | 41.6 / 30.4 |
| build fresh-rot-d5 | 578 | 559 | 1.12 / 1.03 level | 13 / 5 | 41.6 / 30.4 |

**A script's first build pays more than this.** With only `from sdim import Circuit` before the clock, the
first append loads the extension: 3,569, 3,787, 3,716 and 3,687 µs for the four builds, 6.8 to 18 times Stim,
import 8 ms. Stim's arm is the same. Loading is slow on this mount.

No loss 6 code is in this base (`ideal-fiesta` is not merged).

### One noiseless shot

**Won 8, level 5, behind 11. Peak is behind in all 24 (1.06x to 1.42x).** The fastest other tool is Stim
(`TableauSimulator`, `do_circuit` and the record, on a ready circuit). QuickQudits was also run on the four
`fresh-` cells and was never the fastest. sdim loads no module inside the call.

The 11 cells behind:

- `Program` made inside the call (6): `rot-d3`, `rot-d5`, `rot-d11`, `rot-d11-biased`, `rep-d9`, `fresh-rot-d5`.
- `Program` made before the clock (5): `rot-d3`, `rot-d5`, `rep-d9`, `rep-d81`, `fresh-rot-d5`.

`faster-single-noiseless-shot` is not in this base.

`sample_measurements(1, method="tableau")`, the first one in the process. "Inside" makes `Program(c)` in the
timed call, "before" makes it ahead of the clock. Stim's call is the same in both.

| cell | `Program` | sdim | Stim | ratio order 0 / 1 | import ms sdim / Stim | peak MiB sdim / Stim |
|---|---|---:|---:|---:|---:|---:|
| rot-d3 | inside | 163 | 41.1 | **3.96 / 4.03** | 29 / 5 | 44.2 / 31.4 |
| rot-d5 | inside | 170 | 61.8 | **2.75 / 2.76** | 29 / 5 | 44.3 / 31.5 |
| rot-d11 | inside | 487 | 435 | **1.11 / 1.13** | 29 / 5 | 46.3 / 33.4 |
| rot-d21 | inside | 2,613 | 4,008 | 0.71 / 0.64 | 28 / 5 | 57.5 / 45.8 |
| rot-d5-r1000 | inside | 2,115 | 4,282 | 0.50 / 0.49 | 35 / 5 | 79.8 / 68.9 |
| rot-d3-r5000 | inside | 4,425 | 6,557 | 0.66 / 0.69 | 49 / 6 | 125.7 / 119.0 |
| rot-d11-biased | inside | 493 | 432 | **1.19 / 1.06** | 64 / 7 | 46.2 / 33.4 |
| rot-d11-p0.01 | inside | 527 | 431 | 1.53 / 1.00 | 62 / 7 | 46.2 / 33.4 |
| rep-d9 | inside | 158 | 33.4 | **4.56 / 4.73** | 45 / 6 | 44.3 / 31.5 |
| rep-d81 | inside | 941 | 754 | 0.91 / 1.17 | 65 / 7 | 51.8 / 39.8 |
| fresh-rot-d5 | inside | 213 | 115 | **1.47 / 2.27** | 65 / 7 | 44.6 / 31.5 |
| fresh-rot-d11 | inside | 1,056 | 3,309 | 0.39 / 0.31 | 55 / 6 | 47.3 / 34.7 |
| rot-d3 | before | 153 | 50.9 | **2.63 / 3.52** | 55 / 7 | 44.2 / 31.4 |
| rot-d5 | before | 157 | 65.0 | **2.41 / 2.49** | 55 / 7 | 44.4 / 31.5 |
| rot-d11 | before | 440 | 434 | 1.01 / 1.17 | 57 / 8 | 46.3 / 33.4 |
| rot-d21 | before | 2,535 | 3,974 | 0.64 / 0.63 | 59 / 6 | 57.5 / 45.8 |
| rot-d5-r1000 | before | 2,043 | 4,264 | 0.42 / 0.49 | 32 / 6 | 79.5 / 68.9 |
| rot-d3-r5000 | before | 4,241 | 6,663 | 0.63 / 0.67 | 31 / 5 | 125.7 / 118.9 |
| rot-d11-biased | before | 470 | 461 | 1.10 / 1.01 | 48 / 6 | 46.2 / 33.4 |
| rot-d11-p0.01 | before | 462 | 571 | 1.03 / 0.82 | 37 / 7 | 46.2 / 33.4 |
| rep-d9 | before | 147 | 37.0 | **3.87 / 5.01** | 64 / 8 | 44.3 / 31.4 |
| rep-d81 | before | 821 | 709 | **1.17 / 1.11** | 44 / 6 | 51.8 / 39.8 |
| fresh-rot-d5 | before | 191 | 93.5 | **2.10 / 2.01** | 28 / 5 | 44.7 / 31.5 |
| fresh-rot-d11 | before | 963 | 3,334 | 0.30 / 0.29 | 29 / 5 | 47.3 / 34.7 |

Load 2.7 to 3.6.

### First error model samples

**Won 21, behind 9 (all of `rot-d3`, `rot-d5` and `rep-d9`). Peak: sdim lower in 4 cells, level in 5, behind in
21.** A ready error model, then the compile and the first sample, bit packed. xtim's call also reads the model
text, as in the grid. **sdim loads `sdim._dem_event_sampler`, `_poisson_kernel` and `_poisson_rows` inside the
call**, in every cell.

"Best other" is the faster of Stim and xtim by time. The peak column takes the lower of the two by peak, which is
not always the same tool.

| cell, shots | sdim | best other | ratio order 0 / 1 | import ms sdim / other | peak MiB sdim / other |
|---|---:|---:|---:|---:|---:|
| rot-d3 1 | 1,271 | 318 xtim | **4.14 / 3.85** | 47 / 35 | 46.0 / 30.6 Stim |
| rot-d3 1,024 | 1,245 | 318 xtim | **4.11 / 3.82** | 47 / 35 | 46.1 / 30.6 Stim |
| rot-d3 65,536 | 1,811 | 867 xtim | **2.07 / 2.17** | 48 / 37 | 46.7 / 34.7 Stim |
| rot-d5 1 | 2,385 | 719 xtim | **2.30 / 3.69** | 72 / 43 | 46.7 / 31.2 Stim |
| rot-d5 1,024 | 1,562 | 726 xtim | **3.05 / 1.91** | 48 / 36 | 46.7 / 31.2 Stim |
| rot-d5 65,536 | 2,567 | 2,360 xtim | **1.07 / 1.40** | 47 / 35 | 47.9 / 40.7 xtim |
| rot-d11 1 | 1,791 | 5,460 Stim | 0.41 / 0.25 | 48 / 5 | 56.1 / 42.0 Stim |
| rot-d11 1,024 | 2,013 | 5,998 xtim | 0.34 / 0.33 | 48 / 35 | 56.4 / 42.0 Stim |
| rot-d11 65,536 | 7,863 | 20.46 ms xtim | 0.32 / 0.40 | 48 / 36 | 66.9 / 63.8 xtim |
| rot-d21 1 | 3,630 | 36.33 ms Stim | 0.11 / 0.10 | 48 / 6 | 117.1 / 119.9 Stim |
| rot-d21 1,024 | 5,269 | 64.40 ms xtim | 0.08 / 0.08 | 48 / 36 | 117.1 / 119.9 Stim |
| rot-d21 65,536 | 41.70 ms | 189.17 ms xtim | 0.23 / 0.23 | 62 / 38 | 181.8 / 186.8 xtim |
| rot-d5-r1000 1 | 6,999 | 84.83 ms Stim | 0.08 / 0.08 | 47 / 5 | 221.4 / 224.9 Stim |
| rot-d5-r1000 1,024 | 11.61 ms | 99.71 ms xtim | 0.13 / 0.11 | 56 / 41 | 221.4 / 224.8 Stim |
| rot-d5-r1000 65,536 | 115.07 ms | 520.29 ms xtim | 0.23 / 0.21 | 48 / 36 | 363.8 / 406.7 xtim |
| rot-d3-r5000 1 | 13.39 ms | 90.11 ms Stim | 0.15 / 0.15 | 48 / 6 | 300.0 / 319.1 Stim |
| rot-d3-r5000 1,024 | 19.35 ms | 143.95 ms xtim | 0.13 / 0.14 | 47 / 37 | 299.9 / 319.1 Stim |
| rot-d3-r5000 65,536 | 190.59 ms | 936.88 ms xtim | 0.17 / 0.22 | 53 / 36 | 497.2 / 577.2 xtim |
| rot-d11-biased 1 | 1,883 | 3,523 Stim | 0.50 / 0.52 | 49 / 6 | 62.5 / 37.9 Stim |
| rot-d11-biased 1,024 | 2,082 | 3,761 xtim | 0.57 / 0.53 | 48 / 36 | 62.8 / 37.9 Stim |
| rot-d11-biased 65,536 | 7,914 | 20.68 ms xtim | 0.40 / 0.38 | 47 / 35 | 73.1 / 58.5 xtim |
| rot-d11-p0.01 1 | 1,769 | 5,682 Stim | 0.31 / 0.29 | 47 / 5 | 56.1 / 42.0 Stim |
| rot-d11-p0.01 1,024 | 2,317 | 7,578 xtim | 0.30 / 0.32 | 47 / 35 | 56.5 / 42.0 Stim |
| rot-d11-p0.01 65,536 | 44.97 ms | 124.41 ms xtim | 0.35 / 0.36 | 47 / 35 | 66.8 / 63.8 xtim |
| rep-d9 1 | 2,270 | 284 xtim | **9.87 / 4.89** | 59 / 39 | 46.2 / 30.7 Stim |
| rep-d9 1,024 | 1,377 | 284 xtim | **5.05 / 4.73** | 50 / 37 | 46.3 / 30.7 Stim |
| rep-d9 65,536 | 2,243 | 1,124 xtim | **2.00 / 1.99** | 49 / 35 | 47.2 / 35.2 Stim |
| rep-d81 1 | 2,463 | 4,140 xtim | 0.61 / 0.52 | 48 / 36 | 77.2 / 44.0 Stim |
| rep-d81 1,024 | 2,819 | 4,472 xtim | 0.62 / 0.64 | 47 / 36 | 77.3 / 44.8 Stim |
| rep-d81 65,536 | 17.16 ms | 47.78 ms xtim | 0.38 / 0.37 | 54 / 37 | 128.6 / 124.2 xtim |

Load 2.8 to 4.2.

## Loss 4, `smaller-startup-memory` 6ed08e06 against its base 1a78b677

**The typical memory gap to Stim is halved: median 7.75 to 3.23 MiB over 16 cells, 41 % of before. 10 cells
are halved or better, 6 are not (34 to 40 % off at least). One noiseless shot at d = 3 and 5 got about 10 %
slower.** Not compared with e82c02bc or 1a0c91ad.

`before` is 1a78b677, `after` is `6ed08e06e9c1b97eff106a97e00ec976e95f9739`, Stim is the 1.16.0 wheel.
Each value is the order before, after, Stim / the order Stim, after, before. 30 processes per order.

### Peak memory, VmHWM in MiB

| cell | before | after | Stim | gap to Stim | gap left |
|---|---:|---:|---:|---:|---:|
| `import sdim` alone | 25.0 / 25.0 | 25.0 / 25.0 | 29.5 / 29.5 | none | |
| d3, 1 shot | 36.7 / 36.7 | 32.0 / 31.9 | 29.7 / 29.7 | 7.0 to 2.3 | 32 % |
| d3, 1,024 shots | 36.9 / 36.9 | 32.7 / 32.7 | 29.8 / 29.8 | 7.2 to 2.9 | 40 % |
| d3, noiseless | 36.0 / 36.0 | 31.3 / 31.3 | 29.6 / 29.6 | 6.4 to 1.7 | 26 % |
| d3, error model | 44.4 / 44.3 | 39.0 / 39.0 | 29.7 / 29.7 | 14.6 to 9.3 | 63 % |
| d5, 1 shot | 36.8 / 36.8 | 32.0 / 32.0 | 29.7 / 29.7 | 7.1 to 2.3 | 33 % |
| d5, 1,024 shots | 37.2 / 37.2 | 32.8 / 32.8 | 29.8 / 29.8 | 7.3 to 3.0 | 41 % |
| d5, noiseless | 36.1 / 36.1 | 31.4 / 31.4 | 29.6 / 29.6 | 6.5 to 1.7 | 27 % |
| d5, error model | 45.0 / 45.0 | 39.7 / 39.6 | 30.2 / 30.2 | 14.7 to 9.5 | 64 % |
| d11, 1 shot | 38.0 / 38.0 | 33.2 / 33.2 | 30.2 / 30.2 | 7.7 to 2.9 | 38 % |
| d11, 1,024 shots | 38.8 / 38.7 | 34.4 / 34.4 | 31.0 / 31.0 | 7.8 to 3.4 | 44 % |
| d11, noiseless | 37.2 / 37.2 | 32.5 / 32.5 | 29.9 / 29.9 | 7.3 to 2.6 | 35 % |
| d11, error model | 54.0 / 53.9 | 47.0 / 47.0 | 36.7 / 36.7 | 17.3 to 10.3 | 60 % |
| d21, 1 shot | 47.5 / 47.6 | 42.9 / 42.9 | 33.6 / 33.6 | 14.0 to 9.3 | 67 % |
| d21, 1,024 shots | 50.8 / 50.8 | 46.8 / 46.8 | 39.5 / 39.6 | 11.2 to 7.2 | 64 % |
| d21, noiseless | 43.3 / 43.3 | 38.6 / 38.6 | 31.8 / 31.8 | 11.5 to 6.8 | 60 % |
| d21, error model | 111.2 / 111.2 | 95.5 / 95.6 | 84.9 / 84.9 | 26.2 to 10.6 | 40 % |

Median peak against Stim goes from 1.25 to 1.11 times. Import adds, before, after and Stim: 0.1, 0.1 and
4.6 MiB for `import sdim`; 10.9, 5.7 to 5.8 and 4.6 with `Circuit` and `Program`; 19.2, 13.3 and 4.6 with
`DetectorErrorModel`. Spread of a peak over its 60 processes is at most 0.27 MiB.

### Call, milliseconds

| cell | before | after | Stim | after / before |
|---|---:|---:|---:|---:|
| d3, 1 shot | 1.15 / 1.08 | 1.06 / 1.06 | 0.847 / 0.868 | 1.00 |
| d3, 1,024 shots | 1.31 / 1.27 | 1.34 / 1.29 | 1.01 / 0.993 | 1.03 |
| d3, noiseless | 0.147 / 0.146 | 0.161 / 0.160 | 0.037 / 0.037 | **1.10** |
| d3, error model | 0.342 / 0.345 | 0.337 / 0.343 | 0.583 / 0.616 | 0.98 |
| d5, 1 shot | 1.19 / 1.07 | 1.02 / 0.986 | 0.922 / 0.900 | 0.93 |
| d5, 1,024 shots | 1.43 / 1.32 | 1.48 / 1.37 | 1.33 / 1.30 | 1.04 |
| d5, noiseless | 0.156 / 0.153 | 0.171 / 0.170 | 0.056 / 0.056 | **1.10** |
| d5, error model | 0.934 / 0.925 | 0.956 / 0.987 | 4.29 / 4.28 | 1.04 |
| d11, 1 shot | 2.11 / 1.15 | 2.05 / 1.10 | 2.70 / 1.04 | 0.98 |
| d11, 1,024 shots | 2.08 / 2.34 | 2.13 / 2.43 | 5.16 / 5.56 | 1.05 |
| d11, noiseless | 0.442 / 0.428 | 0.444 / 0.438 | 0.451 / 0.428 | 1.00 |
| d11, error model | 7.75 / 7.60 | 6.38 / 6.30 | 65.9 / 64.1 | 0.83 |
| d21, 1 shot | 2.66 / 2.02 | 2.81 / 2.11 | 3.94 / 2.94 | 1.03 |
| d21, 1,024 shots | 8.23 / 6.66 | 8.21 / 6.91 | 34.1 / 31.9 | 1.05 |
| d21, noiseless | 2.40 / 2.39 | 2.46 / 2.38 | 4.20 / 4.03 | 1.01 |
| d21, error model | 49.9 / 52.4 | 39.0 / 39.2 | 678 / 636 | 0.80 |

`after / before` is the median of the ratios of processes run next to each other, both orders pooled. The
d3 and d5 noiseless rows and d11 1,024 shots are from a second round with 100 processes per order.

### Import, milliseconds

| what | before | after | Stim | after / before |
|---|---:|---:|---:|---:|
| `import sdim` alone | 4.45 / 4.45 | 4.26 / 4.50 | 5.59 / 5.44 | 1.04 |
| with `Circuit`, `Program`, medians of 12 cells | 28 to 64 | 28 to 65 | 5.4 to 7.2 | 0.97 to 1.03 |
| with `DetectorErrorModel`, medians of 4 cells | 49 to 92 | 42 to 78 | 5.3 to 6.6 | 0.87 to 0.92 |

The wide ranges come from the slow mount, compare the two arms by the ratio.

### Slower by more than 5 %

- **One noiseless shot, call:** d3 0.147 to 0.161 ms, d5 0.155 to 0.170 ms, about 14 µs. Both orders, 95 %
  interval of the paired ratio 1.09 to 1.11.
- **d3 error model, building the circuit** (not in the call column): 0.35 to 0.39 ms before, 0.41 to 0.42
  after, ratio 1.15 (1.12 to 1.16). The other error model builds are 0.99 to 1.03.
- **Borderline:** d11 1,024 shots, call 1.05 (1.03 to 1.07), 1.07 in the first round.

No other call, build or import is more than 5 % slower by the paired ratio of both orders pooled.

### How

The method of the cached tables below: new processes, sdim's bytecode cached, only NumPy loaded before the
clock, one thread, `PYTHONHASHSEED=0`, the measured process on one core. Here before, after and Stim run in
turns in every repeat, after one discarded run of each cell, so the page cache is warm. Before is this
checkout's extension, after a separate worktree built the same way (cmake, Release, with the function order
of `native/load_order.txt`). Shapes, dtypes, record counts and error and detector counts are the same
before and after. `numpy.random` is loaded by the error model import in both, never for shots.

Limits: a shared virtual machine with 2 cores (AMD EPYC 9V74, Python 3.12.3, NumPy 2.5.5), load 1.7 to 3.7,
and a filesystem daemon that often used a whole core. Peaks are steady, times of single processes aren't.

## Preflight of the SDIM-PLAN-071 matrix

**Ready to run.** The merge it waited for is posted, 1a0c91ad. Speed and peak memory, no accuracy. One case of every
tool and step ran on `898c03da` without error (18 of 18). No timings from these runs are reported.

### Cells

Names are those of `benchmarks/grid/cells.py` on `benchmark-grid`
`3183f292114a6513f854a1379b9302ac9192cd43`. Use that harness: the copy on `grid-results-december`
(`eea076c671814fbe4df29231cb705b1cc6891ede`) has the results but no `dem_first` step. The counts agree with
the December 30 results (`runs/2026-12-30-isolated`).

`C10` = `rot-d3, rot-d5, rot-d11, rot-d21, rot-d5-r1000, rot-d3-r5000, rot-d11-biased, rot-d11-p0.01, rep-d9, rep-d81`

| group | cells | steps and batches | against | tool-cells |
|---|---:|---|---|---:|
| one noiseless shot | 24 | `C10`, `fresh-rot-d5`, `fresh-rot-d11`, each `one_shot` and `one_shot_again` | Stim; QuickQudits on the 4 `fresh` cells | 52 |
| first decode | 44 | `C10`, `decode` at 1, 64, 1,024, 65,536, 1,048,576, less the 6 below (d = 3, 5, 11, 21 and repetition 9, 81) | PyMatching | 88 |
| first error model samples | 30 | `C10`, `dem_first` at 1, 1,024, 65,536, packed | Stim, xtim | 90 |
| loss 6 | 6 | `read` of `rot-d3-r5000`, `rot-d5-r1000`; `build` of `rot-d3`, `rep-d9`, `rot-d5`, `fresh-rot-d5` | Stim, xtim; QuickQudits on `fresh-rot-d5` build | 19 |

Left out of decode: 1,048,576 shots of `rot-d21`, `rot-d5-r1000`, `rot-d3-r5000`, `rep-d81` and 65,536 of
`rot-d3-r5000` (over the grid's 2 GB), and 1,048,576 of `rot-d11-p0.01` (one PyMatching call took 136 s).

104 cells, 249 tool-cells. With 5 processes in each of 2 orders that is 2,490 timed processes and 249
discarded warm-ups. Peak memory comes from the same processes.

### Environments

CPython 3.12.3 (`/usr/bin/python3.12`; the December grid used 3.12.15), NumPy 2.5.5 everywhere. All under
`.venv/`, ignored by git.

| use | venv | packages | state |
|---|---|---|---|
| sdim, all steps but decode | `.venv` | the local one | present |
| Stim, PyMatching, sdim decode | `.venv/grid-stim` | stim 1.16.0, pymatching 2.4.0, scipy 1.18.1 | made now |
| xtim | `.venv/grid-xtim` | xtim 4.4.0 (`xtim-engine-19`) | made now |
| QuickQudits | `.venv/qq` | quickqudits 1.0.1, numba 0.68.1 | present |

`import pymatching`, `xtim` and `quickqudits` failed in `.venv` first. The two new venvs hold wheels only:

```sh
uv venv --python /usr/bin/python3.12 .venv/grid-stim
uv pip install --only-binary :all: --compile-bytecode --python .venv/grid-stim/bin/python numpy==2.5.5 stim==1.16.0 pymatching==2.4.0
uv venv --python /usr/bin/python3.12 .venv/grid-xtim
uv pip install --only-binary :all: --compile-bytecode --python .venv/grid-xtim/bin/python numpy==2.5.5 xtim==4.4.0
```

sdim decodes in the Stim venv so that both decoders get the same Stim shots (equal `shots_sha` at 1 and 64
shots of `rot-d3`) and both processes have Stim loaded. No other simulator's source was opened.

### Commands

sdim under test, from a clean worktree `W` of the merge commit (the `898c03da` one has
`sdim/_native*.so`, SHA-256 `f5ecffd5…39a`):

```sh
git worktree add --detach W <merge commit>
.venv/bin/cmake -S W/native -B W-build -DCMAKE_BUILD_TYPE=Release -DPython_EXECUTABLE=$PWD/.venv/bin/python \
  -Dnanobind_DIR=$(.venv/bin/python -m nanobind --cmake_dir)
.venv/bin/cmake --build W-build -j2 && cp W-build/_native*.so W/sdim/
.venv/bin/python -m compileall -q W/sdim W/shepherd/src
```

These build commands, run on the `898c03da` sources, gave that same SHA-256. The build took over 10 minutes.

The same cells run with the repository's harness alone (checked with one cell of each step). `H` is a checkout
of `3183f292`, `$C` the circuits of the group:

```sh
export GRID_PYTHON_STIM=$PWD/.venv/grid-stim/bin/python GRID_PYTHON_XTIM=$PWD/.venv/grid-xtim/bin/python
export GRID_PYTHON_QUICKQUDITS=$PWD/.venv/qq/bin/python GRID_ROWS_DIR=$PWD/.venv/grid-rows TMPDIR=$PWD/.venv/tmp
run="$PWD/.venv/bin/python H/benchmarks/grid/run.py --mode first --sdim-repo W"
$run --circuits $C --steps one_shot,one_shot_again --tools sdim,stim,quickqudits --out noiseless.jsonl
$run --circuits $C --steps dem_first --outputs packed --tools sdim,stim,xtim --out dem-first.jsonl
$run --circuits rot-d3-r5000,rot-d5-r1000 --steps read --tools sdim,stim,xtim --out loss6.jsonl
$run --circuits rot-d3,rep-d9,rot-d5,fresh-rot-d5 --steps build --tools sdim,stim,xtim,quickqudits --out loss6.jsonl
GRID_PYTHON_SDIM=$GRID_PYTHON_STIM $run --circuits $C --steps decode --tools sdim,pymatching --out decode.jsonl
```

`run.py` does not record import time. The release run therefore uses a thin wrapper in the session files
(`preflight/matrix.py`, `worker.py`; not in the repository) around the unchanged `3183f292` adapters:

- A new process per sample, only NumPy preloaded, then the imports a user's script needs, timed on their own.
  Lazily loaded names (`Program`, `DetectorErrorModel`, `Decoder`) are imported there too.
- Then the grid's inputs off the clock and the one call. Modules it loads stay in the call and are listed.
- `VmHWM` is reset before the inputs, as in the grid. RSS after NumPy, after import and before the call are
  kept too.
- Cached `.pyc` (checked for sdim), one discarded warm-up per tool-cell, one thread, pinned to CPU 1,
  samples of the tools interleaved, orders sdim first and reversed.
- `python matrix.py list`, `smoke W`, `run W OUT.jsonl [noiseless|decode|dem_first|loss6]`.

### Blockers and cautions

- The blocker is gone: the merge is posted, `poisson-sampler-qudits` 1a0c91ad (SDIM-PLAN-072).
- 2 vCPUs, shared, load about 3, repository and venvs on a FUSE mount. Import times were unstable here before.
  Report them apart and repeat any result near the 3 % margin.
- Smoke covered one circuit per tool and step, not every circuit or large batch.
- QuickQudits loads 75 to 84 modules inside its first call. They count in the call, as in the grid.
- `one_shot_again` in a new process is the first call on an already prepared object.

**Exact next step:** fetch 1a0c91ad, build and compile it as `W` above, check
`git -C W status` is clean, run `matrix.py smoke W`, then the four groups, and publish ratios per order.

## Loss 6 on 898c03da, with and without d45ec43e (SDIM-COPILOT-012)

**With the change, two cells win (`rot-d5`, `fresh-rot-d5`) and four are still behind Stim, in both run
orders and both rounds.** First calls are 7 to 26 % faster than the base (median paired ratio per order).
**Second reads of the two loop texts are 3 to 8 % slower**, 1.4 to 3.8 µs, above the 5 % limit for
`rot-d5-r1000` in round 2.

Variants:

- **base**: `898c03da4101a3ba7bd9802ca1ca85232a571b2d`.
- **change**: base plus only
  `git diff d45ec43eed176b85f99deede99d181a683bbeb90^ d45ec43eed176b85f99deede99d181a683bbeb90 -- sdim native`
  (`sdim/circuit.py`, `sdim/gatedata.py`; no parser `6d9bea72`). Uncommitted, in a scratch worktree.
- **Stim**: the installed 1.16.0 wheel.
- The later checkpoint `0b5f648f` (SDIM-COPILOT-013) is **not** measured here.

### First call (µs), median of 5 new processes, `sdim-first / Stim-first` order

Round 2 repeats round 1 with the same builds and inputs.

| cell | round | base | change | Stim | base/Stim | change/Stim |
|---|---|---|---|---|---|---|
| read rot-d3-r5000 | 1 | 88.2 / 85.2 | 75.2 / 73.9 | 46.9 / 45.8 | 1.88 / 1.86 loss | 1.60 / 1.62 loss |
| | 2 | 81.8 / 79.2 | 69.1 / 72.0 | 47.4 / 45.8 | 1.73 / 1.73 loss | 1.46 / 1.57 loss |
| read rot-d5-r1000 | 1 | 97.8 / 97.6 | 94.1 / 86.0 | 69.8 / 71.3 | 1.40 / 1.37 loss | 1.35 / 1.21 loss |
| | 2 | 94.6 / 97.3 | 87.5 / 90.1 | 70.8 / 68.4 | 1.34 / 1.42 loss | 1.24 / 1.32 loss |
| build rot-d3 | 1 | 397 / 355 | 297 / 312 | 192 / 193 | 2.07 / 1.84 loss | 1.55 / 1.62 loss |
| | 2 | 393 / 385 | 304 / 302 | 199 / 205 | 1.97 / 1.88 loss | 1.53 / 1.48 loss |
| build rep-d9 | 1 | 537 / 458 | 414 / 416 | 342 / 347 | 1.57 / 1.32 loss | 1.21 / 1.20 loss |
| | 2 | 447 / 475 | 406 / 403 | 357 / 338 | 1.25 / 1.40 loss | 1.14 / 1.19 loss |
| build rot-d5 | 1 | 562 / 554 | 505 / 505 | 539 / 535 | 1.04 / 1.04 loss | 0.94 / 0.95 win |
| | 2 | 550 / 557 | 505 / 520 | 526 / 562 | 1.05 / 0.99 level | 0.96 / 0.93 win |
| build fresh-rot-d5 | 1 | 544 / 544 | 497 / 492 | 547 / 541 | 0.99 / 1.01 level | 0.91 / 0.91 win |
| | 2 | 563 / 565 | 510 / 502 | 551 / 544 | 1.02 / 1.04 level | 0.93 / 0.92 win |

Win: at most 0.97 in both orders. Loss: at least 1.03 in both.

### Second call (µs), round 1 ; round 2

| cell | base | change | Stim |
|---|---|---|---|
| read rot-d3-r5000 | 41.5 / 41.5 ; 41.1 / 41.2 | 43.2 / 43.0 ; 42.8 / 43.2 | 19.9 / 20.1 ; 20.0 / 19.9 |
| read rot-d5-r1000 | 48.0 / 47.8 ; 48.2 / 47.6 | 49.4 / 49.4 ; 52.0 / 50.9 | 36.4 / 36.4 ; 36.7 / 36.2 |
| build rot-d3 | 129 / 131 ; 127 / 132 | 130 / 131 ; 132 / 134 | 144 / 143 ; 146 / 147 |
| build rep-d9 | 242 / 236 ; 237 / 240 | 243 / 241 ; 241 / 246 | 277 / 283 ; 278 / 277 |
| build rot-d5 | 326 / 319 ; 319 / 331 | 314 / 312 ; 312 / 314 | 466 / 466 ; 463 / 467 |
| build fresh-rot-d5 | 316 / 317 ; 320 / 318 | 307 / 310 ; 307 / 307 | 475 / 466 ; 477 / 472 |

In round 2, 0 of 10 paired second reads of either loop text were faster with the change (3 and 1 of 10 in
round 1).

### Imports (ms), off the clock above

| input | base | change | Stim |
|---|---|---|---|
| loop reads, round 2 | 15.9 to 16.2 | 16.0 to 16.1 | 5.2 to 5.4 |
| builds, round 2 | 12.2 to 13.1 | 12.2 to 12.8 | 5.1 to 5.5 |
| loop reads, round 1 | 31.8 to 43.0 | 16.1 to 39.5 | 5.1 to 7.0 |
| builds, round 1 | 12.1 to 34.0 | 12.1 to 31.8 | 5.1 to 6.4 |

Ranges of the per-order medians. sdim's import is `sdim`, `Circuit`, the extension, and `from_stim` for reads. Round 1
imports were unstable for both variants, probably the shared FUSE mount; round 2 shows no difference.

### Large inputs, first call (ms)

| input | round | base | change | Stim |
|---|---|---|---|---|
| read, 1,000,000 lines | 1 | 42.5 / 42.7 | 46.4 / 42.5 | 92.9 / 96.6 |
| | 2 | 44.0 / 46.2 | 42.9 / 43.2 | 105 / 96.8 |
| | 20 per order | 43.2 / 46.9 | 43.3 / 46.0 | 96.7 / 98.1 |
| read, d21 r5000 flat | 1 | 615 / 628 | 623 / 637 | 1120 / 1119 |
| | 2 | 620 / 619 | 608 / 638 | 1109 / 1115 |
| read, d45 (4,049 qubits) | 1 | 27.3 / 26.5 | 26.9 / 26.5 | 39.9 / 40.0 |
| | 2 | 26.4 / 27.5 | 30.2 / 27.4 | 41.6 / 41.2 |
| | 20 per order | 27.6 / 27.4 | 27.0 / 26.9 | 41.4 / 41.5 |
| build, d45 | 1 | 167 / 165 | 169 / 166 | 335 / 339 |
| | 2 | 189 / 169 | 191 / 167 | 373 / 362 |

No large first call is consistently slower with the change. The two paired ratios above 1.05 (1.10 for the
million lines in round 1, 1.12 for the d45 read in round 2, one order each) went away with 20 processes per
order. sdim is ahead of Stim in all of these.

Files, written by this session and possibly not those of SDIM-COPILOT-011: the million lines cycle `H a`,
`CX a b`, `M a` over 100 qubits (6.2 MB); d21 r5000 is the grid's circuit unrolled (2,320,004 lines, 256 MB);
d45 is the grid's family with d = 45 and 45 rounds (92,164 lines, 12.7 MB).

### Method and caveats

- Cells, inputs and clock are those of the `1a78b677` table below (grid harness `eea076c6`): `read` is
  `from_stim(text)` against `stim.Circuit(text)`, `build` is `to_sdim(ir)` against
  `stim.Circuit(to_stim_text(ir))`.
- New process per sample, one discarded warm-up per variant and cell, cached `.pyc` (checked), only NumPy
  preloaded before the timed import. `build` also loads the grid's circuit and adapter modules off the clock.
  No module was imported during a first call. Pinned to CPU 1, one thread.
- Orders: base, change, Stim and the reverse, interleaved sample by sample.
- Base extension built fresh from a clean `898c03da` worktree (`Release`, GCC 13.3, CMake 4.5.2, `-j2`). The
  change uses a copy of that `.so`: its `native` tree is identical (`4f5d8c23`). SHA-256 `f5ecffd5…39a`. Each
  sdim process asserted that all `sdim` modules and `_native` came from its own worktree.
- Both builds give the same operation digests for the six cells' inputs. No tests were run, no diff reviewed.
- Python 3.12.3, NumPy 2.5.5, AMD EPYC 9V74, 2 vCPUs.
- **Shared, loaded machine**: load 2.3 to 4.2, mostly the storage daemon of the FUSE mount (about one CPU).
  No compiler or pytest process during the samples. Single samples reach nearly 4 times the median; 5 per order,
  no confidence intervals. Second calls of the million lines and d45 are bimodal (about 40 or 55 ms, 22 or 30 ms),
  so no claim is made for them.
- A read leaves the arrays of a loop text to be made on first use; that later cost is not timed.
- The harness is in the session files, outside the repository.

## Loss 8: one noiseless shot at composite q against QuickQudits

**All six cells are ahead on `1a78b67788318ee51fe7057b1edd213394a3a9e4`, in both run orders, in warm, second
and first call.** The old loss was timed before the C++ engine for composite q. So no
`faster-composite-shots` code looks needed, and no split of the call was made. Measurements only, no review
yet, no source change.

Circuit `rand-10` (10 qudits, 100 gates, all measured), one noiseless shot. Medians of 5 fresh processes per
order, `sdim-first / QuickQudits-first`, milliseconds. QuickQudits is the faster of `measure_all` and
`sample_measurements(1)` in each order, as in the grid.

| q | sdim warm | QQ warm | sdim second | QQ second | sdim first | QQ first |
|---|---|---|---|---|---|---|
| 4 | 0.043 / 0.043 | 2.62 / 2.61 | 0.104 / 0.098 | 2.92 / 2.82 | 1.59 / 1.59 | 167 / 167 |
| 6 | 0.033 / 0.033 | 2.61 / 2.68 | 0.090 / 0.091 | 2.80 / 2.84 | 1.99 / 1.61 | 164 / 178 |
| 8 | 0.043 / 0.043 | 2.71 / 2.66 | 0.098 / 0.103 | 2.82 / 2.83 | 1.84 / 1.64 | 177 / 172 |
| 9 | 0.043 / 0.043 | 2.66 / 2.67 | 0.096 / 0.097 | 2.80 / 2.81 | 1.54 / 1.54 | 174 / 170 |
| 12 | 0.052 / 0.053 | 2.65 / 2.66 | 0.117 / 0.114 | 2.81 / 2.81 | 1.64 / 1.67 | 166 / 167 |
| 36 | 0.069 / 0.069 | 2.66 / 2.69 | 0.128 / 0.129 | 2.85 / 2.82 | 1.80 / 1.57 | 165 / 171 |

Import, off the clock: sdim 43 to 52 ms, QuickQudits 512 to 597 ms.

Versions: Python 3.12.3, NumPy 2.5.5 for both. QuickQudits 1.0.1, the PyPI wheel
`quickqudits-1.0.1-py3-none-any.whl` (published SHA-256 `739aeb4a…8da3`), numba 0.68.1, llvmlite 0.50.0,
sympy 1.14.0, matplotlib 3.11.2, in an ignored environment of its own, `.venv/qq`. sdim native extension
SHA-256 `17b4b04b…7bfed`, the 1a78b677 build of the loss 6 table. AMD EPYC 9V74, 2 vCPUs, pinned to one, one
thread.

Counts and checks:

- 6 of 6 cells completed. 180 timed processes, plus one discarded warm-up per tool and q (numba and bytecode
  caches filled). No cmake, ninja, compiler or pytest process seen before any sample.
- NumPy imported before the clock for every tool. Circuit classes, circuit and timed calls are those of
  `benchmarks/grid/quickqudits_compare.py` (`quickqudits-comparison`
  `7339ab3df57819724bc02a3c1ce4db07e30c2d70`). The circuit is built off the clock.
- Law, 6 of 6 q: 20,000 shots from each tool, every record's frequencies and every pair's sum and difference
  mod q differ by at most 0.012. This is a sampling check, not a proof of equal laws. QuickQudits' side used
  its many-shot `sample_measurements`.
- Results are not lazy, 6 of 6 q: reading all 10 outcomes inside the clock changes the warm time by under
  2 %.
- Exact probabilities: nothing in sdim was changed, the call runs with default options.

Caveats: shared VM, FUSE mount, 5 samples per order, no confidence intervals. The old comparison installed
QuickQudits from commit `20094b0bb533`, this one from the PyPI wheel of the same version. QuickQudits' call
includes making its `default_rng()`, as in the grid. No test suite was run. The harness (the grid script plus
a worker, a runner and the checks) is in the session files, outside the repository.

Open: review of both tables; the grid on `quickqudits-comparison` still lists these cells as lost. Next step:
the planner ticks loss 8 or asks for a repeat on the base after the next merge (sampling and decoding in one
loop).

## Loss 6: first `from_stim` and first build (SDIM-PLAN-065, 064)

Measurements only, no review yet, no win claimed. The six cells are the lost first calls against Stim in
`benchmarks/grid/runs/2026-12-30-compiled` (`grid-results-december` `eea076c671814fbe4df29231cb705b1cc6891ede`):
`read` of `rot-d3-r5000` and `rot-d5-r1000`, `build` of `rot-d3`, `rep-d9`, `rot-d5`, `fresh-rot-d5`.

Measured: `1a78b67788318ee51fe7057b1edd213394a3a9e4` (this branch has the same sources),
`quicker-circuit-read` `6d9bea72fcd17f9805ba30523e234fed77956d77`, and the Stim 1.16.0 wheel.

### First call (µs), median of 5 fresh processes, `sdim-first / Stim-first` order

| cell | clock | sdim 1a78b677 | sdim 6d9bea72 | Stim | 1a78/Stim | 6d9b/Stim |
|---|---|---|---|---|---|---|
| rot-d3-r5000 | `from_stim`, loop text | 92.4 / 85.9 | 90.8 / 86.1 | 51.4 / 49.2 | 1.80 / 1.75 loss | 1.77 / 1.75 loss |
| rot-d5-r1000 | `from_stim`, loop text | 106 / 106 | 105 / 107 | 72.8 / 71.3 | 1.46 / 1.49 loss | 1.45 / 1.50 loss |
| rot-d3 | build, as the grid | 356 / 356 | 354 / 358 | 193 / 194 | 1.84 / 1.84 loss | 1.83 / 1.85 loss |
| rep-d9 | build, as the grid | 458 / 452 | 464 / 458 | 345 / 340 | 1.33 / 1.33 loss | 1.34 / 1.35 loss |
| rot-d5 | build, as the grid | 570 / 598 | 566 / 569 | 530 / 530 | 1.08 / 1.13 loss | 1.07 / 1.07 loss |
| fresh-rot-d5 | build, as the grid | 551 / 599 | 566 / 605 | 544 / 547 | 1.01 / 1.09 level | 1.04 / 1.11 loss |
| rot-d3 | append loop alone | 341 / 358 | 331 / 353 | 4711 / 4650 | 0.07 / 0.08 | 0.07 / 0.08 |
| rep-d9 | append loop alone | 405 / 408 | 391 / 381 | 9186 / 9268 | 0.04 / 0.04 | 0.04 / 0.04 |
| rot-d5 | append loop alone | 471 / 436 | 463 / 433 | 20935 / 20052 | 0.02 / 0.02 | 0.02 / 0.02 |
| fresh-rot-d5 | append loop alone | 420 / 415 | 427 / 423 | 19250 / 19714 | 0.02 / 0.02 | 0.02 / 0.02 |

- "As the grid": sdim is `to_sdim(ir)` (the grid adapter's translation and appends), Stim is
  `stim.Circuit(to_stim_text(ir))`. These are the lost cells.
- "Append loop alone": the same operations, recorded beforehand, as `add_gates`/`add_gate` calls or
  `stim.Circuit.append` calls. Stim's Python `append` is slow here. **The grid doesn't time it, so these rows
  are not wins.**

### Second call and import

| cell, clock | second call, 1a78 / 6d9b / Stim (µs) | import + first, 1a78 / 6d9b / Stim (ms) |
|---|---|---|
| rot-d3-r5000, `from_stim` | 41.1 / 42.4 / 20.1 | 29.8 / 29.2 / 6.2 |
| rot-d5-r1000, `from_stim` | 50.1 / 51.6 / 36.3 | 25.0 / 26.3 / 5.8 |
| rot-d3, build | 127 / 126 / 145 | 20.4 / 20.4 / 5.9 |
| rep-d9, build | 237 / 240 / 277 | 20.7 / 20.9 / 6.2 |
| rot-d5, build | 309 / 309 / 462 | 20.9 / 21.3 / 6.2 |
| fresh-rot-d5, build | 304 / 309 / 469 | 21.6 / 21.4 / 6.5 |

Import medians (ms), extension included: for `from_stim` 25.8 / 28.9 / 6.1, for the append loop
20.7 / 20.8 / 5.8 (1a78 / 6d9b / Stim). No module was imported during any sdim first call. In all four
build cells sdim's second call is faster than Stim's, so those losses are first-call cost.

### Split of the first call, **instrumented** (µs, separate processes, median of 5)

Wrappers add time, so totals are above the uninstrumented ones. "Rest" is the total less the listed
medians: Python checks, loop and timer cost.

`from_stim`, 1a78b677 (6d9bea72 is within 5 µs in every total):

| cell | tables: `GateData()` | parsing: native `from_text` | object: `Circuit()` less tables, lazy store | rest | total |
|---|---|---|---|---|---|
| rot-d3-r5000 | 27.6 | 22.8 | 14.4 | 28.1 | 92.9 |
| rot-d5-r1000 | 25.9 | 44.8 | 14.9 | 32.7 | 118.3 |

Build as the grid, 1a78b677. sdim object calls include `GateData()`, about 23 µs:

| cell | sdim: object calls | sdim: expression text | sdim: adapter rest | sdim total | Stim: text writing | Stim: parse and object | Stim total |
|---|---|---|---|---|---|---|---|
| rot-d3 | 301 | 37 | 92 | 430 | 158 | 36 | 198 |
| rep-d9 | 346 | 95 | 154 | 595 | 291 | 50 | 345 |
| rot-d5 | 407 | 135 | 191 | 733 | 464 | 69 | 536 |
| fresh-rot-d5 | 398 | 137 | 205 | 740 | 480 | 75 | 566 |

Append loop alone, 1a78b677. No store set-up ran during the call:

| cell | constructor (with `GateData()`) | first call of each gate kind | later gate calls | detector and observable expressions | rest | total |
|---|---|---|---|---|---|---|
| rot-d3 | 45 (31) | 137 | 107 | 37 | 65 | 391 |
| rep-d9 | 47 (28) | 125 | 130 | 84 | 117 | 503 |
| rot-d5 | 44 (30) | 139 | 155 | 102 | 157 | 597 |
| fresh-rot-d5 | 42 (29) | 123 | 177 | 103 | 182 | 627 |

"First call of each gate kind" is the Python argument check and the known-call table entry. Parsing inside it
is not separated.

### Method and caveats

- Python 3.12.3, NumPy 2.5.5, native backend, AMD EPYC 9V74 (AVX-512), 2 vCPUs, pinned to one, one thread.
  Fresh process per sample, one discarded warm-up per variant, cached `.pyc` (no `.pyc` written in a check).
  300 headline samples and 150 instrumented, no cmake, compiler or pytest process seen at any of them.
- Both extensions were built fresh from `git archive` trees with the venv's CMake, `Release`, GCC 13.3.
  Each sdim process asserted that every `sdim` module and the one mapped `_native` came from its own tree.
  Extension SHA-256: 1a78b677 `17b4b04b…7bfed`, 6d9bea72 `19175142…42c125a`.
- Before the clock: NumPy, then the timed import (public names and the extension), then the input, then
  `gc.collect()`. The build "as the grid" also preloads the grid's `circuits` and sdim adapter modules.
- Inputs come from the grid's `eea076c6` harness. Both sdim builds give identical operation digests. Equality
  with Stim's circuits was not checked here.
- `from_stim` of these texts leaves the arrays to be read on first use. That later cost is not timed.
- 6d9bea72 sits on `7cc27865`, not on 1a78b677, and there was no 7cc27865 control. It shows no clear gain
  on these two loop texts. Large flat files were not timed.
- Absolute times are below the grid's (170 and 467 µs for the worst read and build), and so is the worst
  read ratio (about 1.8 against 2.3).
- Shared VM, checkout and trees on a FUSE mount, 5 samples per order, no confidence intervals.

## Checks on the original base

Test runs on `7cc2786520121e1f93e1bfab7aa5b87921217a70` timed out. No failures observed.

- Native: 616 passed, 2 skipped, 5 unfinished.
- Fallback (`SDIM_NO_NATIVE=1`): 591 passed, 25 skipped, 7 unfinished.
- Ruff passed.

## Cached bytecode, `1a78b677`, only NumPy preloaded

Medians of 5 fresh processes per order, as `sdim-first order / Stim-first order`.

### Peak memory (VmHWM, MiB). NumPy alone is 25.1

| cell | sdim | Stim | ratio |
|---|---|---|---|
| plain import | 25.2 / 25.1 | 29.8 / 29.8 | 0.84 |
| d3, 1 shot | 36.8 / 36.8 | 29.9 / 29.9 | 1.23 |
| d3, 1,024 shots | 37.1 / 37.1 | 30.0 / 30.0 | 1.24 |
| d3 noiseless | 36.2 / 36.2 | 29.9 / 29.9 | 1.21 |
| d3 DEM | 44.6 / 44.6 | 30.0 / 30.1 | 1.49 |
| d5, 1 shot | 36.9 / 37.0 | 30.0 / 30.0 | 1.23 |
| d5, 1,024 shots | 37.3 / 37.3 | 30.1 / 30.1 | 1.24 |
| d5 noiseless | 36.3 / 36.3 | 29.9 / 29.9 | 1.21 |
| d5 DEM | 45.2 / 45.2 | 30.5 / 30.5 | 1.48 |
| d11, 1 shot | 38.2 / 38.1 | 30.5 / 30.5 | 1.25 |
| d11, 1,024 shots | 38.9 / 38.9 | 31.4 / 31.4 | 1.24 |
| d11 noiseless | 37.4 / 37.4 | 30.2 / 30.2 | 1.24 |
| d11 DEM | 54.2 / 54.2 | 36.9 / 36.9 | 1.47 |
| d21, 1 shot | 47.8 / 47.7 | 33.8 / 33.8 | 1.41 |
| d21, 1,024 shots | 50.9 / 50.9 | 39.9 / 39.9 | 1.28 |
| d21 noiseless | 43.4 / 43.5 | 32.0 / 32.0 | 1.36 |
| d21 DEM | 111.5 / 111.4 | 85.2 / 85.2 | 1.31 |

### Time (ms)

| cell | sdim call | Stim call | sdim build | Stim build | sdim import | Stim import |
|---|---|---|---|---|---|---|
| plain import | - | - | - | - | 11.4 / 12.1 | 6.36 / 5.77 |
| d3, 1 shot | 1.42 / 1.50 | 1.42 / 1.66 | 0.33 / 0.32 | 0.039 / 0.038 | 43.2 / 47.1 | 5.96 / 5.77 |
| d3, 1,024 shots | 1.60 / 1.74 | 1.59 / 1.79 | 0.34 / 0.33 | 0.040 / 0.037 | 42.1 / 49.4 | 5.77 / 5.80 |
| d3 noiseless | 0.141 / 0.143 | 0.036 / 0.036 | 0.24 / 0.26 | 0.029 / 0.030 | 44.1 / 47.7 | 5.77 / 5.89 |
| d3 DEM | 0.339 / 0.366 | 0.578 / 0.583 | 0.34 / 0.35 | 0.038 / 0.038 | 69.3 / 66.3 | 5.91 / 5.75 |
| d5, 1 shot | 1.47 / 1.34 | 1.70 / 1.81 | 0.46 / 0.47 | 0.081 / 0.080 | 47.0 / 49.7 | 6.22 / 5.92 |
| d5, 1,024 shots | 1.97 / 1.68 | 2.32 / 2.30 | 0.47 / 0.46 | 0.093 / 0.093 | 41.9 / 42.0 | 6.28 / 6.17 |
| d5 noiseless | 0.155 / 0.150 | 0.055 / 0.055 | 0.36 / 0.35 | 0.050 / 0.050 | 47.3 / 45.9 | 5.68 / 5.81 |
| d5 DEM | 0.928 / 0.882 | 4.22 / 4.12 | 0.48 / 0.46 | 0.083 / 0.081 | 64.3 / 61.7 | 6.00 / 5.67 |
| d11, 1 shot | 1.54 / 1.40 | 1.68 / 1.63 | 1.69 / 1.73 | 0.56 / 0.55 | 47.5 / 41.7 | 5.93 / 5.85 |
| d11, 1,024 shots | 2.37 / 2.40 | 5.58 / 5.60 | 1.64 / 1.64 | 0.56 / 0.58 | 42.1 / 42.4 | 5.65 / 5.72 |
| d11 noiseless | 0.402 / 0.427 | 0.432 / 0.428 | 1.30 / 1.27 | 0.35 / 0.36 | 41.8 / 42.5 | 5.67 / 5.80 |
| d11 DEM | 7.79 / 7.72 | 64.7 / 64.2 | 1.70 / 1.70 | 0.59 / 0.58 | 62.7 / 61.9 | 5.66 / 5.57 |
| d21, 1 shot | 2.27 / 1.99 | 3.08 / 3.00 | 9.75 / 9.62 | 4.02 / 4.00 | 42.2 / 41.3 | 5.87 / 5.59 |
| d21, 1,024 shots | 7.10 / 6.84 | 32.0 / 32.2 | 9.69 / 9.71 | 4.00 / 4.04 | 42.2 / 41.3 | 5.65 / 5.71 |
| d21 noiseless | 2.33 / 2.32 | 4.00 / 3.96 | 7.43 / 7.39 | 2.52 / 2.49 | 41.2 / 41.6 | 6.08 / 5.78 |
| d21 DEM | 48.5 / 47.3 | 561 / 562 | 9.91 / 9.82 | 3.98 / 4.04 | 65.0 / 63.2 | 5.75 / 5.66 |

RSS added by the import, the same in both orders: plain `import sdim` 0.1 MiB (it loads names lazily);
package and public names 10.9 MiB for shots and noiseless, 19.3 MiB for DEM; Stim 4.7 MiB.

### `sys.modules`, checked after NumPy, import, build and call

- `numpy.random` is never loaded in Stim's cells, nor in sdim's plain import, shot and noiseless cells.
- **sdim's DEM cells do load it**, at import: `sdim/dem.py` line 385 imports it at module level. This
  differs from SDIM-PLAN-064, which expects neither tool to load it for an error model.
- numba is never loaded. sdim's import loads the standard `random` module, Stim's does not.

### Method and caveats

- Python 3.12.3, NumPy 2.5.5, Stim 1.16.0 wheel, native backend, Linux, AMD EPYC 9V74 with 2 vCPUs.
  One CPU, one BLAS/OpenMP/numba thread. The venv has editable-install path hooks.
- Only NumPy is imported before the clocks, and no grid helpers are loaded in the measured process.
  Inputs are written beforehand: the `add_gates` calls of `to_sdim`, replayed for sdim, and Stim text.
- Grid `rot-d*` circuits, rounds = d, depolarizing p = 0.001. Call: packed `sample_detectors`, one
  noiseless tableau shot, or the DEM. Build is not in the call time but is in the peak.
- Stim uses seed 12345. sdim is not seeded, so that no seeding loads a module.
- "sdim import" is the package plus the public names used. Plain import is a separate cell.
- 10 samples per cell per tool, no confidence intervals. Peak memory varies at most 0.22 MiB. Call and
  import times vary more (d5 single shot: sdim 0.94 to 2.05 ms, Stim 1.44 to 3.54).
- Shared VM. No sample had a test or build process seen before or after it. Other load is not checked.
- Outputs are not like for like: sdim noiseless rows include RESET columns, and sdim DEM mechanisms
  are fewer than Stim errors (d11: 7,592 against 24,485).

## Uncached control, `1a78b677`, only NumPy preloaded

Same method, run after the table above, with `-B` and no sdim `__pycache__`. NumPy, the standard library
and Stim keep theirs. Stim's peak and import RSS match the cached table.

| cell | sdim peak (MiB) | Stim peak | sdim call (ms) | Stim call | sdim import (ms) | sdim import RSS |
|---|---|---|---|---|---|---|
| plain import | 25.4 / 25.4 | 29.8 / 29.8 | - | - | 14.5 / 13.1 | 0.3 |
| d3, 1 shot | 51.3 / 51.4 | 29.9 / 29.9 | 8.67 / 8.58 | 1.45 / 1.66 | 232 / 224 | 25.6 |
| d3, 1,024 shots | 51.6 / 51.6 | 30.0 / 30.0 | 9.02 / 8.59 | 1.59 / 1.82 | 219 / 218 | 25.7 |
| d3 noiseless | 50.9 / 50.9 | 29.8 / 29.9 | 0.166 / 0.155 | 0.037 / 0.036 | 220 / 218 | 25.6 |
| d3 DEM | 69.5 / 69.5 | 30.0 / 30.0 | 0.319 / 0.320 | 0.586 / 0.578 | 317 / 323 | 44.2 |
| d5, 1 shot | 51.4 / 51.4 | 30.0 / 30.0 | 8.30 / 8.39 | 1.53 / 1.80 | 224 / 222 | 25.7 |
| d5, 1,024 shots | 51.7 / 51.8 | 30.1 / 30.1 | 8.43 / 8.50 | 1.87 / 2.26 | 214 / 217 | 25.7 |
| d5 noiseless | 50.9 / 50.9 | 29.9 / 29.9 | 0.163 / 0.177 | 0.055 / 0.056 | 223 / 219 | 25.6 |
| d5 DEM | 68.6 / 69.5 | 30.5 / 30.5 | 0.634 / 0.643 | 4.05 / 4.12 | 312 / 321 | 43.3 to 44.2 |
| d11, 1 shot | 51.3 / 51.3 | 30.5 / 30.5 | 8.21 / 8.42 | 1.93 / 1.66 | 214 / 221 | 25.7 |
| d11, 1,024 shots | 51.7 / 51.7 | 31.4 / 31.4 | 9.41 / 8.99 | 5.57 / 5.71 | 226 / 213 | 25.7 |
| d11 noiseless | 51.0 / 51.1 | 30.2 / 30.2 | 0.422 / 0.447 | 0.430 / 0.429 | 223 / 214 | 25.6 |
| d11 DEM | 69.6 / 69.6 | 36.9 / 36.9 | 4.23 / 4.18 | 63.5 / 65.4 | 320 / 319 | 44.2 |
| d21, 1 shot | 53.9 / 53.9 | 33.8 / 33.8 | 8.92 / 8.80 | 3.15 / 2.88 | 218 / 212 | 25.6 |
| d21, 1,024 shots | 55.1 / 55.2 | 39.9 / 39.9 | 13.1 / 13.2 | 31.6 / 31.7 | 210 / 211 | 25.7 |
| d21 noiseless | 51.6 / 51.6 | 32.0 / 32.0 | 2.39 / 2.35 | 3.95 / 4.01 | 214 / 210 | 25.7 |
| d21 DEM | 118.2 / 118.3 | 85.2 / 85.2 | 45.5 / 45.4 | 559 / 556 | 312 / 317 | 44.2 |

No sample was rejected for a competing test or build process.

The earlier tables of the original base, with `numpy.random` preloaded, are in commit `e1271c6b`.

## Where the d = 11 peak goes (SDIM-PLAN-065), `1a78b677`

Same machine and method as the cached table: cached bytecode, only NumPy preloaded, medians of 5 fresh
processes. Stage figures are from 5 per order per tool; orders agree within 0.02 MiB.

### d = 11 error model, by stage (MiB)

| stage | sdim | Stim |
|---|---|---|
| NumPy only | 25.27 | 25.26 |
| import | 19.30 | 4.73 |
| harness reading its input (not the tool's) | 0.81 | 0.28 |
| circuit build | 0.52 | 0.20 |
| call, still resident at its end | 8.52 | 5.05 |
| call, peak above its end | 0.00 | 1.55 |
| sum of medians, instrumented | 54.42 | 37.07 |
| uninstrumented peak | 54.17 / 54.19 | 36.87 / 36.91 |

sdim's import: `sdim._native` 6.84, `numpy.random` and what it pulls in 6.21 (`_hashlib`, with
libcrypto, 3.54), sdim's Python modules 5.4, other standard library 0.87. `sdim.dem` imports
`numpy.random` "so that a first sample does not pay for it"; `secrets`, `hmac` and `hashlib` come with it.
Stim's import is almost all `stim._stim_sse2`, 4.59.

### What the call adds (separate runs, so the totals differ a little)

| | sdim | Stim |
|---|---|---|
| RSS added by the call | 8.39 | 5.04 |
| glibc bytes in use, added | 6.33 | 3.01 |
| freed by the call but still held by glibc, added | 1.57 | 2.78 |
| in use released by dropping the result | 1.29 | 3.00 |

- sdim: dropping the circuit releases 0.79 more, and 4.25 MiB stays above the level before the call.
  From reading the source, not measured: this is thread-local scratch kept between calls on purpose
  (`native/src/scratch_lease.hpp`; `FusedScratch`, `MechScratch`, `ResponseScratch`).
- In use grows by 5.57 in `dem_compile_store`, 2.06 in `dem_mechanisms` and 0.40 in `store_arrays`.
  These exceed the net 6.33 because memory is freed between the calls.
- `tracemalloc` (Python and NumPy only, not C++): 1.69 MiB retained, 2.73 at peak. The largest are the
  model store, 1.34 (`dem.py:7132`, 7,592 mechanisms), compile output objects, 1.10, temporary
  (`dem.py:7520`), and circuit block arrays, 0.36 (`circuit.py:2197`). Module-level NumPy tables are 11 KiB.

### Modules loaded by sdim's import, d = 11, largest first

Rows reach 0.2 MiB or 0.5 ms in either cell. MiB is the RSS the module's load adds, ms its own time,
both without the modules it imports. "Entered" says whether a function of the module runs in the call:
**no** means none ran in build or call, `build` only in build, `n/t` a C extension, not traced.

| module | shot MiB | shot ms | shot entered | DEM MiB | DEM ms | DEM entered |
|---|---|---|---|---|---|---|
| `sdim._native` | 6.84 | 2.68 | yes | 6.84 | 2.75 | yes |
| `_hashlib` | - | - | - | 3.54 | 1.45 | n/t |
| `sdim.dem` | - | - | - | 1.50 | 7.12 | call |
| `sdim.program` | 1.12 | 3.34 | call | 1.12 | 3.42 | call |
| `numpy.random._generator` | - | - | - | 0.81 | 0.99 | n/t |
| `numpy.random.mtrand` | - | - | - | 0.64 | 0.98 | n/t |
| `sdim.circuit` | 0.53 | 1.82 | call | 0.53 | 1.97 | call |
| `sdim._frame_forward` | 0.32 | 1.22 | call | 0.32 | 1.28 | **no** |
| `sdim.tableau.tableau_prime` | 0.32 | 0.91 | call | 0.32 | 0.97 | **no** |
| `sdim.tableau.tableau_runner` | 0.25 | 1.35 | **no** | 0.25 | 1.38 | **no** |
| `ipaddress` | - | - | - | 0.23 | 0.88 | **no** |
| `numpy.random.bit_generator` | - | - | - | 0.21 | 0.65 | n/t |
| `numpy.random._common` | - | - | - | 0.19 | 0.55 | n/t |
| `sdim.dem_fast` | 0.18 | 0.78 | **no** | 0.18 | 0.85 | **no** |
| `sdim._symbol_run` | 0.16 | 0.65 | **no** | 0.16 | 0.72 | **no** |
| `pathlib` | - | - | - | 0.15 | 0.54 | **no** |
| `urllib.parse` | - | - | - | 0.13 | 0.74 | **no** |
| `numpy.random._bounded_integers` | - | - | - | 0.13 | 0.56 | n/t |
| `sdim.gatedata` | 0.10 | 0.84 | call | 0.10 | 0.93 | build |
| `sdim._measurement_records` | 0.09 | 0.76 | **no** | 0.09 | 0.83 | **no** |
| `sdim` | 0.07 | 9.84 | call | 0.07 | 12.16 | **no** |
| `sdim._program_ir` | 0.06 | 0.51 | **no** | 0.06 | 0.57 | **no** |
| `sdim._geometric` | 0.06 | 0.54 | **no** | 0.06 | 0.61 | **no** |
| `sdim.pauli_channel` | 0.05 | 0.55 | **no** | 0.05 | 0.62 | **no** |
| `sdim.tableau.tableau_composite` | 0.05 | 0.71 | **no** | 0.05 | 0.81 | **no** |
| `sdim._poisson_rates` | 0.05 | 0.65 | **no** | 0.05 | 0.70 | **no** |
| `sdim._pauli_run` | 0.04 | 0.57 | **no** | 0.04 | 0.69 | **no** |
| `sdim.tableau.dataclasses` | 0.04 | 0.56 | **no** | 0.04 | 0.66 | **no** |
| `sdim._backend` | 0.04 | 0.56 | call | 0.04 | 0.66 | call |
| `sdim._observables` | - | - | - | 0.04 | 0.69 | **no** |
| `sdim.tableau.tableau_gates` | 0.04 | 0.57 | **no** | 0.04 | 0.67 | **no** |
| `sdim.tableau.tableau_optimized` | 0.03 | 0.62 | **no** | 0.03 | 0.67 | **no** |
| `sdim._observable_sums` | 0.02 | 0.47 | call | 0.03 | 0.55 | call |
| `sdim._form_shots` | 0.02 | 0.47 | **no** | 0.02 | 0.53 | **no** |
| `sdim._records` | 0.02 | 0.43 | **no** | 0.02 | 0.50 | **no** |
| `numpy.random._pickle` | - | - | - | 0.02 | 0.51 | **no** |
| `sdim._ancilla` | 0.01 | 0.54 | **no** | 0.01 | 0.61 | **no** |
| `numpy.random` | - | - | - | 0.01 | 0.63 | **no** |
| `sdim._random` | 0.00 | 0.42 | call | 0.00 | 0.52 | **no** |
| `sdim.tableau` | 0.00 | 0.48 | **no** | 0.00 | 0.61 | **no** |
| rows below both limits | 0.36 (27) | 7.5 | | 1.17 (49) | 14.4 | |
| **all loaded by the import** | **10.88 (54)** | **40.3** | | **19.29 (89)** | **67.9** | |

- sdim Python modules with no function entered in build or call: shot 29 of 43, 1.26 of 3.81 MiB,
  15.2 of 36.3 ms; DEM 39 of 50, 2.07 of 5.41 MiB, 35.1 of 51.9 ms.
- Loaded during the call: shot, `sdim._circuit_core` (0.07 MiB, 0.72 ms) and `sdim._circuit_object`
  (0.01, 0.41); error model, none.

### Limits

- "Not entered" is not "unused": classes, constants and tables may still be read. No saving is measured.
- A module's MiB includes library pages its load brings in, and depends on what was loaded before it.
- Times come from a hook like `-X importtime`, which itself leaves out `sdim.program`, `sdim.circuit`
  and `sdim._native`, loaded through `importlib.import_module`.
- **The checkout and venv are on a FUSE mount**, so import times here, in all tables above too, are
  likely slower than on a local disk, more for sdim, which reads more files. Not compared.
- `sdim/__init__.py` stats all 189 `.py` files (`_snapshot`). Timed alone it took 3.4 to 14 ms here,
  so it may be a large part of the `sdim` row.
- Shared VM, 5 samples, no confidence intervals. No review yet.

## SDIM-PLAN-063: what could move out of `program.py` next

Acknowledged SDIM-PLAN-063 (22:55), 2026-12-30T22:59Z. This is a measured inventory. The moves are
**proposed, not implemented**, and have **no review yet**.

Method: record which definitions of `program.py` are entered (`sys.monitoring`, Sonnet 5.6, high effort;
no timing) during import, circuit construction and first call of the 6 baseline cases, on the original
base `7cc2786520121e1f93e1bfab7aa5b87921217a70`, native backend. "Unused" means no body in the group was
entered in any of the 6 cases. It does not mean unreferenced.

Of 469,110 source bytes, 398,871 are in 59 contiguous groups of unused definitions. The 8 largest hold
242,487. Priority is by bytes alone. Line numbers are those of the original base.

1. **94,620 B, lines 7204-8874, `Program` methods:** `_event_records`, `_event_detectors`, `_sums_key`,
   `_keep_sums`, `_kept_sums`, `_event_shots`, `_drawn_reference`, `_drawn_frame`, `_forward_sampler`,
   `_keep_packed_setup`, `_packed_frame`, `_native_fills`, `_packed_compute`, `_frame_shots`,
   `_keeps_fixed_reference`, `_composite_frame_shots`, `_fixed_outcomes`, `_run_fixed_reference`,
   `_fused_reference`, `_looped_reference`, `_fused_plan`, `_cache_start`, `_new_frame_cache`,
   `_cached_frame_shots`, `_cached_stream`, `_replayed_reference`, `_tableau_shots`, `_simulate_tableau`,
   `_run_tableau`, `_run_lazy_shot`, `_print_shot`, `_starts_in_basis_state`, `_sample_with_tableau`,
   `_shot_gate`, `apply_gate`, `_apply_pauli_table`, `_pauli_sampler`, `_native_noise`, `_noise_draws`,
   `_qudit_positions`, `_results_to_array`, `_combine_results`, `_combine_frame_run`,
   `_combine_detector_results`, `_build_ir`, `append_circuit`, `_with_zero_qudits`, `print_measurements`,
   `__str__`.
   Public: `apply_gate`, `append_circuit`, `print_measurements`, `__str__`. Tests patch `apply_gate`,
   `_build_ir`, `_composite_frame_shots`, `_drawn_frame`, `_fused_reference`, `_looped_reference`,
   `_new_frame_cache`, `_simulate_tableau`.
2. **34,200 B, lines 4647-5240:** `_seen_last`, `_frame_plan_bound`, `_shared_frame_cache`,
   `_frame_cache_bytes`, `_frame_plan_bytes`, `_frame_cache_items`, `_FrameCache`, `_stream_noise`,
   `_model_is_due`, `_odd_model_is_due`, `_affine_reference`, `_slow_choice_draws`, `_fast_choice_draws`.
   No public names. `_feedback_rewrite` and `_phase_shots` import `_FrameCache` at top level. Tests patch
   `_frame_cache_bytes`, `_model_is_due`, `_affine_reference`.
3. **28,206 B, lines 1006-1500:** `_record_fills`, `_frame_block_size`, `_table_arrays`, `_FrameRun`,
   `_FramePlan`, `_prepare_frame`, `_FrameStream`, `_run_frame`.
   No public names. `_feedback_rewrite` and `_phase_shots` import some at top level. Tests patch
   `_record_fills`, `_run_frame`.
4. **22,785 B, lines 1813-2229:** `_can_reuse_table_rows`, `_store_ir`, `_add_detector_entry`,
   `_fill_detector_caches`, `_sum_rows`, `_sum_of`, `_linear_sums`, `_store_detectors`, `_store_build_ir`,
   `_bulk_ir_fields`.
   No public names. `dem.py`, `_m2d.py` and `_program_ir.py` import some at top level. Tests patch
   `_store_ir`, `_sum_rows`, `_bulk_ir_fields`.
5. **22,205 B, lines 6816-7197, `Program` methods:** `_keep_records`, `_record_chunks`,
   `iter_measurements`, `_detector_sampler`, `_dem_array_sampler`, `_new_dem_cache`, `_array_sampler`,
   `_frame_array_sampler`. Public: `iter_measurements`. A benchmark patches `_keep_records`.
6. **17,067 B, lines 5911-6162, `Program` methods:** `_settle_reference`, `_take_reference`,
   `_run_added_up`, `_run_with_parts`, `simulate`, `_simulate`. Public: `simulate`.
7. **11,844 B, lines 2660-2879:** `_refuse_unknown_gates`, `_Operations`, `_references_in_range`,
   `_check_simulation`, `_sums_in_range`, `_params_need`, `_check_record_references`.
   No public names. `_phase_shots` imports `_check_simulation` at top level. Tests patch `_sums_in_range`;
   a benchmark patches `_check_simulation`.
8. **11,560 B, lines 2344-2567:** `_noise_columns`, `_noise_gate_count`, `_params_ids`,
   `_detector_expressions`, `_detector_batch`. No public names. `_program_ir.py` and `_m2d.py` import some
   at top level. No patches found.

Risks and limits:

- A moved function needs `sdim.program.<name>` kept. A patch of that name would not reach callers inside
  the new module. Moved methods must stay patchable on `Program`. Moved classes change `__module__`.
- Top-level imports of a moved name must become lazy, or the new module still loads. All DEM cases load
  `program.py`, even when the caller does not import `Program`.
- Other inputs, and the numba fallback, may use these paths. The patch search was textual and may miss some.
- Source bytes are not memory. No saving has been measured.
- Current base differs in this file only around lines 7 and 5082-5084, one line shorter after 5083.
