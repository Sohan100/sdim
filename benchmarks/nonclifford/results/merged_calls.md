# Whole calls and second calls

sdim is `9ebc1bf9` of `faster-t-gate-circuits` merged into `2c2fc3ba` of `merged-upgrades`, built locally,
with `_state=True`: circuits whose T gates do not commute go to the state engine (`StateSampler`) and
`compile_sampler` refuses those of them with detectors that are random without noise, so their rows use
the engine built without that check ("not strict", raw values). All other circuits go to
the normal path (`MagicSampler`). clifft_best is, for each cell, the fastest of the default,
`sharing=True` and `reconstruction=True`. A whole call is compile and N shots from the text. A prepared
call is the second call of a compiled sampler, warm. No sampler post-selects here.

A whole call of a "not strict" row also pays for the `compile_sampler` call that refuses the circuit,
about 3.6 ms for random_n12_t40_m60_2, so sdim's time there is too high by that much.


## One thread

| tool | versions and instruction set |
|---|---|
| sdim | commit 2c2fc3bab425, isa avx512 |
| clifft | clifft 0.15.0, isa avx512 |
| clifft_share | clifft 0.15.0, isa avx512 |
| clifft_recon | clifft 0.15.0, isa avx512 |
| tsim | bloqade-tsim 1.1.0, jax 0.12.2, numba 0.68.1, isa host CPU through numba and XLA |

### Won, tied and lost

| against | call | won | tied | lost |
|---|---|---:|---:|---:|
| clifft_best | whole | 83 | 4 | 45 |
| clifft_best | prepared | 82 | 0 | 6 |
| tsim | whole | 129 | 0 | 0 |
| tsim | prepared | 86 | 0 | 0 |

### Every lost cell, largest first

| times | against | circuit | engine | call | shots | sdim | other | cause |
|---:|---|---|---|---|---:|---:|---:|---|
| 4.22 | clifft_best | built_distillation_14_to_2_fixed | MagicSampler | whole | 1 | 445 us | 105 us | preparation |
| 4.17 | clifft_best | built_distillation_15_to_1_fixed | MagicSampler | whole | 1 | 457 us | 109 us | preparation |
| 3.84 | clifft_best | built_distillation_15_to_1_fixed | MagicSampler | whole | 1000 | 452 us | 118 us | preparation |
| 3.83 | clifft_best | built_distillation_14_to_2_fixed | MagicSampler | whole | 1000 | 438 us | 114 us | preparation |
| 3.66 | clifft_best | tdag_cycle | MagicSampler | whole | 1 | 535 us | 146 us | preparation |
| 3.36 | clifft_best | built_distillation_20_to_4_fixed | MagicSampler | whole | 1 | 503 us | 150 us | preparation |
| 3.10 | clifft_best | built_distillation_20_to_4_fixed | MagicSampler | whole | 1000 | 502 us | 162 us | preparation |
| 2.91 | clifft_best | tdag_cycle | MagicSampler | whole | 1000 | 579 us | 199 us | preparation |
| 2.66 | clifft_best | distillation_15_1_3 | MagicSampler | whole | 1 | 472 us | 178 us | preparation |
| 2.60 | clifft_best | built_distillation_15_to_1_fixed | MagicSampler | whole | 20000 | 500 us | 192 us | preparation |
| 2.55 | clifft_best | distillation_15_1_3 | MagicSampler | whole | 1000 | 472 us | 185 us | preparation |
| 2.51 | clifft_best | random_n6_t12_m12_2 | StateSampler, not strict | prepared | 1024 | 38.9 us | 15.5 us | preparation (fixed cost of a call) |
| 2.09 | clifft_best | built_distillation_14_to_2_fixed | MagicSampler | whole | 20000 | 482 us | 231 us | preparation |
| 2.05 | clifft_best | random_n12_t40_m60_1 | StateSampler, not strict | whole | 1000 | 12.3 ms | 6.01 ms | rows |
| 1.99 | clifft_best | random_n6_t12_m12_0 | StateSampler, not strict | whole | 1 | 1.48 ms | 742 us | preparation |
| 1.91 | clifft_best | distillation_15_1_3 | MagicSampler | whole | 20000 | 526 us | 275 us | preparation |
| 1.89 | clifft_best | built_distillation_20_to_4_fixed | MagicSampler | whole | 20000 | 552 us | 292 us | preparation |
| 1.86 | clifft_best | random_n12_t40_m60_1 | StateSampler, not strict | whole | 20000 | 47.5 ms | 25.6 ms | rows |
| 1.83 | clifft_best | random_n6_t12_m12_1 | StateSampler, not strict | whole | 1 | 1.48 ms | 808 us | preparation |
| 1.79 | clifft_best | random_n12_t40_m60_0 | StateSampler, not strict | whole | 1000 | 10.4 ms | 5.8 ms | rows |
| 1.79 | clifft_best | random_n6_t12_m12_0 | StateSampler, not strict | whole | 1000 | 1.51 ms | 843 us | preparation |
| 1.76 | clifft_best | random_n6_t12_m12_2 | StateSampler, not strict | whole | 1 | 1.23 ms | 701 us | preparation |
| 1.76 | clifft_best | random_n6_t12_m12_2 | StateSampler, not strict | whole | 1000 | 1.26 ms | 718 us | preparation |
| 1.69 | clifft_best | random_n6_t12_m12_1 | StateSampler, not strict | whole | 1000 | 1.49 ms | 885 us | preparation |
| 1.63 | clifft_best | random_n12_t40_m60_2 | StateSampler, not strict | prepared | 1024 | 1.26 ms | 774 us | rows |
| 1.63 | clifft_best | random_n6_t12_m12_2 | StateSampler, not strict | whole | 20000 | 1.5 ms | 921 us | preparation |
| 1.57 | clifft_best | random_n12_t40_m60_1 | StateSampler, not strict | whole | 1 | 7.34 ms | 4.68 ms | preparation |
| 1.57 | clifft_best | random_n12_t40_m60_2 | StateSampler, not strict | whole | 1000 | 9.46 ms | 6.04 ms | preparation |
| 1.55 | clifft_best | random_n12_t40_m60_2 | StateSampler, not strict | whole | 20000 | 32.7 ms | 21.1 ms | rows |
| 1.50 | clifft_best | random_n12_t40_m60_2 | StateSampler, not strict | prepared | 65536 | 73 ms | 48.7 ms | rows |
| 1.49 | clifft_best | random_n12_t40_m60_2 | StateSampler, not strict | whole | 1 | 7.28 ms | 4.88 ms | preparation |
| 1.47 | clifft_best | random_n12_t40_m60_0 | StateSampler, not strict | whole | 1 | 6.8 ms | 4.62 ms | preparation |
| 1.46 | clifft_best | random_n8_t24_m24_1 | StateSampler, not strict | whole | 1 | 2.4 ms | 1.64 ms | preparation |
| 1.31 | clifft_best | random_n8_t24_m24_1 | StateSampler, not strict | whole | 1000 | 2.6 ms | 1.99 ms | preparation |
| 1.31 | clifft_best | random_n8_t24_m24_2 | StateSampler, not strict | whole | 1 | 2.51 ms | 1.92 ms | preparation |
| 1.30 | clifft_best | ch_cultivation | MagicSampler | whole | 1 | 410 us | 315 us | preparation |
| 1.26 | clifft_best | tdag_cycle | MagicSampler | whole | 20000 | 1.27 ms | 1 ms | preparation |
| 1.26 | clifft_best | random_n8_t24_m24_2 | StateSampler, not strict | whole | 1000 | 2.86 ms | 2.27 ms | preparation |
| 1.24 | clifft_best | random_n12_t40_m60_0 | StateSampler, not strict | whole | 20000 | 28.2 ms | 22.8 ms | rows |
| 1.22 | clifft_best | ccz_toy_obs_p5 | MagicSampler | whole | 1 | 456 us | 374 us | preparation |
| 1.22 | clifft_best | ch_cultivation | MagicSampler | whole | 1000 | 415 us | 341 us | preparation |
| 1.15 | clifft_best | ccz_toy_obs_p5 | MagicSampler | whole | 1000 | 486 us | 423 us | preparation |
| 1.12 | clifft_best | random_n12_t40_m60_1 | StateSampler, not strict | prepared | 1024 | 1.15 ms | 1.02 ms | preparation (fixed cost of a call) |
| 1.11 | clifft_best | random_n8_t24_m24_0 | StateSampler, not strict | whole | 1 | 2.3 ms | 2.06 ms | preparation |
| 1.10 | clifft_best | ccz_toy | MagicSampler | whole | 1000 | 450 us | 408 us | preparation |
| 1.10 | clifft_best | ccz_toy_obs | MagicSampler | whole | 1000 | 455 us | 413 us | preparation |
| 1.10 | clifft_best | ccz_toy_obs | MagicSampler | whole | 1 | 419 us | 381 us | preparation |
| 1.09 | clifft_best | ccz_toy | MagicSampler | whole | 1 | 414 us | 379 us | preparation |
| 1.09 | clifft_best | random_n8_t24_m24_0 | StateSampler, not strict | whole | 1000 | 2.48 ms | 2.27 ms | preparation |
| 1.09 | clifft_best | tdag_cycle | MagicSampler | prepared | 1024 | 49.9 us | 45.7 us | preparation (fixed cost of a call) |
| 1.05 | clifft_best | ccz_toy_obs_p5 | MagicSampler | prepared | 1024 | 38.1 us | 36.4 us | preparation (fixed cost of a call) |

### Tied cells

| times | against | circuit | engine | call | shots | sdim | other | cause |
|---:|---|---|---|---|---:|---:|---:|---|
| 1.03 | clifft_best | ex422_obs | MagicSampler | whole | 1 | 445 us | 433 us |  |
| 0.98 | clifft_best | miniature_oracle | MagicSampler | whole | 1 | 482 us | 493 us |  |
| 0.98 | clifft_best | ccz_toy_obs_p5 | MagicSampler | whole | 20000 | 964 us | 988 us |  |
| 0.93 | clifft_best | miniature_oracle | MagicSampler | whole | 1000 | 493 us | 528 us |  |

### Not taken or not finished

| circuit | tool | reason |
|---|---|---|
| ch_cultivation | tsim | ValueError: Gate not found: 'CH' |
| built_cultivation_d3_random | sdim | MagicCircuitError: NONDETERMINISTIC_DETECTOR: These detectors / observables are random without noise, so the circuit has |
| built_cultivation_d5_random | sdim | MagicCircuitError: NONDETERMINISTIC_DETECTOR: These detectors / observables are random without noise, so the circuit has |
| built_cultivation_d7_random | sdim | MagicCircuitError: NONDETERMINISTIC_DETECTOR: These detectors / observables are random without noise, so the circuit has |
| built_distillation_14_to_2_random | sdim | MagicCircuitError: NONDETERMINISTIC_DETECTOR: These detectors / observables are random without noise, so the circuit has |
| built_distillation_15_to_1_random | sdim | MagicCircuitError: NONDETERMINISTIC_DETECTOR: These detectors / observables are random without noise, so the circuit has |
| built_distillation_20_to_4_random | sdim | MagicCircuitError: NONDETERMINISTIC_DETECTOR: These detectors / observables are random without noise, so the circuit has |

## 4 threads

| tool | versions and instruction set |
|---|---|
| sdim | commit 2c2fc3bab425, isa avx512 |
| clifft | clifft 0.15.0, isa avx512 |
| clifft_share | clifft 0.15.0, isa avx512 |
| clifft_recon | clifft 0.15.0, isa avx512 |

### Won, tied and lost

| against | call | won | tied | lost |
|---|---|---:|---:|---:|
| clifft_best | whole | 78 | 7 | 47 |
| clifft_best | prepared | 67 | 6 | 15 |

### Every lost cell, largest first

| times | against | circuit | engine | call | shots | sdim | other | cause |
|---:|---|---|---|---|---:|---:|---:|---|
| 29.01 | clifft_best | random_n6_t12_m12_2 | StateSampler, not strict | prepared | 1024 | 458 us | 15.8 us | threads (sdim takes 11.8 times its one-thread time) |
| 8.33 | clifft_best | random_n6_t12_m12_0 | StateSampler, not strict | prepared | 1024 | 490 us | 58.8 us | threads (not lost on one thread) |
| 7.35 | clifft_best | random_n6_t12_m12_1 | StateSampler, not strict | prepared | 1024 | 507 us | 68.9 us | threads (not lost on one thread) |
| 5.35 | clifft_best | random_n12_t8 | StateSampler, not strict | prepared | 1024 | 507 us | 94.8 us | threads (not lost on one thread) |
| 4.30 | clifft_best | random_n20_t12 | StateSampler, not strict | prepared | 1024 | 467 us | 109 us | threads (not lost on one thread) |
| 4.10 | clifft_best | random_n8_t24_m24_0 | StateSampler, not strict | prepared | 1024 | 555 us | 135 us | threads (not lost on one thread) |
| 3.96 | clifft_best | built_distillation_14_to_2_fixed | MagicSampler | whole | 1 | 467 us | 118 us | preparation |
| 3.93 | clifft_best | built_distillation_14_to_2_fixed | MagicSampler | whole | 1000 | 491 us | 125 us | preparation |
| 3.67 | clifft_best | built_distillation_15_to_1_fixed | MagicSampler | whole | 1000 | 503 us | 137 us | preparation |
| 3.57 | clifft_best | built_distillation_15_to_1_fixed | MagicSampler | whole | 1 | 502 us | 141 us | preparation |
| 3.45 | clifft_best | tdag_cycle | MagicSampler | whole | 1 | 537 us | 156 us | preparation |
| 3.34 | clifft_best | random_n12_t40_m60_1 | StateSampler, not strict | whole | 20000 | 42.7 ms | 12.8 ms | rows |
| 3.25 | clifft_best | random_n12_t40_m60_2 | StateSampler, not strict | prepared | 1024 | 1.86 ms | 572 us | rows |
| 3.18 | clifft_best | random_n8_t24_m24_2 | StateSampler, not strict | prepared | 1024 | 523 us | 165 us | threads (not lost on one thread) |
| 3.11 | clifft_best | built_distillation_20_to_4_fixed | MagicSampler | whole | 1 | 517 us | 166 us | preparation |
| 3.03 | clifft_best | built_distillation_20_to_4_fixed | MagicSampler | whole | 1000 | 525 us | 173 us | preparation |
| 2.88 | clifft_best | tdag_cycle | MagicSampler | whole | 20000 | 2.15 ms | 746 us | threads (sdim takes 1.7 times its one-thread time) |
| 2.77 | clifft_best | tdag_cycle | MagicSampler | whole | 1000 | 582 us | 210 us | preparation |
| 2.76 | clifft_best | random_n6_t12_m12_2 | StateSampler, not strict | whole | 20000 | 3.31 ms | 1.2 ms | threads (sdim takes 2.2 times its one-thread time) |
| 2.59 | clifft_best | distillation_15_1_3 | MagicSampler | whole | 1 | 497 us | 192 us | preparation |
| 2.51 | clifft_best | random_n12_t40_m60_1 | StateSampler, not strict | prepared | 1024 | 3.18 ms | 1.27 ms | threads (sdim takes 2.8 times its one-thread time) |
| 2.48 | clifft_best | distillation_15_1_3 | MagicSampler | whole | 1000 | 493 us | 199 us | preparation |
| 2.24 | clifft_best | random_n12_t40_m60_0 | StateSampler, not strict | prepared | 1024 | 1.17 ms | 524 us | threads (not lost on one thread) |
| 2.23 | clifft_best | random_n6_t12_m12_1 | StateSampler, not strict | whole | 1000 | 1.97 ms | 882 us | preparation |
| 2.11 | clifft_best | random_n12_t40_m60_1 | StateSampler, not strict | whole | 1000 | 14 ms | 6.62 ms | rows |
| 2.08 | clifft_best | random_n6_t12_m12_0 | StateSampler, not strict | whole | 1 | 1.61 ms | 772 us | preparation |
| 1.96 | clifft_best | random_n6_t12_m12_0 | StateSampler, not strict | whole | 20000 | 3.33 ms | 1.7 ms | threads (not lost on one thread) |
| 1.96 | clifft_best | random_n6_t12_m12_1 | StateSampler, not strict | whole | 1 | 1.54 ms | 786 us | preparation |
| 1.93 | clifft_best | random_n8_t24_m24_1 | StateSampler, not strict | prepared | 1024 | 498 us | 258 us | threads (not lost on one thread) |
| 1.92 | clifft_best | random_n12_t40_m60_2 | StateSampler, not strict | whole | 20000 | 22.7 ms | 11.8 ms | rows |
| 1.88 | clifft_best | random_n6_t12_m12_0 | StateSampler, not strict | whole | 1000 | 1.56 ms | 831 us | preparation |
| 1.88 | clifft_best | random_n12_t40_m60_0 | StateSampler, not strict | whole | 1000 | 10.9 ms | 5.83 ms | preparation |
| 1.86 | clifft_best | random_n6_t12_m12_2 | StateSampler, not strict | whole | 1 | 1.35 ms | 727 us | preparation |
| 1.86 | clifft_best | random_n6_t12_m12_2 | StateSampler, not strict | prepared | 65536 | 1.08 ms | 583 us | threads (not lost on one thread) |
| 1.81 | clifft_best | random_n6_t12_m12_1 | StateSampler, not strict | whole | 20000 | 3.58 ms | 1.98 ms | threads (not lost on one thread) |
| 1.80 | clifft_best | random_n12_t40_m60_0 | StateSampler, not strict | whole | 20000 | 20.8 ms | 11.5 ms | rows |
| 1.80 | clifft_best | random_n6_t12_m12_2 | StateSampler, not strict | whole | 1000 | 1.37 ms | 765 us | preparation |
| 1.79 | clifft_best | random_n12_t40_m60_2 | StateSampler, not strict | whole | 1 | 8.99 ms | 5.02 ms | preparation |
| 1.78 | clifft_best | random_n12_t40_m60_2 | StateSampler, not strict | whole | 1000 | 11.1 ms | 6.26 ms | preparation |
| 1.74 | clifft_best | random_n12_t40_m60_1 | StateSampler, not strict | whole | 1 | 8.42 ms | 4.85 ms | preparation |
| 1.54 | clifft_best | random_n12_t40_m60_0 | StateSampler, not strict | whole | 1 | 7.29 ms | 4.72 ms | preparation |
| 1.53 | clifft_best | random_n8_t24_m24_1 | StateSampler, not strict | whole | 1 | 2.63 ms | 1.72 ms | preparation |
| 1.46 | clifft_best | random_n8_t24_m24_2 | StateSampler, not strict | whole | 1 | 2.93 ms | 2 ms | preparation |
| 1.45 | clifft_best | random_n12_t40_m60_2 | StateSampler, not strict | prepared | 65536 | 30.4 ms | 21 ms | rows |
| 1.44 | clifft_best | built_distillation_14_to_2_fixed | MagicSampler | whole | 20000 | 557 us | 385 us | preparation |
| 1.34 | clifft_best | random_n8_t24_m24_0 | StateSampler, not strict | whole | 20000 | 4.98 ms | 3.71 ms | threads (not lost on one thread) |
| 1.29 | clifft_best | built_distillation_20_to_4_fixed | MagicSampler | whole | 20000 | 574 us | 445 us | preparation |
| 1.28 | clifft_best | random_n8_t24_m24_1 | StateSampler, not strict | whole | 1000 | 2.82 ms | 2.21 ms | preparation |
| 1.25 | clifft_best | random_n8_t24_m24_2 | StateSampler, not strict | whole | 1000 | 3.16 ms | 2.52 ms | preparation |
| 1.24 | clifft_best | random_n12_t40_m60_1 | StateSampler, not strict | prepared | 65536 | 27.1 ms | 21.8 ms | threads (not lost on one thread) |
| 1.24 | clifft_best | built_distillation_15_to_1_fixed | MagicSampler | whole | 20000 | 544 us | 439 us | preparation |
| 1.22 | clifft_best | ch_cultivation | MagicSampler | whole | 1 | 411 us | 335 us | preparation |
| 1.22 | clifft_best | random_n8_t24_m24_0 | StateSampler, not strict | whole | 1 | 2.67 ms | 2.2 ms | preparation |
| 1.20 | clifft_best | ccz_toy_obs_p5 | MagicSampler | whole | 20000 | 1.04 ms | 872 us | threads (not lost on one thread) |
| 1.19 | clifft_best | distillation_15_1_3 | MagicSampler | whole | 20000 | 548 us | 461 us | preparation |
| 1.18 | clifft_best | random_n8_t24_m24_0 | StateSampler, not strict | whole | 1000 | 2.95 ms | 2.49 ms | preparation |
| 1.17 | clifft_best | ch_cultivation | MagicSampler | whole | 1000 | 420 us | 359 us | preparation |
| 1.10 | clifft_best | tdag_cycle | MagicSampler | prepared | 1024 | 50.4 us | 45.9 us | preparation (fixed cost of a call) |
| 1.08 | clifft_best | random_n8_t24_m24_2 | StateSampler, not strict | whole | 20000 | 5.51 ms | 5.09 ms | threads (not lost on one thread) |
| 1.08 | clifft_best | ccz_toy | MagicSampler | whole | 1000 | 460 us | 428 us | preparation |
| 1.07 | clifft_best | ccz_toy | MagicSampler | whole | 1 | 431 us | 401 us | preparation |
| 1.05 | clifft_best | ccz_toy_obs_p5 | MagicSampler | whole | 1 | 448 us | 425 us | preparation |

### Tied cells

| times | against | circuit | engine | call | shots | sdim | other | cause |
|---:|---|---|---|---|---:|---:|---:|---|
| 1.27 | clifft_best | surface_d5_no_t | MagicSampler | prepared | 65536 | 2.28 ms | 1.79 ms |  |
| 1.03 | clifft_best | ccz_toy_obs_p5 | MagicSampler | prepared | 1024 | 38.4 us | 37.3 us |  |
| 1.02 | clifft_best | ccz_toy_obs | MagicSampler | whole | 1000 | 461 us | 453 us |  |
| 1.01 | clifft_best | ccz_toy_obs_p5 | MagicSampler | whole | 1000 | 479 us | 472 us |  |
| 1.01 | clifft_best | ccz_toy_obs | MagicSampler | whole | 1 | 426 us | 422 us |  |
| 1.01 | clifft_best | code_switching_rate_noobs | MagicSampler | prepared | 65536 | 801 us | 795 us |  |
| 0.98 | clifft_best | toy2obs | MagicSampler | whole | 20000 | 1.3 ms | 1.33 ms |  |
| 0.98 | clifft_best | ex422_obs | MagicSampler | whole | 1 | 460 us | 470 us |  |
| 0.97 | clifft_best | toy2obs | MagicSampler | prepared | 1024 | 34.1 us | 35 us |  |
| 0.97 | clifft_best | ex422_obs | MagicSampler | whole | 1000 | 481 us | 496 us |  |
| 0.97 | clifft_best | random_n8_t24_m24_1 | StateSampler, not strict | whole | 20000 | 5.02 ms | 5.18 ms |  |
| 0.93 | clifft_best | toy2obs | MagicSampler | prepared | 65536 | 686 us | 737 us |  |
| 0.87 | clifft_best | tdag_cycle | MagicSampler | prepared | 65536 | 879 us | 1.01 ms |  |

### Not taken or not finished

| circuit | tool | reason |
|---|---|---|
| built_cultivation_d3_random | sdim | MagicCircuitError: NONDETERMINISTIC_DETECTOR: These detectors / observables are random without noise, so the circuit has |
| built_cultivation_d5_random | sdim | MagicCircuitError: NONDETERMINISTIC_DETECTOR: These detectors / observables are random without noise, so the circuit has |
| built_cultivation_d7_random | sdim | MagicCircuitError: NONDETERMINISTIC_DETECTOR: These detectors / observables are random without noise, so the circuit has |
| built_distillation_14_to_2_random | sdim | MagicCircuitError: NONDETERMINISTIC_DETECTOR: These detectors / observables are random without noise, so the circuit has |
| built_distillation_15_to_1_random | sdim | MagicCircuitError: NONDETERMINISTIC_DETECTOR: These detectors / observables are random without noise, so the circuit has |
| built_distillation_20_to_4_random | sdim | MagicCircuitError: NONDETERMINISTIC_DETECTOR: These detectors / observables are random without noise, so the circuit has |
