# Whole calls and prepared samplers, one thread

sdim_state is `19c0a72f` with `_state=True`, which sends circuits whose T gates do not commute to the
state engine. sdim_normal is `546ec4ee`. clifft_best is, for each cell, the fastest of the default,
`sharing=True` and `reconstruction=True`. No sampler post-selects here. `OUTPUT_QUBITS` lines are
removed from the files for every tool. The law of each sdim build was checked first (`law_calls.md`).
Where detectors are random without noise, the state engine reports raw values for them.

| tool | versions and instruction set |
|---|---|
| sdim_state | commit 19c0a72f0e5c, isa avx512 |
| sdim_normal | commit 546ec4ee3100, isa avx512 |
| clifft | clifft 0.15.0, isa avx512 |
| clifft_share | clifft 0.15.0, isa avx512 |
| clifft_recon | clifft 0.15.0, isa avx512 |
| tsim | bloqade-tsim 1.1.0, jax 0.12.2, numba 0.68.1, isa host CPU through numba and XLA |

## Won, tied and lost

| sdim | against | call | won | tied | lost |
|---|---|---|---:|---:|---:|
| sdim_state | clifft_best | whole | 86 | 9 | 37 |
| sdim_state | clifft_best | prepared | 57 | 3 | 28 |
| sdim_state | tsim | whole | 129 | 0 | 0 |
| sdim_state | tsim | prepared | 86 | 0 | 0 |
| sdim_normal | clifft_best | whole | 60 | 7 | 32 |
| sdim_normal | clifft_best | prepared | 39 | 3 | 24 |
| sdim_normal | tsim | whole | 96 | 0 | 0 |
| sdim_normal | tsim | prepared | 64 | 0 | 0 |

## Every lost cell, largest first

| times | sdim | against | circuit | call | shots | sdim | other |
|---:|---|---|---|---|---:|---:|---:|
| 7.09 | sdim_normal | clifft_best | built_distillation_15_to_1_fixed | whole | 1000 | 838 us | 118 us |
| 7.08 | sdim_normal | clifft_best | built_distillation_14_to_2_fixed | whole | 1 | 791 us | 112 us |
| 6.97 | sdim_normal | clifft_best | distillation_15_1_3 | whole | 1000 | 1.33 ms | 191 us |
| 6.95 | sdim_normal | clifft_best | built_distillation_15_to_1_fixed | whole | 1 | 806 us | 116 us |
| 6.88 | sdim_normal | clifft_best | built_distillation_20_to_4_fixed | whole | 1 | 1.12 ms | 162 us |
| 6.41 | sdim_normal | clifft_best | built_distillation_14_to_2_fixed | whole | 1000 | 775 us | 121 us |
| 6.33 | sdim_normal | clifft_best | built_distillation_20_to_4_fixed | whole | 1000 | 1.07 ms | 170 us |
| 6.31 | sdim_normal | clifft_best | distillation_15_1_3 | whole | 1 | 1.27 ms | 201 us |
| 4.96 | sdim_normal | clifft_best | distillation_15_1_3 | whole | 20000 | 1.4 ms | 281 us |
| 4.82 | sdim_normal | clifft_best | built_distillation_15_to_1_fixed | whole | 20000 | 944 us | 196 us |
| 4.12 | sdim_normal | clifft_best | built_distillation_20_to_4_fixed | whole | 20000 | 1.24 ms | 301 us |
| 3.80 | sdim_state | clifft_best | built_distillation_14_to_2_fixed | whole | 1 | 425 us | 112 us |
| 3.72 | sdim_state | clifft_best | built_distillation_15_to_1_fixed | whole | 1000 | 439 us | 118 us |
| 3.70 | sdim_state | clifft_best | built_distillation_15_to_1_fixed | prepared | 1024 | 37.8 us | 10.2 us |
| 3.70 | sdim_state | clifft_best | built_distillation_14_to_2_fixed | whole | 1000 | 447 us | 121 us |
| 3.64 | sdim_normal | clifft_best | built_distillation_15_to_1_fixed | prepared | 1024 | 37.2 us | 10.2 us |
| 3.61 | sdim_normal | clifft_best | distillation_15_1_3 | prepared | 1024 | 38.9 us | 10.8 us |
| 3.57 | sdim_state | clifft_best | built_distillation_15_to_1_fixed | whole | 1 | 414 us | 116 us |
| 3.52 | sdim_state | clifft_best | distillation_15_1_3 | prepared | 1024 | 38 us | 10.8 us |
| 3.52 | sdim_state | clifft_best | built_distillation_20_to_4_fixed | prepared | 1024 | 44.8 us | 12.7 us |
| 3.50 | sdim_normal | clifft_best | built_distillation_14_to_2_fixed | whole | 20000 | 895 us | 256 us |
| 3.23 | sdim_state | clifft_best | built_distillation_20_to_4_fixed | whole | 1000 | 549 us | 170 us |
| 3.22 | sdim_normal | clifft_best | built_distillation_20_to_4_fixed | prepared | 1024 | 41.1 us | 12.7 us |
| 3.16 | sdim_state | clifft_best | built_distillation_14_to_2_fixed | prepared | 1024 | 39.3 us | 12.5 us |
| 3.11 | sdim_normal | clifft_best | built_distillation_14_to_2_fixed | prepared | 1024 | 38.8 us | 12.5 us |
| 3.09 | sdim_state | clifft_best | built_distillation_20_to_4_fixed | whole | 1 | 501 us | 162 us |
| 2.76 | sdim_state | clifft_best | built_distillation_15_to_1_fixed | whole | 20000 | 540 us | 196 us |
| 2.64 | sdim_normal | clifft_best | tdag_cycle | whole | 1 | 414 us | 157 us |
| 2.53 | sdim_state | clifft_best | random_n6_t12_m12_0 | whole | 1 | 1.88 ms | 744 us |
| 2.51 | sdim_state | clifft_best | random_n6_t12_m12_2 | whole | 1 | 1.79 ms | 714 us |
| 2.45 | sdim_state | clifft_best | random_n6_t12_m12_2 | whole | 1000 | 1.77 ms | 721 us |
| 2.43 | sdim_normal | clifft_best | ccz_toy_obs_p5 | prepared | 1024 | 95.6 us | 39.3 us |
| 2.35 | sdim_state | clifft_best | built_distillation_20_to_4_fixed | whole | 20000 | 707 us | 301 us |
| 2.33 | sdim_state | clifft_best | distillation_15_1_3 | whole | 1000 | 445 us | 191 us |
| 2.30 | sdim_state | clifft_best | distillation_15_1_3 | whole | 1 | 463 us | 201 us |
| 2.29 | sdim_state | clifft_best | random_n6_t12_m12_0 | whole | 1000 | 1.83 ms | 797 us |
| 2.29 | sdim_state | clifft_best | ccz_toy_obs_p5 | prepared | 1024 | 89.9 us | 39.3 us |
| 2.28 | sdim_normal | clifft_best | toy2obs | prepared | 1024 | 80.2 us | 35.1 us |
| 2.26 | sdim_state | clifft_best | tdag_cycle | prepared | 1024 | 103 us | 45.7 us |
| 2.26 | sdim_normal | clifft_best | tdag_cycle | whole | 1000 | 459 us | 203 us |
| 2.23 | sdim_normal | clifft_best | tdag_cycle | prepared | 1024 | 102 us | 45.7 us |
| 2.23 | sdim_state | clifft_best | toy2obs | prepared | 1024 | 78.4 us | 35.1 us |
| 2.11 | sdim_state | clifft_best | tdag_cycle | whole | 1 | 331 us | 157 us |
| 2.06 | sdim_state | clifft_best | random_n6_t12_m12_2 | prepared | 1024 | 33.6 us | 16.3 us |
| 2.06 | sdim_state | clifft_best | built_distillation_14_to_2_fixed | whole | 20000 | 526 us | 256 us |
| 2.05 | sdim_state | clifft_best | random_n6_t12_m12_2 | whole | 20000 | 1.94 ms | 945 us |
| 2.03 | sdim_state | clifft_best | code_switching_rate_noobs | prepared | 1024 | 59.9 us | 29.5 us |
| 2.02 | sdim_normal | clifft_best | code_switching_rate_noobs | prepared | 1024 | 59.6 us | 29.5 us |
| 2.01 | sdim_state | clifft_best | distillation_15_1_3 | whole | 20000 | 564 us | 281 us |
| 1.98 | sdim_state | clifft_best | ccz_toy | prepared | 1024 | 52.1 us | 26.3 us |
| 1.95 | sdim_state | clifft_best | tdag_cycle | whole | 1000 | 396 us | 203 us |
| 1.91 | sdim_normal | clifft_best | memory_d3_t3 | prepared | 1024 | 66.7 us | 34.9 us |
| 1.89 | sdim_normal | clifft_best | memory_d5_t5 | prepared | 1024 | 180 us | 95 us |
| 1.89 | sdim_state | clifft_best | random_n6_t12_m12_1 | whole | 1 | 1.47 ms | 775 us |
| 1.84 | sdim_state | clifft_best | ccz_toy_obs | prepared | 1024 | 49.6 us | 26.9 us |
| 1.84 | sdim_normal | clifft_best | ccz_toy | prepared | 1024 | 48.3 us | 26.3 us |
| 1.84 | sdim_normal | clifft_best | ccz_toy_obs | prepared | 1024 | 49.5 us | 26.9 us |
| 1.82 | sdim_state | clifft_best | memory_d3_t3 | prepared | 1024 | 63.7 us | 34.9 us |
| 1.77 | sdim_state | clifft_best | memory_d5_t5 | prepared | 1024 | 168 us | 95 us |
| 1.76 | sdim_state | clifft_best | random_n6_t12_m12_1 | whole | 1000 | 1.47 ms | 839 us |
| 1.73 | sdim_state | clifft_best | surface_d5_no_t | prepared | 1024 | 160 us | 92.4 us |
| 1.72 | sdim_normal | clifft_best | surface_d5_no_t | prepared | 1024 | 159 us | 92.4 us |
| 1.70 | sdim_normal | clifft_best | cultivation_d3_rate | prepared | 1024 | 83.7 us | 49.2 us |
| 1.67 | sdim_normal | clifft_best | cultivation_d3_no_t | prepared | 1024 | 84.8 us | 50.7 us |
| 1.67 | sdim_state | clifft_best | ch_cultivation | prepared | 1024 | 35.5 us | 21.3 us |
| 1.66 | sdim_normal | clifft_best | ch_cultivation | prepared | 1024 | 35.3 us | 21.3 us |
| 1.66 | sdim_state | clifft_best | cultivation_d3_rate | prepared | 1024 | 81.6 us | 49.2 us |
| 1.64 | sdim_state | clifft_best | cultivation_d3_no_t | prepared | 1024 | 83.2 us | 50.7 us |
| 1.62 | sdim_state | clifft_best | random_n12_t40_m60_1 | whole | 20000 | 40.5 ms | 25 ms |
| 1.62 | sdim_normal | clifft_best | ex422_obs | whole | 1 | 746 us | 461 us |
| 1.62 | sdim_normal | clifft_best | ex422_obs | prepared | 1024 | 37.8 us | 23.3 us |
| 1.60 | sdim_normal | clifft_best | ex422_obs | whole | 1000 | 773 us | 483 us |
| 1.59 | sdim_normal | clifft_best | ch_cultivation | whole | 1 | 495 us | 311 us |
| 1.59 | sdim_state | clifft_best | miniature_oracle | prepared | 1024 | 37.7 us | 23.7 us |
| 1.58 | sdim_normal | clifft_best | code_switching_rate_noobs | whole | 1000 | 2.26 ms | 1.43 ms |
| 1.58 | sdim_state | clifft_best | random_n12_t40_m60_1 | whole | 1000 | 8.9 ms | 5.63 ms |
| 1.58 | sdim_normal | clifft_best | miniature_oracle | prepared | 1024 | 37.4 us | 23.7 us |
| 1.57 | sdim_normal | clifft_best | mirror_n12_t8 | prepared | 1024 | 55.4 us | 35.3 us |
| 1.55 | sdim_normal | clifft_best | code_switching_rate_noobs | whole | 1 | 2.2 ms | 1.42 ms |
| 1.55 | sdim_state | clifft_best | ex422_obs | prepared | 1024 | 36.1 us | 23.3 us |
| 1.51 | sdim_state | clifft_best | random_n8_t24_m24_1 | whole | 1 | 2.4 ms | 1.59 ms |
| 1.48 | sdim_normal | clifft_best | ch_cultivation | whole | 1000 | 506 us | 341 us |
| 1.44 | sdim_normal | clifft_best | code_switching_rate_noobs | whole | 20000 | 2.64 ms | 1.83 ms |
| 1.43 | sdim_state | clifft_best | mirror_n12_t8 | prepared | 1024 | 50.7 us | 35.3 us |
| 1.42 | sdim_state | clifft_best | distillation_15_1_3_gatenoise | prepared | 1024 | 53.5 us | 37.7 us |
| 1.40 | sdim_normal | clifft_best | miniature_oracle | whole | 1 | 674 us | 482 us |
| 1.38 | sdim_normal | clifft_best | distillation_15_1_3_gatenoise | prepared | 1024 | 52 us | 37.7 us |
| 1.36 | sdim_normal | clifft_best | miniature_oracle | whole | 1000 | 700 us | 514 us |
| 1.32 | sdim_normal | clifft_best | ccz_toy_obs_p5 | whole | 1000 | 668 us | 505 us |
| 1.32 | sdim_state | clifft_best | random_n12_t40_m60_0 | whole | 1000 | 7.42 ms | 5.63 ms |
| 1.32 | sdim_state | clifft_best | random_n8_t24_m24_1 | whole | 1000 | 2.61 ms | 1.98 ms |
| 1.30 | sdim_normal | clifft_best | ccz_toy | whole | 1000 | 561 us | 430 us |
| 1.28 | sdim_normal | clifft_best | ccz_toy | whole | 1 | 519 us | 406 us |
| 1.27 | sdim_state | clifft_best | random_n12_t40_m60_2 | prepared | 1024 | 917 us | 722 us |
| 1.27 | sdim_state | clifft_best | random_n12_t40_m60_2 | whole | 20000 | 24.1 ms | 19 ms |
| 1.25 | sdim_state | clifft_best | random_n8_t24_m24_2 | whole | 1 | 2.31 ms | 1.85 ms |
| 1.25 | sdim_normal | clifft_best | ccz_toy_obs_p5 | whole | 1 | 564 us | 452 us |
| 1.25 | sdim_normal | clifft_best | cultivation_d3 | prepared | 1024 | 111 us | 88.8 us |
| 1.22 | sdim_normal | clifft_best | built_cultivation_d3_fixed | prepared | 1024 | 64 us | 52.6 us |
| 1.21 | sdim_state | clifft_best | built_cultivation_d3_fixed | prepared | 1024 | 63.7 us | 52.6 us |
| 1.20 | sdim_normal | clifft_best | ccz_toy_obs | whole | 1 | 535 us | 445 us |
| 1.20 | sdim_state | clifft_best | random_n8_t24_m24_0 | whole | 1 | 2.44 ms | 2.03 ms |
| 1.18 | sdim_state | clifft_best | random_n12_t40_m60_2 | whole | 1000 | 6.58 ms | 5.56 ms |
| 1.17 | sdim_state | clifft_best | random_n8_t24_m24_2 | whole | 1000 | 2.56 ms | 2.18 ms |
| 1.17 | sdim_state | clifft_best | cultivation_d3 | prepared | 1024 | 104 us | 88.8 us |
| 1.16 | sdim_state | clifft_best | random_n6_t12_m12_0 | whole | 20000 | 2.15 ms | 1.85 ms |
| 1.16 | sdim_state | clifft_best | ch_cultivation | whole | 1 | 360 us | 311 us |
| 1.14 | sdim_state | clifft_best | random_n12_t40_m60_1 | whole | 1 | 5.05 ms | 4.42 ms |
| 1.14 | sdim_normal | clifft_best | tdag_cycle | whole | 20000 | 1.18 ms | 1.03 ms |
| 1.13 | sdim_state | clifft_best | random_n12_t40_m60_2 | prepared | 65536 | 53.1 ms | 46.8 ms |
| 1.13 | sdim_normal | clifft_best | cultivation_d3_faithful | prepared | 1024 | 99.5 us | 88.3 us |
| 1.12 | sdim_state | clifft_best | random_n12_t40_m60_1 | prepared | 1024 | 1.05 ms | 940 us |
| 1.11 | sdim_normal | clifft_best | cultivation_d3_rate | whole | 20000 | 3.45 ms | 3.12 ms |
| 1.10 | sdim_state | clifft_best | code_switching_faithful_noobs | prepared | 1024 | 62.8 us | 57 us |
| 1.10 | sdim_state | clifft_best | cultivation_d3_faithful | prepared | 1024 | 97 us | 88.3 us |
| 1.10 | sdim_normal | clifft_best | code_switching_faithful_noobs | prepared | 1024 | 62.6 us | 57 us |
| 1.10 | sdim_state | clifft_best | tdag_cycle | whole | 20000 | 1.13 ms | 1.03 ms |
| 1.08 | sdim_state | clifft_best | random_n12_t40_m60_0 | whole | 1 | 4.87 ms | 4.49 ms |
| 1.08 | sdim_normal | clifft_best | toy2obs | whole | 1000 | 805 us | 744 us |
| 1.08 | sdim_normal | clifft_best | toy2obs | whole | 1 | 763 us | 706 us |
| 1.07 | sdim_state | clifft_best | random_n8_t24_m24_0 | whole | 1000 | 2.4 ms | 2.24 ms |

## Not taken or not finished

| circuit | tool | reason |
|---|---|---|
| random_n12_t8 | sdim_normal | MagicCircuitError: NONCOMMUTING_T_GATES: T at instruction 101 (qudit 2) and T at instruction 334 (qudit 6) have axes tha |
| random_n20_t12 | sdim_normal | MagicCircuitError: NONCOMMUTING_T_GATES: T at instruction 101 (qudit 15) and T at instruction 429 (qudit 19) have axes t |
| built_cultivation_d3_random | sdim_state | MagicCircuitError: NONDETERMINISTIC_DETECTOR: These detectors / observables are random without noise, so the circuit has |
| built_cultivation_d3_random | sdim_normal | MagicCircuitError: NONDETERMINISTIC_DETECTOR: These detectors / observables are random without noise, so the circuit has |
| built_cultivation_d5_random | sdim_state | MagicCircuitError: NONDETERMINISTIC_DETECTOR: These detectors / observables are random without noise, so the circuit has |
| built_cultivation_d5_random | sdim_normal | MagicCircuitError: NONDETERMINISTIC_DETECTOR: These detectors / observables are random without noise, so the circuit has |
| built_cultivation_d7_random | sdim_state | MagicCircuitError: NONDETERMINISTIC_DETECTOR: These detectors / observables are random without noise, so the circuit has |
| built_cultivation_d7_random | sdim_normal | MagicCircuitError: NONDETERMINISTIC_DETECTOR: These detectors / observables are random without noise, so the circuit has |
| built_distillation_14_to_2_random | sdim_state | MagicCircuitError: NONDETERMINISTIC_DETECTOR: These detectors / observables are random without noise, so the circuit has |
| built_distillation_14_to_2_random | sdim_normal | MagicCircuitError: NONDETERMINISTIC_DETECTOR: These detectors / observables are random without noise, so the circuit has |
| built_distillation_15_to_1_random | sdim_state | MagicCircuitError: NONDETERMINISTIC_DETECTOR: These detectors / observables are random without noise, so the circuit has |
| built_distillation_15_to_1_random | sdim_normal | MagicCircuitError: NONDETERMINISTIC_DETECTOR: These detectors / observables are random without noise, so the circuit has |
| built_distillation_20_to_4_random | sdim_state | MagicCircuitError: NONDETERMINISTIC_DETECTOR: These detectors / observables are random without noise, so the circuit has |
| built_distillation_20_to_4_random | sdim_normal | MagicCircuitError: NONDETERMINISTIC_DETECTOR: These detectors / observables are random without noise, so the circuit has |
| random_n12_t40_m60_0 | sdim_normal | MagicCircuitError: NONCOMMUTING_T_GATES: T at instruction 27 (qudit 4) and T at instruction 162 (qudit 10) have axes tha |
| random_n12_t40_m60_1 | sdim_normal | MagicCircuitError: NONCOMMUTING_T_GATES: T at instruction 27 (qudit 9) and T at instruction 332 (qudit 7) have axes that |
| random_n12_t40_m60_2 | sdim_normal | MagicCircuitError: NONCOMMUTING_T_GATES: T at instruction 136 (qudit 8) and T at instruction 252 (qudit 7) have axes tha |
| random_n6_t12_m12_0 | sdim_normal | MagicCircuitError: NONCOMMUTING_T_GATES: T at instruction 21 (qudit 2) and T at instruction 188 (qudit 3) have axes that |
| random_n6_t12_m12_1 | sdim_normal | MagicCircuitError: NONCOMMUTING_T_GATES: T at instruction 12 (qudit 0) and T at instruction 96 (qudit 0) have axes that  |
| random_n6_t12_m12_2 | sdim_normal | MagicCircuitError: NONCOMMUTING_T_GATES: T at instruction 105 (qudit 0) and T at instruction 128 (qudit 5) have axes tha |
| random_n8_t24_m24_0 | sdim_normal | MagicCircuitError: NONCOMMUTING_T_GATES: T at instruction 14 (qudit 2) and T at instruction 67 (qudit 7) have axes that  |
| random_n8_t24_m24_1 | sdim_normal | MagicCircuitError: NONCOMMUTING_T_GATES: T at instruction 14 (qudit 5) and T at instruction 327 (qudit 4) have axes that |
| random_n8_t24_m24_2 | sdim_normal | MagicCircuitError: NONCOMMUTING_T_GATES: T at instruction 41 (qudit 0) and T at instruction 71 (qudit 2) have axes that  |
| ch_cultivation | tsim | ValueError: Gate not found: 'CH' |
