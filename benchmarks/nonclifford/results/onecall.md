# Whole calls and second calls

sdim is `4d4fa795` of `t-gate-sampler-in-one-call` and sdim_base is `091d9e76`, both built locally.
Both are called through the public `compile_sampler`. Circuits whose T gates do not commute need the
private `_state=True`, which sends them to the state engine (`StateSampler`).
`compile_sampler` refuses those of them with detectors that are random without noise, so their rows use
the engine built without that check ("not strict", raw values). Only the untimed first call pays for
the refusal. All other circuits go to the normal path (`MagicSampler`). clifft_best is, for each cell,
the fastest of the default, `sharing=True` and `reconstruction=True`. A whole call is compile and N shots
from the text. A prepared call is N shots from a compiled sampler after one draw. No sampler
post-selects here. The rows against sdim_base read as sdim against sdim_base.

The 4-thread cell surface_d11_no_t, prepared, 65536 shots, against sdim_base (1.38 here) does not repeat.
In nine alternated rounds of 15 calls the median was 10.66 ms for sdim and 10.61 ms for sdim_base. The
other 4-thread cells of this size were not repeated.


## One thread

| tool | versions and instruction set |
|---|---|
| sdim | commit 4d4fa7951181, isa avx512 |
| sdim_base | commit 091d9e766a1f, isa avx512 |
| clifft | clifft 0.15.0, isa avx512 |
| clifft_share | clifft 0.15.0, isa avx512 |
| clifft_recon | clifft 0.15.0, isa avx512 |
| tsim | bloqade-tsim 1.1.0, jax 0.12.2, numba 0.68.1, isa host CPU through numba and XLA |

### Won, tied and lost

| against | call | won | tied | lost |
|---|---|---:|---:|---:|
| clifft_best | whole | 115 | 2 | 15 |
| clifft_best | prepared | 80 | 5 | 3 |
| tsim | whole | 129 | 0 | 0 |
| tsim | prepared | 86 | 0 | 0 |
| sdim_base | whole | 111 | 21 | 0 |
| sdim_base | prepared | 0 | 75 | 13 |

### Every lost cell, largest first

| times | against | circuit | engine | call | shots | sdim | other | cause |
|---:|---|---|---|---|---:|---:|---:|---|
| 2.85 | clifft_best | random_n6_t12_m12_2 | StateSampler, not strict | prepared | 1024 | 42.5 us | 14.9 us | preparation (fixed cost of a call) |
| 2.12 | clifft_best | built_distillation_15_to_1_fixed | MagicSampler | whole | 20000 | 397 us | 187 us | preparation |
| 2.08 | clifft_best | built_distillation_15_to_1_fixed | MagicSampler | whole | 1 | 211 us | 102 us | preparation |
| 2.02 | clifft_best | built_distillation_14_to_2_fixed | MagicSampler | whole | 1 | 201 us | 99.6 us | preparation |
| 1.90 | clifft_best | built_distillation_15_to_1_fixed | MagicSampler | whole | 1000 | 208 us | 110 us | preparation |
| 1.84 | clifft_best | built_distillation_14_to_2_fixed | MagicSampler | whole | 20000 | 402 us | 219 us | preparation |
| 1.77 | clifft_best | built_distillation_14_to_2_fixed | MagicSampler | whole | 1000 | 193 us | 109 us | preparation |
| 1.71 | clifft_best | built_distillation_20_to_4_fixed | MagicSampler | whole | 1 | 250 us | 146 us | preparation |
| 1.59 | clifft_best | built_distillation_20_to_4_fixed | MagicSampler | whole | 20000 | 441 us | 276 us | preparation |
| 1.59 | clifft_best | random_n12_t40_m60_1 | StateSampler, not strict | whole | 20000 | 35.2 ms | 22.1 ms | rows |
| 1.55 | clifft_best | distillation_15_1_3 | MagicSampler | whole | 20000 | 395 us | 254 us | rows |
| 1.54 | clifft_best | built_distillation_20_to_4_fixed | MagicSampler | whole | 1000 | 239 us | 155 us | preparation |
| 1.25 | clifft_best | distillation_15_1_3 | MagicSampler | whole | 1 | 218 us | 174 us | preparation |
| 1.18 | sdim_base | ch_cultivation | MagicSampler | prepared | 1024 | 7.58 us | 6.42 us |  |
| 1.17 | clifft_best | distillation_15_1_3 | MagicSampler | whole | 1000 | 208 us | 177 us | preparation |
| 1.17 | clifft_best | random_n12_t40_m60_2 | StateSampler, not strict | prepared | 1024 | 763 us | 653 us | preparation (fixed cost of a call) |
| 1.15 | clifft_best | tdag_cycle | MagicSampler | prepared | 1024 | 45.7 us | 39.8 us | preparation (fixed cost of a call) |
| 1.13 | clifft_best | random_n12_t40_m60_1 | StateSampler, not strict | whole | 1000 | 5.89 ms | 5.23 ms | rows |
| 1.12 | sdim_base | built_distillation_15_to_1_fixed | MagicSampler | prepared | 1024 | 7.76 us | 6.95 us |  |
| 1.10 | sdim_base | miniature_oracle | MagicSampler | prepared | 1024 | 8.27 us | 7.52 us |  |
| 1.08 | sdim_base | random_n8_t24_m24_1 | StateSampler, not strict | prepared | 1024 | 64.7 us | 59.9 us |  |
| 1.07 | sdim_base | random_n6_t12_m12_0 | StateSampler, not strict | prepared | 1024 | 52.2 us | 48.5 us |  |
| 1.07 | sdim_base | cultivation_d3 | MagicSampler | prepared | 65536 | 1.49 ms | 1.39 ms |  |
| 1.07 | sdim_base | random_n6_t12_m12_2 | StateSampler, not strict | prepared | 1024 | 42.5 us | 39.6 us |  |
| 1.07 | clifft_best | random_n12_t40_m60_2 | StateSampler, not strict | whole | 20000 | 18.9 ms | 17.7 ms | rows |
| 1.06 | sdim_base | random_n6_t12_m12_1 | StateSampler, not strict | prepared | 1024 | 52.8 us | 49.7 us |  |
| 1.06 | sdim_base | ccz_toy_obs | MagicSampler | prepared | 1024 | 13.1 us | 12.4 us |  |
| 1.06 | sdim_base | random_n8_t24_m24_0 | StateSampler, not strict | prepared | 1024 | 66.4 us | 62.9 us |  |
| 1.05 | sdim_base | random_n8_t24_m24_2 | StateSampler, not strict | prepared | 1024 | 64.5 us | 61.6 us |  |
| 1.03 | sdim_base | random_n12_t8 | StateSampler, not strict | prepared | 1024 | 74.1 us | 71.6 us |  |
| 1.03 | sdim_base | color5_cultivation | MagicSampler | prepared | 65536 | 11.8 ms | 11.5 ms |  |

### Tied cells

| times | against | circuit | engine | call | shots | sdim | other | cause |
|---:|---|---|---|---|---:|---:|---:|---|
| 1.09 | sdim_base | ex422_obs | MagicSampler | prepared | 1024 | 6.31 us | 5.79 us |  |
| 1.09 | sdim_base | built_cultivation_d7_fixed | MagicSampler | prepared | 1024 | 1.75 ms | 1.61 ms |  |
| 1.06 | sdim_base | built_distillation_14_to_2_fixed | MagicSampler | prepared | 1024 | 7.36 us | 6.91 us |  |
| 1.06 | sdim_base | rm15rep | MagicSampler | prepared | 1024 | 37.4 us | 35.4 us |  |
| 1.06 | sdim_base | surface_d5_no_t | MagicSampler | prepared | 65536 | 1.9 ms | 1.8 ms |  |
| 1.04 | sdim_base | cultivation_d3 | MagicSampler | prepared | 1024 | 40.2 us | 38.5 us |  |
| 1.04 | sdim_base | random_n12_t40_m60_1 | StateSampler, not strict | prepared | 1024 | 931 us | 892 us |  |
| 1.04 | sdim_base | cultivation_d3_faithful | MagicSampler | prepared | 1024 | 39.8 us | 38.3 us |  |
| 1.04 | sdim_base | random_n6_t12_m12_0 | StateSampler, not strict | whole | 20000 | 1.1 ms | 1.06 ms |  |
| 1.04 | sdim_base | ccz_toy | MagicSampler | prepared | 1024 | 12.3 us | 11.9 us |  |
| 1.03 | clifft_best | random_n12_t40_m60_2 | StateSampler, not strict | prepared | 65536 | 42.9 ms | 41.6 ms |  |
| 1.03 | sdim_base | color5_cultivation | MagicSampler | prepared | 1024 | 282 us | 274 us |  |
| 1.03 | sdim_base | surface_d5_no_t | MagicSampler | prepared | 1024 | 68.5 us | 66.5 us |  |
| 1.02 | sdim_base | cultivation_d5_p0.0005 | MagicSampler | prepared | 65536 | 6.63 ms | 6.47 ms |  |
| 1.02 | sdim_base | cultivation_d3_faithful | MagicSampler | prepared | 65536 | 1.4 ms | 1.37 ms |  |
| 1.02 | sdim_base | distillation_15_1_3 | MagicSampler | prepared | 1024 | 7.26 us | 7.1 us |  |
| 1.02 | sdim_base | rm15rep | MagicSampler | prepared | 65536 | 1.23 ms | 1.21 ms |  |
| 1.02 | sdim_base | distillation_15_1_3 | MagicSampler | prepared | 65536 | 67.3 us | 65.9 us |  |
| 1.02 | clifft_best | tdag_cycle | MagicSampler | whole | 1 | 135 us | 132 us |  |
| 1.02 | sdim_base | distillation_15_1_3_gatenoise | MagicSampler | prepared | 1024 | 17 us | 16.7 us |  |
| 1.02 | sdim_base | cultivation_d5 | MagicSampler | prepared | 1024 | 300 us | 295 us |  |
| 1.02 | sdim_base | random_n8_t24_m24_2 | StateSampler, not strict | prepared | 65536 | 1.6 ms | 1.57 ms |  |
| 1.02 | sdim_base | ccz_toy_obs | MagicSampler | whole | 20000 | 488 us | 479 us |  |
| 1.02 | sdim_base | toy2obs | MagicSampler | prepared | 1024 | 31.8 us | 31.3 us |  |
| 1.02 | sdim_base | ch_cultivation | MagicSampler | prepared | 65536 | 67.2 us | 66.1 us |  |
| 1.02 | sdim_base | ccz_toy_obs_p5 | MagicSampler | prepared | 1024 | 35.5 us | 35 us |  |
| 1.01 | sdim_base | built_distillation_20_to_4_fixed | MagicSampler | prepared | 1024 | 8 us | 7.89 us |  |
| 1.01 | sdim_base | ex422_obs | MagicSampler | prepared | 65536 | 47.4 us | 46.7 us |  |
| 1.01 | sdim_base | built_cultivation_d5_fixed | MagicSampler | prepared | 65536 | 3.53 ms | 3.48 ms |  |
| 1.01 | clifft_best | random_n12_t40_m60_1 | StateSampler, not strict | prepared | 1024 | 931 us | 920 us |  |
| 1.01 | sdim_base | code_switching_rate_noobs | MagicSampler | prepared | 1024 | 19.3 us | 19 us |  |
| 1.01 | sdim_base | cultivation_d3_no_t | MagicSampler | prepared | 1024 | 30.9 us | 30.5 us |  |
| 1.01 | sdim_base | random_n8_t24_m24_1 | StateSampler, not strict | prepared | 65536 | 1.58 ms | 1.56 ms |  |
| 1.01 | sdim_base | random_n6_t12_m12_1 | StateSampler, not strict | prepared | 65536 | 1.03 ms | 1.02 ms |  |
| 1.01 | sdim_base | random_n6_t12_m12_0 | StateSampler, not strict | prepared | 65536 | 933 us | 924 us |  |
| 1.01 | sdim_base | code_switching_faithful_noobs | MagicSampler | prepared | 1024 | 23.5 us | 23.3 us |  |
| 1.01 | sdim_base | random_n6_t12_m12_2 | StateSampler, not strict | prepared | 65536 | 485 us | 481 us |  |
| 1.01 | sdim_base | code_switching_rate_noobs | MagicSampler | prepared | 65536 | 621 us | 616 us |  |
| 1.01 | sdim_base | random_n12_t40_m60_2 | StateSampler, not strict | prepared | 1024 | 763 us | 758 us |  |
| 1.01 | sdim_base | built_distillation_20_to_4_fixed | MagicSampler | prepared | 65536 | 80.6 us | 80.1 us |  |
| 1.01 | sdim_base | built_cultivation_d3_fixed | MagicSampler | prepared | 1024 | 24.2 us | 24 us |  |
| 1.01 | sdim_base | random_n12_t40_m60_0 | StateSampler, not strict | prepared | 1024 | 706 us | 702 us |  |
| 1.01 | sdim_base | tdag_cycle | MagicSampler | prepared | 1024 | 45.7 us | 45.4 us |  |
| 1.00 | sdim_base | cultivation_d3_rate | MagicSampler | prepared | 65536 | 957 us | 953 us |  |
| 1.00 | sdim_base | ccz_toy_obs | MagicSampler | prepared | 65536 | 343 us | 342 us |  |
| 1.00 | sdim_base | built_distillation_14_to_2_fixed | MagicSampler | prepared | 65536 | 74 us | 73.7 us |  |
| 1.00 | sdim_base | random_n12_t40_m60_0 | StateSampler, not strict | prepared | 65536 | 41.9 ms | 41.8 ms |  |
| 1.00 | sdim_base | built_cultivation_d5_fixed | MagicSampler | prepared | 1024 | 82.6 us | 82.4 us |  |
| 1.00 | sdim_base | surface_d11_no_t | MagicSampler | prepared | 65536 | 32 ms | 32 ms |  |
| 1.00 | sdim_base | random_n8_t24_m24_0 | StateSampler, not strict | prepared | 65536 | 1.78 ms | 1.78 ms |  |
| 1.00 | sdim_base | random_n12_t40_m60_2 | StateSampler, not strict | prepared | 65536 | 42.9 ms | 42.9 ms |  |
| 1.00 | sdim_base | random_n20_t12 | StateSampler, not strict | prepared | 1024 | 87.2 us | 87.2 us |  |
| 1.00 | sdim_base | built_cultivation_d3_fixed | MagicSampler | prepared | 65536 | 850 us | 849 us |  |
| 1.00 | sdim_base | tdag_cycle | MagicSampler | prepared | 65536 | 1.72 ms | 1.72 ms |  |
| 1.00 | sdim_base | cultivation_d3_no_t | MagicSampler | prepared | 65536 | 945 us | 945 us |  |
| 1.00 | sdim_base | built_cultivation_d7_fixed | MagicSampler | prepared | 65536 | 74.9 ms | 75 ms |  |
| 1.00 | sdim_base | random_n12_t8 | StateSampler, not strict | prepared | 65536 | 2.02 ms | 2.02 ms |  |
| 1.00 | sdim_base | toy2obs | MagicSampler | prepared | 65536 | 1.03 ms | 1.03 ms |  |
| 1.00 | sdim_base | ccz_toy | MagicSampler | prepared | 65536 | 295 us | 296 us |  |
| 1.00 | sdim_base | distillation_15_1_3_gatenoise | MagicSampler | prepared | 65536 | 453 us | 455 us |  |
| 1.00 | sdim_base | random_n12_t40_m60_1 | StateSampler, not strict | whole | 20000 | 35.2 ms | 35.4 ms |  |
| 1.00 | sdim_base | cultivation_d5 | MagicSampler | prepared | 65536 | 12.9 ms | 13 ms |  |
| 1.00 | sdim_base | built_distillation_15_to_1_fixed | MagicSampler | prepared | 65536 | 79.3 us | 79.7 us |  |
| 0.99 | sdim_base | random_n12_t8 | StateSampler, not strict | whole | 20000 | 1.99 ms | 2 ms |  |
| 0.99 | sdim_base | miniature_oracle | MagicSampler | prepared | 65536 | 107 us | 107 us |  |
| 0.99 | sdim_base | memory_d3_t3 | MagicSampler | prepared | 1024 | 21.3 us | 21.5 us |  |
| 0.99 | sdim_base | mirror_n12_t8 | MagicSampler | prepared | 65536 | 510 us | 514 us |  |
| 0.99 | sdim_base | cultivation_d3_rate | MagicSampler | prepared | 1024 | 31 us | 31.2 us |  |
| 0.99 | sdim_base | mirror_n12_t8 | MagicSampler | prepared | 1024 | 16.5 us | 16.6 us |  |
| 0.99 | sdim_base | surface_d11_no_t | MagicSampler | prepared | 1024 | 540 us | 546 us |  |
| 0.99 | sdim_base | random_n12_t40_m60_1 | StateSampler, not strict | prepared | 65536 | 47.8 ms | 48.4 ms |  |
| 0.99 | sdim_base | random_n12_t8 | StateSampler, not strict | whole | 1 | 1.22 ms | 1.23 ms |  |
| 0.99 | sdim_base | cultivation_d3_p0.0005 | MagicSampler | prepared | 65536 | 898 us | 910 us |  |
| 0.99 | clifft_best | ccz_toy_obs_p5 | MagicSampler | prepared | 1024 | 35.5 us | 36 us |  |
| 0.98 | sdim_base | random_n12_t40_m60_0 | StateSampler, not strict | whole | 20000 | 19.9 ms | 20.3 ms |  |
| 0.98 | sdim_base | ccz_toy_obs_p5 | MagicSampler | prepared | 65536 | 1.34 ms | 1.36 ms |  |
| 0.98 | clifft_best | random_n6_t12_m12_0 | StateSampler, not strict | prepared | 1024 | 52.2 us | 53.2 us |  |
| 0.98 | sdim_base | random_n20_t12 | StateSampler, not strict | prepared | 65536 | 2.81 ms | 2.87 ms |  |
| 0.98 | sdim_base | cultivation_d3_p0.0005 | MagicSampler | prepared | 1024 | 26 us | 26.6 us |  |
| 0.98 | sdim_base | memory_d5_t5 | MagicSampler | prepared | 65536 | 2.5 ms | 2.56 ms |  |
| 0.97 | sdim_base | random_n20_t12 | StateSampler, not strict | whole | 20000 | 3.09 ms | 3.17 ms |  |
| 0.97 | sdim_base | memory_d3_t3 | MagicSampler | prepared | 65536 | 645 us | 662 us |  |
| 0.97 | sdim_base | code_switching_faithful_noobs | MagicSampler | prepared | 65536 | 746 us | 768 us |  |
| 0.97 | sdim_base | mirror_n20_t12 | MagicSampler | prepared | 65536 | 1.57 ms | 1.62 ms |  |
| 0.97 | sdim_base | built_cultivation_d7_fixed | MagicSampler | whole | 20000 | 42.4 ms | 43.8 ms |  |
| 0.97 | sdim_base | cultivation_d5_p0.0005 | MagicSampler | prepared | 1024 | 150 us | 155 us |  |
| 0.97 | sdim_base | random_n8_t24_m24_2 | StateSampler, not strict | whole | 20000 | 2.32 ms | 2.4 ms |  |
| 0.96 | sdim_base | random_n6_t12_m12_2 | StateSampler, not strict | whole | 1 | 563 us | 584 us |  |
| 0.96 | sdim_base | random_n12_t8 | StateSampler, not strict | whole | 1000 | 1.32 ms | 1.37 ms |  |
| 0.96 | sdim_base | ccz_toy | MagicSampler | whole | 20000 | 435 us | 452 us |  |
| 0.96 | sdim_base | mirror_n20_t12 | MagicSampler | whole | 20000 | 3.36 ms | 3.5 ms |  |
| 0.96 | sdim_base | cultivation_d3_faithful | MagicSampler | whole | 20000 | 1.86 ms | 1.94 ms |  |
| 0.95 | clifft_best | built_cultivation_d7_fixed | MagicSampler | prepared | 1024 | 1.75 ms | 1.83 ms |  |
| 0.95 | sdim_base | random_n8_t24_m24_1 | StateSampler, not strict | whole | 1000 | 1.28 ms | 1.34 ms |  |
| 0.95 | sdim_base | random_n12_t40_m60_2 | StateSampler, not strict | whole | 20000 | 18.9 ms | 19.9 ms |  |
| 0.95 | sdim_base | surface_d11_no_t | MagicSampler | whole | 20000 | 21.7 ms | 22.9 ms |  |
| 0.94 | sdim_base | mirror_n20_t12 | MagicSampler | prepared | 1024 | 36 us | 38.1 us |  |
| 0.94 | sdim_base | random_n8_t24_m24_1 | StateSampler, not strict | whole | 20000 | 1.73 ms | 1.83 ms |  |
| 0.94 | clifft_best | random_n12_t40_m60_0 | StateSampler, not strict | whole | 20000 | 19.9 ms | 21.3 ms |  |
| 0.93 | sdim_base | memory_d5_t5 | MagicSampler | prepared | 1024 | 67.5 us | 72.6 us |  |
| 0.93 | sdim_base | random_n8_t24_m24_2 | StateSampler, not strict | whole | 1000 | 1.39 ms | 1.51 ms |  |
| 0.89 | sdim_base | rm15rep | MagicSampler | whole | 20000 | 998 us | 1.12 ms |  |
| 0.87 | sdim_base | random_n12_t40_m60_0 | StateSampler, not strict | whole | 1 | 2.47 ms | 2.84 ms |  |

### Not taken or not finished

| circuit | tool | reason |
|---|---|---|
| ch_cultivation | tsim | ValueError: Gate not found: 'CH' |
| built_cultivation_d3_random | sdim | MagicCircuitError: NONDETERMINISTIC_DETECTOR: These detectors / observables are random without noise, so the circuit has |
| built_cultivation_d3_random | sdim_base | MagicCircuitError: NONDETERMINISTIC_DETECTOR: These detectors / observables are random without noise, so the circuit has |
| built_cultivation_d5_random | sdim | MagicCircuitError: NONDETERMINISTIC_DETECTOR: These detectors / observables are random without noise, so the circuit has |
| built_cultivation_d5_random | sdim_base | MagicCircuitError: NONDETERMINISTIC_DETECTOR: These detectors / observables are random without noise, so the circuit has |
| built_cultivation_d7_random | sdim | MagicCircuitError: NONDETERMINISTIC_DETECTOR: These detectors / observables are random without noise, so the circuit has |
| built_cultivation_d7_random | sdim_base | MagicCircuitError: NONDETERMINISTIC_DETECTOR: These detectors / observables are random without noise, so the circuit has |
| built_distillation_14_to_2_random | sdim | MagicCircuitError: NONDETERMINISTIC_DETECTOR: These detectors / observables are random without noise, so the circuit has |
| built_distillation_14_to_2_random | sdim_base | MagicCircuitError: NONDETERMINISTIC_DETECTOR: These detectors / observables are random without noise, so the circuit has |
| built_distillation_15_to_1_random | sdim | MagicCircuitError: NONDETERMINISTIC_DETECTOR: These detectors / observables are random without noise, so the circuit has |
| built_distillation_15_to_1_random | sdim_base | MagicCircuitError: NONDETERMINISTIC_DETECTOR: These detectors / observables are random without noise, so the circuit has |
| built_distillation_20_to_4_random | sdim | MagicCircuitError: NONDETERMINISTIC_DETECTOR: These detectors / observables are random without noise, so the circuit has |
| built_distillation_20_to_4_random | sdim_base | MagicCircuitError: NONDETERMINISTIC_DETECTOR: These detectors / observables are random without noise, so the circuit has |

## 4 threads

| tool | versions and instruction set |
|---|---|
| sdim | commit 4d4fa7951181, isa avx512 |
| sdim_base | commit 091d9e766a1f, isa avx512 |
| clifft | clifft 0.15.0, isa avx512 |
| clifft_share | clifft 0.15.0, isa avx512 |
| clifft_recon | clifft 0.15.0, isa avx512 |

### Won, tied and lost

| against | call | won | tied | lost |
|---|---|---:|---:|---:|
| clifft_best | whole | 112 | 7 | 13 |
| clifft_best | prepared | 76 | 3 | 9 |
| sdim_base | whole | 114 | 16 | 2 |
| sdim_base | prepared | 3 | 72 | 13 |

### Every lost cell, largest first

| times | against | circuit | engine | call | shots | sdim | other | cause |
|---:|---|---|---|---|---:|---:|---:|---|
| 2.41 | clifft_best | random_n12_t40_m60_1 | StateSampler, not strict | prepared | 65536 | 46.5 ms | 19.3 ms | threads (not lost on one thread) |
| 2.40 | clifft_best | random_n12_t40_m60_2 | StateSampler, not strict | prepared | 1024 | 699 us | 291 us | preparation (fixed cost of a call) |
| 2.07 | clifft_best | random_n12_t40_m60_0 | StateSampler, not strict | prepared | 1024 | 688 us | 333 us | threads (not lost on one thread) |
| 1.95 | clifft_best | built_distillation_14_to_2_fixed | MagicSampler | whole | 1 | 206 us | 105 us | preparation |
| 1.84 | clifft_best | random_n6_t12_m12_2 | StateSampler, not strict | prepared | 1024 | 27.7 us | 15 us | rows |
| 1.81 | clifft_best | built_distillation_15_to_1_fixed | MagicSampler | whole | 1 | 192 us | 106 us | preparation |
| 1.79 | clifft_best | random_n12_t40_m60_1 | StateSampler, not strict | whole | 20000 | 19.6 ms | 11 ms | rows |
| 1.79 | clifft_best | built_distillation_14_to_2_fixed | MagicSampler | whole | 1000 | 202 us | 113 us | preparation |
| 1.68 | clifft_best | built_distillation_15_to_1_fixed | MagicSampler | whole | 1000 | 192 us | 114 us | preparation |
| 1.56 | clifft_best | built_distillation_20_to_4_fixed | MagicSampler | whole | 1 | 237 us | 151 us | preparation |
| 1.47 | clifft_best | built_distillation_20_to_4_fixed | MagicSampler | whole | 1000 | 237 us | 162 us | preparation |
| 1.46 | clifft_best | random_n6_t12_m12_2 | StateSampler, not strict | prepared | 65536 | 463 us | 317 us | threads (not lost on one thread) |
| 1.45 | clifft_best | built_distillation_15_to_1_fixed | MagicSampler | whole | 20000 | 389 us | 268 us | preparation |
| 1.38 | sdim_base | surface_d11_no_t | MagicSampler | prepared | 65536 | 12.2 ms | 8.86 ms |  |
| 1.36 | clifft_best | random_n12_t8 | StateSampler, not strict | prepared | 65536 | 1.84 ms | 1.35 ms | threads (not lost on one thread) |
| 1.35 | clifft_best | random_n12_t40_m60_0 | StateSampler, not strict | whole | 20000 | 12.8 ms | 9.46 ms | threads (not lost on one thread) |
| 1.26 | clifft_best | random_n12_t40_m60_2 | StateSampler, not strict | whole | 20000 | 10.9 ms | 8.62 ms | rows |
| 1.25 | sdim_base | memory_d3_t3 | MagicSampler | prepared | 65536 | 353 us | 282 us |  |
| 1.23 | clifft_best | built_distillation_20_to_4_fixed | MagicSampler | whole | 20000 | 444 us | 362 us | preparation |
| 1.22 | sdim_base | cultivation_d3_faithful | MagicSampler | prepared | 65536 | 570 us | 469 us |  |
| 1.21 | clifft_best | tdag_cycle | MagicSampler | whole | 20000 | 987 us | 813 us | threads (not lost on one thread) |
| 1.18 | clifft_best | random_n12_t40_m60_1 | StateSampler, not strict | prepared | 1024 | 834 us | 708 us | threads (not lost on one thread) |
| 1.15 | clifft_best | tdag_cycle | MagicSampler | prepared | 1024 | 46 us | 40.2 us | preparation (fixed cost of a call) |
| 1.14 | sdim_base | miniature_oracle | MagicSampler | prepared | 1024 | 8.41 us | 7.39 us |  |
| 1.13 | clifft_best | surface_d5_no_t | MagicSampler | prepared | 65536 | 1.77 ms | 1.57 ms | threads (not lost on one thread) |
| 1.11 | clifft_best | distillation_15_1_3 | MagicSampler | whole | 1000 | 209 us | 188 us | preparation |
| 1.10 | sdim_base | mirror_n12_t8 | MagicSampler | prepared | 1024 | 18.3 us | 16.5 us |  |
| 1.10 | sdim_base | ch_cultivation | MagicSampler | prepared | 1024 | 7.03 us | 6.39 us |  |
| 1.08 | sdim_base | ex422_obs | MagicSampler | prepared | 1024 | 6.36 us | 5.89 us |  |
| 1.08 | sdim_base | distillation_15_1_3 | MagicSampler | prepared | 1024 | 7.63 us | 7.09 us |  |
| 1.07 | sdim_base | mirror_n20_t12 | MagicSampler | prepared | 65536 | 550 us | 515 us |  |
| 1.07 | sdim_base | built_distillation_15_to_1_fixed | MagicSampler | prepared | 1024 | 7.49 us | 7.03 us |  |
| 1.06 | sdim_base | random_n12_t40_m60_0 | StateSampler, not strict | whole | 20000 | 12.8 ms | 12.1 ms |  |
| 1.06 | sdim_base | distillation_15_1_3_gatenoise | MagicSampler | prepared | 1024 | 16.8 us | 15.9 us |  |
| 1.05 | sdim_base | ccz_toy | MagicSampler | prepared | 1024 | 12.3 us | 11.8 us |  |
| 1.05 | sdim_base | mirror_n20_t12 | MagicSampler | whole | 20000 | 3.47 ms | 3.31 ms |  |
| 1.04 | sdim_base | built_cultivation_d3_fixed | MagicSampler | prepared | 1024 | 24.8 us | 23.9 us |  |

### Tied cells

| times | against | circuit | engine | call | shots | sdim | other | cause |
|---:|---|---|---|---|---:|---:|---:|---|
| 1.18 | clifft_best | built_distillation_14_to_2_fixed | MagicSampler | whole | 20000 | 380 us | 321 us |  |
| 1.17 | clifft_best | distillation_15_1_3 | MagicSampler | whole | 1 | 221 us | 190 us |  |
| 1.16 | sdim_base | random_n20_t12 | StateSampler, not strict | prepared | 65536 | 1.12 ms | 962 us |  |
| 1.15 | sdim_base | cultivation_d3_no_t | MagicSampler | prepared | 65536 | 449 us | 389 us |  |
| 1.15 | sdim_base | rm15rep | MagicSampler | prepared | 65536 | 503 us | 437 us |  |
| 1.12 | sdim_base | random_n12_t40_m60_1 | StateSampler, not strict | prepared | 65536 | 46.5 ms | 41.6 ms |  |
| 1.09 | sdim_base | cultivation_d5_p0.0005 | MagicSampler | prepared | 65536 | 2.71 ms | 2.48 ms |  |
| 1.06 | sdim_base | built_distillation_14_to_2_fixed | MagicSampler | prepared | 1024 | 7.46 us | 7.05 us |  |
| 1.06 | sdim_base | cultivation_d5 | MagicSampler | prepared | 1024 | 308 us | 292 us |  |
| 1.05 | clifft_best | code_switching_rate_noobs | MagicSampler | prepared | 65536 | 629 us | 597 us |  |
| 1.05 | sdim_base | ccz_toy_obs | MagicSampler | prepared | 1024 | 13 us | 12.3 us |  |
| 1.04 | sdim_base | code_switching_rate_noobs | MagicSampler | prepared | 1024 | 20.4 us | 19.5 us |  |
| 1.04 | sdim_base | random_n12_t40_m60_2 | StateSampler, not strict | prepared | 65536 | 12.1 ms | 11.6 ms |  |
| 1.04 | sdim_base | cultivation_d3_faithful | MagicSampler | prepared | 1024 | 40.4 us | 38.8 us |  |
| 1.04 | sdim_base | built_cultivation_d3_fixed | MagicSampler | prepared | 65536 | 433 us | 417 us |  |
| 1.04 | sdim_base | ccz_toy_obs_p5 | MagicSampler | whole | 20000 | 847 us | 818 us |  |
| 1.03 | sdim_base | random_n8_t24_m24_1 | StateSampler, not strict | prepared | 1024 | 47.5 us | 46 us |  |
| 1.03 | sdim_base | ch_cultivation | MagicSampler | prepared | 65536 | 67 us | 65 us |  |
| 1.03 | sdim_base | built_distillation_20_to_4_fixed | MagicSampler | prepared | 65536 | 81.7 us | 79.6 us |  |
| 1.03 | sdim_base | random_n12_t8 | StateSampler, not strict | prepared | 1024 | 58.6 us | 57.1 us |  |
| 1.02 | sdim_base | memory_d3_t3 | MagicSampler | prepared | 1024 | 21.6 us | 21.1 us |  |
| 1.02 | sdim_base | distillation_15_1_3_gatenoise | MagicSampler | prepared | 65536 | 217 us | 212 us |  |
| 1.02 | sdim_base | distillation_15_1_3 | MagicSampler | prepared | 65536 | 67.5 us | 66.2 us |  |
| 1.02 | sdim_base | ccz_toy_obs_p5 | MagicSampler | prepared | 1024 | 35.5 us | 34.8 us |  |
| 1.02 | sdim_base | random_n12_t8 | StateSampler, not strict | prepared | 65536 | 1.84 ms | 1.81 ms |  |
| 1.02 | sdim_base | random_n6_t12_m12_0 | StateSampler, not strict | prepared | 1024 | 35.9 us | 35.2 us |  |
| 1.02 | sdim_base | random_n6_t12_m12_2 | StateSampler, not strict | prepared | 1024 | 27.7 us | 27.2 us |  |
| 1.02 | sdim_base | ex422_obs | MagicSampler | prepared | 65536 | 47.7 us | 46.9 us |  |
| 1.02 | sdim_base | built_distillation_15_to_1_fixed | MagicSampler | prepared | 65536 | 78 us | 76.8 us |  |
| 1.02 | sdim_base | toy2obs | MagicSampler | prepared | 1024 | 31.9 us | 31.4 us |  |
| 1.01 | sdim_base | cultivation_d5_p0.0005 | MagicSampler | prepared | 1024 | 153 us | 150 us |  |
| 1.01 | sdim_base | code_switching_faithful_noobs | MagicSampler | prepared | 1024 | 23.4 us | 23 us |  |
| 1.01 | sdim_base | random_n8_t24_m24_2 | StateSampler, not strict | prepared | 65536 | 1.57 ms | 1.55 ms |  |
| 1.01 | sdim_base | rm15rep | MagicSampler | prepared | 1024 | 35.4 us | 35 us |  |
| 1.01 | sdim_base | random_n12_t40_m60_2 | StateSampler, not strict | prepared | 1024 | 699 us | 692 us |  |
| 1.01 | sdim_base | built_distillation_14_to_2_fixed | MagicSampler | prepared | 65536 | 73.9 us | 73.2 us |  |
| 1.01 | sdim_base | random_n6_t12_m12_1 | StateSampler, not strict | prepared | 1024 | 37.4 us | 37 us |  |
| 1.01 | sdim_base | built_cultivation_d7_fixed | MagicSampler | prepared | 1024 | 1.62 ms | 1.61 ms |  |
| 1.01 | sdim_base | random_n8_t24_m24_2 | StateSampler, not strict | prepared | 1024 | 47.4 us | 47.1 us |  |
| 1.01 | sdim_base | random_n6_t12_m12_2 | StateSampler, not strict | prepared | 65536 | 463 us | 460 us |  |
| 1.01 | clifft_best | random_n12_t40_m60_1 | StateSampler, not strict | whole | 1000 | 5.56 ms | 5.52 ms |  |
| 1.01 | sdim_base | mirror_n20_t12 | MagicSampler | prepared | 1024 | 36.1 us | 35.9 us |  |
| 1.01 | sdim_base | miniature_oracle | MagicSampler | prepared | 65536 | 106 us | 105 us |  |
| 1.01 | sdim_base | memory_d5_t5 | MagicSampler | prepared | 1024 | 67.7 us | 67.3 us |  |
| 1.01 | sdim_base | code_switching_rate_noobs | MagicSampler | prepared | 65536 | 629 us | 626 us |  |
| 1.01 | sdim_base | random_n6_t12_m12_0 | StateSampler, not strict | prepared | 65536 | 895 us | 890 us |  |
| 1.01 | sdim_base | random_n12_t40_m60_2 | StateSampler, not strict | whole | 20000 | 10.9 ms | 10.8 ms |  |
| 1.00 | sdim_base | ccz_toy_obs_p5 | MagicSampler | prepared | 65536 | 446 us | 444 us |  |
| 1.00 | sdim_base | cultivation_d3_rate | MagicSampler | prepared | 1024 | 31.3 us | 31.2 us |  |
| 1.00 | sdim_base | random_n20_t12 | StateSampler, not strict | prepared | 1024 | 71.8 us | 71.7 us |  |
| 1.00 | sdim_base | built_distillation_20_to_4_fixed | MagicSampler | prepared | 1024 | 7.96 us | 7.95 us |  |
| 1.00 | sdim_base | random_n8_t24_m24_0 | StateSampler, not strict | prepared | 1024 | 50.1 us | 50.1 us |  |
| 1.00 | sdim_base | surface_d5_no_t | MagicSampler | prepared | 1024 | 66.4 us | 66.4 us |  |
| 1.00 | sdim_base | cultivation_d3 | MagicSampler | prepared | 1024 | 38.7 us | 38.7 us |  |
| 1.00 | sdim_base | random_n6_t12_m12_1 | StateSampler, not strict | prepared | 65536 | 1 ms | 1 ms |  |
| 1.00 | sdim_base | toy2obs | MagicSampler | whole | 20000 | 1.02 ms | 1.02 ms |  |
| 1.00 | sdim_base | random_n12_t8 | StateSampler, not strict | whole | 20000 | 2.03 ms | 2.03 ms |  |
| 1.00 | sdim_base | cultivation_d3_rate | MagicSampler | prepared | 65536 | 351 us | 351 us |  |
| 1.00 | sdim_base | memory_d5_t5 | MagicSampler | prepared | 65536 | 764 us | 766 us |  |
| 1.00 | sdim_base | ccz_toy_obs | MagicSampler | prepared | 65536 | 177 us | 178 us |  |
| 0.99 | sdim_base | random_n8_t24_m24_0 | StateSampler, not strict | prepared | 65536 | 1.75 ms | 1.76 ms |  |
| 0.99 | sdim_base | surface_d11_no_t | MagicSampler | prepared | 1024 | 531 us | 534 us |  |
| 0.99 | sdim_base | built_cultivation_d5_fixed | MagicSampler | prepared | 1024 | 83.9 us | 84.5 us |  |
| 0.99 | sdim_base | tdag_cycle | MagicSampler | prepared | 1024 | 46 us | 46.4 us |  |
| 0.99 | sdim_base | random_n12_t40_m60_0 | StateSampler, not strict | prepared | 1024 | 688 us | 695 us |  |
| 0.99 | sdim_base | surface_d5_no_t | MagicSampler | prepared | 65536 | 1.77 ms | 1.79 ms |  |
| 0.99 | sdim_base | ccz_toy | MagicSampler | prepared | 65536 | 167 us | 169 us |  |
| 0.99 | sdim_base | toy2obs | MagicSampler | prepared | 65536 | 454 us | 459 us |  |
| 0.99 | sdim_base | cultivation_d5 | MagicSampler | prepared | 65536 | 4.21 ms | 4.25 ms |  |
| 0.99 | sdim_base | random_n12_t8 | StateSampler, not strict | whole | 1000 | 1.35 ms | 1.36 ms |  |
| 0.99 | sdim_base | random_n20_t12 | StateSampler, not strict | whole | 20000 | 3.18 ms | 3.22 ms |  |
| 0.99 | sdim_base | random_n8_t24_m24_1 | StateSampler, not strict | prepared | 65536 | 1.54 ms | 1.56 ms |  |
| 0.99 | clifft_best | ccz_toy_obs_p5 | MagicSampler | whole | 20000 | 847 us | 858 us |  |
| 0.99 | sdim_base | built_cultivation_d7_fixed | MagicSampler | prepared | 65536 | 20 ms | 20.3 ms |  |
| 0.99 | sdim_base | random_n12_t8 | StateSampler, not strict | whole | 1 | 1.21 ms | 1.23 ms |  |
| 0.98 | sdim_base | cultivation_d3_no_t | MagicSampler | prepared | 1024 | 30.7 us | 31.2 us |  |
| 0.98 | sdim_base | random_n20_t12 | StateSampler, not strict | whole | 1000 | 2.31 ms | 2.35 ms |  |
| 0.98 | clifft_best | ccz_toy_obs_p5 | MagicSampler | prepared | 1024 | 35.5 us | 36.1 us |  |
| 0.98 | sdim_base | random_n6_t12_m12_2 | StateSampler, not strict | whole | 20000 | 782 us | 798 us |  |
| 0.98 | sdim_base | color5_cultivation | MagicSampler | prepared | 1024 | 290 us | 296 us |  |
| 0.98 | sdim_base | random_n20_t12 | StateSampler, not strict | whole | 1 | 2.2 ms | 2.25 ms |  |
| 0.97 | clifft_best | random_n12_t40_m60_2 | StateSampler, not strict | prepared | 65536 | 12.1 ms | 12.4 ms |  |
| 0.97 | sdim_base | surface_d11_no_t | MagicSampler | whole | 20000 | 16.6 ms | 17.1 ms |  |
| 0.97 | sdim_base | cultivation_d3_faithful | MagicSampler | whole | 20000 | 1.96 ms | 2.02 ms |  |
| 0.97 | sdim_base | random_n6_t12_m12_1 | StateSampler, not strict | whole | 20000 | 1.05 ms | 1.09 ms |  |
| 0.97 | sdim_base | cultivation_d3_p0.0005 | MagicSampler | prepared | 65536 | 408 us | 422 us |  |
| 0.96 | clifft_best | random_n12_t40_m60_0 | StateSampler, not strict | whole | 1000 | 4.67 ms | 4.85 ms |  |
| 0.95 | sdim_base | cultivation_d3_rate | MagicSampler | whole | 20000 | 1.52 ms | 1.59 ms |  |
| 0.95 | sdim_base | cultivation_d5 | MagicSampler | whole | 20000 | 13.4 ms | 14.1 ms |  |
| 0.94 | clifft_best | tdag_cycle | MagicSampler | whole | 1000 | 179 us | 190 us |  |
| 0.94 | sdim_base | random_n12_t40_m60_0 | StateSampler, not strict | prepared | 65536 | 12.5 ms | 13.3 ms |  |
| 0.94 | sdim_base | random_n12_t40_m60_1 | StateSampler, not strict | whole | 20000 | 19.6 ms | 21 ms |  |
| 0.92 | sdim_base | random_n12_t40_m60_1 | StateSampler, not strict | prepared | 1024 | 834 us | 905 us |  |
| 0.90 | clifft_best | tdag_cycle | MagicSampler | whole | 1 | 157 us | 175 us |  |
| 0.89 | sdim_base | code_switching_faithful_noobs | MagicSampler | prepared | 65536 | 308 us | 346 us |  |
| 0.88 | sdim_base | color5_cultivation | MagicSampler | prepared | 65536 | 3.83 ms | 4.35 ms |  |
| 0.87 | sdim_base | mirror_n12_t8 | MagicSampler | prepared | 65536 | 277 us | 317 us |  |
| 0.81 | sdim_base | tdag_cycle | MagicSampler | prepared | 65536 | 563 us | 693 us |  |

### Not taken or not finished

| circuit | tool | reason |
|---|---|---|
| built_cultivation_d3_random | sdim | MagicCircuitError: NONDETERMINISTIC_DETECTOR: These detectors / observables are random without noise, so the circuit has |
| built_cultivation_d3_random | sdim_base | MagicCircuitError: NONDETERMINISTIC_DETECTOR: These detectors / observables are random without noise, so the circuit has |
| built_cultivation_d5_random | sdim | MagicCircuitError: NONDETERMINISTIC_DETECTOR: These detectors / observables are random without noise, so the circuit has |
| built_cultivation_d5_random | sdim_base | MagicCircuitError: NONDETERMINISTIC_DETECTOR: These detectors / observables are random without noise, so the circuit has |
| built_cultivation_d7_random | sdim | MagicCircuitError: NONDETERMINISTIC_DETECTOR: These detectors / observables are random without noise, so the circuit has |
| built_cultivation_d7_random | sdim_base | MagicCircuitError: NONDETERMINISTIC_DETECTOR: These detectors / observables are random without noise, so the circuit has |
| built_distillation_14_to_2_random | sdim | MagicCircuitError: NONDETERMINISTIC_DETECTOR: These detectors / observables are random without noise, so the circuit has |
| built_distillation_14_to_2_random | sdim_base | MagicCircuitError: NONDETERMINISTIC_DETECTOR: These detectors / observables are random without noise, so the circuit has |
| built_distillation_15_to_1_random | sdim | MagicCircuitError: NONDETERMINISTIC_DETECTOR: These detectors / observables are random without noise, so the circuit has |
| built_distillation_15_to_1_random | sdim_base | MagicCircuitError: NONDETERMINISTIC_DETECTOR: These detectors / observables are random without noise, so the circuit has |
| built_distillation_20_to_4_random | sdim | MagicCircuitError: NONDETERMINISTIC_DETECTOR: These detectors / observables are random without noise, so the circuit has |
| built_distillation_20_to_4_random | sdim_base | MagicCircuitError: NONDETERMINISTIC_DETECTOR: These detectors / observables are random without noise, so the circuit has |
