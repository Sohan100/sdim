# Whole calls and second calls

sdim is `c8eba2ba` of `t-gate-sampler-in-one-call`, built locally. It is called through the public
`compile_sampler`. Circuits whose T gates do not commute need the private `_state=True`, which sends
them to the state engine (`StateSampler`). `compile_sampler` refuses those of them with detectors that
are random without noise, so their rows use the engine built without that check ("not strict", raw
values). Only the untimed first call pays for the refusal. clifft_best is, for each cell, the fastest
of the default, `sharing=True` and `reconstruction=True`, timed in alternation with sdim. A whole call
is compile and N shots from the text. A prepared call is N shots from a compiled sampler after one
draw. No sampler post-selects here.


## One thread

| tool | versions and instruction set |
|---|---|
| sdim | commit c8eba2ba82aa, isa avx512 |
| clifft | clifft 0.15.0, isa avx512 |
| clifft_share | clifft 0.15.0, isa avx512 |
| clifft_recon | clifft 0.15.0, isa avx512 |

### Won, tied and lost

| against | call | won | tied | lost |
|---|---|---:|---:|---:|
| clifft_best | whole | 114 | 2 | 16 |
| clifft_best | prepared | 81 | 4 | 3 |

### Every lost cell, largest first

| times | against | circuit | engine | call | shots | sdim | other | cause |
|---:|---|---|---|---|---:|---:|---:|---|
| 2.14 | clifft_best | built_distillation_14_to_2_fixed | MagicSampler | whole | 1 | 226 us | 106 us | preparation |
| 1.98 | clifft_best | built_distillation_15_to_1_fixed | MagicSampler | whole | 20000 | 396 us | 200 us | preparation |
| 1.92 | clifft_best | built_distillation_15_to_1_fixed | MagicSampler | whole | 1 | 205 us | 107 us | preparation |
| 1.86 | clifft_best | built_distillation_15_to_1_fixed | MagicSampler | whole | 1000 | 209 us | 113 us | preparation |
| 1.78 | clifft_best | built_distillation_14_to_2_fixed | MagicSampler | whole | 1000 | 207 us | 116 us | preparation |
| 1.70 | clifft_best | built_distillation_14_to_2_fixed | MagicSampler | whole | 20000 | 404 us | 238 us | preparation |
| 1.63 | clifft_best | built_distillation_20_to_4_fixed | MagicSampler | whole | 1 | 247 us | 152 us | preparation |
| 1.62 | clifft_best | distillation_15_1_3 | MagicSampler | whole | 20000 | 452 us | 279 us | rows |
| 1.58 | clifft_best | built_distillation_20_to_4_fixed | MagicSampler | whole | 20000 | 450 us | 284 us | preparation |
| 1.56 | clifft_best | random_n12_t40_m60_1 | StateSampler, not strict | whole | 20000 | 35.3 ms | 22.7 ms | rows |
| 1.55 | clifft_best | built_distillation_20_to_4_fixed | MagicSampler | whole | 1000 | 245 us | 159 us | preparation |
| 1.53 | clifft_best | random_n6_t12_m12_2 | StateSampler, not strict | prepared | 1024 | 24.6 us | 16.1 us | preparation (fixed cost of a call) |
| 1.36 | clifft_best | distillation_15_1_3 | MagicSampler | whole | 1 | 251 us | 185 us | preparation |
| 1.22 | clifft_best | distillation_15_1_3 | MagicSampler | whole | 1000 | 234 us | 192 us | preparation |
| 1.17 | clifft_best | tdag_cycle | MagicSampler | prepared | 1024 | 48.4 us | 41.3 us | preparation (fixed cost of a call) |
| 1.17 | clifft_best | tdag_cycle | MagicSampler | whole | 1 | 154 us | 132 us | preparation |
| 1.13 | clifft_best | random_n12_t40_m60_2 | StateSampler, not strict | prepared | 1024 | 754 us | 665 us | preparation (fixed cost of a call) |
| 1.10 | clifft_best | random_n12_t40_m60_2 | StateSampler, not strict | whole | 20000 | 19.7 ms | 18 ms | rows |
| 1.08 | clifft_best | random_n12_t40_m60_1 | StateSampler, not strict | whole | 1000 | 5.77 ms | 5.34 ms | rows |

### Tied cells

| times | against | circuit | engine | call | shots | sdim | other | cause |
|---:|---|---|---|---|---:|---:|---:|---|
| 1.04 | clifft_best | random_n12_t40_m60_1 | StateSampler, not strict | prepared | 1024 | 927 us | 887 us |  |
| 1.01 | clifft_best | ccz_toy_obs_p5 | MagicSampler | prepared | 1024 | 37.5 us | 37.1 us |  |
| 1.01 | clifft_best | random_n12_t40_m60_2 | StateSampler, not strict | prepared | 65536 | 44.1 ms | 43.7 ms |  |
| 0.98 | clifft_best | random_n12_t40_m60_0 | StateSampler, not strict | whole | 20000 | 20.5 ms | 20.9 ms |  |
| 0.98 | clifft_best | tdag_cycle | MagicSampler | whole | 20000 | 900 us | 920 us |  |
| 0.92 | clifft_best | built_cultivation_d7_fixed | MagicSampler | prepared | 1024 | 1.8 ms | 1.95 ms |  |

### Not taken or not finished

| circuit | tool | reason |
|---|---|---|
| built_cultivation_d3_random | sdim | MagicCircuitError: NONDETERMINISTIC_DETECTOR: These detectors / observables are random without noise, so the circuit has |
| built_cultivation_d5_random | sdim | MagicCircuitError: NONDETERMINISTIC_DETECTOR: These detectors / observables are random without noise, so the circuit has |
| built_cultivation_d7_random | sdim | MagicCircuitError: NONDETERMINISTIC_DETECTOR: These detectors / observables are random without noise, so the circuit has |
| built_distillation_14_to_2_random | sdim | MagicCircuitError: NONDETERMINISTIC_DETECTOR: These detectors / observables are random without noise, so the circuit has |
| built_distillation_15_to_1_random | sdim | MagicCircuitError: NONDETERMINISTIC_DETECTOR: These detectors / observables are random without noise, so the circuit has |
| built_distillation_20_to_4_random | sdim | MagicCircuitError: NONDETERMINISTIC_DETECTOR: These detectors / observables are random without noise, so the circuit has |

## 4 threads

| tool | versions and instruction set |
|---|---|
| sdim | commit c8eba2ba82aa, isa avx512 |
| clifft | clifft 0.15.0, isa avx512 |
| clifft_share | clifft 0.15.0, isa avx512 |
| clifft_recon | clifft 0.15.0, isa avx512 |

### Won, tied and lost

| against | call | won | tied | lost |
|---|---|---:|---:|---:|
| clifft_best | whole | 119 | 2 | 11 |
| clifft_best | prepared | 77 | 6 | 5 |

### Every lost cell, largest first

| times | against | circuit | engine | call | shots | sdim | other | cause |
|---:|---|---|---|---|---:|---:|---:|---|
| 2.04 | clifft_best | random_n12_t40_m60_1 | StateSampler, not strict | whole | 20000 | 27 ms | 13.2 ms | rows |
| 1.82 | clifft_best | built_distillation_15_to_1_fixed | MagicSampler | whole | 1 | 203 us | 112 us | preparation |
| 1.73 | clifft_best | built_distillation_15_to_1_fixed | MagicSampler | whole | 1000 | 196 us | 114 us | preparation |
| 1.73 | clifft_best | random_n12_t40_m60_2 | StateSampler, not strict | prepared | 1024 | 748 us | 433 us | preparation (fixed cost of a call) |
| 1.72 | clifft_best | random_n6_t12_m12_2 | StateSampler, not strict | prepared | 1024 | 26.5 us | 15.4 us | preparation (fixed cost of a call) |
| 1.60 | clifft_best | built_distillation_14_to_2_fixed | MagicSampler | whole | 1000 | 181 us | 113 us | preparation |
| 1.46 | clifft_best | built_distillation_20_to_4_fixed | MagicSampler | whole | 1000 | 240 us | 164 us | rows |
| 1.44 | clifft_best | random_n12_t40_m60_0 | StateSampler, not strict | whole | 20000 | 18 ms | 12.5 ms | threads (not lost on one thread) |
| 1.28 | clifft_best | random_n12_t40_m60_0 | StateSampler, not strict | prepared | 1024 | 698 us | 547 us | threads (not lost on one thread) |
| 1.25 | clifft_best | tdag_cycle | MagicSampler | whole | 20000 | 1.04 ms | 831 us | threads (not lost on one thread) |
| 1.24 | clifft_best | built_distillation_14_to_2_fixed | MagicSampler | whole | 1 | 184 us | 149 us | preparation |
| 1.15 | clifft_best | tdag_cycle | MagicSampler | prepared | 1024 | 46.6 us | 40.6 us | preparation (fixed cost of a call) |
| 1.14 | clifft_best | distillation_15_1_3 | MagicSampler | whole | 1000 | 213 us | 187 us | rows |
| 1.10 | clifft_best | built_distillation_20_to_4_fixed | MagicSampler | whole | 1 | 241 us | 220 us | preparation |
| 1.08 | clifft_best | surface_d5_no_t | MagicSampler | prepared | 65536 | 2.05 ms | 1.9 ms | threads (not lost on one thread) |
| 1.03 | clifft_best | random_n12_t40_m60_2 | StateSampler, not strict | whole | 20000 | 13.1 ms | 12.8 ms | rows |

### Tied cells

| times | against | circuit | engine | call | shots | sdim | other | cause |
|---:|---|---|---|---|---:|---:|---:|---|
| 1.42 | clifft_best | random_n12_t40_m60_1 | StateSampler, not strict | prepared | 65536 | 37.1 ms | 26.2 ms |  |
| 1.14 | clifft_best | random_n12_t40_m60_2 | StateSampler, not strict | prepared | 65536 | 18.5 ms | 16.2 ms |  |
| 1.03 | clifft_best | random_n12_t40_m60_1 | StateSampler, not strict | whole | 1000 | 6.17 ms | 6 ms |  |
| 1.02 | clifft_best | ccz_toy_obs_p5 | MagicSampler | prepared | 1024 | 37.7 us | 37.1 us |  |
| 1.00 | clifft_best | random_n6_t12_m12_2 | StateSampler, not strict | prepared | 65536 | 502 us | 501 us |  |
| 0.96 | clifft_best | built_distillation_15_to_1_fixed | MagicSampler | whole | 20000 | 402 us | 419 us |  |
| 0.96 | clifft_best | random_n12_t40_m60_0 | StateSampler, not strict | prepared | 65536 | 17.6 ms | 18.4 ms |  |
| 0.80 | clifft_best | random_n12_t40_m60_1 | StateSampler, not strict | prepared | 1024 | 1.02 ms | 1.28 ms |  |

### Not taken or not finished

| circuit | tool | reason |
|---|---|---|
| built_cultivation_d3_random | sdim | MagicCircuitError: NONDETERMINISTIC_DETECTOR: These detectors / observables are random without noise, so the circuit has |
| built_cultivation_d5_random | sdim | MagicCircuitError: NONDETERMINISTIC_DETECTOR: These detectors / observables are random without noise, so the circuit has |
| built_cultivation_d7_random | sdim | MagicCircuitError: NONDETERMINISTIC_DETECTOR: These detectors / observables are random without noise, so the circuit has |
| built_distillation_14_to_2_random | sdim | MagicCircuitError: NONDETERMINISTIC_DETECTOR: These detectors / observables are random without noise, so the circuit has |
| built_distillation_15_to_1_random | sdim | MagicCircuitError: NONDETERMINISTIC_DETECTOR: These detectors / observables are random without noise, so the circuit has |
| built_distillation_20_to_4_random | sdim | MagicCircuitError: NONDETERMINISTIC_DETECTOR: These detectors / observables are random without noise, so the circuit has |
