# Circuits sdim.magic refuses

sdim at 2c6c7887, clifft 0.15.0, bloqade-tsim 1.1.0, one thread, raw parities, no post-selection, without set-up.

## Probes of refusals.py

| circuit | sdim | clifft, per shot | clifft_share, per shot | tsim, per shot |
|---|---|---:|---:|---:|
| t_not_commuting_n12_t8 | MagicCircuitError: NONCOMMUTING_T_GATES: T at instruction 101 (qudit 2) and T at instructi | 152 ns | 74 ns | 119 ns |
| t_not_commuting_n20_t12 | MagicCircuitError: NONCOMMUTING_T_GATES: T at instruction 101 (qudit 15) and T at instruct | 93 ns | 93 ns | 196 ns |
| t_not_commuting_n12_t40 | MagicCircuitError: NONCOMMUTING_T_GATES: T at instruction 44 (qudit 1) and T at instructio | 6210 ns | 6285 ns | 144055 ns |
| random_detectors_clifford_n20 | MagicCircuitError: NONDETERMINISTIC_DETECTOR: These detectors / observables are random wit | 11 ns | 12 ns | 605 ns |
| random_detectors_t_n12 | MagicCircuitError: NONDETERMINISTIC_DETECTOR: These detectors / observables are random wit | 7 ns | 7 ns | 363 ns |
| random_observable_t | MagicCircuitError: NONDETERMINISTIC_DETECTOR: These detectors / observables are random wit | 64 ns | 33 ns | 79 ns |
| born_feedback_t | takes it, 1 ns | 1 ns | 1 ns | 1 ns |
| rotation_r_z | ValueError: line 14: unknown or unsupported instruction R_Z | 6 ns | 6 ns | 47 ns |
| rotation_r_x | ValueError: line 14: unknown or unsupported instruction R_X | 137 ns | 17 ns | 88 ns |
| rotation_tpp_non_clifford_u3 | ValueError: line 14: unknown or unsupported instruction U3 | 188 ns | 84 ns | 63 ns |
| heralded_erase | ValueError: line 4: HERALDED_ERASE is refused: heralded noise has no sdim noise gate | refused | refused | 1 ns |
| noise_between_t_and_t | takes it, 2 ns | 10 ns | 12 ns | 36 ns |

born_feedback_t and noise_between_t_and_t are accepted, so they show no refusal.

## Circuits of benchmarks/magic_order_circuits.py (branch fewer-active-qubits, d30d5fc0)

| circuit | sdim | clifft, per shot | clifft_share, per shot | tsim, per shot |
|---|---|---:|---:|---:|
| built_cultivation_d3_random | MagicCircuitError: NONDETERMINISTIC_DETECTOR: These detectors / observables are random wit | 48 ns | 38 ns | 68 ns |
| built_cultivation_d5_random | MagicCircuitError: NONDETERMINISTIC_DETECTOR: These detectors / observables are random wit | 159 ns | 161 ns | 274 ns |
| built_cultivation_d7_random | MagicCircuitError: NONDETERMINISTIC_DETECTOR: These detectors / observables are random wit | 4849 ns | 1513 ns | 7757 ns |
| built_distillation_14_to_2_random | MagicCircuitError: NONDETERMINISTIC_DETECTOR: These detectors / observables are random wit | 24 ns | 30 ns | 47 ns |
| built_distillation_15_to_1_random | MagicCircuitError: NONDETERMINISTIC_DETECTOR: These detectors / observables are random wit | 13 ns | 20 ns | 43 ns |
| built_distillation_20_to_4_random | MagicCircuitError: NONDETERMINISTIC_DETECTOR: These detectors / observables are random wit | 46 ns | 43 ns | 57 ns |
| random_n12_t40_m60_0 | MagicCircuitError: NONCOMMUTING_T_GATES: T at instruction 27 (qudit 4) and T at instructio | 793 ns | 1098 ns | 885433 ns |
| random_n12_t40_m60_1 | MagicCircuitError: NONCOMMUTING_T_GATES: T at instruction 27 (qudit 9) and T at instructio | 822 ns | 1369 ns | 62349 ns |
| random_n12_t40_m60_2 | MagicCircuitError: NONCOMMUTING_T_GATES: T at instruction 136 (qudit 8) and T at instructi | 618 ns | 711 ns | 4510 ns |
| random_n6_t12_m12_0 | MagicCircuitError: NONCOMMUTING_T_GATES: T at instruction 21 (qudit 2) and T at instructio | 45 ns | 53 ns | 184 ns |
| random_n6_t12_m12_1 | MagicCircuitError: NONCOMMUTING_T_GATES: T at instruction 12 (qudit 0) and T at instructio | 59 ns | 61 ns | 182 ns |
| random_n6_t12_m12_2 | MagicCircuitError: NONCOMMUTING_T_GATES: T at instruction 105 (qudit 0) and T at instructi | 9 ns | 10 ns | 319 ns |
| random_n8_t24_m24_0 | MagicCircuitError: NONCOMMUTING_T_GATES: T at instruction 14 (qudit 2) and T at instructio | 128 ns | 97 ns | 340 ns |
| random_n8_t24_m24_1 | MagicCircuitError: NONCOMMUTING_T_GATES: T at instruction 14 (qudit 5) and T at instructio | 183 ns | 166 ns | 291 ns |
| random_n8_t24_m24_2 | MagicCircuitError: NONCOMMUTING_T_GATES: T at instruction 41 (qudit 0) and T at instructio | 124 ns | 121 ns | 269 ns |
