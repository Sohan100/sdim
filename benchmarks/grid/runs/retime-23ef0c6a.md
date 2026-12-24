# Win table

- pymatching: pymatching 2.4.0, stim 1.16.0, isa not reported by the package, numpy 2.5.5
- sdim: sdim 2.0.1, commit 23ef0c6a92ed, dirty False, backend sdim backend: native, isa avx512 (supported: scalar, sse2, avx2, avx512), isa avx512, numpy 2.5.3, switches none
- sdim_measured: sdim 2.0.1, commit 23ef0c6a92ed, dirty False, backend sdim backend: native, isa avx512 (supported: scalar, sse2, avx2, avx512), isa avx512, numpy 2.5.3, switches none
- stim: stim 1.16.0, module stim._stim_sse2, isa sse2, numpy 2.5.5
- xtim: xtim 4.4.0, engine xtim-engine-19, isa not reported by the package, numpy 2.5.5
- run of 2026-12-24T19:50:22Z on Intel(R) Xeon(R) Processor @ 2.30GHz, 4 cores, with sse2 sse4_2 avx avx2 bmi2 avx512f avx512bw avx512vl
- run of 2026-12-24T21:23:39Z on Intel(R) Xeon(R) Processor @ 2.30GHz, 4 cores, with sse2 sse4_2 avx avx2 bmi2 avx512f avx512bw avx512vl
- run of 2026-12-24T21:23:43Z on Intel(R) Xeon(R) Processor @ 2.30GHz, 4 cores, with sse2 sse4_2 avx avx2 bmi2 avx512f avx512bw avx512vl
- run of 2026-12-24T21:23:45Z on Intel(R) Xeon(R) Processor @ 2.30GHz, 4 cores, with sse2 sse4_2 avx avx2 bmi2 avx512f avx512bw avx512vl
- run of 2026-12-24T21:23:47Z on Intel(R) Xeon(R) Processor @ 2.30GHz, 4 cores, with sse2 sse4_2 avx avx2 bmi2 avx512f avx512bw avx512vl
- run of 2026-12-24T21:23:49Z on Intel(R) Xeon(R) Processor @ 2.30GHz, 4 cores, with sse2 sse4_2 avx avx2 bmi2 avx512f avx512bw avx512vl
- run of 2026-12-24T21:23:52Z on Intel(R) Xeon(R) Processor @ 2.30GHz, 4 cores, with sse2 sse4_2 avx avx2 bmi2 avx512f avx512bw avx512vl
- run of 2026-12-24T21:23:55Z on Intel(R) Xeon(R) Processor @ 2.30GHz, 4 cores, with sse2 sse4_2 avx avx2 bmi2 avx512f avx512bw avx512vl
- run of 2026-12-24T21:23:58Z on Intel(R) Xeon(R) Processor @ 2.30GHz, 4 cores, with sse2 sse4_2 avx avx2 bmi2 avx512f avx512bw avx512vl
- run of 2026-12-24T21:24:28Z on Intel(R) Xeon(R) Processor @ 2.30GHz, 4 cores, with sse2 sse4_2 avx avx2 bmi2 avx512f avx512bw avx512vl
- run of 2026-12-24T21:24:36Z on Intel(R) Xeon(R) Processor @ 2.30GHz, 4 cores, with sse2 sse4_2 avx avx2 bmi2 avx512f avx512bw avx512vl
- run of 2026-12-24T21:24:38Z on Intel(R) Xeon(R) Processor @ 2.30GHz, 4 cores, with sse2 sse4_2 avx avx2 bmi2 avx512f avx512bw avx512vl
- run of 2026-12-24T21:24:56Z on Intel(R) Xeon(R) Processor @ 2.30GHz, 4 cores, with sse2 sse4_2 avx avx2 bmi2 avx512f avx512bw avx512vl

## Counts

| against | step | mode | win | tie | loss | failed | one order |
|---|---|---|---:|---:|---:|---:|---:|
| pymatching | decode | first | 38 | 2 | 4 | 0 | 0 |
| pymatching | decode | memory | 35 | 8 | 1 | 0 | 0 |
| pymatching | decode | warm | 7 | 0 | 0 | 0 | 0 |
| pymatching | decoder_setup | first | 9 | 1 | 0 | 0 | 0 |
| pymatching | decoder_setup | memory | 3 | 0 | 7 | 0 | 0 |
| pymatching | script | first | 9 | 0 | 1 | 0 | 0 |
| stim | build | first | 0 | 2 | 10 | 0 | 0 |
| stim | build | memory | 0 | 0 | 12 | 0 | 0 |
| stim | dem | first | 9 | 1 | 0 | 0 | 0 |
| stim | dem | memory | 0 | 0 | 10 | 0 | 0 |
| stim | dem_setup | first | 10 | 0 | 0 | 0 | 0 |
| stim | dem_setup | memory | 0 | 3 | 7 | 0 | 0 |
| stim | dem_setup | warm | 0 | 0 | 1 | 0 | 0 |
| stim | loop_dem | first | 0 | 0 | 2 | 0 | 0 |
| stim | loop_dem | memory | 0 | 0 | 2 | 0 | 0 |
| stim | loop_dem | warm | 0 | 0 | 2 | 0 | 0 |
| stim | one_shot | first | 1 | 0 | 11 | 0 | 0 |
| stim | one_shot | memory | 0 | 0 | 12 | 0 | 0 |
| stim | one_shot | warm | 0 | 0 | 1 | 0 | 0 |
| stim | one_shot_again | first | 1 | 0 | 11 | 0 | 0 |
| stim | one_shot_again | memory | 0 | 0 | 12 | 0 | 0 |
| stim | read | first | 0 | 0 | 2 | 0 | 0 |
| stim | read | memory | 0 | 0 | 2 | 0 | 0 |
| stim | read | warm | 0 | 0 | 2 | 0 | 0 |
| xtim | build | first | 8 | 2 | 2 | 0 | 0 |
| xtim | build | memory | 4 | 0 | 8 | 0 | 0 |
| xtim | dem | first | 10 | 0 | 0 | 0 | 0 |
| xtim | dem | memory | 3 | 0 | 7 | 0 | 0 |
| xtim | dem_setup | first | 10 | 0 | 0 | 0 | 0 |
| xtim | dem_setup | memory | 3 | 0 | 7 | 0 | 0 |
| xtim | dem_setup | warm | 1 | 0 | 0 | 0 | 0 |
| xtim | loop_dem | first | 2 | 0 | 0 | 0 | 0 |
| xtim | loop_dem | memory | 2 | 0 | 0 | 0 | 0 |
| xtim | loop_dem | warm | 2 | 0 | 0 | 0 | 0 |
| xtim | read | first | 2 | 0 | 0 | 0 | 0 |
| xtim | read | memory | 2 | 0 | 0 | 0 | 0 |
| xtim | read | warm | 2 | 0 | 0 | 0 | 0 |
| all | | | 173 | 19 | 136 | 0 | 0 |

In the measure_sample and one_shot rows the outputs are not equal. sdim returns a column for every RESET as well as for every M, where Stim returns one for every M only (rot-d21: 19,362 columns against 9,681 from measure_sample). QuickQudits also returns one per M, on the circuit checked (fresh-rot-d5). xtim has no rows for these steps. Time and memory of these rows compare unequal outputs. `wins.py --reference sdim_measured` compares equal columns.

## Rows that are not won (155 of 328)

| circuit | step | batch | output | mode | threads | against | sdim, both orders | other, both orders | sdim / other | verdict |
|---|---|---:|---|---|---:|---|---:|---:|---:|---|
| fresh-rot-d11 | build |  |  | first | 1 | stim | 3.83 ms / 3.92 ms | 3.32 ms / 3.46 ms | 1.16 / 1.13 | loss |
| fresh-rot-d11 | build |  |  | memory | 1 | stim | 46 MiB (+1) / 46 MiB (+1) | 36 MiB (+1) / 36 MiB (+1) | 1.28 / 1.27 | loss |
| fresh-rot-d11 | build |  |  | memory | 1 | xtim | 46 MiB (+1) / 46 MiB (+1) | 41 MiB (+4) / 41 MiB (+4) | 1.13 / 1.12 | loss |
| fresh-rot-d11 | one_shot |  |  | memory | 1 | stim | 50 MiB (+5) / 51 MiB (+5) | 38 MiB (+3) / 38 MiB (+3) | 1.32 / 1.33 | loss |
| fresh-rot-d11 | one_shot_again |  |  | memory | 1 | stim | 50 MiB (+5) / 51 MiB (+5) | 38 MiB (+3) / 38 MiB (+3) | 1.33 / 1.33 | loss |
| fresh-rot-d5 | build |  |  | first | 1 | stim | 0.829 ms / 0.773 ms | 0.499 ms / 0.447 ms | 1.66 / 1.73 | loss |
| fresh-rot-d5 | build |  |  | memory | 1 | stim | 44 MiB (+0) / 44 MiB (+0) | 35 MiB (+0) / 35 MiB (+0) | 1.28 / 1.28 | loss |
| fresh-rot-d5 | build |  |  | first | 1 | xtim | 0.829 ms / 0.773 ms | 0.814 ms / 0.887 ms | 1.02 / 0.87 | tie |
| fresh-rot-d5 | build |  |  | memory | 1 | xtim | 44 MiB (+0) / 44 MiB (+0) | 37 MiB (+1) / 37 MiB (+1) | 1.22 / 1.22 | loss |
| fresh-rot-d5 | one_shot |  |  | first | 1 | stim | 0.341 ms / 0.319 ms | 0.109 ms / 0.108 ms | 3.13 / 2.95 | loss |
| fresh-rot-d5 | one_shot |  |  | memory | 1 | stim | 47 MiB (+3) / 47 MiB (+3) | 35 MiB (+0) / 35 MiB (+0) | 1.35 / 1.35 | loss |
| fresh-rot-d5 | one_shot_again |  |  | first | 1 | stim | 0.323 ms / 0.347 ms | 0.115 ms / 0.105 ms | 2.81 / 3.30 | loss |
| fresh-rot-d5 | one_shot_again |  |  | memory | 1 | stim | 48 MiB (+3) / 48 MiB (+3) | 35 MiB (+0) / 35 MiB (+0) | 1.35 / 1.35 | loss |
| rep-d81 | build |  |  | first | 1 | stim | 14.9 ms / 15.4 ms | 12 ms / 12.7 ms | 1.24 / 1.22 | loss |
| rep-d81 | build |  |  | memory | 1 | stim | 50 MiB (+3) / 50 MiB (+3) | 41 MiB (+3) / 41 MiB (+3) | 1.23 / 1.22 | loss |
| rep-d81 | decode | 1024 |  | first | 1 | pymatching | 19,484.8 ns / 22,091.7 ns | 18,908.7 ns / 22,905.7 ns | 1.03 / 0.96 | tie |
| rep-d81 | decoder_setup |  |  | memory | 1 | pymatching | 116 MiB (+68) / 116 MiB (+68) | 91 MiB (+14) / 91 MiB (+14) | 1.27 / 1.27 | loss |
| rep-d81 | dem |  |  | memory | 1 | stim | 80 MiB (+33) / 80 MiB (+33) | 47 MiB (+9) / 47 MiB (+9) | 1.72 / 1.72 | loss |
| rep-d81 | dem |  |  | memory | 1 | xtim | 80 MiB (+33) / 80 MiB (+33) | 74 MiB (+36) / 74 MiB (+35) | 1.08 / 1.08 | loss |
| rep-d81 | dem_setup |  |  | memory | 1 | stim | 80 MiB (+33) / 80 MiB (+33) | 48 MiB (+11) / 48 MiB (+11) | 1.66 / 1.67 | loss |
| rep-d81 | dem_setup |  |  | memory | 1 | xtim | 80 MiB (+33) / 80 MiB (+33) | 74 MiB (+36) / 74 MiB (+36) | 1.08 / 1.08 | loss |
| rep-d81 | one_shot |  |  | first | 1 | stim | 2.52 ms / 2.24 ms | 0.595 ms / 0.581 ms | 4.24 / 3.85 | loss |
| rep-d81 | one_shot |  |  | memory | 1 | stim | 57 MiB (+10) / 57 MiB (+10) | 43 MiB (+6) / 43 MiB (+6) | 1.32 / 1.33 | loss |
| rep-d81 | one_shot_again |  |  | first | 1 | stim | 2.18 ms / 2.13 ms | 0.571 ms / 0.592 ms | 3.82 / 3.60 | loss |
| rep-d81 | one_shot_again |  |  | memory | 1 | stim | 57 MiB (+10) / 57 MiB (+10) | 43 MiB (+6) / 43 MiB (+6) | 1.32 / 1.32 | loss |
| rep-d9 | build |  |  | first | 1 | stim | 0.636 ms / 0.673 ms | 0.301 ms / 0.295 ms | 2.11 / 2.28 | loss |
| rep-d9 | build |  |  | memory | 1 | stim | 44 MiB (+0) / 44 MiB (+0) | 35 MiB (+0) / 35 MiB (+0) | 1.28 / 1.28 | loss |
| rep-d9 | build |  |  | first | 1 | xtim | 0.636 ms / 0.673 ms | 0.486 ms / 0.534 ms | 1.31 / 1.26 | loss |
| rep-d9 | build |  |  | memory | 1 | xtim | 44 MiB (+0) / 44 MiB (+0) | 36 MiB (+1) / 36 MiB (+1) | 1.22 / 1.22 | loss |
| rep-d9 | decoder_setup |  |  | first | 1 | pymatching | 0.232 ms / 0.221 ms | 0.231 ms / 0.259 ms | 1.00 / 0.85 | tie |
| rep-d9 | decoder_setup |  |  | memory | 1 | pymatching | 84 MiB (+40) / 84 MiB (+40) | 75 MiB (+0) / 75 MiB (+0) | 1.13 / 1.13 | loss |
| rep-d9 | dem |  |  | memory | 1 | stim | 49 MiB (+4) / 49 MiB (+4) | 35 MiB (+0) / 35 MiB (+0) | 1.39 / 1.39 | loss |
| rep-d9 | dem |  |  | memory | 1 | xtim | 49 MiB (+4) / 49 MiB (+4) | 39 MiB (+3) / 39 MiB (+3) | 1.26 / 1.25 | loss |
| rep-d9 | dem_setup |  |  | memory | 1 | stim | 49 MiB (+5) / 49 MiB (+5) | 35 MiB (+0) / 35 MiB (+0) | 1.40 / 1.40 | loss |
| rep-d9 | dem_setup |  |  | memory | 1 | xtim | 49 MiB (+5) / 49 MiB (+5) | 40 MiB (+4) / 40 MiB (+4) | 1.23 / 1.23 | loss |
| rep-d9 | dem_setup |  |  | warm | 1 | stim | 0.0275 ms / 0.0291 ms | 0.0222 ms / 0.0224 ms | 1.24 / 1.29 | loss |
| rep-d9 | one_shot |  |  | first | 1 | stim | 0.248 ms / 0.27 ms | 0.0383 ms / 0.0458 ms | 6.49 / 5.89 | loss |
| rep-d9 | one_shot |  |  | memory | 1 | stim | 47 MiB (+3) / 47 MiB (+3) | 35 MiB (+0) / 35 MiB (+0) | 1.35 / 1.35 | loss |
| rep-d9 | one_shot |  |  | warm | 1 | stim | 0.035 ms / 0.0339 ms | 0.0119 ms / 0.0114 ms | 2.93 / 2.97 | loss |
| rep-d9 | one_shot_again |  |  | first | 1 | stim | 0.237 ms / 0.262 ms | 0.0411 ms / 0.0441 ms | 5.77 / 5.95 | loss |
| rep-d9 | one_shot_again |  |  | memory | 1 | stim | 47 MiB (+3) / 47 MiB (+3) | 35 MiB (+0) / 35 MiB (+0) | 1.35 / 1.35 | loss |
| rot-d11 | build |  |  | first | 1 | stim | 3.67 ms / 3.99 ms | 3.34 ms / 3.36 ms | 1.10 / 1.19 | loss |
| rot-d11 | build |  |  | memory | 1 | stim | 46 MiB (+1) / 46 MiB (+1) | 36 MiB (+1) / 36 MiB (+1) | 1.27 / 1.27 | loss |
| rot-d11 | build |  |  | memory | 1 | xtim | 46 MiB (+1) / 46 MiB (+1) | 41 MiB (+4) / 41 MiB (+4) | 1.13 / 1.12 | loss |
| rot-d11 | decode | 1024 |  | first | 1 | pymatching | 10,426.5 ns / 10,967.0 ns | 8,067.9 ns / 7,556.0 ns | 1.29 / 1.45 | loss |
| rot-d11 | decode | 1048576 |  | memory | 1 | pymatching | 4,653 MiB (+4,609) / 4,653 MiB (+4,608) | 4,673 MiB (+4,598) / 4,673 MiB (+4,598) | 1.00 / 1.00 | tie |
| rot-d11 | decoder_setup |  |  | memory | 1 | pymatching | 94 MiB (+49) / 94 MiB (+49) | 89 MiB (+14) / 89 MiB (+14) | 1.06 / 1.06 | loss |
| rot-d11 | dem |  |  | memory | 1 | stim | 58 MiB (+13) / 58 MiB (+13) | 43 MiB (+7) / 43 MiB (+7) | 1.37 / 1.37 | loss |
| rot-d11 | dem |  |  | memory | 1 | xtim | 58 MiB (+13) / 58 MiB (+13) | 53 MiB (+16) / 53 MiB (+16) | 1.10 / 1.10 | loss |
| rot-d11 | dem_setup |  |  | memory | 1 | stim | 59 MiB (+14) / 59 MiB (+14) | 46 MiB (+11) / 46 MiB (+11) | 1.28 / 1.27 | loss |
| rot-d11 | dem_setup |  |  | memory | 1 | xtim | 59 MiB (+14) / 59 MiB (+14) | 54 MiB (+17) / 54 MiB (+17) | 1.09 / 1.09 | loss |
| rot-d11 | one_shot |  |  | first | 1 | stim | 1.16 ms / 0.995 ms | 0.366 ms / 0.388 ms | 3.17 / 2.56 | loss |
| rot-d11 | one_shot |  |  | memory | 1 | stim | 49 MiB (+5) / 49 MiB (+4) | 37 MiB (+2) / 37 MiB (+2) | 1.35 / 1.35 | loss |
| rot-d11 | one_shot_again |  |  | first | 1 | stim | 0.833 ms / 0.848 ms | 0.398 ms / 0.379 ms | 2.09 / 2.24 | loss |
| rot-d11 | one_shot_again |  |  | memory | 1 | stim | 49 MiB (+5) / 49 MiB (+5) | 37 MiB (+1) / 37 MiB (+2) | 1.35 / 1.35 | loss |
| rot-d11-biased | build |  |  | first | 1 | stim | 3.97 ms / 4.13 ms | 3.32 ms / 3.6 ms | 1.20 / 1.15 | loss |
| rot-d11-biased | build |  |  | memory | 1 | stim | 46 MiB (+1) / 46 MiB (+1) | 36 MiB (+1) / 36 MiB (+1) | 1.28 / 1.27 | loss |
| rot-d11-biased | build |  |  | memory | 1 | xtim | 46 MiB (+1) / 46 MiB (+1) | 41 MiB (+4) / 41 MiB (+4) | 1.13 / 1.13 | loss |
| rot-d11-biased | decode | 1024 |  | first | 1 | pymatching | 11,840.6 ns / 11,763.0 ns | 8,421.5 ns / 8,327.7 ns | 1.41 / 1.41 | loss |
| rot-d11-biased | decode | 1048576 |  | memory | 1 | pymatching | 3,407 MiB (+3,363) / 3,408 MiB (+3,363) | 3,420 MiB (+3,345) / 3,420 MiB (+3,345) | 1.00 / 1.00 | tie |
| rot-d11-biased | decoder_setup |  |  | memory | 1 | pymatching | 100 MiB (+55) / 100 MiB (+55) | 83 MiB (+8) / 83 MiB (+8) | 1.21 / 1.21 | loss |
| rot-d11-biased | dem |  |  | memory | 1 | stim | 65 MiB (+20) / 65 MiB (+20) | 40 MiB (+5) / 40 MiB (+5) | 1.63 / 1.63 | loss |
| rot-d11-biased | dem |  |  | memory | 1 | xtim | 65 MiB (+20) / 65 MiB (+20) | 52 MiB (+16) / 53 MiB (+16) | 1.23 / 1.23 | loss |
| rot-d11-biased | dem_setup |  |  | memory | 1 | stim | 65 MiB (+20) / 65 MiB (+20) | 42 MiB (+7) / 42 MiB (+7) | 1.54 / 1.55 | loss |
| rot-d11-biased | dem_setup |  |  | memory | 1 | xtim | 65 MiB (+20) / 65 MiB (+20) | 53 MiB (+16) / 53 MiB (+16) | 1.23 / 1.24 | loss |
| rot-d11-biased | one_shot |  |  | first | 1 | stim | 0.881 ms / 0.894 ms | 0.42 ms / 0.405 ms | 2.09 / 2.21 | loss |
| rot-d11-biased | one_shot |  |  | memory | 1 | stim | 50 MiB (+5) / 50 MiB (+5) | 37 MiB (+1) / 37 MiB (+2) | 1.35 / 1.35 | loss |
| rot-d11-biased | one_shot_again |  |  | first | 1 | stim | 0.887 ms / 0.789 ms | 0.393 ms / 0.486 ms | 2.26 / 1.62 | loss |
| rot-d11-biased | one_shot_again |  |  | memory | 1 | stim | 49 MiB (+5) / 50 MiB (+5) | 37 MiB (+1) / 37 MiB (+1) | 1.35 / 1.35 | loss |
| rot-d11-biased | script |  |  | first | 1 | pymatching | 1.02 s / 834 ms | 511 ms / 441 ms | 1.99 / 1.89 | loss |
| rot-d11-p0.01 | build |  |  | first | 1 | stim | 3.78 ms / 3.86 ms | 3.45 ms / 3.17 ms | 1.10 / 1.22 | loss |
| rot-d11-p0.01 | build |  |  | memory | 1 | stim | 46 MiB (+1) / 46 MiB (+1) | 36 MiB (+1) / 36 MiB (+1) | 1.28 / 1.28 | loss |
| rot-d11-p0.01 | build |  |  | memory | 1 | xtim | 46 MiB (+1) / 46 MiB (+1) | 41 MiB (+4) / 41 MiB (+4) | 1.13 / 1.13 | loss |
| rot-d11-p0.01 | decode | 1024 |  | first | 1 | pymatching | 253,558.6 ns / 252,906.5 ns | 113,740.9 ns / 115,520.9 ns | 2.23 / 2.19 | loss |
| rot-d11-p0.01 | decode | 1024 |  | memory | 1 | pymatching | 107 MiB (+62) / 107 MiB (+62) | 92 MiB (+17) / 92 MiB (+17) | 1.16 / 1.16 | loss |
| rot-d11-p0.01 | decode | 64 |  | first | 1 | pymatching | 223,293.4 ns / 228,040.8 ns | 152,204.9 ns / 159,570.1 ns | 1.47 / 1.43 | loss |
| rot-d11-p0.01 | decoder_setup |  |  | memory | 1 | pymatching | 94 MiB (+49) / 94 MiB (+49) | 89 MiB (+14) / 89 MiB (+14) | 1.06 / 1.06 | loss |
| rot-d11-p0.01 | dem |  |  | memory | 1 | stim | 58 MiB (+13) / 58 MiB (+13) | 43 MiB (+7) / 43 MiB (+7) | 1.37 / 1.37 | loss |
| rot-d11-p0.01 | dem |  |  | memory | 1 | xtim | 58 MiB (+13) / 58 MiB (+13) | 53 MiB (+16) / 53 MiB (+16) | 1.11 / 1.11 | loss |
| rot-d11-p0.01 | dem_setup |  |  | memory | 1 | stim | 59 MiB (+14) / 59 MiB (+14) | 46 MiB (+11) / 46 MiB (+11) | 1.28 / 1.28 | loss |
| rot-d11-p0.01 | dem_setup |  |  | memory | 1 | xtim | 59 MiB (+14) / 59 MiB (+14) | 54 MiB (+17) / 54 MiB (+17) | 1.10 / 1.10 | loss |
| rot-d11-p0.01 | one_shot |  |  | first | 1 | stim | 0.871 ms / 0.81 ms | 0.376 ms / 0.4 ms | 2.31 / 2.03 | loss |
| rot-d11-p0.01 | one_shot |  |  | memory | 1 | stim | 50 MiB (+5) / 50 MiB (+5) | 37 MiB (+1) / 37 MiB (+2) | 1.35 / 1.35 | loss |
| rot-d11-p0.01 | one_shot_again |  |  | first | 1 | stim | 0.826 ms / 0.826 ms | 0.371 ms / 0.41 ms | 2.23 / 2.01 | loss |
| rot-d11-p0.01 | one_shot_again |  |  | memory | 1 | stim | 50 MiB (+4) / 50 MiB (+5) | 37 MiB (+2) / 37 MiB (+1) | 1.35 / 1.35 | loss |
| rot-d21 | build |  |  | first | 1 | stim | 21.7 ms / 21.2 ms | 21.6 ms / 21.3 ms | 1.00 / 0.99 | tie |
| rot-d21 | build |  |  | memory | 1 | stim | 54 MiB (+4) / 54 MiB (+4) | 46 MiB (+6) / 46 MiB (+6) | 1.17 / 1.17 | loss |
| rot-d21 | decode | 1024 |  | first | 1 | pymatching | 77,038.9 ns / 73,713.8 ns | 81,752.9 ns / 70,909.1 ns | 0.94 / 1.04 | tie |
| rot-d21 | decode | 65536 |  | memory | 1 | pymatching | 2,299 MiB (+2,249) / 2,299 MiB (+2,249) | 2,315 MiB (+2,235) / 2,315 MiB (+2,235) | 0.99 / 0.99 | tie |
| rot-d21 | dem |  |  | memory | 1 | stim | 121 MiB (+71) / 121 MiB (+71) | 98 MiB (+58) / 98 MiB (+58) | 1.24 / 1.24 | loss |
| rot-d21 | dem_setup |  |  | memory | 1 | stim | 121 MiB (+71) / 121 MiB (+71) | 124 MiB (+84) / 124 MiB (+84) | 0.97 / 0.97 | tie |
| rot-d21 | one_shot |  |  | first | 1 | stim | 4.3 ms / 4.91 ms | 3.45 ms / 3.54 ms | 1.25 / 1.39 | loss |
| rot-d21 | one_shot |  |  | memory | 1 | stim | 64 MiB (+15) / 64 MiB (+15) | 49 MiB (+9) / 49 MiB (+9) | 1.31 / 1.31 | loss |
| rot-d21 | one_shot_again |  |  | first | 1 | stim | 4.66 ms / 4.78 ms | 3.57 ms / 3.5 ms | 1.30 / 1.37 | loss |
| rot-d21 | one_shot_again |  |  | memory | 1 | stim | 64 MiB (+14) / 64 MiB (+15) | 49 MiB (+9) / 49 MiB (+9) | 1.31 / 1.31 | loss |
| rot-d3 | build |  |  | first | 1 | stim | 0.483 ms / 0.447 ms | 0.182 ms / 0.167 ms | 2.64 / 2.68 | loss |
| rot-d3 | build |  |  | memory | 1 | stim | 44 MiB (+0) / 44 MiB (+0) | 35 MiB (+0) / 35 MiB (+0) | 1.27 / 1.28 | loss |
| rot-d3 | build |  |  | first | 1 | xtim | 0.483 ms / 0.447 ms | 0.316 ms / 0.296 ms | 1.53 / 1.51 | loss |
| rot-d3 | build |  |  | memory | 1 | xtim | 44 MiB (+0) / 44 MiB (+0) | 36 MiB (+0) / 36 MiB (+0) | 1.22 / 1.22 | loss |
| rot-d3 | decoder_setup |  |  | memory | 1 | pymatching | 83 MiB (+39) / 83 MiB (+39) | 74 MiB (+0) / 74 MiB (+0) | 1.12 / 1.12 | loss |
| rot-d3 | dem |  |  | first | 1 | stim | 0.68 ms / 0.337 ms | 0.688 ms / 0.682 ms | 0.99 / 0.49 | tie |
| rot-d3 | dem |  |  | memory | 1 | stim | 48 MiB (+4) / 48 MiB (+4) | 35 MiB (+0) / 35 MiB (+0) | 1.38 / 1.39 | loss |
| rot-d3 | dem |  |  | memory | 1 | xtim | 48 MiB (+4) / 48 MiB (+4) | 38 MiB (+3) / 38 MiB (+3) | 1.25 / 1.25 | loss |
| rot-d3 | dem_setup |  |  | memory | 1 | stim | 48 MiB (+4) / 49 MiB (+5) | 35 MiB (+0) / 35 MiB (+0) | 1.39 / 1.39 | loss |
| rot-d3 | dem_setup |  |  | memory | 1 | xtim | 48 MiB (+4) / 49 MiB (+5) | 39 MiB (+4) / 39 MiB (+4) | 1.23 / 1.23 | loss |
| rot-d3 | one_shot |  |  | first | 1 | stim | 0.504 ms / 0.22 ms | 0.0547 ms / 0.0473 ms | 9.21 / 4.64 | loss |
| rot-d3 | one_shot |  |  | memory | 1 | stim | 47 MiB (+3) / 47 MiB (+3) | 35 MiB (+0) / 35 MiB (+0) | 1.34 / 1.34 | loss |
| rot-d3 | one_shot_again |  |  | first | 1 | stim | 0.231 ms / 0.207 ms | 0.0506 ms / 0.0455 ms | 4.57 / 4.55 | loss |
| rot-d3 | one_shot_again |  |  | memory | 1 | stim | 47 MiB (+3) / 47 MiB (+3) | 35 MiB (+0) / 35 MiB (+0) | 1.34 / 1.34 | loss |
| rot-d3-r5000 | build |  |  | first | 1 | stim | 216 ms / 211 ms | 170 ms / 171 ms | 1.27 / 1.23 | loss |
| rot-d3-r5000 | build |  |  | memory | 1 | stim | 112 MiB (+28) / 112 MiB (+28) | 103 MiB (+28) / 103 MiB (+28) | 1.09 / 1.09 | loss |
| rot-d3-r5000 | decode | 1024 |  | memory | 1 | pymatching | 494 MiB (+410) / 494 MiB (+410) | 495 MiB (+382) / 516 MiB (+403) | 1.00 / 0.96 | tie |
| rot-d3-r5000 | dem |  |  | memory | 1 | stim | 314 MiB (+230) / 314 MiB (+230) | 268 MiB (+193) / 269 MiB (+194) | 1.17 / 1.17 | loss |
| rot-d3-r5000 | dem_setup |  |  | memory | 1 | stim | 314 MiB (+230) / 314 MiB (+230) | 323 MiB (+248) / 324 MiB (+249) | 0.97 / 0.97 | tie |
| rot-d3-r5000 | loop_dem |  |  | first | 1 | stim | 190 ms / 200 ms | 1.12 ms / 0.952 ms | 169.22 / 209.90 | loss |
| rot-d3-r5000 | loop_dem |  |  | memory | 1 | stim | 318 MiB (+233) / 318 MiB (+233) | 143 MiB (+68) / 143 MiB (+68) | 2.23 / 2.22 | loss |
| rot-d3-r5000 | loop_dem |  |  | warm | 1 | stim | 155 ms / 167 ms | 0.842 ms / 0.775 ms | 184.15 / 214.94 | loss |
| rot-d3-r5000 | one_shot |  |  | first | 1 | stim | 17 ms / 18.9 ms | 6.13 ms / 6.23 ms | 2.77 / 3.04 | loss |
| rot-d3-r5000 | one_shot |  |  | memory | 1 | stim | 157 MiB (+73) / 157 MiB (+73) | 123 MiB (+48) / 123 MiB (+48) | 1.28 / 1.28 | loss |
| rot-d3-r5000 | one_shot_again |  |  | first | 1 | stim | 20.6 ms / 19.8 ms | 6.48 ms / 6.2 ms | 3.17 / 3.19 | loss |
| rot-d3-r5000 | one_shot_again |  |  | memory | 1 | stim | 157 MiB (+73) / 157 MiB (+73) | 123 MiB (+48) / 123 MiB (+48) | 1.28 / 1.28 | loss |
| rot-d3-r5000 | read |  |  | first | 1 | stim | 0.364 ms / 0.495 ms | 0.0789 ms / 0.106 ms | 4.62 / 4.66 | loss |
| rot-d3-r5000 | read |  |  | memory | 1 | stim | 153 MiB (+69) / 153 MiB (+69) | 143 MiB (+68) / 143 MiB (+68) | 1.07 / 1.07 | loss |
| rot-d3-r5000 | read |  |  | warm | 1 | stim | 0.0445 ms / 0.04 ms | 0.0148 ms / 0.0147 ms | 3.00 / 2.73 | loss |
| rot-d5 | build |  |  | first | 1 | stim | 0.695 ms / 0.801 ms | 0.432 ms / 0.454 ms | 1.61 / 1.76 | loss |
| rot-d5 | build |  |  | memory | 1 | stim | 44 MiB (+0) / 44 MiB (+0) | 35 MiB (+0) / 35 MiB (+0) | 1.28 / 1.28 | loss |
| rot-d5 | build |  |  | first | 1 | xtim | 0.695 ms / 0.801 ms | 0.629 ms / 0.828 ms | 1.10 / 0.97 | tie |
| rot-d5 | build |  |  | memory | 1 | xtim | 44 MiB (+0) / 44 MiB (+0) | 36 MiB (+1) / 36 MiB (+1) | 1.21 / 1.22 | loss |
| rot-d5 | decoder_setup |  |  | memory | 1 | pymatching | 84 MiB (+40) / 84 MiB (+40) | 75 MiB (+1) / 75 MiB (+1) | 1.12 / 1.12 | loss |
| rot-d5 | dem |  |  | memory | 1 | stim | 49 MiB (+5) / 49 MiB (+5) | 35 MiB (+0) / 35 MiB (+0) | 1.39 / 1.39 | loss |
| rot-d5 | dem |  |  | memory | 1 | xtim | 49 MiB (+5) / 49 MiB (+5) | 39 MiB (+3) / 39 MiB (+3) | 1.24 / 1.24 | loss |
| rot-d5 | dem_setup |  |  | memory | 1 | stim | 49 MiB (+5) / 49 MiB (+5) | 35 MiB (+1) / 35 MiB (+1) | 1.39 / 1.39 | loss |
| rot-d5 | dem_setup |  |  | memory | 1 | xtim | 49 MiB (+5) / 49 MiB (+5) | 40 MiB (+4) / 40 MiB (+4) | 1.23 / 1.22 | loss |
| rot-d5 | one_shot |  |  | first | 1 | stim | 0.279 ms / 0.31 ms | 0.0815 ms / 0.0702 ms | 3.42 / 4.42 | loss |
| rot-d5 | one_shot |  |  | memory | 1 | stim | 47 MiB (+3) / 47 MiB (+3) | 35 MiB (+0) / 35 MiB (+0) | 1.34 / 1.34 | loss |
| rot-d5 | one_shot_again |  |  | first | 1 | stim | 0.246 ms / 0.263 ms | 0.0703 ms / 0.0695 ms | 3.50 / 3.78 | loss |
| rot-d5 | one_shot_again |  |  | memory | 1 | stim | 47 MiB (+3) / 47 MiB (+3) | 35 MiB (+0) / 35 MiB (+0) | 1.34 / 1.34 | loss |
| rot-d5-r1000 | build |  |  | first | 1 | stim | 76.7 ms / 80.3 ms | 75.3 ms / 77.3 ms | 1.02 / 1.04 | tie |
| rot-d5-r1000 | build |  |  | memory | 1 | stim | 73 MiB (+12) / 73 MiB (+12) | 63 MiB (+11) / 63 MiB (+11) | 1.16 / 1.16 | loss |
| rot-d5-r1000 | decode | 1 |  | memory | 1 | pymatching | 375 MiB (+314) / 375 MiB (+314) | 371 MiB (+280) / 372 MiB (+281) | 1.01 / 1.01 | tie |
| rot-d5-r1000 | decode | 1024 |  | memory | 1 | pymatching | 375 MiB (+314) / 375 MiB (+314) | 372 MiB (+281) / 372 MiB (+281) | 1.01 / 1.01 | tie |
| rot-d5-r1000 | decode | 64 |  | memory | 1 | pymatching | 357 MiB (+297) / 357 MiB (+297) | 348 MiB (+258) / 348 MiB (+258) | 1.03 / 1.03 | tie |
| rot-d5-r1000 | decode | 65536 |  | memory | 1 | pymatching | 5,174 MiB (+5,114) / 5,175 MiB (+5,114) | 5,171 MiB (+5,081) / 5,171 MiB (+5,081) | 1.00 / 1.00 | tie |
| rot-d5-r1000 | dem |  |  | memory | 1 | stim | 228 MiB (+168) / 228 MiB (+168) | 173 MiB (+122) / 173 MiB (+122) | 1.32 / 1.32 | loss |
| rot-d5-r1000 | dem_setup |  |  | memory | 1 | stim | 228 MiB (+168) / 228 MiB (+168) | 229 MiB (+178) / 229 MiB (+178) | 1.00 / 1.00 | tie |
| rot-d5-r1000 | loop_dem |  |  | first | 1 | stim | 109 ms / 108 ms | 3.14 ms / 3.67 ms | 34.77 / 29.32 | loss |
| rot-d5-r1000 | loop_dem |  |  | memory | 1 | stim | 228 MiB (+167) / 228 MiB (+167) | 79 MiB (+27) / 79 MiB (+28) | 2.90 / 2.90 | loss |
| rot-d5-r1000 | loop_dem |  |  | warm | 1 | stim | 86.6 ms / 85.7 ms | 2.96 ms / 2.95 ms | 29.30 / 29.07 | loss |
| rot-d5-r1000 | one_shot |  |  | first | 1 | stim | 9.72 ms / 9.61 ms | 3.66 ms / 3.52 ms | 2.66 / 2.73 | loss |
| rot-d5-r1000 | one_shot |  |  | memory | 1 | stim | 95 MiB (+35) / 95 MiB (+35) | 72 MiB (+21) / 73 MiB (+21) | 1.32 / 1.31 | loss |
| rot-d5-r1000 | one_shot_again |  |  | first | 1 | stim | 9.36 ms / 9.96 ms | 3.52 ms / 3.55 ms | 2.66 / 2.81 | loss |
| rot-d5-r1000 | one_shot_again |  |  | memory | 1 | stim | 95 MiB (+35) / 95 MiB (+35) | 72 MiB (+21) / 72 MiB (+21) | 1.32 / 1.32 | loss |
| rot-d5-r1000 | read |  |  | first | 1 | stim | 0.431 ms / 0.449 ms | 0.118 ms / 0.105 ms | 3.65 / 4.26 | loss |
| rot-d5-r1000 | read |  |  | memory | 1 | stim | 89 MiB (+28) / 88 MiB (+28) | 79 MiB (+27) / 79 MiB (+27) | 1.13 / 1.13 | loss |
| rot-d5-r1000 | read |  |  | warm | 1 | stim | 0.0581 ms / 0.0575 ms | 0.03 ms / 0.0311 ms | 1.94 / 1.85 | loss |

## sdim cells without a time and without a competitor (13)

- rep-d81 decode 1048576 first 1: too large 6.9 GB, over 2.0 GB
- rot-d11-q3 decode 1048576 first 1: over the limit over the limit: one call took 102 s
- rot-d11-q3 script first 1: not supported the script's shot is drawn by Stim, at q = 2
- rot-d11-q5 decode 1048576 first 1: over the limit over the limit: one call took 175 s
- rot-d11-q5 script first 1: not supported the script's shot is drawn by Stim, at q = 2
- rot-d21 decode 1048576 first 1: too large 9.7 GB, over 2.0 GB
- rot-d21-q3 decode 1048576 first 1: too large 9.7 GB, over 2.0 GB
- rot-d21-q3 decode 65536 first 1: over the limit over the limit: one call took 203 s
- rot-d21-q3 script first 1: not supported the script's shot is drawn by Stim, at q = 2
- rot-d21-q65537 script first 1: not supported the script's shot is drawn by Stim, at q = 2
- rot-d3-r5000 decode 1048576 first 1: too large 41.9 GB, over 2.0 GB
- rot-d3-r5000 decode 65536 first 1: too large 2.6 GB, over 2.0 GB
- rot-d5-r1000 decode 1048576 first 1: too large 25.2 GB, over 2.0 GB

Thread scaling: not measured. It needs a run with --threads 1,N.
