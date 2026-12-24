# Win table

- pymatching: pymatching 2.4.0, stim 1.16.0, isa not reported by the package, numpy 2.5.5
- sdim: sdim 2.0.1, commit 495ad40c244f, dirty False, backend sdim backend: native, isa avx512 (supported: scalar, sse2, avx2, avx512), isa avx512, numpy 2.5.3, switches SDIM_DEM_EVENTS=1 SDIM_FRAME_EVENTS=1 SDIM_RECORD_FILLS=1
- stim: stim 1.16.0, module stim._stim_sse2, isa sse2, numpy 2.5.5
- xtim: xtim 4.4.0, engine xtim-engine-19, isa not reported by the package, numpy 2.5.5
- run of 2026-12-24T04:37:46Z on Intel(R) Xeon(R) Processor @ 2.10GHz, 4 cores, with sse2 sse4_2 avx avx2 bmi2 avx512f avx512bw avx512vl
- run of 2026-12-24T04:39:14Z on Intel(R) Xeon(R) Processor @ 2.10GHz, 4 cores, with sse2 sse4_2 avx avx2 bmi2 avx512f avx512bw avx512vl
- run of 2026-12-24T04:40:46Z on Intel(R) Xeon(R) Processor @ 2.10GHz, 4 cores, with sse2 sse4_2 avx avx2 bmi2 avx512f avx512bw avx512vl
- run of 2026-12-24T04:43:23Z on Intel(R) Xeon(R) Processor @ 2.10GHz, 4 cores, with sse2 sse4_2 avx avx2 bmi2 avx512f avx512bw avx512vl
- run of 2026-12-24T04:44:53Z on Intel(R) Xeon(R) Processor @ 2.10GHz, 4 cores, with sse2 sse4_2 avx avx2 bmi2 avx512f avx512bw avx512vl
- run of 2026-12-24T04:50:54Z on Intel(R) Xeon(R) Processor @ 2.10GHz, 4 cores, with sse2 sse4_2 avx avx2 bmi2 avx512f avx512bw avx512vl
- run of 2026-12-24T04:53:27Z on Intel(R) Xeon(R) Processor @ 2.10GHz, 4 cores, with sse2 sse4_2 avx avx2 bmi2 avx512f avx512bw avx512vl
- run of 2026-12-24T04:57:24Z on Intel(R) Xeon(R) Processor @ 2.10GHz, 4 cores, with sse2 sse4_2 avx avx2 bmi2 avx512f avx512bw avx512vl
- run of 2026-12-24T04:59:13Z on Intel(R) Xeon(R) Processor @ 2.10GHz, 4 cores, with sse2 sse4_2 avx avx2 bmi2 avx512f avx512bw avx512vl
- run of 2026-12-24T05:01:37Z on Intel(R) Xeon(R) Processor @ 2.10GHz, 4 cores, with sse2 sse4_2 avx avx2 bmi2 avx512f avx512bw avx512vl

## Counts

| against | step | mode | win | tie | loss | failed | one order |
|---|---|---|---:|---:|---:|---:|---:|
| pymatching | decode | first | 9 | 2 | 13 | 0 | 0 |
| pymatching | decode | memory | 0 | 2 | 22 | 0 | 0 |
| pymatching | decoder_setup | first | 0 | 0 | 8 | 0 | 0 |
| pymatching | decoder_setup | memory | 1 | 2 | 5 | 0 | 0 |
| stim | build | first | 5 | 0 | 3 | 0 | 0 |
| stim | build | memory | 0 | 0 | 8 | 0 | 0 |
| stim | dem | first | 8 | 0 | 0 | 0 | 0 |
| stim | dem | memory | 0 | 0 | 8 | 0 | 0 |
| stim | dem_sample | first | 48 | 0 | 0 | 0 | 0 |
| stim | dem_sample | memory | 12 | 0 | 36 | 0 | 0 |
| stim | dem_setup | first | 2 | 1 | 5 | 0 | 0 |
| stim | dem_setup | memory | 1 | 0 | 7 | 0 | 0 |
| stim | frame_sample | first | 18 | 0 | 30 | 0 | 0 |
| stim | frame_sample | memory | 10 | 0 | 38 | 0 | 0 |
| stim | frame_setup | first | 0 | 0 | 8 | 0 | 0 |
| stim | frame_setup | memory | 0 | 0 | 8 | 0 | 0 |
| stim | measure_sample | first | 15 | 0 | 33 | 0 | 0 |
| stim | measure_sample | memory | 0 | 1 | 47 | 0 | 0 |
| stim | one_shot | first | 4 | 1 | 3 | 0 | 0 |
| stim | one_shot | memory | 0 | 0 | 8 | 0 | 0 |
| stim | one_shot_again | first | 5 | 0 | 3 | 0 | 0 |
| stim | one_shot_again | memory | 0 | 0 | 8 | 0 | 0 |
| xtim | build | first | 6 | 0 | 2 | 0 | 0 |
| xtim | build | memory | 2 | 0 | 6 | 0 | 0 |
| xtim | dem | first | 8 | 0 | 0 | 0 | 0 |
| xtim | dem | memory | 1 | 0 | 7 | 0 | 0 |
| xtim | dem_sample | first | 37 | 2 | 9 | 0 | 0 |
| xtim | dem_sample | memory | 2 | 1 | 21 | 0 | 0 |
| xtim | dem_setup | first | 4 | 1 | 3 | 0 | 0 |
| xtim | dem_setup | memory | 1 | 0 | 7 | 0 | 0 |
| xtim | frame_sample | first | 10 | 0 | 38 | 0 | 0 |
| xtim | frame_sample | memory | 15 | 0 | 9 | 0 | 0 |
| xtim | frame_setup | first | 8 | 0 | 0 | 0 | 0 |
| xtim | frame_setup | memory | 5 | 0 | 3 | 0 | 0 |
| all | | | 237 | 13 | 406 | 0 | 0 |

In the measure_sample and one_shot rows the outputs are not equal. sdim returns a column for every RESET as well as for every M, where Stim returns one for every M only (rot-d21: 19,362 columns against 9,681 from measure_sample). QuickQudits also returns one per M, on the circuit checked (fresh-rot-d5). xtim has no rows for these steps. Time and memory of these rows compare unequal outputs.

## Rows that are not won (419 of 656)

| circuit | step | batch | output | mode | threads | against | sdim, both orders | other, both orders | sdim / other | verdict |
|---|---|---:|---|---|---:|---|---:|---:|---:|---|
| rep-d81 | build |  |  | memory | 1 | stim | 48 MiB (+2) / 48 MiB (+2) | 41 MiB (+3) / 41 MiB (+3) | 1.17 / 1.17 | loss |
| rep-d81 | decode | 1 |  | first | 1 | pymatching | 16,159,354.0 ns / 16,275,768.0 ns | 8,928,439.0 ns / 9,145,788.0 ns | 1.81 / 1.78 | loss |
| rep-d81 | decode | 1 |  | memory | 1 | pymatching | 140 MiB (+93) / 140 MiB (+94) | 106 MiB (+29) / 106 MiB (+29) | 1.32 / 1.32 | loss |
| rep-d81 | decode | 1024 |  | first | 1 | pymatching | 34,613.4 ns / 34,277.6 ns | 20,901.9 ns / 21,078.3 ns | 1.66 / 1.63 | loss |
| rep-d81 | decode | 1024 |  | memory | 1 | pymatching | 141 MiB (+94) / 141 MiB (+94) | 106 MiB (+29) / 106 MiB (+29) | 1.33 / 1.33 | loss |
| rep-d81 | decode | 65536 |  | memory | 1 | pymatching | 945 MiB (+898) / 945 MiB (+898) | 961 MiB (+883) / 961 MiB (+883) | 0.98 / 0.98 | tie |
| rep-d81 | decoder_setup |  |  | first | 1 | pymatching | 197 ms / 198 ms | 16.2 ms / 15.7 ms | 12.13 / 12.63 | loss |
| rep-d81 | decoder_setup |  |  | memory | 1 | pymatching | 107 MiB (+61) / 107 MiB (+61) | 91 MiB (+14) / 91 MiB (+14) | 1.17 / 1.17 | loss |
| rep-d81 | dem |  |  | memory | 1 | stim | 79 MiB (+32) / 79 MiB (+32) | 47 MiB (+9) / 47 MiB (+9) | 1.68 / 1.68 | loss |
| rep-d81 | dem |  |  | memory | 1 | xtim | 79 MiB (+32) / 79 MiB (+32) | 75 MiB (+35) / 75 MiB (+35) | 1.06 / 1.06 | loss |
| rep-d81 | dem_sample | 1 | default | memory | 1 | stim | 79 MiB (+32) / 79 MiB (+32) | 48 MiB (+10) / 48 MiB (+10) | 1.63 / 1.63 | loss |
| rep-d81 | dem_sample | 1 | packed | memory | 1 | stim | 79 MiB (+32) / 79 MiB (+32) | 48 MiB (+10) / 48 MiB (+10) | 1.63 / 1.63 | loss |
| rep-d81 | dem_sample | 1 | packed | memory | 1 | xtim | 79 MiB (+32) / 79 MiB (+32) | 74 MiB (+35) / 75 MiB (+35) | 1.06 / 1.05 | loss |
| rep-d81 | dem_sample | 1024 | default | memory | 1 | stim | 84 MiB (+38) / 84 MiB (+38) | 54 MiB (+16) / 54 MiB (+16) | 1.57 / 1.57 | loss |
| rep-d81 | dem_sample | 1024 | default | first | 1 | xtim | 1,775.0 ns / 1,740.8 ns | 800.2 ns / 734.0 ns | 2.22 / 2.37 | loss |
| rep-d81 | dem_sample | 1024 | packed | memory | 1 | stim | 79 MiB (+32) / 79 MiB (+32) | 48 MiB (+10) / 48 MiB (+10) | 1.64 / 1.63 | loss |
| rep-d81 | dem_sample | 1024 | packed | memory | 1 | xtim | 79 MiB (+32) / 79 MiB (+32) | 74 MiB (+35) / 74 MiB (+35) | 1.06 / 1.06 | loss |
| rep-d81 | dem_sample | 65536 | default | first | 1 | xtim | 1,408.1 ns / 1,348.9 ns | 705.4 ns / 667.6 ns | 2.00 / 2.02 | loss |
| rep-d81 | dem_sample | 65536 | packed | memory | 1 | xtim | 130 MiB (+83) / 130 MiB (+84) | 125 MiB (+86) / 125 MiB (+86) | 1.04 / 1.04 | loss |
| rep-d81 | dem_setup |  |  | first | 1 | stim | 4.67 ms / 4.29 ms | 3.22 ms / 3.05 ms | 1.45 / 1.41 | loss |
| rep-d81 | dem_setup |  |  | memory | 1 | stim | 79 MiB (+32) / 79 MiB (+32) | 49 MiB (+11) / 49 MiB (+11) | 1.60 / 1.60 | loss |
| rep-d81 | dem_setup |  |  | first | 1 | xtim | 4.67 ms / 4.29 ms | 4.43 ms / 4.43 ms | 1.05 / 0.97 | tie |
| rep-d81 | dem_setup |  |  | memory | 1 | xtim | 79 MiB (+32) / 79 MiB (+32) | 74 MiB (+35) / 75 MiB (+35) | 1.06 / 1.06 | loss |
| rep-d81 | frame_sample | 1 | default | first | 1 | stim | 2,678,490.0 ns / 2,552,425.0 ns | 714,074.0 ns / 747,012.0 ns | 3.75 / 3.42 | loss |
| rep-d81 | frame_sample | 1 | default | memory | 1 | stim | 52 MiB (+6) / 52 MiB (+6) | 42 MiB (+4) / 42 MiB (+4) | 1.25 / 1.25 | loss |
| rep-d81 | frame_sample | 1 | default | first | 1 | xtim | 2,678,490.0 ns / 2,552,425.0 ns | 2,426,330.0 ns / 2,367,018.0 ns | 1.10 / 1.08 | loss |
| rep-d81 | frame_sample | 1 | packed | first | 1 | stim | 2,521,131.0 ns / 2,559,413.0 ns | 714,074.0 ns / 747,012.0 ns | 3.53 / 3.43 | loss |
| rep-d81 | frame_sample | 1 | packed | memory | 1 | stim | 52 MiB (+6) / 52 MiB (+6) | 42 MiB (+4) / 42 MiB (+4) | 1.25 / 1.25 | loss |
| rep-d81 | frame_sample | 1 | packed | first | 1 | xtim | 2,521,131.0 ns / 2,559,413.0 ns | 2,426,330.0 ns / 2,367,018.0 ns | 1.04 / 1.08 | loss |
| rep-d81 | frame_sample | 1024 | default | memory | 1 | stim | 61 MiB (+15) / 61 MiB (+15) | 50 MiB (+12) / 50 MiB (+12) | 1.22 / 1.22 | loss |
| rep-d81 | frame_sample | 1024 | default | first | 1 | xtim | 12,992.1 ns / 13,878.9 ns | 3,608.8 ns / 3,587.2 ns | 3.60 / 3.87 | loss |
| rep-d81 | frame_sample | 1024 | packed | memory | 1 | stim | 56 MiB (+9) / 56 MiB (+9) | 44 MiB (+7) / 44 MiB (+6) | 1.25 / 1.25 | loss |
| rep-d81 | frame_sample | 1024 | packed | first | 1 | xtim | 11,015.3 ns / 11,590.1 ns | 3,608.8 ns / 3,587.2 ns | 3.05 / 3.23 | loss |
| rep-d81 | frame_sample | 65536 | default | first | 1 | xtim | 2,252.3 ns / 2,199.0 ns | 1,153.9 ns / 1,209.1 ns | 1.95 / 1.82 | loss |
| rep-d81 | frame_setup |  |  | first | 1 | stim | 2.51 ms / 2.45 ms | 1.33 ms / 1.31 ms | 1.89 / 1.86 | loss |
| rep-d81 | frame_setup |  |  | memory | 1 | stim | 52 MiB (+6) / 52 MiB (+6) | 43 MiB (+5) / 43 MiB (+5) | 1.22 / 1.22 | loss |
| rep-d81 | measure_sample | 1 | default | first | 1 | stim | 12,728,263.0 ns / 12,739,356.0 ns | 843,617.0 ns / 962,062.0 ns | 15.09 / 13.24 | loss |
| rep-d81 | measure_sample | 1 | default | memory | 1 | stim | 55 MiB (+8) / 55 MiB (+8) | 42 MiB (+5) / 42 MiB (+5) | 1.29 / 1.29 | loss |
| rep-d81 | measure_sample | 1 | packed | first | 1 | stim | 12,666,978.0 ns / 12,684,567.0 ns | 915,550.0 ns / 972,225.0 ns | 13.84 / 13.05 | loss |
| rep-d81 | measure_sample | 1 | packed | memory | 1 | stim | 55 MiB (+8) / 55 MiB (+8) | 43 MiB (+5) / 43 MiB (+5) | 1.29 / 1.29 | loss |
| rep-d81 | measure_sample | 1024 | default | first | 1 | stim | 20,302.6 ns / 19,976.3 ns | 17,447.0 ns / 18,015.5 ns | 1.16 / 1.11 | loss |
| rep-d81 | measure_sample | 1024 | default | memory | 1 | stim | 72 MiB (+26) / 72 MiB (+26) | 50 MiB (+12) / 50 MiB (+12) | 1.45 / 1.45 | loss |
| rep-d81 | measure_sample | 1024 | packed | memory | 1 | stim | 60 MiB (+14) / 60 MiB (+14) | 43 MiB (+6) / 43 MiB (+6) | 1.39 / 1.39 | loss |
| rep-d81 | measure_sample | 65536 | default | memory | 1 | stim | 883 MiB (+837) / 883 MiB (+837) | 517 MiB (+480) / 517 MiB (+480) | 1.71 / 1.71 | loss |
| rep-d81 | measure_sample | 65536 | packed | memory | 1 | stim | 164 MiB (+118) / 164 MiB (+118) | 159 MiB (+121) / 159 MiB (+121) | 1.03 / 1.04 | loss |
| rep-d81 | one_shot |  |  | memory | 1 | stim | 53 MiB (+7) / 53 MiB (+7) | 43 MiB (+6) / 43 MiB (+6) | 1.23 / 1.23 | loss |
| rep-d81 | one_shot_again |  |  | memory | 1 | stim | 53 MiB (+7) / 53 MiB (+7) | 43 MiB (+6) / 43 MiB (+6) | 1.23 / 1.23 | loss |
| rep-d9 | build |  |  | first | 1 | stim | 0.609 ms / 0.604 ms | 0.333 ms / 0.363 ms | 1.83 / 1.66 | loss |
| rep-d9 | build |  |  | memory | 1 | stim | 43 MiB (+0) / 43 MiB (+0) | 35 MiB (+0) / 35 MiB (+0) | 1.24 / 1.24 | loss |
| rep-d9 | build |  |  | first | 1 | xtim | 0.609 ms / 0.604 ms | 0.539 ms / 0.527 ms | 1.13 / 1.15 | loss |
| rep-d9 | build |  |  | memory | 1 | xtim | 43 MiB (+0) / 43 MiB (+0) | 37 MiB (+0) / 37 MiB (+0) | 1.19 / 1.19 | loss |
| rep-d9 | decode | 1 |  | first | 1 | pymatching | 296,396.0 ns / 288,662.0 ns | 248,115.0 ns / 267,167.0 ns | 1.19 / 1.08 | loss |
| rep-d9 | decode | 1 |  | memory | 1 | pymatching | 88 MiB (+44) / 88 MiB (+44) | 75 MiB (+1) / 75 MiB (+1) | 1.16 / 1.16 | loss |
| rep-d9 | decode | 1024 |  | first | 1 | pymatching | 471.5 ns / 519.0 ns | 438.9 ns / 378.0 ns | 1.07 / 1.37 | loss |
| rep-d9 | decode | 1024 |  | memory | 1 | pymatching | 88 MiB (+44) / 88 MiB (+44) | 75 MiB (+1) / 75 MiB (+1) | 1.17 / 1.17 | loss |
| rep-d9 | decode | 65536 |  | memory | 1 | pymatching | 98 MiB (+54) / 98 MiB (+54) | 85 MiB (+11) / 85 MiB (+11) | 1.14 / 1.14 | loss |
| rep-d9 | decoder_setup |  |  | first | 1 | pymatching | 194 ms / 195 ms | 0.224 ms / 0.24 ms | 867.12 / 809.70 | loss |
| rep-d9 | decoder_setup |  |  | memory | 1 | pymatching | 83 MiB (+39) / 83 MiB (+39) | 75 MiB (+0) / 75 MiB (+0) | 1.11 / 1.10 | loss |
| rep-d9 | dem |  |  | memory | 1 | stim | 47 MiB (+4) / 47 MiB (+4) | 35 MiB (+0) / 35 MiB (+0) | 1.35 / 1.35 | loss |
| rep-d9 | dem |  |  | memory | 1 | xtim | 47 MiB (+4) / 47 MiB (+4) | 39 MiB (+3) / 39 MiB (+3) | 1.21 / 1.21 | loss |
| rep-d9 | dem_sample | 1 | default | memory | 1 | stim | 48 MiB (+4) / 48 MiB (+4) | 35 MiB (+0) / 35 MiB (+0) | 1.36 / 1.36 | loss |
| rep-d9 | dem_sample | 1 | packed | memory | 1 | stim | 48 MiB (+4) / 48 MiB (+4) | 35 MiB (+0) / 35 MiB (+0) | 1.36 / 1.36 | loss |
| rep-d9 | dem_sample | 1 | packed | memory | 1 | xtim | 48 MiB (+4) / 48 MiB (+4) | 40 MiB (+4) / 40 MiB (+4) | 1.19 / 1.19 | loss |
| rep-d9 | dem_sample | 1024 | default | memory | 1 | stim | 48 MiB (+5) / 48 MiB (+5) | 35 MiB (+0) / 35 MiB (+0) | 1.36 / 1.36 | loss |
| rep-d9 | dem_sample | 1024 | packed | memory | 1 | stim | 48 MiB (+4) / 48 MiB (+4) | 35 MiB (+0) / 35 MiB (+0) | 1.36 / 1.36 | loss |
| rep-d9 | dem_sample | 1024 | packed | memory | 1 | xtim | 48 MiB (+4) / 48 MiB (+4) | 40 MiB (+4) / 40 MiB (+4) | 1.19 / 1.19 | loss |
| rep-d9 | dem_sample | 65536 | default | memory | 1 | stim | 53 MiB (+10) / 53 MiB (+10) | 44 MiB (+9) / 44 MiB (+9) | 1.20 / 1.20 | loss |
| rep-d9 | dem_sample | 65536 | default | first | 1 | xtim | 22.7 ns / 22.9 ns | 14.3 ns / 12.9 ns | 1.59 / 1.78 | loss |
| rep-d9 | dem_sample | 65536 | packed | memory | 1 | stim | 49 MiB (+5) / 48 MiB (+5) | 40 MiB (+5) / 40 MiB (+5) | 1.22 / 1.22 | loss |
| rep-d9 | dem_sample | 65536 | packed | memory | 1 | xtim | 49 MiB (+5) / 48 MiB (+5) | 40 MiB (+4) / 40 MiB (+4) | 1.20 / 1.20 | loss |
| rep-d9 | dem_setup |  |  | first | 1 | stim | 2.71 ms / 2.74 ms | 0.438 ms / 0.382 ms | 6.18 / 7.16 | loss |
| rep-d9 | dem_setup |  |  | memory | 1 | stim | 48 MiB (+4) / 48 MiB (+4) | 35 MiB (+0) / 35 MiB (+0) | 1.35 / 1.35 | loss |
| rep-d9 | dem_setup |  |  | first | 1 | xtim | 2.71 ms / 2.74 ms | 0.319 ms / 0.329 ms | 8.49 / 8.31 | loss |
| rep-d9 | dem_setup |  |  | memory | 1 | xtim | 48 MiB (+4) / 48 MiB (+4) | 40 MiB (+4) / 40 MiB (+4) | 1.19 / 1.19 | loss |
| rep-d9 | frame_sample | 1 | default | first | 1 | stim | 2,032,010.0 ns / 2,050,692.0 ns | 351,534.0 ns / 388,782.0 ns | 5.78 / 5.27 | loss |
| rep-d9 | frame_sample | 1 | default | memory | 1 | stim | 46 MiB (+3) / 46 MiB (+3) | 35 MiB (+0) / 35 MiB (+0) | 1.32 / 1.32 | loss |
| rep-d9 | frame_sample | 1 | default | first | 1 | xtim | 2,032,010.0 ns / 2,050,692.0 ns | 162,348.0 ns / 168,888.0 ns | 12.52 / 12.14 | loss |
| rep-d9 | frame_sample | 1 | packed | first | 1 | stim | 1,955,257.0 ns / 2,026,385.0 ns | 354,218.0 ns / 393,113.0 ns | 5.52 / 5.15 | loss |
| rep-d9 | frame_sample | 1 | packed | memory | 1 | stim | 46 MiB (+3) / 46 MiB (+3) | 35 MiB (+0) / 35 MiB (+0) | 1.32 / 1.32 | loss |
| rep-d9 | frame_sample | 1 | packed | first | 1 | xtim | 1,955,257.0 ns / 2,026,385.0 ns | 162,348.0 ns / 168,888.0 ns | 12.04 / 12.00 | loss |
| rep-d9 | frame_sample | 1 | packed | memory | 1 | xtim | 46 MiB (+3) / 46 MiB (+3) | 41 MiB (+5) / 41 MiB (+5) | 1.14 / 1.14 | loss |
| rep-d9 | frame_sample | 1024 | default | first | 1 | stim | 9,285.1 ns / 9,410.7 ns | 573.0 ns / 569.9 ns | 16.21 / 16.51 | loss |
| rep-d9 | frame_sample | 1024 | default | memory | 1 | stim | 48 MiB (+5) / 48 MiB (+5) | 35 MiB (+0) / 35 MiB (+0) | 1.36 / 1.37 | loss |
| rep-d9 | frame_sample | 1024 | default | first | 1 | xtim | 9,285.1 ns / 9,410.7 ns | 286.7 ns / 320.1 ns | 32.39 / 29.40 | loss |
| rep-d9 | frame_sample | 1024 | packed | first | 1 | stim | 9,070.1 ns / 9,285.5 ns | 581.5 ns / 569.9 ns | 15.60 / 16.29 | loss |
| rep-d9 | frame_sample | 1024 | packed | memory | 1 | stim | 48 MiB (+5) / 48 MiB (+5) | 35 MiB (+0) / 35 MiB (+0) | 1.36 / 1.37 | loss |
| rep-d9 | frame_sample | 1024 | packed | first | 1 | xtim | 9,070.1 ns / 9,285.5 ns | 286.7 ns / 320.1 ns | 31.64 / 29.01 | loss |
| rep-d9 | frame_sample | 1024 | packed | memory | 1 | xtim | 48 MiB (+5) / 48 MiB (+5) | 41 MiB (+5) / 41 MiB (+5) | 1.16 / 1.16 | loss |
| rep-d9 | frame_sample | 65536 | default | memory | 1 | stim | 53 MiB (+10) / 53 MiB (+10) | 45 MiB (+10) / 45 MiB (+10) | 1.18 / 1.18 | loss |
| rep-d9 | frame_sample | 65536 | default | first | 1 | xtim | 171.0 ns / 173.2 ns | 30.5 ns / 31.8 ns | 5.60 / 5.44 | loss |
| rep-d9 | frame_sample | 65536 | packed | memory | 1 | stim | 49 MiB (+5) / 49 MiB (+5) | 41 MiB (+6) / 41 MiB (+6) | 1.19 / 1.20 | loss |
| rep-d9 | frame_sample | 65536 | packed | first | 1 | xtim | 151.0 ns / 150.1 ns | 30.5 ns / 31.8 ns | 4.94 / 4.72 | loss |
| rep-d9 | frame_sample | 65536 | packed | memory | 1 | xtim | 49 MiB (+5) / 49 MiB (+5) | 42 MiB (+6) / 42 MiB (+6) | 1.17 / 1.17 | loss |
| rep-d9 | frame_setup |  |  | first | 1 | stim | 1.97 ms / 1.92 ms | 0.364 ms / 0.437 ms | 5.42 / 4.38 | loss |
| rep-d9 | frame_setup |  |  | memory | 1 | stim | 46 MiB (+3) / 46 MiB (+3) | 35 MiB (+0) / 35 MiB (+0) | 1.32 / 1.32 | loss |
| rep-d9 | frame_setup |  |  | memory | 1 | xtim | 46 MiB (+3) / 46 MiB (+3) | 41 MiB (+5) / 41 MiB (+5) | 1.14 / 1.14 | loss |
| rep-d9 | measure_sample | 1 | default | first | 1 | stim | 9,817,003.0 ns / 9,963,767.0 ns | 375,034.0 ns / 326,710.0 ns | 26.18 / 30.50 | loss |
| rep-d9 | measure_sample | 1 | default | memory | 1 | stim | 48 MiB (+5) / 48 MiB (+5) | 35 MiB (+0) / 35 MiB (+0) | 1.36 / 1.36 | loss |
| rep-d9 | measure_sample | 1 | packed | first | 1 | stim | 9,411,640.0 ns / 10,732,696.0 ns | 387,913.0 ns / 326,710.0 ns | 24.26 / 32.85 | loss |
| rep-d9 | measure_sample | 1 | packed | memory | 1 | stim | 48 MiB (+5) / 48 MiB (+5) | 35 MiB (+0) / 35 MiB (+0) | 1.36 / 1.36 | loss |
| rep-d9 | measure_sample | 1024 | default | first | 1 | stim | 9,214.5 ns / 10,372.1 ns | 580.1 ns / 614.0 ns | 15.88 / 16.89 | loss |
| rep-d9 | measure_sample | 1024 | default | memory | 1 | stim | 48 MiB (+5) / 48 MiB (+5) | 35 MiB (+0) / 35 MiB (+0) | 1.37 / 1.37 | loss |
| rep-d9 | measure_sample | 1024 | packed | first | 1 | stim | 9,673.8 ns / 9,721.0 ns | 580.1 ns / 641.9 ns | 16.67 / 15.14 | loss |
| rep-d9 | measure_sample | 1024 | packed | memory | 1 | stim | 48 MiB (+5) / 48 MiB (+5) | 35 MiB (+0) / 35 MiB (+0) | 1.36 / 1.37 | loss |
| rep-d9 | measure_sample | 65536 | default | memory | 1 | stim | 59 MiB (+16) / 59 MiB (+16) | 41 MiB (+6) / 41 MiB (+6) | 1.43 / 1.44 | loss |
| rep-d9 | measure_sample | 65536 | packed | memory | 1 | stim | 50 MiB (+7) / 50 MiB (+7) | 39 MiB (+4) / 39 MiB (+4) | 1.28 / 1.28 | loss |
| rep-d9 | one_shot |  |  | first | 1 | stim | 0.139 ms / 0.137 ms | 0.0456 ms / 0.0444 ms | 3.04 / 3.10 | loss |
| rep-d9 | one_shot |  |  | memory | 1 | stim | 46 MiB (+3) / 46 MiB (+3) | 35 MiB (+0) / 35 MiB (+0) | 1.30 / 1.31 | loss |
| rep-d9 | one_shot_again |  |  | first | 1 | stim | 0.127 ms / 0.126 ms | 0.043 ms / 0.0419 ms | 2.96 / 2.99 | loss |
| rep-d9 | one_shot_again |  |  | memory | 1 | stim | 46 MiB (+3) / 46 MiB (+3) | 35 MiB (+0) / 35 MiB (+0) | 1.31 / 1.31 | loss |
| rot-d11 | build |  |  | memory | 1 | stim | 45 MiB (+1) / 45 MiB (+1) | 36 MiB (+1) / 36 MiB (+1) | 1.23 / 1.24 | loss |
| rot-d11 | build |  |  | memory | 1 | xtim | 45 MiB (+1) / 45 MiB (+1) | 41 MiB (+4) / 41 MiB (+4) | 1.09 / 1.09 | loss |
| rot-d11 | decode | 1 |  | first | 1 | pymatching | 4,758,856.0 ns / 4,578,083.0 ns | 2,871,769.0 ns / 2,777,705.0 ns | 1.66 / 1.65 | loss |
| rot-d11 | decode | 1 |  | memory | 1 | pymatching | 108 MiB (+64) / 108 MiB (+64) | 92 MiB (+17) / 92 MiB (+17) | 1.17 / 1.16 | loss |
| rot-d11 | decode | 1024 |  | first | 1 | pymatching | 12,910.5 ns / 13,294.5 ns | 8,657.5 ns / 8,231.2 ns | 1.49 / 1.62 | loss |
| rot-d11 | decode | 1024 |  | memory | 1 | pymatching | 108 MiB (+64) / 108 MiB (+64) | 92 MiB (+17) / 92 MiB (+17) | 1.17 / 1.17 | loss |
| rot-d11 | decode | 65536 |  | memory | 1 | pymatching | 390 MiB (+346) / 390 MiB (+346) | 374 MiB (+299) / 375 MiB (+300) | 1.04 / 1.04 | loss |
| rot-d11 | decoder_setup |  |  | first | 1 | pymatching | 202 ms / 197 ms | 25.4 ms / 25.5 ms | 7.95 / 7.75 | loss |
| rot-d11 | decoder_setup |  |  | memory | 1 | pymatching | 91 MiB (+47) / 91 MiB (+47) | 89 MiB (+14) / 89 MiB (+14) | 1.02 / 1.02 | tie |
| rot-d11 | dem |  |  | memory | 1 | stim | 57 MiB (+13) / 57 MiB (+13) | 43 MiB (+7) / 43 MiB (+7) | 1.33 / 1.33 | loss |
| rot-d11 | dem |  |  | memory | 1 | xtim | 57 MiB (+13) / 57 MiB (+13) | 53 MiB (+16) / 53 MiB (+16) | 1.08 / 1.08 | loss |
| rot-d11 | dem_sample | 1 | default | memory | 1 | stim | 58 MiB (+13) / 58 MiB (+13) | 45 MiB (+9) / 45 MiB (+9) | 1.29 / 1.29 | loss |
| rot-d11 | dem_sample | 1 | packed | memory | 1 | stim | 58 MiB (+13) / 58 MiB (+13) | 45 MiB (+9) / 45 MiB (+9) | 1.29 / 1.28 | loss |
| rot-d11 | dem_sample | 1 | packed | memory | 1 | xtim | 58 MiB (+13) / 58 MiB (+13) | 54 MiB (+17) / 54 MiB (+17) | 1.07 / 1.07 | loss |
| rot-d11 | dem_sample | 1024 | default | memory | 1 | stim | 59 MiB (+15) / 59 MiB (+15) | 45 MiB (+9) / 45 MiB (+9) | 1.31 / 1.31 | loss |
| rot-d11 | dem_sample | 1024 | default | first | 1 | xtim | 497.9 ns / 481.8 ns | 488.7 ns / 492.4 ns | 1.02 / 0.98 | tie |
| rot-d11 | dem_sample | 1024 | packed | memory | 1 | stim | 58 MiB (+14) / 58 MiB (+14) | 45 MiB (+9) / 45 MiB (+9) | 1.29 / 1.29 | loss |
| rot-d11 | dem_sample | 1024 | packed | memory | 1 | xtim | 58 MiB (+14) / 58 MiB (+14) | 54 MiB (+17) / 54 MiB (+17) | 1.07 / 1.07 | loss |
| rot-d11 | dem_sample | 65536 | default | first | 1 | xtim | 349.2 ns / 309.7 ns | 230.9 ns / 226.6 ns | 1.51 / 1.37 | loss |
| rot-d11 | dem_sample | 65536 | packed | memory | 1 | xtim | 68 MiB (+24) / 68 MiB (+24) | 64 MiB (+28) / 64 MiB (+28) | 1.06 / 1.06 | loss |
| rot-d11 | dem_setup |  |  | first | 1 | stim | 4.07 ms / 3.24 ms | 4.12 ms / 4 ms | 0.99 / 0.81 | tie |
| rot-d11 | dem_setup |  |  | memory | 1 | stim | 57 MiB (+13) / 57 MiB (+13) | 46 MiB (+11) / 46 MiB (+11) | 1.24 / 1.24 | loss |
| rot-d11 | dem_setup |  |  | memory | 1 | xtim | 57 MiB (+13) / 57 MiB (+13) | 54 MiB (+17) / 54 MiB (+17) | 1.06 / 1.06 | loss |
| rot-d11 | frame_sample | 1 | default | first | 1 | stim | 2,022,552.0 ns / 2,178,044.0 ns | 421,271.0 ns / 445,084.0 ns | 4.80 / 4.89 | loss |
| rot-d11 | frame_sample | 1 | default | memory | 1 | stim | 48 MiB (+4) / 48 MiB (+4) | 36 MiB (+1) / 36 MiB (+1) | 1.31 / 1.31 | loss |
| rot-d11 | frame_sample | 1 | default | first | 1 | xtim | 2,022,552.0 ns / 2,178,044.0 ns | 951,421.0 ns / 1,062,646.0 ns | 2.13 / 2.05 | loss |
| rot-d11 | frame_sample | 1 | packed | first | 1 | stim | 2,032,239.0 ns / 2,236,788.0 ns | 421,271.0 ns / 469,996.0 ns | 4.82 / 4.76 | loss |
| rot-d11 | frame_sample | 1 | packed | memory | 1 | stim | 48 MiB (+4) / 48 MiB (+4) | 36 MiB (+1) / 36 MiB (+1) | 1.31 / 1.31 | loss |
| rot-d11 | frame_sample | 1 | packed | first | 1 | xtim | 2,032,239.0 ns / 2,236,788.0 ns | 951,421.0 ns / 1,062,646.0 ns | 2.14 / 2.10 | loss |
| rot-d11 | frame_sample | 1024 | default | first | 1 | stim | 9,746.1 ns / 10,088.2 ns | 4,382.9 ns / 4,320.1 ns | 2.22 / 2.34 | loss |
| rot-d11 | frame_sample | 1024 | default | memory | 1 | stim | 51 MiB (+7) / 51 MiB (+7) | 38 MiB (+3) / 38 MiB (+3) | 1.33 / 1.33 | loss |
| rot-d11 | frame_sample | 1024 | default | first | 1 | xtim | 9,746.1 ns / 10,088.2 ns | 1,323.3 ns / 1,313.2 ns | 7.36 / 7.68 | loss |
| rot-d11 | frame_sample | 1024 | packed | first | 1 | stim | 10,444.9 ns / 10,437.8 ns | 4,382.9 ns / 4,320.1 ns | 2.38 / 2.42 | loss |
| rot-d11 | frame_sample | 1024 | packed | memory | 1 | stim | 50 MiB (+6) / 50 MiB (+6) | 37 MiB (+2) / 37 MiB (+2) | 1.34 / 1.34 | loss |
| rot-d11 | frame_sample | 1024 | packed | first | 1 | xtim | 10,444.9 ns / 10,437.8 ns | 1,323.3 ns / 1,313.2 ns | 7.89 / 7.95 | loss |
| rot-d11 | frame_sample | 65536 | default | first | 1 | xtim | 606.9 ns / 605.0 ns | 452.8 ns / 468.9 ns | 1.34 / 1.29 | loss |
| rot-d11 | frame_setup |  |  | first | 1 | stim | 2.17 ms / 2.04 ms | 0.585 ms / 0.611 ms | 3.71 / 3.34 | loss |
| rot-d11 | frame_setup |  |  | memory | 1 | stim | 48 MiB (+4) / 48 MiB (+4) | 37 MiB (+1) / 37 MiB (+1) | 1.31 / 1.31 | loss |
| rot-d11 | measure_sample | 1 | default | first | 1 | stim | 10,716,646.0 ns / 10,851,241.0 ns | 491,281.0 ns / 524,402.0 ns | 21.81 / 20.69 | loss |
| rot-d11 | measure_sample | 1 | default | memory | 1 | stim | 50 MiB (+6) / 50 MiB (+6) | 37 MiB (+1) / 37 MiB (+1) | 1.36 / 1.36 | loss |
| rot-d11 | measure_sample | 1 | packed | first | 1 | stim | 11,098,906.0 ns / 11,038,465.0 ns | 491,281.0 ns / 531,181.0 ns | 22.59 / 20.78 | loss |
| rot-d11 | measure_sample | 1 | packed | memory | 1 | stim | 50 MiB (+6) / 50 MiB (+6) | 36 MiB (+1) / 36 MiB (+1) | 1.36 / 1.36 | loss |
| rot-d11 | measure_sample | 1024 | default | first | 1 | stim | 12,298.4 ns / 12,043.9 ns | 4,543.6 ns / 4,566.0 ns | 2.71 / 2.64 | loss |
| rot-d11 | measure_sample | 1024 | default | memory | 1 | stim | 54 MiB (+10) / 54 MiB (+10) | 38 MiB (+3) / 38 MiB (+3) | 1.40 / 1.41 | loss |
| rot-d11 | measure_sample | 1024 | packed | first | 1 | stim | 11,056.8 ns / 11,801.4 ns | 4,543.6 ns / 4,566.0 ns | 2.43 / 2.58 | loss |
| rot-d11 | measure_sample | 1024 | packed | memory | 1 | stim | 51 MiB (+7) / 51 MiB (+7) | 37 MiB (+1) / 37 MiB (+1) | 1.38 / 1.39 | loss |
| rot-d11 | measure_sample | 65536 | default | memory | 1 | stim | 233 MiB (+189) / 233 MiB (+189) | 147 MiB (+112) / 147 MiB (+112) | 1.58 / 1.58 | loss |
| rot-d11 | measure_sample | 65536 | packed | memory | 1 | stim | 75 MiB (+31) / 75 MiB (+31) | 72 MiB (+37) / 72 MiB (+37) | 1.04 / 1.04 | loss |
| rot-d11 | one_shot |  |  | memory | 1 | stim | 48 MiB (+4) / 48 MiB (+4) | 37 MiB (+2) / 37 MiB (+2) | 1.30 / 1.30 | loss |
| rot-d11 | one_shot_again |  |  | memory | 1 | stim | 48 MiB (+4) / 48 MiB (+4) | 37 MiB (+1) / 37 MiB (+2) | 1.30 / 1.30 | loss |
| rot-d11-biased | build |  |  | memory | 1 | stim | 45 MiB (+1) / 45 MiB (+1) | 36 MiB (+1) / 36 MiB (+1) | 1.23 / 1.23 | loss |
| rot-d11-biased | build |  |  | memory | 1 | xtim | 45 MiB (+1) / 45 MiB (+1) | 41 MiB (+4) / 41 MiB (+4) | 1.09 / 1.09 | loss |
| rot-d11-biased | decode | 1 |  | first | 1 | pymatching | 4,644,895.0 ns / 4,930,824.0 ns | 2,631,979.0 ns / 2,707,531.0 ns | 1.76 / 1.82 | loss |
| rot-d11-biased | decode | 1 |  | memory | 1 | pymatching | 108 MiB (+64) / 108 MiB (+64) | 86 MiB (+11) / 86 MiB (+11) | 1.26 / 1.26 | loss |
| rot-d11-biased | decode | 1024 |  | first | 1 | pymatching | 14,572.0 ns / 15,384.2 ns | 9,633.4 ns / 9,767.8 ns | 1.51 / 1.57 | loss |
| rot-d11-biased | decode | 1024 |  | memory | 1 | pymatching | 108 MiB (+64) / 108 MiB (+64) | 86 MiB (+11) / 86 MiB (+11) | 1.26 / 1.26 | loss |
| rot-d11-biased | decode | 65536 |  | memory | 1 | pymatching | 314 MiB (+270) / 314 MiB (+270) | 292 MiB (+217) / 292 MiB (+217) | 1.08 / 1.08 | loss |
| rot-d11-biased | decoder_setup |  |  | first | 1 | pymatching | 196 ms / 199 ms | 12.8 ms / 13.3 ms | 15.23 / 14.97 | loss |
| rot-d11-biased | decoder_setup |  |  | memory | 1 | pymatching | 95 MiB (+51) / 95 MiB (+51) | 83 MiB (+8) / 83 MiB (+8) | 1.14 / 1.14 | loss |
| rot-d11-biased | dem |  |  | memory | 1 | stim | 64 MiB (+20) / 64 MiB (+20) | 40 MiB (+5) / 40 MiB (+5) | 1.59 / 1.59 | loss |
| rot-d11-biased | dem |  |  | memory | 1 | xtim | 64 MiB (+20) / 64 MiB (+20) | 53 MiB (+16) / 53 MiB (+16) | 1.20 / 1.20 | loss |
| rot-d11-biased | dem_sample | 1 | default | memory | 1 | stim | 64 MiB (+20) / 64 MiB (+20) | 41 MiB (+6) / 41 MiB (+6) | 1.55 / 1.55 | loss |
| rot-d11-biased | dem_sample | 1 | packed | memory | 1 | stim | 64 MiB (+20) / 64 MiB (+20) | 41 MiB (+6) / 41 MiB (+6) | 1.55 / 1.55 | loss |
| rot-d11-biased | dem_sample | 1 | packed | memory | 1 | xtim | 64 MiB (+20) / 64 MiB (+20) | 53 MiB (+16) / 53 MiB (+16) | 1.21 / 1.21 | loss |
| rot-d11-biased | dem_sample | 1024 | default | memory | 1 | stim | 65 MiB (+21) / 65 MiB (+21) | 42 MiB (+6) / 42 MiB (+6) | 1.56 / 1.56 | loss |
| rot-d11-biased | dem_sample | 1024 | default | first | 1 | xtim | 467.7 ns / 511.6 ns | 452.4 ns / 456.2 ns | 1.03 / 1.12 | loss |
| rot-d11-biased | dem_sample | 1024 | packed | memory | 1 | stim | 64 MiB (+20) / 64 MiB (+20) | 41 MiB (+6) / 41 MiB (+6) | 1.56 / 1.56 | loss |
| rot-d11-biased | dem_sample | 1024 | packed | memory | 1 | xtim | 64 MiB (+20) / 64 MiB (+20) | 53 MiB (+16) / 53 MiB (+16) | 1.22 / 1.22 | loss |
| rot-d11-biased | dem_sample | 65536 | default | first | 1 | xtim | 304.6 ns / 303.4 ns | 259.5 ns / 265.1 ns | 1.17 / 1.14 | loss |
| rot-d11-biased | dem_sample | 65536 | packed | memory | 1 | xtim | 74 MiB (+30) / 74 MiB (+30) | 59 MiB (+22) / 59 MiB (+22) | 1.26 / 1.26 | loss |
| rot-d11-biased | dem_setup |  |  | first | 1 | stim | 3.43 ms / 3.46 ms | 2.57 ms / 2.66 ms | 1.34 / 1.30 | loss |
| rot-d11-biased | dem_setup |  |  | memory | 1 | stim | 64 MiB (+20) / 64 MiB (+20) | 42 MiB (+7) / 42 MiB (+7) | 1.51 / 1.51 | loss |
| rot-d11-biased | dem_setup |  |  | memory | 1 | xtim | 64 MiB (+20) / 64 MiB (+20) | 53 MiB (+16) / 53 MiB (+16) | 1.21 / 1.21 | loss |
| rot-d11-biased | frame_sample | 1 | default | first | 1 | stim | 6,337,290.0 ns / 6,313,428.0 ns | 2,084,144.0 ns / 2,151,030.0 ns | 3.04 / 2.94 | loss |
| rot-d11-biased | frame_sample | 1 | default | memory | 1 | stim | 49 MiB (+5) / 49 MiB (+5) | 36 MiB (+1) / 36 MiB (+1) | 1.34 / 1.33 | loss |
| rot-d11-biased | frame_sample | 1 | default | first | 1 | xtim | 6,337,290.0 ns / 6,313,428.0 ns | 1,692,335.0 ns / 1,674,484.0 ns | 3.74 / 3.77 | loss |
| rot-d11-biased | frame_sample | 1 | packed | first | 1 | stim | 6,493,494.0 ns / 6,615,602.0 ns | 2,084,144.0 ns / 2,151,030.0 ns | 3.12 / 3.08 | loss |
| rot-d11-biased | frame_sample | 1 | packed | memory | 1 | stim | 49 MiB (+5) / 49 MiB (+5) | 37 MiB (+1) / 36 MiB (+1) | 1.33 / 1.33 | loss |
| rot-d11-biased | frame_sample | 1 | packed | first | 1 | xtim | 6,493,494.0 ns / 6,615,602.0 ns | 1,692,335.0 ns / 1,674,484.0 ns | 3.84 / 3.95 | loss |
| rot-d11-biased | frame_sample | 1024 | default | first | 1 | stim | 15,022.0 ns / 14,954.1 ns | 6,152.4 ns / 6,037.3 ns | 2.44 / 2.48 | loss |
| rot-d11-biased | frame_sample | 1024 | default | memory | 1 | stim | 52 MiB (+8) / 52 MiB (+8) | 38 MiB (+3) / 38 MiB (+3) | 1.35 / 1.35 | loss |
| rot-d11-biased | frame_sample | 1024 | default | first | 1 | xtim | 15,022.0 ns / 14,954.1 ns | 1,908.3 ns / 1,978.7 ns | 7.87 / 7.56 | loss |
| rot-d11-biased | frame_sample | 1024 | packed | first | 1 | stim | 14,441.7 ns / 14,233.9 ns | 6,152.4 ns / 6,037.3 ns | 2.35 / 2.36 | loss |
| rot-d11-biased | frame_sample | 1024 | packed | memory | 1 | stim | 51 MiB (+7) / 51 MiB (+7) | 37 MiB (+2) / 37 MiB (+2) | 1.36 / 1.36 | loss |
| rot-d11-biased | frame_sample | 1024 | packed | first | 1 | xtim | 14,441.7 ns / 14,233.9 ns | 1,908.3 ns / 1,978.7 ns | 7.57 / 7.19 | loss |
| rot-d11-biased | frame_sample | 65536 | default | first | 1 | xtim | 1,090.3 ns / 1,088.1 ns | 506.8 ns / 519.0 ns | 2.15 / 2.10 | loss |
| rot-d11-biased | frame_sample | 65536 | packed | first | 1 | xtim | 815.3 ns / 850.4 ns | 506.8 ns / 519.0 ns | 1.61 / 1.64 | loss |
| rot-d11-biased | frame_setup |  |  | first | 1 | stim | 6.77 ms / 6.21 ms | 2.39 ms / 2.39 ms | 2.83 / 2.60 | loss |
| rot-d11-biased | frame_setup |  |  | memory | 1 | stim | 49 MiB (+5) / 49 MiB (+5) | 37 MiB (+1) / 37 MiB (+1) | 1.32 / 1.33 | loss |
| rot-d11-biased | measure_sample | 1 | default | first | 1 | stim | 15,180,596.0 ns / 14,872,951.0 ns | 2,140,965.0 ns / 2,147,973.0 ns | 7.09 / 6.92 | loss |
| rot-d11-biased | measure_sample | 1 | default | memory | 1 | stim | 50 MiB (+6) / 50 MiB (+6) | 37 MiB (+1) / 37 MiB (+1) | 1.38 / 1.38 | loss |
| rot-d11-biased | measure_sample | 1 | packed | first | 1 | stim | 15,383,553.0 ns / 15,045,014.0 ns | 2,140,965.0 ns / 2,147,973.0 ns | 7.19 / 7.00 | loss |
| rot-d11-biased | measure_sample | 1 | packed | memory | 1 | stim | 51 MiB (+6) / 51 MiB (+6) | 36 MiB (+1) / 36 MiB (+1) | 1.39 / 1.38 | loss |
| rot-d11-biased | measure_sample | 1024 | default | first | 1 | stim | 16,363.4 ns / 17,817.1 ns | 6,544.8 ns / 6,638.4 ns | 2.50 / 2.68 | loss |
| rot-d11-biased | measure_sample | 1024 | default | memory | 1 | stim | 55 MiB (+10) / 54 MiB (+10) | 38 MiB (+3) / 38 MiB (+3) | 1.42 / 1.42 | loss |
| rot-d11-biased | measure_sample | 1024 | packed | first | 1 | stim | 16,371.8 ns / 16,888.9 ns | 6,544.8 ns / 6,638.4 ns | 2.50 / 2.54 | loss |
| rot-d11-biased | measure_sample | 1024 | packed | memory | 1 | stim | 52 MiB (+8) / 52 MiB (+8) | 37 MiB (+1) / 37 MiB (+1) | 1.41 / 1.41 | loss |
| rot-d11-biased | measure_sample | 65536 | default | memory | 1 | stim | 234 MiB (+190) / 234 MiB (+190) | 147 MiB (+112) / 148 MiB (+112) | 1.59 / 1.59 | loss |
| rot-d11-biased | measure_sample | 65536 | packed | memory | 1 | stim | 76 MiB (+32) / 76 MiB (+32) | 72 MiB (+37) / 72 MiB (+37) | 1.05 / 1.05 | loss |
| rot-d11-biased | one_shot |  |  | first | 1 | stim | 0.433 ms / 0.546 ms | 0.537 ms / 0.526 ms | 0.81 / 1.04 | tie |
| rot-d11-biased | one_shot |  |  | memory | 1 | stim | 48 MiB (+4) / 48 MiB (+4) | 37 MiB (+2) / 37 MiB (+2) | 1.30 / 1.29 | loss |
| rot-d11-biased | one_shot_again |  |  | memory | 1 | stim | 48 MiB (+4) / 48 MiB (+4) | 37 MiB (+1) / 37 MiB (+1) | 1.30 / 1.30 | loss |
| rot-d11-p0.01 | build |  |  | memory | 1 | stim | 44 MiB (+1) / 45 MiB (+1) | 36 MiB (+1) / 36 MiB (+1) | 1.23 / 1.23 | loss |
| rot-d11-p0.01 | build |  |  | memory | 1 | xtim | 44 MiB (+1) / 45 MiB (+1) | 41 MiB (+4) / 41 MiB (+4) | 1.09 / 1.09 | loss |
| rot-d11-p0.01 | decode | 1 |  | first | 1 | pymatching | 4,902,500.0 ns / 5,295,988.0 ns | 3,076,851.0 ns / 3,136,666.0 ns | 1.59 / 1.69 | loss |
| rot-d11-p0.01 | decode | 1 |  | memory | 1 | pymatching | 108 MiB (+64) / 108 MiB (+64) | 92 MiB (+17) / 92 MiB (+17) | 1.17 / 1.17 | loss |
| rot-d11-p0.01 | decode | 1024 |  | memory | 1 | pymatching | 108 MiB (+64) / 108 MiB (+64) | 92 MiB (+17) / 92 MiB (+17) | 1.17 / 1.17 | loss |
| rot-d11-p0.01 | decode | 65536 |  | memory | 1 | pymatching | 390 MiB (+346) / 390 MiB (+346) | 374 MiB (+300) / 374 MiB (+299) | 1.04 / 1.04 | loss |
| rot-d11-p0.01 | decoder_setup |  |  | first | 1 | pymatching | 202 ms / 198 ms | 25.1 ms / 24.6 ms | 8.06 / 8.04 | loss |
| rot-d11-p0.01 | decoder_setup |  |  | memory | 1 | pymatching | 91 MiB (+47) / 91 MiB (+47) | 89 MiB (+14) / 89 MiB (+14) | 1.02 / 1.02 | tie |
| rot-d11-p0.01 | dem |  |  | memory | 1 | stim | 57 MiB (+13) / 57 MiB (+13) | 43 MiB (+7) / 43 MiB (+8) | 1.33 / 1.33 | loss |
| rot-d11-p0.01 | dem |  |  | memory | 1 | xtim | 57 MiB (+13) / 57 MiB (+13) | 53 MiB (+16) / 53 MiB (+16) | 1.08 / 1.08 | loss |
| rot-d11-p0.01 | dem_sample | 1 | default | memory | 1 | stim | 58 MiB (+13) / 57 MiB (+13) | 45 MiB (+9) / 45 MiB (+9) | 1.29 / 1.28 | loss |
| rot-d11-p0.01 | dem_sample | 1 | packed | memory | 1 | stim | 58 MiB (+13) / 58 MiB (+13) | 45 MiB (+9) / 45 MiB (+9) | 1.28 / 1.29 | loss |
| rot-d11-p0.01 | dem_sample | 1 | packed | memory | 1 | xtim | 58 MiB (+13) / 58 MiB (+13) | 54 MiB (+17) / 54 MiB (+17) | 1.07 / 1.07 | loss |
| rot-d11-p0.01 | dem_sample | 1024 | default | memory | 1 | stim | 59 MiB (+15) / 59 MiB (+15) | 45 MiB (+9) / 45 MiB (+9) | 1.31 / 1.31 | loss |
| rot-d11-p0.01 | dem_sample | 1024 | packed | memory | 1 | stim | 58 MiB (+14) / 58 MiB (+14) | 45 MiB (+9) / 45 MiB (+9) | 1.29 / 1.29 | loss |
| rot-d11-p0.01 | dem_sample | 1024 | packed | memory | 1 | xtim | 58 MiB (+14) / 58 MiB (+14) | 54 MiB (+17) / 54 MiB (+17) | 1.07 / 1.07 | loss |
| rot-d11-p0.01 | dem_sample | 65536 | packed | memory | 1 | xtim | 68 MiB (+24) / 68 MiB (+24) | 64 MiB (+28) / 64 MiB (+28) | 1.06 / 1.06 | loss |
| rot-d11-p0.01 | dem_setup |  |  | memory | 1 | stim | 57 MiB (+13) / 57 MiB (+13) | 46 MiB (+11) / 46 MiB (+11) | 1.24 / 1.24 | loss |
| rot-d11-p0.01 | dem_setup |  |  | memory | 1 | xtim | 57 MiB (+13) / 57 MiB (+13) | 54 MiB (+17) / 54 MiB (+17) | 1.07 / 1.06 | loss |
| rot-d11-p0.01 | frame_sample | 1 | default | first | 1 | stim | 2,090,621.0 ns / 2,169,779.0 ns | 435,042.0 ns / 442,256.0 ns | 4.81 / 4.91 | loss |
| rot-d11-p0.01 | frame_sample | 1 | default | memory | 1 | stim | 48 MiB (+4) / 48 MiB (+4) | 36 MiB (+1) / 36 MiB (+1) | 1.31 / 1.31 | loss |
| rot-d11-p0.01 | frame_sample | 1 | packed | first | 1 | stim | 2,030,498.0 ns / 2,177,102.0 ns | 447,420.0 ns / 474,569.0 ns | 4.54 / 4.59 | loss |
| rot-d11-p0.01 | frame_sample | 1 | packed | memory | 1 | stim | 48 MiB (+4) / 48 MiB (+4) | 36 MiB (+1) / 36 MiB (+1) | 1.31 / 1.31 | loss |
| rot-d11-p0.01 | frame_sample | 1024 | default | first | 1 | stim | 11,150.8 ns / 11,408.2 ns | 7,083.1 ns / 6,652.7 ns | 1.57 / 1.71 | loss |
| rot-d11-p0.01 | frame_sample | 1024 | default | memory | 1 | stim | 51 MiB (+7) / 51 MiB (+7) | 38 MiB (+3) / 38 MiB (+3) | 1.33 / 1.33 | loss |
| rot-d11-p0.01 | frame_sample | 1024 | default | first | 1 | xtim | 11,150.8 ns / 11,408.2 ns | 8,166.8 ns / 8,283.8 ns | 1.37 / 1.38 | loss |
| rot-d11-p0.01 | frame_sample | 1024 | packed | first | 1 | stim | 11,057.9 ns / 11,044.0 ns | 7,083.1 ns / 6,652.7 ns | 1.56 / 1.66 | loss |
| rot-d11-p0.01 | frame_sample | 1024 | packed | memory | 1 | stim | 50 MiB (+6) / 50 MiB (+6) | 37 MiB (+2) / 37 MiB (+2) | 1.34 / 1.34 | loss |
| rot-d11-p0.01 | frame_sample | 1024 | packed | first | 1 | xtim | 11,057.9 ns / 11,044.0 ns | 8,166.8 ns / 8,283.8 ns | 1.35 / 1.33 | loss |
| rot-d11-p0.01 | frame_setup |  |  | first | 1 | stim | 2.51 ms / 2.33 ms | 0.6 ms / 0.651 ms | 4.19 / 3.58 | loss |
| rot-d11-p0.01 | frame_setup |  |  | memory | 1 | stim | 48 MiB (+4) / 48 MiB (+4) | 37 MiB (+1) / 37 MiB (+1) | 1.30 / 1.31 | loss |
| rot-d11-p0.01 | measure_sample | 1 | default | first | 1 | stim | 11,093,245.0 ns / 11,129,861.0 ns | 514,427.0 ns / 520,106.0 ns | 21.56 / 21.40 | loss |
| rot-d11-p0.01 | measure_sample | 1 | default | memory | 1 | stim | 50 MiB (+6) / 50 MiB (+6) | 37 MiB (+1) / 37 MiB (+1) | 1.36 / 1.36 | loss |
| rot-d11-p0.01 | measure_sample | 1 | packed | first | 1 | stim | 10,958,142.0 ns / 10,360,181.0 ns | 514,427.0 ns / 590,044.0 ns | 21.30 / 17.56 | loss |
| rot-d11-p0.01 | measure_sample | 1 | packed | memory | 1 | stim | 50 MiB (+6) / 50 MiB (+6) | 37 MiB (+1) / 37 MiB (+1) | 1.36 / 1.36 | loss |
| rot-d11-p0.01 | measure_sample | 1024 | default | first | 1 | stim | 13,653.0 ns / 14,908.4 ns | 7,433.1 ns / 6,744.5 ns | 1.84 / 2.21 | loss |
| rot-d11-p0.01 | measure_sample | 1024 | default | memory | 1 | stim | 54 MiB (+10) / 54 MiB (+10) | 38 MiB (+3) / 38 MiB (+3) | 1.40 / 1.41 | loss |
| rot-d11-p0.01 | measure_sample | 1024 | packed | first | 1 | stim | 12,516.2 ns / 12,459.6 ns | 7,433.1 ns / 6,744.5 ns | 1.68 / 1.85 | loss |
| rot-d11-p0.01 | measure_sample | 1024 | packed | memory | 1 | stim | 51 MiB (+7) / 51 MiB (+7) | 37 MiB (+1) / 37 MiB (+1) | 1.39 / 1.39 | loss |
| rot-d11-p0.01 | measure_sample | 65536 | default | memory | 1 | stim | 233 MiB (+189) / 233 MiB (+189) | 147 MiB (+112) / 148 MiB (+112) | 1.58 / 1.58 | loss |
| rot-d11-p0.01 | measure_sample | 65536 | packed | memory | 1 | stim | 75 MiB (+31) / 75 MiB (+31) | 72 MiB (+37) / 72 MiB (+37) | 1.04 / 1.04 | loss |
| rot-d11-p0.01 | one_shot |  |  | memory | 1 | stim | 48 MiB (+4) / 48 MiB (+4) | 37 MiB (+2) / 37 MiB (+1) | 1.30 / 1.30 | loss |
| rot-d11-p0.01 | one_shot_again |  |  | memory | 1 | stim | 48 MiB (+4) / 48 MiB (+4) | 37 MiB (+1) / 37 MiB (+2) | 1.30 / 1.30 | loss |
| rot-d21 | build |  |  | memory | 1 | stim | 52 MiB (+3) / 52 MiB (+3) | 46 MiB (+6) / 46 MiB (+6) | 1.12 / 1.12 | loss |
| rot-d21 | decode | 1 |  | first | 1 | pymatching | 44,042,648.0 ns / 42,669,410.0 ns | 28,387,379.0 ns / 25,608,368.0 ns | 1.55 / 1.67 | loss |
| rot-d21 | decode | 1 |  | memory | 1 | pymatching | 238 MiB (+190) / 237 MiB (+188) | 205 MiB (+125) / 205 MiB (+125) | 1.16 / 1.15 | loss |
| rot-d21 | decode | 1024 |  | first | 1 | pymatching | 122,973.5 ns / 117,273.4 ns | 75,904.7 ns / 78,416.2 ns | 1.62 / 1.50 | loss |
| rot-d21 | decode | 1024 |  | memory | 1 | pymatching | 237 MiB (+189) / 237 MiB (+189) | 205 MiB (+125) / 205 MiB (+125) | 1.16 / 1.16 | loss |
| rot-d21 | decode | 65536 |  | memory | 1 | pymatching | 2,342 MiB (+2,294) / 2,345 MiB (+2,296) | 2,315 MiB (+2,235) / 2,315 MiB (+2,235) | 1.01 / 1.01 | tie |
| rot-d21 | decoder_setup |  |  | first | 1 | pymatching | 243 ms / 231 ms | 202 ms / 196 ms | 1.20 / 1.18 | loss |
| rot-d21 | dem |  |  | memory | 1 | stim | 119 MiB (+70) / 119 MiB (+70) | 98 MiB (+58) / 98 MiB (+58) | 1.22 / 1.22 | loss |
| rot-d21 | dem_sample | 1 | default | memory | 1 | stim | 119 MiB (+70) / 119 MiB (+70) | 111 MiB (+71) / 111 MiB (+71) | 1.07 / 1.07 | loss |
| rot-d21 | dem_sample | 1 | packed | memory | 1 | stim | 119 MiB (+70) / 119 MiB (+70) | 111 MiB (+71) / 111 MiB (+71) | 1.07 / 1.07 | loss |
| rot-d21 | dem_sample | 1024 | default | memory | 1 | stim | 123 MiB (+74) / 123 MiB (+74) | 111 MiB (+71) / 111 MiB (+71) | 1.10 / 1.10 | loss |
| rot-d21 | dem_sample | 1024 | default | first | 1 | xtim | 3,661.8 ns / 3,465.4 ns | 2,422.9 ns / 2,275.5 ns | 1.51 / 1.52 | loss |
| rot-d21 | dem_sample | 1024 | packed | memory | 1 | stim | 119 MiB (+70) / 119 MiB (+70) | 111 MiB (+71) / 111 MiB (+71) | 1.07 / 1.07 | loss |
| rot-d21 | dem_sample | 65536 | default | first | 1 | xtim | 2,564.7 ns / 2,492.9 ns | 2,149.4 ns / 2,088.2 ns | 1.19 / 1.19 | loss |
| rot-d21 | dem_sample | 65536 | packed | memory | 1 | xtim | 187 MiB (+138) / 187 MiB (+138) | 185 MiB (+144) / 185 MiB (+144) | 1.01 / 1.01 | tie |
| rot-d21 | frame_sample | 1 | default | first | 1 | stim | 3,367,879.0 ns / 3,758,034.0 ns | 1,035,624.0 ns / 1,091,446.0 ns | 3.25 / 3.44 | loss |
| rot-d21 | frame_sample | 1 | default | memory | 1 | stim | 57 MiB (+8) / 57 MiB (+8) | 47 MiB (+7) / 47 MiB (+7) | 1.22 / 1.21 | loss |
| rot-d21 | frame_sample | 1 | packed | first | 1 | stim | 3,079,075.0 ns / 3,428,061.0 ns | 1,035,624.0 ns / 1,091,446.0 ns | 2.97 / 3.14 | loss |
| rot-d21 | frame_sample | 1 | packed | memory | 1 | stim | 57 MiB (+8) / 57 MiB (+8) | 47 MiB (+7) / 47 MiB (+7) | 1.22 / 1.21 | loss |
| rot-d21 | frame_sample | 1024 | default | memory | 1 | stim | 70 MiB (+21) / 70 MiB (+21) | 59 MiB (+19) / 59 MiB (+18) | 1.20 / 1.19 | loss |
| rot-d21 | frame_sample | 1024 | default | first | 1 | xtim | 16,576.6 ns / 17,258.6 ns | 11,996.5 ns / 12,183.9 ns | 1.38 / 1.42 | loss |
| rot-d21 | frame_sample | 1024 | packed | memory | 1 | stim | 61 MiB (+13) / 61 MiB (+13) | 51 MiB (+11) / 51 MiB (+11) | 1.20 / 1.21 | loss |
| rot-d21 | frame_sample | 1024 | packed | first | 1 | xtim | 15,331.6 ns / 14,430.8 ns | 11,996.5 ns / 12,183.9 ns | 1.28 / 1.18 | loss |
| rot-d21 | frame_setup |  |  | first | 1 | stim | 3.26 ms / 3.29 ms | 1.83 ms / 1.92 ms | 1.78 / 1.71 | loss |
| rot-d21 | frame_setup |  |  | memory | 1 | stim | 57 MiB (+8) / 57 MiB (+8) | 48 MiB (+8) / 48 MiB (+8) | 1.18 / 1.18 | loss |
| rot-d21 | measure_sample | 1 | default | first | 1 | stim | 20,774,262.0 ns / 19,262,256.0 ns | 1,256,222.0 ns / 1,298,674.0 ns | 16.54 / 14.83 | loss |
| rot-d21 | measure_sample | 1 | default | memory | 1 | stim | 61 MiB (+12) / 61 MiB (+12) | 48 MiB (+8) / 48 MiB (+8) | 1.26 / 1.26 | loss |
| rot-d21 | measure_sample | 1 | packed | first | 1 | stim | 17,977,975.0 ns / 25,386,648.0 ns | 1,256,222.0 ns / 1,518,133.0 ns | 14.31 / 16.72 | loss |
| rot-d21 | measure_sample | 1 | packed | memory | 1 | stim | 61 MiB (+12) / 61 MiB (+12) | 48 MiB (+8) / 48 MiB (+8) | 1.26 / 1.27 | loss |
| rot-d21 | measure_sample | 1024 | default | first | 1 | stim | 33,580.7 ns / 33,820.7 ns | 26,604.1 ns / 28,420.8 ns | 1.26 / 1.19 | loss |
| rot-d21 | measure_sample | 1024 | default | memory | 1 | stim | 89 MiB (+40) / 89 MiB (+40) | 58 MiB (+18) / 58 MiB (+18) | 1.53 / 1.53 | loss |
| rot-d21 | measure_sample | 1024 | packed | first | 1 | stim | 28,085.6 ns / 33,372.3 ns | 26,604.1 ns / 28,420.8 ns | 1.06 / 1.17 | loss |
| rot-d21 | measure_sample | 1024 | packed | memory | 1 | stim | 70 MiB (+21) / 70 MiB (+21) | 48 MiB (+8) / 48 MiB (+8) | 1.45 / 1.44 | loss |
| rot-d21 | measure_sample | 65536 | default | memory | 1 | stim | 1,283 MiB (+1,235) / 1,283 MiB (+1,235) | 757 MiB (+717) / 757 MiB (+717) | 1.69 / 1.69 | loss |
| rot-d21 | measure_sample | 65536 | packed | memory | 1 | stim | 222 MiB (+174) / 222 MiB (+173) | 228 MiB (+188) / 228 MiB (+188) | 0.97 / 0.97 | tie |
| rot-d21 | one_shot |  |  | memory | 1 | stim | 59 MiB (+10) / 59 MiB (+10) | 49 MiB (+9) / 49 MiB (+9) | 1.20 / 1.19 | loss |
| rot-d21 | one_shot_again |  |  | memory | 1 | stim | 59 MiB (+10) / 59 MiB (+10) | 49 MiB (+9) / 49 MiB (+9) | 1.19 / 1.19 | loss |
| rot-d3 | build |  |  | first | 1 | stim | 0.506 ms / 0.481 ms | 0.206 ms / 0.232 ms | 2.46 / 2.07 | loss |
| rot-d3 | build |  |  | memory | 1 | stim | 43 MiB (+0) / 43 MiB (+0) | 35 MiB (+0) / 35 MiB (+0) | 1.24 / 1.24 | loss |
| rot-d3 | build |  |  | first | 1 | xtim | 0.506 ms / 0.481 ms | 0.336 ms / 0.319 ms | 1.51 / 1.51 | loss |
| rot-d3 | build |  |  | memory | 1 | xtim | 43 MiB (+0) / 43 MiB (+0) | 36 MiB (+0) / 36 MiB (+0) | 1.19 / 1.19 | loss |
| rot-d3 | decode | 1 |  | first | 1 | pymatching | 199,081.0 ns / 185,357.0 ns | 204,045.0 ns / 198,542.0 ns | 0.98 / 0.93 | tie |
| rot-d3 | decode | 1 |  | memory | 1 | pymatching | 87 MiB (+44) / 87 MiB (+44) | 75 MiB (+1) / 75 MiB (+1) | 1.16 / 1.16 | loss |
| rot-d3 | decode | 1024 |  | first | 1 | pymatching | 298.1 ns / 314.4 ns | 274.0 ns / 311.3 ns | 1.09 / 1.01 | tie |
| rot-d3 | decode | 1024 |  | memory | 1 | pymatching | 87 MiB (+44) / 87 MiB (+44) | 75 MiB (+1) / 75 MiB (+1) | 1.16 / 1.16 | loss |
| rot-d3 | decode | 65536 |  | memory | 1 | pymatching | 92 MiB (+49) / 92 MiB (+49) | 80 MiB (+6) / 80 MiB (+6) | 1.15 / 1.15 | loss |
| rot-d3 | decoder_setup |  |  | first | 1 | pymatching | 195 ms / 196 ms | 0.341 ms / 0.327 ms | 572.45 / 600.81 | loss |
| rot-d3 | decoder_setup |  |  | memory | 1 | pymatching | 82 MiB (+39) / 83 MiB (+39) | 75 MiB (+0) / 75 MiB (+0) | 1.10 / 1.11 | loss |
| rot-d3 | dem |  |  | memory | 1 | stim | 47 MiB (+4) / 47 MiB (+4) | 35 MiB (+0) / 35 MiB (+0) | 1.35 / 1.35 | loss |
| rot-d3 | dem |  |  | memory | 1 | xtim | 47 MiB (+4) / 47 MiB (+4) | 39 MiB (+3) / 39 MiB (+3) | 1.22 / 1.22 | loss |
| rot-d3 | dem_sample | 1 | default | memory | 1 | stim | 48 MiB (+4) / 48 MiB (+4) | 35 MiB (+0) / 35 MiB (+0) | 1.36 / 1.36 | loss |
| rot-d3 | dem_sample | 1 | packed | memory | 1 | stim | 48 MiB (+4) / 48 MiB (+4) | 35 MiB (+0) / 35 MiB (+0) | 1.36 / 1.36 | loss |
| rot-d3 | dem_sample | 1 | packed | memory | 1 | xtim | 48 MiB (+4) / 48 MiB (+4) | 40 MiB (+4) / 40 MiB (+4) | 1.20 / 1.19 | loss |
| rot-d3 | dem_sample | 1024 | default | memory | 1 | stim | 48 MiB (+4) / 48 MiB (+4) | 35 MiB (+0) / 35 MiB (+0) | 1.36 / 1.35 | loss |
| rot-d3 | dem_sample | 1024 | packed | memory | 1 | stim | 48 MiB (+4) / 48 MiB (+4) | 35 MiB (+0) / 35 MiB (+0) | 1.36 / 1.36 | loss |
| rot-d3 | dem_sample | 1024 | packed | memory | 1 | xtim | 48 MiB (+4) / 48 MiB (+4) | 40 MiB (+4) / 40 MiB (+4) | 1.19 / 1.20 | loss |
| rot-d3 | dem_sample | 65536 | default | memory | 1 | stim | 49 MiB (+6) / 49 MiB (+6) | 40 MiB (+6) / 40 MiB (+6) | 1.22 / 1.22 | loss |
| rot-d3 | dem_sample | 65536 | default | first | 1 | xtim | 11.0 ns / 11.1 ns | 10.7 ns / 10.3 ns | 1.03 / 1.08 | tie |
| rot-d3 | dem_sample | 65536 | packed | memory | 1 | stim | 48 MiB (+5) / 48 MiB (+5) | 39 MiB (+4) / 39 MiB (+4) | 1.22 / 1.22 | loss |
| rot-d3 | dem_sample | 65536 | packed | memory | 1 | xtim | 48 MiB (+5) / 48 MiB (+5) | 40 MiB (+4) / 40 MiB (+4) | 1.20 / 1.20 | loss |
| rot-d3 | dem_setup |  |  | first | 1 | stim | 2.63 ms / 2.69 ms | 0.389 ms / 0.42 ms | 6.74 / 6.40 | loss |
| rot-d3 | dem_setup |  |  | memory | 1 | stim | 48 MiB (+4) / 48 MiB (+4) | 35 MiB (+0) / 35 MiB (+0) | 1.35 / 1.35 | loss |
| rot-d3 | dem_setup |  |  | first | 1 | xtim | 2.63 ms / 2.69 ms | 0.358 ms / 0.368 ms | 7.33 / 7.30 | loss |
| rot-d3 | dem_setup |  |  | memory | 1 | xtim | 48 MiB (+4) / 48 MiB (+4) | 40 MiB (+4) / 40 MiB (+4) | 1.19 / 1.19 | loss |
| rot-d3 | frame_sample | 1 | default | first | 1 | stim | 1,969,731.0 ns / 2,001,517.0 ns | 367,836.0 ns / 349,511.0 ns | 5.35 / 5.73 | loss |
| rot-d3 | frame_sample | 1 | default | memory | 1 | stim | 46 MiB (+3) / 46 MiB (+3) | 35 MiB (+0) / 35 MiB (+0) | 1.32 / 1.32 | loss |
| rot-d3 | frame_sample | 1 | default | first | 1 | xtim | 1,969,731.0 ns / 2,001,517.0 ns | 176,267.0 ns / 174,749.0 ns | 11.17 / 11.45 | loss |
| rot-d3 | frame_sample | 1 | packed | first | 1 | stim | 2,079,313.0 ns / 2,032,593.0 ns | 367,836.0 ns / 371,761.0 ns | 5.65 / 5.47 | loss |
| rot-d3 | frame_sample | 1 | packed | memory | 1 | stim | 46 MiB (+3) / 46 MiB (+3) | 35 MiB (+0) / 35 MiB (+0) | 1.32 / 1.32 | loss |
| rot-d3 | frame_sample | 1 | packed | first | 1 | xtim | 2,079,313.0 ns / 2,032,593.0 ns | 176,267.0 ns / 174,749.0 ns | 11.80 / 11.63 | loss |
| rot-d3 | frame_sample | 1 | packed | memory | 1 | xtim | 46 MiB (+3) / 46 MiB (+3) | 40 MiB (+4) / 40 MiB (+4) | 1.15 / 1.15 | loss |
| rot-d3 | frame_sample | 1024 | default | first | 1 | stim | 8,903.7 ns / 9,534.5 ns | 443.7 ns / 441.2 ns | 20.07 / 21.61 | loss |
| rot-d3 | frame_sample | 1024 | default | memory | 1 | stim | 48 MiB (+5) / 48 MiB (+5) | 35 MiB (+0) / 35 MiB (+0) | 1.36 / 1.36 | loss |
| rot-d3 | frame_sample | 1024 | default | first | 1 | xtim | 8,903.7 ns / 9,534.5 ns | 258.6 ns / 252.5 ns | 34.43 / 37.76 | loss |
| rot-d3 | frame_sample | 1024 | packed | first | 1 | stim | 9,574.2 ns / 9,631.5 ns | 443.7 ns / 441.2 ns | 21.58 / 21.83 | loss |
| rot-d3 | frame_sample | 1024 | packed | memory | 1 | stim | 48 MiB (+5) / 48 MiB (+5) | 35 MiB (+0) / 35 MiB (+0) | 1.36 / 1.36 | loss |
| rot-d3 | frame_sample | 1024 | packed | first | 1 | xtim | 9,574.2 ns / 9,631.5 ns | 258.6 ns / 252.5 ns | 37.03 / 38.14 | loss |
| rot-d3 | frame_sample | 1024 | packed | memory | 1 | xtim | 48 MiB (+5) / 48 MiB (+5) | 41 MiB (+5) / 41 MiB (+5) | 1.18 / 1.18 | loss |
| rot-d3 | frame_sample | 65536 | default | first | 1 | stim | 158.2 ns / 157.8 ns | 99.0 ns / 99.0 ns | 1.60 / 1.59 | loss |
| rot-d3 | frame_sample | 65536 | default | memory | 1 | stim | 49 MiB (+6) / 49 MiB (+6) | 41 MiB (+7) / 41 MiB (+7) | 1.19 / 1.19 | loss |
| rot-d3 | frame_sample | 65536 | default | first | 1 | xtim | 158.2 ns / 157.8 ns | 22.9 ns / 25.2 ns | 6.92 / 6.25 | loss |
| rot-d3 | frame_sample | 65536 | packed | first | 1 | stim | 150.1 ns / 145.3 ns | 109.0 ns / 110.2 ns | 1.38 / 1.32 | loss |
| rot-d3 | frame_sample | 65536 | packed | memory | 1 | stim | 48 MiB (+5) / 48 MiB (+5) | 40 MiB (+5) / 40 MiB (+5) | 1.20 / 1.20 | loss |
| rot-d3 | frame_sample | 65536 | packed | first | 1 | xtim | 150.1 ns / 145.3 ns | 22.9 ns / 25.2 ns | 6.57 / 5.76 | loss |
| rot-d3 | frame_sample | 65536 | packed | memory | 1 | xtim | 48 MiB (+5) / 48 MiB (+5) | 41 MiB (+5) / 41 MiB (+5) | 1.18 / 1.18 | loss |
| rot-d3 | frame_setup |  |  | first | 1 | stim | 1.89 ms / 1.98 ms | 0.386 ms / 0.403 ms | 4.89 / 4.90 | loss |
| rot-d3 | frame_setup |  |  | memory | 1 | stim | 46 MiB (+3) / 46 MiB (+3) | 35 MiB (+0) / 35 MiB (+0) | 1.32 / 1.32 | loss |
| rot-d3 | frame_setup |  |  | memory | 1 | xtim | 46 MiB (+3) / 46 MiB (+3) | 40 MiB (+4) / 40 MiB (+4) | 1.15 / 1.15 | loss |
| rot-d3 | measure_sample | 1 | default | first | 1 | stim | 10,103,635.0 ns / 9,489,072.0 ns | 356,922.0 ns / 355,366.0 ns | 28.31 / 26.70 | loss |
| rot-d3 | measure_sample | 1 | default | memory | 1 | stim | 48 MiB (+5) / 48 MiB (+5) | 35 MiB (+0) / 35 MiB (+0) | 1.36 / 1.36 | loss |
| rot-d3 | measure_sample | 1 | packed | first | 1 | stim | 9,910,714.0 ns / 9,808,000.0 ns | 356,922.0 ns / 355,366.0 ns | 27.77 / 27.60 | loss |
| rot-d3 | measure_sample | 1 | packed | memory | 1 | stim | 48 MiB (+5) / 48 MiB (+5) | 35 MiB (+0) / 35 MiB (+0) | 1.36 / 1.36 | loss |
| rot-d3 | measure_sample | 1024 | default | first | 1 | stim | 9,557.4 ns / 9,510.8 ns | 450.2 ns / 460.7 ns | 21.23 / 20.64 | loss |
| rot-d3 | measure_sample | 1024 | default | memory | 1 | stim | 48 MiB (+5) / 48 MiB (+5) | 35 MiB (+0) / 35 MiB (+0) | 1.37 / 1.37 | loss |
| rot-d3 | measure_sample | 1024 | packed | first | 1 | stim | 9,623.5 ns / 9,890.1 ns | 500.0 ns / 460.7 ns | 19.25 / 21.47 | loss |
| rot-d3 | measure_sample | 1024 | packed | memory | 1 | stim | 48 MiB (+5) / 48 MiB (+5) | 35 MiB (+0) / 35 MiB (+0) | 1.37 / 1.36 | loss |
| rot-d3 | measure_sample | 65536 | default | first | 1 | stim | 181.5 ns / 190.5 ns | 114.4 ns / 113.1 ns | 1.59 / 1.68 | loss |
| rot-d3 | measure_sample | 65536 | default | memory | 1 | stim | 53 MiB (+9) / 53 MiB (+9) | 39 MiB (+4) / 39 MiB (+4) | 1.35 / 1.35 | loss |
| rot-d3 | measure_sample | 65536 | packed | first | 1 | stim | 175.2 ns / 174.8 ns | 125.9 ns / 120.3 ns | 1.39 / 1.45 | loss |
| rot-d3 | measure_sample | 65536 | packed | memory | 1 | stim | 49 MiB (+6) / 49 MiB (+6) | 39 MiB (+4) / 39 MiB (+4) | 1.26 / 1.26 | loss |
| rot-d3 | one_shot |  |  | first | 1 | stim | 0.165 ms / 0.16 ms | 0.0503 ms / 0.0777 ms | 3.29 / 2.06 | loss |
| rot-d3 | one_shot |  |  | memory | 1 | stim | 46 MiB (+3) / 46 MiB (+3) | 35 MiB (+0) / 35 MiB (+0) | 1.31 / 1.31 | loss |
| rot-d3 | one_shot_again |  |  | first | 1 | stim | 0.143 ms / 0.149 ms | 0.0616 ms / 0.0693 ms | 2.32 / 2.15 | loss |
| rot-d3 | one_shot_again |  |  | memory | 1 | stim | 46 MiB (+3) / 46 MiB (+3) | 35 MiB (+0) / 35 MiB (+0) | 1.31 / 1.31 | loss |
| rot-d5 | build |  |  | first | 1 | stim | 0.698 ms / 0.722 ms | 0.505 ms / 0.5 ms | 1.38 / 1.45 | loss |
| rot-d5 | build |  |  | memory | 1 | stim | 43 MiB (+0) / 43 MiB (+0) | 35 MiB (+0) / 35 MiB (+0) | 1.24 / 1.24 | loss |
| rot-d5 | build |  |  | memory | 1 | xtim | 43 MiB (+0) / 43 MiB (+0) | 37 MiB (+1) / 37 MiB (+1) | 1.18 / 1.18 | loss |
| rot-d5 | decode | 1 |  | first | 1 | pymatching | 511,765.0 ns / 481,433.0 ns | 406,292.0 ns / 391,444.0 ns | 1.26 / 1.23 | loss |
| rot-d5 | decode | 1 |  | memory | 1 | pymatching | 89 MiB (+45) / 89 MiB (+45) | 76 MiB (+2) / 76 MiB (+2) | 1.17 / 1.16 | loss |
| rot-d5 | decode | 1024 |  | first | 1 | pymatching | 1,123.5 ns / 1,125.7 ns | 880.9 ns / 859.9 ns | 1.28 / 1.31 | loss |
| rot-d5 | decode | 1024 |  | memory | 1 | pymatching | 89 MiB (+45) / 89 MiB (+45) | 76 MiB (+2) / 76 MiB (+2) | 1.17 / 1.16 | loss |
| rot-d5 | decode | 65536 |  | memory | 1 | pymatching | 112 MiB (+68) / 112 MiB (+68) | 99 MiB (+25) / 99 MiB (+25) | 1.13 / 1.13 | loss |
| rot-d5 | decoder_setup |  |  | first | 1 | pymatching | 194 ms / 192 ms | 1.87 ms / 2 ms | 104.06 / 96.38 | loss |
| rot-d5 | decoder_setup |  |  | memory | 1 | pymatching | 83 MiB (+40) / 83 MiB (+40) | 76 MiB (+1) / 76 MiB (+1) | 1.10 / 1.10 | loss |
| rot-d5 | dem |  |  | memory | 1 | stim | 48 MiB (+4) / 48 MiB (+4) | 35 MiB (+0) / 35 MiB (+0) | 1.35 / 1.35 | loss |
| rot-d5 | dem |  |  | memory | 1 | xtim | 48 MiB (+4) / 48 MiB (+4) | 40 MiB (+3) / 40 MiB (+3) | 1.21 / 1.21 | loss |
| rot-d5 | dem_sample | 1 | default | memory | 1 | stim | 48 MiB (+5) / 48 MiB (+5) | 36 MiB (+1) / 36 MiB (+1) | 1.35 / 1.35 | loss |
| rot-d5 | dem_sample | 1 | packed | memory | 1 | stim | 48 MiB (+5) / 48 MiB (+5) | 36 MiB (+1) / 36 MiB (+1) | 1.35 / 1.35 | loss |
| rot-d5 | dem_sample | 1 | packed | memory | 1 | xtim | 48 MiB (+5) / 48 MiB (+5) | 41 MiB (+4) / 41 MiB (+4) | 1.19 / 1.19 | loss |
| rot-d5 | dem_sample | 1024 | default | memory | 1 | stim | 48 MiB (+5) / 48 MiB (+5) | 36 MiB (+1) / 36 MiB (+1) | 1.35 / 1.35 | loss |
| rot-d5 | dem_sample | 1024 | packed | memory | 1 | stim | 48 MiB (+5) / 48 MiB (+5) | 36 MiB (+1) / 36 MiB (+1) | 1.35 / 1.35 | loss |
| rot-d5 | dem_sample | 1024 | packed | memory | 1 | xtim | 48 MiB (+5) / 48 MiB (+5) | 41 MiB (+4) / 41 MiB (+4) | 1.18 / 1.19 | loss |
| rot-d5 | dem_sample | 65536 | default | first | 1 | xtim | 33.7 ns / 32.4 ns | 26.8 ns / 25.9 ns | 1.25 / 1.25 | loss |
| rot-d5 | dem_sample | 65536 | packed | memory | 1 | xtim | 49 MiB (+6) / 49 MiB (+6) | 41 MiB (+5) / 41 MiB (+5) | 1.19 / 1.19 | loss |
| rot-d5 | dem_setup |  |  | first | 1 | stim | 2.78 ms / 2.93 ms | 0.65 ms / 0.635 ms | 4.28 / 4.61 | loss |
| rot-d5 | dem_setup |  |  | memory | 1 | stim | 48 MiB (+5) / 48 MiB (+5) | 36 MiB (+1) / 36 MiB (+1) | 1.35 / 1.35 | loss |
| rot-d5 | dem_setup |  |  | first | 1 | xtim | 2.78 ms / 2.93 ms | 0.829 ms / 0.835 ms | 3.35 / 3.51 | loss |
| rot-d5 | dem_setup |  |  | memory | 1 | xtim | 48 MiB (+5) / 48 MiB (+5) | 41 MiB (+4) / 41 MiB (+4) | 1.18 / 1.19 | loss |
| rot-d5 | frame_sample | 1 | default | first | 1 | stim | 1,868,345.0 ns / 2,046,998.0 ns | 359,649.0 ns / 347,900.0 ns | 5.19 / 5.88 | loss |
| rot-d5 | frame_sample | 1 | default | memory | 1 | stim | 46 MiB (+3) / 46 MiB (+3) | 35 MiB (+0) / 35 MiB (+0) | 1.32 / 1.32 | loss |
| rot-d5 | frame_sample | 1 | default | first | 1 | xtim | 1,868,345.0 ns / 2,046,998.0 ns | 199,658.0 ns / 237,494.0 ns | 9.36 / 8.62 | loss |
| rot-d5 | frame_sample | 1 | packed | first | 1 | stim | 1,973,186.0 ns / 2,015,452.0 ns | 371,383.0 ns / 347,900.0 ns | 5.31 / 5.79 | loss |
| rot-d5 | frame_sample | 1 | packed | memory | 1 | stim | 46 MiB (+3) / 46 MiB (+3) | 35 MiB (+0) / 35 MiB (+0) | 1.32 / 1.32 | loss |
| rot-d5 | frame_sample | 1 | packed | first | 1 | xtim | 1,973,186.0 ns / 2,015,452.0 ns | 199,658.0 ns / 237,494.0 ns | 9.88 / 8.49 | loss |
| rot-d5 | frame_sample | 1 | packed | memory | 1 | xtim | 46 MiB (+3) / 46 MiB (+3) | 42 MiB (+6) / 42 MiB (+6) | 1.10 / 1.10 | loss |
| rot-d5 | frame_sample | 1024 | default | first | 1 | stim | 9,441.6 ns / 9,284.3 ns | 749.8 ns / 739.4 ns | 12.59 / 12.56 | loss |
| rot-d5 | frame_sample | 1024 | default | memory | 1 | stim | 48 MiB (+5) / 48 MiB (+5) | 35 MiB (+0) / 35 MiB (+0) | 1.36 / 1.36 | loss |
| rot-d5 | frame_sample | 1024 | default | first | 1 | xtim | 9,441.6 ns / 9,284.3 ns | 348.4 ns / 371.0 ns | 27.10 / 25.02 | loss |
| rot-d5 | frame_sample | 1024 | packed | first | 1 | stim | 9,369.8 ns / 9,576.0 ns | 749.8 ns / 739.4 ns | 12.50 / 12.95 | loss |
| rot-d5 | frame_sample | 1024 | packed | memory | 1 | stim | 48 MiB (+5) / 48 MiB (+5) | 35 MiB (+0) / 35 MiB (+0) | 1.36 / 1.36 | loss |
| rot-d5 | frame_sample | 1024 | packed | first | 1 | xtim | 9,369.8 ns / 9,576.0 ns | 348.4 ns / 371.0 ns | 26.89 / 25.81 | loss |
| rot-d5 | frame_sample | 1024 | packed | memory | 1 | xtim | 48 MiB (+5) / 48 MiB (+5) | 43 MiB (+7) / 43 MiB (+7) | 1.12 / 1.12 | loss |
| rot-d5 | frame_sample | 65536 | default | memory | 1 | stim | 56 MiB (+12) / 55 MiB (+12) | 49 MiB (+15) / 49 MiB (+15) | 1.12 / 1.12 | loss |
| rot-d5 | frame_sample | 65536 | default | first | 1 | xtim | 184.8 ns / 183.9 ns | 51.5 ns / 51.5 ns | 3.59 / 3.57 | loss |
| rot-d5 | frame_sample | 65536 | packed | memory | 1 | stim | 49 MiB (+6) / 49 MiB (+6) | 43 MiB (+8) / 43 MiB (+8) | 1.14 / 1.14 | loss |
| rot-d5 | frame_sample | 65536 | packed | first | 1 | xtim | 154.1 ns / 165.8 ns | 51.5 ns / 51.5 ns | 2.99 / 3.22 | loss |
| rot-d5 | frame_sample | 65536 | packed | memory | 1 | xtim | 49 MiB (+6) / 49 MiB (+6) | 43 MiB (+7) / 44 MiB (+7) | 1.13 / 1.12 | loss |
| rot-d5 | frame_setup |  |  | first | 1 | stim | 2.11 ms / 1.97 ms | 0.377 ms / 0.391 ms | 5.59 / 5.04 | loss |
| rot-d5 | frame_setup |  |  | memory | 1 | stim | 46 MiB (+3) / 46 MiB (+3) | 35 MiB (+0) / 35 MiB (+0) | 1.32 / 1.32 | loss |
| rot-d5 | frame_setup |  |  | memory | 1 | xtim | 46 MiB (+3) / 46 MiB (+3) | 42 MiB (+6) / 42 MiB (+6) | 1.10 / 1.10 | loss |
| rot-d5 | measure_sample | 1 | default | first | 1 | stim | 10,164,424.0 ns / 10,120,893.0 ns | 384,605.0 ns / 362,340.0 ns | 26.43 / 27.93 | loss |
| rot-d5 | measure_sample | 1 | default | memory | 1 | stim | 48 MiB (+5) / 48 MiB (+5) | 35 MiB (+0) / 35 MiB (+0) | 1.36 / 1.36 | loss |
| rot-d5 | measure_sample | 1 | packed | first | 1 | stim | 10,141,305.0 ns / 9,807,347.0 ns | 396,033.0 ns / 362,340.0 ns | 25.61 / 27.07 | loss |
| rot-d5 | measure_sample | 1 | packed | memory | 1 | stim | 48 MiB (+5) / 48 MiB (+5) | 35 MiB (+0) / 35 MiB (+0) | 1.36 / 1.37 | loss |
| rot-d5 | measure_sample | 1024 | default | first | 1 | stim | 10,049.4 ns / 10,545.1 ns | 787.2 ns / 790.5 ns | 12.77 / 13.34 | loss |
| rot-d5 | measure_sample | 1024 | default | memory | 1 | stim | 49 MiB (+5) / 49 MiB (+5) | 35 MiB (+1) / 35 MiB (+1) | 1.37 / 1.37 | loss |
| rot-d5 | measure_sample | 1024 | packed | first | 1 | stim | 9,633.5 ns / 10,900.8 ns | 787.2 ns / 790.5 ns | 12.24 / 13.79 | loss |
| rot-d5 | measure_sample | 1024 | packed | memory | 1 | stim | 48 MiB (+5) / 48 MiB (+5) | 35 MiB (+0) / 35 MiB (+0) | 1.37 / 1.37 | loss |
| rot-d5 | measure_sample | 65536 | default | memory | 1 | stim | 69 MiB (+25) / 69 MiB (+25) | 47 MiB (+12) / 47 MiB (+12) | 1.46 / 1.46 | loss |
| rot-d5 | measure_sample | 65536 | packed | memory | 1 | stim | 51 MiB (+8) / 51 MiB (+8) | 42 MiB (+7) / 42 MiB (+7) | 1.21 / 1.21 | loss |
| rot-d5 | one_shot |  |  | first | 1 | stim | 0.155 ms / 0.151 ms | 0.0924 ms / 0.0766 ms | 1.68 / 1.97 | loss |
| rot-d5 | one_shot |  |  | memory | 1 | stim | 46 MiB (+3) / 46 MiB (+3) | 35 MiB (+0) / 35 MiB (+0) | 1.31 / 1.31 | loss |
| rot-d5 | one_shot_again |  |  | first | 1 | stim | 0.143 ms / 0.142 ms | 0.071 ms / 0.0784 ms | 2.02 / 1.82 | loss |
| rot-d5 | one_shot_again |  |  | memory | 1 | stim | 46 MiB (+3) / 46 MiB (+3) | 35 MiB (+0) / 35 MiB (+0) | 1.31 / 1.31 | loss |

## sdim cells without a time and without a competitor (18)

- rot-d11-q3 dem_sample 1 packed first 1: not supported bit-packed rows are for q = 2
- rot-d11-q3 dem_sample 1024 packed first 1: not supported bit-packed rows are for q = 2
- rot-d11-q3 dem_sample 65536 packed first 1: not supported bit-packed rows are for q = 2
- rot-d11-q3 frame_sample 1 packed first 1: not supported bit-packed rows are for q = 2
- rot-d11-q3 frame_sample 1024 packed first 1: not supported bit-packed rows are for q = 2
- rot-d11-q3 frame_sample 65536 packed first 1: not supported bit-packed rows are for q = 2
- rot-d11-q3 measure_sample 1 packed first 1: not supported bit-packed rows are for q = 2
- rot-d11-q3 measure_sample 1024 packed first 1: not supported bit-packed rows are for q = 2
- rot-d11-q3 measure_sample 65536 packed first 1: not supported bit-packed rows are for q = 2
- rot-d11-q5 dem_sample 1 packed first 1: not supported bit-packed rows are for q = 2
- rot-d11-q5 dem_sample 1024 packed first 1: not supported bit-packed rows are for q = 2
- rot-d11-q5 dem_sample 65536 packed first 1: not supported bit-packed rows are for q = 2
- rot-d11-q5 frame_sample 1 packed first 1: not supported bit-packed rows are for q = 2
- rot-d11-q5 frame_sample 1024 packed first 1: not supported bit-packed rows are for q = 2
- rot-d11-q5 frame_sample 65536 packed first 1: not supported bit-packed rows are for q = 2
- rot-d11-q5 measure_sample 1 packed first 1: not supported bit-packed rows are for q = 2
- rot-d11-q5 measure_sample 1024 packed first 1: not supported bit-packed rows are for q = 2
- rot-d11-q5 measure_sample 65536 packed first 1: not supported bit-packed rows are for q = 2

Thread scaling: not measured. It needs a run with --threads 1,N.
