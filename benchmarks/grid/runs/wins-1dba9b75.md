# Win table

- pymatching: pymatching 2.4.0, stim 1.16.0, isa not reported by the package, numpy 2.5.5
- quickqudits: quickqudits 1.0.1, numba 0.68.1, numpy 2.5.5
- sdim: sdim 2.0.1, commit 1dba9b75452c, dirty False, backend sdim backend: native, isa avx512 (supported: scalar, sse2, avx2, avx512), isa avx512, numpy 2.5.3
- stim: stim 1.16.0, module stim._stim_sse2, isa sse2, numpy 2.5.5
- xtim: xtim 4.4.0, engine xtim-engine-19, isa not reported by the package, numpy 2.5.5
- run of 2026-12-23T10:21:03Z on Intel(R) Xeon(R) Processor @ 2.10GHz, 4 cores, with sse2 sse4_2 avx avx2 bmi2 avx512f avx512bw avx512vl
- run of 2026-12-23T10:22:17Z on Intel(R) Xeon(R) Processor @ 2.10GHz, 4 cores, with sse2 sse4_2 avx avx2 bmi2 avx512f avx512bw avx512vl
- run of 2026-12-23T10:26:42Z on Intel(R) Xeon(R) Processor @ 2.10GHz, 4 cores, with sse2 sse4_2 avx avx2 bmi2 avx512f avx512bw avx512vl
- run of 2026-12-23T10:37:11Z on Intel(R) Xeon(R) Processor @ 2.10GHz, 4 cores, with sse2 sse4_2 avx avx2 bmi2 avx512f avx512bw avx512vl
- run of 2026-12-23T11:20:51Z on Intel(R) Xeon(R) Processor @ 2.10GHz, 4 cores, with sse2 sse4_2 avx avx2 bmi2 avx512f avx512bw avx512vl
- run of 2026-12-23T11:22:35Z on Intel(R) Xeon(R) Processor @ 2.10GHz, 4 cores, with sse2 sse4_2 avx avx2 bmi2 avx512f avx512bw avx512vl
- run of 2026-12-23T11:44:25Z on Intel(R) Xeon(R) Processor @ 2.10GHz, 4 cores, with sse2 sse4_2 avx avx2 bmi2 avx512f avx512bw avx512vl
- run of 2026-12-23T12:01:43Z on Intel(R) Xeon(R) Processor @ 2.10GHz, 4 cores, with sse2 sse4_2 avx avx2 bmi2 avx512f avx512bw avx512vl
- run of 2026-12-23T12:34:12Z on Intel(R) Xeon(R) Processor @ 2.10GHz, 4 cores, with sse2 sse4_2 avx avx2 bmi2 avx512f avx512bw avx512vl
- run of 2026-12-23T12:54:46Z on Intel(R) Xeon(R) Processor @ 2.10GHz, 4 cores, with sse2 sse4_2 avx avx2 bmi2 avx512f avx512bw avx512vl
- run of 2026-12-23T13:17:20Z on Intel(R) Xeon(R) Processor @ 2.10GHz, 4 cores, with sse2 sse4_2 avx avx2 bmi2 avx512f avx512bw avx512vl

## Counts

| against | step | mode | win | tie | loss | failed | one order |
|---|---|---|---:|---:|---:|---:|---:|
| pymatching | decode | warm | 32 | 0 | 8 | 0 | 0 |
| pymatching | decoder_setup | warm | 8 | 0 | 0 | 0 | 0 |
| stim | build | warm | 8 | 0 | 0 | 0 | 0 |
| stim | dem | warm | 8 | 0 | 0 | 0 | 0 |
| stim | dem_sample | warm | 78 | 2 | 0 | 0 | 0 |
| stim | dem_setup | warm | 6 | 1 | 1 | 0 | 0 |
| stim | frame_sample | warm | 51 | 1 | 28 | 0 | 0 |
| stim | frame_setup | warm | 0 | 0 | 8 | 0 | 0 |
| stim | measure_sample | warm | 49 | 2 | 29 | 0 | 0 |
| stim | one_shot | warm | 0 | 0 | 8 | 0 | 0 |
| stim | one_shot_again | warm | 7 | 0 | 1 | 0 | 0 |
| xtim | build | warm | 8 | 0 | 0 | 0 | 0 |
| xtim | dem | warm | 8 | 0 | 0 | 0 | 0 |
| xtim | dem_sample | warm | 29 | 7 | 44 | 0 | 0 |
| xtim | dem_setup | warm | 8 | 0 | 0 | 0 | 0 |
| xtim | frame_sample | warm | 52 | 7 | 21 | 0 | 0 |
| xtim | frame_setup | warm | 8 | 0 | 0 | 0 | 0 |
| all | | | 360 | 20 | 148 | 0 | 0 |

## Rows that are not won (168 of 528)

| circuit | step | batch | output | mode | threads | against | sdim, both orders | other, both orders | sdim / other | verdict |
|---|---|---:|---|---|---:|---|---:|---:|---:|---|
| rep-d81 | decode | 1 |  | warm | 1 | pymatching | 17,554.3 ns (median 13,344.0 ns) / 17,531.7 ns (median 13,166.0 ns) | 11,218.1 ns (median 10,775.0 ns) / 10,807.4 ns (median 10,526.0 ns) | 1.56 / 1.62 | loss |
| rep-d81 | dem_sample | 1024 | default | warm | 1 | xtim | 3,012.5 ns / 2,502.4 ns | 548.3 ns / 541.2 ns | 5.49 / 4.62 | loss |
| rep-d81 | dem_sample | 1024 | packed | warm | 1 | xtim | 1,959.8 ns / 1,977.7 ns | 548.3 ns / 541.2 ns | 3.57 / 3.65 | loss |
| rep-d81 | dem_sample | 64 | default | warm | 1 | xtim | 5,323.7 ns / 4,760.2 ns | 5,271.5 ns / 5,017.4 ns | 1.01 / 0.95 | tie |
| rep-d81 | dem_sample | 65536 | default | warm | 1 | xtim | 2,135.2 ns / 2,007.6 ns | 678.3 ns / 708.5 ns | 3.15 / 2.83 | loss |
| rep-d81 | dem_sample | 65536 | packed | warm | 1 | xtim | 701.4 ns / 707.7 ns | 678.3 ns / 708.5 ns | 1.03 / 1.00 | tie |
| rep-d81 | dem_sample | grown | default | warm | 1 | xtim | 1,973.4 ns / 2,063.4 ns | 548.7 ns / 593.5 ns | 3.60 / 3.48 | loss |
| rep-d81 | dem_sample | grown | packed | warm | 1 | xtim | 686.2 ns / 672.8 ns | 548.7 ns / 593.5 ns | 1.25 / 1.13 | loss |
| rep-d81 | frame_sample | 1 | default | warm | 1 | stim | 1,246,240.7 ns (median 1,224,389.5 ns) / 1,141,198.6 ns (median 1,119,727.5 ns) | 252,863.2 ns (median 250,762.5 ns) / 280,252.0 ns (median 268,370.0 ns) | 4.93 / 4.07 | loss |
| rep-d81 | frame_sample | 1 | packed | warm | 1 | stim | 657,036.3 ns (median 645,345.0 ns) / 627,257.9 ns (median 615,532.0 ns) | 252,863.2 ns (median 250,762.5 ns) / 280,252.0 ns (median 268,370.0 ns) | 2.60 / 2.24 | loss |
| rep-d81 | frame_sample | 1024 | default | warm | 1 | xtim | 2,915.7 ns / 2,948.8 ns | 2,462.3 ns / 2,554.7 ns | 1.18 / 1.15 | loss |
| rep-d81 | frame_sample | 1024 | packed | warm | 1 | xtim | 2,285.5 ns / 2,561.7 ns | 2,462.3 ns / 2,554.7 ns | 0.93 / 1.00 | tie |
| rep-d81 | frame_sample | 64 | default | warm | 1 | stim | 20,863.7 ns / 21,400.4 ns | 15,153.2 ns / 16,936.2 ns | 1.38 / 1.26 | loss |
| rep-d81 | frame_setup |  |  | warm | 1 | stim | 8.22 ms / 7.64 ms | 0.521 ms / 0.537 ms | 15.79 / 14.22 | loss |
| rep-d81 | measure_sample | 1 | default | warm | 1 | stim | 626,144.4 ns (median 624,883.0 ns) / 604,285.4 ns (median 591,672.0 ns) | 356,454.6 ns (median 344,853.5 ns) / 369,399.6 ns (median 360,457.5 ns) | 1.76 / 1.64 | loss |
| rep-d81 | measure_sample | 1 | packed | warm | 1 | stim | 629,936.3 ns (median 624,573.0 ns) / 584,489.7 ns (median 576,145.5 ns) | 356,454.6 ns (median 344,853.5 ns) / 369,399.6 ns (median 360,457.5 ns) | 1.77 / 1.58 | loss |
| rep-d81 | one_shot |  |  | warm | 1 | stim | 2.55 ms / 2.38 ms | 0.623 ms / 0.641 ms | 4.09 / 3.71 | loss |
| rep-d9 | decode | 1 |  | warm | 1 | pymatching | 7,097.0 ns (median 7,107.0 ns) / 7,191.3 ns (median 7,218.0 ns) | 1,995.2 ns (median 1,848.0 ns) / 1,989.0 ns (median 1,820.0 ns) | 3.56 / 3.62 | loss |
| rep-d9 | dem_sample | 1024 | default | warm | 1 | xtim | 40.0 ns / 40.7 ns | 9.0 ns / 7.2 ns | 4.43 / 5.67 | loss |
| rep-d9 | dem_sample | 1024 | packed | warm | 1 | xtim | 34.6 ns / 38.6 ns | 9.0 ns / 7.2 ns | 3.83 / 5.38 | loss |
| rep-d9 | dem_sample | 64 | default | warm | 1 | xtim | 146.0 ns / 121.9 ns | 82.3 ns / 63.6 ns | 1.77 / 1.92 | loss |
| rep-d9 | dem_sample | 64 | packed | warm | 1 | xtim | 116.2 ns / 131.3 ns | 82.3 ns / 63.6 ns | 1.41 / 2.07 | loss |
| rep-d9 | dem_sample | 65536 | default | warm | 1 | xtim | 15.5 ns / 15.9 ns | 7.6 ns / 6.1 ns | 2.04 / 2.59 | loss |
| rep-d9 | dem_sample | 65536 | packed | warm | 1 | xtim | 6.9 ns / 7.4 ns | 7.6 ns / 6.1 ns | 0.91 / 1.21 | tie |
| rep-d9 | dem_sample | grown | default | warm | 1 | xtim | 22.4 ns / 22.0 ns | 8.9 ns / 7.0 ns | 2.52 / 3.12 | loss |
| rep-d9 | dem_setup |  |  | warm | 1 | stim | 0.028 ms / 0.0279 ms | 0.0209 ms / 0.0189 ms | 1.34 / 1.48 | loss |
| rep-d9 | frame_sample | 1 | default | warm | 1 | stim | 62,696.1 ns (median 59,303.5 ns) / 56,312.2 ns (median 52,460.5 ns) | 8,462.1 ns (median 8,093.0 ns) / 7,954.4 ns (median 7,646.0 ns) | 7.41 / 7.08 | loss |
| rep-d9 | frame_sample | 1 | default | warm | 1 | xtim | 62,696.1 ns (median 59,303.5 ns) / 56,312.2 ns (median 52,460.5 ns) | 18,957.2 ns (median 17,859.0 ns) / 16,205.3 ns (median 15,760.0 ns) | 3.31 / 3.47 | loss |
| rep-d9 | frame_sample | 1 | packed | warm | 1 | stim | 63,021.9 ns (median 57,514.0 ns) / 53,830.1 ns (median 48,038.0 ns) | 8,462.1 ns (median 8,093.0 ns) / 8,943.1 ns (median 8,210.0 ns) | 7.45 / 6.02 | loss |
| rep-d9 | frame_sample | 1 | packed | warm | 1 | xtim | 63,021.9 ns (median 57,514.0 ns) / 53,830.1 ns (median 48,038.0 ns) | 18,957.2 ns (median 17,859.0 ns) / 16,205.3 ns (median 15,760.0 ns) | 3.32 / 3.32 | loss |
| rep-d9 | frame_sample | 1024 | default | warm | 1 | xtim | 87.7 ns / 85.1 ns | 44.3 ns / 35.6 ns | 1.98 / 2.39 | loss |
| rep-d9 | frame_sample | 1024 | packed | warm | 1 | xtim | 81.6 ns / 68.5 ns | 44.3 ns / 35.6 ns | 1.84 / 1.93 | loss |
| rep-d9 | frame_sample | 64 | default | warm | 1 | stim | 1,082.3 ns / 1,026.8 ns | 265.6 ns / 252.6 ns | 4.07 / 4.06 | loss |
| rep-d9 | frame_sample | 64 | default | warm | 1 | xtim | 1,082.3 ns / 1,026.8 ns | 312.4 ns / 266.1 ns | 3.46 / 3.86 | loss |
| rep-d9 | frame_sample | 64 | packed | warm | 1 | stim | 1,091.9 ns / 860.5 ns | 326.2 ns / 340.3 ns | 3.35 / 2.53 | loss |
| rep-d9 | frame_sample | 64 | packed | warm | 1 | xtim | 1,091.9 ns / 860.5 ns | 312.4 ns / 266.1 ns | 3.49 / 3.23 | loss |
| rep-d9 | frame_setup |  |  | warm | 1 | stim | 0.263 ms / 0.295 ms | 0.0155 ms / 0.0157 ms | 16.94 / 18.84 | loss |
| rep-d9 | measure_sample | 1 | default | warm | 1 | stim | 49,923.0 ns (median 47,216.0 ns) / 50,821.6 ns (median 49,323.0 ns) | 10,106.4 ns (median 9,647.0 ns) / 8,028.4 ns (median 7,566.0 ns) | 4.94 / 6.33 | loss |
| rep-d9 | measure_sample | 1 | packed | warm | 1 | stim | 55,340.9 ns (median 50,446.0 ns) / 46,660.2 ns (median 43,872.0 ns) | 10,106.4 ns (median 9,647.0 ns) / 8,028.4 ns (median 7,566.0 ns) | 5.48 / 5.81 | loss |
| rep-d9 | measure_sample | 64 | default | warm | 1 | stim | 809.9 ns / 847.3 ns | 323.7 ns / 299.1 ns | 2.50 / 2.83 | loss |
| rep-d9 | measure_sample | 64 | packed | warm | 1 | stim | 862.5 ns / 678.5 ns | 386.0 ns / 299.1 ns | 2.23 / 2.27 | loss |
| rep-d9 | one_shot |  |  | warm | 1 | stim | 0.0901 ms / 0.09 ms | 0.0139 ms / 0.0134 ms | 6.47 / 6.73 | loss |
| rep-d9 | one_shot_again |  |  | warm | 1 | stim | 0.0153 ms / 0.0164 ms | 0.0119 ms / 0.0115 ms | 1.28 / 1.43 | loss |
| rot-d11 | decode | 1 |  | warm | 1 | pymatching | 13,998.6 ns (median 8,224.0 ns) / 11,043.0 ns (median 9,098.0 ns) | 12,513.1 ns (median 9,131.0 ns) / 7,495.3 ns (median 7,194.0 ns) | 1.12 / 1.47 | loss (fired detectors per shot differ: 16 and 34), median says tie |
| rot-d11 | dem_sample | 1024 | default | warm | 1 | xtim | 901.2 ns / 850.3 ns | 197.9 ns / 189.0 ns | 4.55 / 4.50 | loss |
| rot-d11 | dem_sample | 1024 | packed | warm | 1 | xtim | 940.1 ns / 679.3 ns | 197.9 ns / 189.0 ns | 4.75 / 3.59 | loss |
| rot-d11 | dem_sample | 65536 | default | warm | 1 | xtim | 557.9 ns / 451.4 ns | 211.5 ns / 215.7 ns | 2.64 / 2.09 | loss |
| rot-d11 | dem_sample | 65536 | packed | warm | 1 | xtim | 260.2 ns / 213.1 ns | 211.5 ns / 215.7 ns | 1.23 / 0.99 | tie |
| rot-d11 | dem_sample | grown | default | warm | 1 | xtim | 562.4 ns / 452.2 ns | 214.3 ns / 199.3 ns | 2.62 / 2.27 | loss |
| rot-d11 | dem_sample | grown | packed | warm | 1 | xtim | 238.8 ns / 218.2 ns | 214.3 ns / 199.3 ns | 1.11 / 1.10 | loss |
| rot-d11 | frame_sample | 1 | default | warm | 1 | stim | 456,920.8 ns (median 427,542.5 ns) / 449,084.9 ns (median 425,506.0 ns) | 82,144.0 ns (median 68,035.0 ns) / 75,564.4 ns (median 67,318.0 ns) | 5.56 / 5.94 | loss |
| rot-d11 | frame_sample | 1 | packed | warm | 1 | stim | 284,074.0 ns (median 260,674.0 ns) / 275,684.0 ns (median 268,103.0 ns) | 82,144.0 ns (median 68,035.0 ns) / 84,520.5 ns (median 67,318.0 ns) | 3.46 / 3.26 | loss |
| rot-d11 | frame_sample | 1024 | default | warm | 1 | xtim | 878.6 ns / 1,026.7 ns | 770.5 ns / 929.8 ns | 1.14 / 1.10 | loss |
| rot-d11 | frame_sample | 1024 | packed | warm | 1 | xtim | 973.3 ns / 968.0 ns | 770.5 ns / 929.8 ns | 1.26 / 1.04 | loss |
| rot-d11 | frame_sample | 64 | default | warm | 1 | stim | 6,669.8 ns / 8,197.8 ns | 3,638.9 ns / 3,645.4 ns | 1.83 / 2.25 | loss |
| rot-d11 | frame_sample | 64 | default | warm | 1 | xtim | 6,669.8 ns / 8,197.8 ns | 7,653.9 ns / 7,918.1 ns | 0.87 / 1.04 | tie |
| rot-d11 | frame_sample | 64 | packed | warm | 1 | stim | 7,801.0 ns / 6,418.8 ns | 4,741.4 ns / 4,621.2 ns | 1.65 / 1.39 | loss |
| rot-d11 | frame_sample | 64 | packed | warm | 1 | xtim | 7,801.0 ns / 6,418.8 ns | 7,653.9 ns / 7,918.1 ns | 1.02 / 0.81 | tie |
| rot-d11 | frame_setup |  |  | warm | 1 | stim | 2.56 ms / 2.06 ms | 0.127 ms / 0.139 ms | 20.11 / 14.88 | loss |
| rot-d11 | measure_sample | 1 | default | warm | 1 | stim | 308,194.1 ns (median 277,984.0 ns) / 293,261.5 ns (median 278,728.0 ns) | 102,150.2 ns (median 91,421.0 ns) / 75,248.3 ns (median 71,855.5 ns) | 3.02 / 3.90 | loss |
| rot-d11 | measure_sample | 1 | packed | warm | 1 | stim | 314,234.1 ns (median 276,706.0 ns) / 286,010.2 ns (median 265,699.0 ns) | 102,150.2 ns (median 91,421.0 ns) / 75,248.3 ns (median 71,855.5 ns) | 3.08 / 3.80 | loss |
| rot-d11 | measure_sample | 64 | default | warm | 1 | stim | 6,234.2 ns / 6,628.3 ns | 4,050.9 ns / 4,106.1 ns | 1.54 / 1.61 | loss |
| rot-d11 | measure_sample | 64 | packed | warm | 1 | stim | 6,800.7 ns / 7,274.9 ns | 4,485.4 ns / 4,106.1 ns | 1.52 / 1.77 | loss |
| rot-d11 | one_shot |  |  | warm | 1 | stim | 0.768 ms / 0.806 ms | 0.361 ms / 0.421 ms | 2.13 / 1.91 | loss |
| rot-d11-biased | decode | 1 |  | warm | 1 | pymatching | 18,353.5 ns (median 17,854.0 ns) / 17,564.4 ns (median 16,453.0 ns) | 6,682.2 ns (median 5,188.0 ns) / 5,379.4 ns (median 5,066.0 ns) | 2.75 / 3.27 | loss |
| rot-d11-biased | dem_sample | 1024 | default | warm | 1 | xtim | 623.7 ns / 832.1 ns | 173.5 ns / 173.1 ns | 3.59 / 4.81 | loss |
| rot-d11-biased | dem_sample | 1024 | packed | warm | 1 | xtim | 639.7 ns / 642.9 ns | 173.5 ns / 173.1 ns | 3.69 / 3.71 | loss |
| rot-d11-biased | dem_sample | 65536 | default | warm | 1 | xtim | 728.1 ns / 905.3 ns | 193.4 ns / 192.8 ns | 3.76 / 4.69 | loss |
| rot-d11-biased | dem_sample | 65536 | packed | warm | 1 | xtim | 623.2 ns / 656.8 ns | 193.4 ns / 192.8 ns | 3.22 / 3.41 | loss |
| rot-d11-biased | dem_sample | grown | default | warm | 1 | xtim | 881.0 ns / 789.9 ns | 194.0 ns / 194.7 ns | 4.54 / 4.06 | loss |
| rot-d11-biased | dem_sample | grown | packed | warm | 1 | xtim | 616.1 ns / 661.7 ns | 194.0 ns / 194.7 ns | 3.18 / 3.40 | loss |
| rot-d11-biased | frame_setup |  |  | warm | 1 | stim | 2.82 ms / 2.84 ms | 1.84 ms / 1.43 ms | 1.53 / 1.98 | loss |
| rot-d11-biased | one_shot |  |  | warm | 1 | stim | 0.666 ms / 0.669 ms | 0.395 ms / 0.333 ms | 1.69 / 2.01 | loss |
| rot-d11-p0.01 | dem_sample | 1024 | default | warm | 1 | stim | 6,290.2 ns / 6,841.4 ns | 6,102.0 ns / 7,514.0 ns | 1.03 / 0.91 | tie |
| rot-d11-p0.01 | dem_sample | 1024 | default | warm | 1 | xtim | 6,290.2 ns / 6,841.4 ns | 1,382.4 ns / 1,358.7 ns | 4.55 / 5.04 | loss |
| rot-d11-p0.01 | dem_sample | 1024 | packed | warm | 1 | stim | 6,986.1 ns / 6,311.2 ns | 6,102.0 ns / 7,562.7 ns | 1.14 / 0.83 | tie |
| rot-d11-p0.01 | dem_sample | 1024 | packed | warm | 1 | xtim | 6,986.1 ns / 6,311.2 ns | 1,382.4 ns / 1,358.7 ns | 5.05 / 4.65 | loss |
| rot-d11-p0.01 | dem_sample | 65536 | default | warm | 1 | xtim | 2,209.9 ns / 2,172.8 ns | 1,368.8 ns / 1,374.8 ns | 1.61 / 1.58 | loss |
| rot-d11-p0.01 | dem_sample | 65536 | packed | warm | 1 | xtim | 2,010.3 ns / 1,853.6 ns | 1,368.8 ns / 1,374.8 ns | 1.47 / 1.35 | loss |
| rot-d11-p0.01 | dem_sample | grown | default | warm | 1 | xtim | 1,996.3 ns / 2,016.4 ns | 1,443.5 ns / 1,401.6 ns | 1.38 / 1.44 | loss |
| rot-d11-p0.01 | dem_sample | grown | packed | warm | 1 | xtim | 1,840.4 ns / 1,807.7 ns | 1,443.5 ns / 1,401.6 ns | 1.27 / 1.29 | loss |
| rot-d11-p0.01 | frame_sample | 1 | default | warm | 1 | stim | 440,560.0 ns (median 430,461.0 ns) / 441,103.2 ns (median 436,353.5 ns) | 66,542.9 ns (median 69,699.0 ns) / 72,357.2 ns (median 70,660.0 ns) | 6.62 / 6.10 | loss |
| rot-d11-p0.01 | frame_sample | 1 | packed | warm | 1 | stim | 277,881.4 ns (median 268,441.5 ns) / 300,902.4 ns (median 287,037.5 ns) | 66,542.9 ns (median 69,699.0 ns) / 72,357.2 ns (median 70,660.0 ns) | 4.18 / 4.16 | loss |
| rot-d11-p0.01 | frame_sample | 64 | default | warm | 1 | stim | 12,895.1 ns / 11,871.7 ns | 6,354.4 ns / 5,519.5 ns | 2.03 / 2.15 | loss |
| rot-d11-p0.01 | frame_sample | 64 | packed | warm | 1 | stim | 12,264.9 ns / 13,132.0 ns | 6,436.5 ns / 5,843.4 ns | 1.91 / 2.25 | loss |
| rot-d11-p0.01 | frame_setup |  |  | warm | 1 | stim | 2.13 ms / 2.4 ms | 0.126 ms / 0.127 ms | 16.90 / 18.98 | loss |
| rot-d11-p0.01 | measure_sample | 1 | default | warm | 1 | stim | 278,059.0 ns (median 272,366.0 ns) / 285,562.1 ns (median 280,119.5 ns) | 78,256.2 ns (median 75,035.0 ns) / 98,138.2 ns (median 94,703.0 ns) | 3.55 / 2.91 | loss |
| rot-d11-p0.01 | measure_sample | 1 | packed | warm | 1 | stim | 293,456.0 ns (median 280,939.5 ns) / 284,033.3 ns (median 275,251.0 ns) | 78,256.2 ns (median 75,035.0 ns) / 98,138.2 ns (median 94,703.0 ns) | 3.75 / 2.89 | loss |
| rot-d11-p0.01 | measure_sample | 1024 | default | warm | 1 | stim | 5,748.7 ns / 7,089.9 ns | 5,189.2 ns / 6,182.3 ns | 1.11 / 1.15 | loss |
| rot-d11-p0.01 | measure_sample | 64 | default | warm | 1 | stim | 14,014.6 ns / 14,145.2 ns | 6,620.1 ns / 6,967.1 ns | 2.12 / 2.03 | loss |
| rot-d11-p0.01 | measure_sample | 64 | packed | warm | 1 | stim | 13,448.5 ns / 13,083.3 ns | 6,620.1 ns / 7,745.9 ns | 2.03 / 1.69 | loss |
| rot-d11-p0.01 | one_shot |  |  | warm | 1 | stim | 0.723 ms / 0.798 ms | 0.388 ms / 0.424 ms | 1.86 / 1.88 | loss |
| rot-d21 | decode | 1 |  | warm | 1 | pymatching | 35,836.1 ns (median 21,179.0 ns) / 35,465.9 ns (median 21,304.0 ns) | 30,574.3 ns (median 28,314.0 ns) / 30,793.9 ns (median 29,003.0 ns) | 1.17 / 1.15 | loss (fired detectors per shot differ: 195 and 148), median says win |
| rot-d21 | dem_sample | 1024 | default | warm | 1 | xtim | 5,762.0 ns / 6,427.8 ns | 2,571.1 ns / 2,187.1 ns | 2.24 / 2.94 | loss |
| rot-d21 | dem_sample | 1024 | packed | warm | 1 | xtim | 4,862.7 ns / 4,740.7 ns | 2,571.1 ns / 2,187.1 ns | 1.89 / 2.17 | loss |
| rot-d21 | dem_sample | 65536 | default | warm | 1 | xtim | 3,778.5 ns / 3,812.0 ns | 2,301.4 ns / 2,349.7 ns | 1.64 / 1.62 | loss |
| rot-d21 | dem_sample | grown | default | warm | 1 | xtim | 4,109.2 ns / 4,163.1 ns | 2,697.5 ns / 2,767.5 ns | 1.52 / 1.50 | loss |
| rot-d21 | frame_sample | 1 | default | warm | 1 | stim | 2,596,111.1 ns (median 2,585,934.0 ns) / 2,752,473.0 ns (median 2,682,767.0 ns) | 483,705.5 ns (median 467,752.5 ns) / 456,249.4 ns (median 449,718.5 ns) | 5.37 / 6.03 | loss |
| rot-d21 | frame_sample | 1 | packed | warm | 1 | stim | 1,326,305.0 ns (median 1,313,354.5 ns) / 1,334,464.2 ns (median 1,313,098.0 ns) | 483,705.5 ns (median 467,752.5 ns) / 456,249.4 ns (median 449,718.5 ns) | 2.74 / 2.92 | loss |
| rot-d21 | frame_sample | 1024 | default | warm | 1 | xtim | 5,868.9 ns / 8,387.0 ns | 9,389.8 ns / 8,142.2 ns | 0.63 / 1.03 | tie |
| rot-d21 | frame_sample | 64 | default | warm | 1 | stim | 40,495.1 ns / 55,564.3 ns | 26,095.2 ns / 22,869.6 ns | 1.55 / 2.43 | loss |
| rot-d21 | frame_sample | 64 | packed | warm | 1 | stim | 29,378.0 ns / 33,992.4 ns | 29,477.9 ns / 29,346.5 ns | 1.00 / 1.16 | tie |
| rot-d21 | frame_sample | 65536 | default | warm | 1 | xtim | 4,797.4 ns / 5,353.6 ns | 5,051.6 ns / 4,767.7 ns | 0.95 / 1.12 | tie |
| rot-d21 | frame_setup |  |  | warm | 1 | stim | 17.6 ms / 26.1 ms | 0.802 ms / 0.837 ms | 21.91 / 31.20 | loss |
| rot-d21 | measure_sample | 1 | default | warm | 1 | stim | 1,339,474.6 ns (median 1,371,814.5 ns) / 1,396,635.9 ns (median 1,391,137.5 ns) | 649,975.6 ns (median 646,021.0 ns) / 631,225.2 ns (median 630,077.0 ns) | 2.06 / 2.21 | loss |
| rot-d21 | measure_sample | 1 | packed | warm | 1 | stim | 1,306,950.5 ns (median 1,271,266.0 ns) / 1,369,697.3 ns (median 1,354,071.5 ns) | 649,975.6 ns (median 646,021.0 ns) / 650,644.3 ns (median 642,272.0 ns) | 2.01 / 2.11 | loss |
| rot-d21 | measure_sample | 1024 | default | warm | 1 | stim | 32,763.5 ns / 35,620.0 ns | 25,430.7 ns / 26,867.4 ns | 1.29 / 1.33 | loss |
| rot-d21 | measure_sample | 64 | default | warm | 1 | stim | 30,891.2 ns / 35,861.6 ns | 26,822.8 ns / 34,044.4 ns | 1.15 / 1.05 | loss |
| rot-d21 | measure_sample | grown | default | warm | 1 | stim | 32,408.4 ns / 32,030.6 ns | 32,909.1 ns / 35,875.9 ns | 0.98 / 0.89 | tie |
| rot-d21 | one_shot |  |  | warm | 1 | stim | 5.3 ms / 6.02 ms | 3.52 ms / 4.95 ms | 1.51 / 1.22 | loss |
| rot-d3 | decode | 1 |  | warm | 1 | pymatching | 9,519.3 ns (median 7,366.0 ns) / 8,667.0 ns (median 8,129.0 ns) | 1,959.9 ns (median 1,791.0 ns) / 1,883.5 ns (median 1,782.0 ns) | 4.86 / 4.60 | loss |
| rot-d3 | decode | 64 |  | warm | 1 | pymatching | 135.9 ns / 129.5 ns | 85.8 ns / 85.2 ns | 1.58 / 1.52 | loss (fired detectors per shot differ: 0.234 and 0.266) |
| rot-d3 | dem_sample | 1024 | default | warm | 1 | xtim | 27.7 ns / 26.7 ns | 7.6 ns / 7.6 ns | 3.63 / 3.52 | loss |
| rot-d3 | dem_sample | 1024 | packed | warm | 1 | xtim | 28.6 ns / 27.1 ns | 7.6 ns / 7.6 ns | 3.75 / 3.58 | loss |
| rot-d3 | dem_sample | 64 | default | warm | 1 | xtim | 123.6 ns / 118.3 ns | 74.6 ns / 72.9 ns | 1.66 / 1.62 | loss |
| rot-d3 | dem_sample | 64 | packed | warm | 1 | xtim | 112.2 ns / 112.2 ns | 74.6 ns / 72.9 ns | 1.50 / 1.54 | loss |
| rot-d3 | dem_sample | 65536 | default | warm | 1 | xtim | 7.7 ns / 7.1 ns | 6.2 ns / 6.2 ns | 1.24 / 1.14 | loss |
| rot-d3 | dem_sample | 65536 | packed | warm | 1 | xtim | 6.0 ns / 6.1 ns | 6.2 ns / 6.2 ns | 0.97 / 0.98 | tie |
| rot-d3 | dem_sample | grown | default | warm | 1 | xtim | 7.6 ns / 6.9 ns | 6.6 ns / 6.4 ns | 1.16 / 1.07 | loss |
| rot-d3 | dem_setup |  |  | warm | 1 | stim | 0.0237 ms / 0.0237 ms | 0.0244 ms / 0.0243 ms | 0.97 / 0.98 | tie |
| rot-d3 | frame_sample | 1 | default | warm | 1 | stim | 83,625.1 ns (median 77,233.5 ns) / 70,519.1 ns (median 63,972.0 ns) | 5,967.6 ns (median 5,195.0 ns) / 5,814.3 ns (median 5,529.0 ns) | 14.01 / 12.13 | loss |
| rot-d3 | frame_sample | 1 | default | warm | 1 | xtim | 83,625.1 ns (median 77,233.5 ns) / 70,519.1 ns (median 63,972.0 ns) | 11,943.2 ns (median 10,929.0 ns) / 11,915.4 ns (median 10,940.0 ns) | 7.00 / 5.92 | loss |
| rot-d3 | frame_sample | 1 | packed | warm | 1 | stim | 86,283.5 ns (median 76,538.0 ns) / 71,993.9 ns (median 64,329.0 ns) | 6,457.1 ns (median 5,550.0 ns) / 5,814.3 ns (median 5,529.0 ns) | 13.36 / 12.38 | loss |
| rot-d3 | frame_sample | 1 | packed | warm | 1 | xtim | 86,283.5 ns (median 76,538.0 ns) / 71,993.9 ns (median 64,329.0 ns) | 11,943.2 ns (median 10,929.0 ns) / 11,915.4 ns (median 10,940.0 ns) | 7.22 / 6.04 | loss |
| rot-d3 | frame_sample | 1024 | default | warm | 1 | stim | 102.5 ns / 78.5 ns | 59.0 ns / 55.0 ns | 1.74 / 1.43 | loss |
| rot-d3 | frame_sample | 1024 | default | warm | 1 | xtim | 102.5 ns / 78.5 ns | 28.0 ns / 28.9 ns | 3.66 / 2.72 | loss |
| rot-d3 | frame_sample | 1024 | packed | warm | 1 | stim | 106.6 ns / 102.1 ns | 84.7 ns / 78.5 ns | 1.26 / 1.30 | loss |
| rot-d3 | frame_sample | 1024 | packed | warm | 1 | xtim | 106.6 ns / 102.1 ns | 28.0 ns / 28.9 ns | 3.81 / 3.53 | loss |
| rot-d3 | frame_sample | 64 | default | warm | 1 | stim | 1,429.7 ns / 1,101.6 ns | 133.7 ns / 141.6 ns | 10.70 / 7.78 | loss |
| rot-d3 | frame_sample | 64 | default | warm | 1 | xtim | 1,429.7 ns / 1,101.6 ns | 197.3 ns / 196.2 ns | 7.24 / 5.61 | loss |
| rot-d3 | frame_sample | 64 | packed | warm | 1 | stim | 1,427.3 ns / 1,514.3 ns | 167.6 ns / 157.0 ns | 8.52 / 9.65 | loss |
| rot-d3 | frame_sample | 64 | packed | warm | 1 | xtim | 1,427.3 ns / 1,514.3 ns | 197.3 ns / 196.2 ns | 7.23 / 7.72 | loss |
| rot-d3 | frame_setup |  |  | warm | 1 | stim | 0.175 ms / 0.208 ms | 0.0175 ms / 0.0106 ms | 9.97 / 19.71 | loss |
| rot-d3 | measure_sample | 1 | default | warm | 1 | stim | 79,825.2 ns (median 73,078.0 ns) / 79,523.7 ns (median 72,198.5 ns) | 7,355.0 ns (median 6,249.0 ns) / 6,462.8 ns (median 6,169.0 ns) | 10.85 / 12.30 | loss |
| rot-d3 | measure_sample | 1 | packed | warm | 1 | stim | 81,136.4 ns (median 75,406.5 ns) / 78,637.4 ns (median 73,251.5 ns) | 7,457.6 ns (median 6,249.0 ns) / 6,714.8 ns (median 6,364.0 ns) | 10.88 / 11.71 | loss |
| rot-d3 | measure_sample | 1024 | default | warm | 1 | stim | 110.7 ns / 90.1 ns | 73.9 ns / 71.4 ns | 1.50 / 1.26 | loss |
| rot-d3 | measure_sample | 1024 | packed | warm | 1 | stim | 128.0 ns / 135.6 ns | 113.5 ns / 104.8 ns | 1.13 / 1.29 | loss |
| rot-d3 | measure_sample | 64 | default | warm | 1 | stim | 1,163.5 ns / 1,085.9 ns | 190.7 ns / 172.1 ns | 6.10 / 6.31 | loss |
| rot-d3 | measure_sample | 64 | packed | warm | 1 | stim | 1,501.3 ns / 1,318.8 ns | 203.8 ns / 198.3 ns | 7.37 / 6.65 | loss |
| rot-d3 | one_shot |  |  | warm | 1 | stim | 0.078 ms / 0.0826 ms | 0.0188 ms / 0.0212 ms | 4.14 / 3.89 | loss |
| rot-d5 | decode | 1 |  | warm | 1 | pymatching | 8,913.6 ns (median 7,212.0 ns) / 7,450.2 ns (median 7,510.0 ns) | 1,976.2 ns (median 1,845.0 ns) / 3,371.8 ns (median 1,845.0 ns) | 4.51 / 2.21 | loss (fired detectors per shot differ: 2 and 0) |
| rot-d5 | dem_sample | 1024 | default | warm | 1 | xtim | 84.5 ns / 84.0 ns | 17.2 ns / 19.2 ns | 4.90 / 4.38 | loss |
| rot-d5 | dem_sample | 1024 | packed | warm | 1 | xtim | 83.0 ns / 78.1 ns | 17.2 ns / 19.2 ns | 4.81 / 4.07 | loss |
| rot-d5 | dem_sample | 64 | default | warm | 1 | xtim | 279.7 ns / 285.7 ns | 210.6 ns / 208.9 ns | 1.33 / 1.37 | loss |
| rot-d5 | dem_sample | 64 | packed | warm | 1 | xtim | 227.3 ns / 184.3 ns | 210.6 ns / 208.9 ns | 1.08 / 0.88 | tie |
| rot-d5 | dem_sample | 65536 | default | warm | 1 | xtim | 31.2 ns / 33.3 ns | 16.0 ns / 18.0 ns | 1.95 / 1.85 | loss |
| rot-d5 | dem_sample | 65536 | packed | warm | 1 | xtim | 16.7 ns / 25.9 ns | 16.0 ns / 18.0 ns | 1.04 / 1.43 | loss |
| rot-d5 | dem_sample | grown | default | warm | 1 | xtim | 46.0 ns / 52.2 ns | 17.3 ns / 19.4 ns | 2.65 / 2.68 | loss |
| rot-d5 | dem_sample | grown | packed | warm | 1 | xtim | 18.8 ns / 18.3 ns | 17.3 ns / 19.4 ns | 1.09 / 0.94 | tie |
| rot-d5 | frame_sample | 1 | default | warm | 1 | stim | 105,671.6 ns (median 101,020.0 ns) / 144,618.1 ns (median 106,400.0 ns) | 11,730.2 ns (median 11,141.0 ns) / 10,741.6 ns (median 9,936.0 ns) | 9.01 / 13.46 | loss |
| rot-d5 | frame_sample | 1 | default | warm | 1 | xtim | 105,671.6 ns (median 101,020.0 ns) / 144,618.1 ns (median 106,400.0 ns) | 46,896.7 ns (median 46,171.0 ns) / 50,557.6 ns (median 46,800.0 ns) | 2.25 / 2.86 | loss |
| rot-d5 | frame_sample | 1 | packed | warm | 1 | stim | 88,525.4 ns (median 76,999.0 ns) / 115,404.7 ns (median 95,353.0 ns) | 11,730.2 ns (median 11,141.0 ns) / 10,741.6 ns (median 9,936.0 ns) | 7.55 / 10.74 | loss |
| rot-d5 | frame_sample | 1 | packed | warm | 1 | xtim | 88,525.4 ns (median 76,999.0 ns) / 115,404.7 ns (median 95,353.0 ns) | 46,896.7 ns (median 46,171.0 ns) / 50,557.6 ns (median 46,800.0 ns) | 1.89 / 2.28 | loss |
| rot-d5 | frame_sample | 1024 | default | warm | 1 | xtim | 159.3 ns / 251.1 ns | 81.9 ns / 87.5 ns | 1.94 / 2.87 | loss |
| rot-d5 | frame_sample | 1024 | packed | warm | 1 | xtim | 115.6 ns / 186.8 ns | 81.9 ns / 87.5 ns | 1.41 / 2.14 | loss |
| rot-d5 | frame_sample | 64 | default | warm | 1 | stim | 1,804.2 ns / 3,033.9 ns | 416.9 ns / 415.7 ns | 4.33 / 7.30 | loss |
| rot-d5 | frame_sample | 64 | default | warm | 1 | xtim | 1,804.2 ns / 3,033.9 ns | 799.7 ns / 828.0 ns | 2.26 / 3.66 | loss |
| rot-d5 | frame_sample | 64 | packed | warm | 1 | stim | 1,362.4 ns / 2,821.2 ns | 481.9 ns / 446.7 ns | 2.83 / 6.32 | loss |
| rot-d5 | frame_sample | 64 | packed | warm | 1 | xtim | 1,362.4 ns / 2,821.2 ns | 799.7 ns / 828.0 ns | 1.70 / 3.41 | loss |
| rot-d5 | frame_sample | 65536 | default | warm | 1 | xtim | 43.7 ns / 41.4 ns | 42.0 ns / 41.1 ns | 1.04 / 1.01 | tie |
| rot-d5 | frame_sample | grown | default | warm | 1 | xtim | 39.2 ns / 47.9 ns | 40.5 ns / 42.1 ns | 0.97 / 1.14 | tie |
| rot-d5 | frame_setup |  |  | warm | 1 | stim | 0.356 ms / 0.323 ms | 0.0207 ms / 0.0186 ms | 17.15 / 17.35 | loss |
| rot-d5 | measure_sample | 1 | default | warm | 1 | stim | 107,620.9 ns (median 90,575.5 ns) / 139,239.3 ns (median 94,517.0 ns) | 14,362.5 ns (median 13,704.0 ns) / 12,632.0 ns (median 11,941.0 ns) | 7.49 / 11.02 | loss |
| rot-d5 | measure_sample | 1 | packed | warm | 1 | stim | 99,658.9 ns (median 84,912.5 ns) / 133,258.3 ns (median 91,102.5 ns) | 14,362.5 ns (median 13,704.0 ns) / 15,395.0 ns (median 14,417.0 ns) | 6.94 / 8.66 | loss |
| rot-d5 | measure_sample | 1024 | default | warm | 1 | stim | 291.5 ns / 420.6 ns | 294.6 ns / 304.7 ns | 0.99 / 1.38 | tie |
| rot-d5 | measure_sample | 64 | default | warm | 1 | stim | 1,873.8 ns / 2,494.1 ns | 454.5 ns / 449.6 ns | 4.12 / 5.55 | loss |
| rot-d5 | measure_sample | 64 | packed | warm | 1 | stim | 1,508.1 ns / 2,046.7 ns | 595.7 ns / 644.6 ns | 2.53 / 3.18 | loss |
| rot-d5 | one_shot |  |  | warm | 1 | stim | 0.118 ms / 0.117 ms | 0.0408 ms / 0.0426 ms | 2.88 / 2.75 | loss |

## sdim cells without a time and without a competitor (47)

- rep-d81 dem_sample grown int64 warm 1: too large 2.1 GB, over 2.0 GB
- rep-d81 dem_sample 65536 int64 warm 1: too large 3.4 GB, over 2.0 GB
- rep-d81 frame_sample grown int64 warm 1: too large 2.1 GB, over 2.0 GB
- rep-d81 frame_sample 65536 int64 warm 1: too large 3.4 GB, over 2.0 GB
- rep-d81 measure_sample grown int64 warm 1: too large 2.1 GB, over 2.0 GB
- rep-d81 measure_sample 65536 int64 warm 1: too large 3.4 GB, over 2.0 GB
- rot-d11 measure_sample grown int64 warm 1: too large 2.1 GB, over 2.0 GB
- rot-d11-biased measure_sample grown int64 warm 1: too large 2.1 GB, over 2.0 GB
- rot-d11-p0.01 measure_sample grown int64 warm 1: too large 2.1 GB, over 2.0 GB
- rot-d11-q3 dem_sample grown packed warm 1: not supported bit-packed rows are for q = 2
- rot-d11-q3 dem_sample 1 packed warm 1: not supported bit-packed rows are for q = 2
- rot-d11-q3 dem_sample 1024 packed warm 1: not supported bit-packed rows are for q = 2
- rot-d11-q3 dem_sample 64 packed warm 1: not supported bit-packed rows are for q = 2
- rot-d11-q3 dem_sample 65536 packed warm 1: not supported bit-packed rows are for q = 2
- rot-d11-q3 frame_sample grown packed warm 1: not supported bit-packed rows are for q = 2
- rot-d11-q3 frame_sample 1 packed warm 1: not supported bit-packed rows are for q = 2
- rot-d11-q3 frame_sample 1024 packed warm 1: not supported bit-packed rows are for q = 2
- rot-d11-q3 frame_sample 64 packed warm 1: not supported bit-packed rows are for q = 2
- rot-d11-q3 frame_sample 65536 packed warm 1: not supported bit-packed rows are for q = 2
- rot-d11-q3 measure_sample grown int64 warm 1: too large 2.1 GB, over 2.0 GB
- rot-d11-q3 measure_sample grown packed warm 1: not supported bit-packed rows are for q = 2
- rot-d11-q3 measure_sample 1 packed warm 1: not supported bit-packed rows are for q = 2
- rot-d11-q3 measure_sample 1024 packed warm 1: not supported bit-packed rows are for q = 2
- rot-d11-q3 measure_sample 64 packed warm 1: not supported bit-packed rows are for q = 2
- rot-d11-q3 measure_sample 65536 packed warm 1: not supported bit-packed rows are for q = 2
- rot-d11-q5 dem_sample grown packed warm 1: not supported bit-packed rows are for q = 2
- rot-d11-q5 dem_sample 1 packed warm 1: not supported bit-packed rows are for q = 2
- rot-d11-q5 dem_sample 1024 packed warm 1: not supported bit-packed rows are for q = 2
- rot-d11-q5 dem_sample 64 packed warm 1: not supported bit-packed rows are for q = 2
- rot-d11-q5 dem_sample 65536 packed warm 1: not supported bit-packed rows are for q = 2
- rot-d11-q5 frame_sample grown packed warm 1: not supported bit-packed rows are for q = 2
- rot-d11-q5 frame_sample 1 packed warm 1: not supported bit-packed rows are for q = 2
- rot-d11-q5 frame_sample 1024 packed warm 1: not supported bit-packed rows are for q = 2
- rot-d11-q5 frame_sample 64 packed warm 1: not supported bit-packed rows are for q = 2
- rot-d11-q5 frame_sample 65536 packed warm 1: not supported bit-packed rows are for q = 2
- rot-d11-q5 measure_sample grown int64 warm 1: too large 2.1 GB, over 2.0 GB
- rot-d11-q5 measure_sample grown packed warm 1: not supported bit-packed rows are for q = 2
- rot-d11-q5 measure_sample 1 packed warm 1: not supported bit-packed rows are for q = 2
- rot-d11-q5 measure_sample 1024 packed warm 1: not supported bit-packed rows are for q = 2
- rot-d11-q5 measure_sample 64 packed warm 1: not supported bit-packed rows are for q = 2
- rot-d11-q5 measure_sample 65536 packed warm 1: not supported bit-packed rows are for q = 2
- rot-d21 dem_sample grown int64 warm 1: too large 2.0 GB, over 2.0 GB
- rot-d21 dem_sample 65536 int64 warm 1: too large 4.8 GB, over 2.0 GB
- rot-d21 frame_sample grown int64 warm 1: too large 2.0 GB, over 2.0 GB
- rot-d21 frame_sample 65536 int64 warm 1: too large 4.8 GB, over 2.0 GB
- rot-d21 measure_sample grown int64 warm 1: too large 2.1 GB, over 2.0 GB
- rot-d21 measure_sample 65536 int64 warm 1: too large 5.1 GB, over 2.0 GB

Peak memory: not measured. It needs a run of mode first on Linux.

Thread scaling: not measured. It needs a run with --threads 1,N.
