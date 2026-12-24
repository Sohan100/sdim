# Win table

- pymatching: pymatching 2.4.0, stim 1.16.0, isa not reported by the package, numpy 2.5.5
- sdim: sdim 2.0.1, commit 7d4cf1a49343, dirty False, backend sdim backend: native, isa avx512 (supported: scalar, sse2, avx2, avx512), isa avx512, numpy 2.5.3
- stim: stim 1.16.0, module stim._stim_sse2, isa sse2, numpy 2.5.5
- xtim: xtim 4.4.0, engine xtim-engine-19, isa not reported by the package, numpy 2.5.5
- run of 2026-12-23T19:58:57Z on Intel(R) Xeon(R) Processor @ 2.10GHz, 4 cores, with sse2 sse4_2 avx avx2 bmi2 avx512f avx512bw avx512vl
- run of 2026-12-24T00:47:24Z on Intel(R) Xeon(R) Processor @ 2.10GHz, 4 cores, with sse2 sse4_2 avx avx2 bmi2 avx512f avx512bw avx512vl
- run of 2026-12-24T03:25:42Z on Intel(R) Xeon(R) Processor @ 2.10GHz, 4 cores, with sse2 sse4_2 avx avx2 bmi2 avx512f avx512bw avx512vl

## Counts

| against | step | mode | win | tie | loss | failed | one order |
|---|---|---|---:|---:|---:|---:|---:|
| pymatching | decode | warm | 46 | 1 | 7 | 0 | 0 |
| pymatching | decoder_setup | warm | 10 | 0 | 0 | 0 | 0 |
| stim | build | warm | 12 | 0 | 0 | 0 | 0 |
| stim | dem | warm | 10 | 0 | 0 | 0 | 0 |
| stim | dem_sample | warm | 112 | 0 | 0 | 2 | 0 |
| stim | dem_setup | warm | 9 | 0 | 1 | 0 | 0 |
| stim | frame_sample | warm | 92 | 3 | 41 | 2 | 0 |
| stim | frame_setup | warm | 0 | 0 | 12 | 0 | 0 |
| stim | loop_dem | warm | 0 | 0 | 2 | 0 | 0 |
| stim | measure_sample | warm | 96 | 4 | 36 | 2 | 0 |
| stim | one_shot | warm | 11 | 0 | 1 | 0 | 0 |
| stim | one_shot_again | warm | 12 | 0 | 0 | 0 | 0 |
| stim | read | warm | 0 | 0 | 2 | 0 | 0 |
| xtim | build | warm | 12 | 0 | 0 | 0 | 0 |
| xtim | dem | warm | 10 | 0 | 0 | 0 | 0 |
| xtim | dem_sample | warm | 61 | 11 | 41 | 3 | 0 |
| xtim | dem_setup | warm | 10 | 0 | 0 | 0 | 0 |
| xtim | frame_sample | warm | 97 | 8 | 32 | 3 | 0 |
| xtim | frame_setup | warm | 12 | 0 | 0 | 0 | 0 |
| xtim | loop_dem | warm | 2 | 0 | 0 | 0 | 0 |
| xtim | read | warm | 2 | 0 | 0 | 0 | 0 |
| all | | | 616 | 27 | 175 | 12 | 0 |

## Rows that are not won (214 of 830)

| circuit | step | batch | output | mode | threads | against | sdim, both orders | other, both orders | sdim / other | verdict |
|---|---|---:|---|---|---:|---|---:|---:|---:|---|
| fresh-rot-d11 | frame_sample | 1 | default | warm | 1 | stim | 532,986.5 ns (median 496,897.5 ns) / 486,373.7 ns (median 478,292.5 ns) | 81,330.9 ns (median 78,047.5 ns) / 81,570.9 ns (median 78,538.0 ns) | 6.55 / 5.96 | loss |
| fresh-rot-d11 | frame_sample | 1 | packed | warm | 1 | stim | 289,795.1 ns (median 281,599.5 ns) / 299,379.6 ns (median 286,634.5 ns) | 81,557.4 ns (median 78,047.5 ns) / 84,130.1 ns (median 78,538.0 ns) | 3.55 / 3.56 | loss |
| fresh-rot-d11 | frame_sample | 1024 | default | warm | 1 | xtim | 1,188.6 ns / 1,141.7 ns | 1,179.3 ns / 1,205.5 ns | 1.01 / 0.95 | tie |
| fresh-rot-d11 | frame_sample | 1024 | packed | warm | 1 | xtim | 1,165.4 ns / 1,113.3 ns | 1,179.3 ns / 1,205.5 ns | 0.99 / 0.92 | tie |
| fresh-rot-d11 | frame_sample | 1048576 | default | warm | 1 | xtim | 664.6 ns / 644.4 ns | 566.3 ns / 579.4 ns | 1.17 / 1.11 | loss |
| fresh-rot-d11 | frame_sample | 64 | default | warm | 1 | stim | 8,770.8 ns / 8,746.5 ns | 4,535.0 ns / 4,482.7 ns | 1.93 / 1.95 | loss |
| fresh-rot-d11 | frame_sample | 64 | packed | warm | 1 | stim | 7,030.9 ns / 7,207.8 ns | 4,655.6 ns / 4,868.3 ns | 1.51 / 1.48 | loss |
| fresh-rot-d11 | frame_setup |  |  | warm | 1 | stim | 3 ms / 2.87 ms | 0.199 ms / 0.215 ms | 15.05 / 13.31 | loss |
| fresh-rot-d11 | measure_sample | 1 | default | warm | 1 | stim | 297,585.1 ns (median 287,478.5 ns) / 289,991.2 ns (median 285,771.5 ns) | 126,938.8 ns (median 122,407.0 ns) / 127,152.5 ns (median 125,567.0 ns) | 2.34 / 2.28 | loss |
| fresh-rot-d11 | measure_sample | 1 | packed | warm | 1 | stim | 360,215.3 ns (median 301,877.5 ns) / 306,320.2 ns (median 285,235.5 ns) | 126,938.8 ns (median 123,692.0 ns) / 127,152.5 ns (median 125,567.0 ns) | 2.84 / 2.41 | loss |
| fresh-rot-d11 | measure_sample | 64 | default | warm | 1 | stim | 6,955.6 ns / 6,605.8 ns | 5,266.7 ns / 5,597.0 ns | 1.32 / 1.18 | loss |
| fresh-rot-d11 | measure_sample | 64 | packed | warm | 1 | stim | 7,205.0 ns / 7,189.4 ns | 5,921.5 ns / 5,597.0 ns | 1.22 / 1.28 | loss |
| fresh-rot-d5 | frame_sample | 1 | default | warm | 1 | stim | 114,261.7 ns (median 108,462.0 ns) / 116,292.3 ns (median 110,715.0 ns) | 12,494.4 ns (median 11,455.5 ns) / 12,447.7 ns (median 11,722.0 ns) | 9.15 / 9.34 | loss |
| fresh-rot-d5 | frame_sample | 1 | default | warm | 1 | xtim | 114,261.7 ns (median 108,462.0 ns) / 116,292.3 ns (median 110,715.0 ns) | 70,870.6 ns (median 69,913.0 ns) / 70,131.4 ns (median 68,762.0 ns) | 1.61 / 1.66 | loss |
| fresh-rot-d5 | frame_sample | 1 | packed | warm | 1 | stim | 110,455.3 ns (median 104,568.0 ns) / 115,962.3 ns (median 107,246.0 ns) | 12,542.1 ns (median 11,455.5 ns) / 12,853.6 ns (median 11,722.0 ns) | 8.81 / 9.02 | loss |
| fresh-rot-d5 | frame_sample | 1 | packed | warm | 1 | xtim | 110,455.3 ns (median 104,568.0 ns) / 115,962.3 ns (median 107,246.0 ns) | 70,870.6 ns (median 69,913.0 ns) / 70,131.4 ns (median 68,762.0 ns) | 1.56 / 1.65 | loss |
| fresh-rot-d5 | frame_sample | 1024 | default | warm | 1 | xtim | 185.5 ns / 177.0 ns | 124.2 ns / 107.5 ns | 1.49 / 1.65 | loss |
| fresh-rot-d5 | frame_sample | 1024 | packed | warm | 1 | xtim | 176.0 ns / 178.5 ns | 124.2 ns / 107.5 ns | 1.42 / 1.66 | loss |
| fresh-rot-d5 | frame_sample | 64 | default | warm | 1 | stim | 1,851.5 ns / 1,913.8 ns | 490.0 ns / 495.4 ns | 3.78 / 3.86 | loss |
| fresh-rot-d5 | frame_sample | 64 | default | warm | 1 | xtim | 1,851.5 ns / 1,913.8 ns | 1,145.2 ns / 1,119.3 ns | 1.62 / 1.71 | loss |
| fresh-rot-d5 | frame_sample | 64 | packed | warm | 1 | stim | 1,800.3 ns / 1,922.5 ns | 548.4 ns / 549.8 ns | 3.28 / 3.50 | loss |
| fresh-rot-d5 | frame_sample | 64 | packed | warm | 1 | xtim | 1,800.3 ns / 1,922.5 ns | 1,145.2 ns / 1,119.3 ns | 1.57 / 1.72 | loss |
| fresh-rot-d5 | frame_sample | 65536 | default | warm | 1 | xtim | 46.4 ns / 47.2 ns | 48.5 ns / 47.6 ns | 0.96 / 0.99 | tie |
| fresh-rot-d5 | frame_setup |  |  | warm | 1 | stim | 0.444 ms / 0.456 ms | 0.022 ms / 0.0265 ms | 20.16 / 17.20 | loss |
| fresh-rot-d5 | measure_sample | 1 | default | warm | 1 | stim | 103,668.4 ns (median 99,816.5 ns) / 102,586.0 ns (median 98,712.5 ns) | 15,759.5 ns (median 15,180.0 ns) / 16,138.8 ns (median 15,393.0 ns) | 6.58 / 6.36 | loss |
| fresh-rot-d5 | measure_sample | 1 | packed | warm | 1 | stim | 109,736.6 ns (median 100,201.5 ns) / 110,851.3 ns (median 100,249.0 ns) | 15,889.4 ns (median 15,180.0 ns) / 18,033.5 ns (median 15,510.0 ns) | 6.91 / 6.15 | loss |
| fresh-rot-d5 | measure_sample | 64 | default | warm | 1 | stim | 1,824.6 ns / 1,844.8 ns | 612.4 ns / 605.7 ns | 2.98 / 3.05 | loss |
| fresh-rot-d5 | measure_sample | 64 | packed | warm | 1 | stim | 1,786.4 ns / 1,817.4 ns | 684.7 ns / 715.2 ns | 2.61 / 2.54 | loss |
| rep-d81 | decode | 1 |  | warm | 1 | pymatching | 20,191.1 ns (median 15,743.0 ns) / 22,409.0 ns (median 16,971.0 ns) | 15,974.3 ns (median 14,903.0 ns) / 16,638.3 ns (median 15,076.5 ns) | 1.26 / 1.35 | loss |
| rep-d81 | dem_sample | 1024 | default | warm | 1 | xtim | 1,638.7 ns / 1,755.9 ns | 515.9 ns / 512.3 ns | 3.18 / 3.43 | loss |
| rep-d81 | dem_sample | 1024 | packed | warm | 1 | xtim | 1,202.4 ns / 1,178.5 ns | 515.9 ns / 512.3 ns | 2.33 / 2.30 | loss |
| rep-d81 | dem_sample | 1048576 | default | warm | 1 | stim | - / - | 49,121.4 ns / 48,924.9 ns |  | failed (too large: 6.9 GB, over 2.0 GB, packed output runs here) |
| rep-d81 | dem_sample | 1048576 | default | warm | 1 | xtim | - / - | 698.9 ns / 691.1 ns |  | failed (too large: 6.9 GB, over 2.0 GB, packed output runs here) |
| rep-d81 | dem_sample | 65536 | default | warm | 1 | xtim | 1,693.0 ns / 1,899.9 ns | 656.5 ns / 658.2 ns | 2.58 / 2.89 | loss |
| rep-d81 | dem_sample | 65536 | packed | warm | 1 | xtim | 598.8 ns / 729.2 ns | 656.5 ns / 658.2 ns | 0.91 / 1.11 | tie |
| rep-d81 | dem_sample | grown | default | warm | 1 | xtim | 1,790.8 ns / 1,877.7 ns | 579.4 ns / 584.1 ns | 3.09 / 3.21 | loss |
| rep-d81 | dem_sample | grown | packed | warm | 1 | xtim | 501.1 ns / 684.9 ns | 579.4 ns / 584.1 ns | 0.86 / 1.17 | tie |
| rep-d81 | frame_sample | 1 | default | warm | 1 | stim | 993,968.5 ns (median 975,600.0 ns) / 1,041,484.9 ns (median 989,582.0 ns) | 282,713.7 ns (median 281,019.0 ns) / 295,780.2 ns (median 285,410.0 ns) | 3.52 / 3.52 | loss |
| rep-d81 | frame_sample | 1 | packed | warm | 1 | stim | 547,710.8 ns (median 541,268.5 ns) / 556,762.6 ns (median 545,547.5 ns) | 282,713.7 ns (median 281,019.0 ns) / 295,780.2 ns (median 285,410.0 ns) | 1.94 / 1.88 | loss |
| rep-d81 | frame_sample | 1024 | default | warm | 1 | xtim | 2,595.6 ns / 2,623.2 ns | 2,514.4 ns / 2,278.5 ns | 1.03 / 1.15 | loss |
| rep-d81 | frame_sample | 1024 | packed | warm | 1 | xtim | 2,208.4 ns / 2,332.7 ns | 2,514.4 ns / 2,278.5 ns | 0.88 / 1.02 | tie |
| rep-d81 | frame_sample | 1048576 | default | warm | 1 | stim | - / - | 51,936.1 ns / 52,301.7 ns |  | failed (too large: 6.9 GB, over 2.0 GB, packed output runs here) |
| rep-d81 | frame_sample | 1048576 | default | warm | 1 | xtim | - / - | 1,149.6 ns / 1,156.1 ns |  | failed (too large: 6.9 GB, over 2.0 GB, packed output runs here) |
| rep-d81 | frame_sample | 64 | default | warm | 1 | stim | 17,422.0 ns / 21,658.2 ns | 18,071.4 ns / 18,663.5 ns | 0.96 / 1.16 | tie |
| rep-d81 | frame_sample | 65536 | default | warm | 1 | xtim | 1,120.7 ns / 1,148.6 ns | 1,308.7 ns / 1,152.1 ns | 0.86 / 1.00 | tie |
| rep-d81 | frame_sample | grown | default | warm | 1 | xtim | 1,161.2 ns / 1,164.1 ns | 1,104.4 ns / 1,043.7 ns | 1.05 / 1.12 | loss |
| rep-d81 | frame_setup |  |  | warm | 1 | stim | 7.52 ms / 7.29 ms | 0.596 ms / 0.642 ms | 12.62 / 11.36 | loss |
| rep-d81 | measure_sample | 1 | default | warm | 1 | stim | 504,865.3 ns (median 497,288.0 ns) / 573,820.2 ns (median 521,209.5 ns) | 442,503.7 ns (median 437,374.0 ns) / 457,012.2 ns (median 448,233.0 ns) | 1.14 / 1.26 | loss |
| rep-d81 | measure_sample | 1 | packed | warm | 1 | stim | 510,885.1 ns (median 500,153.5 ns) / 536,787.3 ns (median 513,951.5 ns) | 442,503.7 ns (median 437,374.0 ns) / 457,012.2 ns (median 448,233.0 ns) | 1.15 / 1.17 | loss |
| rep-d81 | measure_sample | 1048576 | default | warm | 1 | stim | - / - | 52,654.5 ns / 49,478.1 ns |  | failed (too large: 6.9 GB, over 2.0 GB, packed output runs here) |
| rep-d9 | decode | 1 |  | warm | 1 | pymatching | 9,153.6 ns (median 7,984.0 ns) / 8,946.3 ns (median 8,175.5 ns) | 2,301.6 ns (median 2,138.0 ns) / 2,350.7 ns (median 2,179.0 ns) | 3.98 / 3.81 | loss |
| rep-d9 | decode | 64 |  | warm | 1 | pymatching | 157.7 ns / 138.8 ns | 160.8 ns / 163.3 ns | 0.98 / 0.85 | tie |
| rep-d9 | dem_sample | 1024 | default | warm | 1 | xtim | 26.7 ns / 29.1 ns | 10.3 ns / 10.2 ns | 2.58 / 2.86 | loss |
| rep-d9 | dem_sample | 1024 | packed | warm | 1 | xtim | 24.3 ns / 23.6 ns | 10.3 ns / 10.2 ns | 2.35 / 2.32 | loss |
| rep-d9 | dem_sample | 1048576 | default | warm | 1 | xtim | 15.9 ns / 17.7 ns | 8.5 ns / 8.5 ns | 1.88 / 2.07 | loss |
| rep-d9 | dem_sample | 65536 | default | warm | 1 | xtim | 12.4 ns / 11.8 ns | 8.7 ns / 8.6 ns | 1.42 / 1.37 | loss |
| rep-d9 | dem_sample | grown | default | warm | 1 | xtim | 17.1 ns / 18.4 ns | 8.7 ns / 8.6 ns | 1.96 / 2.13 | loss |
| rep-d9 | dem_setup |  |  | warm | 1 | stim | 0.032 ms / 0.0309 ms | 0.0254 ms / 0.028 ms | 1.26 / 1.11 | loss |
| rep-d9 | frame_sample | 1 | default | warm | 1 | stim | 62,824.0 ns (median 59,467.0 ns) / 60,346.4 ns (median 57,995.5 ns) | 8,833.8 ns (median 8,554.0 ns) / 8,909.7 ns (median 8,565.0 ns) | 7.11 / 6.77 | loss |
| rep-d9 | frame_sample | 1 | default | warm | 1 | xtim | 62,824.0 ns (median 59,467.0 ns) / 60,346.4 ns (median 57,995.5 ns) | 20,923.1 ns (median 19,536.0 ns) / 20,179.8 ns (median 19,319.0 ns) | 3.00 / 2.99 | loss |
| rep-d9 | frame_sample | 1 | packed | warm | 1 | stim | 67,626.3 ns (median 61,313.0 ns) / 66,165.9 ns (median 62,092.0 ns) | 8,833.8 ns (median 8,554.0 ns) / 8,909.7 ns (median 8,565.0 ns) | 7.66 / 7.43 | loss |
| rep-d9 | frame_sample | 1 | packed | warm | 1 | xtim | 67,626.3 ns (median 61,313.0 ns) / 66,165.9 ns (median 62,092.0 ns) | 20,923.1 ns (median 19,536.0 ns) / 20,179.8 ns (median 19,319.0 ns) | 3.23 / 3.28 | loss |
| rep-d9 | frame_sample | 1024 | default | warm | 1 | xtim | 85.6 ns / 79.0 ns | 44.1 ns / 44.6 ns | 1.94 / 1.77 | loss |
| rep-d9 | frame_sample | 1024 | packed | warm | 1 | xtim | 80.5 ns / 80.8 ns | 44.1 ns / 44.6 ns | 1.83 / 1.81 | loss |
| rep-d9 | frame_sample | 64 | default | warm | 1 | stim | 1,008.7 ns / 980.2 ns | 340.2 ns / 318.3 ns | 2.97 / 3.08 | loss |
| rep-d9 | frame_sample | 64 | default | warm | 1 | xtim | 1,008.7 ns / 980.2 ns | 340.1 ns / 342.3 ns | 2.97 / 2.86 | loss |
| rep-d9 | frame_sample | 64 | packed | warm | 1 | stim | 992.5 ns / 1,001.8 ns | 360.1 ns / 355.3 ns | 2.76 / 2.82 | loss |
| rep-d9 | frame_sample | 64 | packed | warm | 1 | xtim | 992.5 ns / 1,001.8 ns | 340.1 ns / 342.3 ns | 2.92 / 2.93 | loss |
| rep-d9 | frame_setup |  |  | warm | 1 | stim | 0.285 ms / 0.27 ms | 0.0194 ms / 0.0167 ms | 14.68 / 16.19 | loss |
| rep-d9 | measure_sample | 1 | default | warm | 1 | stim | 55,193.2 ns (median 52,204.0 ns) / 57,485.8 ns (median 52,543.5 ns) | 11,064.1 ns (median 10,348.0 ns) / 10,674.8 ns (median 10,202.0 ns) | 4.99 / 5.39 | loss |
| rep-d9 | measure_sample | 1 | packed | warm | 1 | stim | 56,942.1 ns (median 53,012.0 ns) / 54,772.4 ns (median 52,303.0 ns) | 11,064.1 ns (median 10,348.0 ns) / 10,674.8 ns (median 10,202.0 ns) | 5.15 / 5.13 | loss |
| rep-d9 | measure_sample | 64 | default | warm | 1 | stim | 908.2 ns / 911.2 ns | 368.1 ns / 367.5 ns | 2.47 / 2.48 | loss |
| rep-d9 | measure_sample | 64 | packed | warm | 1 | stim | 905.8 ns / 922.4 ns | 411.0 ns / 412.4 ns | 2.20 / 2.24 | loss |
| rep-d9 | one_shot |  |  | warm | 1 | stim | 0.0213 ms / 0.0203 ms | 0.0167 ms / 0.0158 ms | 1.27 / 1.28 | loss |
| rot-d11 | decode | 1 |  | warm | 1 | pymatching | 15,230.1 ns (median 11,374.5 ns) / 16,529.6 ns (median 11,179.0 ns) | 9,617.7 ns (median 8,409.0 ns) / 9,424.3 ns (median 8,382.0 ns) | 1.58 / 1.75 | loss |
| rot-d11 | dem_sample | 1024 | default | warm | 1 | xtim | 620.3 ns / 526.0 ns | 182.7 ns / 173.0 ns | 3.40 / 3.04 | loss |
| rot-d11 | dem_sample | 1024 | packed | warm | 1 | xtim | 409.7 ns / 391.8 ns | 182.7 ns / 173.0 ns | 2.24 / 2.26 | loss |
| rot-d11 | dem_sample | 1048576 | default | warm | 1 | xtim | 494.2 ns / 451.2 ns | 231.9 ns / 222.8 ns | 2.13 / 2.03 | loss |
| rot-d11 | dem_sample | 65536 | default | warm | 1 | xtim | 452.3 ns / 431.5 ns | 205.8 ns / 197.0 ns | 2.20 / 2.19 | loss |
| rot-d11 | dem_sample | grown | default | warm | 1 | xtim | 452.2 ns / 456.1 ns | 200.9 ns / 197.0 ns | 2.25 / 2.32 | loss |
| rot-d11 | dem_sample | grown | packed | warm | 1 | xtim | 196.1 ns / 201.2 ns | 200.9 ns / 197.0 ns | 0.98 / 1.02 | tie |
| rot-d11 | frame_sample | 1 | default | warm | 1 | stim | 434,833.9 ns (median 392,532.0 ns) / 410,948.5 ns (median 376,555.0 ns) | 77,197.5 ns (median 72,765.0 ns) / 77,834.6 ns (median 73,549.5 ns) | 5.63 / 5.28 | loss |
| rot-d11 | frame_sample | 1 | packed | warm | 1 | stim | 267,365.0 ns (median 251,605.0 ns) / 296,264.9 ns (median 263,547.5 ns) | 77,656.8 ns (median 72,765.0 ns) / 77,834.6 ns (median 73,549.5 ns) | 3.44 / 3.81 | loss |
| rot-d11 | frame_sample | 1024 | default | warm | 1 | xtim | 954.9 ns / 954.8 ns | 880.6 ns / 892.1 ns | 1.08 / 1.07 | loss |
| rot-d11 | frame_sample | 1024 | packed | warm | 1 | xtim | 913.5 ns / 987.8 ns | 880.6 ns / 892.1 ns | 1.04 / 1.11 | loss |
| rot-d11 | frame_sample | 1048576 | default | warm | 1 | xtim | 611.6 ns / 574.8 ns | 477.4 ns / 461.0 ns | 1.28 / 1.25 | loss |
| rot-d11 | frame_sample | 64 | default | warm | 1 | stim | 8,248.7 ns / 6,568.7 ns | 4,236.0 ns / 4,398.7 ns | 1.95 / 1.49 | loss |
| rot-d11 | frame_sample | 64 | packed | warm | 1 | stim | 6,985.4 ns / 6,747.6 ns | 4,632.6 ns / 4,496.8 ns | 1.51 / 1.50 | loss |
| rot-d11 | frame_setup |  |  | warm | 1 | stim | 2.39 ms / 2.81 ms | 0.162 ms / 0.155 ms | 14.77 / 18.14 | loss |
| rot-d11 | measure_sample | 1 | default | warm | 1 | stim | 265,363.7 ns (median 248,812.5 ns) / 259,708.8 ns (median 247,701.5 ns) | 136,670.2 ns (median 132,439.0 ns) / 128,272.7 ns (median 126,367.5 ns) | 1.94 / 2.02 | loss |
| rot-d11 | measure_sample | 1 | packed | warm | 1 | stim | 278,634.9 ns (median 251,993.0 ns) / 272,350.7 ns (median 245,393.0 ns) | 136,670.2 ns (median 132,439.0 ns) / 128,272.7 ns (median 126,367.5 ns) | 2.04 / 2.12 | loss |
| rot-d11 | measure_sample | 64 | default | warm | 1 | stim | 5,923.9 ns / 5,976.3 ns | 5,753.3 ns / 5,157.8 ns | 1.03 / 1.16 | tie |
| rot-d11 | measure_sample | 64 | packed | warm | 1 | stim | 6,662.3 ns / 6,208.5 ns | 6,166.7 ns / 5,864.7 ns | 1.08 / 1.06 | loss |
| rot-d11-biased | decode | 1 |  | warm | 1 | pymatching | 24,200.0 ns (median 21,914.0 ns) / 25,730.9 ns (median 20,470.5 ns) | 10,395.2 ns (median 9,546.0 ns) / 10,517.3 ns (median 9,575.0 ns) | 2.33 / 2.45 | loss |
| rot-d11-biased | dem_sample | 1024 | default | warm | 1 | xtim | 691.7 ns / 672.5 ns | 230.6 ns / 231.0 ns | 3.00 / 2.91 | loss |
| rot-d11-biased | dem_sample | 1024 | packed | warm | 1 | xtim | 616.1 ns / 603.8 ns | 230.6 ns / 231.0 ns | 2.67 / 2.61 | loss |
| rot-d11-biased | dem_sample | 1048576 | default | warm | 1 | xtim | 787.8 ns / 781.9 ns | 259.9 ns / 259.5 ns | 3.03 / 3.01 | loss |
| rot-d11-biased | dem_sample | 1048576 | packed | warm | 1 | xtim | 586.4 ns / 575.4 ns | 259.9 ns / 259.5 ns | 2.26 / 2.22 | loss |
| rot-d11-biased | dem_sample | 65536 | default | warm | 1 | xtim | 776.1 ns / 780.2 ns | 245.7 ns / 247.0 ns | 3.16 / 3.16 | loss |
| rot-d11-biased | dem_sample | 65536 | packed | warm | 1 | xtim | 575.2 ns / 583.5 ns | 245.7 ns / 247.0 ns | 2.34 / 2.36 | loss |
| rot-d11-biased | dem_sample | grown | default | warm | 1 | xtim | 775.0 ns / 781.9 ns | 240.9 ns / 254.0 ns | 3.22 / 3.08 | loss |
| rot-d11-biased | dem_sample | grown | packed | warm | 1 | xtim | 581.7 ns / 556.0 ns | 240.9 ns / 254.0 ns | 2.41 / 2.19 | loss |
| rot-d11-biased | frame_sample | 1048576 | default | warm | 1 | xtim | 622.0 ns / 607.2 ns | 510.5 ns / 516.5 ns | 1.22 / 1.18 | loss |
| rot-d11-biased | frame_setup |  |  | warm | 1 | stim | 2.81 ms / 2.58 ms | 1.87 ms / 1.84 ms | 1.50 / 1.40 | loss |
| rot-d11-p0.01 | dem_sample | 1024 | default | warm | 1 | xtim | 3,583.8 ns / 3,539.7 ns | 1,766.8 ns / 1,572.8 ns | 2.03 / 2.25 | loss |
| rot-d11-p0.01 | dem_sample | 1024 | packed | warm | 1 | xtim | 3,422.9 ns / 3,482.8 ns | 1,766.8 ns / 1,572.8 ns | 1.94 / 2.21 | loss |
| rot-d11-p0.01 | dem_sample | 1048576 | default | warm | 1 | xtim | 1,851.4 ns / 1,871.1 ns | 1,964.1 ns / 1,573.2 ns | 0.94 / 1.19 | tie |
| rot-d11-p0.01 | dem_sample | 1048576 | packed | warm | 1 | xtim | 1,626.5 ns / 1,616.0 ns | 1,964.1 ns / 1,573.2 ns | 0.83 / 1.03 | tie |
| rot-d11-p0.01 | dem_sample | 65536 | default | warm | 1 | xtim | 1,904.2 ns / 1,822.6 ns | 1,851.2 ns / 1,572.4 ns | 1.03 / 1.16 | tie |
| rot-d11-p0.01 | dem_sample | 65536 | packed | warm | 1 | xtim | 1,669.7 ns / 1,672.5 ns | 1,851.2 ns / 1,572.4 ns | 0.90 / 1.06 | tie |
| rot-d11-p0.01 | dem_sample | grown | default | warm | 1 | xtim | 1,866.9 ns / 1,859.7 ns | 1,831.1 ns / 1,584.5 ns | 1.02 / 1.17 | tie |
| rot-d11-p0.01 | dem_sample | grown | packed | warm | 1 | xtim | 1,658.9 ns / 1,611.2 ns | 1,831.1 ns / 1,584.5 ns | 0.91 / 1.02 | tie |
| rot-d11-p0.01 | frame_sample | 1 | default | warm | 1 | stim | 372,008.2 ns (median 366,918.0 ns) / 428,029.6 ns (median 392,241.0 ns) | 77,360.7 ns (median 76,306.0 ns) / 81,459.5 ns (median 76,334.0 ns) | 4.81 / 5.25 | loss |
| rot-d11-p0.01 | frame_sample | 1 | packed | warm | 1 | stim | 257,236.1 ns (median 251,231.5 ns) / 274,614.5 ns (median 263,941.5 ns) | 77,360.7 ns (median 76,306.0 ns) / 83,663.6 ns (median 76,334.0 ns) | 3.33 / 3.28 | loss |
| rot-d11-p0.01 | frame_sample | 64 | default | warm | 1 | stim | 12,486.4 ns / 13,509.8 ns | 7,095.2 ns / 6,985.7 ns | 1.76 / 1.93 | loss |
| rot-d11-p0.01 | frame_sample | 64 | packed | warm | 1 | stim | 12,808.2 ns / 14,467.1 ns | 7,296.0 ns / 7,575.6 ns | 1.76 / 1.91 | loss |
| rot-d11-p0.01 | frame_setup |  |  | warm | 1 | stim | 2.28 ms / 2.3 ms | 0.153 ms / 0.175 ms | 14.87 / 13.16 | loss |
| rot-d11-p0.01 | measure_sample | 1 | default | warm | 1 | stim | 261,634.5 ns (median 253,946.5 ns) / 257,461.5 ns (median 252,508.0 ns) | 137,337.1 ns (median 135,552.5 ns) / 131,317.8 ns (median 129,275.5 ns) | 1.91 / 1.96 | loss |
| rot-d11-p0.01 | measure_sample | 1 | packed | warm | 1 | stim | 264,833.6 ns (median 247,966.5 ns) / 284,271.4 ns (median 260,367.0 ns) | 137,621.3 ns (median 135,552.5 ns) / 131,317.8 ns (median 129,275.5 ns) | 1.92 / 2.16 | loss |
| rot-d11-p0.01 | measure_sample | 64 | default | warm | 1 | stim | 13,088.7 ns / 12,989.8 ns | 8,127.4 ns / 8,287.3 ns | 1.61 / 1.57 | loss |
| rot-d11-p0.01 | measure_sample | 64 | packed | warm | 1 | stim | 12,587.4 ns / 13,772.3 ns | 8,504.6 ns / 8,354.9 ns | 1.48 / 1.65 | loss |
| rot-d21 | dem_sample | 1024 | default | warm | 1 | xtim | 3,848.4 ns / 4,147.5 ns | 1,814.4 ns / 1,702.3 ns | 2.12 / 2.44 | loss |
| rot-d21 | dem_sample | 1024 | packed | warm | 1 | xtim | 2,756.5 ns / 2,911.8 ns | 1,814.4 ns / 1,702.3 ns | 1.52 / 1.71 | loss |
| rot-d21 | dem_sample | 1048576 | default | warm | 1 | xtim | - / - | 2,139.4 ns / 1,997.1 ns |  | failed (too large: 9.7 GB, over 2.0 GB, packed output runs here) |
| rot-d21 | dem_sample | 65536 | default | warm | 1 | xtim | 3,454.9 ns / 3,788.2 ns | 2,020.5 ns / 1,956.6 ns | 1.71 / 1.94 | loss |
| rot-d21 | dem_sample | grown | default | warm | 1 | xtim | 3,754.0 ns / 3,999.2 ns | 1,922.7 ns / 1,873.9 ns | 1.95 / 2.13 | loss |
| rot-d21 | frame_sample | 1 | default | warm | 1 | stim | 2,261,229.8 ns (median 2,220,899.5 ns) / 2,198,288.6 ns (median 2,169,235.5 ns) | 479,934.0 ns (median 470,386.5 ns) / 471,158.7 ns (median 467,775.5 ns) | 4.71 / 4.67 | loss |
| rot-d21 | frame_sample | 1 | packed | warm | 1 | stim | 1,086,967.0 ns (median 1,081,747.5 ns) / 1,135,101.7 ns (median 1,106,339.0 ns) | 479,934.0 ns (median 470,386.5 ns) / 471,158.7 ns (median 467,775.5 ns) | 2.26 / 2.41 | loss |
| rot-d21 | frame_sample | 1048576 | default | warm | 1 | xtim | - / - | 4,285.1 ns / 4,254.1 ns |  | failed (too large: 9.7 GB, over 2.0 GB, packed output runs here) |
| rot-d21 | frame_sample | 64 | default | warm | 1 | stim | 39,385.5 ns / 39,856.4 ns | 27,415.1 ns / 28,855.0 ns | 1.44 / 1.38 | loss |
| rot-d21 | frame_sample | 65536 | default | warm | 1 | xtim | 4,153.0 ns / 4,913.0 ns | 4,088.1 ns / 3,808.8 ns | 1.02 / 1.29 | tie |
| rot-d21 | frame_setup |  |  | warm | 1 | stim | 16.7 ms / 17.5 ms | 1.11 ms / 1.04 ms | 15.04 / 16.76 | loss |
| rot-d21 | measure_sample | 1 | default | warm | 1 | stim | 1,136,922.6 ns (median 1,121,401.5 ns) / 1,198,946.0 ns (median 1,153,273.5 ns) | 778,250.5 ns (median 744,523.0 ns) / 803,792.6 ns (median 759,596.5 ns) | 1.46 / 1.49 | loss |
| rot-d21 | measure_sample | 1 | packed | warm | 1 | stim | 1,177,860.4 ns (median 1,137,243.0 ns) / 1,214,715.1 ns (median 1,163,238.0 ns) | 778,250.5 ns (median 744,523.0 ns) / 803,792.6 ns (median 759,596.5 ns) | 1.51 / 1.51 | loss |
| rot-d21 | measure_sample | 1024 | default | warm | 1 | stim | 30,845.6 ns / 34,222.3 ns | 26,904.9 ns / 27,321.7 ns | 1.15 / 1.25 | loss |
| rot-d21 | measure_sample | 64 | default | warm | 1 | stim | 28,714.7 ns / 35,119.3 ns | 32,681.8 ns / 34,009.2 ns | 0.88 / 1.03 | tie |
| rot-d3 | decode | 1 |  | warm | 1 | pymatching | 8,964.6 ns (median 7,917.0 ns) / 9,400.6 ns (median 8,010.0 ns) | 2,237.5 ns (median 2,097.0 ns) / 2,290.0 ns (median 2,111.0 ns) | 4.01 / 4.11 | loss |
| rot-d3 | decode | 64 |  | warm | 1 | pymatching | 139.8 ns / 147.7 ns | 90.8 ns / 93.3 ns | 1.54 / 1.58 | loss |
| rot-d3 | dem_sample | 1024 | default | warm | 1 | xtim | 23.1 ns / 21.8 ns | 10.1 ns / 9.1 ns | 2.29 / 2.39 | loss |
| rot-d3 | dem_sample | 1024 | packed | warm | 1 | xtim | 19.9 ns / 20.4 ns | 10.1 ns / 9.1 ns | 1.97 / 2.24 | loss |
| rot-d3 | dem_sample | grown | default | warm | 1 | xtim | 6.2 ns / 7.6 ns | 7.2 ns / 7.1 ns | 0.86 / 1.07 | tie |
| rot-d3 | frame_sample | 1 | default | warm | 1 | stim | 87,850.9 ns (median 83,319.5 ns) / 97,378.6 ns (median 85,644.5 ns) | 6,155.4 ns (median 5,777.0 ns) / 6,068.0 ns (median 5,829.5 ns) | 14.27 / 16.05 | loss |
| rot-d3 | frame_sample | 1 | default | warm | 1 | xtim | 87,850.9 ns (median 83,319.5 ns) / 97,378.6 ns (median 85,644.5 ns) | 13,024.0 ns (median 11,967.0 ns) / 12,144.9 ns (median 11,753.0 ns) | 6.75 / 8.02 | loss |
| rot-d3 | frame_sample | 1 | packed | warm | 1 | stim | 92,785.8 ns (median 85,665.5 ns) / 91,774.0 ns (median 87,880.0 ns) | 6,490.4 ns (median 5,777.0 ns) / 6,150.2 ns (median 5,847.0 ns) | 14.30 / 14.92 | loss |
| rot-d3 | frame_sample | 1 | packed | warm | 1 | xtim | 92,785.8 ns (median 85,665.5 ns) / 91,774.0 ns (median 87,880.0 ns) | 13,024.0 ns (median 11,967.0 ns) / 12,144.9 ns (median 11,753.0 ns) | 7.12 / 7.56 | loss |
| rot-d3 | frame_sample | 1024 | default | warm | 1 | stim | 100.6 ns / 100.8 ns | 68.2 ns / 65.3 ns | 1.48 / 1.54 | loss |
| rot-d3 | frame_sample | 1024 | default | warm | 1 | xtim | 100.6 ns / 100.8 ns | 30.1 ns / 30.4 ns | 3.34 / 3.32 | loss |
| rot-d3 | frame_sample | 1024 | packed | warm | 1 | stim | 117.4 ns / 103.2 ns | 81.7 ns / 83.4 ns | 1.44 / 1.24 | loss |
| rot-d3 | frame_sample | 1024 | packed | warm | 1 | xtim | 117.4 ns / 103.2 ns | 30.1 ns / 30.4 ns | 3.90 / 3.40 | loss |
| rot-d3 | frame_sample | 64 | default | warm | 1 | stim | 1,542.2 ns / 1,374.7 ns | 156.8 ns / 161.3 ns | 9.84 / 8.52 | loss |
| rot-d3 | frame_sample | 64 | default | warm | 1 | xtim | 1,542.2 ns / 1,374.7 ns | 221.5 ns / 213.2 ns | 6.96 / 6.45 | loss |
| rot-d3 | frame_sample | 64 | packed | warm | 1 | stim | 1,374.7 ns / 1,427.8 ns | 165.8 ns / 168.0 ns | 8.29 / 8.50 | loss |
| rot-d3 | frame_sample | 64 | packed | warm | 1 | xtim | 1,374.7 ns / 1,427.8 ns | 221.5 ns / 213.2 ns | 6.21 / 6.70 | loss |
| rot-d3 | frame_setup |  |  | warm | 1 | stim | 0.257 ms / 0.234 ms | 0.0118 ms / 0.0132 ms | 21.81 / 17.82 | loss |
| rot-d3 | measure_sample | 1 | default | warm | 1 | stim | 83,924.3 ns (median 79,899.5 ns) / 86,007.7 ns (median 81,845.0 ns) | 6,916.1 ns (median 6,635.0 ns) / 7,080.8 ns (median 6,792.0 ns) | 12.13 / 12.15 | loss |
| rot-d3 | measure_sample | 1 | packed | warm | 1 | stim | 83,429.7 ns (median 71,892.0 ns) / 83,608.7 ns (median 72,233.0 ns) | 6,916.1 ns (median 6,635.0 ns) / 7,195.7 ns (median 6,802.0 ns) | 12.06 / 11.62 | loss |
| rot-d3 | measure_sample | 1024 | default | warm | 1 | stim | 119.5 ns / 141.6 ns | 84.7 ns / 84.7 ns | 1.41 / 1.67 | loss |
| rot-d3 | measure_sample | 1024 | packed | warm | 1 | stim | 142.5 ns / 139.5 ns | 105.2 ns / 107.6 ns | 1.36 / 1.30 | loss |
| rot-d3 | measure_sample | 64 | default | warm | 1 | stim | 1,407.7 ns / 1,444.5 ns | 193.0 ns / 199.9 ns | 7.29 / 7.23 | loss |
| rot-d3 | measure_sample | 64 | packed | warm | 1 | stim | 1,344.9 ns / 1,390.9 ns | 204.9 ns / 210.2 ns | 6.56 / 6.62 | loss |
| rot-d3-r5000 | dem_sample | 1024 | default | warm | 1 | xtim | 23,932.2 ns / 22,652.7 ns | 9,839.7 ns / 8,520.1 ns | 2.43 / 2.66 | loss |
| rot-d3-r5000 | dem_sample | 1024 | packed | warm | 1 | xtim | 12,667.4 ns / 11,338.4 ns | 9,839.7 ns / 8,520.1 ns | 1.29 / 1.33 | loss |
| rot-d3-r5000 | dem_sample | 65536 | default | warm | 1 | stim | - / - | 510,038.1 ns / 461,739.1 ns |  | failed (too large: 2.6 GB, over 2.0 GB, packed output runs here) |
| rot-d3-r5000 | dem_sample | 65536 | default | warm | 1 | xtim | - / - | 10,060.0 ns / 9,312.8 ns |  | failed (too large: 2.6 GB, over 2.0 GB, packed output runs here) |
| rot-d3-r5000 | dem_sample | grown | default | warm | 1 | xtim | 17,925.4 ns / 16,673.6 ns | 10,424.1 ns / 8,961.2 ns | 1.72 / 1.86 | loss |
| rot-d3-r5000 | frame_sample | 1 | default | warm | 1 | stim | 14,308,427.9 ns (median 14,168,022.5 ns) / 13,567,280.0 ns (median 13,501,676.0 ns) | 3,795,100.9 ns (median 3,760,301.5 ns) / 3,919,551.9 ns (median 3,790,589.0 ns) | 3.77 / 3.46 | loss |
| rot-d3-r5000 | frame_sample | 1 | packed | warm | 1 | stim | 4,880,433.6 ns (median 4,836,936.0 ns) / 4,785,432.1 ns (median 4,746,918.0 ns) | 3,795,100.9 ns (median 3,760,301.5 ns) / 3,919,551.9 ns (median 3,790,589.0 ns) | 1.29 / 1.22 | loss |
| rot-d3-r5000 | frame_sample | 1024 | packed | warm | 1 | xtim | 51,342.6 ns / 50,531.9 ns | 58,467.7 ns / 38,346.1 ns | 0.88 / 1.32 | tie |
| rot-d3-r5000 | frame_sample | 64 | default | warm | 1 | stim | 272,030.7 ns / 255,511.1 ns | 162,387.6 ns / 163,872.2 ns | 1.68 / 1.56 | loss |
| rot-d3-r5000 | frame_sample | 64 | packed | warm | 1 | stim | 186,364.4 ns / 182,514.2 ns | 171,743.8 ns / 202,952.3 ns | 1.09 / 0.90 | tie |
| rot-d3-r5000 | frame_sample | 65536 | default | warm | 1 | stim | - / - | 473,866.3 ns / 497,955.4 ns |  | failed (too large: 2.6 GB, over 2.0 GB, packed output runs here) |
| rot-d3-r5000 | frame_sample | 65536 | default | warm | 1 | xtim | - / - | 36,435.4 ns / 24,347.8 ns |  | failed (too large: 2.6 GB, over 2.0 GB, packed output runs here) |
| rot-d3-r5000 | frame_setup |  |  | warm | 1 | stim | 85.4 ms / 91.4 ms | 8.8 ms / 8.6 ms | 9.71 / 10.62 | loss |
| rot-d3-r5000 | loop_dem |  |  | warm | 1 | stim | 161 ms / 160 ms | 1.06 ms / 0.998 ms | 151.72 / 159.82 | loss |
| rot-d3-r5000 | measure_sample | 65536 | default | warm | 1 | stim | - / - | 425,454.1 ns / 417,340.8 ns |  | failed (too large: 2.6 GB, over 2.0 GB, packed output runs here) |
| rot-d3-r5000 | read |  |  | warm | 1 | stim | 0.056 ms / 0.0533 ms | 0.0189 ms / 0.0188 ms | 2.96 / 2.83 | loss |
| rot-d5 | decode | 1 |  | warm | 1 | pymatching | 9,544.4 ns (median 8,396.5 ns) / 10,810.5 ns (median 8,373.5 ns) | 2,741.4 ns (median 2,481.0 ns) / 2,866.0 ns (median 2,547.0 ns) | 3.48 / 3.77 | loss |
| rot-d5 | dem_sample | 1024 | default | warm | 1 | xtim | 58.4 ns / 60.2 ns | 20.9 ns / 23.5 ns | 2.80 / 2.56 | loss |
| rot-d5 | dem_sample | 1024 | packed | warm | 1 | xtim | 48.3 ns / 47.6 ns | 20.9 ns / 23.5 ns | 2.31 / 2.02 | loss |
| rot-d5 | dem_sample | 1048576 | default | warm | 1 | xtim | 39.5 ns / 47.1 ns | 20.2 ns / 20.8 ns | 1.96 / 2.26 | loss |
| rot-d5 | dem_sample | 65536 | default | warm | 1 | xtim | 26.5 ns / 27.1 ns | 19.3 ns / 20.0 ns | 1.38 / 1.35 | loss |
| rot-d5 | dem_sample | grown | default | warm | 1 | xtim | 40.9 ns / 40.3 ns | 20.3 ns / 20.7 ns | 2.01 / 1.94 | loss |
| rot-d5 | frame_sample | 1 | default | warm | 1 | stim | 111,938.8 ns (median 105,656.5 ns) / 114,694.9 ns (median 107,904.5 ns) | 12,703.2 ns (median 11,572.0 ns) / 12,281.3 ns (median 11,781.0 ns) | 8.81 / 9.34 | loss |
| rot-d5 | frame_sample | 1 | default | warm | 1 | xtim | 111,938.8 ns (median 105,656.5 ns) / 114,694.9 ns (median 107,904.5 ns) | 50,773.8 ns (median 49,797.5 ns) / 52,424.0 ns (median 49,524.5 ns) | 2.20 / 2.19 | loss |
| rot-d5 | frame_sample | 1 | packed | warm | 1 | stim | 112,633.4 ns (median 105,222.0 ns) / 110,352.3 ns (median 104,707.0 ns) | 12,703.2 ns (median 11,572.0 ns) / 12,672.8 ns (median 11,781.0 ns) | 8.87 / 8.71 | loss |
| rot-d5 | frame_sample | 1 | packed | warm | 1 | xtim | 112,633.4 ns (median 105,222.0 ns) / 110,352.3 ns (median 104,707.0 ns) | 50,773.8 ns (median 49,797.5 ns) / 52,424.0 ns (median 49,524.5 ns) | 2.22 / 2.10 | loss |
| rot-d5 | frame_sample | 1024 | default | warm | 1 | xtim | 163.4 ns / 159.3 ns | 86.0 ns / 95.3 ns | 1.90 / 1.67 | loss |
| rot-d5 | frame_sample | 1024 | packed | warm | 1 | xtim | 155.3 ns / 165.0 ns | 86.0 ns / 95.3 ns | 1.81 / 1.73 | loss |
| rot-d5 | frame_sample | 64 | default | warm | 1 | stim | 1,826.1 ns / 1,805.5 ns | 500.6 ns / 477.1 ns | 3.65 / 3.78 | loss |
| rot-d5 | frame_sample | 64 | default | warm | 1 | xtim | 1,826.1 ns / 1,805.5 ns | 880.8 ns / 835.4 ns | 2.07 / 2.16 | loss |
| rot-d5 | frame_sample | 64 | packed | warm | 1 | stim | 1,845.7 ns / 1,852.6 ns | 556.0 ns / 548.2 ns | 3.32 / 3.38 | loss |
| rot-d5 | frame_sample | 64 | packed | warm | 1 | xtim | 1,845.7 ns / 1,852.6 ns | 880.8 ns / 835.4 ns | 2.10 / 2.22 | loss |
| rot-d5 | frame_sample | 65536 | default | warm | 1 | xtim | 42.3 ns / 41.8 ns | 43.0 ns / 42.9 ns | 0.98 / 0.97 | tie |
| rot-d5 | frame_setup |  |  | warm | 1 | stim | 0.421 ms / 0.433 ms | 0.0243 ms / 0.0236 ms | 17.29 / 18.36 | loss |
| rot-d5 | measure_sample | 1 | default | warm | 1 | stim | 107,192.1 ns (median 99,839.0 ns) / 107,666.2 ns (median 98,978.0 ns) | 16,032.1 ns (median 15,348.0 ns) / 16,268.2 ns (median 15,524.0 ns) | 6.69 / 6.62 | loss |
| rot-d5 | measure_sample | 1 | packed | warm | 1 | stim | 112,272.2 ns (median 99,376.0 ns) / 115,564.8 ns (median 99,254.0 ns) | 16,032.1 ns (median 15,351.0 ns) / 16,302.5 ns (median 15,524.0 ns) | 7.00 / 7.09 | loss |
| rot-d5 | measure_sample | 64 | default | warm | 1 | stim | 1,839.5 ns / 1,783.0 ns | 617.7 ns / 586.4 ns | 2.98 / 3.04 | loss |
| rot-d5 | measure_sample | 64 | packed | warm | 1 | stim | 1,855.3 ns / 2,351.7 ns | 733.3 ns / 678.8 ns | 2.53 / 3.46 | loss |
| rot-d5-r1000 | dem_sample | 1024 | default | warm | 1 | xtim | 10,206.7 ns / 11,830.2 ns | 8,825.7 ns / 5,792.3 ns | 1.16 / 2.04 | loss |
| rot-d5-r1000 | dem_sample | 1024 | packed | warm | 1 | xtim | 7,104.8 ns / 6,668.2 ns | 8,825.7 ns / 5,792.3 ns | 0.81 / 1.15 | tie |
| rot-d5-r1000 | dem_sample | 65536 | default | warm | 1 | xtim | 9,042.4 ns / 9,503.2 ns | 6,331.7 ns / 5,859.9 ns | 1.43 / 1.62 | loss |
| rot-d5-r1000 | dem_sample | grown | default | warm | 1 | xtim | 10,272.4 ns / 10,919.5 ns | 5,933.3 ns / 5,464.7 ns | 1.73 / 2.00 | loss |
| rot-d5-r1000 | frame_sample | 1 | default | warm | 1 | stim | 7,022,935.0 ns (median 6,842,634.0 ns) / 6,440,983.0 ns (median 6,376,366.5 ns) | 1,597,936.8 ns (median 1,581,708.5 ns) / 1,579,895.2 ns (median 1,569,028.0 ns) | 4.40 / 4.08 | loss |
| rot-d5-r1000 | frame_sample | 1 | packed | warm | 1 | stim | 2,671,983.8 ns (median 2,625,306.0 ns) / 2,608,165.7 ns (median 2,592,596.5 ns) | 1,597,936.8 ns (median 1,581,708.5 ns) / 1,579,895.2 ns (median 1,569,028.0 ns) | 1.67 / 1.65 | loss |
| rot-d5-r1000 | frame_sample | 1024 | packed | warm | 1 | xtim | 32,585.3 ns / 31,289.1 ns | 21,173.1 ns / 21,174.1 ns | 1.54 / 1.48 | loss |
| rot-d5-r1000 | frame_sample | 64 | default | warm | 1 | stim | 134,592.9 ns / 126,050.5 ns | 78,104.7 ns / 76,395.7 ns | 1.72 / 1.65 | loss |
| rot-d5-r1000 | frame_sample | 64 | packed | warm | 1 | stim | 102,895.0 ns / 86,584.4 ns | 88,004.4 ns / 86,634.3 ns | 1.17 / 1.00 | tie |
| rot-d5-r1000 | frame_setup |  |  | warm | 1 | stim | 50 ms / 50.7 ms | 3.04 ms / 3.17 ms | 16.46 / 15.99 | loss |
| rot-d5-r1000 | loop_dem |  |  | warm | 1 | stim | 87.5 ms / 82.8 ms | 4.49 ms / 3.84 ms | 19.48 / 21.56 | loss |
| rot-d5-r1000 | measure_sample | 1 | default | warm | 1 | stim | 2,612,711.9 ns (median 2,589,661.5 ns) / 2,652,563.1 ns (median 2,601,009.0 ns) | 2,527,675.0 ns (median 2,506,514.5 ns) / 2,189,738.1 ns (median 2,177,806.0 ns) | 1.03 / 1.21 | loss |
| rot-d5-r1000 | measure_sample | 1 | packed | warm | 1 | stim | 2,773,538.9 ns (median 2,675,353.5 ns) / 2,717,563.8 ns (median 2,643,308.5 ns) | 2,527,675.0 ns (median 2,506,514.5 ns) / 2,189,738.1 ns (median 2,177,806.0 ns) | 1.10 / 1.24 | loss |
| rot-d5-r1000 | measure_sample | 64 | default | warm | 1 | stim | 79,052.1 ns / 94,240.8 ns | 106,016.1 ns / 90,756.8 ns | 0.75 / 1.04 | tie |
| rot-d5-r1000 | measure_sample | 64 | packed | warm | 1 | stim | 79,691.4 ns / 93,675.5 ns | 127,221.0 ns / 95,019.8 ns | 0.63 / 0.99 | tie |
| rot-d5-r1000 | read |  |  | warm | 1 | stim | 0.0827 ms / 0.0793 ms | 0.0385 ms / 0.0378 ms | 2.15 / 2.10 | loss |

## sdim cells without a time and without a competitor (113)

- fresh-rot-d11-q3 frame_sample grown packed warm 1: not supported bit-packed rows are for q = 2
- fresh-rot-d11-q3 frame_sample 1 packed warm 1: not supported bit-packed rows are for q = 2
- fresh-rot-d11-q3 frame_sample 1024 packed warm 1: not supported bit-packed rows are for q = 2
- fresh-rot-d11-q3 frame_sample 1048576 packed warm 1: not supported bit-packed rows are for q = 2
- fresh-rot-d11-q3 frame_sample 64 packed warm 1: not supported bit-packed rows are for q = 2
- fresh-rot-d11-q3 frame_sample 65536 packed warm 1: not supported bit-packed rows are for q = 2
- fresh-rot-d11-q3 measure_sample grown packed warm 1: not supported bit-packed rows are for q = 2
- fresh-rot-d11-q3 measure_sample 1 packed warm 1: not supported bit-packed rows are for q = 2
- fresh-rot-d11-q3 measure_sample 1024 packed warm 1: not supported bit-packed rows are for q = 2
- fresh-rot-d11-q3 measure_sample 1048576 packed warm 1: not supported bit-packed rows are for q = 2
- fresh-rot-d11-q3 measure_sample 64 packed warm 1: not supported bit-packed rows are for q = 2
- fresh-rot-d11-q3 measure_sample 65536 packed warm 1: not supported bit-packed rows are for q = 2
- fresh-rot-d5-q3 frame_sample grown packed warm 1: not supported bit-packed rows are for q = 2
- fresh-rot-d5-q3 frame_sample 1 packed warm 1: not supported bit-packed rows are for q = 2
- fresh-rot-d5-q3 frame_sample 1024 packed warm 1: not supported bit-packed rows are for q = 2
- fresh-rot-d5-q3 frame_sample 1048576 packed warm 1: not supported bit-packed rows are for q = 2
- fresh-rot-d5-q3 frame_sample 64 packed warm 1: not supported bit-packed rows are for q = 2
- fresh-rot-d5-q3 frame_sample 65536 packed warm 1: not supported bit-packed rows are for q = 2
- fresh-rot-d5-q3 measure_sample grown packed warm 1: not supported bit-packed rows are for q = 2
- fresh-rot-d5-q3 measure_sample 1 packed warm 1: not supported bit-packed rows are for q = 2
- fresh-rot-d5-q3 measure_sample 1024 packed warm 1: not supported bit-packed rows are for q = 2
- fresh-rot-d5-q3 measure_sample 1048576 packed warm 1: not supported bit-packed rows are for q = 2
- fresh-rot-d5-q3 measure_sample 64 packed warm 1: not supported bit-packed rows are for q = 2
- fresh-rot-d5-q3 measure_sample 65536 packed warm 1: not supported bit-packed rows are for q = 2
- rep-d81 decode 1048576 warm 1: too large 6.9 GB, over 2.0 GB
- rot-d11-q3 decode 1048576 warm 1: over the limit over the limit: one call took 120 s
- rot-d11-q3 dem_sample grown packed warm 1: not supported bit-packed rows are for q = 2
- rot-d11-q3 dem_sample 1 packed warm 1: not supported bit-packed rows are for q = 2
- rot-d11-q3 dem_sample 1024 packed warm 1: not supported bit-packed rows are for q = 2
- rot-d11-q3 dem_sample 1048576 packed warm 1: not supported bit-packed rows are for q = 2
- rot-d11-q3 dem_sample 64 packed warm 1: not supported bit-packed rows are for q = 2
- rot-d11-q3 dem_sample 65536 packed warm 1: not supported bit-packed rows are for q = 2
- rot-d11-q3 frame_sample grown packed warm 1: not supported bit-packed rows are for q = 2
- rot-d11-q3 frame_sample 1 packed warm 1: not supported bit-packed rows are for q = 2
- rot-d11-q3 frame_sample 1024 packed warm 1: not supported bit-packed rows are for q = 2
- rot-d11-q3 frame_sample 1048576 packed warm 1: not supported bit-packed rows are for q = 2
- rot-d11-q3 frame_sample 64 packed warm 1: not supported bit-packed rows are for q = 2
- rot-d11-q3 frame_sample 65536 packed warm 1: not supported bit-packed rows are for q = 2
- rot-d11-q3 measure_sample grown packed warm 1: not supported bit-packed rows are for q = 2
- rot-d11-q3 measure_sample 1 packed warm 1: not supported bit-packed rows are for q = 2
- rot-d11-q3 measure_sample 1024 packed warm 1: not supported bit-packed rows are for q = 2
- rot-d11-q3 measure_sample 1048576 packed warm 1: not supported bit-packed rows are for q = 2
- rot-d11-q3 measure_sample 64 packed warm 1: not supported bit-packed rows are for q = 2
- rot-d11-q3 measure_sample 65536 packed warm 1: not supported bit-packed rows are for q = 2
- rot-d11-q5 decode 1048576 warm 1: over the limit over the limit: one call took 219 s
- rot-d11-q5 dem_sample grown packed warm 1: not supported bit-packed rows are for q = 2
- rot-d11-q5 dem_sample 1 packed warm 1: not supported bit-packed rows are for q = 2
- rot-d11-q5 dem_sample 1024 packed warm 1: not supported bit-packed rows are for q = 2
- rot-d11-q5 dem_sample 1048576 packed warm 1: not supported bit-packed rows are for q = 2
- rot-d11-q5 dem_sample 64 packed warm 1: not supported bit-packed rows are for q = 2
- rot-d11-q5 dem_sample 65536 packed warm 1: not supported bit-packed rows are for q = 2
- rot-d11-q5 frame_sample grown packed warm 1: not supported bit-packed rows are for q = 2
- rot-d11-q5 frame_sample 1 packed warm 1: not supported bit-packed rows are for q = 2
- rot-d11-q5 frame_sample 1024 packed warm 1: not supported bit-packed rows are for q = 2
- rot-d11-q5 frame_sample 1048576 packed warm 1: not supported bit-packed rows are for q = 2
- rot-d11-q5 frame_sample 64 packed warm 1: not supported bit-packed rows are for q = 2
- rot-d11-q5 frame_sample 65536 packed warm 1: not supported bit-packed rows are for q = 2
- rot-d11-q5 measure_sample grown packed warm 1: not supported bit-packed rows are for q = 2
- rot-d11-q5 measure_sample 1 packed warm 1: not supported bit-packed rows are for q = 2
- rot-d11-q5 measure_sample 1024 packed warm 1: not supported bit-packed rows are for q = 2
- rot-d11-q5 measure_sample 1048576 packed warm 1: not supported bit-packed rows are for q = 2
- rot-d11-q5 measure_sample 64 packed warm 1: not supported bit-packed rows are for q = 2
- rot-d11-q5 measure_sample 65536 packed warm 1: not supported bit-packed rows are for q = 2
- rot-d21 decode 1048576 warm 1: too large 9.7 GB, over 2.0 GB
- rot-d21 measure_sample 1048576 default warm 1: too large 10.2 GB, over 2.0 GB
- rot-d21-q3 decode grown warm 1: over the limit over the limit: one call took 61.7 s
- rot-d21-q3 decode 1048576 warm 1: too large 9.7 GB, over 2.0 GB
- rot-d21-q3 decode 65536 warm 1: over the limit over the limit: one call took 187 s
- rot-d21-q3 dem_sample grown packed warm 1: not supported bit-packed rows are for q = 2
- rot-d21-q3 dem_sample 1 packed warm 1: not supported bit-packed rows are for q = 2
- rot-d21-q3 dem_sample 1024 packed warm 1: not supported bit-packed rows are for q = 2
- rot-d21-q3 dem_sample 1048576 default warm 1: too large 9.7 GB, over 2.0 GB
- rot-d21-q3 dem_sample 1048576 packed warm 1: not supported bit-packed rows are for q = 2
- rot-d21-q3 dem_sample 64 packed warm 1: not supported bit-packed rows are for q = 2
- rot-d21-q3 dem_sample 65536 packed warm 1: not supported bit-packed rows are for q = 2
- rot-d21-q3 frame_sample grown packed warm 1: not supported bit-packed rows are for q = 2
- rot-d21-q3 frame_sample 1 packed warm 1: not supported bit-packed rows are for q = 2
- rot-d21-q3 frame_sample 1024 packed warm 1: not supported bit-packed rows are for q = 2
- rot-d21-q3 frame_sample 1048576 default warm 1: too large 9.7 GB, over 2.0 GB
- rot-d21-q3 frame_sample 1048576 packed warm 1: not supported bit-packed rows are for q = 2
- rot-d21-q3 frame_sample 64 packed warm 1: not supported bit-packed rows are for q = 2
- rot-d21-q3 frame_sample 65536 packed warm 1: not supported bit-packed rows are for q = 2
- rot-d21-q3 measure_sample grown packed warm 1: not supported bit-packed rows are for q = 2
- rot-d21-q3 measure_sample 1 packed warm 1: not supported bit-packed rows are for q = 2
- rot-d21-q3 measure_sample 1024 packed warm 1: not supported bit-packed rows are for q = 2
- rot-d21-q3 measure_sample 1048576 default warm 1: too large 10.2 GB, over 2.0 GB
- rot-d21-q3 measure_sample 1048576 packed warm 1: not supported bit-packed rows are for q = 2
- rot-d21-q3 measure_sample 64 packed warm 1: not supported bit-packed rows are for q = 2
- rot-d21-q3 measure_sample 65536 packed warm 1: not supported bit-packed rows are for q = 2
- rot-d21-q65537 dem_sample 1 packed warm 1: not supported bit-packed rows are for q = 2
- rot-d21-q65537 dem_sample 1024 packed warm 1: not supported bit-packed rows are for q = 2
- rot-d21-q65537 dem_sample 64 packed warm 1: not supported bit-packed rows are for q = 2
- rot-d21-q65537 frame_sample 1 packed warm 1: not supported bit-packed rows are for q = 2
- rot-d21-q65537 frame_sample 1024 packed warm 1: not supported bit-packed rows are for q = 2
- rot-d21-q65537 frame_sample 64 packed warm 1: not supported bit-packed rows are for q = 2
- rot-d21-q65537 measure_sample 1 packed warm 1: not supported bit-packed rows are for q = 2
- rot-d21-q65537 measure_sample 1024 packed warm 1: not supported bit-packed rows are for q = 2
- rot-d21-q65537 measure_sample 64 packed warm 1: not supported bit-packed rows are for q = 2
- rot-d3-r5000 decode 1048576 warm 1: too large 41.9 GB, over 2.0 GB
- rot-d3-r5000 decode 65536 warm 1: too large 2.6 GB, over 2.0 GB
- rot-d3-r5000 dem_sample 1048576 default warm 1: too large 41.9 GB, over 2.0 GB
- rot-d3-r5000 dem_sample 1048576 packed warm 1: too large 5.2 GB, over 2.0 GB
- rot-d3-r5000 frame_sample 1048576 default warm 1: too large 41.9 GB, over 2.0 GB
- rot-d3-r5000 frame_sample 1048576 packed warm 1: too large 5.2 GB, over 2.0 GB
- rot-d3-r5000 measure_sample 1048576 default warm 1: too large 42.0 GB, over 2.0 GB
- rot-d3-r5000 measure_sample 1048576 packed warm 1: too large 5.2 GB, over 2.0 GB
- rot-d5-r1000 decode 1048576 warm 1: too large 25.2 GB, over 2.0 GB
- rot-d5-r1000 dem_sample 1048576 default warm 1: too large 25.2 GB, over 2.0 GB
- rot-d5-r1000 dem_sample 1048576 packed warm 1: too large 3.1 GB, over 2.0 GB
- rot-d5-r1000 frame_sample 1048576 default warm 1: too large 25.2 GB, over 2.0 GB
- rot-d5-r1000 frame_sample 1048576 packed warm 1: too large 3.1 GB, over 2.0 GB
- rot-d5-r1000 measure_sample 1048576 default warm 1: too large 25.2 GB, over 2.0 GB
- rot-d5-r1000 measure_sample 1048576 packed warm 1: too large 3.1 GB, over 2.0 GB

Peak memory: not measured. It needs a run of mode first on Linux.

Thread scaling: not measured. It needs a run with --threads 1,N.
