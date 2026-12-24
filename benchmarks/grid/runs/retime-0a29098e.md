# sdim 0a29098e against 495ad40c on the rows that were lost or tied

One thread. Rows are the warm calls and first calls that sdim lost or tied against Stim, xtim and PyMatching
in warm-7d4cf1a4, lost-495ad40c-switches and first-495ad40c-switches, plus the new step script at d = 3, 11 and 21.
Both commits were timed again in this run. Rivals were timed once, beside 0a29098e without switches.
"switches" is SDIM_DEM_EVENTS=1 SDIM_FRAME_EVENTS=1 SDIM_RECORD_FILLS=1. sdim / other is the mean of both run orders.
In the measure_sample and one_shot rows the outputs are not equal. sdim returns a column for every RESET and M,
Stim for every M only.

First calls of both commits were run again after dropping the page cache. A first try showed about 10 MiB more
peak memory on the new side, which came from how the cache held the two Python environments, not from sdim.

## Counts

| run | against | mode | rows | 495ad40c win / tie / loss | 0a29098e win / tie / loss | now won | no longer won |
|---|---|---|---:|---|---|---:|---:|
| default | stim | warm | 108 | 4 / 2 / 96 | 2 / 6 / 94 | 0 | 2 |
| default | stim | first | 87 | 11 / 0 / 76 | 11 / 0 / 76 | 0 | 0 |
| default | xtim | warm | 99 | 11 / 5 / 77 | 7 / 8 / 78 | 0 | 4 |
| default | xtim | first | 55 | 4 / 0 / 51 | 4 / 0 / 51 | 0 | 0 |
| default | pymatching | warm | 8 | 1 / 0 / 7 | 1 / 0 / 7 | 0 | 0 |
| default | pymatching | first | 26 | 10 / 1 / 15 | 10 / 3 / 13 | 1 | 1 |
| switches | stim | warm | 108 | 92 / 0 / 10 | 91 / 3 / 8 | 0 | 1 |
| switches | stim | first | 87 | 2 / 1 / 84 | 2 / 0 / 85 | 0 | 0 |
| switches | xtim | warm | 99 | 81 / 0 / 12 | 80 / 1 / 12 | 0 | 1 |
| switches | xtim | first | 55 | 1 / 4 / 50 | 1 / 2 / 52 | 1 | 1 |
| switches | pymatching | warm | 8 | 1 / 0 / 7 | 1 / 0 / 7 | 0 | 0 |
| switches | pymatching | first | 26 | 10 / 3 / 13 | 9 / 3 / 14 | 0 | 1 |

## Every row, default

| circuit | step | batch | output | mode | against | sdim 495ad40c | sdim 0a29098e | new / old | sdim / other, old | sdim / other, new | verdict old | verdict new |
|---|---|---:|---|---|---|---:|---:|---:|---:|---:|---|---|
| rep-d81 | decode | 1 |  | first | pymatching | 17,675,141.0 ns | 17,738,436.5 ns | 1.00 | 1.75 | 1.76 | loss | loss |
| rep-d81 | decode | 1024 |  | first | pymatching | 39,177.8 ns | 36,570.4 ns | 0.93 | 1.73 | 1.61 | loss | loss |
| rep-d81 | decoder_setup |  |  | first | pymatching | 6.39 ms | 6.22 ms | 0.97 | 0.38 | 0.37 | win | win |
| rep-d81 | dem_sample | 1024 | default | first | xtim | 2,596.4 ns | 2,640.5 ns | 1.02 | 3.13 | 3.18 | loss | loss |
| rep-d81 | dem_sample | 65536 | default | first | xtim | 1,812.1 ns | 1,836.7 ns | 1.01 | 2.63 | 2.67 | loss | loss |
| rep-d81 | dem_setup |  |  | first | stim | 2 ms | 2.03 ms | 1.01 | 0.63 | 0.64 | win | win |
| rep-d81 | dem_setup |  |  | first | xtim | 2 ms | 2.03 ms | 1.01 | 0.43 | 0.43 | win | win |
| rep-d81 | frame_sample | 1 | default | first | stim | 12,701,227.0 ns | 13,083,285.5 ns | 1.03 | 15.73 | 16.21 | loss | loss |
| rep-d81 | frame_sample | 1 | default | first | xtim | 12,701,227.0 ns | 13,083,285.5 ns | 1.03 | 4.82 | 4.97 | loss | loss |
| rep-d81 | frame_sample | 1 | packed | first | stim | 12,965,774.5 ns | 13,470,883.0 ns | 1.04 | 16.09 | 16.66 | loss | loss |
| rep-d81 | frame_sample | 1 | packed | first | xtim | 12,965,774.5 ns | 13,470,883.0 ns | 1.04 | 4.93 | 5.11 | loss | loss |
| rep-d81 | frame_sample | 1024 | default | first | xtim | 27,916.0 ns | 29,636.3 ns | 1.06 | 6.51 | 6.90 | loss | loss |
| rep-d81 | frame_sample | 1024 | packed | first | xtim | 26,759.3 ns | 27,566.6 ns | 1.03 | 6.22 | 6.41 | loss | loss |
| rep-d81 | frame_sample | 65536 | default | first | xtim | 2,655.0 ns | 2,351.5 ns | 0.89 | 1.91 | 1.69 | loss | loss |
| rep-d81 | frame_setup |  |  | first | stim | 13 ms | 13.9 ms | 1.07 | 8.79 | 9.40 | loss | loss |
| rep-d81 | measure_sample | 1 | default | first | stim | 11,814,170.5 ns | 11,538,409.0 ns | 0.98 | 12.68 | 12.38 | loss | loss |
| rep-d81 | measure_sample | 1 | packed | first | stim | 11,828,309.0 ns | 11,837,457.0 ns | 1.00 | 11.98 | 11.99 | loss | loss |
| rep-d81 | measure_sample | 1024 | default | first | stim | 23,300.5 ns | 24,039.0 ns | 1.03 | 1.33 | 1.37 | loss | loss |
| rep-d9 | build |  |  | first | stim | 0.682 ms | 0.599 ms | 0.88 | 1.98 | 1.74 | loss | loss |
| rep-d9 | build |  |  | first | xtim | 0.682 ms | 0.599 ms | 0.88 | 1.30 | 1.14 | loss | loss |
| rep-d9 | decode | 1 |  | first | pymatching | 300,006.0 ns | 290,719.0 ns | 0.97 | 1.07 | 1.04 | loss | tie |
| rep-d9 | decode | 1024 |  | first | pymatching | 515.5 ns | 512.1 ns | 0.99 | 1.22 | 1.21 | loss | loss |
| rep-d9 | decoder_setup |  |  | first | pymatching | 0.267 ms | 0.251 ms | 0.94 | 0.96 | 0.90 | tie | win |
| rep-d9 | dem_sample | 65536 | default | first | xtim | 26.2 ns | 28.4 ns | 1.09 | 1.76 | 1.92 | loss | loss |
| rep-d9 | dem_setup |  |  | first | stim | 0.184 ms | 0.175 ms | 0.95 | 0.47 | 0.45 | win | win |
| rep-d9 | dem_setup |  |  | first | xtim | 0.184 ms | 0.175 ms | 0.95 | 0.62 | 0.59 | win | win |
| rep-d9 | frame_sample | 1 | default | first | stim | 1,637,818.0 ns | 1,772,491.0 ns | 1.08 | 4.55 | 4.92 | loss | loss |
| rep-d9 | frame_sample | 1 | default | first | xtim | 1,637,818.0 ns | 1,772,491.0 ns | 1.08 | 8.68 | 9.40 | loss | loss |
| rep-d9 | frame_sample | 1 | packed | first | stim | 1,717,670.0 ns | 1,733,150.5 ns | 1.01 | 4.77 | 4.81 | loss | loss |
| rep-d9 | frame_sample | 1 | packed | first | xtim | 1,717,670.0 ns | 1,733,150.5 ns | 1.01 | 9.12 | 9.16 | loss | loss |
| rep-d9 | frame_sample | 1024 | default | first | stim | 2,217.4 ns | 2,110.0 ns | 0.95 | 3.75 | 3.57 | loss | loss |
| rep-d9 | frame_sample | 1024 | default | first | xtim | 2,217.4 ns | 2,110.0 ns | 0.95 | 7.15 | 6.80 | loss | loss |
| rep-d9 | frame_sample | 1024 | packed | first | stim | 1,929.5 ns | 2,027.2 ns | 1.05 | 3.26 | 3.43 | loss | loss |
| rep-d9 | frame_sample | 1024 | packed | first | xtim | 1,929.5 ns | 2,027.2 ns | 1.05 | 6.22 | 6.53 | loss | loss |
| rep-d9 | frame_sample | 65536 | default | first | xtim | 62.9 ns | 63.0 ns | 1.00 | 1.83 | 1.83 | loss | loss |
| rep-d9 | frame_sample | 65536 | packed | first | xtim | 45.5 ns | 45.0 ns | 0.99 | 1.33 | 1.31 | loss | loss |
| rep-d9 | frame_setup |  |  | first | stim | 1.7 ms | 1.68 ms | 0.99 | 4.06 | 4.01 | loss | loss |
| rep-d9 | measure_sample | 1 | default | first | stim | 1,288,217.5 ns | 1,132,317.5 ns | 0.88 | 3.61 | 3.18 | loss | loss |
| rep-d9 | measure_sample | 1 | packed | first | stim | 1,180,104.5 ns | 1,163,710.5 ns | 0.99 | 3.32 | 3.27 | loss | loss |
| rep-d9 | measure_sample | 1024 | default | first | stim | 1,524.2 ns | 1,446.2 ns | 0.95 | 2.39 | 2.27 | loss | loss |
| rep-d9 | measure_sample | 1024 | packed | first | stim | 1,480.6 ns | 1,348.5 ns | 0.91 | 2.32 | 2.11 | loss | loss |
| rep-d9 | one_shot |  |  | first | stim | 0.155 ms | 0.162 ms | 1.04 | 3.50 | 3.64 | loss | loss |
| rep-d9 | one_shot_again |  |  | first | stim | 0.147 ms | 0.143 ms | 0.97 | 3.25 | 3.15 | loss | loss |
| rot-d11 | decode | 1 |  | first | pymatching | 4,680,617.0 ns | 4,765,385.0 ns | 1.02 | 1.56 | 1.59 | loss | loss |
| rot-d11 | decode | 1024 |  | first | pymatching | 13,116.7 ns | 13,740.4 ns | 1.05 | 1.54 | 1.61 | loss | loss |
| rot-d11 | decoder_setup |  |  | first | pymatching | 3.82 ms | 3.68 ms | 0.96 | 0.16 | 0.15 | win | win |
| rot-d11 | dem_sample | 1024 | default | first | xtim | 734.4 ns | 719.3 ns | 0.98 | 1.51 | 1.48 | loss | loss |
| rot-d11 | dem_sample | 65536 | default | first | xtim | 439.9 ns | 486.5 ns | 1.11 | 1.87 | 2.07 | loss | loss |
| rot-d11 | dem_setup |  |  | first | stim | 0.998 ms | 0.973 ms | 0.98 | 0.23 | 0.23 | win | win |
| rot-d11 | frame_sample | 1 | default | first | stim | 5,248,123.0 ns | 5,782,471.0 ns | 1.10 | 11.61 | 12.77 | loss | loss |
| rot-d11 | frame_sample | 1 | default | first | xtim | 5,248,123.0 ns | 5,782,471.0 ns | 1.10 | 5.39 | 5.96 | loss | loss |
| rot-d11 | frame_sample | 1 | packed | first | stim | 5,634,976.0 ns | 5,370,983.5 ns | 0.95 | 11.45 | 10.92 | loss | loss |
| rot-d11 | frame_sample | 1 | packed | first | xtim | 5,634,976.0 ns | 5,370,983.5 ns | 0.95 | 5.80 | 5.53 | loss | loss |
| rot-d11 | frame_sample | 1024 | default | first | stim | 11,469.3 ns | 11,381.2 ns | 0.99 | 2.74 | 2.72 | loss | loss |
| rot-d11 | frame_sample | 1024 | default | first | xtim | 11,469.3 ns | 11,381.2 ns | 0.99 | 8.07 | 8.02 | loss | loss |
| rot-d11 | frame_sample | 1024 | packed | first | stim | 10,973.5 ns | 11,815.1 ns | 1.08 | 2.62 | 2.83 | loss | loss |
| rot-d11 | frame_sample | 1024 | packed | first | xtim | 10,973.5 ns | 11,815.1 ns | 1.08 | 7.73 | 8.32 | loss | loss |
| rot-d11 | frame_sample | 65536 | default | first | xtim | 740.7 ns | 729.8 ns | 0.99 | 1.55 | 1.53 | loss | loss |
| rot-d11 | frame_setup |  |  | first | stim | 5.28 ms | 5.53 ms | 1.05 | 8.37 | 8.77 | loss | loss |
| rot-d11 | measure_sample | 1 | default | first | stim | 4,757,686.5 ns | 4,688,750.0 ns | 0.99 | 8.98 | 8.86 | loss | loss |
| rot-d11 | measure_sample | 1 | packed | first | stim | 4,687,009.0 ns | 4,803,531.5 ns | 1.02 | 8.79 | 9.01 | loss | loss |
| rot-d11 | measure_sample | 1024 | default | first | stim | 7,930.6 ns | 8,276.7 ns | 1.04 | 1.81 | 1.89 | loss | loss |
| rot-d11 | measure_sample | 1024 | packed | first | stim | 7,591.8 ns | 7,564.0 ns | 1.00 | 1.73 | 1.73 | loss | loss |
| rot-d11 | script |  |  | first | pymatching | 421 ms | 431 ms | 1.02 | 0.81 | 0.83 | win | win |
| rot-d11-biased | decode | 1 |  | first | pymatching | 5,344,336.0 ns | 5,158,238.5 ns | 0.97 | 1.89 | 1.83 | loss | loss |
| rot-d11-biased | decode | 1024 |  | first | pymatching | 15,586.7 ns | 15,509.6 ns | 1.00 | 1.57 | 1.56 | loss | loss |
| rot-d11-biased | decoder_setup |  |  | first | pymatching | 4.42 ms | 4.33 ms | 0.98 | 0.34 | 0.34 | win | win |
| rot-d11-biased | dem_sample | 1024 | default | first | xtim | 1,042.5 ns | 981.9 ns | 0.94 | 2.07 | 1.95 | loss | loss |
| rot-d11-biased | dem_sample | 65536 | default | first | xtim | 850.3 ns | 815.5 ns | 0.96 | 2.95 | 2.82 | loss | loss |
| rot-d11-biased | dem_setup |  |  | first | stim | 1.33 ms | 1.32 ms | 0.99 | 0.49 | 0.49 | win | win |
| rot-d11-biased | frame_sample | 1 | default | first | stim | 6,275,960.0 ns | 6,326,178.5 ns | 1.01 | 2.80 | 2.82 | loss | loss |
| rot-d11-biased | frame_sample | 1 | default | first | xtim | 6,275,960.0 ns | 6,326,178.5 ns | 1.01 | 3.53 | 3.56 | loss | loss |
| rot-d11-biased | frame_sample | 1 | packed | first | stim | 7,063,108.5 ns | 6,358,674.0 ns | 0.90 | 3.14 | 2.83 | loss | loss |
| rot-d11-biased | frame_sample | 1 | packed | first | xtim | 7,063,108.5 ns | 6,358,674.0 ns | 0.90 | 3.99 | 3.57 | loss | loss |
| rot-d11-biased | frame_sample | 1024 | default | first | stim | 14,461.0 ns | 14,204.1 ns | 0.98 | 2.26 | 2.22 | loss | loss |
| rot-d11-biased | frame_sample | 1024 | default | first | xtim | 14,461.0 ns | 14,204.1 ns | 0.98 | 6.99 | 6.87 | loss | loss |
| rot-d11-biased | frame_sample | 1024 | packed | first | stim | 14,577.8 ns | 14,061.6 ns | 0.96 | 2.28 | 2.20 | loss | loss |
| rot-d11-biased | frame_sample | 1024 | packed | first | xtim | 14,577.8 ns | 14,061.6 ns | 0.96 | 7.05 | 6.80 | loss | loss |
| rot-d11-biased | frame_sample | 65536 | default | first | xtim | 866.6 ns | 824.4 ns | 0.95 | 1.61 | 1.53 | loss | loss |
| rot-d11-biased | frame_sample | 65536 | packed | first | xtim | 591.7 ns | 596.7 ns | 1.01 | 1.10 | 1.11 | loss | loss |
| rot-d11-biased | frame_setup |  |  | first | stim | 6.51 ms | 6.4 ms | 0.98 | 2.75 | 2.70 | loss | loss |
| rot-d11-biased | measure_sample | 1 | default | first | stim | 5,614,534.5 ns | 5,609,684.5 ns | 1.00 | 2.60 | 2.60 | loss | loss |
| rot-d11-biased | measure_sample | 1 | packed | first | stim | 5,607,743.0 ns | 5,526,229.5 ns | 0.99 | 2.60 | 2.56 | loss | loss |
| rot-d11-biased | measure_sample | 1024 | default | first | stim | 9,430.6 ns | 9,523.6 ns | 1.01 | 1.46 | 1.48 | loss | loss |
| rot-d11-biased | measure_sample | 1024 | packed | first | stim | 8,651.8 ns | 8,675.9 ns | 1.00 | 1.34 | 1.35 | loss | loss |
| rot-d11-biased | one_shot |  |  | first | stim | 0.462 ms | 0.466 ms | 1.01 | 0.87 | 0.88 | win | win |
| rot-d11-p0.01 | decode | 1 |  | first | pymatching | 5,074,815.0 ns | 5,257,811.0 ns | 1.04 | 1.59 | 1.65 | loss | loss |
| rot-d11-p0.01 | decoder_setup |  |  | first | pymatching | 3.92 ms | 3.85 ms | 0.98 | 0.16 | 0.15 | win | win |
| rot-d11-p0.01 | frame_sample | 1 | default | first | stim | 5,549,679.0 ns | 5,558,800.0 ns | 1.00 | 11.73 | 11.75 | loss | loss |
| rot-d11-p0.01 | frame_sample | 1 | packed | first | stim | 5,514,124.5 ns | 5,780,346.0 ns | 1.05 | 11.42 | 11.97 | loss | loss |
| rot-d11-p0.01 | frame_sample | 1024 | default | first | stim | 13,767.3 ns | 14,118.6 ns | 1.03 | 1.90 | 1.95 | loss | loss |
| rot-d11-p0.01 | frame_sample | 1024 | default | first | xtim | 13,767.3 ns | 14,118.6 ns | 1.03 | 1.56 | 1.60 | loss | loss |
| rot-d11-p0.01 | frame_sample | 1024 | packed | first | stim | 13,970.2 ns | 13,584.8 ns | 0.97 | 1.93 | 1.88 | loss | loss |
| rot-d11-p0.01 | frame_sample | 1024 | packed | first | xtim | 13,970.2 ns | 13,584.8 ns | 0.97 | 1.59 | 1.54 | loss | loss |
| rot-d11-p0.01 | frame_setup |  |  | first | stim | 5.53 ms | 5.6 ms | 1.01 | 8.54 | 8.65 | loss | loss |
| rot-d11-p0.01 | measure_sample | 1 | default | first | stim | 4,874,835.0 ns | 4,813,558.5 ns | 0.99 | 9.47 | 9.36 | loss | loss |
| rot-d11-p0.01 | measure_sample | 1 | packed | first | stim | 4,798,794.0 ns | 5,041,442.0 ns | 1.05 | 9.32 | 9.78 | loss | loss |
| rot-d11-p0.01 | measure_sample | 1024 | default | first | stim | 11,539.4 ns | 11,973.4 ns | 1.04 | 1.49 | 1.55 | loss | loss |
| rot-d11-p0.01 | measure_sample | 1024 | packed | first | stim | 10,533.7 ns | 10,687.8 ns | 1.01 | 1.36 | 1.38 | loss | loss |
| rot-d21 | decode | 1 |  | first | pymatching | 43,718,163.0 ns | 42,787,811.5 ns | 0.98 | 1.57 | 1.53 | loss | loss |
| rot-d21 | decode | 1024 |  | first | pymatching | 124,547.4 ns | 124,681.7 ns | 1.00 | 1.63 | 1.63 | loss | loss |
| rot-d21 | decoder_setup |  |  | first | pymatching | 29.9 ms | 29.3 ms | 0.98 | 0.15 | 0.15 | win | win |
| rot-d21 | dem_sample | 1024 | default | first | xtim | 5,027.1 ns | 4,946.7 ns | 0.98 | 1.96 | 1.93 | loss | loss |
| rot-d21 | dem_sample | 65536 | default | first | xtim | 3,523.1 ns | 3,528.3 ns | 1.00 | 1.71 | 1.71 | loss | loss |
| rot-d21 | frame_sample | 1 | default | first | stim | 26,181,239.0 ns | 27,498,908.0 ns | 1.05 | 23.02 | 24.18 | loss | loss |
| rot-d21 | frame_sample | 1 | packed | first | stim | 26,671,360.0 ns | 29,471,171.5 ns | 1.10 | 22.33 | 24.63 | loss | loss |
| rot-d21 | frame_sample | 1024 | default | first | xtim | 71,075.7 ns | 72,082.1 ns | 1.01 | 5.73 | 5.81 | loss | loss |
| rot-d21 | frame_sample | 1024 | packed | first | xtim | 70,922.3 ns | 72,755.3 ns | 1.03 | 5.72 | 5.86 | loss | loss |
| rot-d21 | frame_setup |  |  | first | stim | 25.4 ms | 24.8 ms | 0.98 | 14.23 | 13.92 | loss | loss |
| rot-d21 | measure_sample | 1 | default | first | stim | 24,436,628.0 ns | 24,917,264.0 ns | 1.02 | 20.23 | 20.63 | loss | loss |
| rot-d21 | measure_sample | 1 | packed | first | stim | 23,932,602.0 ns | 24,892,637.5 ns | 1.04 | 17.20 | 17.90 | loss | loss |
| rot-d21 | measure_sample | 1024 | default | first | stim | 52,630.8 ns | 53,992.6 ns | 1.03 | 1.92 | 1.97 | loss | loss |
| rot-d21 | measure_sample | 1024 | packed | first | stim | 39,432.0 ns | 40,834.7 ns | 1.04 | 1.44 | 1.49 | loss | loss |
| rot-d21 | script |  |  | first | pymatching | 535 ms | 528 ms | 0.99 | 0.36 | 0.36 | win | win |
| rot-d3 | build |  |  | first | stim | 0.526 ms | 0.496 ms | 0.94 | 2.48 | 2.33 | loss | loss |
| rot-d3 | build |  |  | first | xtim | 0.526 ms | 0.496 ms | 0.94 | 1.52 | 1.43 | loss | loss |
| rot-d3 | decode | 1 |  | first | pymatching | 190,918.5 ns | 185,772.5 ns | 0.97 | 0.92 | 0.90 | win | tie |
| rot-d3 | decode | 1024 |  | first | pymatching | 300.6 ns | 294.0 ns | 0.98 | 1.04 | 1.02 | loss | tie |
| rot-d3 | decoder_setup |  |  | first | pymatching | 0.191 ms | 0.198 ms | 1.04 | 0.51 | 0.53 | win | win |
| rot-d3 | dem_sample | 65536 | default | first | xtim | 14.5 ns | 14.9 ns | 1.03 | 1.43 | 1.47 | loss | loss |
| rot-d3 | dem_setup |  |  | first | stim | 0.182 ms | 0.187 ms | 1.03 | 0.48 | 0.50 | win | win |
| rot-d3 | dem_setup |  |  | first | xtim | 0.182 ms | 0.187 ms | 1.03 | 0.53 | 0.55 | win | win |
| rot-d3 | frame_sample | 1 | default | first | stim | 1,607,547.5 ns | 1,523,025.0 ns | 0.95 | 4.06 | 3.84 | loss | loss |
| rot-d3 | frame_sample | 1 | default | first | xtim | 1,607,547.5 ns | 1,523,025.0 ns | 0.95 | 8.94 | 8.47 | loss | loss |
| rot-d3 | frame_sample | 1 | packed | first | stim | 1,615,999.0 ns | 1,693,984.5 ns | 1.05 | 4.08 | 4.27 | loss | loss |
| rot-d3 | frame_sample | 1 | packed | first | xtim | 1,615,999.0 ns | 1,693,984.5 ns | 1.05 | 8.98 | 9.43 | loss | loss |
| rot-d3 | frame_sample | 1024 | default | first | stim | 1,941.4 ns | 1,927.7 ns | 0.99 | 4.31 | 4.28 | loss | loss |
| rot-d3 | frame_sample | 1024 | default | first | xtim | 1,941.4 ns | 1,927.7 ns | 0.99 | 7.13 | 7.06 | loss | loss |
| rot-d3 | frame_sample | 1024 | packed | first | stim | 1,889.2 ns | 1,947.5 ns | 1.03 | 4.11 | 4.23 | loss | loss |
| rot-d3 | frame_sample | 1024 | packed | first | xtim | 1,889.2 ns | 1,947.5 ns | 1.03 | 6.94 | 7.13 | loss | loss |
| rot-d3 | frame_sample | 65536 | default | first | stim | 45.6 ns | 46.6 ns | 1.02 | 0.46 | 0.47 | win | win |
| rot-d3 | frame_sample | 65536 | default | first | xtim | 45.6 ns | 46.6 ns | 1.02 | 1.89 | 1.93 | loss | loss |
| rot-d3 | frame_sample | 65536 | packed | first | stim | 40.1 ns | 39.8 ns | 0.99 | 0.37 | 0.36 | win | win |
| rot-d3 | frame_sample | 65536 | packed | first | xtim | 40.1 ns | 39.8 ns | 0.99 | 1.67 | 1.65 | loss | loss |
| rot-d3 | frame_setup |  |  | first | stim | 1.56 ms | 1.51 ms | 0.97 | 3.96 | 3.83 | loss | loss |
| rot-d3 | measure_sample | 1 | default | first | stim | 986,759.5 ns | 1,077,712.5 ns | 1.09 | 2.66 | 2.90 | loss | loss |
| rot-d3 | measure_sample | 1 | packed | first | stim | 1,041,396.5 ns | 1,068,878.0 ns | 1.03 | 2.75 | 2.82 | loss | loss |
| rot-d3 | measure_sample | 1024 | default | first | stim | 2,037.6 ns | 2,135.7 ns | 1.05 | 4.42 | 4.64 | loss | loss |
| rot-d3 | measure_sample | 1024 | packed | first | stim | 2,015.6 ns | 2,233.6 ns | 1.11 | 4.00 | 4.44 | loss | loss |
| rot-d3 | measure_sample | 65536 | default | first | stim | 78.6 ns | 80.7 ns | 1.03 | 0.68 | 0.70 | win | win |
| rot-d3 | measure_sample | 65536 | packed | first | stim | 65.8 ns | 69.5 ns | 1.06 | 0.51 | 0.54 | win | win |
| rot-d3 | one_shot |  |  | first | stim | 0.168 ms | 0.159 ms | 0.94 | 2.72 | 2.56 | loss | loss |
| rot-d3 | one_shot_again |  |  | first | stim | 0.15 ms | 0.145 ms | 0.96 | 2.93 | 2.82 | loss | loss |
| rot-d3 | script |  |  | first | pymatching | 384 ms | 381 ms | 0.99 | 1.08 | 1.07 | loss | loss |
| rot-d5 | build |  |  | first | stim | 0.8 ms | 0.675 ms | 0.84 | 1.67 | 1.41 | loss | loss |
| rot-d5 | decode | 1 |  | first | pymatching | 504,319.5 ns | 502,074.5 ns | 1.00 | 1.18 | 1.17 | loss | loss |
| rot-d5 | decode | 1024 |  | first | pymatching | 1,090.1 ns | 1,160.4 ns | 1.06 | 1.22 | 1.30 | loss | loss |
| rot-d5 | decoder_setup |  |  | first | pymatching | 0.579 ms | 0.557 ms | 0.96 | 0.28 | 0.27 | win | win |
| rot-d5 | dem_sample | 65536 | default | first | xtim | 47.3 ns | 47.3 ns | 1.00 | 1.92 | 1.92 | loss | loss |
| rot-d5 | dem_setup |  |  | first | stim | 0.223 ms | 0.225 ms | 1.01 | 0.30 | 0.31 | win | win |
| rot-d5 | dem_setup |  |  | first | xtim | 0.223 ms | 0.225 ms | 1.01 | 0.27 | 0.28 | win | win |
| rot-d5 | frame_sample | 1 | default | first | stim | 2,003,979.0 ns | 2,162,251.0 ns | 1.08 | 5.64 | 6.08 | loss | loss |
| rot-d5 | frame_sample | 1 | default | first | xtim | 2,003,979.0 ns | 2,162,251.0 ns | 1.08 | 9.47 | 10.22 | loss | loss |
| rot-d5 | frame_sample | 1 | packed | first | stim | 2,015,387.5 ns | 2,101,756.0 ns | 1.04 | 5.45 | 5.68 | loss | loss |
| rot-d5 | frame_sample | 1 | packed | first | xtim | 2,015,387.5 ns | 2,101,756.0 ns | 1.04 | 9.52 | 9.93 | loss | loss |
| rot-d5 | frame_sample | 1024 | default | first | stim | 2,756.3 ns | 2,878.6 ns | 1.04 | 3.80 | 3.97 | loss | loss |
| rot-d5 | frame_sample | 1024 | default | first | xtim | 2,756.3 ns | 2,878.6 ns | 1.04 | 7.68 | 8.01 | loss | loss |
| rot-d5 | frame_sample | 1024 | packed | first | stim | 2,648.0 ns | 2,718.7 ns | 1.03 | 3.65 | 3.75 | loss | loss |
| rot-d5 | frame_sample | 1024 | packed | first | xtim | 2,648.0 ns | 2,718.7 ns | 1.03 | 7.40 | 7.57 | loss | loss |
| rot-d5 | frame_sample | 65536 | default | first | xtim | 97.7 ns | 100.9 ns | 1.03 | 1.88 | 1.94 | loss | loss |
| rot-d5 | frame_sample | 65536 | packed | first | xtim | 76.7 ns | 78.6 ns | 1.02 | 1.47 | 1.51 | loss | loss |
| rot-d5 | frame_setup |  |  | first | stim | 2.01 ms | 2 ms | 0.99 | 4.97 | 4.94 | loss | loss |
| rot-d5 | measure_sample | 1 | default | first | stim | 1,570,533.5 ns | 1,484,837.5 ns | 0.95 | 4.33 | 4.07 | loss | loss |
| rot-d5 | measure_sample | 1 | packed | first | stim | 1,524,536.5 ns | 1,494,845.0 ns | 0.98 | 3.99 | 3.91 | loss | loss |
| rot-d5 | measure_sample | 1024 | default | first | stim | 2,893.3 ns | 2,760.3 ns | 0.95 | 3.49 | 3.32 | loss | loss |
| rot-d5 | measure_sample | 1024 | packed | first | stim | 2,872.6 ns | 2,686.3 ns | 0.94 | 3.46 | 3.23 | loss | loss |
| rot-d5 | one_shot |  |  | first | stim | 0.164 ms | 0.173 ms | 1.05 | 2.17 | 2.28 | loss | loss |
| rot-d5 | one_shot_again |  |  | first | stim | 0.146 ms | 0.142 ms | 0.97 | 1.86 | 1.81 | loss | loss |
| fresh-rot-d11 | frame_sample | 1 | default | warm | stim | 472,334.9 ns | 481,477.9 ns | 1.02 | 5.80 | 5.91 | loss | loss |
| fresh-rot-d11 | frame_sample | 1 | packed | warm | stim | 295,770.2 ns | 301,900.2 ns | 1.02 | 3.54 | 3.62 | loss | loss |
| fresh-rot-d11 | frame_sample | 1024 | default | warm | xtim | 1,112.3 ns | 1,170.2 ns | 1.05 | 0.93 | 0.98 | win | tie |
| fresh-rot-d11 | frame_sample | 1024 | packed | warm | xtim | 1,137.6 ns | 1,143.8 ns | 1.01 | 0.95 | 0.96 | win | tie |
| fresh-rot-d11 | frame_sample | 1048576 | default | warm | xtim | 628.7 ns | 703.0 ns | 1.12 | 1.11 | 1.24 | loss | loss |
| fresh-rot-d11 | frame_sample | 64 | default | warm | stim | 8,043.3 ns | 8,381.4 ns | 1.04 | 1.85 | 1.93 | loss | loss |
| fresh-rot-d11 | frame_sample | 64 | packed | warm | stim | 7,987.8 ns | 7,925.6 ns | 0.99 | 1.61 | 1.60 | loss | loss |
| fresh-rot-d11 | frame_setup |  |  | warm | stim | 2.97 ms | 3 ms | 1.01 | 14.79 | 14.93 | loss | loss |
| fresh-rot-d11 | measure_sample | 1 | default | warm | stim | 285,102.0 ns | 284,206.8 ns | 1.00 | 2.24 | 2.23 | loss | loss |
| fresh-rot-d11 | measure_sample | 1 | packed | warm | stim | 288,349.8 ns | 288,800.9 ns | 1.00 | 2.26 | 2.26 | loss | loss |
| fresh-rot-d11 | measure_sample | 64 | default | warm | stim | 7,125.6 ns | 6,894.5 ns | 0.97 | 1.32 | 1.27 | loss | loss |
| fresh-rot-d11 | measure_sample | 64 | packed | warm | stim | 7,173.9 ns | 6,926.3 ns | 0.97 | 1.26 | 1.22 | loss | loss |
| fresh-rot-d5 | frame_sample | 1 | default | warm | stim | 112,918.5 ns | 117,904.5 ns | 1.04 | 9.03 | 9.43 | loss | loss |
| fresh-rot-d5 | frame_sample | 1 | default | warm | xtim | 112,918.5 ns | 117,904.5 ns | 1.04 | 1.59 | 1.66 | loss | loss |
| fresh-rot-d5 | frame_sample | 1 | packed | warm | stim | 109,161.5 ns | 113,303.8 ns | 1.04 | 8.69 | 9.02 | loss | loss |
| fresh-rot-d5 | frame_sample | 1 | packed | warm | xtim | 109,161.5 ns | 113,303.8 ns | 1.04 | 1.54 | 1.60 | loss | loss |
| fresh-rot-d5 | frame_sample | 1024 | default | warm | xtim | 173.8 ns | 177.0 ns | 1.02 | 1.58 | 1.61 | loss | loss |
| fresh-rot-d5 | frame_sample | 1024 | packed | warm | xtim | 178.5 ns | 182.6 ns | 1.02 | 1.62 | 1.66 | loss | loss |
| fresh-rot-d5 | frame_sample | 64 | default | warm | stim | 1,882.4 ns | 1,843.1 ns | 0.98 | 3.76 | 3.68 | loss | loss |
| fresh-rot-d5 | frame_sample | 64 | default | warm | xtim | 1,882.4 ns | 1,843.1 ns | 0.98 | 1.63 | 1.60 | loss | loss |
| fresh-rot-d5 | frame_sample | 64 | packed | warm | stim | 1,865.7 ns | 1,935.9 ns | 1.04 | 3.45 | 3.58 | loss | loss |
| fresh-rot-d5 | frame_sample | 64 | packed | warm | xtim | 1,865.7 ns | 1,935.9 ns | 1.04 | 1.62 | 1.68 | loss | loss |
| fresh-rot-d5 | frame_sample | 65536 | default | warm | xtim | 45.7 ns | 46.1 ns | 1.01 | 0.92 | 0.93 | win | win |
| fresh-rot-d5 | frame_setup |  |  | warm | stim | 0.446 ms | 0.455 ms | 1.02 | 17.75 | 18.11 | loss | loss |
| fresh-rot-d5 | measure_sample | 1 | default | warm | stim | 103,624.1 ns | 103,857.1 ns | 1.00 | 6.40 | 6.42 | loss | loss |
| fresh-rot-d5 | measure_sample | 1 | packed | warm | stim | 104,873.5 ns | 105,663.9 ns | 1.01 | 6.45 | 6.50 | loss | loss |
| fresh-rot-d5 | measure_sample | 64 | default | warm | stim | 1,851.5 ns | 1,861.4 ns | 1.01 | 2.95 | 2.97 | loss | loss |
| fresh-rot-d5 | measure_sample | 64 | packed | warm | stim | 1,848.7 ns | 1,850.7 ns | 1.00 | 2.77 | 2.78 | loss | loss |
| rep-d81 | decode | 1 |  | warm | pymatching | 24,274.5 ns | 21,211.0 ns | 0.87 | 1.50 | 1.31 | loss | loss |
| rep-d81 | dem_sample | grown | default | warm | xtim | 1,848.6 ns | 1,770.9 ns | 0.96 | 2.76 | 2.65 | loss | loss |
| rep-d81 | dem_sample | grown | packed | warm | xtim | 623.6 ns | 616.4 ns | 0.99 | 0.93 | 0.92 | tie | tie |
| rep-d81 | dem_sample | 1024 | default | warm | xtim | 1,672.3 ns | 1,676.0 ns | 1.00 | 3.20 | 3.21 | loss | loss |
| rep-d81 | dem_sample | 1024 | packed | warm | xtim | 1,077.8 ns | 1,078.5 ns | 1.00 | 2.06 | 2.06 | loss | loss |
| rep-d81 | dem_sample | 1048576 | default | warm | stim | - | - | - | - | - | failed | failed (too large: 6.9 GB, over 2.0 GB, packed output runs here) |
| rep-d81 | dem_sample | 1048576 | default | warm | xtim | - | - | - | - | - | failed | failed (too large: 6.9 GB, over 2.0 GB, packed output runs here) |
| rep-d81 | dem_sample | 65536 | default | warm | xtim | 1,760.6 ns | 1,774.7 ns | 1.01 | 2.60 | 2.63 | loss | loss |
| rep-d81 | dem_sample | 65536 | packed | warm | xtim | 622.4 ns | 633.6 ns | 1.02 | 0.92 | 0.94 | win | win |
| rep-d81 | frame_sample | grown | default | warm | xtim | 1,077.8 ns | 1,102.8 ns | 1.02 | 1.02 | 1.04 | tie | loss |
| rep-d81 | frame_sample | 1 | default | warm | stim | 959,195.9 ns | 955,465.2 ns | 1.00 | 3.39 | 3.38 | loss | loss |
| rep-d81 | frame_sample | 1 | packed | warm | stim | 550,869.0 ns | 549,475.5 ns | 1.00 | 1.95 | 1.94 | loss | loss |
| rep-d81 | frame_sample | 1024 | default | warm | xtim | 2,574.4 ns | 2,508.1 ns | 0.97 | 1.16 | 1.13 | loss | loss |
| rep-d81 | frame_sample | 1024 | packed | warm | xtim | 2,243.2 ns | 2,277.8 ns | 1.02 | 1.01 | 1.02 | tie | tie |
| rep-d81 | frame_sample | 1048576 | default | warm | stim | - | - | - | - | - | failed | failed (too large: 6.9 GB, over 2.0 GB, packed output runs here) |
| rep-d81 | frame_sample | 1048576 | default | warm | xtim | - | - | - | - | - | failed | failed (too large: 6.9 GB, over 2.0 GB, packed output runs here) |
| rep-d81 | frame_sample | 64 | default | warm | stim | 16,646.0 ns | 16,658.4 ns | 1.00 | 0.92 | 0.92 | win | win |
| rep-d81 | frame_sample | 65536 | default | warm | xtim | 1,068.0 ns | 1,086.7 ns | 1.02 | 0.94 | 0.96 | win | win |
| rep-d81 | frame_setup |  |  | warm | stim | 7.48 ms | 7.41 ms | 0.99 | 10.03 | 9.93 | loss | loss |
| rep-d81 | measure_sample | 1 | default | warm | stim | 511,466.9 ns | 503,002.6 ns | 0.98 | 1.16 | 1.14 | loss | loss |
| rep-d81 | measure_sample | 1 | packed | warm | stim | 509,927.8 ns | 510,100.9 ns | 1.00 | 1.15 | 1.15 | loss | loss |
| rep-d81 | measure_sample | 1048576 | default | warm | stim | - | - | - | - | - | failed | failed (too large: 6.9 GB, over 2.0 GB, packed output runs here) |
| rep-d9 | decode | 1 |  | warm | pymatching | 9,247.5 ns | 8,988.9 ns | 0.97 | 4.01 | 3.89 | loss | loss |
| rep-d9 | decode | 64 |  | warm | pymatching | 146.4 ns | 143.8 ns | 0.98 | 0.88 | 0.86 | win | win |
| rep-d9 | dem_sample | grown | default | warm | xtim | 18.5 ns | 16.9 ns | 0.91 | 2.18 | 1.98 | loss | loss |
| rep-d9 | dem_sample | 1024 | default | warm | xtim | 21.2 ns | 20.8 ns | 0.98 | 2.09 | 2.05 | loss | loss |
| rep-d9 | dem_sample | 1024 | packed | warm | xtim | 19.0 ns | 18.2 ns | 0.96 | 1.87 | 1.79 | loss | loss |
| rep-d9 | dem_sample | 1048576 | default | warm | xtim | 18.2 ns | 16.2 ns | 0.89 | 2.14 | 1.90 | loss | loss |
| rep-d9 | dem_sample | 65536 | default | warm | xtim | 11.4 ns | 11.2 ns | 0.98 | 1.37 | 1.34 | loss | loss |
| rep-d9 | dem_setup |  |  | warm | stim | 0.0307 ms | 0.0325 ms | 1.06 | 1.12 | 1.18 | loss | loss |
| rep-d9 | frame_sample | 1 | default | warm | stim | 62,271.6 ns | 63,447.1 ns | 1.02 | 6.93 | 7.06 | loss | loss |
| rep-d9 | frame_sample | 1 | default | warm | xtim | 62,271.6 ns | 63,447.1 ns | 1.02 | 3.17 | 3.23 | loss | loss |
| rep-d9 | frame_sample | 1 | packed | warm | stim | 64,790.2 ns | 66,793.5 ns | 1.03 | 7.19 | 7.41 | loss | loss |
| rep-d9 | frame_sample | 1 | packed | warm | xtim | 64,790.2 ns | 66,793.5 ns | 1.03 | 3.29 | 3.40 | loss | loss |
| rep-d9 | frame_sample | 1024 | default | warm | xtim | 83.7 ns | 84.5 ns | 1.01 | 1.98 | 2.00 | loss | loss |
| rep-d9 | frame_sample | 1024 | packed | warm | xtim | 80.9 ns | 82.2 ns | 1.02 | 1.91 | 1.94 | loss | loss |
| rep-d9 | frame_sample | 64 | default | warm | stim | 1,018.4 ns | 991.6 ns | 0.97 | 3.07 | 2.99 | loss | loss |
| rep-d9 | frame_sample | 64 | default | warm | xtim | 1,018.4 ns | 991.6 ns | 0.97 | 2.97 | 2.90 | loss | loss |
| rep-d9 | frame_sample | 64 | packed | warm | stim | 980.0 ns | 1,042.5 ns | 1.06 | 2.70 | 2.87 | loss | loss |
| rep-d9 | frame_sample | 64 | packed | warm | xtim | 980.0 ns | 1,042.5 ns | 1.06 | 2.86 | 3.04 | loss | loss |
| rep-d9 | frame_setup |  |  | warm | stim | 0.28 ms | 0.286 ms | 1.02 | 15.85 | 16.20 | loss | loss |
| rep-d9 | measure_sample | 1 | default | warm | stim | 56,026.3 ns | 58,384.9 ns | 1.04 | 5.35 | 5.58 | loss | loss |
| rep-d9 | measure_sample | 1 | packed | warm | stim | 57,236.6 ns | 59,841.0 ns | 1.05 | 5.40 | 5.64 | loss | loss |
| rep-d9 | measure_sample | 64 | default | warm | stim | 939.3 ns | 975.2 ns | 1.04 | 2.61 | 2.71 | loss | loss |
| rep-d9 | measure_sample | 64 | packed | warm | stim | 918.9 ns | 956.2 ns | 1.04 | 2.18 | 2.26 | loss | loss |
| rep-d9 | one_shot |  |  | warm | stim | 0.0166 ms | 0.0169 ms | 1.02 | 1.01 | 1.03 | tie | tie |
| rot-d11 | decode | 1 |  | warm | pymatching | 13,928.1 ns | 13,797.4 ns | 0.99 | 1.53 | 1.52 | loss | loss |
| rot-d11 | dem_sample | grown | default | warm | xtim | 425.3 ns | 419.6 ns | 0.99 | 2.15 | 2.12 | loss | loss |
| rot-d11 | dem_sample | grown | packed | warm | xtim | 179.5 ns | 185.7 ns | 1.03 | 0.91 | 0.94 | win | win |
| rot-d11 | dem_sample | 1024 | default | warm | xtim | 465.5 ns | 484.5 ns | 1.04 | 2.54 | 2.64 | loss | loss |
| rot-d11 | dem_sample | 1024 | packed | warm | xtim | 346.8 ns | 363.2 ns | 1.05 | 1.89 | 1.98 | loss | loss |
| rot-d11 | dem_sample | 1048576 | default | warm | xtim | 423.4 ns | 413.9 ns | 0.98 | 1.97 | 1.92 | loss | loss |
| rot-d11 | dem_sample | 65536 | default | warm | xtim | 410.2 ns | 399.7 ns | 0.97 | 2.13 | 2.07 | loss | loss |
| rot-d11 | frame_sample | 1 | default | warm | stim | 367,034.4 ns | 369,663.4 ns | 1.01 | 4.93 | 4.97 | loss | loss |
| rot-d11 | frame_sample | 1 | packed | warm | stim | 255,793.0 ns | 256,724.7 ns | 1.00 | 3.44 | 3.45 | loss | loss |
| rot-d11 | frame_sample | 1024 | default | warm | xtim | 884.0 ns | 894.1 ns | 1.01 | 1.03 | 1.04 | tie | loss |
| rot-d11 | frame_sample | 1024 | packed | warm | xtim | 814.7 ns | 854.0 ns | 1.05 | 0.95 | 1.00 | win | tie |
| rot-d11 | frame_sample | 1048576 | default | warm | xtim | 545.4 ns | 543.4 ns | 1.00 | 1.23 | 1.22 | loss | loss |
| rot-d11 | frame_sample | 64 | default | warm | stim | 6,132.6 ns | 6,075.8 ns | 0.99 | 1.39 | 1.38 | loss | loss |
| rot-d11 | frame_sample | 64 | packed | warm | stim | 6,060.4 ns | 6,281.5 ns | 1.04 | 1.37 | 1.42 | loss | loss |
| rot-d11 | frame_setup |  |  | warm | stim | 2.39 ms | 2.31 ms | 0.97 | 12.41 | 12.02 | loss | loss |
| rot-d11 | measure_sample | 1 | default | warm | stim | 243,716.0 ns | 246,766.7 ns | 1.01 | 1.90 | 1.93 | loss | loss |
| rot-d11 | measure_sample | 1 | packed | warm | stim | 247,145.0 ns | 250,360.2 ns | 1.01 | 1.93 | 1.95 | loss | loss |
| rot-d11 | measure_sample | 64 | default | warm | stim | 5,627.4 ns | 5,682.0 ns | 1.01 | 1.08 | 1.09 | loss | loss |
| rot-d11 | measure_sample | 64 | packed | warm | stim | 5,610.6 ns | 5,665.0 ns | 1.01 | 0.96 | 0.97 | win | tie |
| rot-d11-biased | decode | 1 |  | warm | pymatching | 24,461.0 ns | 23,751.1 ns | 0.97 | 2.34 | 2.28 | loss | loss |
| rot-d11-biased | dem_sample | grown | default | warm | xtim | 821.8 ns | 812.6 ns | 0.99 | 3.24 | 3.21 | loss | loss |
| rot-d11-biased | dem_sample | grown | packed | warm | xtim | 608.1 ns | 593.8 ns | 0.98 | 2.40 | 2.34 | loss | loss |
| rot-d11-biased | dem_sample | 1024 | default | warm | xtim | 704.6 ns | 678.3 ns | 0.96 | 2.99 | 2.88 | loss | loss |
| rot-d11-biased | dem_sample | 1024 | packed | warm | xtim | 578.2 ns | 587.0 ns | 1.02 | 2.45 | 2.49 | loss | loss |
| rot-d11-biased | dem_sample | 1048576 | default | warm | xtim | 854.0 ns | 842.7 ns | 0.99 | 3.20 | 3.15 | loss | loss |
| rot-d11-biased | dem_sample | 1048576 | packed | warm | xtim | 605.7 ns | 590.2 ns | 0.97 | 2.27 | 2.21 | loss | loss |
| rot-d11-biased | dem_sample | 65536 | default | warm | xtim | 804.6 ns | 791.8 ns | 0.98 | 3.24 | 3.19 | loss | loss |
| rot-d11-biased | dem_sample | 65536 | packed | warm | xtim | 594.4 ns | 581.2 ns | 0.98 | 2.39 | 2.34 | loss | loss |
| rot-d11-biased | frame_sample | 1048576 | default | warm | xtim | 629.7 ns | 605.5 ns | 0.96 | 1.20 | 1.16 | loss | loss |
| rot-d11-biased | frame_sample | 1048576 | packed | warm | xtim | 346.7 ns | 359.0 ns | 1.04 | 0.66 | 0.69 | win | win |
| rot-d11-biased | frame_setup |  |  | warm | stim | 2.85 ms | 2.81 ms | 0.99 | 1.44 | 1.43 | loss | loss |
| rot-d11-p0.01 | dem_sample | grown | default | warm | xtim | 1,844.1 ns | 1,885.6 ns | 1.02 | 1.17 | 1.19 | loss | loss |
| rot-d11-p0.01 | dem_sample | grown | packed | warm | xtim | 1,658.6 ns | 1,637.2 ns | 0.99 | 1.05 | 1.04 | loss | tie |
| rot-d11-p0.01 | dem_sample | 1024 | default | warm | xtim | 3,602.6 ns | 3,644.7 ns | 1.01 | 2.26 | 2.28 | loss | loss |
| rot-d11-p0.01 | dem_sample | 1024 | packed | warm | xtim | 3,384.5 ns | 3,338.3 ns | 0.99 | 2.12 | 2.09 | loss | loss |
| rot-d11-p0.01 | dem_sample | 1048576 | default | warm | xtim | 1,910.3 ns | 1,944.1 ns | 1.02 | 1.19 | 1.21 | loss | loss |
| rot-d11-p0.01 | dem_sample | 1048576 | packed | warm | xtim | 1,619.4 ns | 1,636.3 ns | 1.01 | 1.01 | 1.02 | tie | tie |
| rot-d11-p0.01 | dem_sample | 65536 | default | warm | xtim | 1,872.7 ns | 1,896.7 ns | 1.01 | 1.20 | 1.21 | loss | loss |
| rot-d11-p0.01 | dem_sample | 65536 | packed | warm | xtim | 1,644.6 ns | 1,646.2 ns | 1.00 | 1.05 | 1.05 | loss | loss |
| rot-d11-p0.01 | frame_sample | 1 | default | warm | stim | 261,149.8 ns | 257,650.9 ns | 0.99 | 3.33 | 3.28 | loss | loss |
| rot-d11-p0.01 | frame_sample | 1 | packed | warm | stim | 260,434.2 ns | 266,315.0 ns | 1.02 | 3.23 | 3.31 | loss | loss |
| rot-d11-p0.01 | frame_sample | 64 | default | warm | stim | 14,447.4 ns | 14,020.0 ns | 0.97 | 2.05 | 1.99 | loss | loss |
| rot-d11-p0.01 | frame_sample | 64 | packed | warm | stim | 13,112.1 ns | 12,914.4 ns | 0.98 | 1.80 | 1.77 | loss | loss |
| rot-d11-p0.01 | frame_setup |  |  | warm | stim | 2.32 ms | 2.36 ms | 1.01 | 11.68 | 11.86 | loss | loss |
| rot-d11-p0.01 | measure_sample | 1 | default | warm | stim | 256,397.0 ns | 256,577.3 ns | 1.00 | 1.90 | 1.90 | loss | loss |
| rot-d11-p0.01 | measure_sample | 1 | packed | warm | stim | 257,675.1 ns | 258,345.0 ns | 1.00 | 1.78 | 1.78 | loss | loss |
| rot-d11-p0.01 | measure_sample | 64 | default | warm | stim | 12,018.0 ns | 12,355.8 ns | 1.03 | 1.50 | 1.55 | loss | loss |
| rot-d11-p0.01 | measure_sample | 64 | packed | warm | stim | 11,783.8 ns | 11,606.7 ns | 0.98 | 1.29 | 1.27 | loss | loss |
| rot-d21 | dem_sample | grown | default | warm | xtim | 3,752.0 ns | 3,294.0 ns | 0.88 | 1.88 | 1.65 | loss | loss |
| rot-d21 | dem_sample | 1024 | default | warm | xtim | 3,727.6 ns | 3,500.4 ns | 0.94 | 2.05 | 1.92 | loss | loss |
| rot-d21 | dem_sample | 1024 | packed | warm | xtim | 2,587.4 ns | 2,662.6 ns | 1.03 | 1.42 | 1.46 | loss | loss |
| rot-d21 | dem_sample | 1048576 | default | warm | xtim | - | - | - | - | - | failed | failed (too large: 9.7 GB, over 2.0 GB, packed output runs here) |
| rot-d21 | dem_sample | 65536 | default | warm | xtim | 3,577.8 ns | 3,125.3 ns | 0.87 | 1.77 | 1.55 | loss | loss |
| rot-d21 | frame_sample | 1 | default | warm | stim | 2,099,477.1 ns | 2,095,848.1 ns | 1.00 | 4.48 | 4.48 | loss | loss |
| rot-d21 | frame_sample | 1 | packed | warm | stim | 1,101,420.9 ns | 1,084,017.3 ns | 0.98 | 2.35 | 2.32 | loss | loss |
| rot-d21 | frame_sample | 1048576 | default | warm | xtim | - | - | - | - | - | failed | failed (too large: 9.7 GB, over 2.0 GB, packed output runs here) |
| rot-d21 | frame_sample | 64 | default | warm | stim | 35,818.8 ns | 35,261.8 ns | 0.98 | 1.36 | 1.34 | loss | loss |
| rot-d21 | frame_sample | 65536 | default | warm | xtim | 4,107.8 ns | 4,086.6 ns | 0.99 | 0.94 | 0.94 | win | win |
| rot-d21 | frame_setup |  |  | warm | stim | 17.6 ms | 16.9 ms | 0.96 | 14.73 | 14.14 | loss | loss |
| rot-d21 | measure_sample | 1 | default | warm | stim | 1,160,675.6 ns | 1,130,800.8 ns | 0.97 | 1.50 | 1.46 | loss | loss |
| rot-d21 | measure_sample | 1 | packed | warm | stim | 1,162,701.9 ns | 1,135,252.7 ns | 0.98 | 1.50 | 1.46 | loss | loss |
| rot-d21 | measure_sample | 1024 | default | warm | stim | 32,577.7 ns | 32,313.3 ns | 0.99 | 1.14 | 1.13 | loss | loss |
| rot-d21 | measure_sample | 64 | default | warm | stim | 29,891.3 ns | 29,302.9 ns | 0.98 | 0.90 | 0.89 | win | win |
| rot-d3 | decode | 1 |  | warm | pymatching | 8,759.3 ns | 8,726.5 ns | 1.00 | 3.63 | 3.62 | loss | loss |
| rot-d3 | decode | 64 |  | warm | pymatching | 136.8 ns | 136.3 ns | 1.00 | 1.41 | 1.41 | loss | loss |
| rot-d3 | dem_sample | grown | default | warm | xtim | 6.2 ns | 6.2 ns | 0.99 | 0.89 | 0.88 | win | win |
| rot-d3 | dem_sample | 1024 | default | warm | xtim | 14.1 ns | 13.7 ns | 0.97 | 1.58 | 1.53 | loss | loss |
| rot-d3 | dem_sample | 1024 | packed | warm | xtim | 13.9 ns | 14.4 ns | 1.04 | 1.55 | 1.61 | loss | loss |
| rot-d3 | frame_sample | 1 | default | warm | stim | 85,034.4 ns | 89,880.6 ns | 1.06 | 13.70 | 14.49 | loss | loss |
| rot-d3 | frame_sample | 1 | default | warm | xtim | 85,034.4 ns | 89,880.6 ns | 1.06 | 7.09 | 7.49 | loss | loss |
| rot-d3 | frame_sample | 1 | packed | warm | stim | 89,083.3 ns | 90,060.2 ns | 1.01 | 14.35 | 14.51 | loss | loss |
| rot-d3 | frame_sample | 1 | packed | warm | xtim | 89,083.3 ns | 90,060.2 ns | 1.01 | 7.43 | 7.51 | loss | loss |
| rot-d3 | frame_sample | 1024 | default | warm | stim | 100.4 ns | 105.8 ns | 1.05 | 1.46 | 1.54 | loss | loss |
| rot-d3 | frame_sample | 1024 | default | warm | xtim | 100.4 ns | 105.8 ns | 1.05 | 3.32 | 3.50 | loss | loss |
| rot-d3 | frame_sample | 1024 | packed | warm | stim | 99.4 ns | 102.4 ns | 1.03 | 1.22 | 1.26 | loss | loss |
| rot-d3 | frame_sample | 1024 | packed | warm | xtim | 99.4 ns | 102.4 ns | 1.03 | 3.28 | 3.38 | loss | loss |
| rot-d3 | frame_sample | 64 | default | warm | stim | 1,401.0 ns | 1,400.4 ns | 1.00 | 8.65 | 8.65 | loss | loss |
| rot-d3 | frame_sample | 64 | default | warm | xtim | 1,401.0 ns | 1,400.4 ns | 1.00 | 6.63 | 6.63 | loss | loss |
| rot-d3 | frame_sample | 64 | packed | warm | stim | 1,405.7 ns | 1,449.7 ns | 1.03 | 8.24 | 8.50 | loss | loss |
| rot-d3 | frame_sample | 64 | packed | warm | xtim | 1,405.7 ns | 1,449.7 ns | 1.03 | 6.66 | 6.87 | loss | loss |
| rot-d3 | frame_setup |  |  | warm | stim | 0.23 ms | 0.232 ms | 1.01 | 16.65 | 16.84 | loss | loss |
| rot-d3 | measure_sample | 1 | default | warm | stim | 69,899.0 ns | 70,420.9 ns | 1.01 | 10.47 | 10.55 | loss | loss |
| rot-d3 | measure_sample | 1 | packed | warm | stim | 70,289.2 ns | 72,076.0 ns | 1.03 | 10.53 | 10.79 | loss | loss |
| rot-d3 | measure_sample | 1024 | default | warm | stim | 123.7 ns | 128.3 ns | 1.04 | 1.39 | 1.44 | loss | loss |
| rot-d3 | measure_sample | 1024 | packed | warm | stim | 135.1 ns | 132.0 ns | 0.98 | 1.25 | 1.22 | loss | loss |
| rot-d3 | measure_sample | 64 | default | warm | stim | 1,161.7 ns | 1,134.0 ns | 0.98 | 5.99 | 5.84 | loss | loss |
| rot-d3 | measure_sample | 64 | packed | warm | stim | 1,130.8 ns | 1,199.1 ns | 1.06 | 5.37 | 5.69 | loss | loss |
| rot-d3-r5000 | dem_sample | grown | default | warm | xtim | 17,506.1 ns | 17,608.2 ns | 1.01 | 1.77 | 1.78 | loss | loss |
| rot-d3-r5000 | dem_sample | 1024 | default | warm | xtim | 22,566.7 ns | 24,068.1 ns | 1.07 | 2.66 | 2.84 | loss | loss |
| rot-d3-r5000 | dem_sample | 1024 | packed | warm | xtim | 10,582.8 ns | 10,172.7 ns | 0.96 | 1.25 | 1.20 | loss | loss |
| rot-d3-r5000 | dem_sample | 65536 | default | warm | stim | - | - | - | - | - | failed | failed (too large: 2.6 GB, over 2.0 GB, packed output runs here) |
| rot-d3-r5000 | dem_sample | 65536 | default | warm | xtim | - | - | - | - | - | failed | failed (too large: 2.6 GB, over 2.0 GB, packed output runs here) |
| rot-d3-r5000 | frame_sample | 1 | default | warm | stim | 14,666,326.6 ns | 16,610,892.9 ns | 1.13 | 3.78 | 4.28 | loss | loss |
| rot-d3-r5000 | frame_sample | 1 | packed | warm | stim | 5,290,347.4 ns | 6,192,151.6 ns | 1.17 | 1.36 | 1.59 | loss | loss |
| rot-d3-r5000 | frame_sample | 1024 | packed | warm | xtim | 52,204.1 ns | 55,797.2 ns | 1.07 | 1.32 | 1.41 | loss | loss |
| rot-d3-r5000 | frame_sample | 64 | default | warm | stim | 294,986.2 ns | 328,678.8 ns | 1.11 | 1.69 | 1.90 | loss | loss |
| rot-d3-r5000 | frame_sample | 64 | packed | warm | stim | 189,285.3 ns | 204,102.3 ns | 1.08 | 1.04 | 1.13 | tie | tie |
| rot-d3-r5000 | frame_sample | 65536 | default | warm | stim | - | - | - | - | - | failed | failed (too large: 2.6 GB, over 2.0 GB, packed output runs here) |
| rot-d3-r5000 | frame_sample | 65536 | default | warm | xtim | - | - | - | - | - | failed | failed (too large: 2.6 GB, over 2.0 GB, packed output runs here) |
| rot-d3-r5000 | frame_setup |  |  | warm | stim | 89.2 ms | 93.4 ms | 1.05 | 10.02 | 10.50 | loss | loss |
| rot-d3-r5000 | loop_dem |  |  | warm | stim | 153 ms | 157 ms | 1.03 | 153.82 | 158.41 | loss | loss |
| rot-d3-r5000 | measure_sample | 65536 | default | warm | stim | - | - | - | - | - | failed | failed (too large: 2.6 GB, over 2.0 GB, packed output runs here) |
| rot-d3-r5000 | read |  |  | warm | stim | 0.0578 ms | 0.0554 ms | 0.96 | 2.78 | 2.68 | loss | loss |
| rot-d5 | decode | 1 |  | warm | pymatching | 9,097.1 ns | 9,375.8 ns | 1.03 | 3.30 | 3.40 | loss | loss |
| rot-d5 | dem_sample | grown | default | warm | xtim | 37.1 ns | 37.3 ns | 1.00 | 1.85 | 1.85 | loss | loss |
| rot-d5 | dem_sample | 1024 | default | warm | xtim | 42.0 ns | 42.9 ns | 1.02 | 1.98 | 2.02 | loss | loss |
| rot-d5 | dem_sample | 1024 | packed | warm | xtim | 36.0 ns | 36.7 ns | 1.02 | 1.70 | 1.73 | loss | loss |
| rot-d5 | dem_sample | 1048576 | default | warm | xtim | 37.4 ns | 37.8 ns | 1.01 | 1.82 | 1.84 | loss | loss |
| rot-d5 | dem_sample | 65536 | default | warm | xtim | 24.1 ns | 24.8 ns | 1.03 | 1.26 | 1.30 | loss | loss |
| rot-d5 | frame_sample | 1 | default | warm | stim | 108,413.9 ns | 112,641.5 ns | 1.04 | 9.19 | 9.55 | loss | loss |
| rot-d5 | frame_sample | 1 | default | warm | xtim | 108,413.9 ns | 112,641.5 ns | 1.04 | 2.11 | 2.19 | loss | loss |
| rot-d5 | frame_sample | 1 | packed | warm | stim | 106,760.8 ns | 112,317.8 ns | 1.05 | 9.04 | 9.51 | loss | loss |
| rot-d5 | frame_sample | 1 | packed | warm | xtim | 106,760.8 ns | 112,317.8 ns | 1.05 | 2.08 | 2.19 | loss | loss |
| rot-d5 | frame_sample | 1024 | default | warm | xtim | 154.1 ns | 159.6 ns | 1.04 | 1.76 | 1.82 | loss | loss |
| rot-d5 | frame_sample | 1024 | packed | warm | xtim | 148.1 ns | 159.9 ns | 1.08 | 1.69 | 1.82 | loss | loss |
| rot-d5 | frame_sample | 64 | default | warm | stim | 1,776.0 ns | 1,820.7 ns | 1.03 | 3.69 | 3.78 | loss | loss |
| rot-d5 | frame_sample | 64 | default | warm | xtim | 1,776.0 ns | 1,820.7 ns | 1.03 | 2.07 | 2.12 | loss | loss |
| rot-d5 | frame_sample | 64 | packed | warm | stim | 1,748.6 ns | 1,791.6 ns | 1.02 | 3.29 | 3.37 | loss | loss |
| rot-d5 | frame_sample | 64 | packed | warm | xtim | 1,748.6 ns | 1,791.6 ns | 1.02 | 2.04 | 2.09 | loss | loss |
| rot-d5 | frame_sample | 65536 | default | warm | xtim | 39.9 ns | 39.7 ns | 0.99 | 0.95 | 0.95 | win | tie |
| rot-d5 | frame_setup |  |  | warm | stim | 0.386 ms | 0.371 ms | 0.96 | 16.84 | 16.22 | loss | loss |
| rot-d5 | measure_sample | 1 | default | warm | stim | 86,301.4 ns | 88,691.3 ns | 1.03 | 5.49 | 5.65 | loss | loss |
| rot-d5 | measure_sample | 1 | packed | warm | stim | 87,088.5 ns | 89,169.4 ns | 1.02 | 5.42 | 5.55 | loss | loss |
| rot-d5 | measure_sample | 64 | default | warm | stim | 1,776.5 ns | 1,594.7 ns | 0.90 | 2.94 | 2.63 | loss | loss |
| rot-d5 | measure_sample | 64 | packed | warm | stim | 1,724.9 ns | 1,551.3 ns | 0.90 | 2.52 | 2.27 | loss | loss |
| rot-d5-r1000 | dem_sample | grown | default | warm | xtim | 11,192.7 ns | 11,309.0 ns | 1.01 | 2.02 | 2.04 | loss | loss |
| rot-d5-r1000 | dem_sample | 1024 | default | warm | xtim | 14,775.3 ns | 12,490.6 ns | 0.85 | 2.77 | 2.32 | loss | loss |
| rot-d5-r1000 | dem_sample | 1024 | packed | warm | xtim | 6,024.3 ns | 6,014.5 ns | 1.00 | 1.13 | 1.12 | loss | loss |
| rot-d5-r1000 | dem_sample | 65536 | default | warm | xtim | 10,769.8 ns | 10,027.9 ns | 0.93 | 1.85 | 1.72 | loss | loss |
| rot-d5-r1000 | frame_sample | 1 | default | warm | stim | 2,785,042.3 ns | 2,657,333.6 ns | 0.95 | 1.76 | 1.68 | loss | loss |
| rot-d5-r1000 | frame_sample | 1 | packed | warm | stim | 2,718,175.0 ns | 2,654,765.0 ns | 0.98 | 1.71 | 1.67 | loss | loss |
| rot-d5-r1000 | frame_sample | 1024 | packed | warm | xtim | 32,666.8 ns | 31,079.5 ns | 0.95 | 1.48 | 1.41 | loss | loss |
| rot-d5-r1000 | frame_sample | 64 | default | warm | stim | 115,661.3 ns | 126,060.1 ns | 1.09 | 1.43 | 1.56 | loss | loss |
| rot-d5-r1000 | frame_sample | 64 | packed | warm | stim | 99,519.4 ns | 82,453.3 ns | 0.83 | 1.18 | 0.98 | loss | tie |
| rot-d5-r1000 | frame_setup |  |  | warm | stim | 43.2 ms | 49.9 ms | 1.16 | 12.18 | 14.09 | loss | loss |
| rot-d5-r1000 | loop_dem |  |  | warm | stim | 82.5 ms | 87.8 ms | 1.06 | 22.31 | 23.73 | loss | loss |
| rot-d5-r1000 | measure_sample | 1 | default | warm | stim | 2,656,306.2 ns | 2,601,723.3 ns | 0.98 | 1.21 | 1.18 | loss | loss |
| rot-d5-r1000 | measure_sample | 1 | packed | warm | stim | 2,680,215.7 ns | 2,607,789.7 ns | 0.97 | 1.22 | 1.18 | loss | loss |
| rot-d5-r1000 | measure_sample | 64 | default | warm | stim | 96,805.2 ns | 99,763.3 ns | 1.03 | 1.06 | 1.10 | loss | tie |
| rot-d5-r1000 | measure_sample | 64 | packed | warm | stim | 80,340.2 ns | 90,348.5 ns | 1.12 | 0.83 | 0.93 | win | tie |
| rot-d5-r1000 | read |  |  | warm | stim | 0.0786 ms | 0.0834 ms | 1.06 | 1.99 | 2.11 | loss | loss |

## Every row, switches

| circuit | step | batch | output | mode | against | sdim 495ad40c | sdim 0a29098e | new / old | sdim / other, old | sdim / other, new | verdict old | verdict new |
|---|---|---:|---|---|---|---:|---:|---:|---:|---:|---|---|
| rep-d81 | decode | 1 |  | first | pymatching | 17,695,257.5 ns | 18,050,361.5 ns | 1.02 | 1.75 | 1.79 | loss | loss |
| rep-d81 | decode | 1024 |  | first | pymatching | 35,763.8 ns | 37,231.5 ns | 1.04 | 1.57 | 1.64 | loss | loss |
| rep-d81 | decoder_setup |  |  | first | pymatching | 6.27 ms | 6.46 ms | 1.03 | 0.38 | 0.39 | win | win |
| rep-d81 | dem_sample | 1024 | default | first | xtim | 1,734.6 ns | 2,155.5 ns | 1.24 | 2.09 | 2.60 | loss | loss |
| rep-d81 | dem_sample | 65536 | default | first | xtim | 1,582.6 ns | 1,412.2 ns | 0.89 | 2.30 | 2.05 | loss | loss |
| rep-d81 | dem_setup |  |  | first | stim | 4.65 ms | 4.42 ms | 0.95 | 1.46 | 1.39 | loss | loss |
| rep-d81 | dem_setup |  |  | first | xtim | 4.65 ms | 4.42 ms | 0.95 | 1.00 | 0.95 | tie | win |
| rep-d81 | frame_sample | 1 | default | first | stim | 2,812,465.5 ns | 2,780,222.0 ns | 0.99 | 3.49 | 3.45 | loss | loss |
| rep-d81 | frame_sample | 1 | default | first | xtim | 2,812,465.5 ns | 2,780,222.0 ns | 0.99 | 1.07 | 1.06 | tie | tie |
| rep-d81 | frame_sample | 1 | packed | first | stim | 2,693,112.5 ns | 2,627,486.5 ns | 0.98 | 3.34 | 3.27 | loss | loss |
| rep-d81 | frame_sample | 1 | packed | first | xtim | 2,693,112.5 ns | 2,627,486.5 ns | 0.98 | 1.02 | 1.00 | tie | tie |
| rep-d81 | frame_sample | 1024 | default | first | xtim | 14,115.8 ns | 13,828.1 ns | 0.98 | 3.29 | 3.22 | loss | loss |
| rep-d81 | frame_sample | 1024 | packed | first | xtim | 11,470.6 ns | 11,915.3 ns | 1.04 | 2.67 | 2.77 | loss | loss |
| rep-d81 | frame_sample | 65536 | default | first | xtim | 2,155.8 ns | 2,569.1 ns | 1.19 | 1.55 | 1.84 | loss | loss |
| rep-d81 | frame_setup |  |  | first | stim | 2.68 ms | 2.67 ms | 1.00 | 1.80 | 1.80 | loss | loss |
| rep-d81 | measure_sample | 1 | default | first | stim | 13,399,798.0 ns | 17,939,651.0 ns | 1.34 | 14.39 | 19.24 | loss | loss |
| rep-d81 | measure_sample | 1 | packed | first | stim | 14,337,729.5 ns | 18,269,546.0 ns | 1.27 | 14.51 | 18.50 | loss | loss |
| rep-d81 | measure_sample | 1024 | default | first | stim | 24,303.6 ns | 25,553.1 ns | 1.05 | 1.39 | 1.46 | loss | loss |
| rep-d9 | build |  |  | first | stim | 0.635 ms | 0.628 ms | 0.99 | 1.84 | 1.82 | loss | loss |
| rep-d9 | build |  |  | first | xtim | 0.635 ms | 0.628 ms | 0.99 | 1.21 | 1.19 | loss | loss |
| rep-d9 | decode | 1 |  | first | pymatching | 289,630.5 ns | 306,547.5 ns | 1.06 | 1.04 | 1.10 | tie | loss |
| rep-d9 | decode | 1024 |  | first | pymatching | 523.0 ns | 575.6 ns | 1.10 | 1.23 | 1.36 | loss | loss |
| rep-d9 | decoder_setup |  |  | first | pymatching | 0.272 ms | 0.266 ms | 0.98 | 0.97 | 0.95 | tie | tie |
| rep-d9 | dem_sample | 65536 | default | first | xtim | 24.7 ns | 24.3 ns | 0.98 | 1.67 | 1.64 | loss | loss |
| rep-d9 | dem_setup |  |  | first | stim | 2.91 ms | 2.77 ms | 0.95 | 7.44 | 7.08 | loss | loss |
| rep-d9 | dem_setup |  |  | first | xtim | 2.91 ms | 2.77 ms | 0.95 | 9.88 | 9.40 | loss | loss |
| rep-d9 | frame_sample | 1 | default | first | stim | 1,986,284.5 ns | 2,040,291.0 ns | 1.03 | 5.52 | 5.66 | loss | loss |
| rep-d9 | frame_sample | 1 | default | first | xtim | 1,986,284.5 ns | 2,040,291.0 ns | 1.03 | 10.50 | 10.81 | loss | loss |
| rep-d9 | frame_sample | 1 | packed | first | stim | 2,126,702.5 ns | 2,118,114.0 ns | 1.00 | 5.91 | 5.88 | loss | loss |
| rep-d9 | frame_sample | 1 | packed | first | xtim | 2,126,702.5 ns | 2,118,114.0 ns | 1.00 | 11.25 | 11.18 | loss | loss |
| rep-d9 | frame_sample | 1024 | default | first | stim | 9,798.4 ns | 9,757.8 ns | 1.00 | 16.57 | 16.50 | loss | loss |
| rep-d9 | frame_sample | 1024 | default | first | xtim | 9,798.4 ns | 9,757.8 ns | 1.00 | 31.57 | 31.45 | loss | loss |
| rep-d9 | frame_sample | 1024 | packed | first | stim | 9,493.4 ns | 9,650.4 ns | 1.02 | 16.05 | 16.32 | loss | loss |
| rep-d9 | frame_sample | 1024 | packed | first | xtim | 9,493.4 ns | 9,650.4 ns | 1.02 | 30.59 | 31.10 | loss | loss |
| rep-d9 | frame_sample | 65536 | default | first | xtim | 179.7 ns | 176.7 ns | 0.98 | 5.23 | 5.14 | loss | loss |
| rep-d9 | frame_sample | 65536 | packed | first | xtim | 158.4 ns | 162.8 ns | 1.03 | 4.61 | 4.74 | loss | loss |
| rep-d9 | frame_setup |  |  | first | stim | 2.05 ms | 2.11 ms | 1.03 | 4.91 | 5.04 | loss | loss |
| rep-d9 | measure_sample | 1 | default | first | stim | 10,620,403.0 ns | 12,997,171.5 ns | 1.22 | 29.78 | 36.52 | loss | loss |
| rep-d9 | measure_sample | 1 | packed | first | stim | 10,145,185.5 ns | 13,126,517.0 ns | 1.29 | 28.48 | 36.89 | loss | loss |
| rep-d9 | measure_sample | 1024 | default | first | stim | 9,928.7 ns | 12,913.7 ns | 1.30 | 15.55 | 20.23 | loss | loss |
| rep-d9 | measure_sample | 1024 | packed | first | stim | 10,262.9 ns | 12,838.2 ns | 1.25 | 16.08 | 20.12 | loss | loss |
| rep-d9 | one_shot |  |  | first | stim | 0.151 ms | 0.147 ms | 0.97 | 3.39 | 3.30 | loss | loss |
| rep-d9 | one_shot_again |  |  | first | stim | 0.154 ms | 0.139 ms | 0.90 | 3.40 | 3.07 | loss | loss |
| rot-d11 | decode | 1 |  | first | pymatching | 4,607,870.0 ns | 4,764,561.0 ns | 1.03 | 1.54 | 1.59 | loss | loss |
| rot-d11 | decode | 1024 |  | first | pymatching | 13,493.7 ns | 13,935.2 ns | 1.03 | 1.59 | 1.64 | loss | loss |
| rot-d11 | decoder_setup |  |  | first | pymatching | 3.89 ms | 3.74 ms | 0.96 | 0.16 | 0.15 | win | win |
| rot-d11 | dem_sample | 1024 | default | first | xtim | 469.5 ns | 599.4 ns | 1.28 | 0.96 | 1.23 | tie | loss |
| rot-d11 | dem_sample | 65536 | default | first | xtim | 321.5 ns | 318.1 ns | 0.99 | 1.37 | 1.36 | loss | loss |
| rot-d11 | dem_setup |  |  | first | stim | 3.33 ms | 3.19 ms | 0.96 | 0.78 | 0.74 | win | win |
| rot-d11 | frame_sample | 1 | default | first | stim | 2,246,910.0 ns | 2,227,428.5 ns | 0.99 | 4.97 | 4.93 | loss | loss |
| rot-d11 | frame_sample | 1 | default | first | xtim | 2,246,910.0 ns | 2,227,428.5 ns | 0.99 | 2.31 | 2.29 | loss | loss |
| rot-d11 | frame_sample | 1 | packed | first | stim | 2,185,305.0 ns | 2,100,102.0 ns | 0.96 | 4.44 | 4.27 | loss | loss |
| rot-d11 | frame_sample | 1 | packed | first | xtim | 2,185,305.0 ns | 2,100,102.0 ns | 0.96 | 2.24 | 2.16 | loss | loss |
| rot-d11 | frame_sample | 1024 | default | first | stim | 10,360.1 ns | 10,738.4 ns | 1.04 | 2.48 | 2.57 | loss | loss |
| rot-d11 | frame_sample | 1024 | default | first | xtim | 10,360.1 ns | 10,738.4 ns | 1.04 | 7.30 | 7.55 | loss | loss |
| rot-d11 | frame_sample | 1024 | packed | first | stim | 10,205.5 ns | 10,296.1 ns | 1.01 | 2.44 | 2.46 | loss | loss |
| rot-d11 | frame_sample | 1024 | packed | first | xtim | 10,205.5 ns | 10,296.1 ns | 1.01 | 7.18 | 7.25 | loss | loss |
| rot-d11 | frame_sample | 65536 | default | first | xtim | 603.7 ns | 616.7 ns | 1.02 | 1.27 | 1.29 | loss | loss |
| rot-d11 | frame_setup |  |  | first | stim | 2.14 ms | 2.14 ms | 1.00 | 3.39 | 3.40 | loss | loss |
| rot-d11 | measure_sample | 1 | default | first | stim | 11,878,591.0 ns | 13,880,344.5 ns | 1.17 | 22.38 | 26.21 | loss | loss |
| rot-d11 | measure_sample | 1 | packed | first | stim | 11,803,405.0 ns | 13,969,808.5 ns | 1.18 | 22.12 | 26.22 | loss | loss |
| rot-d11 | measure_sample | 1024 | default | first | stim | 13,143.5 ns | 15,533.0 ns | 1.18 | 3.00 | 3.54 | loss | loss |
| rot-d11 | measure_sample | 1024 | packed | first | stim | 12,214.4 ns | 14,617.5 ns | 1.20 | 2.79 | 3.34 | loss | loss |
| rot-d11 | script |  |  | first | pymatching | 410 ms | 418 ms | 1.02 | 0.79 | 0.80 | win | win |
| rot-d11-biased | decode | 1 |  | first | pymatching | 5,157,794.5 ns | 5,144,089.5 ns | 1.00 | 1.83 | 1.82 | loss | loss |
| rot-d11-biased | decode | 1024 |  | first | pymatching | 15,393.8 ns | 15,782.6 ns | 1.03 | 1.55 | 1.59 | loss | loss |
| rot-d11-biased | decoder_setup |  |  | first | pymatching | 4.31 ms | 4.43 ms | 1.03 | 0.33 | 0.34 | win | win |
| rot-d11-biased | dem_sample | 1024 | default | first | xtim | 455.9 ns | 645.1 ns | 1.42 | 0.91 | 1.28 | win | loss |
| rot-d11-biased | dem_sample | 65536 | default | first | xtim | 331.5 ns | 323.5 ns | 0.98 | 1.15 | 1.12 | loss | loss |
| rot-d11-biased | dem_setup |  |  | first | stim | 3.63 ms | 3.55 ms | 0.98 | 1.34 | 1.31 | loss | loss |
| rot-d11-biased | frame_sample | 1 | default | first | stim | 6,470,141.5 ns | 6,575,590.0 ns | 1.02 | 2.88 | 2.93 | loss | loss |
| rot-d11-biased | frame_sample | 1 | default | first | xtim | 6,470,141.5 ns | 6,575,590.0 ns | 1.02 | 3.63 | 3.70 | loss | loss |
| rot-d11-biased | frame_sample | 1 | packed | first | stim | 6,782,731.0 ns | 6,700,072.5 ns | 0.99 | 3.02 | 2.99 | loss | loss |
| rot-d11-biased | frame_sample | 1 | packed | first | xtim | 6,782,731.0 ns | 6,700,072.5 ns | 0.99 | 3.82 | 3.76 | loss | loss |
| rot-d11-biased | frame_sample | 1024 | default | first | stim | 15,164.3 ns | 15,131.6 ns | 1.00 | 2.37 | 2.37 | loss | loss |
| rot-d11-biased | frame_sample | 1024 | default | first | xtim | 15,164.3 ns | 15,131.6 ns | 1.00 | 7.34 | 7.32 | loss | loss |
| rot-d11-biased | frame_sample | 1024 | packed | first | stim | 14,914.7 ns | 14,585.6 ns | 0.98 | 2.33 | 2.28 | loss | loss |
| rot-d11-biased | frame_sample | 1024 | packed | first | xtim | 14,914.7 ns | 14,585.6 ns | 0.98 | 7.23 | 7.06 | loss | loss |
| rot-d11-biased | frame_sample | 65536 | default | first | xtim | 1,091.6 ns | 1,137.1 ns | 1.04 | 2.03 | 2.11 | loss | loss |
| rot-d11-biased | frame_sample | 65536 | packed | first | xtim | 832.0 ns | 846.3 ns | 1.02 | 1.54 | 1.57 | loss | loss |
| rot-d11-biased | frame_setup |  |  | first | stim | 6.6 ms | 6.92 ms | 1.05 | 2.79 | 2.93 | loss | loss |
| rot-d11-biased | measure_sample | 1 | default | first | stim | 15,540,332.5 ns | 18,436,139.0 ns | 1.19 | 7.20 | 8.54 | loss | loss |
| rot-d11-biased | measure_sample | 1 | packed | first | stim | 15,584,597.0 ns | 18,240,980.5 ns | 1.17 | 7.22 | 8.45 | loss | loss |
| rot-d11-biased | measure_sample | 1024 | default | first | stim | 17,688.5 ns | 20,434.3 ns | 1.16 | 2.74 | 3.17 | loss | loss |
| rot-d11-biased | measure_sample | 1024 | packed | first | stim | 16,063.8 ns | 19,133.7 ns | 1.19 | 2.49 | 2.97 | loss | loss |
| rot-d11-biased | one_shot |  |  | first | stim | 0.475 ms | 0.473 ms | 0.99 | 0.90 | 0.89 | win | win |
| rot-d11-p0.01 | decode | 1 |  | first | pymatching | 5,144,750.5 ns | 5,263,746.5 ns | 1.02 | 1.61 | 1.65 | loss | loss |
| rot-d11-p0.01 | decoder_setup |  |  | first | pymatching | 3.85 ms | 3.76 ms | 0.98 | 0.15 | 0.15 | win | win |
| rot-d11-p0.01 | frame_sample | 1 | default | first | stim | 2,382,266.0 ns | 2,295,208.0 ns | 0.96 | 5.04 | 4.85 | loss | loss |
| rot-d11-p0.01 | frame_sample | 1 | packed | first | stim | 2,244,829.0 ns | 2,275,883.0 ns | 1.01 | 4.65 | 4.71 | loss | loss |
| rot-d11-p0.01 | frame_sample | 1024 | default | first | stim | 12,237.2 ns | 11,875.7 ns | 0.97 | 1.69 | 1.64 | loss | loss |
| rot-d11-p0.01 | frame_sample | 1024 | default | first | xtim | 12,237.2 ns | 11,875.7 ns | 0.97 | 1.39 | 1.35 | loss | loss |
| rot-d11-p0.01 | frame_sample | 1024 | packed | first | stim | 11,669.6 ns | 11,468.6 ns | 0.98 | 1.61 | 1.59 | loss | loss |
| rot-d11-p0.01 | frame_sample | 1024 | packed | first | xtim | 11,669.6 ns | 11,468.6 ns | 0.98 | 1.33 | 1.30 | loss | loss |
| rot-d11-p0.01 | frame_setup |  |  | first | stim | 2.24 ms | 2.25 ms | 1.00 | 3.46 | 3.47 | loss | loss |
| rot-d11-p0.01 | measure_sample | 1 | default | first | stim | 11,226,178.0 ns | 14,360,535.5 ns | 1.28 | 21.77 | 27.84 | loss | loss |
| rot-d11-p0.01 | measure_sample | 1 | packed | first | stim | 10,982,023.5 ns | 13,785,447.5 ns | 1.26 | 21.34 | 26.75 | loss | loss |
| rot-d11-p0.01 | measure_sample | 1024 | default | first | stim | 14,012.5 ns | 17,798.6 ns | 1.27 | 1.81 | 2.31 | loss | loss |
| rot-d11-p0.01 | measure_sample | 1024 | packed | first | stim | 13,282.5 ns | 16,321.2 ns | 1.23 | 1.72 | 2.11 | loss | loss |
| rot-d21 | decode | 1 |  | first | pymatching | 43,685,047.5 ns | 44,284,382.0 ns | 1.01 | 1.56 | 1.58 | loss | loss |
| rot-d21 | decode | 1024 |  | first | pymatching | 119,110.1 ns | 122,912.3 ns | 1.03 | 1.56 | 1.61 | loss | loss |
| rot-d21 | decoder_setup |  |  | first | pymatching | 31.2 ms | 29.7 ms | 0.95 | 0.16 | 0.15 | win | win |
| rot-d21 | dem_sample | 1024 | default | first | xtim | 3,518.4 ns | 4,352.0 ns | 1.24 | 1.37 | 1.69 | loss | loss |
| rot-d21 | dem_sample | 65536 | default | first | xtim | 3,360.1 ns | 3,048.7 ns | 0.91 | 1.63 | 1.48 | loss | loss |
| rot-d21 | frame_sample | 1 | default | first | stim | 3,218,188.5 ns | 3,461,401.0 ns | 1.08 | 2.83 | 3.04 | loss | loss |
| rot-d21 | frame_sample | 1 | packed | first | stim | 3,296,134.5 ns | 3,431,128.5 ns | 1.04 | 2.76 | 2.87 | loss | loss |
| rot-d21 | frame_sample | 1024 | default | first | xtim | 16,744.1 ns | 16,997.5 ns | 1.02 | 1.35 | 1.37 | loss | loss |
| rot-d21 | frame_sample | 1024 | packed | first | xtim | 14,331.9 ns | 15,107.0 ns | 1.05 | 1.16 | 1.22 | loss | loss |
| rot-d21 | frame_setup |  |  | first | stim | 3.23 ms | 3.42 ms | 1.06 | 1.81 | 1.92 | loss | loss |
| rot-d21 | measure_sample | 1 | default | first | stim | 18,299,303.0 ns | 23,883,513.0 ns | 1.31 | 15.15 | 19.78 | loss | loss |
| rot-d21 | measure_sample | 1 | packed | first | stim | 18,327,349.5 ns | 24,333,294.5 ns | 1.33 | 13.18 | 17.49 | loss | loss |
| rot-d21 | measure_sample | 1024 | default | first | stim | 32,276.9 ns | 37,539.1 ns | 1.16 | 1.18 | 1.37 | loss | loss |
| rot-d21 | measure_sample | 1024 | packed | first | stim | 28,149.1 ns | 34,450.7 ns | 1.22 | 1.03 | 1.26 | tie | loss |
| rot-d21 | script |  |  | first | pymatching | 540 ms | 541 ms | 1.00 | 0.36 | 0.37 | win | win |
| rot-d3 | build |  |  | first | stim | 0.517 ms | 0.487 ms | 0.94 | 2.44 | 2.29 | loss | loss |
| rot-d3 | build |  |  | first | xtim | 0.517 ms | 0.487 ms | 0.94 | 1.49 | 1.41 | loss | loss |
| rot-d3 | decode | 1 |  | first | pymatching | 191,831.0 ns | 193,945.5 ns | 1.01 | 0.93 | 0.94 | win | tie |
| rot-d3 | decode | 1024 |  | first | pymatching | 289.6 ns | 282.5 ns | 0.98 | 1.00 | 0.98 | tie | tie |
| rot-d3 | decoder_setup |  |  | first | pymatching | 0.193 ms | 0.18 ms | 0.93 | 0.52 | 0.48 | win | win |
| rot-d3 | dem_sample | 65536 | default | first | xtim | 11.0 ns | 12.3 ns | 1.12 | 1.09 | 1.22 | loss | loss |
| rot-d3 | dem_setup |  |  | first | stim | 3.16 ms | 2.89 ms | 0.91 | 8.35 | 7.61 | loss | loss |
| rot-d3 | dem_setup |  |  | first | xtim | 3.16 ms | 2.89 ms | 0.91 | 9.23 | 8.43 | loss | loss |
| rot-d3 | frame_sample | 1 | default | first | stim | 1,966,887.5 ns | 2,136,914.5 ns | 1.09 | 4.97 | 5.39 | loss | loss |
| rot-d3 | frame_sample | 1 | default | first | xtim | 1,966,887.5 ns | 2,136,914.5 ns | 1.09 | 10.94 | 11.90 | loss | loss |
| rot-d3 | frame_sample | 1 | packed | first | stim | 1,997,570.0 ns | 2,040,088.0 ns | 1.02 | 5.05 | 5.15 | loss | loss |
| rot-d3 | frame_sample | 1 | packed | first | xtim | 1,997,570.0 ns | 2,040,088.0 ns | 1.02 | 11.09 | 11.35 | loss | loss |
| rot-d3 | frame_sample | 1024 | default | first | stim | 9,417.6 ns | 9,791.5 ns | 1.04 | 20.92 | 21.76 | loss | loss |
| rot-d3 | frame_sample | 1024 | default | first | xtim | 9,417.6 ns | 9,791.5 ns | 1.04 | 34.52 | 35.93 | loss | loss |
| rot-d3 | frame_sample | 1024 | packed | first | stim | 9,411.4 ns | 9,790.8 ns | 1.04 | 20.42 | 21.28 | loss | loss |
| rot-d3 | frame_sample | 1024 | packed | first | xtim | 9,411.4 ns | 9,790.8 ns | 1.04 | 34.43 | 35.95 | loss | loss |
| rot-d3 | frame_sample | 65536 | default | first | stim | 153.4 ns | 154.2 ns | 1.01 | 1.55 | 1.56 | loss | loss |
| rot-d3 | frame_sample | 65536 | default | first | xtim | 153.4 ns | 154.2 ns | 1.01 | 6.37 | 6.40 | loss | loss |
| rot-d3 | frame_sample | 65536 | packed | first | stim | 152.5 ns | 159.6 ns | 1.05 | 1.39 | 1.46 | loss | loss |
| rot-d3 | frame_sample | 65536 | packed | first | xtim | 152.5 ns | 159.6 ns | 1.05 | 6.33 | 6.63 | loss | loss |
| rot-d3 | frame_setup |  |  | first | stim | 1.93 ms | 2.03 ms | 1.06 | 4.87 | 5.14 | loss | loss |
| rot-d3 | measure_sample | 1 | default | first | stim | 10,041,147.5 ns | 12,452,389.0 ns | 1.24 | 27.08 | 33.59 | loss | loss |
| rot-d3 | measure_sample | 1 | packed | first | stim | 9,981,730.5 ns | 12,689,904.5 ns | 1.27 | 26.33 | 33.50 | loss | loss |
| rot-d3 | measure_sample | 1024 | default | first | stim | 9,813.7 ns | 12,138.9 ns | 1.24 | 21.30 | 26.34 | loss | loss |
| rot-d3 | measure_sample | 1024 | packed | first | stim | 9,181.9 ns | 12,339.6 ns | 1.34 | 18.24 | 24.51 | loss | loss |
| rot-d3 | measure_sample | 65536 | default | first | stim | 183.5 ns | 223.3 ns | 1.22 | 1.58 | 1.93 | loss | loss |
| rot-d3 | measure_sample | 65536 | packed | first | stim | 174.6 ns | 218.3 ns | 1.25 | 1.36 | 1.70 | loss | loss |
| rot-d3 | one_shot |  |  | first | stim | 0.154 ms | 0.15 ms | 0.97 | 2.51 | 2.46 | loss | loss |
| rot-d3 | one_shot_again |  |  | first | stim | 0.141 ms | 0.136 ms | 0.97 | 2.73 | 2.64 | loss | loss |
| rot-d3 | script |  |  | first | pymatching | 384 ms | 387 ms | 1.01 | 1.08 | 1.09 | loss | loss |
| rot-d5 | build |  |  | first | stim | 0.667 ms | 0.635 ms | 0.95 | 1.39 | 1.32 | loss | loss |
| rot-d5 | decode | 1 |  | first | pymatching | 497,907.5 ns | 503,695.0 ns | 1.01 | 1.16 | 1.17 | loss | loss |
| rot-d5 | decode | 1024 |  | first | pymatching | 1,124.5 ns | 1,102.6 ns | 0.98 | 1.26 | 1.23 | loss | loss |
| rot-d5 | decoder_setup |  |  | first | pymatching | 0.589 ms | 0.57 ms | 0.97 | 0.29 | 0.28 | win | win |
| rot-d5 | dem_sample | 65536 | default | first | xtim | 33.9 ns | 34.0 ns | 1.00 | 1.38 | 1.38 | loss | loss |
| rot-d5 | dem_setup |  |  | first | stim | 2.82 ms | 3.01 ms | 1.07 | 3.84 | 4.09 | loss | loss |
| rot-d5 | dem_setup |  |  | first | xtim | 2.82 ms | 3.01 ms | 1.07 | 3.45 | 3.68 | loss | loss |
| rot-d5 | frame_sample | 1 | default | first | stim | 2,080,190.0 ns | 2,076,432.0 ns | 1.00 | 5.86 | 5.84 | loss | loss |
| rot-d5 | frame_sample | 1 | default | first | xtim | 2,080,190.0 ns | 2,076,432.0 ns | 1.00 | 9.83 | 9.81 | loss | loss |
| rot-d5 | frame_sample | 1 | packed | first | stim | 2,053,868.5 ns | 2,093,844.0 ns | 1.02 | 5.54 | 5.65 | loss | loss |
| rot-d5 | frame_sample | 1 | packed | first | xtim | 2,053,868.5 ns | 2,093,844.0 ns | 1.02 | 9.71 | 9.90 | loss | loss |
| rot-d5 | frame_sample | 1024 | default | first | stim | 9,919.4 ns | 9,847.9 ns | 0.99 | 13.66 | 13.57 | loss | loss |
| rot-d5 | frame_sample | 1024 | default | first | xtim | 9,919.4 ns | 9,847.9 ns | 0.99 | 27.55 | 27.47 | loss | loss |
| rot-d5 | frame_sample | 1024 | packed | first | stim | 9,254.2 ns | 9,757.2 ns | 1.05 | 12.75 | 13.44 | loss | loss |
| rot-d5 | frame_sample | 1024 | packed | first | xtim | 9,254.2 ns | 9,757.2 ns | 1.05 | 25.76 | 27.18 | loss | loss |
| rot-d5 | frame_sample | 65536 | default | first | xtim | 190.7 ns | 190.0 ns | 1.00 | 3.66 | 3.65 | loss | loss |
| rot-d5 | frame_sample | 65536 | packed | first | xtim | 164.6 ns | 166.6 ns | 1.01 | 3.16 | 3.20 | loss | loss |
| rot-d5 | frame_setup |  |  | first | stim | 2.12 ms | 2.03 ms | 0.96 | 5.22 | 5.01 | loss | loss |
| rot-d5 | measure_sample | 1 | default | first | stim | 10,413,499.0 ns | 12,770,587.5 ns | 1.23 | 28.68 | 35.17 | loss | loss |
| rot-d5 | measure_sample | 1 | packed | first | stim | 10,556,540.0 ns | 13,229,132.5 ns | 1.25 | 27.61 | 34.60 | loss | loss |
| rot-d5 | measure_sample | 1024 | default | first | stim | 10,416.4 ns | 13,008.1 ns | 1.25 | 12.55 | 15.65 | loss | loss |
| rot-d5 | measure_sample | 1024 | packed | first | stim | 10,204.2 ns | 12,735.5 ns | 1.25 | 12.29 | 15.34 | loss | loss |
| rot-d5 | one_shot |  |  | first | stim | 0.16 ms | 0.159 ms | 0.99 | 2.11 | 2.09 | loss | loss |
| rot-d5 | one_shot_again |  |  | first | stim | 0.166 ms | 0.145 ms | 0.87 | 2.12 | 1.85 | loss | loss |
| fresh-rot-d11 | frame_sample | 1 | default | warm | stim | 29,394.6 ns | 31,835.9 ns | 1.08 | 0.36 | 0.39 | win | win |
| fresh-rot-d11 | frame_sample | 1 | packed | warm | stim | 28,456.8 ns | 31,322.7 ns | 1.10 | 0.34 | 0.38 | win | win |
| fresh-rot-d11 | frame_sample | 1024 | default | warm | xtim | 281.3 ns | 274.0 ns | 0.97 | 0.24 | 0.23 | win | win |
| fresh-rot-d11 | frame_sample | 1024 | packed | warm | xtim | 220.5 ns | 235.0 ns | 1.07 | 0.18 | 0.20 | win | win |
| fresh-rot-d11 | frame_sample | 1048576 | default | warm | xtim | 509.0 ns | 505.5 ns | 0.99 | 0.90 | 0.89 | win | win |
| fresh-rot-d11 | frame_sample | 64 | default | warm | stim | 1,349.6 ns | 1,370.2 ns | 1.02 | 0.31 | 0.32 | win | win |
| fresh-rot-d11 | frame_sample | 64 | packed | warm | stim | 1,254.2 ns | 1,310.7 ns | 1.05 | 0.25 | 0.26 | win | win |
| fresh-rot-d11 | frame_setup |  |  | warm | stim | 0.107 ms | 0.111 ms | 1.04 | 0.53 | 0.55 | win | win |
| fresh-rot-d11 | measure_sample | 1 | default | warm | stim | 16,534.1 ns | 16,435.7 ns | 0.99 | 0.13 | 0.13 | win | win |
| fresh-rot-d11 | measure_sample | 1 | packed | warm | stim | 16,525.5 ns | 16,536.6 ns | 1.00 | 0.13 | 0.13 | win | win |
| fresh-rot-d11 | measure_sample | 64 | default | warm | stim | 922.4 ns | 891.0 ns | 0.97 | 0.17 | 0.16 | win | win |
| fresh-rot-d11 | measure_sample | 64 | packed | warm | stim | 779.0 ns | 774.9 ns | 0.99 | 0.14 | 0.14 | win | win |
| fresh-rot-d5 | frame_sample | 1 | default | warm | stim | 5,932.8 ns | 6,503.7 ns | 1.10 | 0.47 | 0.52 | win | win |
| fresh-rot-d5 | frame_sample | 1 | default | warm | xtim | 5,932.8 ns | 6,503.7 ns | 1.10 | 0.08 | 0.09 | win | win |
| fresh-rot-d5 | frame_sample | 1 | packed | warm | stim | 6,010.3 ns | 6,554.9 ns | 1.09 | 0.48 | 0.52 | win | win |
| fresh-rot-d5 | frame_sample | 1 | packed | warm | xtim | 6,010.3 ns | 6,554.9 ns | 1.09 | 0.08 | 0.09 | win | win |
| fresh-rot-d5 | frame_sample | 1024 | default | warm | xtim | 44.5 ns | 45.2 ns | 1.02 | 0.40 | 0.41 | win | win |
| fresh-rot-d5 | frame_sample | 1024 | packed | warm | xtim | 45.2 ns | 48.0 ns | 1.06 | 0.41 | 0.44 | win | win |
| fresh-rot-d5 | frame_sample | 64 | default | warm | stim | 233.0 ns | 238.1 ns | 1.02 | 0.47 | 0.48 | win | win |
| fresh-rot-d5 | frame_sample | 64 | default | warm | xtim | 233.0 ns | 238.1 ns | 1.02 | 0.20 | 0.21 | win | win |
| fresh-rot-d5 | frame_sample | 64 | packed | warm | stim | 239.3 ns | 240.1 ns | 1.00 | 0.44 | 0.44 | win | win |
| fresh-rot-d5 | frame_sample | 64 | packed | warm | xtim | 239.3 ns | 240.1 ns | 1.00 | 0.21 | 0.21 | win | win |
| fresh-rot-d5 | frame_sample | 65536 | default | warm | xtim | 23.2 ns | 23.9 ns | 1.03 | 0.47 | 0.48 | win | win |
| fresh-rot-d5 | frame_setup |  |  | warm | stim | 0.0237 ms | 0.0254 ms | 1.07 | 0.94 | 1.01 | win | tie |
| fresh-rot-d5 | measure_sample | 1 | default | warm | stim | 5,699.8 ns | 5,642.0 ns | 0.99 | 0.35 | 0.35 | win | win |
| fresh-rot-d5 | measure_sample | 1 | packed | warm | stim | 5,748.3 ns | 5,915.1 ns | 1.03 | 0.35 | 0.36 | win | win |
| fresh-rot-d5 | measure_sample | 64 | default | warm | stim | 231.3 ns | 231.7 ns | 1.00 | 0.37 | 0.37 | win | win |
| fresh-rot-d5 | measure_sample | 64 | packed | warm | stim | 231.4 ns | 230.1 ns | 0.99 | 0.35 | 0.35 | win | win |
| rep-d81 | decode | 1 |  | warm | pymatching | 22,548.0 ns | 21,042.2 ns | 0.93 | 1.39 | 1.30 | loss | loss |
| rep-d81 | dem_sample | grown | default | warm | xtim | 524.2 ns | 520.1 ns | 0.99 | 0.78 | 0.78 | win | win |
| rep-d81 | dem_sample | grown | packed | warm | xtim | 220.1 ns | 227.7 ns | 1.03 | 0.33 | 0.34 | win | win |
| rep-d81 | dem_sample | 1024 | default | warm | xtim | 557.1 ns | 565.7 ns | 1.02 | 1.07 | 1.08 | loss | loss |
| rep-d81 | dem_sample | 1024 | packed | warm | xtim | 219.4 ns | 214.8 ns | 0.98 | 0.42 | 0.41 | win | win |
| rep-d81 | dem_sample | 1048576 | default | warm | stim | - | - | - | - | - | failed | failed (too large: 6.9 GB, over 2.0 GB, packed output runs here) |
| rep-d81 | dem_sample | 1048576 | default | warm | xtim | - | - | - | - | - | failed | failed (too large: 6.9 GB, over 2.0 GB, packed output runs here) |
| rep-d81 | dem_sample | 65536 | default | warm | xtim | 516.9 ns | 522.2 ns | 1.01 | 0.76 | 0.77 | win | win |
| rep-d81 | dem_sample | 65536 | packed | warm | xtim | 236.0 ns | 248.3 ns | 1.05 | 0.35 | 0.37 | win | win |
| rep-d81 | frame_sample | grown | default | warm | xtim | 759.7 ns | 744.2 ns | 0.98 | 0.72 | 0.70 | win | win |
| rep-d81 | frame_sample | 1 | default | warm | stim | 89,677.2 ns | 89,872.0 ns | 1.00 | 0.32 | 0.32 | win | win |
| rep-d81 | frame_sample | 1 | packed | warm | stim | 89,770.4 ns | 89,851.7 ns | 1.00 | 0.32 | 0.32 | win | win |
| rep-d81 | frame_sample | 1024 | default | warm | xtim | 816.3 ns | 795.1 ns | 0.97 | 0.37 | 0.36 | win | win |
| rep-d81 | frame_sample | 1024 | packed | warm | xtim | 497.0 ns | 489.8 ns | 0.99 | 0.22 | 0.22 | win | win |
| rep-d81 | frame_sample | 1048576 | default | warm | stim | - | - | - | - | - | failed | failed (too large: 6.9 GB, over 2.0 GB, packed output runs here) |
| rep-d81 | frame_sample | 1048576 | default | warm | xtim | - | - | - | - | - | failed | failed (too large: 6.9 GB, over 2.0 GB, packed output runs here) |
| rep-d81 | frame_sample | 64 | default | warm | stim | 3,759.4 ns | 3,603.7 ns | 0.96 | 0.21 | 0.20 | win | win |
| rep-d81 | frame_sample | 65536 | default | warm | xtim | 758.8 ns | 753.1 ns | 0.99 | 0.67 | 0.66 | win | win |
| rep-d81 | frame_setup |  |  | warm | stim | 0.324 ms | 0.332 ms | 1.03 | 0.43 | 0.45 | win | win |
| rep-d81 | measure_sample | 1 | default | warm | stim | 59,660.3 ns | 60,777.4 ns | 1.02 | 0.13 | 0.14 | win | win |
| rep-d81 | measure_sample | 1 | packed | warm | stim | 60,178.3 ns | 61,708.9 ns | 1.03 | 0.14 | 0.14 | win | win |
| rep-d81 | measure_sample | 1048576 | default | warm | stim | - | - | - | - | - | failed | failed (too large: 6.9 GB, over 2.0 GB, packed output runs here) |
| rep-d9 | decode | 1 |  | warm | pymatching | 8,896.5 ns | 9,021.9 ns | 1.01 | 3.85 | 3.91 | loss | loss |
| rep-d9 | decode | 64 |  | warm | pymatching | 143.3 ns | 142.8 ns | 1.00 | 0.86 | 0.85 | win | win |
| rep-d9 | dem_sample | grown | default | warm | xtim | 13.3 ns | 13.1 ns | 0.99 | 1.56 | 1.54 | loss | loss |
| rep-d9 | dem_sample | 1024 | default | warm | xtim | 9.1 ns | 9.8 ns | 1.08 | 0.90 | 0.97 | win | tie |
| rep-d9 | dem_sample | 1024 | packed | warm | xtim | 8.9 ns | 7.2 ns | 0.82 | 0.87 | 0.71 | win | win |
| rep-d9 | dem_sample | 1048576 | default | warm | xtim | 12.6 ns | 12.8 ns | 1.02 | 1.48 | 1.51 | loss | loss |
| rep-d9 | dem_sample | 65536 | default | warm | xtim | 7.1 ns | 7.2 ns | 1.01 | 0.86 | 0.86 | win | win |
| rep-d9 | dem_setup |  |  | warm | stim | 0.0423 ms | 0.0286 ms | 0.68 | 1.54 | 1.04 | loss | tie |
| rep-d9 | frame_sample | 1 | default | warm | stim | 4,697.8 ns | 5,068.9 ns | 1.08 | 0.52 | 0.56 | win | win |
| rep-d9 | frame_sample | 1 | default | warm | xtim | 4,697.8 ns | 5,068.9 ns | 1.08 | 0.24 | 0.26 | win | win |
| rep-d9 | frame_sample | 1 | packed | warm | stim | 4,914.4 ns | 4,902.8 ns | 1.00 | 0.55 | 0.54 | win | win |
| rep-d9 | frame_sample | 1 | packed | warm | xtim | 4,914.4 ns | 4,902.8 ns | 1.00 | 0.25 | 0.25 | win | win |
| rep-d9 | frame_sample | 1024 | default | warm | xtim | 24.3 ns | 26.8 ns | 1.10 | 0.57 | 0.63 | win | win |
| rep-d9 | frame_sample | 1024 | packed | warm | xtim | 27.4 ns | 30.3 ns | 1.11 | 0.65 | 0.71 | win | win |
| rep-d9 | frame_sample | 64 | default | warm | stim | 143.0 ns | 132.6 ns | 0.93 | 0.43 | 0.40 | win | win |
| rep-d9 | frame_sample | 64 | default | warm | xtim | 143.0 ns | 132.6 ns | 0.93 | 0.42 | 0.39 | win | win |
| rep-d9 | frame_sample | 64 | packed | warm | stim | 138.4 ns | 136.2 ns | 0.98 | 0.38 | 0.37 | win | win |
| rep-d9 | frame_sample | 64 | packed | warm | xtim | 138.4 ns | 136.2 ns | 0.98 | 0.40 | 0.40 | win | win |
| rep-d9 | frame_setup |  |  | warm | stim | 0.0206 ms | 0.02 ms | 0.97 | 1.16 | 1.13 | loss | loss |
| rep-d9 | measure_sample | 1 | default | warm | stim | 5,140.6 ns | 5,411.2 ns | 1.05 | 0.49 | 0.52 | win | win |
| rep-d9 | measure_sample | 1 | packed | warm | stim | 5,746.9 ns | 5,453.0 ns | 0.95 | 0.54 | 0.51 | win | win |
| rep-d9 | measure_sample | 64 | default | warm | stim | 164.3 ns | 157.6 ns | 0.96 | 0.46 | 0.44 | win | win |
| rep-d9 | measure_sample | 64 | packed | warm | stim | 154.8 ns | 162.8 ns | 1.05 | 0.37 | 0.39 | win | win |
| rep-d9 | one_shot |  |  | warm | stim | 0.0174 ms | 0.0172 ms | 0.99 | 1.06 | 1.05 | loss | tie |
| rot-d11 | decode | 1 |  | warm | pymatching | 13,863.3 ns | 13,596.0 ns | 0.98 | 1.52 | 1.50 | loss | loss |
| rot-d11 | dem_sample | grown | default | warm | xtim | 150.6 ns | 150.0 ns | 1.00 | 0.76 | 0.76 | win | win |
| rot-d11 | dem_sample | grown | packed | warm | xtim | 82.9 ns | 83.8 ns | 1.01 | 0.42 | 0.42 | win | win |
| rot-d11 | dem_sample | 1024 | default | warm | xtim | 146.7 ns | 149.6 ns | 1.02 | 0.80 | 0.82 | win | win |
| rot-d11 | dem_sample | 1024 | packed | warm | xtim | 69.8 ns | 73.4 ns | 1.05 | 0.38 | 0.40 | win | win |
| rot-d11 | dem_sample | 1048576 | default | warm | xtim | 309.2 ns | 308.5 ns | 1.00 | 1.44 | 1.43 | loss | loss |
| rot-d11 | dem_sample | 65536 | default | warm | xtim | 141.1 ns | 139.5 ns | 0.99 | 0.73 | 0.72 | win | win |
| rot-d11 | frame_sample | 1 | default | warm | stim | 25,454.9 ns | 29,210.7 ns | 1.15 | 0.34 | 0.39 | win | win |
| rot-d11 | frame_sample | 1 | packed | warm | stim | 26,726.7 ns | 28,515.2 ns | 1.07 | 0.36 | 0.38 | win | win |
| rot-d11 | frame_sample | 1024 | default | warm | xtim | 228.2 ns | 227.6 ns | 1.00 | 0.27 | 0.27 | win | win |
| rot-d11 | frame_sample | 1024 | packed | warm | xtim | 185.2 ns | 183.8 ns | 0.99 | 0.22 | 0.21 | win | win |
| rot-d11 | frame_sample | 1048576 | default | warm | xtim | 472.9 ns | 466.0 ns | 0.99 | 1.06 | 1.05 | loss | loss |
| rot-d11 | frame_sample | 64 | default | warm | stim | 1,095.1 ns | 1,186.6 ns | 1.08 | 0.25 | 0.27 | win | win |
| rot-d11 | frame_sample | 64 | packed | warm | stim | 1,051.7 ns | 1,015.5 ns | 0.97 | 0.24 | 0.23 | win | win |
| rot-d11 | frame_setup |  |  | warm | stim | 0.109 ms | 0.1 ms | 0.92 | 0.57 | 0.52 | win | win |
| rot-d11 | measure_sample | 1 | default | warm | stim | 17,237.0 ns | 17,705.9 ns | 1.03 | 0.13 | 0.14 | win | win |
| rot-d11 | measure_sample | 1 | packed | warm | stim | 16,862.3 ns | 17,361.3 ns | 1.03 | 0.13 | 0.14 | win | win |
| rot-d11 | measure_sample | 64 | default | warm | stim | 809.8 ns | 784.4 ns | 0.97 | 0.15 | 0.15 | win | win |
| rot-d11 | measure_sample | 64 | packed | warm | stim | 685.4 ns | 649.3 ns | 0.95 | 0.12 | 0.11 | win | win |
| rot-d11-biased | decode | 1 |  | warm | pymatching | 24,235.9 ns | 24,276.6 ns | 1.00 | 2.32 | 2.33 | loss | loss |
| rot-d11-biased | dem_sample | grown | default | warm | xtim | 141.2 ns | 140.2 ns | 0.99 | 0.56 | 0.55 | win | win |
| rot-d11-biased | dem_sample | grown | packed | warm | xtim | 70.0 ns | 75.3 ns | 1.08 | 0.28 | 0.30 | win | win |
| rot-d11-biased | dem_sample | 1024 | default | warm | xtim | 137.3 ns | 143.7 ns | 1.05 | 0.58 | 0.61 | win | win |
| rot-d11-biased | dem_sample | 1024 | packed | warm | xtim | 59.4 ns | 63.2 ns | 1.06 | 0.25 | 0.27 | win | win |
| rot-d11-biased | dem_sample | 1048576 | default | warm | xtim | 299.7 ns | 303.2 ns | 1.01 | 1.12 | 1.13 | loss | loss |
| rot-d11-biased | dem_sample | 1048576 | packed | warm | xtim | 75.6 ns | 76.5 ns | 1.01 | 0.28 | 0.29 | win | win |
| rot-d11-biased | dem_sample | 65536 | default | warm | xtim | 132.5 ns | 130.9 ns | 0.99 | 0.53 | 0.53 | win | win |
| rot-d11-biased | dem_sample | 65536 | packed | warm | xtim | 61.5 ns | 62.2 ns | 1.01 | 0.25 | 0.25 | win | win |
| rot-d11-biased | frame_sample | 1048576 | default | warm | xtim | 933.8 ns | 927.7 ns | 0.99 | 1.78 | 1.77 | loss | loss |
| rot-d11-biased | frame_sample | 1048576 | packed | warm | xtim | 628.7 ns | 620.7 ns | 0.99 | 1.20 | 1.18 | loss | loss |
| rot-d11-biased | frame_setup |  |  | warm | stim | 4.1 ms | 3.94 ms | 0.96 | 2.08 | 2.00 | loss | loss |
| rot-d11-p0.01 | dem_sample | grown | default | warm | xtim | 620.2 ns | 658.2 ns | 1.06 | 0.39 | 0.42 | win | win |
| rot-d11-p0.01 | dem_sample | grown | packed | warm | xtim | 539.7 ns | 541.9 ns | 1.00 | 0.34 | 0.34 | win | win |
| rot-d11-p0.01 | dem_sample | 1024 | default | warm | xtim | 629.1 ns | 618.3 ns | 0.98 | 0.39 | 0.39 | win | win |
| rot-d11-p0.01 | dem_sample | 1024 | packed | warm | xtim | 548.7 ns | 537.4 ns | 0.98 | 0.34 | 0.34 | win | win |
| rot-d11-p0.01 | dem_sample | 1048576 | default | warm | xtim | 820.1 ns | 835.4 ns | 1.02 | 0.51 | 0.52 | win | win |
| rot-d11-p0.01 | dem_sample | 1048576 | packed | warm | xtim | 551.9 ns | 552.1 ns | 1.00 | 0.34 | 0.34 | win | win |
| rot-d11-p0.01 | dem_sample | 65536 | default | warm | xtim | 619.8 ns | 611.0 ns | 0.99 | 0.40 | 0.39 | win | win |
| rot-d11-p0.01 | dem_sample | 65536 | packed | warm | xtim | 547.5 ns | 548.7 ns | 1.00 | 0.35 | 0.35 | win | win |
| rot-d11-p0.01 | frame_sample | 1 | default | warm | stim | 40,369.4 ns | 40,132.9 ns | 0.99 | 0.51 | 0.51 | win | win |
| rot-d11-p0.01 | frame_sample | 1 | packed | warm | stim | 40,681.3 ns | 40,041.3 ns | 0.98 | 0.50 | 0.50 | win | win |
| rot-d11-p0.01 | frame_sample | 64 | default | warm | stim | 5,675.6 ns | 5,753.0 ns | 1.01 | 0.80 | 0.82 | win | win |
| rot-d11-p0.01 | frame_sample | 64 | packed | warm | stim | 5,662.8 ns | 5,837.3 ns | 1.03 | 0.78 | 0.80 | win | win |
| rot-d11-p0.01 | frame_setup |  |  | warm | stim | 0.118 ms | 0.123 ms | 1.04 | 0.60 | 0.62 | win | win |
| rot-d11-p0.01 | measure_sample | 1 | default | warm | stim | 28,131.5 ns | 28,832.4 ns | 1.02 | 0.21 | 0.21 | win | win |
| rot-d11-p0.01 | measure_sample | 1 | packed | warm | stim | 27,895.6 ns | 28,641.3 ns | 1.03 | 0.19 | 0.20 | win | win |
| rot-d11-p0.01 | measure_sample | 64 | default | warm | stim | 2,131.4 ns | 2,053.9 ns | 0.96 | 0.27 | 0.26 | win | win |
| rot-d11-p0.01 | measure_sample | 64 | packed | warm | stim | 1,984.7 ns | 1,949.7 ns | 0.98 | 0.22 | 0.21 | win | win |
| rot-d21 | dem_sample | grown | default | warm | xtim | 1,059.6 ns | 1,058.6 ns | 1.00 | 0.53 | 0.53 | win | win |
| rot-d21 | dem_sample | 1024 | default | warm | xtim | 1,264.4 ns | 1,165.2 ns | 0.92 | 0.70 | 0.64 | win | win |
| rot-d21 | dem_sample | 1024 | packed | warm | xtim | 706.2 ns | 713.8 ns | 1.01 | 0.39 | 0.39 | win | win |
| rot-d21 | dem_sample | 1048576 | default | warm | xtim | - | - | - | - | - | failed | failed (too large: 9.7 GB, over 2.0 GB, packed output runs here) |
| rot-d21 | dem_sample | 65536 | default | warm | xtim | 2,426.5 ns | 2,377.7 ns | 0.98 | 1.20 | 1.18 | loss | loss |
| rot-d21 | frame_sample | 1 | default | warm | stim | 165,842.2 ns | 160,510.0 ns | 0.97 | 0.35 | 0.34 | win | win |
| rot-d21 | frame_sample | 1 | packed | warm | stim | 164,828.1 ns | 161,262.8 ns | 0.98 | 0.35 | 0.34 | win | win |
| rot-d21 | frame_sample | 1048576 | default | warm | xtim | - | - | - | - | - | failed | failed (too large: 9.7 GB, over 2.0 GB, packed output runs here) |
| rot-d21 | frame_sample | 64 | default | warm | stim | 7,306.9 ns | 6,821.0 ns | 0.93 | 0.28 | 0.26 | win | win |
| rot-d21 | frame_sample | 65536 | default | warm | xtim | 3,369.6 ns | 3,439.4 ns | 1.02 | 0.77 | 0.79 | win | win |
| rot-d21 | frame_setup |  |  | warm | stim | 0.731 ms | 0.728 ms | 1.00 | 0.61 | 0.61 | win | win |
| rot-d21 | measure_sample | 1 | default | warm | stim | 92,881.0 ns | 98,153.3 ns | 1.06 | 0.12 | 0.13 | win | win |
| rot-d21 | measure_sample | 1 | packed | warm | stim | 97,869.6 ns | 98,761.5 ns | 1.01 | 0.13 | 0.13 | win | win |
| rot-d21 | measure_sample | 1024 | default | warm | stim | 6,125.6 ns | 6,366.9 ns | 1.04 | 0.21 | 0.22 | win | win |
| rot-d21 | measure_sample | 64 | default | warm | stim | 6,716.3 ns | 6,589.7 ns | 0.98 | 0.20 | 0.20 | win | win |
| rot-d3 | decode | 1 |  | warm | pymatching | 8,596.0 ns | 8,821.2 ns | 1.03 | 3.56 | 3.66 | loss | loss |
| rot-d3 | decode | 64 |  | warm | pymatching | 136.6 ns | 138.1 ns | 1.01 | 1.41 | 1.43 | loss | loss |
| rot-d3 | dem_sample | grown | default | warm | xtim | 3.3 ns | 3.5 ns | 1.07 | 0.47 | 0.50 | win | win |
| rot-d3 | dem_sample | 1024 | default | warm | xtim | 6.2 ns | 5.2 ns | 0.84 | 0.70 | 0.58 | win | win |
| rot-d3 | dem_sample | 1024 | packed | warm | xtim | 6.2 ns | 5.0 ns | 0.81 | 0.70 | 0.57 | win | win |
| rot-d3 | frame_sample | 1 | default | warm | stim | 3,955.7 ns | 4,014.1 ns | 1.01 | 0.64 | 0.65 | win | win |
| rot-d3 | frame_sample | 1 | default | warm | xtim | 3,955.7 ns | 4,014.1 ns | 1.01 | 0.33 | 0.33 | win | win |
| rot-d3 | frame_sample | 1 | packed | warm | stim | 4,129.9 ns | 4,212.1 ns | 1.02 | 0.67 | 0.68 | win | win |
| rot-d3 | frame_sample | 1 | packed | warm | xtim | 4,129.9 ns | 4,212.1 ns | 1.02 | 0.34 | 0.35 | win | win |
| rot-d3 | frame_sample | 1024 | default | warm | stim | 21.0 ns | 21.6 ns | 1.03 | 0.31 | 0.32 | win | win |
| rot-d3 | frame_sample | 1024 | default | warm | xtim | 21.0 ns | 21.6 ns | 1.03 | 0.69 | 0.71 | win | win |
| rot-d3 | frame_sample | 1024 | packed | warm | stim | 22.4 ns | 24.4 ns | 1.09 | 0.28 | 0.30 | win | win |
| rot-d3 | frame_sample | 1024 | packed | warm | xtim | 22.4 ns | 24.4 ns | 1.09 | 0.74 | 0.81 | win | win |
| rot-d3 | frame_sample | 64 | default | warm | stim | 99.0 ns | 94.4 ns | 0.95 | 0.61 | 0.58 | win | win |
| rot-d3 | frame_sample | 64 | default | warm | xtim | 99.0 ns | 94.4 ns | 0.95 | 0.47 | 0.45 | win | win |
| rot-d3 | frame_sample | 64 | packed | warm | stim | 99.3 ns | 92.0 ns | 0.93 | 0.58 | 0.54 | win | win |
| rot-d3 | frame_sample | 64 | packed | warm | xtim | 99.3 ns | 92.0 ns | 0.93 | 0.47 | 0.44 | win | win |
| rot-d3 | frame_setup |  |  | warm | stim | 0.0174 ms | 0.0164 ms | 0.94 | 1.27 | 1.19 | loss | loss |
| rot-d3 | measure_sample | 1 | default | warm | stim | 4,595.6 ns | 4,643.1 ns | 1.01 | 0.69 | 0.70 | win | win |
| rot-d3 | measure_sample | 1 | packed | warm | stim | 4,908.1 ns | 4,792.1 ns | 0.98 | 0.74 | 0.72 | win | win |
| rot-d3 | measure_sample | 1024 | default | warm | stim | 39.9 ns | 39.7 ns | 1.00 | 0.45 | 0.45 | win | win |
| rot-d3 | measure_sample | 1024 | packed | warm | stim | 39.5 ns | 40.2 ns | 1.02 | 0.37 | 0.37 | win | win |
| rot-d3 | measure_sample | 64 | default | warm | stim | 115.0 ns | 116.3 ns | 1.01 | 0.59 | 0.60 | win | win |
| rot-d3 | measure_sample | 64 | packed | warm | stim | 121.6 ns | 118.2 ns | 0.97 | 0.58 | 0.56 | win | win |
| rot-d3-r5000 | dem_sample | grown | default | warm | xtim | 5,840.9 ns | 5,752.6 ns | 0.98 | 0.59 | 0.58 | win | win |
| rot-d3-r5000 | dem_sample | 1024 | default | warm | xtim | 6,083.8 ns | 5,910.7 ns | 0.97 | 0.72 | 0.70 | win | win |
| rot-d3-r5000 | dem_sample | 1024 | packed | warm | xtim | 3,937.7 ns | 3,901.1 ns | 0.99 | 0.46 | 0.46 | win | win |
| rot-d3-r5000 | dem_sample | 65536 | default | warm | stim | - | - | - | - | - | failed | failed (too large: 2.6 GB, over 2.0 GB, packed output runs here) |
| rot-d3-r5000 | dem_sample | 65536 | default | warm | xtim | - | - | - | - | - | failed | failed (too large: 2.6 GB, over 2.0 GB, packed output runs here) |
| rot-d3-r5000 | frame_sample | 1 | default | warm | stim | 795,133.2 ns | 821,455.8 ns | 1.03 | 0.20 | 0.21 | win | win |
| rot-d3-r5000 | frame_sample | 1 | packed | warm | stim | 798,623.0 ns | 838,589.9 ns | 1.05 | 0.21 | 0.22 | win | win |
| rot-d3-r5000 | frame_sample | 1024 | packed | warm | xtim | 7,430.8 ns | 7,860.4 ns | 1.06 | 0.19 | 0.20 | win | win |
| rot-d3-r5000 | frame_sample | 64 | default | warm | stim | 41,711.8 ns | 42,868.6 ns | 1.03 | 0.24 | 0.25 | win | win |
| rot-d3-r5000 | frame_sample | 64 | packed | warm | stim | 39,893.8 ns | 40,392.0 ns | 1.01 | 0.22 | 0.22 | win | win |
| rot-d3-r5000 | frame_sample | 65536 | default | warm | stim | - | - | - | - | - | failed | failed (too large: 2.6 GB, over 2.0 GB, packed output runs here) |
| rot-d3-r5000 | frame_sample | 65536 | default | warm | xtim | - | - | - | - | - | failed | failed (too large: 2.6 GB, over 2.0 GB, packed output runs here) |
| rot-d3-r5000 | frame_setup |  |  | warm | stim | 4.13 ms | 4.3 ms | 1.04 | 0.46 | 0.48 | win | win |
| rot-d3-r5000 | loop_dem |  |  | warm | stim | 157 ms | 151 ms | 0.96 | 158.05 | 152.02 | loss | loss |
| rot-d3-r5000 | measure_sample | 65536 | default | warm | stim | - | - | - | - | - | failed | failed (too large: 2.6 GB, over 2.0 GB, packed output runs here) |
| rot-d3-r5000 | read |  |  | warm | stim | 0.0569 ms | 0.0592 ms | 1.04 | 2.75 | 2.85 | loss | loss |
| rot-d5 | decode | 1 |  | warm | pymatching | 9,356.1 ns | 9,382.0 ns | 1.00 | 3.40 | 3.40 | loss | loss |
| rot-d5 | dem_sample | grown | default | warm | xtim | 23.0 ns | 23.1 ns | 1.00 | 1.14 | 1.15 | loss | loss |
| rot-d5 | dem_sample | 1024 | default | warm | xtim | 12.7 ns | 12.5 ns | 0.98 | 0.60 | 0.59 | win | win |
| rot-d5 | dem_sample | 1024 | packed | warm | xtim | 11.6 ns | 9.7 ns | 0.84 | 0.55 | 0.46 | win | win |
| rot-d5 | dem_sample | 1048576 | default | warm | xtim | 22.7 ns | 22.9 ns | 1.01 | 1.10 | 1.12 | loss | loss |
| rot-d5 | dem_sample | 65536 | default | warm | xtim | 10.9 ns | 11.0 ns | 1.01 | 0.57 | 0.58 | win | win |
| rot-d5 | frame_sample | 1 | default | warm | stim | 5,829.8 ns | 5,682.4 ns | 0.97 | 0.49 | 0.48 | win | win |
| rot-d5 | frame_sample | 1 | default | warm | xtim | 5,829.8 ns | 5,682.4 ns | 0.97 | 0.11 | 0.11 | win | win |
| rot-d5 | frame_sample | 1 | packed | warm | stim | 5,825.2 ns | 5,796.2 ns | 1.00 | 0.49 | 0.49 | win | win |
| rot-d5 | frame_sample | 1 | packed | warm | xtim | 5,825.2 ns | 5,796.2 ns | 1.00 | 0.11 | 0.11 | win | win |
| rot-d5 | frame_sample | 1024 | default | warm | xtim | 41.4 ns | 41.7 ns | 1.01 | 0.47 | 0.47 | win | win |
| rot-d5 | frame_sample | 1024 | packed | warm | xtim | 42.3 ns | 43.2 ns | 1.02 | 0.48 | 0.49 | win | win |
| rot-d5 | frame_sample | 64 | default | warm | stim | 207.9 ns | 193.7 ns | 0.93 | 0.43 | 0.40 | win | win |
| rot-d5 | frame_sample | 64 | default | warm | xtim | 207.9 ns | 193.7 ns | 0.93 | 0.24 | 0.23 | win | win |
| rot-d5 | frame_sample | 64 | packed | warm | stim | 192.6 ns | 196.0 ns | 1.02 | 0.36 | 0.37 | win | win |
| rot-d5 | frame_sample | 64 | packed | warm | xtim | 192.6 ns | 196.0 ns | 1.02 | 0.22 | 0.23 | win | win |
| rot-d5 | frame_sample | 65536 | default | warm | xtim | 20.5 ns | 20.6 ns | 1.00 | 0.49 | 0.49 | win | win |
| rot-d5 | frame_setup |  |  | warm | stim | 0.0247 ms | 0.0258 ms | 1.05 | 1.07 | 1.12 | loss | loss |
| rot-d5 | measure_sample | 1 | default | warm | stim | 5,776.9 ns | 5,835.3 ns | 1.01 | 0.37 | 0.37 | win | win |
| rot-d5 | measure_sample | 1 | packed | warm | stim | 6,298.1 ns | 5,703.6 ns | 0.91 | 0.39 | 0.36 | win | win |
| rot-d5 | measure_sample | 64 | default | warm | stim | 208.8 ns | 205.6 ns | 0.98 | 0.34 | 0.34 | win | win |
| rot-d5 | measure_sample | 64 | packed | warm | stim | 207.9 ns | 217.6 ns | 1.05 | 0.30 | 0.32 | win | win |
| rot-d5-r1000 | dem_sample | grown | default | warm | xtim | 3,699.6 ns | 3,292.8 ns | 0.89 | 0.67 | 0.59 | win | win |
| rot-d5-r1000 | dem_sample | 1024 | default | warm | xtim | 3,385.0 ns | 3,365.5 ns | 0.99 | 0.63 | 0.63 | win | win |
| rot-d5-r1000 | dem_sample | 1024 | packed | warm | xtim | 2,352.4 ns | 2,113.1 ns | 0.90 | 0.44 | 0.39 | win | win |
| rot-d5-r1000 | dem_sample | 65536 | default | warm | xtim | 8,066.0 ns | 6,803.5 ns | 0.84 | 1.39 | 1.17 | loss | loss |
| rot-d5-r1000 | frame_sample | 1 | default | warm | stim | 450,493.1 ns | 468,397.4 ns | 1.04 | 0.28 | 0.30 | win | win |
| rot-d5-r1000 | frame_sample | 1 | packed | warm | stim | 449,279.3 ns | 482,911.3 ns | 1.07 | 0.28 | 0.30 | win | win |
| rot-d5-r1000 | frame_sample | 1024 | packed | warm | xtim | 4,641.4 ns | 4,654.8 ns | 1.00 | 0.21 | 0.21 | win | win |
| rot-d5-r1000 | frame_sample | 64 | default | warm | stim | 22,864.8 ns | 22,290.0 ns | 0.97 | 0.28 | 0.28 | win | win |
| rot-d5-r1000 | frame_sample | 64 | packed | warm | stim | 21,602.7 ns | 20,528.6 ns | 0.95 | 0.26 | 0.24 | win | win |
| rot-d5-r1000 | frame_setup |  |  | warm | stim | 2.12 ms | 2.08 ms | 0.98 | 0.60 | 0.59 | win | win |
| rot-d5-r1000 | loop_dem |  |  | warm | stim | 81.4 ms | 82.5 ms | 1.01 | 21.99 | 22.31 | loss | loss |
| rot-d5-r1000 | measure_sample | 1 | default | warm | stim | 256,015.6 ns | 262,643.7 ns | 1.03 | 0.12 | 0.12 | win | win |
| rot-d5-r1000 | measure_sample | 1 | packed | warm | stim | 245,719.2 ns | 259,893.8 ns | 1.06 | 0.11 | 0.12 | win | win |
| rot-d5-r1000 | measure_sample | 64 | default | warm | stim | 14,446.7 ns | 14,624.0 ns | 1.01 | 0.16 | 0.16 | win | win |
| rot-d5-r1000 | measure_sample | 64 | packed | warm | stim | 12,789.2 ns | 12,410.6 ns | 0.97 | 0.13 | 0.13 | win | win |
| rot-d5-r1000 | read |  |  | warm | stim | 0.0772 ms | 0.0818 ms | 1.06 | 1.95 | 2.08 | loss | loss |

## Cells slower than on 495ad40c, confirmed in turns (ABBA three times, both halves over 3 percent)

### default: 4 of 39 timed again

| circuit | step | batch | output | mode | measure | 495ad40c | 0a29098e | new / old | still won against | no longer won against |
|---|---|---:|---|---|---|---:|---:|---:|---|---|
| rep-d81 | measure_sample | 1048576 | packed | warm | time | 3,670.7 ns | 3,905.5 ns | 1.06 | stim | - |
| rot-d3 | measure_sample | 65536 | packed | first | time | 66.5 ns | 69.6 ns | 1.05 | stim | - |
| rep-d9 | measure_sample | 64 | default | warm | time | 945.3 ns | 986.5 ns | 1.04 | - | - |
| rot-d3 | measure_sample | 64 | packed | warm | time | 1,224.1 ns | 1,267.1 ns | 1.04 | - | - |

### switches: 61 of 67 timed again

| circuit | step | batch | output | mode | measure | 495ad40c | 0a29098e | new / old | still won against | no longer won against |
|---|---|---:|---|---|---|---:|---:|---:|---|---|
| rot-d11-biased | dem_sample | 1024 | packed | first | time | 185.5 ns | 379.5 ns | 2.05 | xtim | - |
| rep-d81 | dem_sample | 1024 | packed | first | time | 508.3 ns | 869.7 ns | 1.71 | - | xtim |
| rot-d21 | dem_sample | 1024 | packed | first | time | 1,192.8 ns | 1,992.9 ns | 1.67 | - | xtim |
| rot-d11 | dem_sample | 1024 | packed | first | time | 188.2 ns | 302.1 ns | 1.61 | xtim | - |
| rot-d11-biased | dem_sample | 1024 | default | first | time | 449.3 ns | 627.2 ns | 1.40 | - | xtim |
| rep-d81 | measure_sample | 1 | default | first | time | 12,985,117.5 ns | 17,488,249.0 ns | 1.35 | - | - |
| rep-d81 | measure_sample | 1 | packed | first | time | 13,012,890.5 ns | 17,452,422.0 ns | 1.34 | - | - |
| rot-d5 | measure_sample | 1 | packed | first | time | 9,538,485.0 ns | 12,435,206.5 ns | 1.30 | - | - |
| rep-d9 | measure_sample | 1024 | packed | first | time | 9,607.2 ns | 12,520.3 ns | 1.30 | - | - |
| rot-d21 | measure_sample | 1 | packed | first | time | 18,222,308.5 ns | 23,666,407.5 ns | 1.30 | - | - |
| rot-d5 | measure_sample | 1 | default | first | time | 9,887,957.0 ns | 12,800,189.5 ns | 1.29 | - | - |
| rot-d5 | measure_sample | 1024 | default | first | time | 9,710.0 ns | 12,557.6 ns | 1.29 | - | - |
| rot-d3 | measure_sample | 1 | default | first | time | 9,785,840.5 ns | 12,651,715.5 ns | 1.29 | - | - |
| rep-d81 | measure_sample | 1024 | packed | first | time | 17,325.7 ns | 22,350.0 ns | 1.29 | - | - |
| rep-d9 | measure_sample | 1 | default | first | time | 9,893,502.0 ns | 12,759,853.5 ns | 1.29 | - | - |
| rot-d21 | measure_sample | 1 | default | first | time | 18,287,721.5 ns | 23,521,738.5 ns | 1.29 | - | - |
| rot-d3 | measure_sample | 1 | packed | first | time | 9,828,704.0 ns | 12,554,799.5 ns | 1.28 | - | - |
| rot-d3 | measure_sample | 1024 | default | first | time | 9,728.5 ns | 12,407.5 ns | 1.28 | - | - |
| rot-d5 | measure_sample | 1024 | packed | first | time | 9,466.1 ns | 12,057.0 ns | 1.27 | - | - |
| rep-d9 | measure_sample | 1024 | default | first | time | 9,827.8 ns | 12,517.0 ns | 1.27 | - | - |
| rot-d11-p0.01 | measure_sample | 1 | default | first | time | 10,872,526.0 ns | 13,789,900.0 ns | 1.27 | - | - |
| rep-d9 | measure_sample | 1 | packed | first | time | 9,657,898.5 ns | 12,228,743.0 ns | 1.27 | - | - |
| rot-d3 | measure_sample | 1024 | packed | first | time | 10,025.1 ns | 12,658.5 ns | 1.26 | - | - |
| rot-d11 | measure_sample | 1 | default | first | time | 11,181,000.5 ns | 14,110,002.5 ns | 1.26 | - | - |
| rot-d11-p0.01 | measure_sample | 1 | packed | first | time | 10,925,783.0 ns | 13,642,730.0 ns | 1.25 | - | - |
| rot-d11 | measure_sample | 1 | packed | first | time | 11,083,187.5 ns | 13,811,875.0 ns | 1.25 | - | - |
| rot-d11 | measure_sample | 1024 | packed | first | time | 11,727.4 ns | 14,477.6 ns | 1.23 | - | - |
| rot-d11 | dem_sample | 1024 | default | first | time | 448.0 ns | 548.2 ns | 1.22 | - | - |
| rot-d3 | measure_sample | 65536 | packed | first | time | 177.0 ns | 216.4 ns | 1.22 | - | - |
| rot-d11-p0.01 | measure_sample | 1024 | packed | first | time | 13,148.2 ns | 16,016.5 ns | 1.22 | - | - |
| rot-d3 | measure_sample | 65536 | default | first | time | 190.4 ns | 231.8 ns | 1.22 | - | - |
| rot-d21 | dem_sample | 1024 | default | first | time | 3,260.4 ns | 3,958.7 ns | 1.21 | - | - |
| rep-d81 | dem_sample | 1024 | default | first | time | 1,715.6 ns | 2,078.1 ns | 1.21 | - | - |
| rot-d11-biased | measure_sample | 1024 | packed | first | time | 15,370.3 ns | 18,589.9 ns | 1.21 | - | - |
| rot-d11 | measure_sample | 1024 | default | first | time | 12,571.2 ns | 15,169.9 ns | 1.21 | - | - |
| rot-d21 | measure_sample | 1024 | packed | first | time | 26,978.4 ns | 32,546.4 ns | 1.21 | - | - |
| rot-d11-biased | measure_sample | 1 | default | first | time | 15,340,249.0 ns | 18,293,945.5 ns | 1.19 | - | - |
| rot-d11-p0.01 | measure_sample | 1024 | default | first | time | 13,839.9 ns | 16,345.4 ns | 1.18 | - | - |
| rot-d11-biased | measure_sample | 1024 | default | first | time | 17,269.1 ns | 20,374.6 ns | 1.18 | - | - |
| rot-d21 | measure_sample | 1024 | default | first | time | 32,176.5 ns | 37,808.2 ns | 1.18 | - | - |
| rot-d11-biased | measure_sample | 1 | packed | first | time | 15,200,607.5 ns | 17,774,712.5 ns | 1.17 | - | - |
| fresh-rot-d11 | frame_sample | 1 | packed | warm | time | 28,274.7 ns | 31,377.8 ns | 1.11 | stim, xtim | - |
| rot-d21 | measure_sample | 1 | packed | first | memory | 60.1 MiB | 65.9 MiB | 1.10 | - | - |
| rot-d21 | measure_sample | 1 | default | first | memory | 60.1 MiB | 65.9 MiB | 1.10 | - | - |
| fresh-rot-d11 | frame_sample | 1 | default | warm | time | 28,709.8 ns | 31,352.8 ns | 1.09 | stim, xtim | - |
| rep-d9 | dem_sample | 1024 | default | warm | time | 8.8 ns | 9.5 ns | 1.09 | - | xtim |
| rot-d21 | measure_sample | 1024 | packed | first | memory | 69.0 MiB | 74.9 MiB | 1.08 | - | - |
| rep-d81 | measure_sample | 1 | packed | first | memory | 53.9 MiB | 58.2 MiB | 1.08 | - | - |
| rep-d81 | measure_sample | 1 | default | first | memory | 53.9 MiB | 58.2 MiB | 1.08 | - | - |
| fresh-rot-d5 | frame_sample | 1 | default | warm | time | 5,771.4 ns | 6,197.4 ns | 1.07 | stim, xtim | - |
| rep-d81 | measure_sample | 1024 | packed | first | memory | 59.2 MiB | 63.5 MiB | 1.07 | - | - |
| rep-d9 | frame_sample | 1024 | packed | warm | time | 27.3 ns | 29.3 ns | 1.07 | stim, xtim | - |
| rot-d21 | measure_sample | 1024 | default | first | memory | 87.9 MiB | 93.8 MiB | 1.07 | - | - |
| rot-d3 | dem_sample | grown | default | warm | time | 3.2 ns | 3.4 ns | 1.07 | xtim | - |
| rot-d21 | frame_sample | 1 | default | first | time | 3,096,451.5 ns | 3,285,900.5 ns | 1.06 | xtim | - |
| rep-d81 | measure_sample | 1024 | default | first | memory | 71.2 MiB | 75.5 MiB | 1.06 | - | - |
| rot-d11 | frame_sample | 1 | default | warm | time | 25,227.8 ns | 26,675.4 ns | 1.06 | stim, xtim | - |
| rep-d9 | frame_sample | 1024 | default | warm | time | 26.7 ns | 28.2 ns | 1.06 | stim, xtim | - |
| rot-d3 | dem_sample | 65536 | packed | first | time | 6.7 ns | 7.0 ns | 1.04 | xtim | - |
| rep-d9 | dem_sample | grown | packed | warm | time | 5.2 ns | 5.4 ns | 1.04 | xtim | - |
| rot-d3 | dem_sample | grown | packed | warm | time | 2.7 ns | 2.8 ns | 1.04 | xtim | - |

## Which switch

One-order check, 5 processes each, rot-d5 measure_sample 1 shot and rot-d11-biased dem_sample 1024 shots, first call, packed.

| switch set | measure_sample 495ad40c | 0a29098e | dem_sample per shot 495ad40c | 0a29098e |
|---|---:|---:|---:|---:|
| none | 1.40 ms | 1.49 ms | 735 ns | 722 ns |
| SDIM_DEM_EVENTS | 1.55 ms | 1.51 ms | 215 ns | 396 ns |
| SDIM_FRAME_EVENTS | 10.7 ms | 11.4 ms | 810 ns | 767 ns |
| SDIM_RECORD_FILLS | 12.1 ms | 15.0 ms | 819 ns | 748 ns |
