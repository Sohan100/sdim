# sdim 495ad40c against 750c0bfe

Warm calls, 1 thread, time only. Peak memory was not compared. A cell is listed when the median is more than 3 % slower in both run orders. The numbers are the two ratios new / base. The second half of each part times the listed cells again in turns.

## Both orders, one pass

```
## defaults
rep-d81 frame_setup None None warm 1 time 1.152 1.124
rot-d11-biased decode 64 None warm 1 time 1.098 1.095
rep-d9 measure_sample 65536 packed warm 1 time 1.073 1.101
rep-d9 measure_sample grown packed warm 1 time 1.069 1.128
rot-d11-biased decode grown None warm 1 time 1.079 1.056
rot-d11-q5 dem_sample 1024 default warm 1 time 1.036 1.058
rot-d21 frame_sample 1024 packed warm 1 time 1.076 1.034
rot-d11-p0.01 frame_setup None None warm 1 time 1.092 1.032
rot-d5 frame_sample 65536 packed warm 1 time 1.050 1.031
rot-d11-q5 frame_sample 64 default warm 1 time 1.030 1.119
== 10 of 390
## switches
rot-d11-q3 decode 1 None warm 1 time 5.222 5.518
rot-d11-biased frame_sample 65536 packed warm 1 time 1.740 1.719
rot-d11-biased frame_sample grown packed warm 1 time 1.666 1.706
rot-d11-biased frame_setup None None warm 1 time 1.583 1.651
rot-d11-biased frame_sample 65536 default warm 1 time 1.544 1.540
rot-d11-biased frame_sample grown default warm 1 time 1.536 1.611
rot-d11-q5 decode 1 None warm 1 time 1.274 1.360
rot-d11-q3 decode 64 None warm 1 time 1.199 1.187
rep-d9 measure_sample grown packed warm 1 time 1.159 1.168
rot-d3 dem_setup None None warm 1 time 1.196 1.149
rot-d11-biased decode 64 None warm 1 time 1.078 1.107
rot-d11-q5 build None None warm 1 time 1.041 1.048
rot-d11-biased decode grown None warm 1 time 1.066 1.036
== 13 of 390
## switches extra
rot-d11-biased frame_sample 1048576 packed warm 1 time 1.758 1.649
rot-d11-biased frame_sample 1048576 default warm 1 time 1.426 1.371
rep-d9 measure_sample 1048576 packed warm 1 time 1.186 1.191
rot-d5-r1000 frame_sample 65536 default warm 1 time 1.110 1.088
rep-d9 measure_sample 1048576 default warm 1 time 1.057 1.066
== 5 of 188
```

## Timed again in turns, slower-defaults


| circuit | step | batch | output | mode | threads | measure | base | new | new - base | new / base | halves |
|---|---|---:|---|---|---:|---|---:|---:|---:|---:|---|
| rep-d9 | measure_sample | grown | packed | warm | 1 | time | 0.034 us | 0.038 us | 0.004 us | 1.125 | 1.121, 1.129 |
| rep-d81 | frame_setup |  |  | warm | 1 | time | 7.74 ms | 8.62 ms | 0.879 ms | 1.114 | 1.088, 1.138 |
| rep-d9 | measure_sample | 65536 | packed | warm | 1 | time | 0.034 us | 0.038 us | 0.004 us | 1.110 | 1.100, 1.119 |
| rot-d11-p0.01 | frame_setup |  |  | warm | 1 | time | 2.24 ms | 2.44 ms | 0.193 ms | 1.086 | 1.132, 1.059 |
| rot-d11-biased | decode | grown |  | warm | 1 | time | 2.921 us | 3.048 us | 0.127 us | 1.043 | 1.031, 1.050 |

## Timed again in turns, slower-switches


| circuit | step | batch | output | mode | threads | measure | base | new | new - base | new / base | halves |
|---|---|---:|---|---|---:|---|---:|---:|---:|---:|---|
| rot-d11-q3 | decode | 1 |  | warm | 1 | time | 58.038 us | 307.063 us | 249.025 us | 5.291 | 5.224, 5.394 |
| rot-d11-biased | frame_sample | grown | packed | warm | 1 | time | 0.351 us | 0.591 us | 0.240 us | 1.685 | 1.698, 1.673 |
| rot-d11-biased | frame_sample | 65536 | packed | warm | 1 | time | 0.359 us | 0.601 us | 0.242 us | 1.675 | 1.670, 1.680 |
| rot-d11-biased | frame_sample | grown | default | warm | 1 | time | 0.428 us | 0.677 us | 0.249 us | 1.583 | 1.624, 1.560 |
| rot-d11-biased | frame_sample | 65536 | default | warm | 1 | time | 0.440 us | 0.683 us | 0.243 us | 1.551 | 1.558, 1.542 |
| rot-d11-biased | frame_setup |  |  | warm | 1 | time | 2.75 ms | 4.18 ms | 1.44 ms | 1.523 | 1.517, 1.530 |
| rot-d11-q5 | decode | 1 |  | warm | 1 | time | 287.366 us | 368.143 us | 80.777 us | 1.281 | 1.294, 1.282 |
| rot-d11-q3 | decode | 64 |  | warm | 1 | time | 104.917 us | 126.344 us | 21.427 us | 1.204 | 1.189, 1.256 |
| rep-d9 | measure_sample | grown | packed | warm | 1 | time | 0.033 us | 0.039 us | 0.006 us | 1.200 | 1.194, 1.240 |
| rot-d3 | dem_setup |  |  | warm | 1 | time | 0.0323 ms | 0.037 ms | 0.00471 ms | 1.146 | 1.135, 1.091 |

## Timed again in turns, slower-switches-extra


| circuit | step | batch | output | mode | threads | measure | base | new | new - base | new / base | halves |
|---|---|---:|---|---|---:|---|---:|---:|---:|---:|---|
| rot-d11-biased | frame_sample | 1048576 | packed | warm | 1 | time | 0.339 us | 0.583 us | 0.244 us | 1.722 | 1.741, 1.713 |
| rot-d11-biased | frame_sample | 1048576 | default | warm | 1 | time | 0.660 us | 0.920 us | 0.259 us | 1.393 | 1.502, 1.358 |
| rep-d9 | measure_sample | 1048576 | packed | warm | 1 | time | 0.032 us | 0.038 us | 0.006 us | 1.185 | 1.189, 1.193 |
| rot-d5-r1000 | frame_sample | 65536 | default | warm | 1 | time | 9.931 us | 10.319 us | 0.389 us | 1.039 | 1.048, 1.030 |
