# Cells 1dba9b75 is slower than 750c0bfe in both orders by more than 5 % (one pass, not yet timed again)

| circuit | step | batch | output | smaller of the two ratios |
|---|---|---:|---|---:|
| rot-d5 | dem_sample | 65536 | int64 | 1.44 |
| rot-d5 | dem_sample | 65536 | packed | 1.33 |
| rot-d5 | dem_sample | 1 | packed | 1.31 |
| rot-d5 | measure_sample | 65536 | int64 | 1.28 |
| rot-d5 | dem_sample | 64 | default | 1.27 |
| rot-d11 | frame_sample | 65536 | int64 | 1.27 |
| rot-d11-q3 | measure_sample | 64 | int64 | 1.24 |
| rot-d11-q5 | one_shot |  |  | 1.23 |
| rot-d5 | measure_sample | 65536 | default | 1.21 |
| rot-d11-q5 | one_shot_again |  |  | 1.21 |
| rot-d11 | frame_sample | 64 | int64 | 1.20 |
| rot-d11-q5 | dem_sample | 1024 | default | 1.18 |
| rot-d5 | dem_sample | 1 | int64 | 1.18 |
| rep-d9 | frame_sample | 1024 | default | 1.18 |
| rot-d5 | measure_sample | 1024 | packed | 1.18 |
| rot-d11-q5 | decode | grown |  | 1.17 |
| rot-d5 | measure_sample | 1 | packed | 1.17 |
| rot-d11 | dem_sample | 65536 | packed | 1.17 |
| rot-d11-q5 | decode | 65536 |  | 1.16 |
| rot-d11 | dem_sample | 65536 | int64 | 1.16 |
| rot-d5 | measure_sample | 65536 | packed | 1.16 |
| rot-d11 | measure_sample | 1024 | int64 | 1.15 |
| rot-d11 | dem_sample | 1 | default | 1.15 |
| rot-d5 | measure_sample | 1024 | int64 | 1.15 |
| rot-d11 | dem_sample | grown | packed | 1.14 |
| rot-d5 | dem_sample | grown | default | 1.14 |
| rot-d5 | measure_sample | 64 | default | 1.13 |
| rot-d5 | dem_sample | 64 | int64 | 1.13 |
| rot-d11 | frame_sample | 1024 | int64 | 1.13 |
| rot-d3 | one_shot |  |  | 1.13 |
| rot-d11-q3 | frame_sample | 1024 | int64 | 1.13 |
| rot-d11 | frame_sample | grown | packed | 1.13 |
| rot-d5 | measure_sample | grown | packed | 1.13 |
| rot-d11 | dem_sample | 64 | default | 1.12 |
| rot-d21 | frame_sample | grown | packed | 1.12 |
| rep-d81 | frame_sample | 64 | default | 1.11 |
| rot-d5 | dem_sample | grown | packed | 1.11 |
| rot-d5 | frame_sample | grown | int64 | 1.11 |
| rot-d5 | dem_sample | 65536 | default | 1.10 |
| rot-d11 | frame_sample | grown | default | 1.10 |
| rot-d11-q3 | measure_sample | 1 | int64 | 1.10 |
| rot-d11-q3 | one_shot_again |  |  | 1.10 |
| rot-d5 | measure_sample | 1 | default | 1.10 |
| rot-d3 | dem_sample | 64 | default | 1.10 |
| rot-d11-q5 | dem_sample | 1 | default | 1.10 |
| rot-d11 | dem_sample | 64 | packed | 1.09 |
| rot-d11-biased | decode | grown |  | 1.09 |
| rep-d81 | one_shot_again |  |  | 1.09 |
| rot-d5 | measure_sample | grown | int64 | 1.09 |
| rot-d11 | one_shot |  |  | 1.09 |
| rot-d11-q5 | decode | 1 |  | 1.09 |
| rep-d9 | frame_sample | 65536 | int64 | 1.08 |
| rot-d5 | frame_sample | 65536 | default | 1.08 |
| rot-d3 | dem_sample | 64 | int64 | 1.08 |
| rep-d9 | frame_sample | grown | int64 | 1.08 |
| rot-d11 | decode | 1024 |  | 1.08 |
| rep-d81 | frame_sample | grown | default | 1.08 |
| rep-d9 | build |  |  | 1.08 |
| rot-d21 | measure_sample | 1024 | packed | 1.08 |
| rot-d5 | dem_sample | 1024 | packed | 1.08 |
| rot-d3 | dem_sample | 1 | packed | 1.08 |
| rot-d11 | dem_sample | 1024 | packed | 1.07 |
| rot-d5 | dem_sample | grown | int64 | 1.07 |
| rot-d21 | measure_sample | 64 | int64 | 1.07 |
| rot-d11-biased | measure_sample | 1 | default | 1.07 |
| rot-d11 | frame_sample | 1 | int64 | 1.07 |
| rot-d11-q5 | frame_sample | 65536 | default | 1.07 |
| rep-d81 | frame_sample | 1024 | default | 1.07 |
| rep-d9 | frame_sample | 64 | default | 1.06 |
| rot-d11 | measure_sample | 1 | packed | 1.06 |
| rot-d11-q3 | frame_setup |  |  | 1.06 |
| rot-d5 | frame_sample | 1 | int64 | 1.06 |
| rot-d11 | measure_sample | 1 | default | 1.06 |
| rot-d11-q5 | dem_sample | 65536 | int64 | 1.06 |
| rot-d3 | frame_sample | 64 | packed | 1.06 |
| rot-d3 | dem_sample | 65536 | default | 1.06 |
| rep-d81 | frame_sample | 1 | int64 | 1.06 |
| rot-d11-biased | decode | 64 |  | 1.06 |
| rot-d5 | frame_sample | 65536 | int64 | 1.06 |
| rot-d3 | dem_sample | 1024 | default | 1.06 |
| rot-d11-q5 | dem_sample | 65536 | default | 1.05 |
| rot-d5 | measure_sample | 1 | int64 | 1.05 |
| rot-d5 | frame_sample | 64 | int64 | 1.05 |
| rot-d11-q3 | frame_sample | 64 | default | 1.05 |
| rot-d21 | measure_sample | 64 | packed | 1.05 |
