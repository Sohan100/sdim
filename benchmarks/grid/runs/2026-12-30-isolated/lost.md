# Every test sdim does not win

581 of 1665 rows are not won. Factors are sdim over the other, so above 1 sdim is slower or larger.

| group | what it is | loss | tie | no time |
|---|---|---:|---:|---:|
| W1 | first detector samples of a new circuit | 33 | 1 | 0 |
| W3 | DEM sampler set-up and first shot | 3 | 0 | 0 |
| W4 | building a circuit | 17 | 0 | 0 |
| W5 | detector samples from a DEM sampler, and from a frame sampler that exists | 10 | 7 | 0 |
| W6 | decoder set-up, decoding, and the small decoding script | 6 | 0 | 0 |
| W7 | reading text with REPEAT, and the error model from it | 4 | 0 | 0 |
| W8 | one noiseless shot on the tableau | 8 | 4 | 0 |
| W12 | peak memory that the call adds | 73 | 0 | 0 |
| W13 | peak memory that is only loaded | 377 | 21 | 0 |
| W15 | rows without a time for one tool | 0 | 0 | 9 |
| none | no group | 8 | 0 | 0 |

## W1: first detector samples of a new circuit (34)

| circuit | step | batch | output | mode | against | sdim | other | factor | verdict | sdim commit |
|---|---|---:|---|---|---|---:|---:|---:|---|---|
| rot-d3 | frame_sample | 1024 | packed | first | xtim | 1,191.7 ns / 1,065.4 ns | 271.9 ns / 267.0 ns | 4.19 | loss | 3def83e3 |
| rot-d3 | frame_sample | 1024 | default | first | xtim | 1,108.4 ns / 1,115.8 ns | 271.9 ns / 267.0 ns | 4.13 | loss | 3def83e3 |
| fresh-rot-d5 | frame_sample | 1024 | default | first | xtim | 1,239.8 ns / 1,308.2 ns | 407.7 ns / 353.0 ns | 3.37 | loss | 3def83e3 |
| rep-d9 | frame_sample | 1024 | default | first | xtim | 1,059.1 ns / 1,167.3 ns | 352.1 ns / 347.6 ns | 3.18 | loss | 3def83e3 |
| fresh-rot-d5 | frame_sample | 1024 | packed | first | xtim | 1,226.3 ns / 1,181.4 ns | 407.7 ns / 353.0 ns | 3.18 | loss | 3def83e3 |
| rot-d5 | frame_sample | 1024 | default | first | xtim | 1,256.7 ns / 1,255.2 ns | 401.5 ns / 404.4 ns | 3.12 | loss | 3def83e3 |
| rep-d9 | frame_sample | 1024 | packed | first | xtim | 1,015.7 ns / 1,114.4 ns | 352.1 ns / 347.6 ns | 3.05 | loss | 3def83e3 |
| rot-d5 | frame_sample | 1024 | packed | first | xtim | 1,210.0 ns / 1,179.1 ns | 401.5 ns / 404.4 ns | 2.96 | loss | 3def83e3 |
| rot-d11 | frame_sample | 1024 | default | first | xtim | 2,922.0 ns / 2,887.9 ns | 1,403.7 ns / 1,352.5 ns | 2.11 | loss | 3def83e3 |
| fresh-rot-d11 | frame_sample | 1024 | default | first | xtim | 3,110.6 ns / 3,012.5 ns | 1,533.0 ns / 1,490.7 ns | 2.02 | loss | 3def83e3 |
| rot-d11-biased | frame_sample | 1024 | default | first | xtim | 3,829.3 ns / 3,801.7 ns | 2,000.3 ns / 1,995.0 ns | 1.91 | loss | 3def83e3 |
| rot-d11 | frame_sample | 1024 | packed | first | xtim | 2,400.7 ns / 2,355.6 ns | 1,403.7 ns / 1,352.5 ns | 1.73 | loss | 3def83e3 |
| rep-d81 | frame_sample | 1024 | default | first | xtim | 5,890.0 ns / 5,300.7 ns | 3,281.0 ns / 3,305.6 ns | 1.70 | loss | 3def83e3 |
| rot-d3 | frame_sample | 1 | default | first | xtim | 276,103.2 ns / 274,559.9 ns | 168,795.9 ns / 158,995.9 ns | 1.68 | loss | 3def83e3 |
| rot-d3 | frame_sample | 1 | packed | first | xtim | 281,694.1 ns / 267,857.0 ns | 168,795.9 ns / 158,995.9 ns | 1.68 | loss | 3def83e3 |
| rep-d9 | frame_sample | 1 | default | first | xtim | 271,484.0 ns / 292,965.9 ns | 172,794.1 ns / 166,341.0 ns | 1.67 | loss | 3def83e3 |
| rot-d11-biased | frame_sample | 1024 | packed | first | xtim | 3,322.9 ns / 3,300.6 ns | 2,000.3 ns / 1,995.0 ns | 1.66 | loss | 3def83e3 |
| fresh-rot-d11 | frame_sample | 1024 | packed | first | xtim | 2,519.3 ns / 2,434.7 ns | 1,533.0 ns / 1,490.7 ns | 1.64 | loss | 3def83e3 |
| rep-d9 | frame_sample | 1 | packed | first | xtim | 270,692.2 ns / 276,314.1 ns | 172,794.1 ns / 166,341.0 ns | 1.61 | loss | 3def83e3 |
| rep-d81 | frame_sample | 1024 | packed | first | xtim | 4,612.4 ns / 4,648.8 ns | 3,281.0 ns / 3,305.6 ns | 1.41 | loss | 3def83e3 |
| rot-d5 | frame_sample | 1 | packed | first | xtim | 290,339.8 ns / 286,313.0 ns | 211,007.9 ns / 209,353.9 ns | 1.37 | loss | 3def83e3 |
| rot-d5 | frame_sample | 1 | default | first | xtim | 291,824.1 ns / 283,377.0 ns | 211,007.9 ns / 209,353.9 ns | 1.37 | loss | 3def83e3 |
| rep-d9 | frame_sample | 65536 | default | first | xtim | 50.7 ns / 51.3 ns | 38.6 ns / 38.9 ns | 1.32 | loss | 3def83e3 |
| rot-d5-r1000 | frame_sample | 1024 | default | first | xtim | 27,816.7 ns / 27,672.0 ns | 22,464.8 ns / 22,352.5 ns | 1.24 | loss | 3def83e3 |
| rot-d3-r5000 | frame_sample | 1024 | default | first | xtim | 48,095.4 ns / 42,495.2 ns | 39,616.2 ns / 38,248.2 ns | 1.16 | loss | 3def83e3 |
| rot-d3 | frame_sample | 65536 | default | first | xtim | 36.1 ns / 30.7 ns | 29.2 ns / 28.4 ns | 1.16 | loss | 3def83e3 |
| rot-d5-r1000 | frame_sample | 1024 | packed | first | xtim | 25,611.5 ns / 25,474.7 ns | 22,464.8 ns / 22,352.5 ns | 1.14 | loss | 3def83e3 |
| rep-d81 | frame_sample | 65536 | default | first | xtim | 1,132.5 ns / 1,138.1 ns | 1,011.7 ns / 1,011.8 ns | 1.12 | loss | 3def83e3 |
| rot-d3-r5000 | frame_sample | 1024 | packed | first | xtim | 43,858.2 ns / 42,473.5 ns | 39,616.2 ns / 38,248.2 ns | 1.11 | loss | 3def83e3 |
| rot-d21 | frame_sample | 1024 | default | first | xtim | 11,403.1 ns / 11,523.7 ns | 10,720.1 ns / 10,348.0 ns | 1.09 | loss | 3def83e3 |
| rot-d3 | frame_sample | 64 | default | first | xtim | 4,413.2 ns / 4,399.9 ns | 4,075.2 ns / 4,099.0 ns | 1.08 | loss | 3def83e3 |
| rot-d3 | frame_sample | 64 | packed | first | xtim | 4,430.9 ns / 4,381.0 ns | 4,075.2 ns / 4,099.0 ns | 1.08 | loss | 3def83e3 |
| fresh-rot-d5 | frame_sample | 65536 | default | first | xtim | 76.9 ns / 68.1 ns | 70.6 ns / 66.1 ns | 1.06 | loss | 3def83e3 |
| rot-d5 | frame_sample | 65536 | default | first | xtim | 58.7 ns / 58.4 ns | 60.5 ns / 59.2 ns | 0.98 | tie | 3def83e3 |

## W3: DEM sampler set-up and first shot (3)

| circuit | step | batch | output | mode | against | sdim | other | factor | verdict | sdim commit |
|---|---|---:|---|---|---|---:|---:|---:|---|---|
| rep-d9 | dem_setup |  |  | first | xtim | 0.838 ms / 0.843 ms | 0.3 ms / 0.301 ms | 2.80 | loss | 3def83e3 |
| rot-d3 | dem_setup |  |  | first | xtim | 0.861 ms / 0.871 ms | 0.356 ms / 0.367 ms | 2.40 | loss | 3def83e3 |
| rot-d5 | dem_setup |  |  | first | xtim | 0.857 ms / 0.849 ms | 0.789 ms / 0.782 ms | 1.09 | loss | 3def83e3 |

## W4: building a circuit (17)

| circuit | step | batch | output | mode | against | sdim | other | factor | verdict | sdim commit |
|---|---|---:|---|---|---|---:|---:|---:|---|---|
| rot-d3 | build |  |  | first | stim | 7.03 ms / 7.26 ms | 0.273 ms / 0.273 ms | 26.19 | loss | 3def83e3 |
| rot-d3 | build |  |  | first | xtim | 7.03 ms / 7.26 ms | 0.367 ms / 0.385 ms | 18.99 | loss | 3def83e3 |
| rep-d9 | build |  |  | first | stim | 7.21 ms / 7.13 ms | 0.438 ms / 0.428 ms | 16.55 | loss | 3def83e3 |
| rot-d5 | build |  |  | first | stim | 7.33 ms / 7.3 ms | 0.662 ms / 0.65 ms | 11.16 | loss | 3def83e3 |
| fresh-rot-d5 | build |  |  | first | stim | 8.07 ms / 7.65 ms | 0.767 ms / 0.695 ms | 10.77 | loss | 3def83e3 |
| rep-d9 | build |  |  | first | xtim | 7.21 ms / 7.13 ms | 0.695 ms / 0.687 ms | 10.38 | loss | 3def83e3 |
| rot-d5 | build |  |  | first | xtim | 7.33 ms / 7.3 ms | 1.06 ms / 1.05 ms | 6.93 | loss | 3def83e3 |
| fresh-rot-d5 | build |  |  | first | xtim | 8.07 ms / 7.65 ms | 1.23 ms / 1.13 ms | 6.65 | loss | 3def83e3 |
| rot-d11 | build |  |  | first | stim | 11.4 ms / 10.6 ms | 6.01 ms / 5.8 ms | 1.87 | loss | 3def83e3 |
| fresh-rot-d11 | build |  |  | first | stim | 11 ms / 10.5 ms | 5.96 ms / 5.74 ms | 1.84 | loss | 3def83e3 |
| rot-d11-biased | build |  |  | first | stim | 10.4 ms / 10.3 ms | 5.71 ms / 5.63 ms | 1.83 | loss | 3def83e3 |
| rot-d11-p0.01 | build |  |  | first | stim | 10.9 ms / 10.3 ms | 6.08 ms / 5.64 ms | 1.81 | loss | 3def83e3 |
| rot-d11 | build |  |  | first | xtim | 11.4 ms / 10.6 ms | 9.37 ms / 8.99 ms | 1.20 | loss | 3def83e3 |
| fresh-rot-d11 | build |  |  | first | xtim | 11 ms / 10.5 ms | 9.41 ms / 9.15 ms | 1.16 | loss | 3def83e3 |
| rot-d11-biased | build |  |  | first | xtim | 10.4 ms / 10.3 ms | 8.96 ms / 8.97 ms | 1.16 | loss | 3def83e3 |
| rot-d11-p0.01 | build |  |  | first | xtim | 10.9 ms / 10.3 ms | 9.58 ms / 8.89 ms | 1.15 | loss | 3def83e3 |
| rep-d81 | build |  |  | first | stim | 21.2 ms / 21.6 ms | 20.6 ms / 20.6 ms | 1.04 | loss | 3def83e3 |

## W5: detector samples from a DEM sampler, and from a frame sampler that exists (17)

| circuit | step | batch | output | mode | against | sdim | other | factor | verdict | sdim commit |
|---|---|---:|---|---|---|---:|---:|---:|---|---|
| rep-d81 | dem_sample | 1024 | default | first | xtim | 2,243.5 ns / 2,243.4 ns | 936.7 ns / 886.8 ns | 2.46 | loss | 3def83e3 |
| rot-d11 | dem_sample | 1024 | default | first | xtim | 903.9 ns / 857.7 ns | 409.3 ns / 400.9 ns | 2.17 | loss | 3def83e3 |
| rot-d11-biased | dem_sample | 1024 | default | first | xtim | 889.6 ns / 888.2 ns | 461.8 ns / 461.5 ns | 1.93 | loss | 3def83e3 |
| rot-d3 | dem_sample | 65536 | default | first | xtim | 19.1 ns / 18.5 ns | 11.8 ns / 11.9 ns | 1.59 | loss | 3def83e3 |
| rep-d9 | dem_sample | 65536 | default | first | xtim | 33.6 ns / 21.6 ns | 18.1 ns / 18.2 ns | 1.52 | loss | 3def83e3 |
| rep-d81 | dem_sample | 65536 | default | first | xtim | 1,120.7 ns / 1,054.1 ns | 738.6 ns / 733.9 ns | 1.48 | loss | 3def83e3 |
| rot-d5-r1000 | dem_sample | 1024 | default | first | xtim | 7,888.4 ns / 7,760.6 ns | 6,167.3 ns / 5,900.8 ns | 1.30 | loss | 3def83e3 |
| rot-d21 | dem_sample | 1024 | default | first | xtim | 3,043.9 ns / 2,764.2 ns | 2,342.5 ns / 2,232.7 ns | 1.27 | loss | 3def83e3 |
| rot-d3-r5000 | dem_sample | 1024 | default | first | xtim | 11,740.8 ns / 9,860.9 ns | 10,550.3 ns / 9,376.9 ns | 1.08 | loss | 3def83e3 |
| rep-d9 | dem_sample | 1048576 | default | first | xtim | 13.5 ns / 13.3 ns | 12.8 ns / 12.8 ns | 1.05 | loss | 3def83e3 |
| rot-d5 | dem_sample | 65536 | default | first | xtim | 35.1 ns / 34.5 ns | 33.4 ns / 33.9 ns | 1.03 | tie | 3def83e3 |
| rot-d5-r1000 | dem_sample | 64 | default | first | xtim | 50,127.4 ns / 48,776.2 ns | 50,091.2 ns / 48,137.6 ns | 1.01 | tie | 3def83e3 |
| rot-d5 | dem_sample | 1024 | default | first | xtim | 170.5 ns / 173.6 ns | 174.5 ns / 169.5 ns | 1.00 | tie | 3def83e3 |
| rot-d5-r1000 | dem_sample | 65536 | default | first | xtim | 4,980.6 ns / 4,710.3 ns | 4,936.7 ns / 4,908.5 ns | 0.98 | tie | 3def83e3 |
| rep-d9 | dem_sample | 1024 | default | first | xtim | 149.4 ns / 149.6 ns | 152.1 ns / 153.2 ns | 0.98 | tie | 3def83e3 |
| rep-d81 | dem_sample | 1024 | packed | first | xtim | 902.0 ns / 882.1 ns | 936.7 ns / 886.8 ns | 0.98 | tie | 3def83e3 |
| rot-d11 | dem_sample | 1048576 | default | first | xtim | 243.5 ns / 231.5 ns | 248.0 ns / 240.3 ns | 0.97 | tie | 3def83e3 |

## W6: decoder set-up, decoding, and the small decoding script (6)

| circuit | step | batch | output | mode | against | sdim | other | factor | verdict | sdim commit |
|---|---|---:|---|---|---|---:|---:|---:|---|---|
| rot-d11-p0.01 | decode | 1024 |  | first | pymatching | 584,454.7 ns / 582,091.7 ns | 132,334.0 ns / 116,378.2 ns | 4.71 | loss | 3def83e3 |
| rot-d11-biased | script |  |  | first | pymatching | 1.37e+03 ms / 1.31e+03 ms | 876 ms / 940 ms | 1.48 | loss | 3def83e3 |
| rot-d11-p0.01 | decode | 64 |  | first | pymatching | 229,639.4 ns / 202,247.1 ns | 170,707.4 ns / 152,784.2 ns | 1.33 | loss | 3def83e3 |
| rot-d11-biased | decode | 1024 |  | first | pymatching | 12,243.9 ns / 12,073.9 ns | 9,399.5 ns / 9,422.9 ns | 1.29 | loss | 3def83e3 |
| rot-d11 | decode | 1024 |  | first | pymatching | 10,511.5 ns / 10,514.1 ns | 8,213.4 ns / 8,099.3 ns | 1.29 | loss | 3def83e3 |
| rep-d81 | decode | 1024 |  | first | pymatching | 22,797.5 ns / 22,697.5 ns | 19,237.7 ns / 19,066.8 ns | 1.19 | loss | 3def83e3 |

## W7: reading text with REPEAT, and the error model from it (4)

| circuit | step | batch | output | mode | against | sdim | other | factor | verdict | sdim commit |
|---|---|---:|---|---|---|---:|---:|---:|---|---|
| rot-d3-r5000 | loop_dem |  |  | first | stim | 184 ms / 173 ms | 1.11 ms / 0.947 ms | 174.11 | loss | 3def83e3 |
| rot-d5-r1000 | loop_dem |  |  | first | stim | 118 ms / 115 ms | 3.74 ms / 3.62 ms | 31.69 | loss | 3def83e3 |
| rot-d3-r5000 | read |  |  | first | stim | 0.207 ms / 0.204 ms | 0.0885 ms / 0.0818 ms | 2.42 | loss | 3def83e3 |
| rot-d5-r1000 | read |  |  | first | stim | 0.214 ms / 0.209 ms | 0.112 ms / 0.105 ms | 1.95 | loss | 3def83e3 |

## W8: one noiseless shot on the tableau (12)

| circuit | step | batch | output | mode | against | sdim | other | factor | verdict | sdim commit |
|---|---|---:|---|---|---|---:|---:|---:|---|---|
| rep-d9 | one_shot |  |  | first | stim | 0.129 ms / 0.126 ms | 0.0378 ms / 0.0385 ms | 3.34 | loss | 3def83e3 |
| rep-d9 | one_shot_again |  |  | first | stim | 0.111 ms / 0.11 ms | 0.0373 ms / 0.0382 ms | 2.92 | loss | 3def83e3 |
| rot-d3 | one_shot |  |  | first | stim | 0.133 ms / 0.133 ms | 0.0494 ms / 0.0498 ms | 2.69 | loss | 3def83e3 |
| rot-d3 | one_shot_again |  |  | first | stim | 0.129 ms / 0.119 ms | 0.0484 ms / 0.0495 ms | 2.53 | loss | 3def83e3 |
| rot-d5 | one_shot |  |  | first | stim | 0.146 ms / 0.145 ms | 0.0758 ms / 0.0785 ms | 1.89 | loss | 3def83e3 |
| fresh-rot-d5 | one_shot |  |  | first | stim | 0.234 ms / 0.241 ms | 0.14 ms / 0.131 ms | 1.75 | loss | 3def83e3 |
| rot-d5 | one_shot_again |  |  | first | stim | 0.127 ms / 0.126 ms | 0.0748 ms / 0.0754 ms | 1.69 | loss | 3def83e3 |
| fresh-rot-d5 | one_shot_again |  |  | first | stim | 0.213 ms / 0.216 ms | 0.135 ms / 0.13 ms | 1.62 | loss | 3def83e3 |
| rot-d11 | one_shot |  |  | first | stim | 0.589 ms / 0.569 ms | 0.579 ms / 0.571 ms | 1.01 | tie | 3def83e3 |
| rep-d81 | one_shot |  |  | first | stim | 0.973 ms / 0.935 ms | 0.973 ms / 0.95 ms | 0.99 | tie | 3def83e3 |
| rep-d81 | one_shot_again |  |  | first | stim | 0.925 ms / 0.914 ms | 0.948 ms / 0.949 ms | 0.97 | tie | 3def83e3 |
| rot-d11 | one_shot_again |  |  | first | stim | 0.571 ms / 0.546 ms | 0.584 ms / 0.58 ms | 0.96 | tie | 3def83e3 |

## W12: peak memory that the call adds (73)

| circuit | step | batch | output | mode | against | sdim | other | factor | verdict | sdim commit |
|---|---|---:|---|---|---|---:|---:|---:|---|---|
| rot-d5-r1000 | loop_dem |  |  | memory | stim | 199 MiB / 199 MiB | 60 MiB / 62 MiB | 3.26 | loss | 3def83e3 |
| rot-d11-biased | dem |  |  | memory | stim | 54 MiB / 54 MiB | 22 MiB / 22 MiB | 2.45 | loss | 3def83e3 |
| rep-d81 | dem |  |  | memory | stim | 66 MiB / 66 MiB | 30 MiB / 30 MiB | 2.20 | loss | 3def83e3 |
| rot-d3-r5000 | loop_dem |  |  | memory | stim | 270 MiB / 271 MiB | 126 MiB / 126 MiB | 2.15 | loss | 3def83e3 |
| rot-d11 | one_shot_again |  |  | memory | stim | 38 MiB / 38 MiB | 18 MiB / 18 MiB | 2.11 | loss | 3def83e3 |
| rot-d11-p0.01 | one_shot |  |  | memory | stim | 38 MiB / 38 MiB | 18 MiB / 18 MiB | 2.11 | loss | 3def83e3 |
| rot-d11-p0.01 | one_shot_again |  |  | memory | stim | 38 MiB / 38 MiB | 18 MiB / 18 MiB | 2.11 | loss | 3def83e3 |
| rep-d81 | dem_sample | 1 | packed | memory | stim | 66 MiB / 66 MiB | 32 MiB / 32 MiB | 2.08 | loss | 3def83e3 |
| rep-d81 | dem_sample | 64 | packed | memory | stim | 66 MiB / 66 MiB | 32 MiB / 32 MiB | 2.08 | loss | 3def83e3 |
| rep-d81 | dem_sample | 1 | default | memory | stim | 66 MiB / 66 MiB | 32 MiB / 32 MiB | 2.08 | loss | 3def83e3 |
| rep-d81 | dem_sample | 64 | default | memory | stim | 66 MiB / 66 MiB | 32 MiB / 32 MiB | 2.08 | loss | 3def83e3 |
| rep-d81 | dem_first | 1 | packed | memory | stim | 66 MiB / 66 MiB | 36 MiB / 36 MiB | 1.84 | loss | 3def83e3 |
| rep-d81 | dem_setup |  |  | memory | stim | 66 MiB / 66 MiB | 36 MiB / 36 MiB | 1.84 | loss | 3def83e3 |
| rep-d81 | dem_sample | 1024 | packed | memory | stim | 66 MiB / 66 MiB | 36 MiB / 36 MiB | 1.83 | loss | 3def83e3 |
| rot-d11-biased | dem_sample | 64 | packed | memory | stim | 54 MiB / 54 MiB | 30 MiB / 30 MiB | 1.81 | loss | 3def83e3 |
| rot-d11-biased | dem_sample | 1 | packed | memory | stim | 54 MiB / 54 MiB | 30 MiB / 30 MiB | 1.81 | loss | 3def83e3 |
| rot-d11-biased | dem_sample | 64 | default | memory | stim | 54 MiB / 54 MiB | 30 MiB / 30 MiB | 1.81 | loss | 3def83e3 |
| rot-d11-biased | dem_sample | 1 | default | memory | stim | 54 MiB / 54 MiB | 30 MiB / 30 MiB | 1.81 | loss | 3def83e3 |
| rot-d11-biased | dem_sample | 1024 | packed | memory | stim | 54 MiB / 54 MiB | 30 MiB / 30 MiB | 1.80 | loss | 3def83e3 |
| rep-d81 | dem_sample | 1024 | default | memory | stim | 72 MiB / 72 MiB | 41 MiB / 41 MiB | 1.77 | loss | 3def83e3 |
| rep-d81 | dem_first | 1024 | packed | memory | stim | 66 MiB / 66 MiB | 38 MiB / 38 MiB | 1.74 | loss | 3def83e3 |
| rep-d81 | measure_sample | 65536 | default | memory | stim | 870 MiB / 870 MiB | 505 MiB / 505 MiB | 1.72 | loss | 3def83e3 |
| rot-d5-r1000 | measure_sample | 65536 | default | memory | stim | 3,092 MiB / 3,092 MiB | 1,813 MiB / 1,813 MiB | 1.71 | loss | 3def83e3 |
| rot-d21 | measure_sample | 1024 | default | memory | stim | 77 MiB / 77 MiB | 45 MiB / 45 MiB | 1.70 | loss | 3def83e3 |
| rot-d21 | measure_sample | 65536 | default | memory | stim | 1,270 MiB / 1,269 MiB | 745 MiB / 745 MiB | 1.70 | loss | 3def83e3 |
| rep-d81 | one_shot_again |  |  | memory | stim | 44 MiB / 44 MiB | 26 MiB / 26 MiB | 1.69 | loss | 3def83e3 |
| rot-d11-biased | dem_first | 1 | packed | memory | stim | 54 MiB / 54 MiB | 32 MiB / 32 MiB | 1.69 | loss | 3def83e3 |
| rot-d11-biased | dem_sample | 1024 | default | memory | stim | 54 MiB / 54 MiB | 32 MiB / 32 MiB | 1.69 | loss | 3def83e3 |
| rot-d11-biased | dem_setup |  |  | memory | stim | 54 MiB / 54 MiB | 32 MiB / 32 MiB | 1.69 | loss | 3def83e3 |
| rot-d5-r1000 | measure_sample | 1024 | default | memory | stim | 134 MiB / 134 MiB | 81 MiB / 81 MiB | 1.66 | loss | 3def83e3 |
| rot-d3-r5000 | measure_sample | 1024 | default | memory | stim | 217 MiB / 217 MiB | 133 MiB / 133 MiB | 1.64 | loss | 3def83e3 |
| rot-d11-biased | measure_sample | 1048576 | default | memory | stim | 2,926 MiB / 2,926 MiB | 1,805 MiB / 1,805 MiB | 1.62 | loss | 3def83e3 |
| rep-d9 | measure_sample | 1048576 | default | memory | stim | 201 MiB / 201 MiB | 124 MiB / 124 MiB | 1.62 | loss | 3def83e3 |
| fresh-rot-d11 | measure_sample | 1048576 | default | memory | stim | 2,925 MiB / 2,924 MiB | 1,805 MiB / 1,804 MiB | 1.62 | loss | 3def83e3 |
| rot-d11 | measure_sample | 1048576 | default | memory | stim | 2,924 MiB / 2,923 MiB | 1,805 MiB / 1,804 MiB | 1.62 | loss | 3def83e3 |
| rot-d11-p0.01 | measure_sample | 1048576 | default | memory | stim | 2,924 MiB / 2,924 MiB | 1,804 MiB / 1,805 MiB | 1.62 | loss | 3def83e3 |
| rep-d81 | measure_sample | 1024 | default | memory | stim | 61 MiB / 61 MiB | 38 MiB / 38 MiB | 1.62 | loss | 3def83e3 |
| rot-d21 | measure_sample | 1024 | packed | memory | stim | 58 MiB / 58 MiB | 36 MiB / 36 MiB | 1.61 | loss | 3def83e3 |
| rot-d11-p0.01 | measure_sample | 65536 | default | memory | stim | 223 MiB / 223 MiB | 139 MiB / 139 MiB | 1.60 | loss | 3def83e3 |
| fresh-rot-d11 | measure_sample | 65536 | default | memory | stim | 222 MiB / 222 MiB | 138 MiB / 139 MiB | 1.60 | loss | 3def83e3 |
| rot-d11-biased | measure_sample | 65536 | default | memory | stim | 222 MiB / 223 MiB | 140 MiB / 139 MiB | 1.60 | loss | 3def83e3 |
| rot-d11 | measure_sample | 65536 | default | memory | stim | 222 MiB / 223 MiB | 141 MiB / 138 MiB | 1.59 | loss | 3def83e3 |
| rot-d11-biased | dem_first | 1024 | packed | memory | stim | 54 MiB / 54 MiB | 34 MiB / 34 MiB | 1.59 | loss | 3def83e3 |
| rep-d81 | measure_sample | 1024 | packed | memory | stim | 48 MiB / 48 MiB | 32 MiB / 32 MiB | 1.50 | loss | 3def83e3 |
| rot-d5 | measure_sample | 1048576 | default | memory | stim | 330 MiB / 329 MiB | 220 MiB / 220 MiB | 1.50 | loss | 3def83e3 |
| fresh-rot-d5 | measure_sample | 1048576 | default | memory | stim | 329 MiB / 330 MiB | 221 MiB / 220 MiB | 1.49 | loss | 3def83e3 |
| rot-d5 | measure_sample | 65536 | default | memory | stim | 57 MiB / 58 MiB | 39 MiB / 39 MiB | 1.47 | loss | 3def83e3 |
| rot-d11-biased | measure_sample | 64 | default | memory | stim | 40 MiB / 42 MiB | 28 MiB / 28 MiB | 1.46 | loss | 3def83e3 |
| fresh-rot-d5 | measure_sample | 65536 | default | memory | stim | 57 MiB / 58 MiB | 39 MiB / 39 MiB | 1.46 | loss | 3def83e3 |
| rot-d11-biased | measure_sample | 1024 | default | memory | stim | 44 MiB / 44 MiB | 30 MiB / 30 MiB | 1.46 | loss | 3def83e3 |
| rep-d9 | measure_sample | 65536 | default | memory | stim | 48 MiB / 48 MiB | 33 MiB / 33 MiB | 1.46 | loss | 3def83e3 |
| rot-d5-r1000 | measure_sample | 1024 | packed | memory | stim | 89 MiB / 89 MiB | 62 MiB / 62 MiB | 1.45 | loss | 3def83e3 |
| rot-d11 | measure_sample | 1024 | default | memory | stim | 43 MiB / 43 MiB | 30 MiB / 30 MiB | 1.44 | loss | 3def83e3 |
| fresh-rot-d11 | measure_sample | 1 | default | memory | stim | 40 MiB / 40 MiB | 28 MiB / 28 MiB | 1.43 | loss | 3def83e3 |
| fresh-rot-d11 | measure_sample | 1 | packed | memory | stim | 40 MiB / 40 MiB | 28 MiB / 28 MiB | 1.43 | loss | 3def83e3 |
| fresh-rot-d11 | measure_sample | 1024 | packed | memory | stim | 40 MiB / 40 MiB | 28 MiB / 28 MiB | 1.43 | loss | 3def83e3 |
| fresh-rot-d11 | measure_sample | 64 | default | memory | stim | 40 MiB / 40 MiB | 28 MiB / 28 MiB | 1.43 | loss | 3def83e3 |
| fresh-rot-d11 | measure_sample | 64 | packed | memory | stim | 40 MiB / 40 MiB | 28 MiB / 28 MiB | 1.43 | loss | 3def83e3 |
| rot-d11-biased | measure_sample | 1024 | packed | memory | stim | 40 MiB / 40 MiB | 28 MiB / 28 MiB | 1.43 | loss | 3def83e3 |
| fresh-rot-d11 | measure_sample | 1024 | default | memory | stim | 42 MiB / 43 MiB | 30 MiB / 30 MiB | 1.42 | loss | 3def83e3 |
| rot-d11-p0.01 | measure_sample | 1024 | default | memory | stim | 43 MiB / 42 MiB | 30 MiB / 30 MiB | 1.42 | loss | 3def83e3 |
| rot-d3 | measure_sample | 65536 | default | memory | stim | 42 MiB / 42 MiB | 30 MiB / 30 MiB | 1.39 | loss | 3def83e3 |
| rot-d5-r1000 | frame_sample | 1024 | packed | memory | stim | 80 MiB / 80 MiB | 60 MiB / 62 MiB | 1.31 | loss | 3def83e3 |
| rot-d3 | measure_sample | 1048576 | default | memory | stim | 105 MiB / 105 MiB | 81 MiB / 81 MiB | 1.29 | loss | 3def83e3 |
| rot-d11-biased | dem_first | 65536 | packed | memory | xtim | 65 MiB / 65 MiB | 52 MiB / 51 MiB | 1.26 | loss | 3def83e3 |
| rot-d11-biased | dem_sample | 65536 | packed | memory | xtim | 64 MiB / 65 MiB | 51 MiB / 52 MiB | 1.26 | loss | 3def83e3 |
| rot-d5-r1000 | dem |  |  | memory | stim | 197 MiB / 196 MiB | 161 MiB / 162 MiB | 1.22 | loss | 3def83e3 |
| rep-d81 | decoder_setup |  |  | memory | pymatching | 104 MiB / 104 MiB | 86 MiB / 86 MiB | 1.21 | loss | 3def83e3 |
| rot-d11-biased | decoder_setup |  |  | memory | pymatching | 92 MiB / 92 MiB | 78 MiB / 78 MiB | 1.18 | loss | 3def83e3 |
| rot-d11-p0.01 | decode | 1024 |  | memory | pymatching | 99 MiB / 98 MiB | 87 MiB / 88 MiB | 1.13 | loss | 3def83e3 |
| rot-d5-r1000 | frame_setup |  |  | memory | stim | 66 MiB / 66 MiB | 59 MiB / 59 MiB | 1.12 | loss | 3def83e3 |
| rot-d11-biased | dem_sample | 1048576 | packed | memory | xtim | 222 MiB / 222 MiB | 206 MiB / 206 MiB | 1.08 | loss | 3def83e3 |
| rot-d3-r5000 | frame_first | 1024 | packed | memory | stim | 124 MiB / 124 MiB | 117 MiB / 119 MiB | 1.05 | loss | 3def83e3 |

## W13: peak memory that is only loaded (398)

| circuit | step | batch | output | mode | against | sdim | other | factor | verdict | sdim commit |
|---|---|---:|---|---|---|---:|---:|---:|---|---|
| rep-d9 | dem |  |  | memory | stim | 38 MiB / 38 MiB | 16 MiB / 16 MiB | 2.38 | loss | 3def83e3 |
| rep-d9 | one_shot |  |  | memory | stim | 38 MiB / 38 MiB | 16 MiB / 16 MiB | 2.38 | loss | 3def83e3 |
| rot-d3 | dem |  |  | memory | stim | 38 MiB / 38 MiB | 16 MiB / 16 MiB | 2.38 | loss | 3def83e3 |
| rot-d3 | one_shot_again |  |  | memory | stim | 38 MiB / 38 MiB | 16 MiB / 16 MiB | 2.38 | loss | 3def83e3 |
| rep-d9 | one_shot_again |  |  | memory | stim | 38 MiB / 36 MiB | 16 MiB / 16 MiB | 2.31 | loss | 3def83e3 |
| rot-d3 | one_shot |  |  | memory | stim | 36 MiB / 38 MiB | 16 MiB / 16 MiB | 2.31 | loss | 3def83e3 |
| rot-d5 | dem |  |  | memory | stim | 40 MiB / 40 MiB | 18 MiB / 18 MiB | 2.22 | loss | 3def83e3 |
| fresh-rot-d5 | one_shot |  |  | memory | stim | 38 MiB / 38 MiB | 18 MiB / 18 MiB | 2.11 | loss | 3def83e3 |
| fresh-rot-d5 | one_shot_again |  |  | memory | stim | 38 MiB / 38 MiB | 18 MiB / 18 MiB | 2.11 | loss | 3def83e3 |
| rot-d11 | one_shot |  |  | memory | stim | 38 MiB / 38 MiB | 18 MiB / 18 MiB | 2.11 | loss | 3def83e3 |
| rot-d11-biased | one_shot |  |  | memory | stim | 38 MiB / 38 MiB | 18 MiB / 18 MiB | 2.11 | loss | 3def83e3 |
| rot-d11-biased | one_shot_again |  |  | memory | stim | 38 MiB / 38 MiB | 18 MiB / 18 MiB | 2.11 | loss | 3def83e3 |
| rot-d5 | one_shot |  |  | memory | stim | 38 MiB / 38 MiB | 18 MiB / 18 MiB | 2.11 | loss | 3def83e3 |
| rot-d5 | one_shot_again |  |  | memory | stim | 38 MiB / 38 MiB | 18 MiB / 18 MiB | 2.11 | loss | 3def83e3 |
| fresh-rot-d11 | one_shot |  |  | memory | stim | 40 MiB / 40 MiB | 20 MiB / 20 MiB | 2.00 | loss | 3def83e3 |
| fresh-rot-d11 | one_shot_again |  |  | memory | stim | 40 MiB / 40 MiB | 20 MiB / 20 MiB | 2.00 | loss | 3def83e3 |
| fresh-rot-d5 | build |  |  | memory | stim | 32 MiB / 32 MiB | 16 MiB / 16 MiB | 2.00 | loss | 3def83e3 |
| rep-d9 | build |  |  | memory | stim | 32 MiB / 32 MiB | 16 MiB / 16 MiB | 2.00 | loss | 3def83e3 |
| rot-d3 | build |  |  | memory | stim | 32 MiB / 32 MiB | 16 MiB / 16 MiB | 2.00 | loss | 3def83e3 |
| rot-d5 | build |  |  | memory | stim | 32 MiB / 32 MiB | 16 MiB / 16 MiB | 2.00 | loss | 3def83e3 |
| fresh-rot-d11 | build |  |  | memory | stim | 34 MiB / 34 MiB | 18 MiB / 18 MiB | 1.89 | loss | 3def83e3 |
| rot-d11 | build |  |  | memory | stim | 34 MiB / 34 MiB | 18 MiB / 18 MiB | 1.89 | loss | 3def83e3 |
| rot-d11-biased | build |  |  | memory | stim | 34 MiB / 34 MiB | 18 MiB / 18 MiB | 1.89 | loss | 3def83e3 |
| rot-d11-p0.01 | build |  |  | memory | stim | 34 MiB / 34 MiB | 18 MiB / 18 MiB | 1.89 | loss | 3def83e3 |
| rot-d11 | dem |  |  | memory | stim | 48 MiB / 48 MiB | 26 MiB / 26 MiB | 1.85 | loss | 3def83e3 |
| rot-d11-p0.01 | dem |  |  | memory | stim | 48 MiB / 48 MiB | 26 MiB / 26 MiB | 1.85 | loss | 3def83e3 |
| rep-d81 | one_shot |  |  | memory | stim | 44 MiB / 44 MiB | 26 MiB / 26 MiB | 1.69 | loss | 3def83e3 |
| rot-d11 | dem_sample | 64 | packed | memory | stim | 48 MiB / 48 MiB | 30 MiB / 30 MiB | 1.62 | loss | 3def83e3 |
| rot-d11 | dem_sample | 64 | default | memory | stim | 48 MiB / 48 MiB | 30 MiB / 30 MiB | 1.62 | loss | 3def83e3 |
| rot-d11-p0.01 | dem_sample | 64 | default | memory | stim | 48 MiB / 48 MiB | 30 MiB / 30 MiB | 1.62 | loss | 3def83e3 |
| rot-d11-p0.01 | dem_sample | 64 | packed | memory | stim | 48 MiB / 48 MiB | 30 MiB / 30 MiB | 1.62 | loss | 3def83e3 |
| rot-d11-p0.01 | dem_sample | 1 | packed | memory | stim | 48 MiB / 48 MiB | 30 MiB / 30 MiB | 1.62 | loss | 3def83e3 |
| rot-d11 | dem_sample | 1 | packed | memory | stim | 48 MiB / 48 MiB | 30 MiB / 30 MiB | 1.62 | loss | 3def83e3 |
| rot-d11-p0.01 | dem_sample | 1 | default | memory | stim | 48 MiB / 48 MiB | 30 MiB / 30 MiB | 1.62 | loss | 3def83e3 |
| rot-d11 | dem_sample | 1 | default | memory | stim | 48 MiB / 48 MiB | 30 MiB / 30 MiB | 1.62 | loss | 3def83e3 |
| rep-d81 | build |  |  | memory | stim | 38 MiB / 38 MiB | 24 MiB / 24 MiB | 1.58 | loss | 3def83e3 |
| rot-d21 | one_shot |  |  | memory | stim | 50 MiB / 50 MiB | 32 MiB / 32 MiB | 1.56 | loss | 3def83e3 |
| rot-d21 | one_shot_again |  |  | memory | stim | 50 MiB / 50 MiB | 32 MiB / 32 MiB | 1.56 | loss | 3def83e3 |
| rep-d81 | measure_sample | 64 | packed | memory | stim | 46 MiB / 46 MiB | 30 MiB / 30 MiB | 1.53 | loss | 3def83e3 |
| rot-d21 | build |  |  | memory | stim | 42 MiB / 42 MiB | 28 MiB / 28 MiB | 1.50 | loss | 3def83e3 |
| rot-d21 | measure_sample | 64 | default | memory | stim | 54 MiB / 54 MiB | 36 MiB / 36 MiB | 1.50 | loss | 3def83e3 |
| rep-d81 | frame_sample | 1 | default | memory | stim | 44 MiB / 44 MiB | 30 MiB / 30 MiB | 1.47 | loss | 3def83e3 |
| rep-d81 | frame_sample | 1 | packed | memory | stim | 44 MiB / 44 MiB | 30 MiB / 30 MiB | 1.47 | loss | 3def83e3 |
| rep-d81 | frame_sample | 64 | packed | memory | stim | 44 MiB / 44 MiB | 30 MiB / 30 MiB | 1.47 | loss | 3def83e3 |
| rep-d81 | measure_sample | 1 | default | memory | stim | 44 MiB / 44 MiB | 30 MiB / 30 MiB | 1.47 | loss | 3def83e3 |
| rep-d81 | measure_sample | 1 | packed | memory | stim | 44 MiB / 44 MiB | 30 MiB / 30 MiB | 1.47 | loss | 3def83e3 |
| fresh-rot-d5 | frame_first | 1 | packed | memory | stim | 38 MiB / 38 MiB | 26 MiB / 26 MiB | 1.46 | loss | 3def83e3 |
| fresh-rot-d5 | frame_sample | 1 | default | memory | stim | 38 MiB / 38 MiB | 26 MiB / 26 MiB | 1.46 | loss | 3def83e3 |
| fresh-rot-d5 | frame_sample | 1 | packed | memory | stim | 38 MiB / 38 MiB | 26 MiB / 26 MiB | 1.46 | loss | 3def83e3 |
| fresh-rot-d5 | frame_sample | 64 | default | memory | stim | 38 MiB / 38 MiB | 26 MiB / 26 MiB | 1.46 | loss | 3def83e3 |
| fresh-rot-d5 | frame_sample | 64 | packed | memory | stim | 38 MiB / 38 MiB | 26 MiB / 26 MiB | 1.46 | loss | 3def83e3 |
| fresh-rot-d5 | frame_setup |  |  | memory | stim | 38 MiB / 38 MiB | 26 MiB / 26 MiB | 1.46 | loss | 3def83e3 |
| fresh-rot-d5 | measure_sample | 1 | default | memory | stim | 38 MiB / 38 MiB | 26 MiB / 26 MiB | 1.46 | loss | 3def83e3 |
| fresh-rot-d5 | measure_sample | 1 | packed | memory | stim | 38 MiB / 38 MiB | 26 MiB / 26 MiB | 1.46 | loss | 3def83e3 |
| fresh-rot-d5 | measure_sample | 1024 | packed | memory | stim | 38 MiB / 38 MiB | 26 MiB / 26 MiB | 1.46 | loss | 3def83e3 |
| fresh-rot-d5 | measure_sample | 64 | default | memory | stim | 38 MiB / 38 MiB | 26 MiB / 26 MiB | 1.46 | loss | 3def83e3 |
| fresh-rot-d5 | measure_sample | 64 | packed | memory | stim | 38 MiB / 38 MiB | 26 MiB / 26 MiB | 1.46 | loss | 3def83e3 |
| rep-d9 | dem_first | 1 | packed | memory | stim | 38 MiB / 38 MiB | 26 MiB / 26 MiB | 1.46 | loss | 3def83e3 |
| rep-d9 | dem_first | 1024 | packed | memory | stim | 38 MiB / 38 MiB | 26 MiB / 26 MiB | 1.46 | loss | 3def83e3 |
| rep-d9 | dem_sample | 1 | default | memory | stim | 38 MiB / 38 MiB | 26 MiB / 26 MiB | 1.46 | loss | 3def83e3 |
| rep-d9 | dem_sample | 1 | packed | memory | stim | 38 MiB / 38 MiB | 26 MiB / 26 MiB | 1.46 | loss | 3def83e3 |
| rep-d9 | dem_sample | 1024 | default | memory | stim | 38 MiB / 38 MiB | 26 MiB / 26 MiB | 1.46 | loss | 3def83e3 |
| rep-d9 | dem_sample | 1024 | packed | memory | stim | 38 MiB / 38 MiB | 26 MiB / 26 MiB | 1.46 | loss | 3def83e3 |
| rep-d9 | dem_sample | 64 | default | memory | stim | 38 MiB / 38 MiB | 26 MiB / 26 MiB | 1.46 | loss | 3def83e3 |
| rep-d9 | dem_sample | 64 | packed | memory | stim | 38 MiB / 38 MiB | 26 MiB / 26 MiB | 1.46 | loss | 3def83e3 |
| rep-d9 | dem_setup |  |  | memory | stim | 38 MiB / 38 MiB | 26 MiB / 26 MiB | 1.46 | loss | 3def83e3 |
| rep-d9 | frame_first | 1 | packed | memory | stim | 38 MiB / 38 MiB | 26 MiB / 26 MiB | 1.46 | loss | 3def83e3 |
| rep-d9 | frame_first | 1024 | packed | memory | stim | 38 MiB / 38 MiB | 26 MiB / 26 MiB | 1.46 | loss | 3def83e3 |
| rep-d9 | frame_sample | 1 | default | memory | stim | 38 MiB / 38 MiB | 26 MiB / 26 MiB | 1.46 | loss | 3def83e3 |
| rep-d9 | frame_sample | 1 | packed | memory | stim | 38 MiB / 38 MiB | 26 MiB / 26 MiB | 1.46 | loss | 3def83e3 |
| rep-d9 | frame_sample | 1024 | default | memory | stim | 38 MiB / 38 MiB | 26 MiB / 26 MiB | 1.46 | loss | 3def83e3 |
| rep-d9 | frame_sample | 1024 | packed | memory | stim | 38 MiB / 38 MiB | 26 MiB / 26 MiB | 1.46 | loss | 3def83e3 |
| rep-d9 | frame_sample | 64 | default | memory | stim | 38 MiB / 38 MiB | 26 MiB / 26 MiB | 1.46 | loss | 3def83e3 |
| rep-d9 | frame_sample | 64 | packed | memory | stim | 38 MiB / 38 MiB | 26 MiB / 26 MiB | 1.46 | loss | 3def83e3 |
| rep-d9 | frame_setup |  |  | memory | stim | 38 MiB / 38 MiB | 26 MiB / 26 MiB | 1.46 | loss | 3def83e3 |
| rep-d9 | measure_sample | 1 | default | memory | stim | 38 MiB / 38 MiB | 26 MiB / 26 MiB | 1.46 | loss | 3def83e3 |
| rep-d9 | measure_sample | 1 | packed | memory | stim | 38 MiB / 38 MiB | 26 MiB / 26 MiB | 1.46 | loss | 3def83e3 |
| rep-d9 | measure_sample | 1024 | default | memory | stim | 38 MiB / 38 MiB | 26 MiB / 26 MiB | 1.46 | loss | 3def83e3 |
| rep-d9 | measure_sample | 1024 | packed | memory | stim | 38 MiB / 38 MiB | 26 MiB / 26 MiB | 1.46 | loss | 3def83e3 |
| rep-d9 | measure_sample | 64 | default | memory | stim | 38 MiB / 38 MiB | 26 MiB / 26 MiB | 1.46 | loss | 3def83e3 |
| rep-d9 | measure_sample | 64 | packed | memory | stim | 38 MiB / 38 MiB | 26 MiB / 26 MiB | 1.46 | loss | 3def83e3 |
| rot-d3 | dem_first | 1 | packed | memory | stim | 38 MiB / 38 MiB | 26 MiB / 26 MiB | 1.46 | loss | 3def83e3 |
| rot-d3 | dem_first | 1024 | packed | memory | stim | 38 MiB / 38 MiB | 26 MiB / 26 MiB | 1.46 | loss | 3def83e3 |
| rot-d3 | dem_sample | 1 | default | memory | stim | 38 MiB / 38 MiB | 26 MiB / 26 MiB | 1.46 | loss | 3def83e3 |
| rot-d3 | dem_sample | 1 | packed | memory | stim | 38 MiB / 38 MiB | 26 MiB / 26 MiB | 1.46 | loss | 3def83e3 |
| rot-d3 | dem_sample | 1024 | default | memory | stim | 38 MiB / 38 MiB | 26 MiB / 26 MiB | 1.46 | loss | 3def83e3 |
| rot-d3 | dem_sample | 1024 | packed | memory | stim | 38 MiB / 38 MiB | 26 MiB / 26 MiB | 1.46 | loss | 3def83e3 |
| rot-d3 | dem_sample | 64 | default | memory | stim | 38 MiB / 38 MiB | 26 MiB / 26 MiB | 1.46 | loss | 3def83e3 |
| rot-d3 | dem_sample | 64 | packed | memory | stim | 38 MiB / 38 MiB | 26 MiB / 26 MiB | 1.46 | loss | 3def83e3 |
| rot-d3 | dem_setup |  |  | memory | stim | 38 MiB / 38 MiB | 26 MiB / 26 MiB | 1.46 | loss | 3def83e3 |
| rot-d3 | frame_first | 1 | packed | memory | stim | 38 MiB / 38 MiB | 26 MiB / 26 MiB | 1.46 | loss | 3def83e3 |
| rot-d3 | frame_first | 1024 | packed | memory | stim | 38 MiB / 38 MiB | 26 MiB / 26 MiB | 1.46 | loss | 3def83e3 |
| rot-d3 | frame_sample | 1 | default | memory | stim | 38 MiB / 38 MiB | 26 MiB / 26 MiB | 1.46 | loss | 3def83e3 |
| rot-d3 | frame_sample | 1 | packed | memory | stim | 38 MiB / 38 MiB | 26 MiB / 26 MiB | 1.46 | loss | 3def83e3 |
| rot-d3 | frame_sample | 1024 | default | memory | stim | 38 MiB / 38 MiB | 26 MiB / 26 MiB | 1.46 | loss | 3def83e3 |
| rot-d3 | frame_sample | 1024 | packed | memory | stim | 38 MiB / 38 MiB | 26 MiB / 26 MiB | 1.46 | loss | 3def83e3 |
| rot-d3 | frame_sample | 64 | default | memory | stim | 38 MiB / 38 MiB | 26 MiB / 26 MiB | 1.46 | loss | 3def83e3 |
| rot-d3 | frame_sample | 64 | packed | memory | stim | 38 MiB / 38 MiB | 26 MiB / 26 MiB | 1.46 | loss | 3def83e3 |
| rot-d3 | frame_setup |  |  | memory | stim | 38 MiB / 38 MiB | 26 MiB / 26 MiB | 1.46 | loss | 3def83e3 |
| rot-d3 | measure_sample | 1 | default | memory | stim | 38 MiB / 38 MiB | 26 MiB / 26 MiB | 1.46 | loss | 3def83e3 |
| rot-d3 | measure_sample | 1 | packed | memory | stim | 38 MiB / 38 MiB | 26 MiB / 26 MiB | 1.46 | loss | 3def83e3 |
| rot-d3 | measure_sample | 1024 | default | memory | stim | 38 MiB / 38 MiB | 26 MiB / 26 MiB | 1.46 | loss | 3def83e3 |
| rot-d3 | measure_sample | 1024 | packed | memory | stim | 38 MiB / 38 MiB | 26 MiB / 26 MiB | 1.46 | loss | 3def83e3 |
| rot-d3 | measure_sample | 64 | default | memory | stim | 38 MiB / 38 MiB | 26 MiB / 26 MiB | 1.46 | loss | 3def83e3 |
| rot-d3 | measure_sample | 64 | packed | memory | stim | 38 MiB / 38 MiB | 26 MiB / 26 MiB | 1.46 | loss | 3def83e3 |
| rot-d5 | frame_first | 1 | packed | memory | stim | 38 MiB / 38 MiB | 26 MiB / 26 MiB | 1.46 | loss | 3def83e3 |
| rot-d5 | frame_sample | 1 | default | memory | stim | 38 MiB / 38 MiB | 26 MiB / 26 MiB | 1.46 | loss | 3def83e3 |
| rot-d5 | frame_sample | 1 | packed | memory | stim | 38 MiB / 38 MiB | 26 MiB / 26 MiB | 1.46 | loss | 3def83e3 |
| rot-d5 | frame_sample | 1024 | packed | memory | stim | 38 MiB / 38 MiB | 26 MiB / 26 MiB | 1.46 | loss | 3def83e3 |
| rot-d5 | frame_sample | 64 | default | memory | stim | 38 MiB / 38 MiB | 26 MiB / 26 MiB | 1.46 | loss | 3def83e3 |
| rot-d5 | frame_sample | 64 | packed | memory | stim | 38 MiB / 38 MiB | 26 MiB / 26 MiB | 1.46 | loss | 3def83e3 |
| rot-d5 | frame_setup |  |  | memory | stim | 38 MiB / 38 MiB | 26 MiB / 26 MiB | 1.46 | loss | 3def83e3 |
| rot-d5 | measure_sample | 1 | default | memory | stim | 38 MiB / 38 MiB | 26 MiB / 26 MiB | 1.46 | loss | 3def83e3 |
| rot-d5 | measure_sample | 1 | packed | memory | stim | 38 MiB / 38 MiB | 26 MiB / 26 MiB | 1.46 | loss | 3def83e3 |
| rot-d5 | measure_sample | 1024 | packed | memory | stim | 38 MiB / 38 MiB | 26 MiB / 26 MiB | 1.46 | loss | 3def83e3 |
| rot-d5 | measure_sample | 64 | default | memory | stim | 38 MiB / 38 MiB | 26 MiB / 26 MiB | 1.46 | loss | 3def83e3 |
| rot-d5 | measure_sample | 64 | packed | memory | stim | 38 MiB / 38 MiB | 26 MiB / 26 MiB | 1.46 | loss | 3def83e3 |
| rot-d21 | measure_sample | 64 | packed | memory | stim | 52 MiB / 52 MiB | 36 MiB / 36 MiB | 1.44 | loss | 3def83e3 |
| rep-d81 | measure_sample | 64 | default | memory | stim | 46 MiB / 46 MiB | 32 MiB / 32 MiB | 1.44 | loss | 3def83e3 |
| rot-d3-r5000 | measure_sample | 1024 | packed | memory | stim | 142 MiB / 142 MiB | 99 MiB / 100 MiB | 1.43 | loss | 3def83e3 |
| fresh-rot-d11 | frame_sample | 1024 | packed | memory | stim | 40 MiB / 40 MiB | 28 MiB / 28 MiB | 1.43 | loss | 3def83e3 |
| rot-d11 | frame_first | 1024 | packed | memory | stim | 40 MiB / 40 MiB | 28 MiB / 28 MiB | 1.43 | loss | 3def83e3 |
| rot-d11 | frame_sample | 1024 | packed | memory | stim | 40 MiB / 40 MiB | 28 MiB / 28 MiB | 1.43 | loss | 3def83e3 |
| rot-d11 | measure_sample | 1 | default | memory | stim | 40 MiB / 40 MiB | 28 MiB / 28 MiB | 1.43 | loss | 3def83e3 |
| rot-d11 | measure_sample | 1 | packed | memory | stim | 40 MiB / 40 MiB | 28 MiB / 28 MiB | 1.43 | loss | 3def83e3 |
| rot-d11 | measure_sample | 1024 | packed | memory | stim | 40 MiB / 40 MiB | 28 MiB / 28 MiB | 1.43 | loss | 3def83e3 |
| rot-d11 | measure_sample | 64 | default | memory | stim | 40 MiB / 40 MiB | 28 MiB / 28 MiB | 1.43 | loss | 3def83e3 |
| rot-d11 | measure_sample | 64 | packed | memory | stim | 40 MiB / 40 MiB | 28 MiB / 28 MiB | 1.43 | loss | 3def83e3 |
| rot-d11-biased | frame_first | 1 | packed | memory | stim | 40 MiB / 40 MiB | 28 MiB / 28 MiB | 1.43 | loss | 3def83e3 |
| rot-d11-biased | frame_first | 1024 | packed | memory | stim | 40 MiB / 40 MiB | 28 MiB / 28 MiB | 1.43 | loss | 3def83e3 |
| rot-d11-biased | frame_sample | 1 | default | memory | stim | 40 MiB / 40 MiB | 28 MiB / 28 MiB | 1.43 | loss | 3def83e3 |
| rot-d11-biased | frame_sample | 1 | packed | memory | stim | 40 MiB / 40 MiB | 28 MiB / 28 MiB | 1.43 | loss | 3def83e3 |
| rot-d11-biased | frame_sample | 1024 | packed | memory | stim | 40 MiB / 40 MiB | 28 MiB / 28 MiB | 1.43 | loss | 3def83e3 |
| rot-d11-biased | frame_sample | 64 | default | memory | stim | 40 MiB / 40 MiB | 28 MiB / 28 MiB | 1.43 | loss | 3def83e3 |
| rot-d11-biased | frame_sample | 64 | packed | memory | stim | 40 MiB / 40 MiB | 28 MiB / 28 MiB | 1.43 | loss | 3def83e3 |
| rot-d11-biased | frame_setup |  |  | memory | stim | 40 MiB / 40 MiB | 28 MiB / 28 MiB | 1.43 | loss | 3def83e3 |
| rot-d11-biased | measure_sample | 1 | default | memory | stim | 40 MiB / 40 MiB | 28 MiB / 28 MiB | 1.43 | loss | 3def83e3 |
| rot-d11-biased | measure_sample | 1 | packed | memory | stim | 40 MiB / 40 MiB | 28 MiB / 28 MiB | 1.43 | loss | 3def83e3 |
| rot-d11-biased | measure_sample | 64 | packed | memory | stim | 40 MiB / 40 MiB | 28 MiB / 28 MiB | 1.43 | loss | 3def83e3 |
| rot-d11-p0.01 | frame_first | 1024 | packed | memory | stim | 40 MiB / 40 MiB | 28 MiB / 28 MiB | 1.43 | loss | 3def83e3 |
| rot-d11-p0.01 | frame_sample | 1024 | packed | memory | stim | 40 MiB / 40 MiB | 28 MiB / 28 MiB | 1.43 | loss | 3def83e3 |
| rot-d11-p0.01 | frame_sample | 64 | default | memory | stim | 40 MiB / 40 MiB | 28 MiB / 28 MiB | 1.43 | loss | 3def83e3 |
| rot-d11-p0.01 | frame_sample | 64 | packed | memory | stim | 40 MiB / 40 MiB | 28 MiB / 28 MiB | 1.43 | loss | 3def83e3 |
| rot-d11-p0.01 | measure_sample | 1 | default | memory | stim | 40 MiB / 40 MiB | 28 MiB / 28 MiB | 1.43 | loss | 3def83e3 |
| rot-d11-p0.01 | measure_sample | 1 | packed | memory | stim | 40 MiB / 40 MiB | 28 MiB / 28 MiB | 1.43 | loss | 3def83e3 |
| rot-d11-p0.01 | measure_sample | 1024 | packed | memory | stim | 40 MiB / 40 MiB | 28 MiB / 28 MiB | 1.43 | loss | 3def83e3 |
| rot-d11-p0.01 | measure_sample | 64 | default | memory | stim | 40 MiB / 40 MiB | 28 MiB / 28 MiB | 1.43 | loss | 3def83e3 |
| rot-d11-p0.01 | measure_sample | 64 | packed | memory | stim | 40 MiB / 40 MiB | 28 MiB / 28 MiB | 1.43 | loss | 3def83e3 |
| rot-d5 | dem_first | 1 | packed | memory | stim | 40 MiB / 40 MiB | 28 MiB / 28 MiB | 1.43 | loss | 3def83e3 |
| rot-d5 | dem_first | 1024 | packed | memory | stim | 40 MiB / 40 MiB | 28 MiB / 28 MiB | 1.43 | loss | 3def83e3 |
| rot-d5 | dem_sample | 1 | default | memory | stim | 40 MiB / 40 MiB | 28 MiB / 28 MiB | 1.43 | loss | 3def83e3 |
| rot-d5 | dem_sample | 1 | packed | memory | stim | 40 MiB / 40 MiB | 28 MiB / 28 MiB | 1.43 | loss | 3def83e3 |
| rot-d5 | dem_sample | 1024 | default | memory | stim | 40 MiB / 40 MiB | 28 MiB / 28 MiB | 1.43 | loss | 3def83e3 |
| rot-d5 | dem_sample | 1024 | packed | memory | stim | 40 MiB / 40 MiB | 28 MiB / 28 MiB | 1.43 | loss | 3def83e3 |
| rot-d5 | dem_sample | 64 | default | memory | stim | 40 MiB / 40 MiB | 28 MiB / 28 MiB | 1.43 | loss | 3def83e3 |
| rot-d5 | dem_sample | 64 | packed | memory | stim | 40 MiB / 40 MiB | 28 MiB / 28 MiB | 1.43 | loss | 3def83e3 |
| rot-d5 | dem_setup |  |  | memory | stim | 40 MiB / 40 MiB | 28 MiB / 28 MiB | 1.43 | loss | 3def83e3 |
| rot-d11-p0.01 | dem_first | 1 | packed | memory | stim | 48 MiB / 48 MiB | 34 MiB / 34 MiB | 1.42 | loss | 3def83e3 |
| rot-d11 | dem_setup |  |  | memory | stim | 48 MiB / 48 MiB | 34 MiB / 34 MiB | 1.42 | loss | 3def83e3 |
| rot-d11 | dem_sample | 1024 | default | memory | stim | 48 MiB / 48 MiB | 34 MiB / 34 MiB | 1.41 | loss | 3def83e3 |
| rot-d11 | dem_sample | 1024 | packed | memory | stim | 48 MiB / 48 MiB | 34 MiB / 34 MiB | 1.41 | loss | 3def83e3 |
| rot-d11-p0.01 | dem_sample | 1024 | default | memory | stim | 48 MiB / 48 MiB | 34 MiB / 34 MiB | 1.41 | loss | 3def83e3 |
| rot-d11-p0.01 | dem_sample | 1024 | packed | memory | stim | 48 MiB / 48 MiB | 34 MiB / 34 MiB | 1.41 | loss | 3def83e3 |
| rot-d21 | frame_sample | 1 | default | memory | stim | 48 MiB / 48 MiB | 34 MiB / 34 MiB | 1.41 | loss | 3def83e3 |
| rot-d21 | frame_sample | 1 | packed | memory | stim | 48 MiB / 48 MiB | 34 MiB / 34 MiB | 1.41 | loss | 3def83e3 |
| rot-d21 | frame_sample | 64 | default | memory | stim | 48 MiB / 48 MiB | 34 MiB / 34 MiB | 1.41 | loss | 3def83e3 |
| rot-d21 | frame_sample | 64 | packed | memory | stim | 48 MiB / 48 MiB | 34 MiB / 34 MiB | 1.41 | loss | 3def83e3 |
| rot-d5-r1000 | measure_sample | 64 | default | memory | stim | 78 MiB / 78 MiB | 56 MiB / 55 MiB | 1.41 | loss | 3def83e3 |
| rot-d11-p0.01 | dem_setup |  |  | memory | stim | 48 MiB / 48 MiB | 35 MiB / 34 MiB | 1.40 | loss | 3def83e3 |
| rot-d11-biased | frame_sample | 1024 | default | memory | stim | 42 MiB / 42 MiB | 30 MiB / 30 MiB | 1.40 | loss | 3def83e3 |
| rot-d11-p0.01 | frame_sample | 1024 | default | memory | stim | 42 MiB / 42 MiB | 30 MiB / 30 MiB | 1.40 | loss | 3def83e3 |
| rot-d11 | dem_first | 1 | packed | memory | stim | 48 MiB / 48 MiB | 34 MiB / 34 MiB | 1.40 | loss | 3def83e3 |
| rot-d21 | measure_sample | 1 | default | memory | stim | 50 MiB / 50 MiB | 36 MiB / 36 MiB | 1.39 | loss | 3def83e3 |
| rot-d21 | measure_sample | 1 | packed | memory | stim | 50 MiB / 50 MiB | 36 MiB / 36 MiB | 1.39 | loss | 3def83e3 |
| rot-d5-r1000 | measure_sample | 64 | packed | memory | stim | 76 MiB / 76 MiB | 55 MiB / 55 MiB | 1.38 | loss | 3def83e3 |
| rep-d81 | frame_first | 1 | packed | memory | stim | 44 MiB / 44 MiB | 32 MiB / 32 MiB | 1.38 | loss | 3def83e3 |
| rep-d81 | frame_sample | 64 | default | memory | stim | 44 MiB / 44 MiB | 32 MiB / 32 MiB | 1.38 | loss | 3def83e3 |
| rep-d81 | frame_setup |  |  | memory | stim | 44 MiB / 44 MiB | 32 MiB / 32 MiB | 1.38 | loss | 3def83e3 |
| rot-d21 | frame_sample | 1024 | packed | memory | stim | 52 MiB / 52 MiB | 38 MiB / 38 MiB | 1.37 | loss | 3def83e3 |
| fresh-rot-d11 | frame_first | 1 | packed | memory | stim | 38 MiB / 38 MiB | 28 MiB / 28 MiB | 1.36 | loss | 3def83e3 |
| fresh-rot-d11 | frame_sample | 1 | default | memory | stim | 38 MiB / 38 MiB | 28 MiB / 28 MiB | 1.36 | loss | 3def83e3 |
| fresh-rot-d11 | frame_sample | 1 | packed | memory | stim | 38 MiB / 38 MiB | 28 MiB / 28 MiB | 1.36 | loss | 3def83e3 |
| fresh-rot-d11 | frame_sample | 64 | default | memory | stim | 38 MiB / 38 MiB | 28 MiB / 28 MiB | 1.36 | loss | 3def83e3 |
| fresh-rot-d11 | frame_sample | 64 | packed | memory | stim | 38 MiB / 38 MiB | 28 MiB / 28 MiB | 1.36 | loss | 3def83e3 |
| fresh-rot-d11 | frame_setup |  |  | memory | stim | 38 MiB / 38 MiB | 28 MiB / 28 MiB | 1.36 | loss | 3def83e3 |
| fresh-rot-d5 | frame_first | 1024 | packed | memory | stim | 38 MiB / 38 MiB | 28 MiB / 28 MiB | 1.36 | loss | 3def83e3 |
| fresh-rot-d5 | frame_sample | 1024 | default | memory | stim | 38 MiB / 38 MiB | 28 MiB / 28 MiB | 1.36 | loss | 3def83e3 |
| fresh-rot-d5 | frame_sample | 1024 | packed | memory | stim | 38 MiB / 38 MiB | 28 MiB / 28 MiB | 1.36 | loss | 3def83e3 |
| fresh-rot-d5 | measure_sample | 1024 | default | memory | stim | 38 MiB / 38 MiB | 28 MiB / 28 MiB | 1.36 | loss | 3def83e3 |
| rep-d9 | measure_sample | 65536 | packed | memory | stim | 38 MiB / 38 MiB | 28 MiB / 28 MiB | 1.36 | loss | 3def83e3 |
| rot-d11 | frame_first | 1 | packed | memory | stim | 38 MiB / 38 MiB | 28 MiB / 28 MiB | 1.36 | loss | 3def83e3 |
| rot-d11 | frame_sample | 1 | default | memory | stim | 38 MiB / 38 MiB | 28 MiB / 28 MiB | 1.36 | loss | 3def83e3 |
| rot-d11 | frame_sample | 1 | packed | memory | stim | 38 MiB / 38 MiB | 28 MiB / 28 MiB | 1.36 | loss | 3def83e3 |
| rot-d11 | frame_sample | 64 | default | memory | stim | 38 MiB / 38 MiB | 28 MiB / 28 MiB | 1.36 | loss | 3def83e3 |
| rot-d11 | frame_sample | 64 | packed | memory | stim | 38 MiB / 38 MiB | 28 MiB / 28 MiB | 1.36 | loss | 3def83e3 |
| rot-d11 | frame_setup |  |  | memory | stim | 38 MiB / 38 MiB | 28 MiB / 28 MiB | 1.36 | loss | 3def83e3 |
| rot-d11-p0.01 | frame_first | 1 | packed | memory | stim | 38 MiB / 38 MiB | 28 MiB / 28 MiB | 1.36 | loss | 3def83e3 |
| rot-d11-p0.01 | frame_sample | 1 | default | memory | stim | 38 MiB / 38 MiB | 28 MiB / 28 MiB | 1.36 | loss | 3def83e3 |
| rot-d11-p0.01 | frame_sample | 1 | packed | memory | stim | 38 MiB / 38 MiB | 28 MiB / 28 MiB | 1.36 | loss | 3def83e3 |
| rot-d11-p0.01 | frame_setup |  |  | memory | stim | 38 MiB / 38 MiB | 28 MiB / 28 MiB | 1.36 | loss | 3def83e3 |
| rot-d3 | measure_sample | 65536 | packed | memory | stim | 38 MiB / 38 MiB | 28 MiB / 28 MiB | 1.36 | loss | 3def83e3 |
| rot-d5 | frame_first | 1024 | packed | memory | stim | 38 MiB / 38 MiB | 28 MiB / 28 MiB | 1.36 | loss | 3def83e3 |
| rot-d5 | frame_sample | 1024 | default | memory | stim | 38 MiB / 38 MiB | 28 MiB / 28 MiB | 1.36 | loss | 3def83e3 |
| rot-d5 | measure_sample | 1024 | default | memory | stim | 38 MiB / 38 MiB | 28 MiB / 28 MiB | 1.36 | loss | 3def83e3 |
| rep-d81 | frame_sample | 1024 | packed | memory | stim | 46 MiB / 46 MiB | 34 MiB / 34 MiB | 1.35 | loss | 3def83e3 |
| rot-d5-r1000 | frame_sample | 64 | default | memory | stim | 68 MiB / 68 MiB | 50 MiB / 51 MiB | 1.35 | loss | 3def83e3 |
| fresh-rot-d11 | frame_first | 1024 | packed | memory | stim | 40 MiB / 40 MiB | 30 MiB / 30 MiB | 1.33 | loss | 3def83e3 |
| fresh-rot-d11 | frame_sample | 1024 | default | memory | stim | 40 MiB / 40 MiB | 30 MiB / 30 MiB | 1.33 | loss | 3def83e3 |
| rot-d11 | frame_sample | 1024 | default | memory | stim | 40 MiB / 40 MiB | 30 MiB / 30 MiB | 1.33 | loss | 3def83e3 |
| rot-d21 | frame_first | 1 | packed | memory | stim | 48 MiB / 48 MiB | 36 MiB / 36 MiB | 1.33 | loss | 3def83e3 |
| rot-d21 | frame_setup |  |  | memory | stim | 48 MiB / 48 MiB | 36 MiB / 36 MiB | 1.33 | loss | 3def83e3 |
| rot-d5 | dem |  |  | memory | xtim | 40 MiB / 40 MiB | 30 MiB / 30 MiB | 1.33 | loss | 3def83e3 |
| rep-d81 | frame_sample | 1024 | default | memory | stim | 52 MiB / 52 MiB | 39 MiB / 40 MiB | 1.31 | loss | 3def83e3 |
| rot-d5-r1000 | frame_sample | 1 | packed | memory | stim | 66 MiB / 66 MiB | 50 MiB / 50 MiB | 1.31 | loss | 3def83e3 |
| rot-d5-r1000 | measure_sample | 1 | default | memory | stim | 72 MiB / 72 MiB | 55 MiB / 55 MiB | 1.31 | loss | 3def83e3 |
| rot-d5-r1000 | frame_sample | 1 | default | memory | stim | 66 MiB / 66 MiB | 51 MiB / 50 MiB | 1.31 | loss | 3def83e3 |
| rot-d21 | frame_first | 1024 | packed | memory | stim | 52 MiB / 52 MiB | 40 MiB / 40 MiB | 1.30 | loss | 3def83e3 |
| rot-d5-r1000 | read |  |  | memory | stim | 78 MiB / 78 MiB | 60 MiB / 60 MiB | 1.30 | loss | 3def83e3 |
| rot-d21 | frame_sample | 1024 | default | memory | stim | 60 MiB / 61 MiB | 47 MiB / 47 MiB | 1.30 | loss | 3def83e3 |
| rot-d5-r1000 | frame_sample | 64 | packed | memory | stim | 66 MiB / 66 MiB | 51 MiB / 51 MiB | 1.30 | loss | 3def83e3 |
| rot-d5-r1000 | measure_sample | 1 | packed | memory | stim | 72 MiB / 72 MiB | 55 MiB / 56 MiB | 1.29 | loss | 3def83e3 |
| rot-d5-r1000 | one_shot_again |  |  | memory | stim | 72 MiB / 72 MiB | 55 MiB / 56 MiB | 1.29 | loss | 3def83e3 |
| rot-d5-r1000 | build |  |  | memory | stim | 58 MiB / 58 MiB | 45 MiB / 45 MiB | 1.29 | loss | 3def83e3 |
| rot-d5-r1000 | one_shot |  |  | memory | stim | 72 MiB / 72 MiB | 56 MiB / 56 MiB | 1.28 | loss | 3def83e3 |
| rot-d11 | dem_first | 1024 | packed | memory | stim | 48 MiB / 48 MiB | 38 MiB / 37 MiB | 1.28 | loss | 3def83e3 |
| rep-d81 | frame_first | 1024 | packed | memory | stim | 46 MiB / 46 MiB | 36 MiB / 36 MiB | 1.28 | loss | 3def83e3 |
| rot-d11-p0.01 | dem_first | 1024 | packed | memory | stim | 48 MiB / 48 MiB | 38 MiB / 38 MiB | 1.27 | loss | 3def83e3 |
| rot-d5 | measure_sample | 65536 | packed | memory | stim | 40 MiB / 40 MiB | 31 MiB / 32 MiB | 1.27 | loss | 3def83e3 |
| fresh-rot-d5 | measure_sample | 65536 | packed | memory | stim | 40 MiB / 40 MiB | 32 MiB / 31 MiB | 1.27 | loss | 3def83e3 |
| rot-d3-r5000 | measure_sample | 64 | default | memory | stim | 126 MiB / 125 MiB | 99 MiB / 99 MiB | 1.27 | loss | 3def83e3 |
| rep-d9 | dem |  |  | memory | xtim | 38 MiB / 38 MiB | 30 MiB / 30 MiB | 1.27 | loss | 3def83e3 |
| rot-d3 | dem |  |  | memory | xtim | 38 MiB / 38 MiB | 30 MiB / 30 MiB | 1.27 | loss | 3def83e3 |
| rep-d9 | dem_first | 65536 | packed | memory | stim | 40 MiB / 40 MiB | 32 MiB / 32 MiB | 1.25 | loss | 3def83e3 |
| rep-d9 | dem_first | 65536 | packed | memory | xtim | 40 MiB / 40 MiB | 32 MiB / 32 MiB | 1.25 | loss | 3def83e3 |
| rep-d9 | dem_sample | 65536 | packed | memory | stim | 40 MiB / 40 MiB | 32 MiB / 32 MiB | 1.25 | loss | 3def83e3 |
| rep-d9 | dem_sample | 65536 | packed | memory | xtim | 40 MiB / 40 MiB | 32 MiB / 32 MiB | 1.25 | loss | 3def83e3 |
| rot-d3 | dem_sample | 65536 | default | memory | stim | 40 MiB / 40 MiB | 32 MiB / 32 MiB | 1.25 | loss | 3def83e3 |
| rot-d5 | dem_first | 1 | packed | memory | xtim | 40 MiB / 40 MiB | 32 MiB / 32 MiB | 1.25 | loss | 3def83e3 |
| rot-d5 | dem_first | 1024 | packed | memory | xtim | 40 MiB / 40 MiB | 32 MiB / 32 MiB | 1.25 | loss | 3def83e3 |
| rot-d5 | dem_sample | 1 | packed | memory | xtim | 40 MiB / 40 MiB | 32 MiB / 32 MiB | 1.25 | loss | 3def83e3 |
| rot-d5 | dem_sample | 1024 | packed | memory | xtim | 40 MiB / 40 MiB | 32 MiB / 32 MiB | 1.25 | loss | 3def83e3 |
| rot-d5 | dem_sample | 64 | packed | memory | xtim | 40 MiB / 40 MiB | 32 MiB / 32 MiB | 1.25 | loss | 3def83e3 |
| rot-d5 | dem_setup |  |  | memory | xtim | 40 MiB / 40 MiB | 32 MiB / 32 MiB | 1.25 | loss | 3def83e3 |
| rot-d11-biased | dem |  |  | memory | xtim | 54 MiB / 54 MiB | 44 MiB / 44 MiB | 1.23 | loss | 3def83e3 |
| rot-d11-biased | dem_sample | 1024 | packed | memory | xtim | 54 MiB / 54 MiB | 44 MiB / 44 MiB | 1.23 | loss | 3def83e3 |
| rot-d11-biased | dem_sample | 64 | packed | memory | xtim | 54 MiB / 54 MiB | 44 MiB / 44 MiB | 1.23 | loss | 3def83e3 |
| rot-d11-biased | dem_setup |  |  | memory | xtim | 54 MiB / 54 MiB | 44 MiB / 44 MiB | 1.23 | loss | 3def83e3 |
| rot-d3-r5000 | measure_sample | 64 | packed | memory | stim | 121 MiB / 121 MiB | 98 MiB / 99 MiB | 1.23 | loss | 3def83e3 |
| rot-d3-r5000 | frame_sample | 64 | default | memory | stim | 106 MiB / 107 MiB | 86 MiB / 87 MiB | 1.23 | loss | 3def83e3 |
| rot-d3 | dem_sample | 1048576 | packed | memory | xtim | 44 MiB / 44 MiB | 36 MiB / 36 MiB | 1.22 | loss | 3def83e3 |
| rep-d9 | dem_sample | 65536 | default | memory | stim | 43 MiB / 44 MiB | 37 MiB / 36 MiB | 1.20 | loss | 3def83e3 |
| rot-d11-biased | dem_first | 1 | packed | memory | xtim | 54 MiB / 54 MiB | 46 MiB / 44 MiB | 1.20 | loss | 3def83e3 |
| rot-d11-biased | dem_first | 1024 | packed | memory | xtim | 54 MiB / 54 MiB | 46 MiB / 44 MiB | 1.20 | loss | 3def83e3 |
| rot-d11-biased | dem_sample | 1 | packed | memory | xtim | 54 MiB / 54 MiB | 44 MiB / 46 MiB | 1.20 | loss | 3def83e3 |
| rot-d21 | dem |  |  | memory | stim | 102 MiB / 102 MiB | 85 MiB / 86 MiB | 1.19 | loss | 3def83e3 |
| rot-d5-r1000 | frame_sample | 1024 | default | memory | stim | 100 MiB / 100 MiB | 83 MiB / 84 MiB | 1.19 | loss | 3def83e3 |
| rep-d9 | dem_first | 1 | packed | memory | xtim | 38 MiB / 38 MiB | 32 MiB / 32 MiB | 1.19 | loss | 3def83e3 |
| rep-d9 | dem_first | 1024 | packed | memory | xtim | 38 MiB / 38 MiB | 32 MiB / 32 MiB | 1.19 | loss | 3def83e3 |
| rep-d9 | dem_sample | 1 | packed | memory | xtim | 38 MiB / 38 MiB | 32 MiB / 32 MiB | 1.19 | loss | 3def83e3 |
| rep-d9 | dem_sample | 1024 | packed | memory | xtim | 38 MiB / 38 MiB | 32 MiB / 32 MiB | 1.19 | loss | 3def83e3 |
| rep-d9 | dem_sample | 64 | packed | memory | xtim | 38 MiB / 38 MiB | 32 MiB / 32 MiB | 1.19 | loss | 3def83e3 |
| rep-d9 | dem_setup |  |  | memory | xtim | 38 MiB / 38 MiB | 32 MiB / 32 MiB | 1.19 | loss | 3def83e3 |
| rep-d9 | frame_first | 65536 | packed | memory | stim | 38 MiB / 38 MiB | 32 MiB / 32 MiB | 1.19 | loss | 3def83e3 |
| rep-d9 | frame_sample | 65536 | packed | memory | stim | 38 MiB / 38 MiB | 32 MiB / 32 MiB | 1.19 | loss | 3def83e3 |
| rot-d3 | dem_first | 1 | packed | memory | xtim | 38 MiB / 38 MiB | 32 MiB / 32 MiB | 1.19 | loss | 3def83e3 |
| rot-d3 | dem_first | 1024 | packed | memory | xtim | 38 MiB / 38 MiB | 32 MiB / 32 MiB | 1.19 | loss | 3def83e3 |
| rot-d3 | dem_first | 65536 | packed | memory | stim | 38 MiB / 38 MiB | 32 MiB / 32 MiB | 1.19 | loss | 3def83e3 |
| rot-d3 | dem_first | 65536 | packed | memory | xtim | 38 MiB / 38 MiB | 32 MiB / 32 MiB | 1.19 | loss | 3def83e3 |
| rot-d3 | dem_sample | 1 | packed | memory | xtim | 38 MiB / 38 MiB | 32 MiB / 32 MiB | 1.19 | loss | 3def83e3 |
| rot-d3 | dem_sample | 1024 | packed | memory | xtim | 38 MiB / 38 MiB | 32 MiB / 32 MiB | 1.19 | loss | 3def83e3 |
| rot-d3 | dem_sample | 64 | packed | memory | xtim | 38 MiB / 38 MiB | 32 MiB / 32 MiB | 1.19 | loss | 3def83e3 |
| rot-d3 | dem_sample | 65536 | packed | memory | stim | 38 MiB / 38 MiB | 32 MiB / 32 MiB | 1.19 | loss | 3def83e3 |
| rot-d3 | dem_sample | 65536 | packed | memory | xtim | 38 MiB / 38 MiB | 32 MiB / 32 MiB | 1.19 | loss | 3def83e3 |
| rot-d3 | dem_setup |  |  | memory | xtim | 38 MiB / 38 MiB | 32 MiB / 32 MiB | 1.19 | loss | 3def83e3 |
| rot-d3 | frame_first | 1 | packed | memory | xtim | 38 MiB / 38 MiB | 32 MiB / 32 MiB | 1.19 | loss | 3def83e3 |
| rot-d3 | frame_first | 1024 | packed | memory | xtim | 38 MiB / 38 MiB | 32 MiB / 32 MiB | 1.19 | loss | 3def83e3 |
| rot-d3 | frame_first | 65536 | packed | memory | stim | 38 MiB / 38 MiB | 32 MiB / 32 MiB | 1.19 | loss | 3def83e3 |
| rot-d3 | frame_sample | 1 | packed | memory | xtim | 38 MiB / 38 MiB | 32 MiB / 32 MiB | 1.19 | loss | 3def83e3 |
| rot-d3 | frame_sample | 1024 | packed | memory | xtim | 38 MiB / 38 MiB | 32 MiB / 32 MiB | 1.19 | loss | 3def83e3 |
| rot-d3 | frame_sample | 64 | packed | memory | xtim | 38 MiB / 38 MiB | 32 MiB / 32 MiB | 1.19 | loss | 3def83e3 |
| rot-d3 | frame_sample | 65536 | packed | memory | stim | 38 MiB / 38 MiB | 32 MiB / 32 MiB | 1.19 | loss | 3def83e3 |
| rot-d3 | frame_setup |  |  | memory | xtim | 38 MiB / 38 MiB | 32 MiB / 32 MiB | 1.19 | loss | 3def83e3 |
| rot-d3-r5000 | frame_sample | 64 | packed | memory | stim | 104 MiB / 104 MiB | 88 MiB / 88 MiB | 1.19 | loss | 3def83e3 |
| rot-d5 | dem_first | 65536 | packed | memory | xtim | 40 MiB / 40 MiB | 34 MiB / 34 MiB | 1.18 | loss | 3def83e3 |
| rot-d5 | dem_sample | 65536 | packed | memory | xtim | 40 MiB / 40 MiB | 34 MiB / 34 MiB | 1.18 | loss | 3def83e3 |
| rot-d3-r5000 | frame_sample | 1 | packed | memory | stim | 102 MiB / 102 MiB | 87 MiB / 87 MiB | 1.17 | loss | 3def83e3 |
| rep-d9 | dem_sample | 1048576 | packed | memory | xtim | 50 MiB / 50 MiB | 43 MiB / 43 MiB | 1.17 | loss | 3def83e3 |
| rot-d3-r5000 | frame_sample | 1 | default | memory | stim | 102 MiB / 102 MiB | 87 MiB / 87 MiB | 1.17 | loss | 3def83e3 |
| rot-d3-r5000 | frame_sample | 1024 | packed | memory | stim | 124 MiB / 124 MiB | 106 MiB / 106 MiB | 1.16 | loss | 3def83e3 |
| rot-d5-r1000 | frame_first | 1024 | packed | memory | stim | 80 MiB / 79 MiB | 69 MiB / 69 MiB | 1.16 | loss | 3def83e3 |
| rot-d3-r5000 | measure_sample | 1 | default | memory | stim | 113 MiB / 113 MiB | 98 MiB / 99 MiB | 1.15 | loss | 3def83e3 |
| rot-d3-r5000 | measure_sample | 1 | packed | memory | stim | 113 MiB / 113 MiB | 99 MiB / 99 MiB | 1.15 | loss | 3def83e3 |
| rep-d9 | frame_sample | 65536 | default | memory | stim | 42 MiB / 42 MiB | 37 MiB / 36 MiB | 1.15 | loss | 3def83e3 |
| fresh-rot-d5 | build |  |  | memory | xtim | 32 MiB / 32 MiB | 28 MiB / 28 MiB | 1.14 | loss | 3def83e3 |
| rep-d9 | build |  |  | memory | xtim | 32 MiB / 32 MiB | 28 MiB / 28 MiB | 1.14 | loss | 3def83e3 |
| rot-d3 | build |  |  | memory | xtim | 32 MiB / 32 MiB | 28 MiB / 28 MiB | 1.14 | loss | 3def83e3 |
| rot-d5 | build |  |  | memory | xtim | 32 MiB / 32 MiB | 28 MiB / 28 MiB | 1.14 | loss | 3def83e3 |
| rot-d3-r5000 | one_shot |  |  | memory | stim | 118 MiB / 118 MiB | 104 MiB / 104 MiB | 1.13 | loss | 3def83e3 |
| rot-d3-r5000 | one_shot_again |  |  | memory | stim | 118 MiB / 118 MiB | 104 MiB / 104 MiB | 1.13 | loss | 3def83e3 |
| rot-d3-r5000 | read |  |  | memory | stim | 142 MiB / 142 MiB | 126 MiB / 126 MiB | 1.13 | loss | 3def83e3 |
| rot-d5-r1000 | frame_first | 1 | packed | memory | stim | 66 MiB / 66 MiB | 59 MiB / 59 MiB | 1.12 | loss | 3def83e3 |
| rot-d5 | dem_sample | 1048576 | packed | memory | xtim | 55 MiB / 55 MiB | 49 MiB / 49 MiB | 1.12 | loss | 3def83e3 |
| fresh-rot-d5 | frame_first | 1 | packed | memory | xtim | 38 MiB / 38 MiB | 34 MiB / 34 MiB | 1.12 | loss | 3def83e3 |
| fresh-rot-d5 | frame_first | 1024 | packed | memory | xtim | 38 MiB / 38 MiB | 34 MiB / 34 MiB | 1.12 | loss | 3def83e3 |
| fresh-rot-d5 | frame_sample | 1 | packed | memory | xtim | 38 MiB / 38 MiB | 34 MiB / 34 MiB | 1.12 | loss | 3def83e3 |
| fresh-rot-d5 | frame_sample | 1024 | packed | memory | xtim | 38 MiB / 38 MiB | 34 MiB / 34 MiB | 1.12 | loss | 3def83e3 |
| fresh-rot-d5 | frame_sample | 64 | packed | memory | xtim | 38 MiB / 38 MiB | 34 MiB / 34 MiB | 1.12 | loss | 3def83e3 |
| fresh-rot-d5 | frame_setup |  |  | memory | xtim | 38 MiB / 38 MiB | 34 MiB / 34 MiB | 1.12 | loss | 3def83e3 |
| rep-d9 | frame_first | 1 | packed | memory | xtim | 38 MiB / 38 MiB | 34 MiB / 34 MiB | 1.12 | loss | 3def83e3 |
| rep-d9 | frame_first | 1024 | packed | memory | xtim | 38 MiB / 38 MiB | 34 MiB / 34 MiB | 1.12 | loss | 3def83e3 |
| rep-d9 | frame_first | 65536 | packed | memory | xtim | 38 MiB / 38 MiB | 34 MiB / 34 MiB | 1.12 | loss | 3def83e3 |
| rep-d9 | frame_sample | 1 | packed | memory | xtim | 38 MiB / 38 MiB | 34 MiB / 34 MiB | 1.12 | loss | 3def83e3 |
| rep-d9 | frame_sample | 1024 | packed | memory | xtim | 38 MiB / 38 MiB | 34 MiB / 34 MiB | 1.12 | loss | 3def83e3 |
| rep-d9 | frame_sample | 64 | packed | memory | xtim | 38 MiB / 38 MiB | 34 MiB / 34 MiB | 1.12 | loss | 3def83e3 |
| rep-d9 | frame_sample | 65536 | packed | memory | xtim | 38 MiB / 38 MiB | 34 MiB / 34 MiB | 1.12 | loss | 3def83e3 |
| rep-d9 | frame_setup |  |  | memory | xtim | 38 MiB / 38 MiB | 34 MiB / 34 MiB | 1.12 | loss | 3def83e3 |
| rot-d3 | frame_first | 65536 | packed | memory | xtim | 38 MiB / 38 MiB | 34 MiB / 34 MiB | 1.12 | loss | 3def83e3 |
| rot-d3 | frame_sample | 65536 | default | memory | stim | 38 MiB / 38 MiB | 34 MiB / 34 MiB | 1.12 | loss | 3def83e3 |
| rot-d3 | frame_sample | 65536 | packed | memory | xtim | 38 MiB / 38 MiB | 34 MiB / 34 MiB | 1.12 | loss | 3def83e3 |
| rot-d5 | frame_first | 1 | packed | memory | xtim | 38 MiB / 38 MiB | 34 MiB / 34 MiB | 1.12 | loss | 3def83e3 |
| rot-d5 | frame_first | 1024 | packed | memory | xtim | 38 MiB / 38 MiB | 34 MiB / 34 MiB | 1.12 | loss | 3def83e3 |
| rot-d5 | frame_sample | 1 | packed | memory | xtim | 38 MiB / 38 MiB | 34 MiB / 34 MiB | 1.12 | loss | 3def83e3 |
| rot-d5 | frame_sample | 1024 | packed | memory | xtim | 38 MiB / 38 MiB | 34 MiB / 34 MiB | 1.12 | loss | 3def83e3 |
| rot-d5 | frame_sample | 64 | packed | memory | xtim | 38 MiB / 38 MiB | 34 MiB / 34 MiB | 1.12 | loss | 3def83e3 |
| rot-d5 | frame_setup |  |  | memory | xtim | 38 MiB / 38 MiB | 34 MiB / 34 MiB | 1.12 | loss | 3def83e3 |
| rep-d9 | frame_sample | 1048576 | packed | memory | xtim | 49 MiB / 49 MiB | 44 MiB / 44 MiB | 1.11 | loss | 3def83e3 |
| rot-d3 | frame_sample | 1048576 | packed | memory | xtim | 41 MiB / 41 MiB | 37 MiB / 37 MiB | 1.11 | loss | 3def83e3 |
| rot-d5 | frame_sample | 65536 | default | memory | stim | 46 MiB / 45 MiB | 41 MiB / 42 MiB | 1.09 | loss | 3def83e3 |
| rot-d5 | frame_sample | 65536 | packed | memory | stim | 38 MiB / 38 MiB | 36 MiB / 34 MiB | 1.09 | loss | 3def83e3 |
| rot-d5 | frame_first | 65536 | packed | memory | stim | 38 MiB / 38 MiB | 34 MiB / 36 MiB | 1.09 | loss | 3def83e3 |
| rot-d11 | dem |  |  | memory | xtim | 48 MiB / 48 MiB | 44 MiB / 44 MiB | 1.09 | loss | 3def83e3 |
| rot-d11-p0.01 | dem |  |  | memory | xtim | 48 MiB / 48 MiB | 44 MiB / 44 MiB | 1.09 | loss | 3def83e3 |
| rep-d9 | decoder_setup |  |  | memory | pymatching | 76 MiB / 76 MiB | 70 MiB / 70 MiB | 1.09 | loss | 3def83e3 |
| rot-d3 | decoder_setup |  |  | memory | pymatching | 76 MiB / 76 MiB | 70 MiB / 70 MiB | 1.09 | loss | 3def83e3 |
| rot-d5 | decoder_setup |  |  | memory | pymatching | 76 MiB / 76 MiB | 70 MiB / 70 MiB | 1.09 | loss | 3def83e3 |
| rot-d3-r5000 | frame_sample | 1024 | default | memory | stim | 158 MiB / 159 MiB | 146 MiB / 146 MiB | 1.08 | loss | 3def83e3 |
| rot-d11-p0.01 | measure_sample | 65536 | packed | memory | stim | 65 MiB / 64 MiB | 60 MiB / 60 MiB | 1.07 | loss | 3def83e3 |
| rot-d21 | dem_sample | 64 | packed | memory | stim | 102 MiB / 102 MiB | 95 MiB / 97 MiB | 1.07 | loss | 3def83e3 |
| rot-d11 | measure_sample | 65536 | packed | memory | stim | 63 MiB / 64 MiB | 60 MiB / 60 MiB | 1.06 | loss | 3def83e3 |
| fresh-rot-d11 | build |  |  | memory | xtim | 34 MiB / 34 MiB | 32 MiB / 32 MiB | 1.06 | loss | 3def83e3 |
| rot-d11 | build |  |  | memory | xtim | 34 MiB / 34 MiB | 32 MiB / 32 MiB | 1.06 | loss | 3def83e3 |
| rot-d11-biased | build |  |  | memory | xtim | 34 MiB / 34 MiB | 32 MiB / 32 MiB | 1.06 | loss | 3def83e3 |
| rot-d11-p0.01 | build |  |  | memory | xtim | 34 MiB / 34 MiB | 32 MiB / 32 MiB | 1.06 | loss | 3def83e3 |
| rot-d21 | dem_sample | 1 | default | memory | stim | 101 MiB / 102 MiB | 96 MiB / 95 MiB | 1.06 | loss | 3def83e3 |
| fresh-rot-d5 | frame_sample | 1048576 | packed | memory | xtim | 53 MiB / 53 MiB | 50 MiB / 50 MiB | 1.06 | loss | 3def83e3 |
| rot-d21 | dem_sample | 64 | default | memory | stim | 102 MiB / 102 MiB | 97 MiB / 96 MiB | 1.06 | loss | 3def83e3 |
| rot-d21 | dem_sample | 1024 | packed | memory | stim | 101 MiB / 102 MiB | 96 MiB / 96 MiB | 1.06 | loss | 3def83e3 |
| rot-d5-r1000 | dem_sample | 1 | default | memory | stim | 198 MiB / 197 MiB | 186 MiB / 186 MiB | 1.06 | loss | 3def83e3 |
| rot-d5-r1000 | dem_sample | 64 | packed | memory | stim | 197 MiB / 196 MiB | 186 MiB / 186 MiB | 1.06 | loss | 3def83e3 |
| rot-d5-r1000 | dem_sample | 64 | default | memory | stim | 197 MiB / 197 MiB | 186 MiB / 187 MiB | 1.06 | loss | 3def83e3 |
| rot-d5-r1000 | dem_sample | 1 | packed | memory | stim | 197 MiB / 197 MiB | 186 MiB / 187 MiB | 1.06 | loss | 3def83e3 |
| rot-d11-biased | measure_sample | 65536 | packed | memory | stim | 64 MiB / 64 MiB | 61 MiB / 61 MiB | 1.06 | loss | 3def83e3 |
| rot-d5-r1000 | dem_sample | 1024 | packed | memory | stim | 197 MiB / 197 MiB | 186 MiB / 187 MiB | 1.06 | loss | 3def83e3 |
| fresh-rot-d5 | frame_first | 65536 | packed | memory | xtim | 38 MiB / 38 MiB | 36 MiB / 36 MiB | 1.06 | loss | 3def83e3 |
| fresh-rot-d5 | frame_sample | 65536 | packed | memory | xtim | 38 MiB / 38 MiB | 36 MiB / 36 MiB | 1.06 | loss | 3def83e3 |
| rot-d5 | frame_first | 65536 | packed | memory | xtim | 38 MiB / 38 MiB | 36 MiB / 36 MiB | 1.06 | loss | 3def83e3 |
| rot-d5 | frame_sample | 65536 | packed | memory | xtim | 38 MiB / 38 MiB | 36 MiB / 36 MiB | 1.06 | loss | 3def83e3 |
| rot-d21 | dem_sample | 1 | packed | memory | stim | 102 MiB / 101 MiB | 96 MiB / 97 MiB | 1.05 | loss | 3def83e3 |
| rot-d21 | dem_sample | 1024 | default | memory | stim | 106 MiB / 105 MiB | 100 MiB / 100 MiB | 1.05 | loss | 3def83e3 |
| rot-d5 | frame_sample | 1048576 | packed | memory | xtim | 53 MiB / 54 MiB | 51 MiB / 51 MiB | 1.05 | loss | 3def83e3 |
| fresh-rot-d5 | frame_sample | 65536 | default | memory | stim | 44 MiB / 45 MiB | 43 MiB / 43 MiB | 1.04 | loss | 3def83e3 |
| rot-d11 | dem_first | 1 | packed | memory | xtim | 48 MiB / 48 MiB | 46 MiB / 46 MiB | 1.04 | loss | 3def83e3 |
| rot-d11 | dem_first | 1024 | packed | memory | xtim | 48 MiB / 48 MiB | 46 MiB / 46 MiB | 1.04 | loss | 3def83e3 |
| rot-d11 | dem_sample | 1 | packed | memory | xtim | 48 MiB / 48 MiB | 46 MiB / 46 MiB | 1.04 | loss | 3def83e3 |
| rot-d11 | dem_sample | 1024 | packed | memory | xtim | 48 MiB / 48 MiB | 46 MiB / 46 MiB | 1.04 | loss | 3def83e3 |
| rot-d11 | dem_sample | 64 | packed | memory | xtim | 48 MiB / 48 MiB | 46 MiB / 46 MiB | 1.04 | loss | 3def83e3 |
| rot-d11 | dem_setup |  |  | memory | xtim | 48 MiB / 48 MiB | 46 MiB / 46 MiB | 1.04 | loss | 3def83e3 |
| rot-d11-p0.01 | dem_first | 1 | packed | memory | xtim | 48 MiB / 48 MiB | 46 MiB / 46 MiB | 1.04 | loss | 3def83e3 |
| rot-d11-p0.01 | dem_first | 1024 | packed | memory | xtim | 48 MiB / 48 MiB | 46 MiB / 46 MiB | 1.04 | loss | 3def83e3 |
| rot-d11-p0.01 | dem_sample | 1 | packed | memory | xtim | 48 MiB / 48 MiB | 46 MiB / 46 MiB | 1.04 | loss | 3def83e3 |
| rot-d11-p0.01 | dem_sample | 1024 | packed | memory | xtim | 48 MiB / 48 MiB | 46 MiB / 46 MiB | 1.04 | loss | 3def83e3 |
| rot-d11-p0.01 | dem_sample | 64 | packed | memory | xtim | 48 MiB / 48 MiB | 46 MiB / 46 MiB | 1.04 | loss | 3def83e3 |
| rot-d11-p0.01 | dem_setup |  |  | memory | xtim | 48 MiB / 48 MiB | 46 MiB / 46 MiB | 1.04 | loss | 3def83e3 |
| fresh-rot-d5 | frame_sample | 65536 | packed | memory | stim | 38 MiB / 38 MiB | 37 MiB / 36 MiB | 1.04 | tie | 3def83e3 |
| rot-d3-r5000 | build |  |  | memory | stim | 90 MiB / 90 MiB | 87 MiB / 87 MiB | 1.04 | loss | 3def83e3 |
| fresh-rot-d5 | frame_first | 65536 | packed | memory | stim | 38 MiB / 38 MiB | 37 MiB / 36 MiB | 1.04 | tie | 3def83e3 |
| rot-d11 | dem_sample | 65536 | packed | memory | xtim | 59 MiB / 58 MiB | 56 MiB / 56 MiB | 1.04 | tie | 3def83e3 |
| rot-d11-p0.01 | dem_first | 65536 | packed | memory | xtim | 59 MiB / 58 MiB | 57 MiB / 56 MiB | 1.04 | loss | 3def83e3 |
| rot-d3-r5000 | frame_first | 1 | packed | memory | stim | 102 MiB / 102 MiB | 99 MiB / 98 MiB | 1.03 | loss | 3def83e3 |
| rot-d3-r5000 | frame_setup |  |  | memory | stim | 102 MiB / 102 MiB | 99 MiB / 99 MiB | 1.03 | loss | 3def83e3 |
| rot-d5-r1000 | dem_sample | 1024 | default | memory | stim | 197 MiB / 198 MiB | 192 MiB / 192 MiB | 1.03 | tie | 3def83e3 |
| rot-d11-p0.01 | dem_sample | 65536 | packed | memory | xtim | 59 MiB / 58 MiB | 57 MiB / 57 MiB | 1.03 | tie | 3def83e3 |
| rep-d81 | measure_sample | 65536 | packed | memory | stim | 151 MiB / 151 MiB | 147 MiB / 147 MiB | 1.03 | tie | 3def83e3 |
| rot-d3-r5000 | dem |  |  | memory | stim | 264 MiB / 266 MiB | 259 MiB / 258 MiB | 1.02 | tie | 3def83e3 |
| rot-d11 | decoder_setup |  |  | memory | pymatching | 86 MiB / 86 MiB | 84 MiB / 84 MiB | 1.02 | tie | 3def83e3 |
| rot-d11-p0.01 | decoder_setup |  |  | memory | pymatching | 86 MiB / 86 MiB | 84 MiB / 84 MiB | 1.02 | tie | 3def83e3 |
| rot-d11 | dem_sample | 1048576 | packed | memory | xtim | 215 MiB / 215 MiB | 211 MiB / 211 MiB | 1.02 | tie | 3def83e3 |
| rot-d11 | dem_first | 65536 | packed | memory | xtim | 58 MiB / 58 MiB | 57 MiB / 56 MiB | 1.02 | tie | 3def83e3 |
| rot-d11-p0.01 | dem_sample | 1048576 | packed | memory | xtim | 216 MiB / 215 MiB | 211 MiB / 211 MiB | 1.02 | tie | 3def83e3 |
| rep-d81 | dem_sample | 65536 | packed | memory | xtim | 117 MiB / 118 MiB | 116 MiB / 117 MiB | 1.01 | tie | 3def83e3 |
| rep-d81 | dem_first | 65536 | packed | memory | xtim | 117 MiB / 117 MiB | 117 MiB / 116 MiB | 1.00 | tie | 3def83e3 |
| rep-d81 | dem_sample | 1048576 | packed | memory | xtim | 889 MiB / 889 MiB | 886 MiB / 886 MiB | 1.00 | tie | 3def83e3 |
| rot-d5-r1000 | decode | 65536 |  | memory | pymatching | 5,150 MiB / 5,150 MiB | 5,172 MiB / 5,171 MiB | 1.00 | tie | 3def83e3 |
| rot-d11 | decode | 1048576 |  | memory | pymatching | 4,644 MiB / 4,643 MiB | 4,668 MiB / 4,668 MiB | 0.99 | tie | 3def83e3 |
| rot-d11-biased | decode | 1048576 |  | memory | pymatching | 3,397 MiB / 3,397 MiB | 3,416 MiB / 3,415 MiB | 0.99 | tie | 3def83e3 |
| rot-d21 | dem_sample | 1048576 | packed | memory | xtim | 1,253 MiB / 1,253 MiB | 1,262 MiB / 1,262 MiB | 0.99 | tie | 3def83e3 |
| rot-d21 | decode | 65536 |  | memory | pymatching | 2,283 MiB / 2,283 MiB | 2,313 MiB / 2,313 MiB | 0.99 | tie | 3def83e3 |
| rot-d21 | measure_sample | 65536 | packed | memory | stim | 210 MiB / 209 MiB | 215 MiB / 215 MiB | 0.97 | tie | 3def83e3 |

## W15: rows without a time for one tool (9)

| circuit | step | batch | output | mode | against | sdim | other | factor | verdict | sdim commit |
|---|---|---:|---|---|---|---:|---:|---:|---|---|
| rep-d81 | dem_sample | 1048576 | default | first | xtim | - / - | 715.1 ns / 713.1 ns | - | failed (too large: 6.9 GB, over 2.0 GB, packed output runs here) | 3def83e3 |
| rep-d81 | frame_sample | 1048576 | default | first | xtim | - / - | 979.0 ns / 978.7 ns | - | failed (too large: 6.9 GB, over 2.0 GB, packed output runs here) | 3def83e3 |
| rot-d21 | dem_sample | 1048576 | default | first | xtim | - / - | 1,901.7 ns / 1,887.0 ns | - | failed (too large: 9.7 GB, over 2.0 GB, packed output runs here) | 3def83e3 |
| rot-d21 | frame_sample | 1048576 | default | first | xtim | - / - | 3,326.8 ns / 3,312.3 ns | - | failed (too large: 9.7 GB, over 2.0 GB, packed output runs here) | 3def83e3 |
| rot-d3-r5000 | dem_sample | 65536 | default | first | stim | - / - | 185,676.6 ns / 181,977.4 ns | - | failed (too large: 2.6 GB, over 2.0 GB, packed output runs here) | 3def83e3 |
| rot-d3-r5000 | dem_sample | 65536 | default | first | xtim | - / - | 8,362.3 ns / 7,375.1 ns | - | failed (too large: 2.6 GB, over 2.0 GB, packed output runs here) | 3def83e3 |
| rot-d3-r5000 | frame_sample | 65536 | default | first | stim | - / - | 188,197.2 ns / 192,722.6 ns | - | failed (too large: 2.6 GB, over 2.0 GB, packed output runs here) | 3def83e3 |
| rot-d3-r5000 | frame_sample | 65536 | default | first | xtim | - / - | 20,018.4 ns / 19,173.8 ns | - | failed (too large: 2.6 GB, over 2.0 GB, packed output runs here) | 3def83e3 |
| rot-d3-r5000 | measure_sample | 65536 | default | first | stim | - / - | 181,936.9 ns / 173,214.6 ns | - | failed (too large: 2.6 GB, over 2.0 GB, packed output runs here) | 3def83e3 |

## No group: no group (8)

| circuit | step | batch | output | mode | against | sdim | other | factor | verdict | sdim commit |
|---|---|---:|---|---|---|---:|---:|---:|---|---|
| rep-d9 | dem_first | 1024 | packed | first | xtim | 845.9 ns / 836.4 ns | 302.3 ns / 307.5 ns | 2.76 | loss | 3def83e3 |
| rep-d9 | dem_first | 1 | packed | first | xtim | 832,977.9 ns / 836,865.0 ns | 302,183.0 ns / 302,955.0 ns | 2.76 | loss | 3def83e3 |
| rot-d3 | dem_first | 1024 | packed | first | xtim | 875.9 ns / 928.7 ns | 346.5 ns / 376.6 ns | 2.50 | loss | 3def83e3 |
| rot-d3 | dem_first | 1 | packed | first | xtim | 871,732.8 ns / 879,206.9 ns | 354,524.0 ns / 362,780.2 ns | 2.44 | loss | 3def83e3 |
| rot-d3 | dem_first | 65536 | packed | first | xtim | 22.4 ns / 23.6 ns | 15.0 ns / 15.4 ns | 1.51 | loss | 3def83e3 |
| rep-d9 | dem_first | 65536 | packed | first | xtim | 27.4 ns / 25.2 ns | 20.3 ns / 20.4 ns | 1.29 | loss | 3def83e3 |
| rot-d5 | dem_first | 1024 | packed | first | xtim | 908.9 ns / 881.0 ns | 782.6 ns / 795.7 ns | 1.13 | loss | 3def83e3 |
| rot-d5 | dem_first | 1 | packed | first | xtim | 864,729.1 ns / 854,880.1 ns | 798,411.0 ns / 796,156.9 ns | 1.08 | loss | 3def83e3 |
