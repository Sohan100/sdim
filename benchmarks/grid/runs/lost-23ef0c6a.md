# Every test sdim does not win

586 of 1415 rows are not won. Factors are sdim over the other, so above 1 sdim is slower or larger.

| group | what it is | loss | tie | no time |
|---|---|---:|---:|---:|
| W1 | first detector samples of a new circuit | 92 | 2 | 0 |
| W2 | measurement samples | 67 | 3 | 0 |
| W3 | DEM sampler set-up and first shot | 1 | 1 | 0 |
| W4 | building a circuit | 12 | 4 | 0 |
| W5 | detector samples from a DEM sampler, and from a frame sampler that exists | 137 | 14 | 0 |
| W6 | decoder set-up, decoding, and the small decoding script | 5 | 3 | 0 |
| W7 | reading text with REPEAT, and the error model from it | 8 | 0 | 0 |
| W8 | one noiseless shot on the tableau | 24 | 1 | 0 |
| W12 | peak memory that the call adds | 46 | 3 | 0 |
| W13 | peak memory that is only loaded | 140 | 8 | 0 |
| W15 | rows without a time for one tool | 0 | 0 | 14 |
| none | no group | 0 | 1 | 0 |

## W1: first detector samples of a new circuit (94)

| circuit | step | batch | output | mode | against | sdim | other | factor | verdict | sdim commit |
|---|---|---:|---|---|---|---:|---:|---:|---|---|
| rot-d21 | frame_sample | 1 | packed | first | stim | 31,230,924.0 ns / 27,711,419.0 ns | 1,256,608.0 ns / 1,135,063.0 ns | 24.63 | loss | 0a29098e |
| rot-d21 | frame_sample | 1 | default | first | stim | 27,703,488.0 ns / 27,294,328.0 ns | 1,139,891.0 ns / 1,135,063.0 ns | 24.18 | loss | 0a29098e |
| fresh-rot-d5 | frame_setup |  |  | warm | stim | 0.467 ms / 0.443 ms | 0.0245 ms / 0.0258 ms | 18.11 | loss | 0a29098e |
| rot-d3 | frame_setup |  |  | warm | stim | 0.218 ms / 0.246 ms | 0.0132 ms / 0.0144 ms | 16.84 | loss | 0a29098e |
| rep-d81 | frame_sample | 1 | packed | first | stim | 12,920,015.0 ns / 14,021,751.0 ns | 765,203.0 ns / 852,642.0 ns | 16.66 | loss | 0a29098e |
| rot-d5 | frame_setup |  |  | warm | stim | 0.374 ms / 0.369 ms | 0.0214 ms / 0.0246 ms | 16.22 | loss | 0a29098e |
| rep-d81 | frame_sample | 1 | default | first | stim | 12,923,783.0 ns / 13,242,788.0 ns | 765,203.0 ns / 852,642.0 ns | 16.21 | loss | 0a29098e |
| rep-d9 | frame_setup |  |  | warm | stim | 0.286 ms / 0.286 ms | 0.0176 ms / 0.0177 ms | 16.20 | loss | 0a29098e |
| fresh-rot-d11 | frame_setup |  |  | warm | stim | 2.96 ms / 3.04 ms | 0.207 ms / 0.195 ms | 14.93 | loss | 0a29098e |
| rot-d21 | frame_setup |  |  | warm | stim | 16.2 ms / 17.5 ms | 1.21 ms / 1.17 ms | 14.14 | loss | 0a29098e |
| rot-d5-r1000 | frame_setup |  |  | warm | stim | 49.1 ms / 50.8 ms | 3.55 ms / 3.54 ms | 14.09 | loss | 0a29098e |
| rot-d21 | frame_setup |  |  | first | stim | 24.9 ms / 24.7 ms | 1.76 ms / 1.81 ms | 13.92 | loss | 0a29098e |
| rot-d11 | frame_sample | 1 | default | first | stim | 6,227,201.0 ns / 5,337,741.0 ns | 460,859.0 ns / 443,686.0 ns | 12.77 | loss | 0a29098e |
| rot-d11 | frame_setup |  |  | warm | stim | 2.29 ms / 2.33 ms | 0.195 ms / 0.19 ms | 12.02 | loss | 0a29098e |
| rot-d11-p0.01 | frame_sample | 1 | packed | first | stim | 5,874,510.0 ns / 5,686,182.0 ns | 485,778.0 ns / 480,070.0 ns | 11.97 | loss | 0a29098e |
| rot-d11-p0.01 | frame_setup |  |  | warm | stim | 2.29 ms / 2.43 ms | 0.198 ms / 0.199 ms | 11.86 | loss | 0a29098e |
| rot-d11-p0.01 | frame_sample | 1 | default | first | stim | 5,418,875.0 ns / 5,698,725.0 ns | 466,292.0 ns / 480,070.0 ns | 11.75 | loss | 0a29098e |
| rot-d11 | frame_sample | 1 | packed | first | stim | 5,647,411.0 ns / 5,094,556.0 ns | 477,996.0 ns / 508,109.0 ns | 10.92 | loss | 0a29098e |
| rot-d3-r5000 | frame_setup |  |  | warm | stim | 92.4 ms / 94.4 ms | 8.86 ms / 8.95 ms | 10.50 | loss | 0a29098e |
| rot-d5 | frame_sample | 1 | default | first | xtim | 2,280,805.0 ns / 2,043,697.0 ns | 212,610.0 ns / 210,576.0 ns | 10.22 | loss | 0a29098e |
| rot-d5 | frame_sample | 1 | packed | first | xtim | 2,098,201.0 ns / 2,105,311.0 ns | 212,610.0 ns / 210,576.0 ns | 9.93 | loss | 0a29098e |
| rep-d81 | frame_setup |  |  | warm | stim | 7.12 ms / 7.71 ms | 0.727 ms / 0.766 ms | 9.93 | loss | 0a29098e |
| rot-d3 | frame_sample | 1 | packed | first | xtim | 1,793,896.0 ns / 1,594,073.0 ns | 175,025.0 ns / 184,979.0 ns | 9.43 | loss | 0a29098e |
| rep-d9 | frame_sample | 1 | default | first | xtim | 1,715,334.0 ns / 1,829,648.0 ns | 202,431.0 ns / 177,260.0 ns | 9.40 | loss | 0a29098e |
| rep-d81 | frame_setup |  |  | first | stim | 14.4 ms / 13.5 ms | 1.51 ms / 1.46 ms | 9.40 | loss | 0a29098e |
| rep-d9 | frame_sample | 1 | packed | first | xtim | 1,771,204.0 ns / 1,695,097.0 ns | 202,431.0 ns / 177,260.0 ns | 9.16 | loss | 0a29098e |
| rot-d11 | frame_setup |  |  | first | stim | 5.43 ms / 5.62 ms | 0.63 ms / 0.631 ms | 8.77 | loss | 0a29098e |
| rot-d11-p0.01 | frame_setup |  |  | first | stim | 5.83 ms / 5.37 ms | 0.647 ms / 0.648 ms | 8.65 | loss | 0a29098e |
| rot-d3 | frame_sample | 1 | default | first | xtim | 1,550,733.0 ns / 1,495,317.0 ns | 175,025.0 ns / 184,979.0 ns | 8.47 | loss | 0a29098e |
| rot-d11 | frame_sample | 1024 | packed | first | xtim | 12,010.1 ns / 11,620.1 ns | 1,368.4 ns / 1,478.2 ns | 8.32 | loss | 0a29098e |
| rot-d11 | frame_sample | 1024 | default | first | xtim | 11,867.2 ns / 10,895.3 ns | 1,368.4 ns / 1,478.2 ns | 8.02 | loss | 0a29098e |
| rot-d5 | frame_sample | 1024 | default | first | xtim | 2,936.4 ns / 2,820.9 ns | 385.6 ns / 335.5 ns | 8.01 | loss | 0a29098e |
| rot-d5 | frame_sample | 1024 | packed | first | xtim | 2,742.6 ns / 2,694.8 ns | 385.6 ns / 335.5 ns | 7.57 | loss | 0a29098e |
| rot-d3 | frame_sample | 1024 | packed | first | xtim | 2,003.2 ns / 1,891.8 ns | 294.8 ns / 253.4 ns | 7.13 | loss | 0a29098e |
| rot-d3 | frame_sample | 1024 | default | first | xtim | 1,963.1 ns / 1,892.3 ns | 294.8 ns / 253.4 ns | 7.06 | loss | 0a29098e |
| rep-d81 | frame_sample | 1024 | default | first | xtim | 29,972.7 ns / 29,299.8 ns | 4,021.3 ns / 4,613.8 ns | 6.90 | loss | 0a29098e |
| rot-d11-biased | frame_sample | 1024 | default | first | xtim | 14,095.5 ns / 14,312.8 ns | 2,130.9 ns / 2,006.1 ns | 6.87 | loss | 0a29098e |
| rot-d11-biased | frame_sample | 1024 | packed | first | xtim | 14,370.8 ns / 13,752.4 ns | 2,130.9 ns / 2,006.1 ns | 6.80 | loss | 0a29098e |
| rep-d9 | frame_sample | 1024 | default | first | xtim | 2,101.1 ns / 2,118.9 ns | 306.3 ns / 314.5 ns | 6.80 | loss | 0a29098e |
| rep-d9 | frame_sample | 1024 | packed | first | xtim | 2,052.7 ns / 2,001.8 ns | 306.3 ns / 314.5 ns | 6.53 | loss | 0a29098e |
| rep-d81 | frame_sample | 1024 | packed | first | xtim | 27,258.3 ns / 27,875.0 ns | 4,021.3 ns / 4,613.8 ns | 6.41 | loss | 0a29098e |
| rot-d5 | frame_sample | 1 | default | first | stim | 2,280,805.0 ns / 2,043,697.0 ns | 358,618.0 ns / 352,042.0 ns | 6.08 | loss | 0a29098e |
| rot-d11 | frame_sample | 1 | default | first | xtim | 6,227,201.0 ns / 5,337,741.0 ns | 940,253.0 ns / 1,009,058.0 ns | 5.96 | loss | 0a29098e |
| rot-d21 | frame_sample | 1024 | packed | first | xtim | 71,457.5 ns / 74,053.0 ns | 12,226.7 ns / 12,593.0 ns | 5.86 | loss | 0a29098e |
| rot-d21 | frame_sample | 1024 | default | first | xtim | 72,268.0 ns / 71,896.2 ns | 12,226.7 ns / 12,593.0 ns | 5.81 | loss | 0a29098e |
| rot-d5 | frame_sample | 1 | packed | first | stim | 2,098,201.0 ns / 2,105,311.0 ns | 358,618.0 ns / 382,816.0 ns | 5.68 | loss | 0a29098e |
| rot-d11 | frame_sample | 1 | packed | first | xtim | 5,647,411.0 ns / 5,094,556.0 ns | 940,253.0 ns / 1,009,058.0 ns | 5.53 | loss | 0a29098e |
| rep-d81 | frame_sample | 1 | packed | first | xtim | 12,920,015.0 ns / 14,021,751.0 ns | 2,546,241.0 ns / 2,721,716.0 ns | 5.11 | loss | 0a29098e |
| rep-d81 | frame_sample | 1 | default | first | xtim | 12,923,783.0 ns / 13,242,788.0 ns | 2,546,241.0 ns / 2,721,716.0 ns | 4.97 | loss | 0a29098e |
| rot-d5 | frame_setup |  |  | first | stim | 2.09 ms / 1.9 ms | 0.391 ms / 0.421 ms | 4.94 | loss | 0a29098e |
| rep-d9 | frame_sample | 1 | default | first | stim | 1,715,334.0 ns / 1,829,648.0 ns | 354,739.0 ns / 365,610.0 ns | 4.92 | loss | 0a29098e |
| rep-d9 | frame_sample | 1 | packed | first | stim | 1,771,204.0 ns / 1,695,097.0 ns | 354,739.0 ns / 365,610.0 ns | 4.81 | loss | 0a29098e |
| rot-d3 | frame_sample | 1024 | default | first | stim | 1,963.1 ns / 1,892.3 ns | 455.8 ns / 444.4 ns | 4.28 | loss | 0a29098e |
| rot-d3 | frame_sample | 1 | packed | first | stim | 1,793,896.0 ns / 1,594,073.0 ns | 413,128.0 ns / 380,114.0 ns | 4.27 | loss | 0a29098e |
| rot-d3 | frame_sample | 1024 | packed | first | stim | 2,003.2 ns / 1,891.8 ns | 477.4 ns / 444.4 ns | 4.23 | loss | 0a29098e |
| rot-d21 | frame_sample | 1 | packed | first | xtim | 31,230,924.0 ns / 27,711,419.0 ns | 7,024,397.0 ns / 7,265,696.0 ns | 4.13 | loss | 0a29098e |
| rep-d9 | frame_setup |  |  | first | stim | 1.64 ms / 1.72 ms | 0.419 ms / 0.417 ms | 4.01 | loss | 0a29098e |
| rot-d5 | frame_sample | 1024 | default | first | stim | 2,936.4 ns / 2,820.9 ns | 735.5 ns / 716.2 ns | 3.97 | loss | 0a29098e |
| rot-d21 | frame_sample | 1 | default | first | xtim | 27,703,488.0 ns / 27,294,328.0 ns | 7,024,397.0 ns / 7,265,696.0 ns | 3.85 | loss | 0a29098e |
| rot-d3 | frame_sample | 1 | default | first | stim | 1,550,733.0 ns / 1,495,317.0 ns | 413,128.0 ns / 380,114.0 ns | 3.84 | loss | 0a29098e |
| rot-d3 | frame_setup |  |  | first | stim | 1.45 ms / 1.58 ms | 0.386 ms / 0.406 ms | 3.83 | loss | 0a29098e |
| rot-d5 | frame_sample | 1024 | packed | first | stim | 2,742.6 ns / 2,694.8 ns | 735.5 ns / 716.2 ns | 3.75 | loss | 0a29098e |
| rot-d11-biased | frame_sample | 1 | packed | first | xtim | 6,199,832.0 ns / 6,517,516.0 ns | 1,707,607.0 ns / 1,854,288.0 ns | 3.57 | loss | 0a29098e |
| rep-d9 | frame_sample | 1024 | default | first | stim | 2,101.1 ns / 2,118.9 ns | 595.9 ns / 587.1 ns | 3.57 | loss | 0a29098e |
| rot-d11-biased | frame_sample | 1 | default | first | xtim | 6,287,357.0 ns / 6,365,000.0 ns | 1,707,607.0 ns / 1,854,288.0 ns | 3.56 | loss | 0a29098e |
| rep-d9 | frame_sample | 1024 | packed | first | stim | 2,052.7 ns / 2,001.8 ns | 595.9 ns / 587.1 ns | 3.43 | loss | 0a29098e |
| rot-d11-biased | frame_sample | 1 | packed | first | stim | 6,199,832.0 ns / 6,517,516.0 ns | 2,274,525.0 ns / 2,215,242.0 ns | 2.83 | loss | 0a29098e |
| rot-d11 | frame_sample | 1024 | packed | first | stim | 12,010.1 ns / 11,620.1 ns | 4,249.7 ns / 4,114.0 ns | 2.83 | loss | 0a29098e |
| rot-d11-biased | frame_sample | 1 | default | first | stim | 6,287,357.0 ns / 6,365,000.0 ns | 2,274,525.0 ns / 2,215,242.0 ns | 2.82 | loss | 0a29098e |
| rot-d11 | frame_sample | 1024 | default | first | stim | 11,867.2 ns / 10,895.3 ns | 4,249.7 ns / 4,114.0 ns | 2.72 | loss | 0a29098e |
| rot-d11-biased | frame_setup |  |  | first | stim | 6.65 ms / 6.14 ms | 2.43 ms / 2.3 ms | 2.70 | loss | 0a29098e |
| rot-d21 | frame_sample | 1024 | packed | first | stim | 71,457.5 ns / 74,053.0 ns | 26,594.8 ns / 27,983.8 ns | 2.67 | loss | 0a29098e |
| rot-d21 | frame_sample | 1024 | default | first | stim | 72,268.0 ns / 71,896.2 ns | 26,594.8 ns / 27,983.8 ns | 2.64 | loss | 0a29098e |
| rot-d11-biased | frame_sample | 1024 | default | first | stim | 14,095.5 ns / 14,312.8 ns | 6,455.6 ns / 6,332.5 ns | 2.22 | loss | 0a29098e |
| rot-d11-biased | frame_sample | 1024 | packed | first | stim | 14,370.8 ns / 13,752.4 ns | 6,455.6 ns / 6,332.5 ns | 2.20 | loss | 0a29098e |
| rot-d11-p0.01 | frame_sample | 1024 | default | first | stim | 14,299.6 ns / 13,937.7 ns | 7,163.7 ns / 7,299.3 ns | 1.95 | loss | 0a29098e |
| rot-d5 | frame_sample | 65536 | default | first | xtim | 103.2 ns / 98.7 ns | 51.7 ns / 52.5 ns | 1.94 | loss | 0a29098e |
| rot-d3 | frame_sample | 65536 | default | first | xtim | 47.6 ns / 45.5 ns | 24.2 ns / 23.9 ns | 1.93 | loss | 0a29098e |
| rot-d11-p0.01 | frame_sample | 1024 | packed | first | stim | 13,790.7 ns / 13,378.9 ns | 7,163.7 ns / 7,299.3 ns | 1.88 | loss | 0a29098e |
| rep-d9 | frame_sample | 65536 | default | first | xtim | 64.6 ns / 61.5 ns | 35.0 ns / 33.8 ns | 1.83 | loss | 0a29098e |
| rep-d81 | frame_sample | 65536 | default | first | xtim | 2,340.5 ns / 2,362.5 ns | 1,293.7 ns / 1,506.1 ns | 1.69 | loss | 0a29098e |
| rot-d3 | frame_sample | 65536 | packed | first | xtim | 39.5 ns / 40.1 ns | 24.2 ns / 23.9 ns | 1.65 | loss | 0a29098e |
| rot-d11-p0.01 | frame_sample | 1024 | default | first | xtim | 14,299.6 ns / 13,937.7 ns | 8,514.7 ns / 9,107.8 ns | 1.60 | loss | 0a29098e |
| rep-d81 | frame_sample | 1024 | default | first | stim | 29,972.7 ns / 29,299.8 ns | 18,495.7 ns / 18,908.1 ns | 1.59 | loss | 0a29098e |
| rot-d11-p0.01 | frame_sample | 1024 | packed | first | xtim | 13,790.7 ns / 13,378.9 ns | 8,514.7 ns / 9,107.8 ns | 1.54 | loss | 0a29098e |
| rot-d11-biased | frame_sample | 65536 | default | first | xtim | 827.2 ns / 821.6 ns | 540.9 ns / 536.6 ns | 1.53 | loss | 0a29098e |
| rot-d11 | frame_sample | 65536 | default | first | xtim | 737.0 ns / 722.6 ns | 474.7 ns / 479.6 ns | 1.53 | loss | 0a29098e |
| rot-d5 | frame_sample | 65536 | packed | first | xtim | 80.8 ns / 76.3 ns | 51.7 ns / 52.5 ns | 1.51 | loss | 0a29098e |
| rep-d81 | frame_sample | 1024 | packed | first | stim | 27,258.3 ns / 27,875.0 ns | 18,495.7 ns / 18,908.1 ns | 1.47 | loss | 0a29098e |
| rot-d11-biased | frame_setup |  |  | warm | stim | 2.91 ms / 2.72 ms | 1.96 ms / 1.98 ms | 1.43 | loss | 0a29098e |
| rep-d9 | frame_sample | 65536 | packed | first | xtim | 43.8 ns / 46.2 ns | 35.0 ns / 33.8 ns | 1.31 | loss | 0a29098e |
| rot-d11-biased | frame_sample | 65536 | packed | first | xtim | 606.2 ns / 587.2 ns | 540.9 ns / 536.6 ns | 1.11 | loss | 0a29098e |
| rot-d11 | frame_sample | 65536 | packed | first | xtim | 499.0 ns / 491.7 ns | 474.7 ns / 479.6 ns | 1.04 | tie | 0a29098e |
| rep-d81 | frame_sample | 65536 | packed | first | xtim | 1,290.2 ns / 1,323.4 ns | 1,293.7 ns / 1,506.1 ns | 0.94 | tie | 0a29098e |

## W2: measurement samples (70)

| circuit | step | batch | output | mode | against | sdim | other | factor | verdict | sdim commit |
|---|---|---:|---|---|---|---:|---:|---:|---|---|
| rot-d21 | measure_sample | 1 | default | first | stim | 24,261,339.0 ns / 25,573,189.0 ns | 1,207,465.0 ns / 1,207,871.0 ns | 20.63 | loss | 0a29098e |
| rot-d21 | measure_sample | 1 | packed | first | stim | 24,445,651.0 ns / 25,339,624.0 ns | 1,419,058.0 ns / 1,364,004.0 ns | 17.90 | loss | 0a29098e |
| rep-d81 | measure_sample | 1 | default | first | stim | 11,649,126.0 ns / 11,427,692.0 ns | 903,098.0 ns / 963,805.0 ns | 12.38 | loss | 0a29098e |
| rep-d81 | measure_sample | 1 | packed | first | stim | 11,734,206.0 ns / 11,940,708.0 ns | 973,370.0 ns / 1,001,740.0 ns | 11.99 | loss | 0a29098e |
| rot-d3 | measure_sample | 1 | packed | warm | stim | 71,569.8 ns / 72,582.2 ns | 6,669.5 ns / 6,685.3 ns | 10.79 | loss | 0a29098e |
| rot-d3 | measure_sample | 1 | default | warm | stim | 70,080.1 ns / 70,761.7 ns | 6,669.5 ns / 6,685.3 ns | 10.55 | loss | 0a29098e |
| rot-d11-p0.01 | measure_sample | 1 | packed | first | stim | 5,075,528.0 ns / 5,007,356.0 ns | 546,907.0 ns / 486,693.0 ns | 9.78 | loss | 0a29098e |
| rot-d11-p0.01 | measure_sample | 1 | default | first | stim | 4,727,008.0 ns / 4,900,109.0 ns | 546,907.0 ns / 486,693.0 ns | 9.36 | loss | 0a29098e |
| rot-d11 | measure_sample | 1 | packed | first | stim | 4,758,446.0 ns / 4,848,617.0 ns | 517,374.0 ns / 548,966.0 ns | 9.01 | loss | 0a29098e |
| rot-d11 | measure_sample | 1 | default | first | stim | 4,826,796.0 ns / 4,550,704.0 ns | 517,374.0 ns / 542,976.0 ns | 8.86 | loss | 0a29098e |
| fresh-rot-d5 | measure_sample | 1 | packed | warm | stim | 106,647.5 ns / 104,680.2 ns | 16,107.2 ns / 16,404.9 ns | 6.50 | loss | 0a29098e |
| fresh-rot-d5 | measure_sample | 1 | default | warm | stim | 104,088.2 ns / 103,626.1 ns | 16,107.2 ns / 16,263.7 ns | 6.42 | loss | 0a29098e |
| rot-d3 | measure_sample | 64 | default | warm | stim | 1,096.2 ns / 1,171.9 ns | 182.2 ns / 206.9 ns | 5.84 | loss | 0a29098e |
| rot-d3 | measure_sample | 64 | packed | warm | stim | 1,221.0 ns / 1,177.2 ns | 211.8 ns / 209.4 ns | 5.69 | loss | 0a29098e |
| rot-d5 | measure_sample | 1 | default | warm | stim | 89,094.3 ns / 88,288.4 ns | 15,695.5 ns / 15,723.3 ns | 5.65 | loss | 0a29098e |
| rep-d9 | measure_sample | 1 | packed | warm | stim | 58,933.0 ns / 60,749.0 ns | 10,487.9 ns / 10,727.1 ns | 5.64 | loss | 0a29098e |
| rep-d9 | measure_sample | 1 | default | warm | stim | 58,288.1 ns / 58,481.7 ns | 10,487.9 ns / 10,457.4 ns | 5.58 | loss | 0a29098e |
| rot-d5 | measure_sample | 1 | packed | warm | stim | 89,476.1 ns / 88,862.7 ns | 16,168.3 ns / 15,957.0 ns | 5.55 | loss | 0a29098e |
| rot-d3 | measure_sample | 1024 | default | first | stim | 2,072.4 ns / 2,199.1 ns | 464.0 ns / 457.6 ns | 4.64 | loss | 0a29098e |
| rot-d3 | measure_sample | 1024 | packed | first | stim | 2,282.5 ns / 2,184.6 ns | 505.1 ns / 502.0 ns | 4.44 | loss | 0a29098e |
| rot-d5 | measure_sample | 1 | default | first | stim | 1,385,232.0 ns / 1,584,443.0 ns | 347,496.0 ns / 380,713.0 ns | 4.07 | loss | 0a29098e |
| rot-d5 | measure_sample | 1 | packed | first | stim | 1,441,302.0 ns / 1,548,388.0 ns | 384,009.0 ns / 380,713.0 ns | 3.91 | loss | 0a29098e |
| rot-d5 | measure_sample | 1024 | default | first | stim | 2,612.2 ns / 2,908.3 ns | 803.8 ns / 859.1 ns | 3.32 | loss | 0a29098e |
| rep-d9 | measure_sample | 1 | packed | first | stim | 1,172,379.0 ns / 1,155,042.0 ns | 368,316.0 ns / 344,209.0 ns | 3.27 | loss | 0a29098e |
| rot-d5 | measure_sample | 1024 | packed | first | stim | 2,664.3 ns / 2,708.2 ns | 803.8 ns / 859.1 ns | 3.23 | loss | 0a29098e |
| rep-d9 | measure_sample | 1 | default | first | stim | 1,106,891.0 ns / 1,157,744.0 ns | 368,316.0 ns / 344,209.0 ns | 3.18 | loss | 0a29098e |
| fresh-rot-d5 | measure_sample | 64 | default | warm | stim | 1,866.8 ns / 1,856.0 ns | 624.6 ns / 630.1 ns | 2.97 | loss | 0a29098e |
| rot-d3 | measure_sample | 1 | default | first | stim | 1,107,264.0 ns / 1,048,161.0 ns | 384,075.0 ns / 358,414.0 ns | 2.90 | loss | 0a29098e |
| rot-d3 | measure_sample | 1 | packed | first | stim | 1,063,178.0 ns / 1,074,578.0 ns | 384,075.0 ns / 373,610.0 ns | 2.82 | loss | 0a29098e |
| fresh-rot-d5 | measure_sample | 64 | packed | warm | stim | 1,808.9 ns / 1,892.4 ns | 666.9 ns / 666.3 ns | 2.78 | loss | 0a29098e |
| rep-d9 | measure_sample | 64 | default | warm | stim | 987.3 ns / 963.1 ns | 373.3 ns / 347.2 ns | 2.71 | loss | 0a29098e |
| rot-d5 | measure_sample | 64 | default | warm | stim | 1,611.5 ns / 1,577.9 ns | 622.6 ns / 588.8 ns | 2.63 | loss | 0a29098e |
| rot-d11-biased | measure_sample | 1 | default | first | stim | 5,629,930.0 ns / 5,589,439.0 ns | 2,199,579.0 ns / 2,118,263.0 ns | 2.60 | loss | 0a29098e |
| rot-d11-biased | measure_sample | 1 | packed | first | stim | 5,444,847.0 ns / 5,607,612.0 ns | 2,199,579.0 ns / 2,118,263.0 ns | 2.56 | loss | 0a29098e |
| rep-d9 | measure_sample | 1024 | default | first | stim | 1,441.9 ns / 1,450.4 ns | 635.2 ns / 641.5 ns | 2.27 | loss | 0a29098e |
| rot-d5 | measure_sample | 64 | packed | warm | stim | 1,550.1 ns / 1,552.6 ns | 691.5 ns / 678.4 ns | 2.27 | loss | 0a29098e |
| fresh-rot-d11 | measure_sample | 1 | packed | warm | stim | 288,045.4 ns / 289,556.3 ns | 127,194.5 ns / 127,925.1 ns | 2.26 | loss | 0a29098e |
| rep-d9 | measure_sample | 64 | packed | warm | stim | 981.3 ns / 931.2 ns | 436.0 ns / 409.5 ns | 2.26 | loss | 0a29098e |
| fresh-rot-d11 | measure_sample | 1 | default | warm | stim | 285,803.7 ns / 282,609.9 ns | 127,194.5 ns / 127,925.1 ns | 2.23 | loss | 0a29098e |
| rep-d9 | measure_sample | 1024 | packed | first | stim | 1,361.8 ns / 1,335.2 ns | 635.2 ns / 641.5 ns | 2.11 | loss | 0a29098e |
| rot-d21 | measure_sample | 1024 | default | first | stim | 54,252.5 ns / 53,732.7 ns | 27,425.9 ns / 27,440.2 ns | 1.97 | loss | 0a29098e |
| rot-d11 | measure_sample | 1 | packed | warm | stim | 252,454.4 ns / 248,265.9 ns | 127,520.5 ns / 128,839.7 ns | 1.95 | loss | 0a29098e |
| rot-d11 | measure_sample | 1 | default | warm | stim | 246,618.6 ns / 246,914.8 ns | 127,520.5 ns / 128,839.7 ns | 1.93 | loss | 0a29098e |
| rot-d11-p0.01 | measure_sample | 1 | default | warm | stim | 259,415.4 ns / 253,739.2 ns | 132,181.1 ns / 137,381.6 ns | 1.90 | loss | 0a29098e |
| rot-d11 | measure_sample | 1024 | default | first | stim | 8,105.3 ns / 8,448.1 ns | 4,449.3 ns / 4,320.5 ns | 1.89 | loss | 0a29098e |
| rot-d11-p0.01 | measure_sample | 1 | packed | warm | stim | 261,272.1 ns / 255,417.9 ns | 132,181.1 ns / 160,308.2 ns | 1.78 | loss | 0a29098e |
| rot-d11 | measure_sample | 1024 | packed | first | stim | 7,587.1 ns / 7,540.9 ns | 4,449.3 ns / 4,320.5 ns | 1.73 | loss | 0a29098e |
| rot-d11-p0.01 | measure_sample | 1024 | default | first | stim | 11,778.4 ns / 12,168.5 ns | 7,656.4 ns / 7,791.5 ns | 1.55 | loss | 0a29098e |
| rot-d11-p0.01 | measure_sample | 64 | default | warm | stim | 12,844.6 ns / 11,867.0 ns | 7,822.9 ns / 8,160.2 ns | 1.55 | loss | 0a29098e |
| rot-d21 | measure_sample | 1024 | packed | first | stim | 40,802.1 ns / 40,867.2 ns | 27,425.9 ns / 27,440.2 ns | 1.49 | loss | 0a29098e |
| rot-d11-biased | measure_sample | 1024 | default | first | stim | 9,408.6 ns / 9,638.7 ns | 6,314.9 ns / 6,591.0 ns | 1.48 | loss | 0a29098e |
| rot-d21 | measure_sample | 1 | default | warm | stim | 1,133,812.5 ns / 1,127,789.2 ns | 774,190.8 ns / 770,014.9 ns | 1.46 | loss | 0a29098e |
| rot-d21 | measure_sample | 1 | packed | warm | stim | 1,129,999.1 ns / 1,140,506.2 ns | 774,190.8 ns / 779,095.1 ns | 1.46 | loss | 0a29098e |
| rot-d3 | measure_sample | 1024 | default | warm | stim | 129.8 ns / 126.7 ns | 87.6 ns / 90.2 ns | 1.44 | loss | 0a29098e |
| rot-d11-p0.01 | measure_sample | 1024 | packed | first | stim | 10,331.5 ns / 11,044.1 ns | 7,656.4 ns / 7,791.5 ns | 1.38 | loss | 0a29098e |
| rep-d81 | measure_sample | 1024 | default | first | stim | 23,476.4 ns / 24,601.7 ns | 17,610.4 ns / 17,416.2 ns | 1.37 | loss | 0a29098e |
| rot-d11-biased | measure_sample | 1024 | packed | first | stim | 8,943.4 ns / 8,408.4 ns | 6,314.9 ns / 6,591.0 ns | 1.35 | loss | 0a29098e |
| fresh-rot-d11 | measure_sample | 64 | default | warm | stim | 6,810.5 ns / 6,978.5 ns | 5,336.4 ns / 5,486.8 ns | 1.27 | loss | 0a29098e |
| rot-d11-p0.01 | measure_sample | 64 | packed | warm | stim | 11,426.5 ns / 11,786.8 ns | 8,369.5 ns / 10,111.6 ns | 1.27 | loss | 0a29098e |
| rot-d3 | measure_sample | 1024 | packed | warm | stim | 128.4 ns / 135.6 ns | 107.9 ns / 107.6 ns | 1.22 | loss | 0a29098e |
| fresh-rot-d11 | measure_sample | 64 | packed | warm | stim | 6,840.1 ns / 7,012.4 ns | 5,549.4 ns / 5,803.0 ns | 1.22 | loss | 0a29098e |
| rot-d5-r1000 | measure_sample | 1 | packed | warm | stim | 2,603,702.8 ns / 2,611,876.7 ns | 2,224,297.9 ns / 2,183,346.3 ns | 1.18 | loss | 0a29098e |
| rot-d5-r1000 | measure_sample | 1 | default | warm | stim | 2,570,785.5 ns / 2,632,661.0 ns | 2,224,297.9 ns / 2,183,346.3 ns | 1.18 | loss | 0a29098e |
| rep-d81 | measure_sample | 1 | packed | warm | stim | 511,146.4 ns / 509,055.4 ns | 433,878.1 ns / 450,485.7 ns | 1.15 | loss | 0a29098e |
| rep-d81 | measure_sample | 1 | default | warm | stim | 508,492.1 ns / 497,513.1 ns | 433,878.1 ns / 450,485.7 ns | 1.14 | loss | 0a29098e |
| rot-d21 | measure_sample | 1024 | default | warm | stim | 32,256.0 ns / 32,370.6 ns | 27,132.3 ns / 30,254.2 ns | 1.13 | loss | 0a29098e |
| rot-d5-r1000 | measure_sample | 64 | default | warm | stim | 93,235.5 ns / 106,291.2 ns | 92,412.6 ns / 89,493.7 ns | 1.10 | tie | 0a29098e |
| rot-d11 | measure_sample | 64 | default | warm | stim | 5,766.4 ns / 5,597.6 ns | 5,291.2 ns / 5,175.6 ns | 1.09 | loss | 0a29098e |
| rot-d11 | measure_sample | 64 | packed | warm | stim | 5,585.1 ns / 5,745.0 ns | 5,752.0 ns / 5,972.0 ns | 0.97 | tie | 0a29098e |
| rot-d5-r1000 | measure_sample | 64 | packed | warm | stim | 94,734.4 ns / 85,962.5 ns | 97,270.8 ns / 96,615.6 ns | 0.93 | tie | 0a29098e |

## W3: DEM sampler set-up and first shot (2)

| circuit | step | batch | output | mode | against | sdim | other | factor | verdict | sdim commit |
|---|---|---:|---|---|---|---:|---:|---:|---|---|
| rep-d9 | dem_setup |  |  | warm | stim | 0.0275 ms / 0.0291 ms | 0.0222 ms / 0.0224 ms | 1.27 | loss | 23ef0c6a |
| rot-d3 | dem_setup |  |  | warm | stim | 0.0258 ms / 0.0262 ms | 0.0266 ms / 0.0264 ms | 0.98 | tie | 1dba9b75 |

## W4: building a circuit (16)

| circuit | step | batch | output | mode | against | sdim | other | factor | verdict | sdim commit |
|---|---|---:|---|---|---|---:|---:|---:|---|---|
| rot-d3 | build |  |  | first | stim | 0.483 ms / 0.447 ms | 0.182 ms / 0.167 ms | 2.66 | loss | 23ef0c6a |
| rep-d9 | build |  |  | first | stim | 0.636 ms / 0.673 ms | 0.301 ms / 0.295 ms | 2.20 | loss | 23ef0c6a |
| fresh-rot-d5 | build |  |  | first | stim | 0.829 ms / 0.773 ms | 0.499 ms / 0.447 ms | 1.70 | loss | 23ef0c6a |
| rot-d5 | build |  |  | first | stim | 0.695 ms / 0.801 ms | 0.432 ms / 0.454 ms | 1.69 | loss | 23ef0c6a |
| rot-d3 | build |  |  | first | xtim | 0.483 ms / 0.447 ms | 0.316 ms / 0.296 ms | 1.52 | loss | 23ef0c6a |
| rep-d9 | build |  |  | first | xtim | 0.636 ms / 0.673 ms | 0.486 ms / 0.534 ms | 1.29 | loss | 23ef0c6a |
| rot-d3-r5000 | build |  |  | first | stim | 216 ms / 211 ms | 170 ms / 171 ms | 1.25 | loss | 23ef0c6a |
| rep-d81 | build |  |  | first | stim | 14.9 ms / 15.4 ms | 12 ms / 12.7 ms | 1.23 | loss | 23ef0c6a |
| rot-d11-biased | build |  |  | first | stim | 3.97 ms / 4.13 ms | 3.32 ms / 3.6 ms | 1.17 | loss | 23ef0c6a |
| rot-d11-p0.01 | build |  |  | first | stim | 3.78 ms / 3.86 ms | 3.45 ms / 3.17 ms | 1.16 | loss | 23ef0c6a |
| fresh-rot-d11 | build |  |  | first | stim | 3.83 ms / 3.92 ms | 3.32 ms / 3.46 ms | 1.14 | loss | 23ef0c6a |
| rot-d11 | build |  |  | first | stim | 3.67 ms / 3.99 ms | 3.34 ms / 3.36 ms | 1.14 | loss | 23ef0c6a |
| rot-d5 | build |  |  | first | xtim | 0.695 ms / 0.801 ms | 0.629 ms / 0.828 ms | 1.04 | tie | 23ef0c6a |
| rot-d5-r1000 | build |  |  | first | stim | 76.7 ms / 80.3 ms | 75.3 ms / 77.3 ms | 1.03 | tie | 23ef0c6a |
| rot-d21 | build |  |  | first | stim | 21.7 ms / 21.2 ms | 21.6 ms / 21.3 ms | 1.00 | tie | 23ef0c6a |
| fresh-rot-d5 | build |  |  | first | xtim | 0.829 ms / 0.773 ms | 0.814 ms / 0.887 ms | 0.95 | tie | 23ef0c6a |

## W5: detector samples from a DEM sampler, and from a frame sampler that exists (151)

| circuit | step | batch | output | mode | against | sdim | other | factor | verdict | sdim commit |
|---|---|---:|---|---|---|---:|---:|---:|---|---|
| rot-d3 | frame_sample | 1 | packed | warm | stim | 89,648.9 ns / 90,471.6 ns | 6,324.4 ns / 6,093.4 ns | 14.51 | loss | 0a29098e |
| rot-d3 | frame_sample | 1 | default | warm | stim | 88,402.8 ns / 91,358.4 ns | 6,324.4 ns / 6,092.8 ns | 14.49 | loss | 0a29098e |
| rot-d5 | frame_sample | 1 | default | warm | stim | 111,602.2 ns / 113,680.8 ns | 11,560.2 ns / 12,035.4 ns | 9.55 | loss | 0a29098e |
| rot-d5 | frame_sample | 1 | packed | warm | stim | 108,661.4 ns / 115,974.3 ns | 11,560.2 ns / 12,056.2 ns | 9.51 | loss | 0a29098e |
| fresh-rot-d5 | frame_sample | 1 | default | warm | stim | 122,293.6 ns / 113,515.4 ns | 12,433.9 ns / 12,569.2 ns | 9.43 | loss | 0a29098e |
| fresh-rot-d5 | frame_sample | 1 | packed | warm | stim | 116,359.5 ns / 110,248.1 ns | 12,540.8 ns / 12,569.2 ns | 9.02 | loss | 0a29098e |
| rot-d3 | frame_sample | 64 | default | warm | stim | 1,371.6 ns / 1,429.1 ns | 164.3 ns / 159.5 ns | 8.65 | loss | 0a29098e |
| rot-d3 | frame_sample | 64 | packed | warm | stim | 1,451.3 ns / 1,448.1 ns | 175.7 ns / 165.6 ns | 8.50 | loss | 0a29098e |
| rot-d3 | frame_sample | 1 | packed | warm | xtim | 89,648.9 ns / 90,471.6 ns | 11,962.4 ns / 12,022.9 ns | 7.51 | loss | 0a29098e |
| rot-d3 | frame_sample | 1 | default | warm | xtim | 88,402.8 ns / 91,358.4 ns | 11,962.4 ns / 12,022.9 ns | 7.49 | loss | 0a29098e |
| rep-d9 | frame_sample | 1 | packed | warm | stim | 66,053.4 ns / 67,533.5 ns | 8,962.7 ns / 9,054.3 ns | 7.41 | loss | 0a29098e |
| rep-d9 | frame_sample | 1 | default | warm | stim | 62,013.7 ns / 64,880.5 ns | 8,911.5 ns / 9,054.3 ns | 7.06 | loss | 0a29098e |
| rot-d3 | frame_sample | 64 | packed | warm | xtim | 1,451.3 ns / 1,448.1 ns | 214.5 ns / 207.9 ns | 6.87 | loss | 0a29098e |
| rot-d3 | frame_sample | 64 | default | warm | xtim | 1,371.6 ns / 1,429.1 ns | 214.5 ns / 207.9 ns | 6.63 | loss | 0a29098e |
| fresh-rot-d11 | frame_sample | 1 | default | warm | stim | 481,789.1 ns / 481,166.8 ns | 82,049.0 ns / 80,983.1 ns | 5.91 | loss | 0a29098e |
| rep-d81 | dem_sample | 1024 | packed | first | xtim | 4,442.6 ns / 4,277.6 ns | 835.1 ns / 825.7 ns | 5.25 | loss | 0a29098e |
| rot-d11 | frame_sample | 1 | default | warm | stim | 367,651.8 ns / 371,674.9 ns | 73,963.3 ns / 74,873.6 ns | 4.97 | loss | 0a29098e |
| rot-d21 | dem_sample | 1024 | packed | first | xtim | 12,133.5 ns / 11,607.2 ns | 2,725.9 ns / 2,422.9 ns | 4.62 | loss | 0a29098e |
| rot-d21 | frame_sample | 1 | default | warm | stim | 2,088,083.2 ns / 2,103,613.1 ns | 465,771.8 ns / 470,586.9 ns | 4.48 | loss | 0a29098e |
| rot-d3-r5000 | frame_sample | 1 | default | warm | stim | 16,861,523.4 ns / 16,360,262.3 ns | 3,887,517.6 ns / 3,879,482.2 ns | 4.28 | loss | 0a29098e |
| rot-d11 | dem_sample | 1024 | packed | first | xtim | 2,032.0 ns / 1,888.1 ns | 488.8 ns / 484.5 ns | 4.03 | loss | 0a29098e |
| rot-d5 | frame_sample | 64 | default | warm | stim | 1,812.7 ns / 1,828.6 ns | 481.9 ns / 480.5 ns | 3.78 | loss | 0a29098e |
| fresh-rot-d5 | frame_sample | 64 | default | warm | stim | 1,867.3 ns / 1,819.0 ns | 500.3 ns / 500.4 ns | 3.68 | loss | 0a29098e |
| fresh-rot-d11 | frame_sample | 1 | packed | warm | stim | 298,127.2 ns / 305,673.3 ns | 86,097.5 ns / 80,983.1 ns | 3.62 | loss | 0a29098e |
| fresh-rot-d5 | frame_sample | 64 | packed | warm | stim | 1,998.1 ns / 1,873.7 ns | 524.4 ns / 559.2 ns | 3.58 | loss | 0a29098e |
| rot-d3 | frame_sample | 1024 | default | warm | xtim | 103.9 ns / 107.7 ns | 30.8 ns / 29.8 ns | 3.50 | loss | 0a29098e |
| rot-d11 | frame_sample | 1 | packed | warm | stim | 257,685.5 ns / 255,763.8 ns | 73,963.3 ns / 74,944.7 ns | 3.45 | loss | 0a29098e |
| rep-d9 | frame_sample | 1 | packed | warm | xtim | 66,053.4 ns / 67,533.5 ns | 19,557.8 ns / 19,775.2 ns | 3.40 | loss | 0a29098e |
| rot-d3 | frame_sample | 1024 | packed | warm | xtim | 102.0 ns / 102.8 ns | 30.8 ns / 29.8 ns | 3.38 | loss | 0a29098e |
| rep-d81 | frame_sample | 1 | default | warm | stim | 950,710.5 ns / 960,219.9 ns | 283,174.2 ns / 282,695.3 ns | 3.38 | loss | 0a29098e |
| rot-d5 | frame_sample | 64 | packed | warm | stim | 1,814.5 ns / 1,768.6 ns | 532.9 ns / 529.8 ns | 3.37 | loss | 0a29098e |
| rot-d11-p0.01 | frame_sample | 1 | packed | warm | stim | 269,367.0 ns / 263,262.9 ns | 85,217.5 ns / 76,309.0 ns | 3.31 | loss | 0a29098e |
| rot-d11-p0.01 | frame_sample | 1 | default | warm | stim | 259,838.1 ns / 255,463.7 ns | 80,869.4 ns / 76,309.0 ns | 3.28 | loss | 0a29098e |
| rep-d9 | frame_sample | 1 | default | warm | xtim | 62,013.7 ns / 64,880.5 ns | 19,557.8 ns / 19,775.2 ns | 3.23 | loss | 0a29098e |
| rep-d81 | dem_sample | 1024 | default | warm | xtim | 1,688.2 ns / 1,663.8 ns | 522.9 ns / 521.7 ns | 3.21 | loss | 0a29098e |
| rot-d11-biased | dem_sample | grown | default | warm | xtim | 805.5 ns / 819.8 ns | 250.8 ns / 256.1 ns | 3.21 | loss | 0a29098e |
| rot-d11-biased | dem_sample | 65536 | default | warm | xtim | 783.7 ns / 800.0 ns | 246.5 ns / 250.6 ns | 3.19 | loss | 0a29098e |
| rep-d81 | dem_sample | 1024 | default | first | xtim | 2,722.9 ns / 2,558.0 ns | 835.1 ns / 825.7 ns | 3.18 | loss | 0a29098e |
| rot-d11-biased | dem_sample | 1048576 | default | warm | xtim | 830.9 ns / 854.4 ns | 267.7 ns / 266.9 ns | 3.15 | loss | 0a29098e |
| rep-d9 | frame_sample | 64 | packed | warm | xtim | 1,055.1 ns / 1,029.9 ns | 344.1 ns / 340.9 ns | 3.04 | loss | 0a29098e |
| rep-d9 | frame_sample | 64 | default | warm | stim | 952.4 ns / 1,030.9 ns | 331.9 ns / 331.0 ns | 2.99 | loss | 0a29098e |
| rep-d9 | frame_sample | 64 | default | warm | xtim | 952.4 ns / 1,030.9 ns | 344.1 ns / 340.9 ns | 2.90 | loss | 0a29098e |
| rot-d11-biased | dem_sample | 1024 | default | warm | xtim | 669.0 ns / 687.6 ns | 238.2 ns / 233.5 ns | 2.88 | loss | 0a29098e |
| rep-d9 | frame_sample | 64 | packed | warm | stim | 1,055.1 ns / 1,029.9 ns | 360.2 ns / 366.6 ns | 2.87 | loss | 0a29098e |
| rot-d3-r5000 | dem_sample | 1024 | default | warm | xtim | 25,320.8 ns / 22,815.4 ns | 8,384.6 ns / 8,580.0 ns | 2.84 | loss | 0a29098e |
| rot-d11-biased | dem_sample | 65536 | default | first | xtim | 833.4 ns / 797.6 ns | 302.4 ns / 275.8 ns | 2.82 | loss | 0a29098e |
| rep-d81 | dem_sample | 65536 | default | first | xtim | 1,754.6 ns / 1,918.7 ns | 682.5 ns / 693.5 ns | 2.67 | loss | 0a29098e |
| rep-d81 | dem_sample | grown | default | warm | xtim | 1,789.9 ns / 1,751.8 ns | 716.2 ns / 627.1 ns | 2.65 | loss | 0a29098e |
| rot-d11 | dem_sample | 1024 | default | warm | xtim | 487.8 ns / 481.2 ns | 183.0 ns / 183.5 ns | 2.64 | loss | 0a29098e |
| rep-d81 | dem_sample | 65536 | default | warm | xtim | 1,761.6 ns / 1,787.8 ns | 668.6 ns / 683.4 ns | 2.63 | loss | 0a29098e |
| rot-d5-r1000 | frame_sample | 1024 | default | warm | xtim | 57,446.0 ns / 56,713.5 ns | 23,003.1 ns / 21,257.9 ns | 2.58 | loss | 0a29098e |
| rot-d11-biased | dem_sample | 1024 | packed | warm | xtim | 580.5 ns / 593.6 ns | 238.2 ns / 233.5 ns | 2.49 | loss | 0a29098e |
| rot-d11-biased | dem_sample | grown | packed | warm | xtim | 593.7 ns / 593.9 ns | 250.8 ns / 256.1 ns | 2.34 | loss | 0a29098e |
| rot-d11-biased | dem_sample | 65536 | packed | warm | xtim | 572.8 ns / 589.7 ns | 246.5 ns / 250.6 ns | 2.34 | loss | 0a29098e |
| rot-d5-r1000 | dem_sample | 1024 | default | warm | xtim | 10,203.7 ns / 14,777.5 ns | 5,206.6 ns / 5,509.7 ns | 2.32 | loss | 0a29098e |
| rot-d21 | frame_sample | 1 | packed | warm | stim | 1,086,287.0 ns / 1,081,747.6 ns | 465,771.8 ns / 470,586.9 ns | 2.32 | loss | 0a29098e |
| rot-d11-p0.01 | dem_sample | 1024 | default | warm | xtim | 3,634.3 ns / 3,655.2 ns | 1,592.9 ns / 1,602.0 ns | 2.28 | loss | 0a29098e |
| rot-d11-biased | dem_sample | 1048576 | packed | warm | xtim | 586.2 ns / 594.2 ns | 267.7 ns / 266.9 ns | 2.21 | loss | 0a29098e |
| rot-d5 | frame_sample | 1 | default | warm | xtim | 111,602.2 ns / 113,680.8 ns | 50,783.6 ns / 51,922.8 ns | 2.19 | loss | 0a29098e |
| rot-d5 | frame_sample | 1 | packed | warm | xtim | 108,661.4 ns / 115,974.3 ns | 50,783.6 ns / 51,922.8 ns | 2.19 | loss | 0a29098e |
| rot-d5 | frame_sample | 64 | default | warm | xtim | 1,812.7 ns / 1,828.6 ns | 876.0 ns / 839.0 ns | 2.12 | loss | 0a29098e |
| rot-d11 | dem_sample | grown | default | warm | xtim | 419.2 ns / 420.0 ns | 198.3 ns / 197.8 ns | 2.12 | loss | 0a29098e |
| rot-d11-p0.01 | dem_sample | 1024 | packed | warm | xtim | 3,354.7 ns / 3,321.9 ns | 1,592.9 ns / 1,602.0 ns | 2.09 | loss | 0a29098e |
| rot-d5 | frame_sample | 64 | packed | warm | xtim | 1,814.5 ns / 1,768.6 ns | 876.0 ns / 839.0 ns | 2.09 | loss | 0a29098e |
| rot-d11-biased | dem_sample | 65536 | packed | first | xtim | 588.2 ns / 606.2 ns | 302.4 ns / 275.8 ns | 2.07 | loss | 0a29098e |
| rot-d11 | dem_sample | 65536 | default | first | xtim | 512.1 ns / 460.9 ns | 238.6 ns / 230.9 ns | 2.07 | loss | 0a29098e |
| rot-d11 | dem_sample | 65536 | default | warm | xtim | 413.8 ns / 385.5 ns | 193.9 ns / 192.2 ns | 2.07 | loss | 0a29098e |
| rep-d81 | dem_sample | 1024 | packed | warm | xtim | 1,079.9 ns / 1,077.2 ns | 522.9 ns / 521.7 ns | 2.06 | loss | 0a29098e |
| rep-d9 | dem_sample | 1024 | default | warm | xtim | 21.1 ns / 20.4 ns | 10.1 ns / 10.3 ns | 2.05 | loss | 0a29098e |
| rot-d5-r1000 | dem_sample | grown | default | warm | xtim | 11,127.8 ns / 11,490.2 ns | 5,309.8 ns / 5,806.0 ns | 2.04 | loss | 0a29098e |
| rot-d5 | dem_sample | 1024 | default | warm | xtim | 42.4 ns / 43.4 ns | 21.9 ns / 20.6 ns | 2.02 | loss | 0a29098e |
| rep-d9 | frame_sample | 1024 | default | warm | xtim | 82.2 ns / 86.9 ns | 42.4 ns / 42.3 ns | 2.00 | loss | 0a29098e |
| rot-d11-p0.01 | frame_sample | 64 | default | warm | stim | 14,271.2 ns / 13,768.8 ns | 6,984.2 ns / 7,134.4 ns | 1.99 | loss | 0a29098e |
| rot-d11 | dem_sample | 1024 | packed | warm | xtim | 361.6 ns / 364.7 ns | 183.0 ns / 183.5 ns | 1.98 | loss | 0a29098e |
| rep-d9 | dem_sample | grown | default | warm | xtim | 15.2 ns / 18.5 ns | 8.6 ns / 8.5 ns | 1.98 | loss | 0a29098e |
| rot-d11-biased | dem_sample | 1024 | default | first | xtim | 981.7 ns / 982.0 ns | 516.2 ns / 490.7 ns | 1.95 | loss | 0a29098e |
| rep-d81 | frame_sample | 1 | packed | warm | stim | 552,434.2 ns / 546,516.8 ns | 283,174.2 ns / 282,695.3 ns | 1.94 | loss | 0a29098e |
| rep-d9 | frame_sample | 1024 | packed | warm | xtim | 84.0 ns / 80.5 ns | 42.4 ns / 42.3 ns | 1.94 | loss | 0a29098e |
| fresh-rot-d11 | frame_sample | 64 | default | warm | stim | 8,499.7 ns / 8,263.0 ns | 4,287.4 ns / 4,399.5 ns | 1.93 | loss | 0a29098e |
| rot-d21 | dem_sample | 1024 | default | first | xtim | 5,012.7 ns / 4,880.6 ns | 2,725.9 ns / 2,422.9 ns | 1.93 | loss | 0a29098e |
| rot-d11 | dem_sample | 1048576 | default | warm | xtim | 411.1 ns / 416.7 ns | 216.1 ns / 214.7 ns | 1.92 | loss | 0a29098e |
| rot-d5 | dem_sample | 65536 | default | first | xtim | 44.6 ns / 50.0 ns | 24.7 ns / 24.5 ns | 1.92 | loss | 0a29098e |
| rot-d21 | dem_sample | 1024 | default | warm | xtim | 3,607.0 ns / 3,393.8 ns | 1,857.9 ns / 1,786.8 ns | 1.92 | loss | 0a29098e |
| rep-d9 | dem_sample | 65536 | default | first | xtim | 28.3 ns / 28.5 ns | 14.7 ns / 14.9 ns | 1.92 | loss | 0a29098e |
| rep-d9 | dem_sample | 1048576 | default | warm | xtim | 15.8 ns / 16.6 ns | 8.3 ns / 8.7 ns | 1.90 | loss | 0a29098e |
| rot-d3-r5000 | frame_sample | 64 | default | warm | stim | 370,942.0 ns / 286,415.5 ns | 169,025.6 ns / 178,616.7 ns | 1.90 | loss | 0a29098e |
| rot-d5 | dem_sample | grown | default | warm | xtim | 37.4 ns / 37.2 ns | 20.1 ns / 20.1 ns | 1.85 | loss | 0a29098e |
| rot-d5 | dem_sample | 1048576 | default | warm | xtim | 37.2 ns / 38.3 ns | 20.6 ns / 20.4 ns | 1.84 | loss | 0a29098e |
| rot-d5 | frame_sample | 1024 | packed | warm | xtim | 157.1 ns / 162.7 ns | 92.0 ns / 83.9 ns | 1.82 | loss | 0a29098e |
| rot-d5 | frame_sample | 1024 | default | warm | xtim | 159.3 ns / 159.9 ns | 92.0 ns / 83.9 ns | 1.82 | loss | 0a29098e |
| rep-d9 | dem_sample | 1024 | packed | warm | xtim | 17.8 ns / 18.7 ns | 10.1 ns / 10.3 ns | 1.79 | loss | 0a29098e |
| rot-d3-r5000 | dem_sample | grown | default | warm | xtim | 17,962.6 ns / 17,253.8 ns | 9,895.4 ns / 9,885.3 ns | 1.78 | loss | 0a29098e |
| rot-d11-p0.01 | frame_sample | 64 | packed | warm | stim | 12,934.4 ns / 12,894.4 ns | 7,340.3 ns / 7,219.1 ns | 1.77 | loss | 0a29098e |
| rot-d5 | dem_sample | 1024 | packed | warm | xtim | 36.2 ns / 37.2 ns | 21.9 ns / 20.6 ns | 1.73 | loss | 0a29098e |
| rot-d5-r1000 | dem_sample | 65536 | default | warm | xtim | 9,663.3 ns / 10,392.5 ns | 5,769.3 ns / 5,896.7 ns | 1.72 | loss | 0a29098e |
| rot-d21 | dem_sample | 65536 | default | first | xtim | 3,439.4 ns / 3,617.2 ns | 2,064.6 ns / 2,056.5 ns | 1.71 | loss | 0a29098e |
| rot-d5-r1000 | frame_sample | 1 | default | warm | stim | 2,633,583.3 ns / 2,681,083.8 ns | 1,560,288.3 ns / 1,606,770.4 ns | 1.68 | loss | 0a29098e |
| fresh-rot-d5 | frame_sample | 64 | packed | warm | xtim | 1,998.1 ns / 1,873.7 ns | 1,156.7 ns / 1,150.7 ns | 1.68 | loss | 0a29098e |
| rot-d5-r1000 | frame_sample | 1 | packed | warm | stim | 2,649,543.8 ns / 2,659,986.2 ns | 1,560,288.3 ns / 1,628,493.2 ns | 1.67 | loss | 0a29098e |
| fresh-rot-d5 | frame_sample | 1 | default | warm | xtim | 122,293.6 ns / 113,515.4 ns | 71,029.6 ns / 70,933.7 ns | 1.66 | loss | 0a29098e |
| fresh-rot-d5 | frame_sample | 1024 | packed | warm | xtim | 186.6 ns / 178.6 ns | 112.9 ns / 107.5 ns | 1.66 | loss | 0a29098e |
| rot-d21 | dem_sample | grown | default | warm | xtim | 3,396.0 ns / 3,191.9 ns | 2,093.9 ns / 1,897.9 ns | 1.65 | loss | 0a29098e |
| rot-d3 | dem_sample | 1024 | packed | warm | xtim | 14.3 ns / 14.5 ns | 8.8 ns / 9.1 ns | 1.61 | loss | 0a29098e |
| fresh-rot-d5 | frame_sample | 1024 | default | warm | xtim | 178.8 ns / 175.2 ns | 112.9 ns / 107.5 ns | 1.61 | loss | 0a29098e |
| fresh-rot-d5 | frame_sample | 64 | default | warm | xtim | 1,867.3 ns / 1,819.0 ns | 1,156.7 ns / 1,150.7 ns | 1.60 | loss | 0a29098e |
| fresh-rot-d5 | frame_sample | 1 | packed | warm | xtim | 116,359.5 ns / 110,248.1 ns | 71,029.6 ns / 70,933.7 ns | 1.60 | loss | 0a29098e |
| fresh-rot-d11 | frame_sample | 64 | packed | warm | stim | 7,786.1 ns / 8,065.1 ns | 5,043.8 ns / 4,898.5 ns | 1.60 | loss | 0a29098e |
| rot-d3-r5000 | frame_sample | 1 | packed | warm | stim | 5,198,925.1 ns / 7,185,378.1 ns | 3,887,517.6 ns / 3,879,482.2 ns | 1.59 | loss | 0a29098e |
| rot-d5-r1000 | frame_sample | 64 | default | warm | stim | 130,962.9 ns / 121,157.4 ns | 80,767.7 ns / 81,083.9 ns | 1.56 | loss | 0a29098e |
| rot-d21 | dem_sample | 65536 | default | warm | xtim | 3,196.8 ns / 3,053.7 ns | 2,096.5 ns / 1,948.1 ns | 1.55 | loss | 0a29098e |
| rot-d3 | frame_sample | 1024 | default | warm | stim | 103.9 ns / 107.7 ns | 67.8 ns / 69.3 ns | 1.54 | loss | 0a29098e |
| rot-d3 | dem_sample | 1024 | default | warm | xtim | 13.8 ns / 13.5 ns | 8.8 ns / 9.1 ns | 1.53 | loss | 0a29098e |
| rot-d11-biased | dem_sample | 1024 | packed | first | xtim | 755.5 ns / 771.1 ns | 516.2 ns / 490.7 ns | 1.52 | loss | 0a29098e |
| rot-d11 | dem_sample | 1024 | default | first | xtim | 731.9 ns / 706.7 ns | 488.8 ns / 484.5 ns | 1.48 | loss | 0a29098e |
| rot-d3 | dem_sample | 65536 | default | first | xtim | 16.3 ns / 13.6 ns | 10.6 ns / 9.7 ns | 1.47 | loss | 0a29098e |
| rot-d21 | dem_sample | 1024 | packed | warm | xtim | 2,726.0 ns / 2,599.1 ns | 1,857.9 ns / 1,786.8 ns | 1.46 | loss | 0a29098e |
| rot-d11 | frame_sample | 64 | packed | warm | stim | 6,391.0 ns / 6,172.0 ns | 4,413.7 ns / 4,446.7 ns | 1.42 | loss | 0a29098e |
| rot-d3-r5000 | frame_sample | 1024 | packed | warm | xtim | 54,916.8 ns / 56,677.6 ns | 39,763.1 ns / 39,347.2 ns | 1.41 | loss | 0a29098e |
| rot-d5-r1000 | frame_sample | 1024 | packed | warm | xtim | 30,636.9 ns / 31,522.0 ns | 23,003.1 ns / 21,257.9 ns | 1.41 | loss | 0a29098e |
| rot-d11 | frame_sample | 64 | default | warm | stim | 6,127.4 ns / 6,024.3 ns | 4,413.7 ns / 4,401.3 ns | 1.38 | loss | 0a29098e |
| rot-d21 | frame_sample | 64 | default | warm | stim | 35,240.9 ns / 35,282.7 ns | 27,466.2 ns / 25,175.0 ns | 1.34 | loss | 0a29098e |
| rep-d9 | dem_sample | 65536 | default | warm | xtim | 11.1 ns / 11.3 ns | 8.3 ns / 8.4 ns | 1.34 | loss | 0a29098e |
| rot-d5 | dem_sample | 65536 | default | warm | xtim | 24.6 ns / 25.0 ns | 18.7 ns / 19.6 ns | 1.30 | loss | 0a29098e |
| rot-d21 | frame_sample | 64 | packed | warm | stim | 38,237.6 ns / 36,899.2 ns | 29,529.3 ns / 30,241.7 ns | 1.26 | loss | 0a29098e |
| rot-d3 | frame_sample | 1024 | packed | warm | stim | 102.0 ns / 102.8 ns | 80.5 ns / 82.5 ns | 1.26 | loss | 0a29098e |
| fresh-rot-d11 | frame_sample | 1048576 | default | warm | xtim | 745.3 ns / 660.6 ns | 572.8 ns / 561.1 ns | 1.24 | loss | 0a29098e |
| rot-d11 | frame_sample | 1048576 | default | warm | xtim | 537.5 ns / 549.3 ns | 448.1 ns / 441.9 ns | 1.22 | loss | 0a29098e |
| rot-d11-p0.01 | dem_sample | 65536 | default | warm | xtim | 1,948.9 ns / 1,844.5 ns | 1,580.4 ns / 1,550.1 ns | 1.21 | loss | 0a29098e |
| rot-d11-p0.01 | dem_sample | 1048576 | default | warm | xtim | 2,003.2 ns / 1,885.0 ns | 1,612.4 ns / 1,607.2 ns | 1.21 | loss | 0a29098e |
| rot-d3-r5000 | dem_sample | 1024 | packed | warm | xtim | 10,428.2 ns / 9,917.1 ns | 8,384.6 ns / 8,580.0 ns | 1.20 | loss | 0a29098e |
| rot-d11-p0.01 | dem_sample | grown | default | warm | xtim | 1,933.9 ns / 1,837.4 ns | 1,566.1 ns / 1,592.9 ns | 1.19 | loss | 0a29098e |
| rot-d11-biased | frame_sample | 1048576 | default | warm | xtim | 609.7 ns / 601.2 ns | 521.9 ns / 526.0 ns | 1.16 | loss | 0a29098e |
| rot-d3-r5000 | frame_sample | 64 | packed | warm | stim | 213,608.0 ns / 194,596.6 ns | 169,760.8 ns / 193,718.0 ns | 1.13 | tie | 0a29098e |
| rep-d81 | frame_sample | 1024 | default | warm | xtim | 2,519.8 ns / 2,496.4 ns | 2,205.7 ns / 2,252.0 ns | 1.13 | loss | 0a29098e |
| rot-d5-r1000 | dem_sample | 1024 | packed | warm | xtim | 5,928.6 ns / 6,100.4 ns | 5,206.6 ns / 5,509.7 ns | 1.12 | loss | 0a29098e |
| rot-d11-p0.01 | dem_sample | 65536 | packed | warm | xtim | 1,642.8 ns / 1,649.7 ns | 1,580.4 ns / 1,550.1 ns | 1.05 | loss | 0a29098e |
| rot-d11 | frame_sample | 1024 | default | warm | xtim | 885.5 ns / 902.6 ns | 858.6 ns / 856.0 ns | 1.04 | loss | 0a29098e |
| rep-d81 | frame_sample | grown | default | warm | xtim | 1,103.6 ns / 1,101.9 ns | 1,058.5 ns / 1,060.4 ns | 1.04 | loss | 0a29098e |
| rot-d3-r5000 | frame_sample | 1024 | default | warm | xtim | 43,430.2 ns / 38,912.8 ns | 39,763.1 ns / 39,347.2 ns | 1.04 | tie | 0a29098e |
| rot-d11-p0.01 | dem_sample | grown | packed | warm | xtim | 1,647.8 ns / 1,626.7 ns | 1,566.1 ns / 1,592.9 ns | 1.04 | tie | 0a29098e |
| rot-d11 | dem_sample | 65536 | packed | first | xtim | 243.1 ns / 241.6 ns | 238.6 ns / 230.9 ns | 1.03 | tie | 0a29098e |
| rep-d81 | frame_sample | 1024 | packed | warm | xtim | 2,364.7 ns / 2,190.9 ns | 2,205.7 ns / 2,252.0 ns | 1.02 | tie | 0a29098e |
| rot-d11-p0.01 | dem_sample | 1048576 | packed | warm | xtim | 1,637.5 ns / 1,635.1 ns | 1,612.4 ns / 1,607.2 ns | 1.02 | tie | 0a29098e |
| rep-d81 | dem_sample | 65536 | packed | first | xtim | 715.7 ns / 671.2 ns | 682.5 ns / 693.5 ns | 1.01 | tie | 0a29098e |
| rot-d11 | frame_sample | 1024 | packed | warm | xtim | 855.6 ns / 852.3 ns | 858.6 ns / 856.0 ns | 1.00 | tie | 0a29098e |
| fresh-rot-d11 | frame_sample | 1024 | default | warm | xtim | 1,164.3 ns / 1,176.1 ns | 1,184.1 ns / 1,200.0 ns | 0.98 | tie | 0a29098e |
| rot-d5-r1000 | frame_sample | 64 | packed | warm | stim | 76,799.9 ns / 88,106.8 ns | 83,391.4 ns / 84,978.2 ns | 0.98 | tie | 0a29098e |
| fresh-rot-d11 | frame_sample | 1024 | packed | warm | xtim | 1,148.9 ns / 1,138.7 ns | 1,184.1 ns / 1,200.0 ns | 0.96 | tie | 0a29098e |
| rot-d5 | frame_sample | 65536 | default | warm | xtim | 38.4 ns / 40.9 ns | 41.9 ns / 41.9 ns | 0.95 | tie | 0a29098e |
| rot-d3-r5000 | frame_sample | 64 | default | warm | xtim | 370,942.0 ns / 286,415.5 ns | 349,758.9 ns / 349,607.6 ns | 0.94 | tie | 0a29098e |
| rep-d81 | dem_sample | grown | packed | warm | xtim | 586.6 ns / 646.3 ns | 716.2 ns / 627.1 ns | 0.92 | tie | 0a29098e |

## W6: decoder set-up, decoding, and the small decoding script (8)

| circuit | step | batch | output | mode | against | sdim | other | factor | verdict | sdim commit |
|---|---|---:|---|---|---|---:|---:|---:|---|---|
| rot-d11-p0.01 | decode | 1024 |  | first | pymatching | 253,558.6 ns / 252,906.5 ns | 113,740.9 ns / 115,520.9 ns | 2.21 | loss | 23ef0c6a |
| rot-d11-biased | script |  |  | first | pymatching | 1.02e+03 ms / 834 ms | 511 ms / 441 ms | 1.94 | loss | 23ef0c6a |
| rot-d11-p0.01 | decode | 64 |  | first | pymatching | 223,293.4 ns / 228,040.8 ns | 152,204.9 ns / 159,570.1 ns | 1.45 | loss | 23ef0c6a |
| rot-d11-biased | decode | 1024 |  | first | pymatching | 11,840.6 ns / 11,763.0 ns | 8,421.5 ns / 8,327.7 ns | 1.41 | loss | 23ef0c6a |
| rot-d11 | decode | 1024 |  | first | pymatching | 10,426.5 ns / 10,967.0 ns | 8,067.9 ns / 7,556.0 ns | 1.37 | loss | 23ef0c6a |
| rep-d81 | decode | 1024 |  | first | pymatching | 19,484.8 ns / 22,091.7 ns | 18,908.7 ns / 22,905.7 ns | 1.00 | tie | 23ef0c6a |
| rot-d21 | decode | 1024 |  | first | pymatching | 77,038.9 ns / 73,713.8 ns | 81,752.9 ns / 70,909.1 ns | 0.99 | tie | 23ef0c6a |
| rep-d9 | decoder_setup |  |  | first | pymatching | 0.232 ms / 0.221 ms | 0.231 ms / 0.259 ms | 0.93 | tie | 23ef0c6a |

## W7: reading text with REPEAT, and the error model from it (8)

| circuit | step | batch | output | mode | against | sdim | other | factor | verdict | sdim commit |
|---|---|---:|---|---|---|---:|---:|---:|---|---|
| rot-d3-r5000 | loop_dem |  |  | warm | stim | 155 ms / 167 ms | 0.842 ms / 0.775 ms | 199.54 | loss | 23ef0c6a |
| rot-d3-r5000 | loop_dem |  |  | first | stim | 190 ms / 200 ms | 1.12 ms / 0.952 ms | 189.56 | loss | 23ef0c6a |
| rot-d5-r1000 | loop_dem |  |  | first | stim | 109 ms / 108 ms | 3.14 ms / 3.67 ms | 32.04 | loss | 23ef0c6a |
| rot-d5-r1000 | loop_dem |  |  | warm | stim | 86.6 ms / 85.7 ms | 2.96 ms / 2.95 ms | 29.18 | loss | 23ef0c6a |
| rot-d3-r5000 | read |  |  | first | stim | 0.364 ms / 0.495 ms | 0.0789 ms / 0.106 ms | 4.64 | loss | 23ef0c6a |
| rot-d5-r1000 | read |  |  | first | stim | 0.431 ms / 0.449 ms | 0.118 ms / 0.105 ms | 3.95 | loss | 23ef0c6a |
| rot-d3-r5000 | read |  |  | warm | stim | 0.0445 ms / 0.04 ms | 0.0148 ms / 0.0147 ms | 2.86 | loss | 23ef0c6a |
| rot-d5-r1000 | read |  |  | warm | stim | 0.0581 ms / 0.0575 ms | 0.03 ms / 0.0311 ms | 1.90 | loss | 23ef0c6a |

## W8: one noiseless shot on the tableau (25)

| circuit | step | batch | output | mode | against | sdim | other | factor | verdict | sdim commit |
|---|---|---:|---|---|---|---:|---:|---:|---|---|
| rot-d3 | one_shot |  |  | first | stim | 0.504 ms / 0.22 ms | 0.0547 ms / 0.0473 ms | 6.92 | loss | 23ef0c6a |
| rep-d9 | one_shot |  |  | first | stim | 0.248 ms / 0.27 ms | 0.0383 ms / 0.0458 ms | 6.19 | loss | 23ef0c6a |
| rep-d9 | one_shot_again |  |  | first | stim | 0.237 ms / 0.262 ms | 0.0411 ms / 0.0441 ms | 5.86 | loss | 23ef0c6a |
| rot-d3 | one_shot_again |  |  | first | stim | 0.231 ms / 0.207 ms | 0.0506 ms / 0.0455 ms | 4.56 | loss | 23ef0c6a |
| rep-d81 | one_shot |  |  | first | stim | 2.52 ms / 2.24 ms | 0.595 ms / 0.581 ms | 4.04 | loss | 23ef0c6a |
| rot-d5 | one_shot |  |  | first | stim | 0.279 ms / 0.31 ms | 0.0815 ms / 0.0702 ms | 3.92 | loss | 23ef0c6a |
| rep-d81 | one_shot_again |  |  | first | stim | 2.18 ms / 2.13 ms | 0.571 ms / 0.592 ms | 3.71 | loss | 23ef0c6a |
| rot-d5 | one_shot_again |  |  | first | stim | 0.246 ms / 0.263 ms | 0.0703 ms / 0.0695 ms | 3.64 | loss | 23ef0c6a |
| rot-d3-r5000 | one_shot_again |  |  | first | stim | 20.6 ms / 19.8 ms | 6.48 ms / 6.2 ms | 3.18 | loss | 23ef0c6a |
| fresh-rot-d5 | one_shot_again |  |  | first | stim | 0.323 ms / 0.347 ms | 0.115 ms / 0.105 ms | 3.06 | loss | 23ef0c6a |
| fresh-rot-d5 | one_shot |  |  | first | stim | 0.341 ms / 0.319 ms | 0.109 ms / 0.108 ms | 3.04 | loss | 23ef0c6a |
| rep-d9 | one_shot |  |  | warm | stim | 0.035 ms / 0.0339 ms | 0.0119 ms / 0.0114 ms | 2.95 | loss | 23ef0c6a |
| rot-d3-r5000 | one_shot |  |  | first | stim | 17 ms / 18.9 ms | 6.13 ms / 6.23 ms | 2.90 | loss | 23ef0c6a |
| rot-d11 | one_shot |  |  | first | stim | 1.16 ms / 0.995 ms | 0.366 ms / 0.388 ms | 2.87 | loss | 23ef0c6a |
| rot-d5-r1000 | one_shot_again |  |  | first | stim | 9.36 ms / 9.96 ms | 3.52 ms / 3.55 ms | 2.73 | loss | 23ef0c6a |
| rot-d5-r1000 | one_shot |  |  | first | stim | 9.72 ms / 9.61 ms | 3.66 ms / 3.52 ms | 2.69 | loss | 23ef0c6a |
| rot-d11-p0.01 | one_shot |  |  | first | stim | 0.871 ms / 0.81 ms | 0.376 ms / 0.4 ms | 2.17 | loss | 23ef0c6a |
| rot-d11 | one_shot_again |  |  | first | stim | 0.833 ms / 0.848 ms | 0.398 ms / 0.379 ms | 2.16 | loss | 23ef0c6a |
| rot-d11-biased | one_shot |  |  | first | stim | 0.881 ms / 0.894 ms | 0.42 ms / 0.405 ms | 2.15 | loss | 23ef0c6a |
| rot-d11-p0.01 | one_shot_again |  |  | first | stim | 0.826 ms / 0.826 ms | 0.371 ms / 0.41 ms | 2.12 | loss | 23ef0c6a |
| rot-d11-biased | one_shot_again |  |  | first | stim | 0.887 ms / 0.789 ms | 0.393 ms / 0.486 ms | 1.94 | loss | 23ef0c6a |
| rot-d21 | one_shot_again |  |  | first | stim | 4.66 ms / 4.78 ms | 3.57 ms / 3.5 ms | 1.34 | loss | 23ef0c6a |
| rot-d21 | one_shot |  |  | first | stim | 4.3 ms / 4.91 ms | 3.45 ms / 3.54 ms | 1.32 | loss | 23ef0c6a |
| rep-d9 | one_shot_again |  |  | warm | stim | 0.0164 ms / 0.0156 ms | 0.0129 ms / 0.0127 ms | 1.25 | loss | 1dba9b75 |
| rot-d3 | one_shot_again |  |  | warm | stim | 0.0171 ms / 0.0192 ms | 0.0189 ms / 0.0194 ms | 0.95 | tie | 1dba9b75 |

## W12: peak memory that the call adds (49)

| circuit | step | batch | output | mode | against | sdim | other | factor | verdict | sdim commit |
|---|---|---:|---|---|---|---:|---:|---:|---|---|
| rot-d5-r1000 | loop_dem |  |  | memory | stim | 228 MiB / 228 MiB | 79 MiB / 79 MiB | 2.90 | loss | 23ef0c6a |
| rot-d3-r5000 | loop_dem |  |  | memory | stim | 318 MiB / 318 MiB | 143 MiB / 143 MiB | 2.22 | loss | 23ef0c6a |
| rot-d21 | measure_sample | 1024 | packed | memory | stim | 94 MiB / 94 MiB | 48 MiB / 48 MiB | 1.95 | loss | 0a29098e |
| rot-d21 | measure_sample | 1024 | default | memory | stim | 112 MiB / 112 MiB | 58 MiB / 58 MiB | 1.93 | loss | 0a29098e |
| rep-d81 | dem |  |  | memory | stim | 80 MiB / 80 MiB | 47 MiB / 47 MiB | 1.72 | loss | 23ef0c6a |
| rep-d81 | dem_setup |  |  | memory | stim | 80 MiB / 80 MiB | 48 MiB / 48 MiB | 1.66 | loss | 23ef0c6a |
| rep-d81 | measure_sample | 1024 | default | memory | stim | 81 MiB / 81 MiB | 50 MiB / 50 MiB | 1.63 | loss | 0a29098e |
| rot-d11-biased | dem |  |  | memory | stim | 65 MiB / 65 MiB | 40 MiB / 40 MiB | 1.63 | loss | 23ef0c6a |
| rep-d81 | measure_sample | 1024 | packed | memory | stim | 70 MiB / 70 MiB | 43 MiB / 43 MiB | 1.61 | loss | 0a29098e |
| rot-d11-biased | dem_setup |  |  | memory | stim | 65 MiB / 65 MiB | 42 MiB / 42 MiB | 1.55 | loss | 23ef0c6a |
| rot-d11-biased | frame_sample | 1024 | packed | memory | stim | 57 MiB / 57 MiB | 37 MiB / 37 MiB | 1.54 | loss | 0a29098e |
| rot-d11-biased | frame_sample | 1024 | default | memory | stim | 58 MiB / 58 MiB | 38 MiB / 38 MiB | 1.53 | loss | 0a29098e |
| rot-d11-biased | measure_sample | 1024 | default | memory | stim | 58 MiB / 58 MiB | 38 MiB / 38 MiB | 1.51 | loss | 0a29098e |
| rot-d11-p0.01 | measure_sample | 1024 | default | memory | stim | 57 MiB / 57 MiB | 38 MiB / 38 MiB | 1.51 | loss | 0a29098e |
| rot-d11-biased | measure_sample | 1024 | packed | memory | stim | 55 MiB / 55 MiB | 37 MiB / 37 MiB | 1.50 | loss | 0a29098e |
| rot-d11-p0.01 | measure_sample | 1024 | packed | memory | stim | 55 MiB / 55 MiB | 37 MiB / 37 MiB | 1.50 | loss | 0a29098e |
| rot-d11 | frame_sample | 1024 | packed | memory | stim | 55 MiB / 55 MiB | 37 MiB / 37 MiB | 1.49 | loss | 0a29098e |
| rot-d11-p0.01 | frame_sample | 1024 | packed | memory | stim | 55 MiB / 55 MiB | 37 MiB / 37 MiB | 1.48 | loss | 0a29098e |
| rot-d11-biased | measure_sample | 1 | packed | memory | stim | 54 MiB / 54 MiB | 36 MiB / 36 MiB | 1.48 | loss | 0a29098e |
| rot-d11-p0.01 | frame_sample | 1024 | default | memory | stim | 56 MiB / 56 MiB | 38 MiB / 38 MiB | 1.47 | loss | 0a29098e |
| rot-d11 | frame_sample | 1024 | default | memory | stim | 56 MiB / 56 MiB | 38 MiB / 38 MiB | 1.47 | loss | 0a29098e |
| rot-d11 | measure_sample | 1024 | default | memory | stim | 56 MiB / 56 MiB | 38 MiB / 38 MiB | 1.47 | loss | 0a29098e |
| rot-d11 | measure_sample | 1024 | packed | memory | stim | 53 MiB / 54 MiB | 37 MiB / 37 MiB | 1.46 | loss | 0a29098e |
| rot-d11-p0.01 | dem |  |  | memory | stim | 58 MiB / 58 MiB | 43 MiB / 43 MiB | 1.37 | loss | 23ef0c6a |
| rot-d11 | dem |  |  | memory | stim | 58 MiB / 58 MiB | 43 MiB / 43 MiB | 1.37 | loss | 23ef0c6a |
| rot-d5 | frame_sample | 1024 | packed | memory | stim | 47 MiB / 47 MiB | 35 MiB / 35 MiB | 1.36 | loss | 0a29098e |
| rot-d5 | frame_sample | 1024 | default | memory | stim | 48 MiB / 48 MiB | 35 MiB / 35 MiB | 1.35 | loss | 0a29098e |
| rep-d9 | frame_sample | 1024 | default | memory | stim | 47 MiB / 47 MiB | 35 MiB / 35 MiB | 1.35 | loss | 0a29098e |
| rep-d9 | frame_sample | 1024 | packed | memory | stim | 47 MiB / 47 MiB | 35 MiB / 35 MiB | 1.35 | loss | 0a29098e |
| rot-d3 | frame_sample | 1024 | default | memory | stim | 47 MiB / 47 MiB | 35 MiB / 35 MiB | 1.34 | loss | 0a29098e |
| rot-d3 | frame_sample | 1024 | packed | memory | stim | 47 MiB / 47 MiB | 35 MiB / 35 MiB | 1.33 | loss | 0a29098e |
| rep-d81 | one_shot |  |  | memory | stim | 57 MiB / 57 MiB | 43 MiB / 43 MiB | 1.32 | loss | 23ef0c6a |
| rot-d5-r1000 | dem |  |  | memory | stim | 228 MiB / 228 MiB | 173 MiB / 173 MiB | 1.32 | loss | 23ef0c6a |
| rot-d5-r1000 | one_shot |  |  | memory | stim | 95 MiB / 95 MiB | 72 MiB / 73 MiB | 1.32 | loss | 23ef0c6a |
| rot-d3 | measure_sample | 65536 | default | memory | stim | 51 MiB / 51 MiB | 39 MiB / 39 MiB | 1.32 | loss | 0a29098e |
| rot-d21 | one_shot |  |  | memory | stim | 64 MiB / 64 MiB | 49 MiB / 49 MiB | 1.31 | loss | 23ef0c6a |
| rot-d3-r5000 | one_shot |  |  | memory | stim | 157 MiB / 157 MiB | 123 MiB / 123 MiB | 1.28 | loss | 23ef0c6a |
| rep-d81 | decoder_setup |  |  | memory | pymatching | 116 MiB / 116 MiB | 91 MiB / 91 MiB | 1.27 | loss | 23ef0c6a |
| rot-d11-biased | dem_sample | 65536 | packed | memory | xtim | 74 MiB / 74 MiB | 59 MiB / 59 MiB | 1.26 | loss | 0a29098e |
| rot-d21 | dem |  |  | memory | stim | 121 MiB / 121 MiB | 98 MiB / 98 MiB | 1.24 | loss | 23ef0c6a |
| rot-d11-biased | dem_setup |  |  | memory | xtim | 65 MiB / 65 MiB | 53 MiB / 53 MiB | 1.24 | loss | 23ef0c6a |
| rot-d11-biased | dem |  |  | memory | xtim | 65 MiB / 65 MiB | 52 MiB / 53 MiB | 1.23 | loss | 23ef0c6a |
| rot-d11-biased | dem_sample | 1024 | packed | memory | xtim | 64 MiB / 64 MiB | 53 MiB / 53 MiB | 1.22 | loss | 0a29098e |
| rot-d11-biased | decoder_setup |  |  | memory | pymatching | 100 MiB / 100 MiB | 83 MiB / 83 MiB | 1.21 | loss | 23ef0c6a |
| rot-d3-r5000 | dem |  |  | memory | stim | 314 MiB / 314 MiB | 268 MiB / 269 MiB | 1.17 | loss | 23ef0c6a |
| rot-d11-p0.01 | decode | 1024 |  | memory | pymatching | 107 MiB / 107 MiB | 92 MiB / 92 MiB | 1.16 | loss | 23ef0c6a |
| rot-d5-r1000 | decode | 64 |  | memory | pymatching | 357 MiB / 357 MiB | 348 MiB / 348 MiB | 1.03 | tie | 23ef0c6a |
| rot-d5-r1000 | decode | 1 |  | memory | pymatching | 375 MiB / 375 MiB | 371 MiB / 372 MiB | 1.01 | tie | 23ef0c6a |
| rot-d5-r1000 | decode | 1024 |  | memory | pymatching | 375 MiB / 375 MiB | 372 MiB / 372 MiB | 1.01 | tie | 23ef0c6a |

## W13: peak memory that is only loaded (148)

| circuit | step | batch | output | mode | against | sdim | other | factor | verdict | sdim commit |
|---|---|---:|---|---|---|---:|---:|---:|---|---|
| rot-d21 | frame_sample | 1024 | packed | memory | stim | 101 MiB / 101 MiB | 51 MiB / 51 MiB | 2.00 | loss | 0a29098e |
| rot-d21 | frame_sample | 1024 | default | memory | stim | 110 MiB / 110 MiB | 58 MiB / 58 MiB | 1.88 | loss | 0a29098e |
| rot-d21 | frame_sample | 1 | default | memory | stim | 87 MiB / 87 MiB | 47 MiB / 47 MiB | 1.87 | loss | 0a29098e |
| rot-d21 | frame_sample | 1 | packed | memory | stim | 87 MiB / 87 MiB | 47 MiB / 47 MiB | 1.87 | loss | 0a29098e |
| rot-d21 | frame_setup |  |  | memory | stim | 87 MiB / 87 MiB | 48 MiB / 48 MiB | 1.82 | loss | 0a29098e |
| rot-d21 | measure_sample | 1 | packed | memory | stim | 87 MiB / 87 MiB | 48 MiB / 48 MiB | 1.80 | loss | 0a29098e |
| rot-d21 | measure_sample | 1 | default | memory | stim | 87 MiB / 87 MiB | 48 MiB / 48 MiB | 1.80 | loss | 0a29098e |
| rep-d81 | frame_sample | 1024 | packed | memory | stim | 74 MiB / 74 MiB | 44 MiB / 44 MiB | 1.67 | loss | 0a29098e |
| rep-d81 | frame_sample | 1 | default | memory | stim | 66 MiB / 66 MiB | 41 MiB / 42 MiB | 1.60 | loss | 0a29098e |
| rep-d81 | frame_sample | 1 | packed | memory | stim | 66 MiB / 66 MiB | 42 MiB / 42 MiB | 1.60 | loss | 0a29098e |
| rep-d81 | frame_sample | 1024 | default | memory | stim | 79 MiB / 79 MiB | 50 MiB / 50 MiB | 1.59 | loss | 0a29098e |
| rep-d81 | frame_setup |  |  | memory | stim | 66 MiB / 66 MiB | 42 MiB / 42 MiB | 1.57 | loss | 0a29098e |
| rep-d81 | measure_sample | 1 | default | memory | stim | 66 MiB / 66 MiB | 42 MiB / 42 MiB | 1.56 | loss | 0a29098e |
| rep-d81 | measure_sample | 1 | packed | memory | stim | 66 MiB / 66 MiB | 42 MiB / 42 MiB | 1.56 | loss | 0a29098e |
| rot-d11-biased | frame_sample | 1 | packed | memory | stim | 54 MiB / 54 MiB | 36 MiB / 36 MiB | 1.49 | loss | 0a29098e |
| rot-d11-biased | frame_sample | 1 | default | memory | stim | 54 MiB / 54 MiB | 36 MiB / 36 MiB | 1.49 | loss | 0a29098e |
| rot-d11-biased | frame_setup |  |  | memory | stim | 54 MiB / 54 MiB | 36 MiB / 36 MiB | 1.48 | loss | 0a29098e |
| rot-d11-biased | measure_sample | 1 | default | memory | stim | 54 MiB / 54 MiB | 36 MiB / 36 MiB | 1.48 | loss | 0a29098e |
| rot-d11 | frame_sample | 1 | default | memory | stim | 53 MiB / 52 MiB | 36 MiB / 36 MiB | 1.45 | loss | 0a29098e |
| rot-d11-p0.01 | frame_sample | 1 | packed | memory | stim | 53 MiB / 52 MiB | 36 MiB / 36 MiB | 1.45 | loss | 0a29098e |
| rot-d11-p0.01 | frame_sample | 1 | default | memory | stim | 53 MiB / 52 MiB | 36 MiB / 36 MiB | 1.45 | loss | 0a29098e |
| rot-d11 | frame_sample | 1 | packed | memory | stim | 52 MiB / 53 MiB | 36 MiB / 36 MiB | 1.45 | loss | 0a29098e |
| rot-d11 | measure_sample | 1 | default | memory | stim | 52 MiB / 52 MiB | 36 MiB / 36 MiB | 1.44 | loss | 0a29098e |
| rot-d11-p0.01 | measure_sample | 1 | packed | memory | stim | 52 MiB / 52 MiB | 36 MiB / 36 MiB | 1.44 | loss | 0a29098e |
| rot-d11-p0.01 | frame_setup |  |  | memory | stim | 53 MiB / 53 MiB | 36 MiB / 36 MiB | 1.44 | loss | 0a29098e |
| rot-d11 | frame_setup |  |  | memory | stim | 52 MiB / 53 MiB | 36 MiB / 36 MiB | 1.44 | loss | 0a29098e |
| rot-d11 | measure_sample | 1 | packed | memory | stim | 52 MiB / 52 MiB | 36 MiB / 36 MiB | 1.44 | loss | 0a29098e |
| rot-d11-p0.01 | measure_sample | 1 | default | memory | stim | 52 MiB / 52 MiB | 36 MiB / 36 MiB | 1.44 | loss | 0a29098e |
| rep-d9 | dem_setup |  |  | memory | stim | 49 MiB / 49 MiB | 35 MiB / 35 MiB | 1.40 | loss | 23ef0c6a |
| rot-d5 | dem |  |  | memory | stim | 49 MiB / 49 MiB | 35 MiB / 35 MiB | 1.39 | loss | 23ef0c6a |
| rot-d5 | dem_setup |  |  | memory | stim | 49 MiB / 49 MiB | 35 MiB / 35 MiB | 1.39 | loss | 23ef0c6a |
| rep-d9 | dem |  |  | memory | stim | 49 MiB / 49 MiB | 35 MiB / 35 MiB | 1.39 | loss | 23ef0c6a |
| rot-d3 | dem_setup |  |  | memory | stim | 48 MiB / 49 MiB | 35 MiB / 35 MiB | 1.39 | loss | 23ef0c6a |
| rot-d3 | dem |  |  | memory | stim | 48 MiB / 48 MiB | 35 MiB / 35 MiB | 1.38 | loss | 23ef0c6a |
| fresh-rot-d5 | one_shot_again |  |  | memory | stim | 48 MiB / 48 MiB | 35 MiB / 35 MiB | 1.35 | loss | 23ef0c6a |
| fresh-rot-d5 | one_shot |  |  | memory | stim | 47 MiB / 47 MiB | 35 MiB / 35 MiB | 1.35 | loss | 23ef0c6a |
| rot-d11-biased | one_shot |  |  | memory | stim | 50 MiB / 50 MiB | 37 MiB / 37 MiB | 1.35 | loss | 23ef0c6a |
| rot-d11-p0.01 | one_shot |  |  | memory | stim | 50 MiB / 50 MiB | 37 MiB / 37 MiB | 1.35 | loss | 23ef0c6a |
| rot-d11-p0.01 | one_shot_again |  |  | memory | stim | 50 MiB / 50 MiB | 37 MiB / 37 MiB | 1.35 | loss | 23ef0c6a |
| rot-d11-biased | one_shot_again |  |  | memory | stim | 49 MiB / 50 MiB | 37 MiB / 37 MiB | 1.35 | loss | 23ef0c6a |
| rot-d11 | one_shot |  |  | memory | stim | 49 MiB / 49 MiB | 37 MiB / 37 MiB | 1.35 | loss | 23ef0c6a |
| rot-d11 | one_shot_again |  |  | memory | stim | 49 MiB / 49 MiB | 37 MiB / 37 MiB | 1.35 | loss | 23ef0c6a |
| rep-d9 | one_shot |  |  | memory | stim | 47 MiB / 47 MiB | 35 MiB / 35 MiB | 1.35 | loss | 23ef0c6a |
| rep-d9 | one_shot_again |  |  | memory | stim | 47 MiB / 47 MiB | 35 MiB / 35 MiB | 1.35 | loss | 23ef0c6a |
| rot-d3 | one_shot |  |  | memory | stim | 47 MiB / 47 MiB | 35 MiB / 35 MiB | 1.34 | loss | 23ef0c6a |
| rot-d5 | one_shot_again |  |  | memory | stim | 47 MiB / 47 MiB | 35 MiB / 35 MiB | 1.34 | loss | 23ef0c6a |
| rot-d3 | one_shot_again |  |  | memory | stim | 47 MiB / 47 MiB | 35 MiB / 35 MiB | 1.34 | loss | 23ef0c6a |
| rot-d5 | one_shot |  |  | memory | stim | 47 MiB / 47 MiB | 35 MiB / 35 MiB | 1.34 | loss | 23ef0c6a |
| rot-d5 | measure_sample | 1024 | default | memory | stim | 47 MiB / 47 MiB | 35 MiB / 35 MiB | 1.34 | loss | 0a29098e |
| rot-d5 | frame_sample | 1 | packed | memory | stim | 47 MiB / 47 MiB | 35 MiB / 35 MiB | 1.34 | loss | 0a29098e |
| rot-d5 | measure_sample | 1024 | packed | memory | stim | 47 MiB / 47 MiB | 35 MiB / 35 MiB | 1.34 | loss | 0a29098e |
| rot-d5 | frame_sample | 1 | default | memory | stim | 47 MiB / 47 MiB | 35 MiB / 35 MiB | 1.34 | loss | 0a29098e |
| rot-d5 | frame_setup |  |  | memory | stim | 47 MiB / 47 MiB | 35 MiB / 35 MiB | 1.34 | loss | 0a29098e |
| rot-d5 | measure_sample | 1 | packed | memory | stim | 47 MiB / 47 MiB | 35 MiB / 35 MiB | 1.33 | loss | 0a29098e |
| fresh-rot-d11 | one_shot_again |  |  | memory | stim | 50 MiB / 51 MiB | 38 MiB / 38 MiB | 1.33 | loss | 23ef0c6a |
| rep-d9 | frame_setup |  |  | memory | stim | 46 MiB / 47 MiB | 35 MiB / 35 MiB | 1.33 | loss | 0a29098e |
| rot-d5 | measure_sample | 1 | default | memory | stim | 47 MiB / 47 MiB | 35 MiB / 35 MiB | 1.33 | loss | 0a29098e |
| rep-d9 | frame_sample | 1 | packed | memory | stim | 46 MiB / 46 MiB | 35 MiB / 35 MiB | 1.33 | loss | 0a29098e |
| rep-d9 | frame_sample | 1 | default | memory | stim | 46 MiB / 46 MiB | 35 MiB / 35 MiB | 1.33 | loss | 0a29098e |
| fresh-rot-d11 | one_shot |  |  | memory | stim | 50 MiB / 51 MiB | 38 MiB / 38 MiB | 1.33 | loss | 23ef0c6a |
| rep-d9 | measure_sample | 1024 | default | memory | stim | 47 MiB / 47 MiB | 35 MiB / 35 MiB | 1.33 | loss | 0a29098e |
| rep-d9 | measure_sample | 1024 | packed | memory | stim | 46 MiB / 46 MiB | 35 MiB / 35 MiB | 1.32 | loss | 0a29098e |
| rep-d9 | measure_sample | 1 | default | memory | stim | 46 MiB / 46 MiB | 35 MiB / 35 MiB | 1.32 | loss | 0a29098e |
| rep-d9 | measure_sample | 1 | packed | memory | stim | 46 MiB / 46 MiB | 35 MiB / 35 MiB | 1.32 | loss | 0a29098e |
| rot-d3 | measure_sample | 1024 | default | memory | stim | 46 MiB / 46 MiB | 35 MiB / 35 MiB | 1.32 | loss | 0a29098e |
| rot-d3 | frame_sample | 1 | default | memory | stim | 46 MiB / 46 MiB | 35 MiB / 35 MiB | 1.32 | loss | 0a29098e |
| rot-d3 | frame_setup |  |  | memory | stim | 46 MiB / 46 MiB | 35 MiB / 35 MiB | 1.32 | loss | 0a29098e |
| rep-d81 | one_shot_again |  |  | memory | stim | 57 MiB / 57 MiB | 43 MiB / 43 MiB | 1.32 | loss | 23ef0c6a |
| rot-d3 | measure_sample | 1024 | packed | memory | stim | 46 MiB / 46 MiB | 35 MiB / 35 MiB | 1.32 | loss | 0a29098e |
| rot-d5-r1000 | one_shot_again |  |  | memory | stim | 95 MiB / 95 MiB | 72 MiB / 72 MiB | 1.32 | loss | 23ef0c6a |
| rot-d3 | frame_sample | 1 | packed | memory | stim | 46 MiB / 46 MiB | 35 MiB / 35 MiB | 1.32 | loss | 0a29098e |
| rot-d3 | measure_sample | 1 | packed | memory | stim | 46 MiB / 46 MiB | 35 MiB / 35 MiB | 1.32 | loss | 0a29098e |
| rot-d3 | measure_sample | 1 | default | memory | stim | 46 MiB / 46 MiB | 35 MiB / 35 MiB | 1.31 | loss | 0a29098e |
| rot-d21 | one_shot_again |  |  | memory | stim | 64 MiB / 64 MiB | 49 MiB / 49 MiB | 1.31 | loss | 23ef0c6a |
| rot-d3-r5000 | one_shot_again |  |  | memory | stim | 157 MiB / 157 MiB | 123 MiB / 123 MiB | 1.28 | loss | 23ef0c6a |
| rot-d11-p0.01 | dem_setup |  |  | memory | stim | 59 MiB / 59 MiB | 46 MiB / 46 MiB | 1.28 | loss | 23ef0c6a |
| rep-d9 | build |  |  | memory | stim | 44 MiB / 44 MiB | 35 MiB / 35 MiB | 1.28 | loss | 23ef0c6a |
| fresh-rot-d5 | build |  |  | memory | stim | 44 MiB / 44 MiB | 35 MiB / 35 MiB | 1.28 | loss | 23ef0c6a |
| rot-d11-biased | build |  |  | memory | stim | 46 MiB / 46 MiB | 36 MiB / 36 MiB | 1.28 | loss | 23ef0c6a |
| rot-d5 | build |  |  | memory | stim | 44 MiB / 44 MiB | 35 MiB / 35 MiB | 1.28 | loss | 23ef0c6a |
| rot-d11-p0.01 | build |  |  | memory | stim | 46 MiB / 46 MiB | 36 MiB / 36 MiB | 1.28 | loss | 23ef0c6a |
| rot-d11 | dem_setup |  |  | memory | stim | 59 MiB / 59 MiB | 46 MiB / 46 MiB | 1.28 | loss | 23ef0c6a |
| fresh-rot-d11 | build |  |  | memory | stim | 46 MiB / 46 MiB | 36 MiB / 36 MiB | 1.27 | loss | 23ef0c6a |
| rot-d11 | build |  |  | memory | stim | 46 MiB / 46 MiB | 36 MiB / 36 MiB | 1.27 | loss | 23ef0c6a |
| rot-d3 | build |  |  | memory | stim | 44 MiB / 44 MiB | 35 MiB / 35 MiB | 1.27 | loss | 23ef0c6a |
| rep-d9 | dem |  |  | memory | xtim | 49 MiB / 49 MiB | 39 MiB / 39 MiB | 1.25 | loss | 23ef0c6a |
| rot-d3 | dem |  |  | memory | xtim | 48 MiB / 48 MiB | 38 MiB / 38 MiB | 1.25 | loss | 23ef0c6a |
| rot-d5 | dem |  |  | memory | xtim | 49 MiB / 49 MiB | 39 MiB / 39 MiB | 1.24 | loss | 23ef0c6a |
| rep-d9 | dem_setup |  |  | memory | xtim | 49 MiB / 49 MiB | 40 MiB / 40 MiB | 1.23 | loss | 23ef0c6a |
| rot-d3 | dem_setup |  |  | memory | xtim | 48 MiB / 49 MiB | 39 MiB / 39 MiB | 1.23 | loss | 23ef0c6a |
| rep-d81 | build |  |  | memory | stim | 50 MiB / 50 MiB | 41 MiB / 41 MiB | 1.23 | loss | 23ef0c6a |
| rot-d5 | dem_setup |  |  | memory | xtim | 49 MiB / 49 MiB | 40 MiB / 40 MiB | 1.23 | loss | 23ef0c6a |
| rot-d3 | measure_sample | 65536 | packed | memory | stim | 47 MiB / 47 MiB | 39 MiB / 39 MiB | 1.22 | loss | 0a29098e |
| rep-d9 | build |  |  | memory | xtim | 44 MiB / 44 MiB | 36 MiB / 36 MiB | 1.22 | loss | 23ef0c6a |
| rot-d3 | build |  |  | memory | xtim | 44 MiB / 44 MiB | 36 MiB / 36 MiB | 1.22 | loss | 23ef0c6a |
| fresh-rot-d5 | build |  |  | memory | xtim | 44 MiB / 44 MiB | 37 MiB / 37 MiB | 1.22 | loss | 23ef0c6a |
| rot-d5 | build |  |  | memory | xtim | 44 MiB / 44 MiB | 36 MiB / 36 MiB | 1.21 | loss | 23ef0c6a |
| rep-d9 | dem_sample | 65536 | packed | memory | xtim | 48 MiB / 48 MiB | 40 MiB / 40 MiB | 1.20 | loss | 0a29098e |
| rot-d3 | dem_sample | 65536 | packed | memory | xtim | 47 MiB / 47 MiB | 40 MiB / 40 MiB | 1.20 | loss | 0a29098e |
| rot-d5 | dem_sample | 65536 | packed | memory | xtim | 49 MiB / 49 MiB | 41 MiB / 41 MiB | 1.19 | loss | 0a29098e |
| rep-d9 | frame_sample | 65536 | packed | memory | stim | 48 MiB / 48 MiB | 40 MiB / 40 MiB | 1.18 | loss | 0a29098e |
| rot-d3 | frame_sample | 65536 | packed | memory | stim | 47 MiB / 47 MiB | 40 MiB / 40 MiB | 1.17 | loss | 0a29098e |
| rot-d21 | build |  |  | memory | stim | 54 MiB / 54 MiB | 46 MiB / 46 MiB | 1.17 | loss | 23ef0c6a |
| rot-d3 | frame_sample | 65536 | default | memory | stim | 48 MiB / 48 MiB | 41 MiB / 41 MiB | 1.17 | loss | 0a29098e |
| rep-d9 | frame_sample | 65536 | default | memory | stim | 52 MiB / 52 MiB | 45 MiB / 45 MiB | 1.16 | loss | 0a29098e |
| rot-d3 | frame_sample | 65536 | packed | memory | xtim | 47 MiB / 47 MiB | 40 MiB / 40 MiB | 1.16 | loss | 0a29098e |
| rot-d5-r1000 | build |  |  | memory | stim | 73 MiB / 73 MiB | 63 MiB / 63 MiB | 1.16 | loss | 23ef0c6a |
| rot-d3 | frame_sample | 1024 | packed | memory | xtim | 47 MiB / 47 MiB | 40 MiB / 40 MiB | 1.16 | loss | 0a29098e |
| rep-d9 | frame_sample | 65536 | packed | memory | xtim | 48 MiB / 48 MiB | 41 MiB / 41 MiB | 1.16 | loss | 0a29098e |
| rot-d3 | frame_sample | 1 | packed | memory | xtim | 46 MiB / 46 MiB | 40 MiB / 40 MiB | 1.15 | loss | 0a29098e |
| rep-d9 | frame_sample | 1024 | packed | memory | xtim | 47 MiB / 47 MiB | 41 MiB / 41 MiB | 1.15 | loss | 0a29098e |
| rep-d9 | frame_sample | 1 | packed | memory | xtim | 46 MiB / 46 MiB | 40 MiB / 41 MiB | 1.15 | loss | 0a29098e |
| rot-d21 | dem_sample | 65536 | packed | memory | xtim | 198 MiB / 198 MiB | 175 MiB / 175 MiB | 1.13 | loss | 0a29098e |
| rot-d5 | frame_sample | 65536 | packed | memory | stim | 49 MiB / 48 MiB | 43 MiB / 43 MiB | 1.13 | loss | 0a29098e |
| rot-d11-p0.01 | build |  |  | memory | xtim | 46 MiB / 46 MiB | 41 MiB / 41 MiB | 1.13 | loss | 23ef0c6a |
| rot-d11-biased | build |  |  | memory | xtim | 46 MiB / 46 MiB | 41 MiB / 41 MiB | 1.13 | loss | 23ef0c6a |
| rot-d5-r1000 | read |  |  | memory | stim | 89 MiB / 88 MiB | 79 MiB / 79 MiB | 1.13 | loss | 23ef0c6a |
| rep-d9 | decoder_setup |  |  | memory | pymatching | 84 MiB / 84 MiB | 75 MiB / 75 MiB | 1.13 | loss | 23ef0c6a |
| rot-d11 | build |  |  | memory | xtim | 46 MiB / 46 MiB | 41 MiB / 41 MiB | 1.13 | loss | 23ef0c6a |
| fresh-rot-d11 | build |  |  | memory | xtim | 46 MiB / 46 MiB | 41 MiB / 41 MiB | 1.13 | loss | 23ef0c6a |
| rot-d3 | decoder_setup |  |  | memory | pymatching | 83 MiB / 83 MiB | 74 MiB / 74 MiB | 1.12 | loss | 23ef0c6a |
| rot-d5 | frame_sample | 65536 | packed | memory | xtim | 49 MiB / 48 MiB | 43 MiB / 43 MiB | 1.12 | loss | 0a29098e |
| rot-d5 | decoder_setup |  |  | memory | pymatching | 84 MiB / 84 MiB | 75 MiB / 75 MiB | 1.12 | loss | 23ef0c6a |
| rot-d5 | frame_sample | 1 | packed | memory | xtim | 47 MiB / 47 MiB | 42 MiB / 42 MiB | 1.12 | loss | 0a29098e |
| rot-d5 | frame_sample | 1024 | packed | memory | xtim | 47 MiB / 47 MiB | 43 MiB / 43 MiB | 1.12 | loss | 0a29098e |
| rot-d5 | frame_sample | 65536 | default | memory | stim | 55 MiB / 55 MiB | 49 MiB / 49 MiB | 1.12 | loss | 0a29098e |
| rot-d11-p0.01 | dem |  |  | memory | xtim | 58 MiB / 58 MiB | 53 MiB / 53 MiB | 1.11 | loss | 23ef0c6a |
| rot-d11 | dem |  |  | memory | xtim | 58 MiB / 58 MiB | 53 MiB / 53 MiB | 1.10 | loss | 23ef0c6a |
| rot-d11-p0.01 | dem_setup |  |  | memory | xtim | 59 MiB / 59 MiB | 54 MiB / 54 MiB | 1.10 | loss | 23ef0c6a |
| rot-d11 | dem_setup |  |  | memory | xtim | 59 MiB / 59 MiB | 54 MiB / 54 MiB | 1.09 | loss | 23ef0c6a |
| rot-d3-r5000 | build |  |  | memory | stim | 112 MiB / 112 MiB | 103 MiB / 103 MiB | 1.09 | loss | 23ef0c6a |
| rot-d11 | dem_sample | 1024 | packed | memory | xtim | 58 MiB / 58 MiB | 54 MiB / 54 MiB | 1.09 | loss | 0a29098e |
| rot-d11 | dem_sample | 65536 | packed | memory | xtim | 70 MiB / 70 MiB | 64 MiB / 64 MiB | 1.09 | loss | 0a29098e |
| rep-d81 | dem |  |  | memory | xtim | 80 MiB / 80 MiB | 74 MiB / 74 MiB | 1.08 | loss | 23ef0c6a |
| rep-d81 | dem_setup |  |  | memory | xtim | 80 MiB / 80 MiB | 74 MiB / 74 MiB | 1.08 | loss | 23ef0c6a |
| rep-d81 | dem_sample | 1024 | packed | memory | xtim | 80 MiB / 80 MiB | 74 MiB / 74 MiB | 1.08 | loss | 0a29098e |
| rot-d3-r5000 | read |  |  | memory | stim | 153 MiB / 153 MiB | 143 MiB / 143 MiB | 1.07 | loss | 23ef0c6a |
| rep-d81 | dem_sample | 65536 | packed | memory | xtim | 133 MiB / 133 MiB | 125 MiB / 125 MiB | 1.07 | loss | 0a29098e |
| rot-d11-p0.01 | decoder_setup |  |  | memory | pymatching | 94 MiB / 94 MiB | 89 MiB / 89 MiB | 1.06 | loss | 23ef0c6a |
| rot-d11 | decoder_setup |  |  | memory | pymatching | 94 MiB / 94 MiB | 89 MiB / 89 MiB | 1.06 | loss | 23ef0c6a |
| rot-d5-r1000 | decode | 65536 |  | memory | pymatching | 5,174 MiB / 5,175 MiB | 5,171 MiB / 5,171 MiB | 1.00 | tie | 23ef0c6a |
| rot-d5-r1000 | dem_setup |  |  | memory | stim | 228 MiB / 228 MiB | 229 MiB / 229 MiB | 1.00 | tie | 23ef0c6a |
| rot-d11-biased | decode | 1048576 |  | memory | pymatching | 3,407 MiB / 3,408 MiB | 3,420 MiB / 3,420 MiB | 1.00 | tie | 23ef0c6a |
| rot-d11 | decode | 1048576 |  | memory | pymatching | 4,653 MiB / 4,653 MiB | 4,673 MiB / 4,673 MiB | 1.00 | tie | 23ef0c6a |
| rot-d21 | decode | 65536 |  | memory | pymatching | 2,299 MiB / 2,299 MiB | 2,315 MiB / 2,315 MiB | 0.99 | tie | 23ef0c6a |
| rot-d3-r5000 | decode | 1024 |  | memory | pymatching | 494 MiB / 494 MiB | 495 MiB / 516 MiB | 0.98 | tie | 23ef0c6a |
| rot-d21 | dem_setup |  |  | memory | stim | 121 MiB / 121 MiB | 124 MiB / 124 MiB | 0.97 | tie | 23ef0c6a |
| rot-d3-r5000 | dem_setup |  |  | memory | stim | 314 MiB / 314 MiB | 323 MiB / 324 MiB | 0.97 | tie | 23ef0c6a |

## W15: rows without a time for one tool (14)

| circuit | step | batch | output | mode | against | sdim | other | factor | verdict | sdim commit |
|---|---|---:|---|---|---|---:|---:|---:|---|---|
| rep-d81 | dem_sample | 1048576 | default | warm | stim | - / - | 51,704.9 ns / 50,132.6 ns | - | failed (too large: 6.9 GB, over 2.0 GB, packed output runs here) | 0a29098e |
| rep-d81 | dem_sample | 1048576 | default | warm | xtim | - / - | 698.6 ns / 700.8 ns | - | failed (too large: 6.9 GB, over 2.0 GB, packed output runs here) | 0a29098e |
| rep-d81 | frame_sample | 1048576 | default | warm | stim | - / - | 50,359.0 ns / 49,180.7 ns | - | failed (too large: 6.9 GB, over 2.0 GB, packed output runs here) | 0a29098e |
| rep-d81 | frame_sample | 1048576 | default | warm | xtim | - / - | 1,167.4 ns / 1,162.4 ns | - | failed (too large: 6.9 GB, over 2.0 GB, packed output runs here) | 0a29098e |
| rep-d81 | measure_sample | 1048576 | default | warm | stim | - / - | 48,519.6 ns / 50,244.3 ns | - | failed (too large: 6.9 GB, over 2.0 GB, packed output runs here) | 0a29098e |
| rot-d21 | dem_sample | 1048576 | default | warm | xtim | - / - | 2,128.2 ns / 2,141.5 ns | - | failed (too large: 9.7 GB, over 2.0 GB, packed output runs here) | 0a29098e |
| rot-d21 | frame_sample | 1048576 | default | warm | xtim | - / - | 4,228.2 ns / 4,475.1 ns | - | failed (too large: 9.7 GB, over 2.0 GB, packed output runs here) | 0a29098e |
| rot-d3-r5000 | dem_sample | 65536 | default | warm | stim | - / - | 469,748.6 ns / 476,344.0 ns | - | failed (too large: 2.6 GB, over 2.0 GB, packed output runs here) | 0a29098e |
| rot-d3-r5000 | dem_sample | 65536 | default | warm | xtim | - / - | 9,661.4 ns / 9,488.8 ns | - | failed (too large: 2.6 GB, over 2.0 GB, packed output runs here) | 0a29098e |
| rot-d3-r5000 | frame_sample | 65536 | default | warm | stim | - / - | 476,343.5 ns / 472,182.8 ns | - | failed (too large: 2.6 GB, over 2.0 GB, packed output runs here) | 0a29098e |
| rot-d3-r5000 | frame_sample | 65536 | default | warm | xtim | - / - | 24,796.9 ns / 25,928.6 ns | - | failed (too large: 2.6 GB, over 2.0 GB, packed output runs here) | 0a29098e |
| rot-d3-r5000 | measure_sample | 65536 | default | warm | stim | - / - | 447,752.2 ns / 497,770.5 ns | - | failed (too large: 2.6 GB, over 2.0 GB, packed output runs here) | 0a29098e |
| rot-d21 | frame_sample | 1048576 | default | warm | stim | - / - | 203,583.4 ns / 198,947.8 ns | - | failed (too large: 9.7 GB, over 2.0 GB, packed output runs here) | 9ad9dcda |
| rot-d21 | measure_sample | 1048576 | default | warm | stim | - / - | 207,207.7 ns / 207,971.1 ns | - | failed (too large: 10.2 GB, over 2.0 GB, packed output runs here) | 9ad9dcda |

## No group: no group (1)

| circuit | step | batch | output | mode | against | sdim | other | factor | verdict | sdim commit |
|---|---|---:|---|---|---|---:|---:|---:|---|---|
| rot-d3 | dem |  |  | first | stim | 0.68 ms / 0.337 ms | 0.688 ms / 0.682 ms | 0.74 | tie | 23ef0c6a |
