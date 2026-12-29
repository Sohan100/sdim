# Every test sdim does not win

768 of 2557 rows are not won. Factors are sdim over the other, so above 1 sdim is slower or larger.

| group | what it is | loss | tie | no time |
|---|---|---:|---:|---:|
| W1 | first detector samples of a new circuit | 61 | 6 | 0 |
| W2 | measurement samples | 52 | 0 | 0 |
| W3 | DEM sampler set-up and first shot | 12 | 0 | 0 |
| W4 | building a circuit | 6 | 0 | 0 |
| W5 | detector samples from a DEM sampler, and from a frame sampler that exists | 16 | 9 | 0 |
| W6 | decoder set-up, decoding, and the small decoding script | 7 | 1 | 0 |
| W7 | reading text with REPEAT, and the error model from it | 7 | 0 | 0 |
| W8 | one noiseless shot on the tableau | 9 | 1 | 0 |
| W12 | peak memory that the call adds | 28 | 0 | 0 |
| W13 | peak memory that is only loaded | 467 | 27 | 0 |
| W15 | rows without a time for one tool | 0 | 0 | 18 |
| none | no group | 35 | 6 | 0 |

## W1: first detector samples of a new circuit (67)

| circuit | step | batch | output | mode | against | sdim | other | factor | verdict | sdim commit |
|---|---|---:|---|---|---|---:|---:|---:|---|---|
| rep-d9 | frame_sample | 1024 | default | first | xtim | 9,210.2 ns / 8,965.0 ns | 262.1 ns / 268.7 ns | 34.25 | loss | 3def83e3 |
| rep-d9 | frame_sample | 1024 | packed | first | xtim | 8,926.9 ns / 8,993.0 ns | 262.1 ns / 268.7 ns | 33.77 | loss | 3def83e3 |
| rot-d3 | frame_sample | 1024 | default | first | xtim | 9,048.5 ns / 9,093.7 ns | 299.5 ns / 304.1 ns | 30.06 | loss | 3def83e3 |
| rot-d3 | frame_sample | 1024 | packed | first | xtim | 9,030.8 ns / 8,985.8 ns | 299.5 ns / 304.1 ns | 29.85 | loss | 3def83e3 |
| rot-d5 | frame_sample | 1024 | default | first | xtim | 9,046.8 ns / 9,045.7 ns | 320.9 ns / 311.0 ns | 28.64 | loss | 3def83e3 |
| rot-d5 | frame_sample | 1024 | packed | first | xtim | 8,990.5 ns / 8,965.9 ns | 320.9 ns / 311.0 ns | 28.42 | loss | 3def83e3 |
| fresh-rot-d5 | frame_sample | 1024 | default | first | xtim | 9,347.3 ns / 9,535.8 ns | 350.6 ns / 377.4 ns | 25.96 | loss | 3def83e3 |
| fresh-rot-d5 | frame_sample | 1024 | packed | first | xtim | 9,481.5 ns / 9,353.5 ns | 350.6 ns / 377.4 ns | 25.91 | loss | 3def83e3 |
| rot-d3 | frame_sample | 1024 | default | first | stim | 9,048.5 ns / 9,093.7 ns | 897.6 ns / 898.9 ns | 10.10 | loss | 3def83e3 |
| rot-d3 | frame_sample | 1024 | packed | first | stim | 9,030.8 ns / 8,985.8 ns | 906.0 ns / 898.9 ns | 9.98 | loss | 3def83e3 |
| rep-d9 | frame_sample | 1024 | default | first | stim | 9,210.2 ns / 8,965.0 ns | 1,065.8 ns / 1,057.4 ns | 8.56 | loss | 3def83e3 |
| rep-d9 | frame_sample | 1024 | packed | first | stim | 8,926.9 ns / 8,993.0 ns | 1,071.6 ns / 1,067.8 ns | 8.38 | loss | 3def83e3 |
| fresh-rot-d5 | frame_sample | 1024 | default | first | stim | 9,347.3 ns / 9,535.8 ns | 1,276.7 ns / 1,228.0 ns | 7.54 | loss | 3def83e3 |
| rot-d5 | frame_sample | 1024 | default | first | stim | 9,046.8 ns / 9,045.7 ns | 1,202.3 ns / 1,202.1 ns | 7.52 | loss | 3def83e3 |
| fresh-rot-d5 | frame_sample | 1024 | packed | first | stim | 9,481.5 ns / 9,353.5 ns | 1,280.9 ns / 1,228.0 ns | 7.51 | loss | 3def83e3 |
| rot-d11 | frame_sample | 1024 | default | first | xtim | 10,432.5 ns / 10,411.6 ns | 1,397.3 ns / 1,390.7 ns | 7.48 | loss | 3def83e3 |
| rot-d5 | frame_sample | 1024 | packed | first | stim | 8,990.5 ns / 8,965.9 ns | 1,202.9 ns / 1,208.7 ns | 7.45 | loss | 3def83e3 |
| rot-d11 | frame_sample | 1024 | packed | first | xtim | 9,894.9 ns / 9,910.9 ns | 1,397.3 ns / 1,390.7 ns | 7.10 | loss | 3def83e3 |
| fresh-rot-d11 | frame_sample | 1024 | default | first | xtim | 10,598.2 ns / 10,517.2 ns | 1,535.4 ns / 1,524.8 ns | 6.90 | loss | 3def83e3 |
| fresh-rot-d11 | frame_sample | 1024 | packed | first | xtim | 10,101.6 ns / 10,228.7 ns | 1,535.4 ns / 1,524.8 ns | 6.64 | loss | 3def83e3 |
| rot-d11-biased | frame_sample | 1024 | default | first | xtim | 11,087.3 ns / 11,056.2 ns | 1,970.7 ns / 1,975.3 ns | 5.61 | loss | 3def83e3 |
| rot-d3 | frame_sample | 65536 | default | first | xtim | 160.7 ns / 159.9 ns | 28.6 ns / 28.7 ns | 5.59 | loss | 3def83e3 |
| rot-d11-biased | frame_sample | 1024 | packed | first | xtim | 10,538.2 ns / 10,559.3 ns | 1,970.7 ns / 1,975.3 ns | 5.35 | loss | 3def83e3 |
| rot-d3 | frame_sample | 65536 | packed | first | xtim | 150.0 ns / 150.3 ns | 28.6 ns / 28.7 ns | 5.24 | loss | 3def83e3 |
| rep-d9 | frame_sample | 65536 | default | first | xtim | 172.2 ns / 162.1 ns | 37.6 ns / 37.9 ns | 4.43 | loss | 3def83e3 |
| rep-d9 | frame_sample | 65536 | packed | first | xtim | 155.4 ns / 155.7 ns | 37.6 ns / 37.9 ns | 4.12 | loss | 3def83e3 |
| rep-d81 | frame_sample | 1024 | default | first | xtim | 12,903.8 ns / 12,950.2 ns | 3,238.2 ns / 3,266.2 ns | 3.97 | loss | 3def83e3 |
| rep-d81 | frame_sample | 1024 | packed | first | xtim | 11,449.6 ns / 11,450.4 ns | 3,238.2 ns / 3,266.2 ns | 3.52 | loss | 3def83e3 |
| rot-d5 | frame_sample | 65536 | default | first | xtim | 180.7 ns / 182.4 ns | 57.9 ns / 58.2 ns | 3.13 | loss | 3def83e3 |
| rot-d5 | frame_sample | 65536 | packed | first | xtim | 169.7 ns / 169.4 ns | 57.9 ns / 58.2 ns | 2.92 | loss | 3def83e3 |
| fresh-rot-d5 | frame_sample | 65536 | default | first | xtim | 202.6 ns / 191.1 ns | 68.0 ns / 67.3 ns | 2.91 | loss | 3def83e3 |
| fresh-rot-d5 | frame_sample | 65536 | packed | first | xtim | 180.3 ns / 180.5 ns | 68.0 ns / 67.3 ns | 2.67 | loss | 3def83e3 |
| rot-d11 | frame_sample | 1024 | default | first | stim | 10,432.5 ns / 10,411.6 ns | 5,012.4 ns / 5,026.8 ns | 2.08 | loss | 3def83e3 |
| fresh-rot-d11 | frame_sample | 1024 | default | first | stim | 10,598.2 ns / 10,517.2 ns | 5,209.5 ns / 5,209.5 ns | 2.03 | loss | 3def83e3 |
| rot-d3 | frame_setup |  |  | warm | stim | 0.0232 ms / 0.0237 ms | 0.0116 ms / 0.0116 ms | 2.02 | loss | 3def83e3 |
| rot-d11 | frame_sample | 1024 | packed | first | stim | 9,894.9 ns / 9,910.9 ns | 5,012.4 ns / 5,026.8 ns | 1.97 | loss | 3def83e3 |
| fresh-rot-d11 | frame_sample | 1024 | packed | first | stim | 10,101.6 ns / 10,228.7 ns | 5,209.5 ns / 5,209.5 ns | 1.95 | loss | 3def83e3 |
| rep-d9 | frame_setup |  |  | warm | stim | 0.0314 ms / 0.0318 ms | 0.0164 ms / 0.0166 ms | 1.91 | loss | 3def83e3 |
| rot-d21 | frame_sample | 1024 | default | first | xtim | 16,741.7 ns / 16,482.8 ns | 9,398.8 ns / 9,502.5 ns | 1.76 | loss | 3def83e3 |
| rot-d21 | frame_sample | 1024 | packed | first | xtim | 15,744.2 ns / 15,393.9 ns | 9,398.8 ns / 9,502.5 ns | 1.65 | loss | 3def83e3 |
| rot-d3 | frame_sample | 1 | default | first | xtim | 273,827.9 ns / 288,185.9 ns | 170,549.1 ns / 186,839.8 ns | 1.57 | loss | 3def83e3 |
| fresh-rot-d5 | frame_setup |  |  | warm | stim | 0.0361 ms / 0.0334 ms | 0.0231 ms / 0.0226 ms | 1.52 | loss | 3def83e3 |
| rot-d5 | frame_setup |  |  | warm | stim | 0.0363 ms / 0.0352 ms | 0.0223 ms / 0.0253 ms | 1.51 | loss | 3def83e3 |
| rep-d9 | frame_sample | 1 | default | first | xtim | 279,428.0 ns / 274,870.1 ns | 181,600.0 ns / 189,075.0 ns | 1.50 | loss | 3def83e3 |
| rot-d11-biased | frame_sample | 1024 | default | first | stim | 11,087.3 ns / 11,056.2 ns | 7,461.3 ns / 7,450.9 ns | 1.48 | loss | 3def83e3 |
| rot-d3 | frame_sample | 1 | packed | first | xtim | 267,736.1 ns / 258,047.8 ns | 170,549.1 ns / 186,839.8 ns | 1.48 | loss | 3def83e3 |
| rep-d9 | frame_sample | 1 | packed | first | xtim | 260,432.0 ns / 270,270.0 ns | 181,600.0 ns / 189,075.0 ns | 1.43 | loss | 3def83e3 |
| rot-d11-biased | frame_sample | 1024 | packed | first | stim | 10,538.2 ns / 10,559.3 ns | 7,461.3 ns / 7,450.9 ns | 1.41 | loss | 3def83e3 |
| rot-d5-r1000 | frame_sample | 1024 | default | first | xtim | 30,101.5 ns / 30,896.9 ns | 22,373.0 ns / 22,686.3 ns | 1.35 | loss | 3def83e3 |
| rot-d5-r1000 | frame_sample | 1024 | packed | first | xtim | 29,900.0 ns / 29,773.2 ns | 22,373.0 ns / 22,686.3 ns | 1.32 | loss | 3def83e3 |
| rot-d11-p0.01 | frame_sample | 1024 | default | first | stim | 11,224.4 ns / 11,129.1 ns | 8,826.6 ns / 8,507.5 ns | 1.29 | loss | 3def83e3 |
| rot-d5 | frame_sample | 1 | packed | first | xtim | 282,805.9 ns / 279,028.0 ns | 219,133.0 ns / 221,347.0 ns | 1.28 | loss | 3def83e3 |
| rot-d3-r5000 | frame_sample | 1024 | default | first | xtim | 49,928.7 ns / 49,987.0 ns | 40,396.5 ns / 39,519.3 ns | 1.25 | loss | 3def83e3 |
| rot-d11-p0.01 | frame_sample | 1024 | packed | first | stim | 10,911.1 ns / 10,755.8 ns | 8,826.6 ns / 8,507.5 ns | 1.25 | loss | 3def83e3 |
| rot-d5 | frame_sample | 1 | default | first | xtim | 275,231.0 ns / 271,022.1 ns | 219,133.0 ns / 221,347.0 ns | 1.24 | loss | 3def83e3 |
| rep-d81 | frame_sample | 65536 | default | first | xtim | 1,236.5 ns / 1,245.2 ns | 1,000.6 ns / 1,002.1 ns | 1.24 | loss | 3def83e3 |
| rot-d3-r5000 | frame_sample | 1024 | packed | first | xtim | 47,253.4 ns / 46,021.2 ns | 40,396.5 ns / 39,519.3 ns | 1.17 | loss | 3def83e3 |
| rep-d9 | frame_sample | 64 | default | first | xtim | 4,521.2 ns / 4,444.5 ns | 3,861.0 ns / 4,145.3 ns | 1.12 | loss | 3def83e3 |
| rot-d11-p0.01 | frame_sample | 1024 | default | first | xtim | 11,224.4 ns / 11,129.1 ns | 9,978.1 ns / 10,140.6 ns | 1.11 | loss | 3def83e3 |
| rep-d9 | frame_sample | 64 | packed | first | xtim | 4,435.9 ns / 4,246.0 ns | 3,861.0 ns / 4,145.3 ns | 1.09 | tie | 3def83e3 |
| rot-d11-p0.01 | frame_sample | 1024 | packed | first | xtim | 10,911.1 ns / 10,755.8 ns | 9,978.1 ns / 10,140.6 ns | 1.08 | loss | 3def83e3 |
| rot-d11-p0.01 | frame_setup |  |  | warm | stim | 0.157 ms / 0.154 ms | 0.157 ms / 0.141 ms | 1.05 | tie | 3def83e3 |
| rot-d3 | frame_sample | 65536 | default | first | stim | 160.7 ns / 159.9 ns | 153.1 ns / 154.3 ns | 1.04 | loss | 3def83e3 |
| rot-d5 | frame_sample | 64 | packed | first | xtim | 4,655.2 ns / 4,555.8 ns | 4,629.7 ns / 4,484.3 ns | 1.01 | tie | 3def83e3 |
| rot-d5 | frame_sample | 64 | default | first | xtim | 4,502.0 ns / 4,483.0 ns | 4,629.7 ns / 4,484.3 ns | 0.99 | tie | 3def83e3 |
| rot-d3 | frame_sample | 64 | default | first | xtim | 4,520.6 ns / 4,450.1 ns | 4,499.1 ns / 4,612.6 ns | 0.98 | tie | 3def83e3 |
| rot-d3 | frame_sample | 65536 | packed | first | stim | 150.0 ns / 150.3 ns | 153.1 ns / 154.3 ns | 0.98 | tie | 3def83e3 |

## W2: measurement samples (52)

| circuit | step | batch | output | mode | against | sdim | other | factor | verdict | sdim commit |
|---|---|---:|---|---|---|---:|---:|---:|---|---|
| rot-d21 | measure_sample | 1 | default | first | stim | 5,788,163.0 ns / 5,555,283.0 ns | 1,721,079.0 ns / 1,713,946.0 ns | 3.30 | loss | 3def83e3 |
| rot-d21 | measure_sample | 1 | packed | first | stim | 5,558,099.8 ns / 5,597,265.0 ns | 1,721,079.0 ns / 1,713,946.0 ns | 3.25 | loss | 3def83e3 |
| fresh-rot-d11 | measure_sample | 1 | packed | first | stim | 3,046,485.8 ns / 3,013,592.0 ns | 988,286.2 ns / 973,798.1 ns | 3.09 | loss | 3def83e3 |
| fresh-rot-d11 | measure_sample | 1 | default | first | stim | 3,023,331.1 ns / 3,007,669.0 ns | 988,286.2 ns / 973,798.1 ns | 3.07 | loss | 3def83e3 |
| rot-d5-r1000 | measure_sample | 1 | default | first | stim | 10,913,962.0 ns / 11,147,188.0 ns | 3,744,402.0 ns / 3,685,647.9 ns | 2.97 | loss | 3def83e3 |
| rot-d5-r1000 | measure_sample | 1 | packed | first | stim | 11,118,703.1 ns / 11,048,608.0 ns | 3,786,002.1 ns / 3,685,647.9 ns | 2.97 | loss | 3def83e3 |
| rot-d3-r5000 | measure_sample | 1 | default | first | stim | 22,423,276.9 ns / 22,180,764.0 ns | 7,714,319.0 ns / 7,824,488.0 ns | 2.87 | loss | 3def83e3 |
| rot-d3-r5000 | measure_sample | 1 | packed | first | stim | 22,733,587.1 ns / 21,742,095.9 ns | 7,714,319.0 ns / 7,824,488.0 ns | 2.86 | loss | 3def83e3 |
| fresh-rot-d11 | measure_sample | 64 | default | first | stim | 49,997.0 ns / 49,820.9 ns | 19,268.4 ns / 19,335.9 ns | 2.59 | loss | 3def83e3 |
| fresh-rot-d11 | measure_sample | 64 | packed | first | stim | 48,234.9 ns / 48,263.7 ns | 19,268.4 ns / 19,779.2 ns | 2.47 | loss | 3def83e3 |
| rot-d11 | measure_sample | 1 | default | first | stim | 1,967,636.2 ns / 1,947,897.0 ns | 971,253.0 ns / 954,391.0 ns | 2.03 | loss | 3def83e3 |
| rot-d11-p0.01 | measure_sample | 1 | packed | first | stim | 2,006,189.0 ns / 1,965,360.0 ns | 980,029.8 ns / 982,835.2 ns | 2.02 | loss | 3def83e3 |
| rot-d11-p0.01 | measure_sample | 1 | default | first | stim | 2,004,246.0 ns / 1,946,052.1 ns | 980,029.8 ns / 982,835.2 ns | 2.01 | loss | 3def83e3 |
| rot-d11 | measure_sample | 1 | packed | first | stim | 1,958,838.2 ns / 1,970,690.9 ns | 995,027.8 ns / 973,566.9 ns | 2.00 | loss | 3def83e3 |
| rep-d81 | measure_sample | 1 | packed | first | stim | 2,597,519.9 ns / 2,598,481.0 ns | 1,304,606.0 ns / 1,302,701.9 ns | 1.99 | loss | 3def83e3 |
| rep-d81 | measure_sample | 1 | default | first | stim | 2,614,503.0 ns / 2,580,205.9 ns | 1,304,606.0 ns / 1,302,701.9 ns | 1.99 | loss | 3def83e3 |
| rot-d21 | measure_sample | 64 | default | first | stim | 104,528.5 ns / 100,819.3 ns | 54,235.9 ns / 54,878.2 ns | 1.88 | loss | 3def83e3 |
| rot-d3-r5000 | measure_sample | 64 | default | first | stim | 431,481.3 ns / 427,367.4 ns | 243,714.9 ns / 238,532.8 ns | 1.78 | loss | 3def83e3 |
| rot-d11 | measure_sample | 64 | default | first | stim | 33,419.8 ns / 34,190.8 ns | 19,059.6 ns / 19,264.5 ns | 1.76 | loss | 3def83e3 |
| fresh-rot-d5 | measure_sample | 1 | default | first | stim | 1,508,409.9 ns / 1,461,488.0 ns | 845,540.1 ns / 842,453.9 ns | 1.76 | loss | 3def83e3 |
| fresh-rot-d5 | measure_sample | 64 | default | first | stim | 24,066.3 ns / 23,857.3 ns | 13,802.5 ns / 13,662.0 ns | 1.74 | loss | 3def83e3 |
| rot-d21 | measure_sample | 64 | packed | first | stim | 95,009.7 ns / 95,451.7 ns | 54,235.9 ns / 55,155.7 ns | 1.74 | loss | 3def83e3 |
| fresh-rot-d5 | measure_sample | 1 | packed | first | stim | 1,500,994.9 ns / 1,477,499.0 ns | 845,540.1 ns / 885,608.1 ns | 1.72 | loss | 3def83e3 |
| rot-d11-p0.01 | measure_sample | 64 | default | first | stim | 39,323.0 ns / 39,417.3 ns | 22,861.3 ns / 23,106.1 ns | 1.71 | loss | 3def83e3 |
| rot-d3-r5000 | measure_sample | 64 | packed | first | stim | 414,213.9 ns / 411,339.9 ns | 243,714.9 ns / 238,532.8 ns | 1.71 | loss | 3def83e3 |
| fresh-rot-d5 | measure_sample | 64 | packed | first | stim | 23,835.0 ns / 22,958.6 ns | 13,802.5 ns / 13,735.9 ns | 1.70 | loss | 3def83e3 |
| rot-d5-r1000 | measure_sample | 64 | packed | first | stim | 213,842.2 ns / 216,956.2 ns | 127,098.4 ns / 127,655.7 ns | 1.69 | loss | 3def83e3 |
| rot-d11 | measure_sample | 64 | packed | first | stim | 31,956.9 ns / 30,997.5 ns | 19,070.2 ns / 19,264.5 ns | 1.64 | loss | 3def83e3 |
| rot-d3 | measure_sample | 1 | default | first | stim | 1,293,674.8 ns / 1,281,051.0 ns | 834,889.9 ns / 766,728.1 ns | 1.61 | loss | 3def83e3 |
| rot-d11-p0.01 | measure_sample | 64 | packed | first | stim | 37,288.8 ns / 36,896.0 ns | 23,155.6 ns / 23,106.1 ns | 1.60 | loss | 3def83e3 |
| rot-d5 | measure_sample | 1 | default | first | stim | 1,358,811.0 ns / 1,325,456.0 ns | 834,218.9 ns / 840,401.0 ns | 1.60 | loss | 3def83e3 |
| rot-d5 | measure_sample | 1 | packed | first | stim | 1,334,032.0 ns / 1,339,012.1 ns | 834,218.9 ns / 840,401.0 ns | 1.60 | loss | 3def83e3 |
| rot-d5 | measure_sample | 64 | default | first | stim | 21,430.5 ns / 21,188.5 ns | 13,545.0 ns / 13,503.2 ns | 1.58 | loss | 3def83e3 |
| rot-d5 | measure_sample | 64 | packed | first | stim | 20,971.4 ns / 21,307.7 ns | 13,545.0 ns / 13,503.2 ns | 1.56 | loss | 3def83e3 |
| rot-d3 | measure_sample | 1 | packed | first | stim | 1,310,247.0 ns / 1,269,898.8 ns | 834,889.9 ns / 861,099.9 ns | 1.52 | loss | 3def83e3 |
| rep-d9 | measure_sample | 64 | default | first | stim | 19,903.2 ns / 19,715.1 ns | 13,096.0 ns / 13,031.7 ns | 1.52 | loss | 3def83e3 |
| rot-d3 | measure_sample | 64 | default | first | stim | 20,483.7 ns / 19,817.0 ns | 13,210.5 ns / 13,399.1 ns | 1.51 | loss | 3def83e3 |
| rot-d3 | measure_sample | 64 | packed | first | stim | 20,854.1 ns / 20,062.3 ns | 13,558.2 ns / 13,596.2 ns | 1.51 | loss | 3def83e3 |
| rep-d9 | measure_sample | 1 | packed | first | stim | 1,245,301.9 ns / 1,262,635.0 ns | 832,296.0 ns / 835,962.1 ns | 1.50 | loss | 3def83e3 |
| rep-d9 | measure_sample | 1 | default | first | stim | 1,238,278.1 ns / 1,251,785.1 ns | 829,650.1 ns / 835,962.1 ns | 1.49 | loss | 3def83e3 |
| rep-d9 | measure_sample | 64 | packed | first | stim | 19,790.5 ns / 19,836.8 ns | 13,306.4 ns / 13,316.3 ns | 1.49 | loss | 3def83e3 |
| rot-d3 | measure_sample | 1024 | default | first | stim | 1,382.3 ns / 1,352.9 ns | 929.2 ns / 913.1 ns | 1.48 | loss | 3def83e3 |
| rot-d5-r1000 | measure_sample | 64 | default | first | stim | 185,497.0 ns / 191,517.5 ns | 127,098.4 ns / 127,655.7 ns | 1.48 | loss | 3def83e3 |
| rot-d3 | measure_sample | 1024 | packed | first | stim | 1,326.2 ns / 1,303.0 ns | 947.4 ns / 931.3 ns | 1.40 | loss | 3def83e3 |
| rep-d81 | measure_sample | 64 | default | first | stim | 50,621.4 ns / 50,715.6 ns | 38,318.1 ns / 38,234.5 ns | 1.32 | loss | 3def83e3 |
| rep-d9 | measure_sample | 1024 | default | first | stim | 1,384.8 ns / 1,391.7 ns | 1,057.3 ns / 1,057.6 ns | 1.31 | loss | 3def83e3 |
| fresh-rot-d5 | measure_sample | 1024 | default | first | stim | 1,689.1 ns / 1,689.1 ns | 1,330.9 ns / 1,292.5 ns | 1.29 | loss | 3def83e3 |
| rot-d5 | measure_sample | 1024 | default | first | stim | 1,567.1 ns / 1,554.0 ns | 1,256.7 ns / 1,255.6 ns | 1.24 | loss | 3def83e3 |
| fresh-rot-d5 | measure_sample | 1024 | packed | first | stim | 1,593.5 ns / 1,557.3 ns | 1,330.9 ns / 1,292.5 ns | 1.20 | loss | 3def83e3 |
| rep-d9 | measure_sample | 1024 | packed | first | stim | 1,299.1 ns / 1,230.4 ns | 1,057.3 ns / 1,057.6 ns | 1.20 | loss | 3def83e3 |
| rep-d81 | measure_sample | 64 | packed | first | stim | 45,993.1 ns / 44,970.3 ns | 38,318.1 ns / 38,234.5 ns | 1.19 | loss | 3def83e3 |
| rot-d5 | measure_sample | 1024 | packed | first | stim | 1,396.3 ns / 1,442.5 ns | 1,256.7 ns / 1,255.6 ns | 1.13 | loss | 3def83e3 |

## W3: DEM sampler set-up and first shot (12)

| circuit | step | batch | output | mode | against | sdim | other | factor | verdict | sdim commit |
|---|---|---:|---|---|---|---:|---:|---:|---|---|
| rep-d9 | dem_setup |  |  | first | xtim | 5.94 ms / 5.71 ms | 0.356 ms / 0.351 ms | 16.48 | loss | 3def83e3 |
| rot-d3 | dem_setup |  |  | first | xtim | 5.98 ms / 6.07 ms | 0.416 ms / 0.418 ms | 14.46 | loss | 3def83e3 |
| rot-d5 | dem_setup |  |  | first | xtim | 5.95 ms / 6.02 ms | 0.845 ms / 0.836 ms | 7.12 | loss | 3def83e3 |
| rot-d3 | dem_setup |  |  | first | stim | 5.98 ms / 6.07 ms | 0.852 ms / 0.879 ms | 6.96 | loss | 3def83e3 |
| rep-d9 | dem_setup |  |  | first | stim | 5.94 ms / 5.71 ms | 0.851 ms / 0.839 ms | 6.89 | loss | 3def83e3 |
| rot-d5 | dem_setup |  |  | first | stim | 5.95 ms / 6.02 ms | 1.02 ms / 1.03 ms | 5.83 | loss | 3def83e3 |
| rot-d11-biased | dem_setup |  |  | first | stim | 6.47 ms / 6.45 ms | 4.03 ms / 3.86 ms | 1.64 | loss | 3def83e3 |
| rot-d11-biased | dem_setup |  |  | first | xtim | 6.47 ms / 6.45 ms | 4.3 ms / 4.29 ms | 1.50 | loss | 3def83e3 |
| rep-d81 | dem_setup |  |  | first | stim | 6.99 ms / 6.92 ms | 4.72 ms / 4.65 ms | 1.49 | loss | 3def83e3 |
| rep-d81 | dem_setup |  |  | first | xtim | 6.99 ms / 6.92 ms | 4.87 ms / 4.8 ms | 1.44 | loss | 3def83e3 |
| rot-d11 | dem_setup |  |  | first | stim | 6.51 ms / 6.45 ms | 6.25 ms / 5.31 ms | 1.13 | loss | 3def83e3 |
| rot-d11-p0.01 | dem_setup |  |  | first | stim | 6.66 ms / 6.63 ms | 5.78 ms / 6.39 ms | 1.09 | loss | 3def83e3 |

## W4: building a circuit (6)

| circuit | step | batch | output | mode | against | sdim | other | factor | verdict | sdim commit |
|---|---|---:|---|---|---|---:|---:|---:|---|---|
| rot-d3 | build |  |  | first | stim | 0.483 ms / 0.464 ms | 0.22 ms / 0.214 ms | 2.18 | loss | 3def83e3 |
| rep-d9 | build |  |  | first | stim | 0.583 ms / 0.583 ms | 0.384 ms / 0.372 ms | 1.54 | loss | 3def83e3 |
| rot-d3 | build |  |  | first | xtim | 0.483 ms / 0.464 ms | 0.344 ms / 0.346 ms | 1.37 | loss | 3def83e3 |
| rot-d5 | build |  |  | first | stim | 0.701 ms / 0.701 ms | 0.577 ms / 0.576 ms | 1.22 | loss | 3def83e3 |
| fresh-rot-d5 | build |  |  | first | stim | 0.685 ms / 0.709 ms | 0.597 ms / 0.599 ms | 1.17 | loss | 3def83e3 |
| rep-d9 | build |  |  | first | xtim | 0.583 ms / 0.583 ms | 0.553 ms / 0.547 ms | 1.06 | loss | 3def83e3 |

## W5: detector samples from a DEM sampler, and from a frame sampler that exists (25)

| circuit | step | batch | output | mode | against | sdim | other | factor | verdict | sdim commit |
|---|---|---:|---|---|---|---:|---:|---:|---|---|
| rep-d81 | dem_sample | 1024 | default | first | xtim | 2,332.8 ns / 2,332.3 ns | 858.3 ns / 857.7 ns | 2.72 | loss | 3def83e3 |
| rot-d11 | dem_sample | 1024 | default | first | xtim | 914.7 ns / 874.2 ns | 437.1 ns / 427.2 ns | 2.07 | loss | 3def83e3 |
| rot-d11-biased | dem_sample | 1024 | default | first | xtim | 891.9 ns / 880.4 ns | 456.9 ns / 461.1 ns | 1.93 | loss | 3def83e3 |
| rep-d9 | dem_sample | 1024 | default | warm | xtim | 20.2 ns / 18.2 ns | 10.9 ns / 10.9 ns | 1.76 | loss | 3def83e3 |
| rot-d3 | dem_sample | 65536 | default | first | xtim | 18.5 ns / 18.4 ns | 11.1 ns / 10.8 ns | 1.68 | loss | 3def83e3 |
| rep-d9 | dem_sample | 65536 | default | first | xtim | 33.7 ns / 21.9 ns | 18.3 ns / 18.4 ns | 1.52 | loss | 3def83e3 |
| rep-d81 | dem_sample | 65536 | default | first | xtim | 1,067.3 ns / 1,049.7 ns | 737.1 ns / 724.0 ns | 1.45 | loss | 3def83e3 |
| rot-d21 | dem_sample | 1024 | default | first | xtim | 3,079.8 ns / 2,787.8 ns | 2,246.3 ns / 2,176.8 ns | 1.33 | loss | 3def83e3 |
| rot-d3 | frame_sample | 1 | default | warm | stim | 8,401.4 ns / 8,462.9 ns | 6,310.7 ns / 6,528.0 ns | 1.31 | loss | 3def83e3 |
| rot-d3 | frame_sample | 1 | packed | warm | stim | 8,283.2 ns / 8,344.7 ns | 6,310.7 ns / 6,568.2 ns | 1.29 | loss | 3def83e3 |
| rep-d9 | frame_sample | 1 | packed | warm | stim | 11,399.3 ns / 11,684.2 ns | 9,132.1 ns / 9,276.4 ns | 1.25 | loss | 3def83e3 |
| rep-d9 | frame_sample | 1 | default | warm | stim | 10,911.1 ns / 11,842.1 ns | 9,132.1 ns / 9,276.4 ns | 1.24 | loss | 3def83e3 |
| rot-d5 | dem_sample | 65536 | default | first | xtim | 35.6 ns / 45.8 ns | 33.7 ns / 34.0 ns | 1.20 | loss | 3def83e3 |
| rot-d5 | dem_sample | 1024 | default | warm | xtim | 24.0 ns / 27.2 ns | 22.7 ns / 22.4 ns | 1.13 | loss | 3def83e3 |
| rep-d81 | dem_sample | 1024 | packed | first | xtim | 937.9 ns / 935.2 ns | 858.3 ns / 857.7 ns | 1.09 | loss | 3def83e3 |
| rot-d5-r1000 | dem_sample | 1024 | default | first | xtim | 6,575.6 ns / 6,654.3 ns | 6,173.9 ns / 6,054.9 ns | 1.08 | loss | 3def83e3 |
| rep-d9 | dem_sample | 1024 | packed | warm | xtim | 12.2 ns / 11.0 ns | 10.9 ns / 10.9 ns | 1.06 | tie | 3def83e3 |
| rep-d9 | dem_sample | 1048576 | default | first | xtim | 13.6 ns / 12.7 ns | 12.8 ns / 12.9 ns | 1.02 | tie | 3def83e3 |
| rot-d5 | dem_sample | 1024 | default | first | xtim | 183.9 ns / 181.1 ns | 179.0 ns / 184.2 ns | 1.01 | tie | 3def83e3 |
| rot-d5-r1000 | dem_sample | 65536 | default | first | xtim | 4,945.2 ns / 4,912.9 ns | 5,000.9 ns / 4,975.8 ns | 0.99 | tie | 3def83e3 |
| rot-d11-p0.01 | frame_sample | 1 | default | warm | stim | 95,036.2 ns / 86,053.3 ns | 107,186.3 ns / 82,252.0 ns | 0.97 | tie | 3def83e3 |
| fresh-rot-d5 | frame_sample | 1 | default | warm | stim | 12,665.8 ns / 12,613.5 ns | 13,007.3 ns / 13,486.8 ns | 0.95 | tie | 3def83e3 |
| rot-d3-r5000 | dem_sample | 1024 | default | first | xtim | 11,135.0 ns / 9,719.4 ns | 11,259.6 ns / 10,572.0 ns | 0.95 | tie | 3def83e3 |
| rep-d81 | dem_sample | 1024 | default | warm | xtim | 577.7 ns / 514.7 ns | 564.5 ns / 593.4 ns | 0.95 | tie | 3def83e3 |
| rot-d11-p0.01 | frame_sample | 1 | packed | warm | stim | 88,038.9 ns / 85,768.9 ns | 107,186.3 ns / 82,252.0 ns | 0.93 | tie | 3def83e3 |

## W6: decoder set-up, decoding, and the small decoding script (8)

| circuit | step | batch | output | mode | against | sdim | other | factor | verdict | sdim commit |
|---|---|---:|---|---|---|---:|---:|---:|---|---|
| rot-d11-p0.01 | decode | 1024 |  | first | pymatching | 1,255,153.6 ns / 1,303,795.4 ns | 132,523.7 ns / 132,111.0 ns | 9.67 | loss | 3def83e3 |
| rot-d11-p0.01 | decode | 64 |  | first | pymatching | 227,251.1 ns / 216,720.0 ns | 175,322.8 ns / 171,330.9 ns | 1.28 | loss | 3def83e3 |
| rot-d11-biased | decode | 1024 |  | first | pymatching | 12,080.5 ns / 12,171.4 ns | 9,451.3 ns / 9,523.1 ns | 1.28 | loss | 3def83e3 |
| rot-d11 | decode | 1024 |  | first | pymatching | 10,482.7 ns / 10,479.7 ns | 8,249.6 ns / 8,285.5 ns | 1.27 | loss | 3def83e3 |
| rot-d11-biased | script |  |  | warm | pymatching | 2.86e+03 ms / 3.31e+03 ms | 2.41e+03 ms / 2.62e+03 ms | 1.23 | loss | 3def83e3 |
| rot-d11-biased | script |  |  | first | pymatching | 2.4e+03 ms / 2.9e+03 ms | 1.86e+03 ms / 2.55e+03 ms | 1.22 | loss | 3def83e3 |
| rep-d81 | decode | 1024 |  | first | pymatching | 22,845.9 ns / 22,473.2 ns | 19,183.1 ns / 18,995.0 ns | 1.19 | loss | 3def83e3 |
| rot-d11 | script |  |  | warm | pymatching | 1.13e+03 ms / 3.04e+03 ms | 2.68e+03 ms / 2.84e+03 ms | 0.75 | tie | 3def83e3 |

## W7: reading text with REPEAT, and the error model from it (7)

| circuit | step | batch | output | mode | against | sdim | other | factor | verdict | sdim commit |
|---|---|---:|---|---|---|---:|---:|---:|---|---|
| rot-d3-r5000 | loop_dem |  |  | first | stim | 171 ms / 167 ms | 1.05 ms / 1.05 ms | 161.42 | loss | 3def83e3 |
| rot-d3-r5000 | loop_dem |  |  | warm | stim | 116 ms / 114 ms | 0.762 ms / 0.767 ms | 150.15 | loss | 3def83e3 |
| rot-d5-r1000 | loop_dem |  |  | first | stim | 108 ms / 107 ms | 3.62 ms / 3.56 ms | 29.95 | loss | 3def83e3 |
| rot-d5-r1000 | loop_dem |  |  | warm | stim | 63 ms / 61.9 ms | 3.13 ms / 3.05 ms | 20.21 | loss | 3def83e3 |
| rot-d3-r5000 | read |  |  | first | stim | 0.156 ms / 0.158 ms | 0.0779 ms / 0.0794 ms | 2.00 | loss | 3def83e3 |
| rot-d5-r1000 | read |  |  | first | stim | 0.169 ms / 0.163 ms | 0.106 ms / 0.0961 ms | 1.64 | loss | 3def83e3 |
| rot-d3-r5000 | read |  |  | warm | stim | 0.0225 ms / 0.0222 ms | 0.0183 ms / 0.018 ms | 1.23 | loss | 3def83e3 |

## W8: one noiseless shot on the tableau (10)

| circuit | step | batch | output | mode | against | sdim | other | factor | verdict | sdim commit |
|---|---|---:|---|---|---|---:|---:|---:|---|---|
| rep-d9 | one_shot |  |  | first | stim | 0.129 ms / 0.125 ms | 0.0312 ms / 0.0295 ms | 4.18 | loss | 3def83e3 |
| rep-d9 | one_shot_again |  |  | first | stim | 0.121 ms / 0.116 ms | 0.0325 ms / 0.0299 ms | 3.80 | loss | 3def83e3 |
| rot-d3 | one_shot |  |  | first | stim | 0.139 ms / 0.138 ms | 0.0412 ms / 0.0377 ms | 3.53 | loss | 3def83e3 |
| rot-d3 | one_shot_again |  |  | first | stim | 0.128 ms / 0.118 ms | 0.0409 ms / 0.042 ms | 2.97 | loss | 3def83e3 |
| rot-d5 | one_shot |  |  | first | stim | 0.145 ms / 0.14 ms | 0.0681 ms / 0.0678 ms | 2.10 | loss | 3def83e3 |
| rot-d5 | one_shot_again |  |  | first | stim | 0.136 ms / 0.128 ms | 0.0722 ms / 0.0686 ms | 1.88 | loss | 3def83e3 |
| fresh-rot-d5 | one_shot |  |  | first | stim | 0.197 ms / 0.195 ms | 0.115 ms / 0.114 ms | 1.72 | loss | 3def83e3 |
| fresh-rot-d5 | one_shot_again |  |  | first | stim | 0.193 ms / 0.182 ms | 0.113 ms / 0.113 ms | 1.66 | loss | 3def83e3 |
| rep-d9 | one_shot |  |  | warm | stim | 0.0177 ms / 0.0181 ms | 0.0148 ms / 0.0144 ms | 1.22 | loss | 3def83e3 |
| rep-d81 | one_shot |  |  | first | stim | 0.915 ms / 0.912 ms | 0.94 ms / 0.947 ms | 0.97 | tie | 3def83e3 |

## W12: peak memory that the call adds (28)

| circuit | step | batch | output | mode | against | sdim | other | factor | verdict | sdim commit |
|---|---|---:|---|---|---|---:|---:|---:|---|---|
| rot-d5-r1000 | loop_dem |  |  | memory | stim | 212 MiB / 211 MiB | 72 MiB / 72 MiB | 2.94 | loss | 3def83e3 |
| fresh-rot-d5 | one_shot_again |  |  | memory | stim | 66 MiB / 66 MiB | 30 MiB / 30 MiB | 2.20 | loss | 3def83e3 |
| rot-d3 | measure_sample | 1024 | default | memory | stim | 66 MiB / 66 MiB | 30 MiB / 30 MiB | 2.20 | loss | 3def83e3 |
| fresh-rot-d11 | one_shot |  |  | memory | stim | 66 MiB / 66 MiB | 32 MiB / 32 MiB | 2.06 | loss | 3def83e3 |
| rot-d11-p0.01 | one_shot |  |  | memory | stim | 66 MiB / 66 MiB | 32 MiB / 32 MiB | 2.06 | loss | 3def83e3 |
| rep-d9 | measure_sample | 65536 | default | memory | stim | 75 MiB / 74 MiB | 36 MiB / 37 MiB | 2.03 | loss | 3def83e3 |
| rot-d3-r5000 | loop_dem |  |  | memory | stim | 280 MiB / 280 MiB | 138 MiB / 138 MiB | 2.03 | loss | 3def83e3 |
| fresh-rot-d5 | measure_sample | 65536 | default | memory | stim | 83 MiB / 83 MiB | 43 MiB / 43 MiB | 1.93 | loss | 3def83e3 |
| rot-d5 | measure_sample | 65536 | default | memory | stim | 83 MiB / 83 MiB | 43 MiB / 43 MiB | 1.93 | loss | 3def83e3 |
| rep-d9 | measure_sample | 1048576 | default | memory | stim | 227 MiB / 227 MiB | 128 MiB / 127 MiB | 1.78 | loss | 3def83e3 |
| rep-d81 | measure_sample | 65536 | default | memory | stim | 888 MiB / 888 MiB | 510 MiB / 510 MiB | 1.74 | loss | 3def83e3 |
| rot-d11-biased | measure_sample | 65536 | default | memory | stim | 247 MiB / 246 MiB | 142 MiB / 141 MiB | 1.74 | loss | 3def83e3 |
| rot-d11-p0.01 | measure_sample | 65536 | default | memory | stim | 246 MiB / 246 MiB | 142 MiB / 142 MiB | 1.74 | loss | 3def83e3 |
| rot-d11 | measure_sample | 65536 | default | memory | stim | 246 MiB / 246 MiB | 142 MiB / 142 MiB | 1.73 | loss | 3def83e3 |
| fresh-rot-d11 | measure_sample | 65536 | default | memory | stim | 246 MiB / 246 MiB | 142 MiB / 142 MiB | 1.73 | loss | 3def83e3 |
| rot-d21 | measure_sample | 65536 | default | memory | stim | 1,284 MiB / 1,285 MiB | 750 MiB / 750 MiB | 1.71 | loss | 3def83e3 |
| rot-d5-r1000 | measure_sample | 1024 | default | memory | stim | 147 MiB / 147 MiB | 86 MiB / 86 MiB | 1.71 | loss | 3def83e3 |
| rot-d5-r1000 | measure_sample | 65536 | default | memory | stim | 3,104 MiB / 3,105 MiB | 1,818 MiB / 1,818 MiB | 1.71 | loss | 3def83e3 |
| rot-d3-r5000 | measure_sample | 1024 | default | memory | stim | 231 MiB / 230 MiB | 140 MiB / 140 MiB | 1.65 | loss | 3def83e3 |
| rot-d11-biased | measure_sample | 1048576 | default | memory | stim | 2,950 MiB / 2,949 MiB | 1,807 MiB / 1,808 MiB | 1.63 | loss | 3def83e3 |
| fresh-rot-d11 | measure_sample | 1048576 | default | memory | stim | 2,949 MiB / 2,949 MiB | 1,807 MiB / 1,808 MiB | 1.63 | loss | 3def83e3 |
| rot-d11 | measure_sample | 1048576 | default | memory | stim | 2,948 MiB / 2,947 MiB | 1,808 MiB / 1,808 MiB | 1.63 | loss | 3def83e3 |
| rot-d11-p0.01 | measure_sample | 1048576 | default | memory | stim | 2,947 MiB / 2,947 MiB | 1,808 MiB / 1,808 MiB | 1.63 | loss | 3def83e3 |
| rot-d5 | measure_sample | 1048576 | default | memory | stim | 354 MiB / 356 MiB | 223 MiB / 223 MiB | 1.59 | loss | 3def83e3 |
| fresh-rot-d5 | measure_sample | 1048576 | default | memory | stim | 355 MiB / 355 MiB | 223 MiB / 224 MiB | 1.59 | loss | 3def83e3 |
| rot-d3 | measure_sample | 1048576 | default | memory | stim | 131 MiB / 131 MiB | 94 MiB / 96 MiB | 1.38 | loss | 3def83e3 |
| rot-d5-r1000 | dem |  |  | memory | stim | 210 MiB / 210 MiB | 170 MiB / 169 MiB | 1.24 | loss | 3def83e3 |
| rot-d11-p0.01 | decode | 1024 |  | memory | pymatching | 104 MiB / 104 MiB | 90 MiB / 90 MiB | 1.16 | loss | 3def83e3 |

## W13: peak memory that is only loaded (494)

| circuit | step | batch | output | mode | against | sdim | other | factor | verdict | sdim commit |
|---|---|---:|---|---|---|---:|---:|---:|---|---|
| rep-d9 | dem_sample | 1 | packed | memory | stim | 72 MiB / 72 MiB | 30 MiB / 30 MiB | 2.39 | loss | 3def83e3 |
| rep-d9 | dem_sample | 64 | default | memory | stim | 72 MiB / 72 MiB | 30 MiB / 30 MiB | 2.39 | loss | 3def83e3 |
| rep-d9 | dem_sample | 1024 | packed | memory | stim | 72 MiB / 72 MiB | 30 MiB / 30 MiB | 2.39 | loss | 3def83e3 |
| rot-d3 | dem_setup |  |  | memory | stim | 72 MiB / 72 MiB | 30 MiB / 30 MiB | 2.39 | loss | 3def83e3 |
| rot-d3 | dem_sample | 64 | default | memory | stim | 72 MiB / 72 MiB | 30 MiB / 30 MiB | 2.39 | loss | 3def83e3 |
| rot-d3 | dem_sample | 1 | default | memory | stim | 72 MiB / 72 MiB | 30 MiB / 30 MiB | 2.39 | loss | 3def83e3 |
| rot-d3 | dem_sample | 1 | packed | memory | stim | 72 MiB / 72 MiB | 30 MiB / 30 MiB | 2.39 | loss | 3def83e3 |
| rot-d3 | dem_sample | 1024 | default | memory | stim | 72 MiB / 72 MiB | 30 MiB / 30 MiB | 2.39 | loss | 3def83e3 |
| rot-d3 | dem_sample | 1024 | packed | memory | stim | 72 MiB / 72 MiB | 30 MiB / 30 MiB | 2.39 | loss | 3def83e3 |
| rot-d3 | dem_sample | 64 | packed | memory | stim | 72 MiB / 72 MiB | 30 MiB / 30 MiB | 2.39 | loss | 3def83e3 |
| rep-d9 | dem_first | 1 | packed | memory | stim | 70 MiB / 72 MiB | 30 MiB / 30 MiB | 2.36 | loss | 3def83e3 |
| rot-d3 | dem_first | 1024 | packed | memory | stim | 70 MiB / 72 MiB | 30 MiB / 30 MiB | 2.36 | loss | 3def83e3 |
| rot-d3 | dem_first | 1 | packed | memory | stim | 72 MiB / 70 MiB | 30 MiB / 30 MiB | 2.36 | loss | 3def83e3 |
| rot-d3 | dem |  |  | memory | stim | 70 MiB / 72 MiB | 30 MiB / 30 MiB | 2.36 | loss | 3def83e3 |
| rep-d9 | dem |  |  | memory | stim | 70 MiB / 70 MiB | 30 MiB / 30 MiB | 2.33 | loss | 3def83e3 |
| rep-d9 | dem_first | 1024 | packed | memory | stim | 70 MiB / 70 MiB | 30 MiB / 30 MiB | 2.33 | loss | 3def83e3 |
| rep-d9 | dem_sample | 1 | default | memory | stim | 70 MiB / 70 MiB | 30 MiB / 30 MiB | 2.33 | loss | 3def83e3 |
| rep-d9 | dem_sample | 1024 | default | memory | stim | 70 MiB / 70 MiB | 30 MiB / 30 MiB | 2.33 | loss | 3def83e3 |
| rep-d9 | dem_sample | 64 | packed | memory | stim | 70 MiB / 70 MiB | 30 MiB / 30 MiB | 2.33 | loss | 3def83e3 |
| rep-d9 | dem_setup |  |  | memory | stim | 70 MiB / 70 MiB | 30 MiB / 30 MiB | 2.33 | loss | 3def83e3 |
| rot-d5 | dem |  |  | memory | stim | 70 MiB / 70 MiB | 30 MiB / 30 MiB | 2.33 | loss | 3def83e3 |
| rot-d5 | dem_first | 1 | packed | memory | stim | 70 MiB / 70 MiB | 30 MiB / 30 MiB | 2.33 | loss | 3def83e3 |
| rot-d5 | dem_first | 1024 | packed | memory | stim | 70 MiB / 70 MiB | 30 MiB / 30 MiB | 2.33 | loss | 3def83e3 |
| rot-d5 | dem_sample | 1 | default | memory | stim | 70 MiB / 70 MiB | 30 MiB / 30 MiB | 2.33 | loss | 3def83e3 |
| rot-d5 | dem_sample | 1 | packed | memory | stim | 70 MiB / 70 MiB | 30 MiB / 30 MiB | 2.33 | loss | 3def83e3 |
| rot-d5 | dem_sample | 1024 | default | memory | stim | 70 MiB / 70 MiB | 30 MiB / 30 MiB | 2.33 | loss | 3def83e3 |
| rot-d5 | dem_sample | 1024 | packed | memory | stim | 70 MiB / 70 MiB | 30 MiB / 30 MiB | 2.33 | loss | 3def83e3 |
| rot-d5 | dem_sample | 64 | default | memory | stim | 70 MiB / 70 MiB | 30 MiB / 30 MiB | 2.33 | loss | 3def83e3 |
| rot-d5 | dem_sample | 64 | packed | memory | stim | 70 MiB / 70 MiB | 30 MiB / 30 MiB | 2.33 | loss | 3def83e3 |
| rot-d5 | dem_setup |  |  | memory | stim | 70 MiB / 70 MiB | 30 MiB / 30 MiB | 2.33 | loss | 3def83e3 |
| fresh-rot-d5 | frame_sample | 64 | packed | memory | stim | 68 MiB / 66 MiB | 30 MiB / 30 MiB | 2.23 | loss | 3def83e3 |
| rot-d11-biased | dem |  |  | memory | stim | 71 MiB / 71 MiB | 32 MiB / 32 MiB | 2.23 | loss | 3def83e3 |
| fresh-rot-d11 | frame_first | 1 | packed | memory | stim | 66 MiB / 66 MiB | 30 MiB / 30 MiB | 2.20 | loss | 3def83e3 |
| fresh-rot-d11 | frame_sample | 1 | default | memory | stim | 66 MiB / 66 MiB | 30 MiB / 30 MiB | 2.20 | loss | 3def83e3 |
| fresh-rot-d11 | frame_sample | 1 | packed | memory | stim | 66 MiB / 66 MiB | 30 MiB / 30 MiB | 2.20 | loss | 3def83e3 |
| fresh-rot-d11 | frame_sample | 1024 | packed | memory | stim | 66 MiB / 66 MiB | 30 MiB / 30 MiB | 2.20 | loss | 3def83e3 |
| fresh-rot-d11 | frame_sample | 64 | default | memory | stim | 66 MiB / 66 MiB | 30 MiB / 30 MiB | 2.20 | loss | 3def83e3 |
| fresh-rot-d11 | frame_sample | 64 | packed | memory | stim | 66 MiB / 66 MiB | 30 MiB / 30 MiB | 2.20 | loss | 3def83e3 |
| fresh-rot-d11 | frame_setup |  |  | memory | stim | 66 MiB / 66 MiB | 30 MiB / 30 MiB | 2.20 | loss | 3def83e3 |
| fresh-rot-d5 | frame_first | 1 | packed | memory | stim | 66 MiB / 66 MiB | 30 MiB / 30 MiB | 2.20 | loss | 3def83e3 |
| fresh-rot-d5 | frame_first | 1024 | packed | memory | stim | 66 MiB / 66 MiB | 30 MiB / 30 MiB | 2.20 | loss | 3def83e3 |
| fresh-rot-d5 | frame_sample | 1 | default | memory | stim | 66 MiB / 66 MiB | 30 MiB / 30 MiB | 2.20 | loss | 3def83e3 |
| fresh-rot-d5 | frame_sample | 1 | packed | memory | stim | 66 MiB / 66 MiB | 30 MiB / 30 MiB | 2.20 | loss | 3def83e3 |
| fresh-rot-d5 | frame_sample | 1024 | default | memory | stim | 66 MiB / 66 MiB | 30 MiB / 30 MiB | 2.20 | loss | 3def83e3 |
| fresh-rot-d5 | frame_sample | 1024 | packed | memory | stim | 66 MiB / 66 MiB | 30 MiB / 30 MiB | 2.20 | loss | 3def83e3 |
| fresh-rot-d5 | frame_sample | 64 | default | memory | stim | 66 MiB / 66 MiB | 30 MiB / 30 MiB | 2.20 | loss | 3def83e3 |
| fresh-rot-d5 | frame_setup |  |  | memory | stim | 66 MiB / 66 MiB | 30 MiB / 30 MiB | 2.20 | loss | 3def83e3 |
| fresh-rot-d5 | measure_sample | 1 | default | memory | stim | 66 MiB / 66 MiB | 30 MiB / 30 MiB | 2.20 | loss | 3def83e3 |
| fresh-rot-d5 | measure_sample | 1 | packed | memory | stim | 66 MiB / 66 MiB | 30 MiB / 30 MiB | 2.20 | loss | 3def83e3 |
| fresh-rot-d5 | measure_sample | 1024 | default | memory | stim | 66 MiB / 66 MiB | 30 MiB / 30 MiB | 2.20 | loss | 3def83e3 |
| fresh-rot-d5 | measure_sample | 1024 | packed | memory | stim | 66 MiB / 66 MiB | 30 MiB / 30 MiB | 2.20 | loss | 3def83e3 |
| fresh-rot-d5 | measure_sample | 64 | default | memory | stim | 66 MiB / 66 MiB | 30 MiB / 30 MiB | 2.20 | loss | 3def83e3 |
| fresh-rot-d5 | measure_sample | 64 | packed | memory | stim | 66 MiB / 66 MiB | 30 MiB / 30 MiB | 2.20 | loss | 3def83e3 |
| fresh-rot-d5 | one_shot |  |  | memory | stim | 66 MiB / 66 MiB | 30 MiB / 30 MiB | 2.20 | loss | 3def83e3 |
| rep-d9 | frame_first | 1 | packed | memory | stim | 66 MiB / 66 MiB | 30 MiB / 30 MiB | 2.20 | loss | 3def83e3 |
| rep-d9 | frame_first | 1024 | packed | memory | stim | 66 MiB / 66 MiB | 30 MiB / 30 MiB | 2.20 | loss | 3def83e3 |
| rep-d9 | frame_sample | 1 | default | memory | stim | 66 MiB / 66 MiB | 30 MiB / 30 MiB | 2.20 | loss | 3def83e3 |
| rep-d9 | frame_sample | 1 | packed | memory | stim | 66 MiB / 66 MiB | 30 MiB / 30 MiB | 2.20 | loss | 3def83e3 |
| rep-d9 | frame_sample | 1024 | default | memory | stim | 66 MiB / 66 MiB | 30 MiB / 30 MiB | 2.20 | loss | 3def83e3 |
| rep-d9 | frame_sample | 1024 | packed | memory | stim | 66 MiB / 66 MiB | 30 MiB / 30 MiB | 2.20 | loss | 3def83e3 |
| rep-d9 | frame_sample | 64 | default | memory | stim | 66 MiB / 66 MiB | 30 MiB / 30 MiB | 2.20 | loss | 3def83e3 |
| rep-d9 | frame_sample | 64 | packed | memory | stim | 66 MiB / 66 MiB | 30 MiB / 30 MiB | 2.20 | loss | 3def83e3 |
| rep-d9 | frame_setup |  |  | memory | stim | 66 MiB / 66 MiB | 30 MiB / 30 MiB | 2.20 | loss | 3def83e3 |
| rep-d9 | measure_sample | 1 | default | memory | stim | 66 MiB / 66 MiB | 30 MiB / 30 MiB | 2.20 | loss | 3def83e3 |
| rep-d9 | measure_sample | 1 | packed | memory | stim | 66 MiB / 66 MiB | 30 MiB / 30 MiB | 2.20 | loss | 3def83e3 |
| rep-d9 | measure_sample | 1024 | default | memory | stim | 66 MiB / 66 MiB | 30 MiB / 30 MiB | 2.20 | loss | 3def83e3 |
| rep-d9 | measure_sample | 1024 | packed | memory | stim | 66 MiB / 66 MiB | 30 MiB / 30 MiB | 2.20 | loss | 3def83e3 |
| rep-d9 | measure_sample | 64 | default | memory | stim | 66 MiB / 66 MiB | 30 MiB / 30 MiB | 2.20 | loss | 3def83e3 |
| rep-d9 | measure_sample | 64 | packed | memory | stim | 66 MiB / 66 MiB | 30 MiB / 30 MiB | 2.20 | loss | 3def83e3 |
| rep-d9 | one_shot |  |  | memory | stim | 66 MiB / 66 MiB | 30 MiB / 30 MiB | 2.20 | loss | 3def83e3 |
| rep-d9 | one_shot_again |  |  | memory | stim | 66 MiB / 66 MiB | 30 MiB / 30 MiB | 2.20 | loss | 3def83e3 |
| rot-d11 | frame_first | 1 | packed | memory | stim | 66 MiB / 66 MiB | 30 MiB / 30 MiB | 2.20 | loss | 3def83e3 |
| rot-d11 | frame_sample | 1 | default | memory | stim | 66 MiB / 66 MiB | 30 MiB / 30 MiB | 2.20 | loss | 3def83e3 |
| rot-d11 | frame_sample | 1 | packed | memory | stim | 66 MiB / 66 MiB | 30 MiB / 30 MiB | 2.20 | loss | 3def83e3 |
| rot-d11 | frame_sample | 1024 | packed | memory | stim | 66 MiB / 66 MiB | 30 MiB / 30 MiB | 2.20 | loss | 3def83e3 |
| rot-d11 | frame_sample | 64 | default | memory | stim | 66 MiB / 66 MiB | 30 MiB / 30 MiB | 2.20 | loss | 3def83e3 |
| rot-d11 | frame_sample | 64 | packed | memory | stim | 66 MiB / 66 MiB | 30 MiB / 30 MiB | 2.20 | loss | 3def83e3 |
| rot-d11 | frame_setup |  |  | memory | stim | 66 MiB / 66 MiB | 30 MiB / 30 MiB | 2.20 | loss | 3def83e3 |
| rot-d11 | measure_sample | 1 | default | memory | stim | 66 MiB / 66 MiB | 30 MiB / 30 MiB | 2.20 | loss | 3def83e3 |
| rot-d11 | measure_sample | 1 | packed | memory | stim | 66 MiB / 66 MiB | 30 MiB / 30 MiB | 2.20 | loss | 3def83e3 |
| rot-d11 | measure_sample | 1024 | packed | memory | stim | 66 MiB / 66 MiB | 30 MiB / 30 MiB | 2.20 | loss | 3def83e3 |
| rot-d11 | measure_sample | 64 | default | memory | stim | 66 MiB / 66 MiB | 30 MiB / 30 MiB | 2.20 | loss | 3def83e3 |
| rot-d11 | measure_sample | 64 | packed | memory | stim | 66 MiB / 66 MiB | 30 MiB / 30 MiB | 2.20 | loss | 3def83e3 |
| rot-d11-biased | frame_first | 1 | packed | memory | stim | 66 MiB / 66 MiB | 30 MiB / 30 MiB | 2.20 | loss | 3def83e3 |
| rot-d11-biased | frame_first | 1024 | packed | memory | stim | 66 MiB / 66 MiB | 30 MiB / 30 MiB | 2.20 | loss | 3def83e3 |
| rot-d11-biased | frame_sample | 1 | default | memory | stim | 66 MiB / 66 MiB | 30 MiB / 30 MiB | 2.20 | loss | 3def83e3 |
| rot-d11-biased | frame_sample | 1 | packed | memory | stim | 66 MiB / 66 MiB | 30 MiB / 30 MiB | 2.20 | loss | 3def83e3 |
| rot-d11-biased | frame_sample | 1024 | packed | memory | stim | 66 MiB / 66 MiB | 30 MiB / 30 MiB | 2.20 | loss | 3def83e3 |
| rot-d11-biased | frame_sample | 64 | default | memory | stim | 66 MiB / 66 MiB | 30 MiB / 30 MiB | 2.20 | loss | 3def83e3 |
| rot-d11-biased | frame_sample | 64 | packed | memory | stim | 66 MiB / 66 MiB | 30 MiB / 30 MiB | 2.20 | loss | 3def83e3 |
| rot-d11-biased | frame_setup |  |  | memory | stim | 66 MiB / 66 MiB | 30 MiB / 30 MiB | 2.20 | loss | 3def83e3 |
| rot-d11-biased | measure_sample | 1 | default | memory | stim | 66 MiB / 66 MiB | 30 MiB / 30 MiB | 2.20 | loss | 3def83e3 |
| rot-d11-biased | measure_sample | 1 | packed | memory | stim | 66 MiB / 66 MiB | 30 MiB / 30 MiB | 2.20 | loss | 3def83e3 |
| rot-d11-biased | measure_sample | 1024 | packed | memory | stim | 66 MiB / 66 MiB | 30 MiB / 30 MiB | 2.20 | loss | 3def83e3 |
| rot-d11-biased | measure_sample | 64 | default | memory | stim | 66 MiB / 66 MiB | 30 MiB / 30 MiB | 2.20 | loss | 3def83e3 |
| rot-d11-biased | measure_sample | 64 | packed | memory | stim | 66 MiB / 66 MiB | 30 MiB / 30 MiB | 2.20 | loss | 3def83e3 |
| rot-d11-p0.01 | frame_first | 1 | packed | memory | stim | 66 MiB / 66 MiB | 30 MiB / 30 MiB | 2.20 | loss | 3def83e3 |
| rot-d11-p0.01 | frame_sample | 1 | default | memory | stim | 66 MiB / 66 MiB | 30 MiB / 30 MiB | 2.20 | loss | 3def83e3 |
| rot-d11-p0.01 | frame_sample | 1 | packed | memory | stim | 66 MiB / 66 MiB | 30 MiB / 30 MiB | 2.20 | loss | 3def83e3 |
| rot-d11-p0.01 | frame_sample | 1024 | packed | memory | stim | 66 MiB / 66 MiB | 30 MiB / 30 MiB | 2.20 | loss | 3def83e3 |
| rot-d11-p0.01 | frame_sample | 64 | default | memory | stim | 66 MiB / 66 MiB | 30 MiB / 30 MiB | 2.20 | loss | 3def83e3 |
| rot-d11-p0.01 | frame_sample | 64 | packed | memory | stim | 66 MiB / 66 MiB | 30 MiB / 30 MiB | 2.20 | loss | 3def83e3 |
| rot-d11-p0.01 | frame_setup |  |  | memory | stim | 66 MiB / 66 MiB | 30 MiB / 30 MiB | 2.20 | loss | 3def83e3 |
| rot-d11-p0.01 | measure_sample | 1 | default | memory | stim | 66 MiB / 66 MiB | 30 MiB / 30 MiB | 2.20 | loss | 3def83e3 |
| rot-d11-p0.01 | measure_sample | 1 | packed | memory | stim | 66 MiB / 66 MiB | 30 MiB / 30 MiB | 2.20 | loss | 3def83e3 |
| rot-d11-p0.01 | measure_sample | 1024 | packed | memory | stim | 66 MiB / 66 MiB | 30 MiB / 30 MiB | 2.20 | loss | 3def83e3 |
| rot-d11-p0.01 | measure_sample | 64 | default | memory | stim | 66 MiB / 66 MiB | 30 MiB / 30 MiB | 2.20 | loss | 3def83e3 |
| rot-d11-p0.01 | measure_sample | 64 | packed | memory | stim | 66 MiB / 66 MiB | 30 MiB / 30 MiB | 2.20 | loss | 3def83e3 |
| rot-d3 | frame_first | 1 | packed | memory | stim | 66 MiB / 66 MiB | 30 MiB / 30 MiB | 2.20 | loss | 3def83e3 |
| rot-d3 | frame_first | 1024 | packed | memory | stim | 66 MiB / 66 MiB | 30 MiB / 30 MiB | 2.20 | loss | 3def83e3 |
| rot-d3 | frame_sample | 1 | default | memory | stim | 66 MiB / 66 MiB | 30 MiB / 30 MiB | 2.20 | loss | 3def83e3 |
| rot-d3 | frame_sample | 1 | packed | memory | stim | 66 MiB / 66 MiB | 30 MiB / 30 MiB | 2.20 | loss | 3def83e3 |
| rot-d3 | frame_sample | 1024 | default | memory | stim | 66 MiB / 66 MiB | 30 MiB / 30 MiB | 2.20 | loss | 3def83e3 |
| rot-d3 | frame_sample | 1024 | packed | memory | stim | 66 MiB / 66 MiB | 30 MiB / 30 MiB | 2.20 | loss | 3def83e3 |
| rot-d3 | frame_sample | 64 | default | memory | stim | 66 MiB / 66 MiB | 30 MiB / 30 MiB | 2.20 | loss | 3def83e3 |
| rot-d3 | frame_sample | 64 | packed | memory | stim | 66 MiB / 66 MiB | 30 MiB / 30 MiB | 2.20 | loss | 3def83e3 |
| rot-d3 | frame_setup |  |  | memory | stim | 66 MiB / 66 MiB | 30 MiB / 30 MiB | 2.20 | loss | 3def83e3 |
| rot-d3 | measure_sample | 1 | default | memory | stim | 66 MiB / 66 MiB | 30 MiB / 30 MiB | 2.20 | loss | 3def83e3 |
| rot-d3 | measure_sample | 1 | packed | memory | stim | 66 MiB / 66 MiB | 30 MiB / 30 MiB | 2.20 | loss | 3def83e3 |
| rot-d3 | measure_sample | 1024 | packed | memory | stim | 66 MiB / 66 MiB | 30 MiB / 30 MiB | 2.20 | loss | 3def83e3 |
| rot-d3 | measure_sample | 64 | default | memory | stim | 66 MiB / 66 MiB | 30 MiB / 30 MiB | 2.20 | loss | 3def83e3 |
| rot-d3 | measure_sample | 64 | packed | memory | stim | 66 MiB / 66 MiB | 30 MiB / 30 MiB | 2.20 | loss | 3def83e3 |
| rot-d3 | one_shot |  |  | memory | stim | 66 MiB / 66 MiB | 30 MiB / 30 MiB | 2.20 | loss | 3def83e3 |
| rot-d3 | one_shot_again |  |  | memory | stim | 66 MiB / 66 MiB | 30 MiB / 30 MiB | 2.20 | loss | 3def83e3 |
| rot-d5 | frame_first | 1 | packed | memory | stim | 66 MiB / 66 MiB | 30 MiB / 30 MiB | 2.20 | loss | 3def83e3 |
| rot-d5 | frame_first | 1024 | packed | memory | stim | 66 MiB / 66 MiB | 30 MiB / 30 MiB | 2.20 | loss | 3def83e3 |
| rot-d5 | frame_sample | 1 | default | memory | stim | 66 MiB / 66 MiB | 30 MiB / 30 MiB | 2.20 | loss | 3def83e3 |
| rot-d5 | frame_sample | 1 | packed | memory | stim | 66 MiB / 66 MiB | 30 MiB / 30 MiB | 2.20 | loss | 3def83e3 |
| rot-d5 | frame_sample | 1024 | default | memory | stim | 66 MiB / 66 MiB | 30 MiB / 30 MiB | 2.20 | loss | 3def83e3 |
| rot-d5 | frame_sample | 1024 | packed | memory | stim | 66 MiB / 66 MiB | 30 MiB / 30 MiB | 2.20 | loss | 3def83e3 |
| rot-d5 | frame_sample | 64 | default | memory | stim | 66 MiB / 66 MiB | 30 MiB / 30 MiB | 2.20 | loss | 3def83e3 |
| rot-d5 | frame_sample | 64 | packed | memory | stim | 66 MiB / 66 MiB | 30 MiB / 30 MiB | 2.20 | loss | 3def83e3 |
| rot-d5 | frame_setup |  |  | memory | stim | 66 MiB / 66 MiB | 30 MiB / 30 MiB | 2.20 | loss | 3def83e3 |
| rot-d5 | measure_sample | 1 | default | memory | stim | 66 MiB / 66 MiB | 30 MiB / 30 MiB | 2.20 | loss | 3def83e3 |
| rot-d5 | measure_sample | 1 | packed | memory | stim | 66 MiB / 66 MiB | 30 MiB / 30 MiB | 2.20 | loss | 3def83e3 |
| rot-d5 | measure_sample | 1024 | default | memory | stim | 66 MiB / 66 MiB | 30 MiB / 30 MiB | 2.20 | loss | 3def83e3 |
| rot-d5 | measure_sample | 1024 | packed | memory | stim | 66 MiB / 66 MiB | 30 MiB / 30 MiB | 2.20 | loss | 3def83e3 |
| rot-d5 | measure_sample | 64 | default | memory | stim | 66 MiB / 66 MiB | 30 MiB / 30 MiB | 2.20 | loss | 3def83e3 |
| rot-d5 | measure_sample | 64 | packed | memory | stim | 66 MiB / 66 MiB | 30 MiB / 30 MiB | 2.20 | loss | 3def83e3 |
| rot-d5 | one_shot |  |  | memory | stim | 66 MiB / 66 MiB | 30 MiB / 30 MiB | 2.20 | loss | 3def83e3 |
| rot-d5 | one_shot_again |  |  | memory | stim | 66 MiB / 66 MiB | 30 MiB / 30 MiB | 2.20 | loss | 3def83e3 |
| fresh-rot-d11 | measure_sample | 1024 | default | memory | stim | 68 MiB / 68 MiB | 32 MiB / 32 MiB | 2.12 | loss | 3def83e3 |
| rot-d3 | dem_first | 65536 | packed | memory | stim | 72 MiB / 72 MiB | 34 MiB / 34 MiB | 2.11 | loss | 3def83e3 |
| rot-d3 | dem_sample | 65536 | packed | memory | stim | 72 MiB / 72 MiB | 34 MiB / 34 MiB | 2.11 | loss | 3def83e3 |
| rot-d11-biased | dem_sample | 64 | packed | memory | stim | 72 MiB / 72 MiB | 34 MiB / 34 MiB | 2.11 | loss | 3def83e3 |
| rot-d11-biased | dem_sample | 1024 | packed | memory | stim | 72 MiB / 71 MiB | 34 MiB / 34 MiB | 2.10 | loss | 3def83e3 |
| rot-d11-biased | dem_sample | 1 | default | memory | stim | 71 MiB / 72 MiB | 34 MiB / 34 MiB | 2.10 | loss | 3def83e3 |
| rot-d11-biased | dem_sample | 64 | default | memory | stim | 71 MiB / 71 MiB | 34 MiB / 34 MiB | 2.10 | loss | 3def83e3 |
| rot-d11-biased | dem_sample | 1 | packed | memory | stim | 71 MiB / 71 MiB | 34 MiB / 34 MiB | 2.10 | loss | 3def83e3 |
| rot-d11-biased | measure_sample | 1024 | default | memory | stim | 66 MiB / 68 MiB | 32 MiB / 32 MiB | 2.09 | loss | 3def83e3 |
| rot-d11-p0.01 | measure_sample | 1024 | default | memory | stim | 68 MiB / 66 MiB | 32 MiB / 32 MiB | 2.09 | loss | 3def83e3 |
| fresh-rot-d11 | frame_first | 1024 | packed | memory | stim | 66 MiB / 66 MiB | 32 MiB / 32 MiB | 2.06 | loss | 3def83e3 |
| fresh-rot-d11 | frame_sample | 1024 | default | memory | stim | 66 MiB / 66 MiB | 32 MiB / 32 MiB | 2.06 | loss | 3def83e3 |
| fresh-rot-d11 | measure_sample | 1 | default | memory | stim | 66 MiB / 66 MiB | 32 MiB / 32 MiB | 2.06 | loss | 3def83e3 |
| fresh-rot-d11 | measure_sample | 1 | packed | memory | stim | 66 MiB / 66 MiB | 32 MiB / 32 MiB | 2.06 | loss | 3def83e3 |
| fresh-rot-d11 | measure_sample | 1024 | packed | memory | stim | 66 MiB / 66 MiB | 32 MiB / 32 MiB | 2.06 | loss | 3def83e3 |
| fresh-rot-d11 | measure_sample | 64 | default | memory | stim | 66 MiB / 66 MiB | 32 MiB / 32 MiB | 2.06 | loss | 3def83e3 |
| fresh-rot-d11 | measure_sample | 64 | packed | memory | stim | 66 MiB / 66 MiB | 32 MiB / 32 MiB | 2.06 | loss | 3def83e3 |
| fresh-rot-d11 | one_shot_again |  |  | memory | stim | 66 MiB / 66 MiB | 32 MiB / 32 MiB | 2.06 | loss | 3def83e3 |
| rot-d11 | frame_first | 1024 | packed | memory | stim | 66 MiB / 66 MiB | 32 MiB / 32 MiB | 2.06 | loss | 3def83e3 |
| rot-d11 | frame_sample | 1024 | default | memory | stim | 66 MiB / 66 MiB | 32 MiB / 32 MiB | 2.06 | loss | 3def83e3 |
| rot-d11 | measure_sample | 1024 | default | memory | stim | 66 MiB / 66 MiB | 32 MiB / 32 MiB | 2.06 | loss | 3def83e3 |
| rot-d11 | one_shot |  |  | memory | stim | 66 MiB / 66 MiB | 32 MiB / 32 MiB | 2.06 | loss | 3def83e3 |
| rot-d11 | one_shot_again |  |  | memory | stim | 66 MiB / 66 MiB | 32 MiB / 32 MiB | 2.06 | loss | 3def83e3 |
| rot-d11-biased | frame_sample | 1024 | default | memory | stim | 66 MiB / 66 MiB | 32 MiB / 32 MiB | 2.06 | loss | 3def83e3 |
| rot-d11-biased | one_shot |  |  | memory | stim | 66 MiB / 66 MiB | 32 MiB / 32 MiB | 2.06 | loss | 3def83e3 |
| rot-d11-biased | one_shot_again |  |  | memory | stim | 66 MiB / 66 MiB | 32 MiB / 32 MiB | 2.06 | loss | 3def83e3 |
| rot-d11-p0.01 | frame_first | 1024 | packed | memory | stim | 66 MiB / 66 MiB | 32 MiB / 32 MiB | 2.06 | loss | 3def83e3 |
| rot-d11-p0.01 | frame_sample | 1024 | default | memory | stim | 66 MiB / 66 MiB | 32 MiB / 32 MiB | 2.06 | loss | 3def83e3 |
| rot-d11-p0.01 | one_shot_again |  |  | memory | stim | 66 MiB / 66 MiB | 32 MiB / 32 MiB | 2.06 | loss | 3def83e3 |
| rep-d9 | dem |  |  | memory | xtim | 70 MiB / 70 MiB | 34 MiB / 34 MiB | 2.06 | loss | 3def83e3 |
| rot-d5 | dem |  |  | memory | xtim | 70 MiB / 70 MiB | 34 MiB / 34 MiB | 2.06 | loss | 3def83e3 |
| rot-d3 | dem |  |  | memory | xtim | 70 MiB / 72 MiB | 34 MiB / 36 MiB | 2.02 | loss | 3def83e3 |
| rot-d3 | measure_sample | 65536 | default | memory | stim | 68 MiB / 68 MiB | 34 MiB / 34 MiB | 1.99 | loss | 3def83e3 |
| rep-d81 | dem_sample | 1024 | packed | memory | stim | 80 MiB / 80 MiB | 40 MiB / 40 MiB | 1.99 | loss | 3def83e3 |
| rep-d81 | dem_sample | 64 | packed | memory | stim | 80 MiB / 80 MiB | 40 MiB / 40 MiB | 1.99 | loss | 3def83e3 |
| rep-d81 | dem_sample | 1 | default | memory | stim | 80 MiB / 80 MiB | 40 MiB / 40 MiB | 1.99 | loss | 3def83e3 |
| rep-d81 | dem_sample | 64 | default | memory | stim | 80 MiB / 80 MiB | 40 MiB / 40 MiB | 1.99 | loss | 3def83e3 |
| rep-d81 | dem |  |  | memory | stim | 80 MiB / 80 MiB | 40 MiB / 40 MiB | 1.99 | loss | 3def83e3 |
| rep-d9 | dem_sample | 1 | packed | memory | xtim | 72 MiB / 72 MiB | 36 MiB / 36 MiB | 1.99 | loss | 3def83e3 |
| rep-d9 | dem_sample | 1024 | packed | memory | xtim | 72 MiB / 72 MiB | 36 MiB / 36 MiB | 1.99 | loss | 3def83e3 |
| rep-d81 | dem_sample | 1 | packed | memory | stim | 80 MiB / 80 MiB | 40 MiB / 40 MiB | 1.99 | loss | 3def83e3 |
| rot-d3 | dem_first | 65536 | packed | memory | xtim | 72 MiB / 72 MiB | 36 MiB / 36 MiB | 1.99 | loss | 3def83e3 |
| rot-d3 | dem_setup |  |  | memory | xtim | 72 MiB / 72 MiB | 36 MiB / 36 MiB | 1.99 | loss | 3def83e3 |
| rot-d3 | dem_sample | 1 | packed | memory | xtim | 72 MiB / 72 MiB | 36 MiB / 36 MiB | 1.99 | loss | 3def83e3 |
| rot-d3 | dem_sample | 65536 | packed | memory | xtim | 72 MiB / 72 MiB | 36 MiB / 36 MiB | 1.99 | loss | 3def83e3 |
| rot-d3 | dem_sample | 1024 | packed | memory | xtim | 72 MiB / 72 MiB | 36 MiB / 36 MiB | 1.99 | loss | 3def83e3 |
| rot-d3 | dem_sample | 64 | packed | memory | xtim | 72 MiB / 72 MiB | 36 MiB / 36 MiB | 1.99 | loss | 3def83e3 |
| rot-d3 | dem_sample | 65536 | default | memory | stim | 72 MiB / 72 MiB | 36 MiB / 36 MiB | 1.99 | loss | 3def83e3 |
| rot-d11-p0.01 | dem |  |  | memory | stim | 71 MiB / 71 MiB | 36 MiB / 36 MiB | 1.98 | loss | 3def83e3 |
| rot-d11-biased | dem_first | 1 | packed | memory | stim | 71 MiB / 71 MiB | 36 MiB / 36 MiB | 1.98 | loss | 3def83e3 |
| rot-d11-biased | dem_first | 1024 | packed | memory | stim | 71 MiB / 71 MiB | 36 MiB / 36 MiB | 1.98 | loss | 3def83e3 |
| rot-d11-biased | dem_sample | 1024 | default | memory | stim | 71 MiB / 71 MiB | 36 MiB / 36 MiB | 1.98 | loss | 3def83e3 |
| rot-d11-biased | dem_setup |  |  | memory | stim | 71 MiB / 71 MiB | 36 MiB / 36 MiB | 1.98 | loss | 3def83e3 |
| rot-d11 | dem |  |  | memory | stim | 71 MiB / 71 MiB | 36 MiB / 36 MiB | 1.98 | loss | 3def83e3 |
| rep-d9 | dem_first | 1 | packed | memory | xtim | 70 MiB / 72 MiB | 36 MiB / 36 MiB | 1.97 | loss | 3def83e3 |
| rot-d3 | dem_first | 1024 | packed | memory | xtim | 70 MiB / 72 MiB | 36 MiB / 36 MiB | 1.97 | loss | 3def83e3 |
| rep-d9 | dem_sample | 65536 | packed | memory | stim | 70 MiB / 72 MiB | 36 MiB / 36 MiB | 1.97 | loss | 3def83e3 |
| rep-d9 | dem_sample | 65536 | packed | memory | xtim | 70 MiB / 72 MiB | 36 MiB / 36 MiB | 1.97 | loss | 3def83e3 |
| rot-d3 | dem_first | 1 | packed | memory | xtim | 72 MiB / 70 MiB | 36 MiB / 36 MiB | 1.97 | loss | 3def83e3 |
| rep-d81 | frame_first | 1 | packed | memory | stim | 70 MiB / 70 MiB | 36 MiB / 36 MiB | 1.94 | loss | 3def83e3 |
| rep-d81 | frame_sample | 1 | default | memory | stim | 70 MiB / 70 MiB | 36 MiB / 36 MiB | 1.94 | loss | 3def83e3 |
| rep-d81 | frame_sample | 1 | packed | memory | stim | 70 MiB / 70 MiB | 36 MiB / 36 MiB | 1.94 | loss | 3def83e3 |
| rep-d81 | frame_sample | 64 | default | memory | stim | 70 MiB / 70 MiB | 36 MiB / 36 MiB | 1.94 | loss | 3def83e3 |
| rep-d81 | frame_sample | 64 | packed | memory | stim | 70 MiB / 70 MiB | 36 MiB / 36 MiB | 1.94 | loss | 3def83e3 |
| rep-d81 | frame_setup |  |  | memory | stim | 70 MiB / 70 MiB | 36 MiB / 36 MiB | 1.94 | loss | 3def83e3 |
| rep-d81 | measure_sample | 1 | default | memory | stim | 70 MiB / 70 MiB | 36 MiB / 36 MiB | 1.94 | loss | 3def83e3 |
| rep-d81 | measure_sample | 1 | packed | memory | stim | 70 MiB / 70 MiB | 36 MiB / 36 MiB | 1.94 | loss | 3def83e3 |
| rep-d81 | measure_sample | 64 | default | memory | stim | 70 MiB / 70 MiB | 36 MiB / 36 MiB | 1.94 | loss | 3def83e3 |
| rep-d81 | measure_sample | 64 | packed | memory | stim | 70 MiB / 70 MiB | 36 MiB / 36 MiB | 1.94 | loss | 3def83e3 |
| rep-d81 | one_shot |  |  | memory | stim | 70 MiB / 70 MiB | 36 MiB / 36 MiB | 1.94 | loss | 3def83e3 |
| rep-d81 | one_shot_again |  |  | memory | stim | 70 MiB / 70 MiB | 36 MiB / 36 MiB | 1.94 | loss | 3def83e3 |
| rep-d9 | dem_first | 1024 | packed | memory | xtim | 70 MiB / 70 MiB | 36 MiB / 36 MiB | 1.94 | loss | 3def83e3 |
| rep-d9 | dem_first | 65536 | packed | memory | stim | 70 MiB / 70 MiB | 36 MiB / 36 MiB | 1.94 | loss | 3def83e3 |
| rep-d9 | dem_first | 65536 | packed | memory | xtim | 70 MiB / 70 MiB | 36 MiB / 36 MiB | 1.94 | loss | 3def83e3 |
| rep-d9 | dem_sample | 64 | packed | memory | xtim | 70 MiB / 70 MiB | 36 MiB / 36 MiB | 1.94 | loss | 3def83e3 |
| rep-d9 | dem_setup |  |  | memory | xtim | 70 MiB / 70 MiB | 36 MiB / 36 MiB | 1.94 | loss | 3def83e3 |
| rot-d5 | dem_first | 1 | packed | memory | xtim | 70 MiB / 70 MiB | 36 MiB / 36 MiB | 1.94 | loss | 3def83e3 |
| rot-d5 | dem_first | 1024 | packed | memory | xtim | 70 MiB / 70 MiB | 36 MiB / 36 MiB | 1.94 | loss | 3def83e3 |
| rot-d5 | dem_sample | 1 | packed | memory | xtim | 70 MiB / 70 MiB | 36 MiB / 36 MiB | 1.94 | loss | 3def83e3 |
| rot-d5 | dem_sample | 1024 | packed | memory | xtim | 70 MiB / 70 MiB | 36 MiB / 36 MiB | 1.94 | loss | 3def83e3 |
| rot-d5 | dem_sample | 64 | packed | memory | xtim | 70 MiB / 70 MiB | 36 MiB / 36 MiB | 1.94 | loss | 3def83e3 |
| rot-d5 | dem_setup |  |  | memory | xtim | 70 MiB / 70 MiB | 36 MiB / 36 MiB | 1.94 | loss | 3def83e3 |
| rep-d9 | measure_sample | 65536 | packed | memory | stim | 66 MiB / 66 MiB | 34 MiB / 34 MiB | 1.94 | loss | 3def83e3 |
| rot-d3 | measure_sample | 65536 | packed | memory | stim | 66 MiB / 66 MiB | 34 MiB / 34 MiB | 1.94 | loss | 3def83e3 |
| rep-d81 | dem_sample | 1024 | default | memory | stim | 86 MiB / 86 MiB | 45 MiB / 45 MiB | 1.90 | loss | 3def83e3 |
| rep-d81 | dem_setup |  |  | memory | stim | 80 MiB / 80 MiB | 42 MiB / 42 MiB | 1.90 | loss | 3def83e3 |
| rep-d81 | dem_first | 1 | packed | memory | stim | 80 MiB / 80 MiB | 42 MiB / 42 MiB | 1.90 | loss | 3def83e3 |
| rot-d11-p0.01 | dem_sample | 1 | default | memory | stim | 71 MiB / 71 MiB | 38 MiB / 38 MiB | 1.88 | loss | 3def83e3 |
| rot-d11 | dem_sample | 64 | packed | memory | stim | 71 MiB / 71 MiB | 38 MiB / 38 MiB | 1.88 | loss | 3def83e3 |
| rot-d11 | dem_sample | 64 | default | memory | stim | 71 MiB / 71 MiB | 38 MiB / 38 MiB | 1.88 | loss | 3def83e3 |
| rot-d5 | dem_sample | 65536 | packed | memory | xtim | 70 MiB / 72 MiB | 38 MiB / 38 MiB | 1.87 | loss | 3def83e3 |
| rot-d11-p0.01 | dem_sample | 1 | packed | memory | stim | 72 MiB / 71 MiB | 38 MiB / 39 MiB | 1.87 | loss | 3def83e3 |
| rot-d11-p0.01 | dem_sample | 1024 | default | memory | stim | 71 MiB / 71 MiB | 39 MiB / 38 MiB | 1.86 | loss | 3def83e3 |
| rep-d81 | measure_sample | 1024 | default | memory | stim | 78 MiB / 79 MiB | 42 MiB / 42 MiB | 1.86 | loss | 3def83e3 |
| rot-d11 | dem_sample | 1 | default | memory | stim | 71 MiB / 71 MiB | 39 MiB / 38 MiB | 1.86 | loss | 3def83e3 |
| rot-d11 | dem_sample | 1024 | default | memory | stim | 71 MiB / 72 MiB | 39 MiB / 38 MiB | 1.86 | loss | 3def83e3 |
| rot-d11-p0.01 | dem_sample | 64 | default | memory | stim | 71 MiB / 72 MiB | 38 MiB / 39 MiB | 1.86 | loss | 3def83e3 |
| rep-d9 | dem_sample | 65536 | default | memory | stim | 74 MiB / 73 MiB | 40 MiB / 39 MiB | 1.86 | loss | 3def83e3 |
| rot-d11-p0.01 | dem_sample | 64 | packed | memory | stim | 71 MiB / 71 MiB | 38 MiB / 39 MiB | 1.85 | loss | 3def83e3 |
| rot-d11-p0.01 | dem_sample | 1024 | packed | memory | stim | 71 MiB / 71 MiB | 38 MiB / 39 MiB | 1.85 | loss | 3def83e3 |
| rot-d3 | dem_sample | 1048576 | packed | memory | xtim | 74 MiB / 74 MiB | 40 MiB / 40 MiB | 1.85 | loss | 3def83e3 |
| rot-d11 | dem_sample | 1 | packed | memory | stim | 71 MiB / 71 MiB | 39 MiB / 39 MiB | 1.84 | loss | 3def83e3 |
| rep-d81 | frame_first | 1024 | packed | memory | stim | 70 MiB / 70 MiB | 38 MiB / 38 MiB | 1.84 | loss | 3def83e3 |
| rep-d81 | frame_sample | 1024 | packed | memory | stim | 70 MiB / 70 MiB | 38 MiB / 38 MiB | 1.84 | loss | 3def83e3 |
| rep-d81 | measure_sample | 1024 | packed | memory | stim | 70 MiB / 70 MiB | 38 MiB / 38 MiB | 1.84 | loss | 3def83e3 |
| rot-d5 | dem_first | 65536 | packed | memory | xtim | 70 MiB / 70 MiB | 38 MiB / 38 MiB | 1.84 | loss | 3def83e3 |
| rot-d11 | dem_sample | 1024 | packed | memory | stim | 72 MiB / 71 MiB | 39 MiB / 39 MiB | 1.84 | loss | 3def83e3 |
| rep-d9 | frame_first | 1 | packed | memory | xtim | 66 MiB / 66 MiB | 36 MiB / 36 MiB | 1.83 | loss | 3def83e3 |
| rep-d9 | frame_first | 1024 | packed | memory | xtim | 66 MiB / 66 MiB | 36 MiB / 36 MiB | 1.83 | loss | 3def83e3 |
| rep-d9 | frame_first | 65536 | packed | memory | stim | 66 MiB / 66 MiB | 36 MiB / 36 MiB | 1.83 | loss | 3def83e3 |
| rep-d9 | frame_sample | 1 | packed | memory | xtim | 66 MiB / 66 MiB | 36 MiB / 36 MiB | 1.83 | loss | 3def83e3 |
| rep-d9 | frame_sample | 1024 | packed | memory | xtim | 66 MiB / 66 MiB | 36 MiB / 36 MiB | 1.83 | loss | 3def83e3 |
| rep-d9 | frame_sample | 64 | packed | memory | xtim | 66 MiB / 66 MiB | 36 MiB / 36 MiB | 1.83 | loss | 3def83e3 |
| rep-d9 | frame_sample | 65536 | packed | memory | stim | 66 MiB / 66 MiB | 36 MiB / 36 MiB | 1.83 | loss | 3def83e3 |
| rep-d9 | frame_setup |  |  | memory | xtim | 66 MiB / 66 MiB | 36 MiB / 36 MiB | 1.83 | loss | 3def83e3 |
| rot-d3 | frame_first | 1 | packed | memory | xtim | 66 MiB / 66 MiB | 36 MiB / 36 MiB | 1.83 | loss | 3def83e3 |
| rot-d3 | frame_first | 1024 | packed | memory | xtim | 66 MiB / 66 MiB | 36 MiB / 36 MiB | 1.83 | loss | 3def83e3 |
| rot-d3 | frame_first | 65536 | packed | memory | stim | 66 MiB / 66 MiB | 36 MiB / 36 MiB | 1.83 | loss | 3def83e3 |
| rot-d3 | frame_first | 65536 | packed | memory | xtim | 66 MiB / 66 MiB | 36 MiB / 36 MiB | 1.83 | loss | 3def83e3 |
| rot-d3 | frame_sample | 1 | packed | memory | xtim | 66 MiB / 66 MiB | 36 MiB / 36 MiB | 1.83 | loss | 3def83e3 |
| rot-d3 | frame_sample | 1024 | packed | memory | xtim | 66 MiB / 66 MiB | 36 MiB / 36 MiB | 1.83 | loss | 3def83e3 |
| rot-d3 | frame_sample | 64 | packed | memory | xtim | 66 MiB / 66 MiB | 36 MiB / 36 MiB | 1.83 | loss | 3def83e3 |
| rot-d3 | frame_sample | 65536 | packed | memory | stim | 66 MiB / 66 MiB | 36 MiB / 36 MiB | 1.83 | loss | 3def83e3 |
| rot-d3 | frame_sample | 65536 | packed | memory | xtim | 66 MiB / 66 MiB | 36 MiB / 36 MiB | 1.83 | loss | 3def83e3 |
| rot-d3 | frame_setup |  |  | memory | xtim | 66 MiB / 66 MiB | 36 MiB / 36 MiB | 1.83 | loss | 3def83e3 |
| rep-d81 | dem_first | 1024 | packed | memory | stim | 80 MiB / 80 MiB | 43 MiB / 44 MiB | 1.83 | loss | 3def83e3 |
| rot-d21 | measure_sample | 1024 | default | memory | stim | 92 MiB / 92 MiB | 50 MiB / 50 MiB | 1.82 | loss | 3def83e3 |
| rot-d21 | measure_sample | 1024 | packed | memory | stim | 72 MiB / 74 MiB | 40 MiB / 40 MiB | 1.82 | loss | 3def83e3 |
| rot-d21 | frame_first | 1 | packed | memory | stim | 72 MiB / 72 MiB | 40 MiB / 40 MiB | 1.80 | loss | 3def83e3 |
| rot-d21 | frame_sample | 1 | default | memory | stim | 72 MiB / 72 MiB | 40 MiB / 40 MiB | 1.80 | loss | 3def83e3 |
| rot-d21 | frame_sample | 1 | packed | memory | stim | 72 MiB / 72 MiB | 40 MiB / 40 MiB | 1.80 | loss | 3def83e3 |
| rot-d21 | frame_sample | 64 | default | memory | stim | 72 MiB / 72 MiB | 40 MiB / 40 MiB | 1.80 | loss | 3def83e3 |
| rot-d21 | frame_sample | 64 | packed | memory | stim | 72 MiB / 72 MiB | 40 MiB / 40 MiB | 1.80 | loss | 3def83e3 |
| rot-d21 | frame_setup |  |  | memory | stim | 72 MiB / 72 MiB | 40 MiB / 40 MiB | 1.80 | loss | 3def83e3 |
| rot-d21 | measure_sample | 1 | default | memory | stim | 72 MiB / 72 MiB | 40 MiB / 40 MiB | 1.80 | loss | 3def83e3 |
| rot-d21 | measure_sample | 1 | packed | memory | stim | 72 MiB / 72 MiB | 40 MiB / 40 MiB | 1.80 | loss | 3def83e3 |
| rot-d21 | measure_sample | 64 | default | memory | stim | 72 MiB / 72 MiB | 40 MiB / 40 MiB | 1.80 | loss | 3def83e3 |
| rot-d21 | measure_sample | 64 | packed | memory | stim | 72 MiB / 72 MiB | 40 MiB / 40 MiB | 1.80 | loss | 3def83e3 |
| rot-d11-p0.01 | dem_first | 1024 | packed | memory | stim | 71 MiB / 71 MiB | 41 MiB / 40 MiB | 1.77 | loss | 3def83e3 |
| rot-d11-p0.01 | dem_first | 1 | packed | memory | stim | 71 MiB / 71 MiB | 41 MiB / 40 MiB | 1.77 | loss | 3def83e3 |
| rot-d11 | dem_first | 1 | packed | memory | stim | 71 MiB / 71 MiB | 41 MiB / 40 MiB | 1.77 | loss | 3def83e3 |
| rot-d11-p0.01 | dem_setup |  |  | memory | stim | 71 MiB / 71 MiB | 41 MiB / 40 MiB | 1.77 | loss | 3def83e3 |
| rot-d11 | dem_first | 1024 | packed | memory | stim | 71 MiB / 71 MiB | 40 MiB / 41 MiB | 1.77 | loss | 3def83e3 |
| rot-d11 | dem_setup |  |  | memory | stim | 71 MiB / 71 MiB | 40 MiB / 41 MiB | 1.77 | loss | 3def83e3 |
| fresh-rot-d5 | frame_sample | 64 | packed | memory | xtim | 68 MiB / 66 MiB | 38 MiB / 38 MiB | 1.76 | loss | 3def83e3 |
| fresh-rot-d5 | frame_first | 1 | packed | memory | xtim | 66 MiB / 66 MiB | 38 MiB / 38 MiB | 1.74 | loss | 3def83e3 |
| fresh-rot-d5 | frame_first | 1024 | packed | memory | xtim | 66 MiB / 66 MiB | 38 MiB / 38 MiB | 1.74 | loss | 3def83e3 |
| fresh-rot-d5 | frame_first | 65536 | packed | memory | xtim | 66 MiB / 66 MiB | 38 MiB / 38 MiB | 1.74 | loss | 3def83e3 |
| fresh-rot-d5 | frame_sample | 1 | packed | memory | xtim | 66 MiB / 66 MiB | 38 MiB / 38 MiB | 1.74 | loss | 3def83e3 |
| fresh-rot-d5 | frame_sample | 1024 | packed | memory | xtim | 66 MiB / 66 MiB | 38 MiB / 38 MiB | 1.74 | loss | 3def83e3 |
| fresh-rot-d5 | frame_sample | 65536 | packed | memory | xtim | 66 MiB / 66 MiB | 38 MiB / 38 MiB | 1.74 | loss | 3def83e3 |
| fresh-rot-d5 | frame_setup |  |  | memory | xtim | 66 MiB / 66 MiB | 38 MiB / 38 MiB | 1.74 | loss | 3def83e3 |
| rep-d9 | frame_first | 65536 | packed | memory | xtim | 66 MiB / 66 MiB | 38 MiB / 38 MiB | 1.74 | loss | 3def83e3 |
| rep-d9 | frame_sample | 65536 | packed | memory | xtim | 66 MiB / 66 MiB | 38 MiB / 38 MiB | 1.74 | loss | 3def83e3 |
| rot-d3 | frame_sample | 65536 | default | memory | stim | 66 MiB / 66 MiB | 38 MiB / 38 MiB | 1.74 | loss | 3def83e3 |
| rot-d5 | frame_first | 1 | packed | memory | xtim | 66 MiB / 66 MiB | 38 MiB / 38 MiB | 1.74 | loss | 3def83e3 |
| rot-d5 | frame_first | 1024 | packed | memory | xtim | 66 MiB / 66 MiB | 38 MiB / 38 MiB | 1.74 | loss | 3def83e3 |
| rot-d5 | frame_first | 65536 | packed | memory | xtim | 66 MiB / 66 MiB | 38 MiB / 38 MiB | 1.74 | loss | 3def83e3 |
| rot-d5 | frame_sample | 1 | packed | memory | xtim | 66 MiB / 66 MiB | 38 MiB / 38 MiB | 1.74 | loss | 3def83e3 |
| rot-d5 | frame_sample | 1024 | packed | memory | xtim | 66 MiB / 66 MiB | 38 MiB / 38 MiB | 1.74 | loss | 3def83e3 |
| rot-d5 | frame_sample | 64 | packed | memory | xtim | 66 MiB / 66 MiB | 38 MiB / 38 MiB | 1.74 | loss | 3def83e3 |
| rot-d5 | frame_sample | 65536 | packed | memory | xtim | 66 MiB / 66 MiB | 38 MiB / 38 MiB | 1.74 | loss | 3def83e3 |
| rot-d5 | frame_setup |  |  | memory | xtim | 66 MiB / 66 MiB | 38 MiB / 38 MiB | 1.74 | loss | 3def83e3 |
| rot-d5 | measure_sample | 65536 | packed | memory | stim | 66 MiB / 66 MiB | 38 MiB / 38 MiB | 1.73 | loss | 3def83e3 |
| rot-d5 | frame_sample | 65536 | packed | memory | stim | 66 MiB / 66 MiB | 38 MiB / 39 MiB | 1.72 | loss | 3def83e3 |
| rot-d21 | one_shot |  |  | memory | stim | 72 MiB / 72 MiB | 42 MiB / 42 MiB | 1.71 | loss | 3def83e3 |
| rot-d21 | one_shot_again |  |  | memory | stim | 72 MiB / 72 MiB | 42 MiB / 42 MiB | 1.71 | loss | 3def83e3 |
| rot-d5 | frame_first | 65536 | packed | memory | stim | 66 MiB / 66 MiB | 39 MiB / 39 MiB | 1.69 | loss | 3def83e3 |
| rep-d9 | frame_sample | 65536 | default | memory | stim | 68 MiB / 69 MiB | 41 MiB / 40 MiB | 1.68 | loss | 3def83e3 |
| rep-d9 | dem_sample | 1048576 | packed | memory | xtim | 80 MiB / 80 MiB | 48 MiB / 48 MiB | 1.67 | loss | 3def83e3 |
| rep-d81 | frame_sample | 1024 | default | memory | stim | 72 MiB / 72 MiB | 43 MiB / 44 MiB | 1.67 | loss | 3def83e3 |
| rot-d3 | frame_sample | 1048576 | packed | memory | xtim | 68 MiB / 67 MiB | 41 MiB / 40 MiB | 1.67 | loss | 3def83e3 |
| fresh-rot-d5 | measure_sample | 65536 | packed | memory | stim | 66 MiB / 66 MiB | 40 MiB / 40 MiB | 1.65 | loss | 3def83e3 |
| rot-d21 | frame_sample | 1024 | packed | memory | stim | 72 MiB / 72 MiB | 44 MiB / 44 MiB | 1.64 | loss | 3def83e3 |
| fresh-rot-d5 | frame_first | 65536 | packed | memory | stim | 66 MiB / 66 MiB | 40 MiB / 41 MiB | 1.63 | loss | 3def83e3 |
| fresh-rot-d5 | frame_sample | 65536 | packed | memory | stim | 66 MiB / 66 MiB | 41 MiB / 40 MiB | 1.63 | loss | 3def83e3 |
| fresh-rot-d11 | build |  |  | memory | stim | 48 MiB / 48 MiB | 30 MiB / 30 MiB | 1.60 | loss | 3def83e3 |
| fresh-rot-d5 | build |  |  | memory | stim | 48 MiB / 48 MiB | 30 MiB / 30 MiB | 1.60 | loss | 3def83e3 |
| rot-d5 | dem_sample | 1048576 | packed | memory | xtim | 84 MiB / 84 MiB | 53 MiB / 53 MiB | 1.59 | loss | 3def83e3 |
| rot-d11-biased | build |  |  | memory | stim | 46 MiB / 48 MiB | 30 MiB / 30 MiB | 1.57 | loss | 3def83e3 |
| rot-d21 | frame_first | 1024 | packed | memory | stim | 72 MiB / 72 MiB | 46 MiB / 46 MiB | 1.57 | loss | 3def83e3 |
| rep-d9 | frame_sample | 1048576 | packed | memory | xtim | 75 MiB / 74 MiB | 47 MiB / 48 MiB | 1.56 | loss | 3def83e3 |
| rot-d5 | frame_sample | 65536 | default | memory | stim | 71 MiB / 70 MiB | 45 MiB / 45 MiB | 1.56 | loss | 3def83e3 |
| rot-d11-biased | dem |  |  | memory | xtim | 71 MiB / 71 MiB | 46 MiB / 46 MiB | 1.55 | loss | 3def83e3 |
| rot-d11 | dem |  |  | memory | xtim | 71 MiB / 71 MiB | 46 MiB / 46 MiB | 1.55 | loss | 3def83e3 |
| rep-d9 | build |  |  | memory | stim | 46 MiB / 46 MiB | 30 MiB / 30 MiB | 1.53 | loss | 3def83e3 |
| rot-d11 | build |  |  | memory | stim | 46 MiB / 46 MiB | 30 MiB / 30 MiB | 1.53 | loss | 3def83e3 |
| rot-d11-p0.01 | build |  |  | memory | stim | 46 MiB / 46 MiB | 30 MiB / 30 MiB | 1.53 | loss | 3def83e3 |
| rot-d3 | build |  |  | memory | stim | 46 MiB / 46 MiB | 30 MiB / 30 MiB | 1.53 | loss | 3def83e3 |
| rot-d5 | build |  |  | memory | stim | 46 MiB / 46 MiB | 30 MiB / 30 MiB | 1.53 | loss | 3def83e3 |
| rot-d21 | frame_sample | 1024 | default | memory | stim | 78 MiB / 78 MiB | 51 MiB / 51 MiB | 1.52 | loss | 3def83e3 |
| rot-d11-p0.01 | dem |  |  | memory | xtim | 71 MiB / 71 MiB | 46 MiB / 48 MiB | 1.52 | loss | 3def83e3 |
| rot-d5-r1000 | measure_sample | 1024 | packed | memory | stim | 102 MiB / 102 MiB | 68 MiB / 67 MiB | 1.52 | loss | 3def83e3 |
| fresh-rot-d5 | frame_sample | 1048576 | packed | memory | xtim | 79 MiB / 79 MiB | 53 MiB / 53 MiB | 1.50 | loss | 3def83e3 |
| fresh-rot-d5 | build |  |  | memory | xtim | 48 MiB / 48 MiB | 32 MiB / 32 MiB | 1.50 | loss | 3def83e3 |
| rot-d5 | dem_sample | 65536 | packed | memory | stim | 70 MiB / 72 MiB | 47 MiB / 48 MiB | 1.50 | loss | 3def83e3 |
| fresh-rot-d5 | frame_sample | 65536 | default | memory | stim | 70 MiB / 70 MiB | 47 MiB / 47 MiB | 1.49 | loss | 3def83e3 |
| rot-d11-biased | dem_sample | 64 | packed | memory | xtim | 72 MiB / 72 MiB | 48 MiB / 48 MiB | 1.49 | loss | 3def83e3 |
| rot-d11-biased | dem_sample | 1024 | packed | memory | xtim | 72 MiB / 71 MiB | 48 MiB / 48 MiB | 1.49 | loss | 3def83e3 |
| rot-d11-p0.01 | dem_sample | 1 | packed | memory | xtim | 72 MiB / 71 MiB | 48 MiB / 48 MiB | 1.49 | loss | 3def83e3 |
| rot-d11 | dem_sample | 1024 | packed | memory | xtim | 72 MiB / 71 MiB | 48 MiB / 48 MiB | 1.49 | loss | 3def83e3 |
| rot-d11 | dem_first | 1024 | packed | memory | xtim | 71 MiB / 71 MiB | 48 MiB / 48 MiB | 1.49 | loss | 3def83e3 |
| rot-d11-p0.01 | dem_sample | 64 | packed | memory | xtim | 71 MiB / 71 MiB | 48 MiB / 48 MiB | 1.49 | loss | 3def83e3 |
| rot-d11-p0.01 | dem_sample | 1024 | packed | memory | xtim | 71 MiB / 71 MiB | 48 MiB / 48 MiB | 1.49 | loss | 3def83e3 |
| rot-d11-biased | dem_first | 1 | packed | memory | xtim | 71 MiB / 71 MiB | 48 MiB / 48 MiB | 1.49 | loss | 3def83e3 |
| rot-d11-biased | dem_first | 1024 | packed | memory | xtim | 71 MiB / 71 MiB | 48 MiB / 48 MiB | 1.49 | loss | 3def83e3 |
| rot-d11-biased | dem_setup |  |  | memory | xtim | 71 MiB / 71 MiB | 48 MiB / 48 MiB | 1.49 | loss | 3def83e3 |
| rot-d11-p0.01 | dem_first | 1024 | packed | memory | xtim | 71 MiB / 71 MiB | 48 MiB / 48 MiB | 1.49 | loss | 3def83e3 |
| rot-d11 | dem_sample | 1 | packed | memory | xtim | 71 MiB / 71 MiB | 48 MiB / 48 MiB | 1.49 | loss | 3def83e3 |
| rot-d11 | dem_first | 1 | packed | memory | xtim | 71 MiB / 71 MiB | 48 MiB / 48 MiB | 1.49 | loss | 3def83e3 |
| rot-d11-p0.01 | dem_first | 1 | packed | memory | xtim | 71 MiB / 71 MiB | 48 MiB / 48 MiB | 1.49 | loss | 3def83e3 |
| rot-d11-p0.01 | dem_setup |  |  | memory | xtim | 71 MiB / 71 MiB | 48 MiB / 48 MiB | 1.49 | loss | 3def83e3 |
| rot-d11 | dem_sample | 64 | packed | memory | xtim | 71 MiB / 71 MiB | 48 MiB / 48 MiB | 1.49 | loss | 3def83e3 |
| rot-d11 | dem_setup |  |  | memory | xtim | 71 MiB / 71 MiB | 48 MiB / 48 MiB | 1.49 | loss | 3def83e3 |
| rot-d11-biased | dem_sample | 1 | packed | memory | xtim | 71 MiB / 71 MiB | 48 MiB / 48 MiB | 1.49 | loss | 3def83e3 |
| rot-d5 | frame_sample | 1048576 | packed | memory | xtim | 79 MiB / 79 MiB | 53 MiB / 53 MiB | 1.48 | loss | 3def83e3 |
| rot-d5 | dem_first | 65536 | packed | memory | stim | 70 MiB / 70 MiB | 47 MiB / 47 MiB | 1.48 | loss | 3def83e3 |
| rot-d11 | dem_sample | 65536 | packed | memory | xtim | 81 MiB / 81 MiB | 55 MiB / 55 MiB | 1.47 | loss | 3def83e3 |
| rot-d11-biased | dem_sample | 65536 | packed | memory | xtim | 81 MiB / 81 MiB | 55 MiB / 55 MiB | 1.46 | loss | 3def83e3 |
| rot-d11 | dem_first | 65536 | packed | memory | xtim | 81 MiB / 80 MiB | 55 MiB / 56 MiB | 1.45 | loss | 3def83e3 |
| rot-d11-biased | dem_first | 65536 | packed | memory | xtim | 81 MiB / 81 MiB | 56 MiB / 56 MiB | 1.45 | loss | 3def83e3 |
| rep-d9 | build |  |  | memory | xtim | 46 MiB / 46 MiB | 32 MiB / 32 MiB | 1.44 | loss | 3def83e3 |
| rot-d3 | build |  |  | memory | xtim | 46 MiB / 46 MiB | 32 MiB / 32 MiB | 1.44 | loss | 3def83e3 |
| rot-d5 | build |  |  | memory | xtim | 46 MiB / 46 MiB | 32 MiB / 32 MiB | 1.44 | loss | 3def83e3 |
| rot-d5-r1000 | frame_sample | 1024 | packed | memory | stim | 93 MiB / 93 MiB | 65 MiB / 66 MiB | 1.43 | loss | 3def83e3 |
| fresh-rot-d11 | build |  |  | memory | xtim | 48 MiB / 48 MiB | 34 MiB / 34 MiB | 1.41 | loss | 3def83e3 |
| rot-d5 | dem_sample | 65536 | default | memory | stim | 76 MiB / 75 MiB | 54 MiB / 54 MiB | 1.40 | loss | 3def83e3 |
| rot-d3-r5000 | measure_sample | 1024 | packed | memory | stim | 155 MiB / 156 MiB | 112 MiB / 112 MiB | 1.39 | loss | 3def83e3 |
| rot-d11-biased | build |  |  | memory | xtim | 46 MiB / 48 MiB | 34 MiB / 34 MiB | 1.38 | loss | 3def83e3 |
| rot-d5-r1000 | frame_sample | 64 | default | memory | stim | 85 MiB / 85 MiB | 62 MiB / 62 MiB | 1.38 | loss | 3def83e3 |
| rot-d11-p0.01 | dem_sample | 65536 | packed | memory | xtim | 80 MiB / 81 MiB | 58 MiB / 59 MiB | 1.37 | loss | 3def83e3 |
| rot-d11-p0.01 | dem_first | 65536 | packed | memory | xtim | 80 MiB / 81 MiB | 59 MiB / 59 MiB | 1.36 | loss | 3def83e3 |
| rot-d5-r1000 | measure_sample | 64 | default | memory | stim | 93 MiB / 92 MiB | 69 MiB / 68 MiB | 1.36 | loss | 3def83e3 |
| rot-d5-r1000 | frame_sample | 1 | default | memory | stim | 84 MiB / 83 MiB | 62 MiB / 62 MiB | 1.36 | loss | 3def83e3 |
| rot-d11 | build |  |  | memory | xtim | 46 MiB / 46 MiB | 34 MiB / 34 MiB | 1.35 | loss | 3def83e3 |
| rot-d11-p0.01 | build |  |  | memory | xtim | 46 MiB / 46 MiB | 34 MiB / 34 MiB | 1.35 | loss | 3def83e3 |
| rot-d5-r1000 | one_shot_again |  |  | memory | stim | 89 MiB / 90 MiB | 66 MiB / 66 MiB | 1.35 | loss | 3def83e3 |
| rot-d5-r1000 | one_shot |  |  | memory | stim | 89 MiB / 89 MiB | 66 MiB / 67 MiB | 1.34 | loss | 3def83e3 |
| rot-d5-r1000 | frame_sample | 64 | packed | memory | stim | 83 MiB / 83 MiB | 62 MiB / 62 MiB | 1.34 | loss | 3def83e3 |
| rot-d5-r1000 | frame_sample | 1 | packed | memory | stim | 84 MiB / 83 MiB | 62 MiB / 62 MiB | 1.34 | loss | 3def83e3 |
| rep-d81 | build |  |  | memory | stim | 48 MiB / 48 MiB | 36 MiB / 36 MiB | 1.33 | loss | 3def83e3 |
| rot-d3 | decoder_setup |  |  | memory | pymatching | 106 MiB / 106 MiB | 80 MiB / 80 MiB | 1.33 | loss | 3def83e3 |
| rep-d9 | decoder_setup |  |  | memory | pymatching | 106 MiB / 106 MiB | 80 MiB / 80 MiB | 1.32 | loss | 3def83e3 |
| rep-d81 | decoder_setup |  |  | memory | pymatching | 114 MiB / 114 MiB | 86 MiB / 86 MiB | 1.32 | loss | 3def83e3 |
| rot-d5 | decoder_setup |  |  | memory | pymatching | 106 MiB / 105 MiB | 80 MiB / 80 MiB | 1.32 | loss | 3def83e3 |
| rot-d21 | build |  |  | memory | stim | 50 MiB / 50 MiB | 38 MiB / 38 MiB | 1.32 | loss | 3def83e3 |
| rot-d11 | measure_sample | 65536 | packed | memory | stim | 88 MiB / 88 MiB | 67 MiB / 67 MiB | 1.31 | loss | 3def83e3 |
| rot-d11-p0.01 | measure_sample | 65536 | packed | memory | stim | 87 MiB / 88 MiB | 67 MiB / 67 MiB | 1.31 | loss | 3def83e3 |
| rot-d5-r1000 | measure_sample | 64 | packed | memory | stim | 89 MiB / 89 MiB | 68 MiB / 69 MiB | 1.31 | loss | 3def83e3 |
| rot-d11-biased | measure_sample | 65536 | packed | memory | stim | 89 MiB / 88 MiB | 68 MiB / 67 MiB | 1.31 | loss | 3def83e3 |
| rot-d5-r1000 | frame_setup |  |  | memory | stim | 83 MiB / 83 MiB | 64 MiB / 64 MiB | 1.30 | loss | 3def83e3 |
| rot-d5-r1000 | frame_first | 1 | packed | memory | stim | 83 MiB / 83 MiB | 64 MiB / 64 MiB | 1.30 | loss | 3def83e3 |
| rot-d5-r1000 | frame_sample | 1024 | default | memory | stim | 114 MiB / 114 MiB | 88 MiB / 88 MiB | 1.29 | loss | 3def83e3 |
| rot-d11-biased | decoder_setup |  |  | memory | pymatching | 106 MiB / 106 MiB | 82 MiB / 82 MiB | 1.29 | loss | 3def83e3 |
| rot-d5-r1000 | measure_sample | 1 | packed | memory | stim | 87 MiB / 87 MiB | 68 MiB / 68 MiB | 1.28 | loss | 3def83e3 |
| rot-d5-r1000 | measure_sample | 1 | default | memory | stim | 87 MiB / 87 MiB | 68 MiB / 68 MiB | 1.28 | loss | 3def83e3 |
| rot-d3-r5000 | measure_sample | 64 | default | memory | stim | 139 MiB / 139 MiB | 112 MiB / 112 MiB | 1.24 | loss | 3def83e3 |
| rot-d3-r5000 | frame_sample | 64 | default | memory | stim | 122 MiB / 122 MiB | 99 MiB / 99 MiB | 1.23 | loss | 3def83e3 |
| rot-d5-r1000 | frame_first | 1024 | packed | memory | stim | 93 MiB / 93 MiB | 76 MiB / 76 MiB | 1.23 | loss | 3def83e3 |
| rot-d3-r5000 | frame_sample | 1 | packed | memory | stim | 120 MiB / 120 MiB | 98 MiB / 99 MiB | 1.22 | loss | 3def83e3 |
| rot-d3-r5000 | frame_sample | 64 | packed | memory | stim | 120 MiB / 120 MiB | 99 MiB / 98 MiB | 1.22 | loss | 3def83e3 |
| rot-d3-r5000 | frame_sample | 1 | default | memory | stim | 120 MiB / 120 MiB | 98 MiB / 99 MiB | 1.22 | loss | 3def83e3 |
| rot-d11 | decoder_setup |  |  | memory | pymatching | 106 MiB / 106 MiB | 88 MiB / 88 MiB | 1.20 | loss | 3def83e3 |
| rot-d11-p0.01 | decoder_setup |  |  | memory | pymatching | 106 MiB / 106 MiB | 88 MiB / 88 MiB | 1.20 | loss | 3def83e3 |
| rot-d3-r5000 | frame_sample | 1024 | packed | memory | stim | 138 MiB / 139 MiB | 116 MiB / 116 MiB | 1.20 | loss | 3def83e3 |
| rot-d5-r1000 | read |  |  | memory | stim | 86 MiB / 86 MiB | 72 MiB / 72 MiB | 1.19 | loss | 3def83e3 |
| rot-d21 | dem |  |  | memory | stim | 114 MiB / 113 MiB | 95 MiB / 95 MiB | 1.19 | loss | 3def83e3 |
| rot-d3-r5000 | measure_sample | 64 | packed | memory | stim | 133 MiB / 133 MiB | 112 MiB / 112 MiB | 1.19 | loss | 3def83e3 |
| rot-d5-r1000 | build |  |  | memory | stim | 68 MiB / 68 MiB | 58 MiB / 57 MiB | 1.18 | loss | 3def83e3 |
| rot-d3-r5000 | one_shot_again |  |  | memory | stim | 136 MiB / 136 MiB | 116 MiB / 116 MiB | 1.17 | loss | 3def83e3 |
| rot-d3-r5000 | one_shot |  |  | memory | stim | 136 MiB / 136 MiB | 116 MiB / 116 MiB | 1.17 | loss | 3def83e3 |
| rot-d11-biased | frame_first | 65536 | packed | memory | xtim | 75 MiB / 76 MiB | 65 MiB / 64 MiB | 1.17 | loss | 3def83e3 |
| fresh-rot-d11 | frame_first | 65536 | packed | memory | xtim | 76 MiB / 75 MiB | 65 MiB / 64 MiB | 1.16 | loss | 3def83e3 |
| fresh-rot-d11 | frame_sample | 65536 | packed | memory | xtim | 76 MiB / 75 MiB | 65 MiB / 65 MiB | 1.16 | loss | 3def83e3 |
| rot-d11-biased | frame_sample | 65536 | packed | memory | xtim | 75 MiB / 75 MiB | 65 MiB / 64 MiB | 1.15 | loss | 3def83e3 |
| rot-d3-r5000 | frame_first | 1 | packed | memory | stim | 120 MiB / 119 MiB | 104 MiB / 104 MiB | 1.15 | loss | 3def83e3 |
| fresh-rot-d11 | frame_first | 1 | packed | memory | xtim | 66 MiB / 66 MiB | 58 MiB / 58 MiB | 1.14 | loss | 3def83e3 |
| fresh-rot-d11 | frame_first | 1024 | packed | memory | xtim | 66 MiB / 66 MiB | 58 MiB / 58 MiB | 1.14 | loss | 3def83e3 |
| fresh-rot-d11 | frame_sample | 1 | packed | memory | xtim | 66 MiB / 66 MiB | 58 MiB / 58 MiB | 1.14 | loss | 3def83e3 |
| fresh-rot-d11 | frame_sample | 1024 | packed | memory | xtim | 66 MiB / 66 MiB | 58 MiB / 58 MiB | 1.14 | loss | 3def83e3 |
| fresh-rot-d11 | frame_sample | 64 | packed | memory | xtim | 66 MiB / 66 MiB | 58 MiB / 58 MiB | 1.14 | loss | 3def83e3 |
| fresh-rot-d11 | frame_setup |  |  | memory | xtim | 66 MiB / 66 MiB | 58 MiB / 58 MiB | 1.14 | loss | 3def83e3 |
| rot-d11-biased | frame_first | 1 | packed | memory | xtim | 66 MiB / 66 MiB | 58 MiB / 58 MiB | 1.14 | loss | 3def83e3 |
| rot-d11-biased | frame_first | 1024 | packed | memory | xtim | 66 MiB / 66 MiB | 58 MiB / 58 MiB | 1.14 | loss | 3def83e3 |
| rot-d11-biased | frame_sample | 1 | packed | memory | xtim | 66 MiB / 66 MiB | 58 MiB / 58 MiB | 1.14 | loss | 3def83e3 |
| rot-d11-biased | frame_sample | 1024 | packed | memory | xtim | 66 MiB / 66 MiB | 58 MiB / 58 MiB | 1.14 | loss | 3def83e3 |
| rot-d11-biased | frame_sample | 64 | packed | memory | xtim | 66 MiB / 66 MiB | 58 MiB / 58 MiB | 1.14 | loss | 3def83e3 |
| rot-d11-biased | frame_setup |  |  | memory | xtim | 66 MiB / 66 MiB | 58 MiB / 58 MiB | 1.14 | loss | 3def83e3 |
| rot-d3-r5000 | frame_setup |  |  | memory | stim | 120 MiB / 119 MiB | 105 MiB / 106 MiB | 1.13 | loss | 3def83e3 |
| rot-d3-r5000 | measure_sample | 1 | packed | memory | stim | 127 MiB / 127 MiB | 112 MiB / 112 MiB | 1.13 | loss | 3def83e3 |
| rot-d11 | dem_sample | 1048576 | packed | memory | xtim | 237 MiB / 238 MiB | 210 MiB / 209 MiB | 1.13 | loss | 3def83e3 |
| rot-d11-biased | dem_sample | 1048576 | packed | memory | xtim | 237 MiB / 238 MiB | 210 MiB / 210 MiB | 1.13 | loss | 3def83e3 |
| rot-d3-r5000 | frame_first | 1024 | packed | memory | stim | 138 MiB / 138 MiB | 123 MiB / 122 MiB | 1.13 | loss | 3def83e3 |
| rot-d3-r5000 | measure_sample | 1 | default | memory | stim | 126 MiB / 127 MiB | 112 MiB / 113 MiB | 1.13 | loss | 3def83e3 |
| rep-d81 | measure_sample | 65536 | packed | memory | stim | 170 MiB / 170 MiB | 151 MiB / 151 MiB | 1.12 | loss | 3def83e3 |
| rep-d81 | dem_first | 1 | packed | memory | xtim | 80 MiB / 80 MiB | 71 MiB / 71 MiB | 1.12 | loss | 3def83e3 |
| rep-d81 | dem_first | 1024 | packed | memory | xtim | 80 MiB / 80 MiB | 71 MiB / 71 MiB | 1.12 | loss | 3def83e3 |
| rot-d3-r5000 | frame_sample | 1024 | default | memory | stim | 174 MiB / 173 MiB | 155 MiB / 155 MiB | 1.12 | loss | 3def83e3 |
| rep-d81 | dem |  |  | memory | xtim | 80 MiB / 80 MiB | 71 MiB / 71 MiB | 1.12 | loss | 3def83e3 |
| rep-d81 | dem_sample | 1024 | packed | memory | xtim | 80 MiB / 80 MiB | 71 MiB / 72 MiB | 1.12 | loss | 3def83e3 |
| rep-d81 | dem_sample | 1 | packed | memory | xtim | 80 MiB / 80 MiB | 72 MiB / 71 MiB | 1.12 | loss | 3def83e3 |
| rot-d11-p0.01 | dem_sample | 1048576 | packed | memory | xtim | 237 MiB / 239 MiB | 213 MiB / 213 MiB | 1.12 | loss | 3def83e3 |
| rep-d81 | dem_sample | 64 | packed | memory | xtim | 80 MiB / 80 MiB | 72 MiB / 71 MiB | 1.11 | loss | 3def83e3 |
| rep-d81 | dem_setup |  |  | memory | xtim | 80 MiB / 80 MiB | 72 MiB / 72 MiB | 1.11 | loss | 3def83e3 |
| rot-d21 | dem_sample | 1024 | default | memory | stim | 118 MiB / 116 MiB | 106 MiB / 106 MiB | 1.11 | loss | 3def83e3 |
| rot-d3-r5000 | read |  |  | memory | stim | 152 MiB / 152 MiB | 138 MiB / 138 MiB | 1.10 | loss | 3def83e3 |
| rep-d81 | dem_sample | 65536 | packed | memory | xtim | 131 MiB / 132 MiB | 119 MiB / 120 MiB | 1.10 | loss | 3def83e3 |
| rot-d5-r1000 | dem_sample | 1024 | default | memory | stim | 216 MiB / 214 MiB | 196 MiB / 196 MiB | 1.10 | loss | 3def83e3 |
| rep-d81 | dem_first | 65536 | packed | memory | xtim | 131 MiB / 131 MiB | 119 MiB / 119 MiB | 1.10 | loss | 3def83e3 |
| rot-d5-r1000 | dem_sample | 64 | default | memory | stim | 210 MiB / 211 MiB | 195 MiB / 195 MiB | 1.08 | loss | 3def83e3 |
| rot-d5-r1000 | dem_sample | 1 | packed | memory | stim | 209 MiB / 210 MiB | 195 MiB / 195 MiB | 1.07 | loss | 3def83e3 |
| rot-d5-r1000 | dem_sample | 1 | default | memory | stim | 210 MiB / 209 MiB | 195 MiB / 195 MiB | 1.07 | loss | 3def83e3 |
| rot-d5-r1000 | dem_sample | 64 | packed | memory | stim | 210 MiB / 209 MiB | 195 MiB / 196 MiB | 1.07 | loss | 3def83e3 |
| rot-d5-r1000 | dem_sample | 1024 | packed | memory | stim | 209 MiB / 210 MiB | 196 MiB / 195 MiB | 1.07 | loss | 3def83e3 |
| rot-d21 | dem_sample | 64 | packed | memory | stim | 113 MiB / 114 MiB | 106 MiB / 106 MiB | 1.07 | loss | 3def83e3 |
| rot-d21 | dem_sample | 64 | default | memory | stim | 112 MiB / 115 MiB | 106 MiB / 106 MiB | 1.07 | loss | 3def83e3 |
| rot-d21 | dem_sample | 1 | default | memory | stim | 113 MiB / 113 MiB | 106 MiB / 107 MiB | 1.07 | loss | 3def83e3 |
| rot-d21 | dem_sample | 1 | packed | memory | stim | 113 MiB / 112 MiB | 105 MiB / 106 MiB | 1.07 | loss | 3def83e3 |
| rot-d21 | dem_sample | 1024 | packed | memory | stim | 113 MiB / 113 MiB | 106 MiB / 107 MiB | 1.06 | loss | 3def83e3 |
| rot-d11-biased | frame_sample | 1048576 | packed | memory | xtim | 231 MiB / 232 MiB | 219 MiB / 219 MiB | 1.06 | loss | 3def83e3 |
| fresh-rot-d11 | frame_sample | 1048576 | packed | memory | xtim | 232 MiB / 232 MiB | 220 MiB / 220 MiB | 1.05 | loss | 3def83e3 |
| rot-d3-r5000 | dem |  |  | memory | stim | 279 MiB / 281 MiB | 267 MiB / 266 MiB | 1.05 | loss | 3def83e3 |
| rot-d11 | frame_first | 65536 | packed | memory | xtim | 75 MiB / 74 MiB | 72 MiB / 72 MiB | 1.04 | loss | 3def83e3 |
| rot-d11 | frame_sample | 65536 | packed | memory | xtim | 75 MiB / 74 MiB | 72 MiB / 72 MiB | 1.04 | loss | 3def83e3 |
| rot-d11-p0.01 | frame_first | 65536 | packed | memory | xtim | 76 MiB / 75 MiB | 73 MiB / 72 MiB | 1.04 | loss | 3def83e3 |
| rot-d11-p0.01 | frame_sample | 65536 | packed | memory | xtim | 75 MiB / 74 MiB | 72 MiB / 72 MiB | 1.03 | loss | 3def83e3 |
| rep-d81 | build |  |  | memory | xtim | 48 MiB / 48 MiB | 47 MiB / 47 MiB | 1.02 | tie | 3def83e3 |
| rot-d11 | frame_sample | 1048576 | packed | memory | xtim | 231 MiB / 232 MiB | 227 MiB / 228 MiB | 1.02 | tie | 3def83e3 |
| rep-d81 | dem_sample | 1048576 | packed | memory | xtim | 902 MiB / 902 MiB | 888 MiB / 888 MiB | 1.02 | tie | 3def83e3 |
| rot-d11-p0.01 | frame_sample | 1048576 | packed | memory | xtim | 232 MiB / 231 MiB | 228 MiB / 228 MiB | 1.01 | tie | 3def83e3 |
| fresh-rot-d11 | measure_sample | 65536 | packed | memory | stim | 88 MiB / 88 MiB | 87 MiB / 86 MiB | 1.01 | tie | 3def83e3 |
| rot-d21 | measure_sample | 65536 | packed | memory | stim | 224 MiB / 223 MiB | 220 MiB / 221 MiB | 1.01 | tie | 3def83e3 |
| rot-d3-r5000 | build |  |  | memory | stim | 100 MiB / 100 MiB | 99 MiB / 99 MiB | 1.01 | tie | 3def83e3 |
| rot-d5-r1000 | dem_sample | 65536 | packed | memory | xtim | 380 MiB / 381 MiB | 376 MiB / 376 MiB | 1.01 | tie | 3def83e3 |
| rot-d5-r1000 | decode | 1 |  | memory | pymatching | 356 MiB / 356 MiB | 353 MiB / 355 MiB | 1.01 | tie | 3def83e3 |
| rot-d21 | dem_sample | 1048576 | packed | memory | xtim | 1,264 MiB / 1,264 MiB | 1,265 MiB / 1,264 MiB | 1.00 | tie | 3def83e3 |
| rot-d11-biased | decode | 1048576 |  | memory | pymatching | 3,409 MiB / 3,408 MiB | 3,418 MiB / 3,419 MiB | 1.00 | tie | 3def83e3 |
| rot-d11 | decode | 1048576 |  | memory | pymatching | 4,657 MiB / 4,656 MiB | 4,671 MiB / 4,671 MiB | 1.00 | tie | 3def83e3 |
| rot-d5-r1000 | decode | 65536 |  | memory | pymatching | 5,155 MiB / 5,156 MiB | 5,176 MiB / 5,176 MiB | 1.00 | tie | 3def83e3 |
| rot-d21 | decode | 65536 |  | memory | pymatching | 2,292 MiB / 2,292 MiB | 2,312 MiB / 2,312 MiB | 0.99 | tie | 3def83e3 |
| rot-d11 | frame_setup |  |  | memory | xtim | 66 MiB / 66 MiB | 67 MiB / 67 MiB | 0.99 | tie | 3def83e3 |
| rot-d3-r5000 | dem_sample | 1024 | packed | memory | stim | 281 MiB / 282 MiB | 287 MiB / 286 MiB | 0.98 | tie | 3def83e3 |
| rot-d5 | decode | 1048576 |  | memory | pymatching | 446 MiB / 446 MiB | 456 MiB / 455 MiB | 0.98 | tie | 3def83e3 |
| rot-d5-r1000 | decode | 1024 |  | memory | pymatching | 356 MiB / 356 MiB | 353 MiB / 376 MiB | 0.98 | tie | 3def83e3 |
| rot-d3-r5000 | dem_sample | 1 | default | memory | stim | 281 MiB / 280 MiB | 287 MiB / 286 MiB | 0.98 | tie | 3def83e3 |
| rot-d3-r5000 | dem_sample | 64 | default | memory | stim | 281 MiB / 279 MiB | 287 MiB / 287 MiB | 0.98 | tie | 3def83e3 |
| rot-d11 | frame_sample | 64 | packed | memory | xtim | 66 MiB / 66 MiB | 68 MiB / 67 MiB | 0.98 | tie | 3def83e3 |
| rot-d11 | frame_first | 1024 | packed | memory | xtim | 66 MiB / 66 MiB | 68 MiB / 67 MiB | 0.98 | tie | 3def83e3 |
| rot-d3-r5000 | dem_sample | 64 | packed | memory | stim | 280 MiB / 280 MiB | 287 MiB / 286 MiB | 0.98 | tie | 3def83e3 |
| rot-d5-r1000 | dem_first | 65536 | packed | memory | xtim | 368 MiB / 366 MiB | 376 MiB / 376 MiB | 0.98 | tie | 3def83e3 |
| rot-d3-r5000 | dem_sample | 1 | packed | memory | stim | 278 MiB / 278 MiB | 287 MiB / 286 MiB | 0.97 | tie | 3def83e3 |
| rot-d11 | frame_sample | 1024 | packed | memory | xtim | 66 MiB / 66 MiB | 68 MiB / 68 MiB | 0.97 | tie | 3def83e3 |
| rot-d21 | dem_first | 65536 | packed | memory | xtim | 180 MiB / 181 MiB | 182 MiB / 199 MiB | 0.95 | tie | 3def83e3 |

## W15: rows without a time for one tool (18)

| circuit | step | batch | output | mode | against | sdim | other | factor | verdict | sdim commit |
|---|---|---:|---|---|---|---:|---:|---:|---|---|
| rep-d81 | dem_sample | 1048576 | default | warm | xtim | - / - | 639.2 ns / 678.2 ns | - | failed (too large: 6.9 GB, over 2.0 GB, packed output runs here) | 3def83e3 |
| rep-d81 | frame_sample | 1048576 | default | warm | xtim | - / - | 873.4 ns / 878.8 ns | - | failed (too large: 6.9 GB, over 2.0 GB, packed output runs here) | 3def83e3 |
| rot-d21 | dem_sample | 1048576 | default | warm | xtim | - / - | 1,806.6 ns / 1,751.2 ns | - | failed (too large: 9.7 GB, over 2.0 GB, packed output runs here) | 3def83e3 |
| rot-d21 | frame_sample | 1048576 | default | warm | xtim | - / - | 2,758.0 ns / 2,762.8 ns | - | failed (too large: 9.7 GB, over 2.0 GB, packed output runs here) | 3def83e3 |
| rot-d3-r5000 | dem_sample | 65536 | default | warm | stim | - / - | 159,432.6 ns / 156,945.6 ns | - | failed (too large: 2.6 GB, over 2.0 GB, packed output runs here) | 3def83e3 |
| rot-d3-r5000 | dem_sample | 65536 | default | warm | xtim | - / - | 7,927.4 ns / 7,385.8 ns | - | failed (too large: 2.6 GB, over 2.0 GB, packed output runs here) | 3def83e3 |
| rot-d3-r5000 | frame_sample | 65536 | default | warm | stim | - / - | 168,001.2 ns / 162,446.8 ns | - | failed (too large: 2.6 GB, over 2.0 GB, packed output runs here) | 3def83e3 |
| rot-d3-r5000 | frame_sample | 65536 | default | warm | xtim | - / - | 18,138.5 ns / 20,075.8 ns | - | failed (too large: 2.6 GB, over 2.0 GB, packed output runs here) | 3def83e3 |
| rot-d3-r5000 | measure_sample | 65536 | default | warm | stim | - / - | 155,758.9 ns / 170,759.4 ns | - | failed (too large: 2.6 GB, over 2.0 GB, packed output runs here) | 3def83e3 |
| rep-d81 | dem_sample | 1048576 | default | first | xtim | - / - | 700.9 ns / 698.9 ns | - | failed (too large: 6.9 GB, over 2.0 GB, packed output runs here) | 3def83e3 |
| rep-d81 | frame_sample | 1048576 | default | first | xtim | - / - | 977.0 ns / 975.8 ns | - | failed (too large: 6.9 GB, over 2.0 GB, packed output runs here) | 3def83e3 |
| rot-d21 | dem_sample | 1048576 | default | first | xtim | - / - | 2,008.3 ns / 1,953.1 ns | - | failed (too large: 9.7 GB, over 2.0 GB, packed output runs here) | 3def83e3 |
| rot-d21 | frame_sample | 1048576 | default | first | xtim | - / - | 3,303.0 ns / 3,300.0 ns | - | failed (too large: 9.7 GB, over 2.0 GB, packed output runs here) | 3def83e3 |
| rot-d3-r5000 | dem_sample | 65536 | default | first | stim | - / - | 201,502.0 ns / 202,154.4 ns | - | failed (too large: 2.6 GB, over 2.0 GB, packed output runs here) | 3def83e3 |
| rot-d3-r5000 | dem_sample | 65536 | default | first | xtim | - / - | 8,434.9 ns / 8,099.9 ns | - | failed (too large: 2.6 GB, over 2.0 GB, packed output runs here) | 3def83e3 |
| rot-d3-r5000 | frame_sample | 65536 | default | first | stim | - / - | 182,101.4 ns / 182,752.0 ns | - | failed (too large: 2.6 GB, over 2.0 GB, packed output runs here) | 3def83e3 |
| rot-d3-r5000 | frame_sample | 65536 | default | first | xtim | - / - | 20,138.4 ns / 19,797.7 ns | - | failed (too large: 2.6 GB, over 2.0 GB, packed output runs here) | 3def83e3 |
| rot-d3-r5000 | measure_sample | 65536 | default | first | stim | - / - | 183,130.2 ns / 176,143.2 ns | - | failed (too large: 2.6 GB, over 2.0 GB, packed output runs here) | 3def83e3 |

## No group: no group (41)

| circuit | step | batch | output | mode | against | sdim | other | factor | verdict | sdim commit |
|---|---|---:|---|---|---|---:|---:|---:|---|---|
| rep-d9 | dem_first | 1 | packed | first | xtim | 5,949,324.0 ns / 5,318,987.9 ns | 347,570.1 ns / 355,406.2 ns | 16.04 | loss | 3def83e3 |
| rep-d9 | dem_first | 1024 | packed | first | xtim | 5,852.5 ns / 5,191.7 ns | 371.1 ns / 355.4 ns | 15.19 | loss | 3def83e3 |
| rot-d3 | dem_first | 1 | packed | first | xtim | 6,124,952.8 ns / 6,086,656.8 ns | 426,713.1 ns / 402,637.1 ns | 14.74 | loss | 3def83e3 |
| rot-d3 | dem_first | 1024 | packed | first | xtim | 5,874.4 ns / 5,897.6 ns | 402.5 ns / 416.1 ns | 14.38 | loss | 3def83e3 |
| rot-d3 | frame_first | 1024 | packed | first | stim | 9,100.0 ns / 9,067.4 ns | 906.3 ns / 929.2 ns | 9.90 | loss | 3def83e3 |
| rep-d9 | frame_first | 1024 | packed | first | stim | 8,926.0 ns / 8,937.4 ns | 1,072.3 ns / 1,067.7 ns | 8.35 | loss | 3def83e3 |
| rot-d5 | frame_first | 1024 | packed | first | stim | 9,004.3 ns / 9,004.3 ns | 1,217.2 ns / 1,219.6 ns | 7.39 | loss | 3def83e3 |
| fresh-rot-d5 | frame_first | 1024 | packed | first | stim | 9,587.9 ns / 9,414.5 ns | 1,279.9 ns / 1,312.5 ns | 7.33 | loss | 3def83e3 |
| rot-d5 | dem_first | 1 | packed | first | xtim | 5,957,089.8 ns / 5,923,484.0 ns | 833,177.0 ns / 841,522.8 ns | 7.09 | loss | 3def83e3 |
| rot-d5 | dem_first | 1024 | packed | first | xtim | 5,808.2 ns / 5,886.1 ns | 832.3 ns / 826.2 ns | 7.05 | loss | 3def83e3 |
| rot-d3 | dem_first | 1 | packed | first | stim | 6,124,952.8 ns / 6,086,656.8 ns | 875,048.1 ns / 867,713.0 ns | 7.01 | loss | 3def83e3 |
| rep-d9 | dem_first | 1 | packed | first | stim | 5,949,324.0 ns / 5,318,987.9 ns | 844,890.0 ns / 791,937.1 ns | 6.88 | loss | 3def83e3 |
| rot-d3 | dem_first | 65536 | packed | first | xtim | 100.4 ns / 99.9 ns | 14.6 ns / 14.7 ns | 6.84 | loss | 3def83e3 |
| rot-d3 | dem_first | 1024 | packed | first | stim | 5,874.4 ns / 5,897.6 ns | 943.5 ns / 918.2 ns | 6.32 | loss | 3def83e3 |
| rot-d5 | dem_first | 1 | packed | first | stim | 5,957,089.8 ns / 5,923,484.0 ns | 1,021,459.9 ns / 1,019,466.0 ns | 5.82 | loss | 3def83e3 |
| rep-d9 | dem_first | 1024 | packed | first | stim | 5,852.5 ns / 5,191.7 ns | 1,053.1 ns / 951.9 ns | 5.51 | loss | 3def83e3 |
| rep-d9 | dem_first | 65536 | packed | first | xtim | 107.4 ns / 105.2 ns | 21.7 ns / 21.6 ns | 4.90 | loss | 3def83e3 |
| rot-d5 | dem_first | 1024 | packed | first | stim | 5,808.2 ns / 5,886.1 ns | 1,375.8 ns / 1,387.7 ns | 4.23 | loss | 3def83e3 |
| rot-d5 | dem_first | 65536 | packed | first | xtim | 113.0 ns / 113.2 ns | 44.1 ns / 44.0 ns | 2.57 | loss | 3def83e3 |
| rot-d3 | frame_first | 1 | packed | warm | stim | 23,133.9 ns / 23,487.4 ns | 11,817.9 ns / 11,669.5 ns | 1.99 | loss | 3def83e3 |
| rep-d9 | frame_first | 1 | packed | warm | stim | 31,954.8 ns / 31,286.5 ns | 16,427.1 ns / 16,512.3 ns | 1.92 | loss | 3def83e3 |
| rot-d11 | frame_first | 1024 | packed | first | stim | 10,042.2 ns / 9,965.4 ns | 5,331.6 ns / 5,257.0 ns | 1.89 | loss | 3def83e3 |
| fresh-rot-d11 | frame_first | 1024 | packed | first | stim | 10,342.5 ns / 10,115.9 ns | 5,546.0 ns / 5,545.1 ns | 1.84 | loss | 3def83e3 |
| rot-d11-biased | dem_first | 1 | packed | first | stim | 6,471,120.1 ns / 6,448,474.9 ns | 3,923,668.1 ns / 3,928,696.0 ns | 1.65 | loss | 3def83e3 |
| rep-d81 | dem_first | 1024 | packed | first | xtim | 7,683.6 ns / 7,616.0 ns | 5,056.4 ns / 4,953.7 ns | 1.53 | loss | 3def83e3 |
| rot-d5 | frame_first | 1 | packed | warm | stim | 35,771.8 ns / 35,541.6 ns | 21,689.0 ns / 25,751.1 ns | 1.51 | loss | 3def83e3 |
| rot-d11-biased | dem_first | 1 | packed | first | xtim | 6,471,120.1 ns / 6,448,474.9 ns | 4,302,718.9 ns / 4,310,793.0 ns | 1.50 | loss | 3def83e3 |
| rot-d11-biased | dem_first | 1024 | packed | first | xtim | 6,608.4 ns / 6,582.5 ns | 4,412.4 ns / 4,384.3 ns | 1.50 | loss | 3def83e3 |
| rep-d81 | dem_first | 1 | packed | first | stim | 6,941,057.0 ns / 6,939,945.0 ns | 4,682,631.0 ns / 4,609,791.1 ns | 1.49 | loss | 3def83e3 |
| rep-d81 | dem_first | 1 | packed | first | xtim | 6,941,057.0 ns / 6,939,945.0 ns | 4,773,707.1 ns / 4,767,875.2 ns | 1.45 | loss | 3def83e3 |
| rot-d11-biased | frame_first | 1024 | packed | first | stim | 10,581.7 ns / 10,580.3 ns | 7,551.3 ns / 7,535.7 ns | 1.40 | loss | 3def83e3 |
| fresh-rot-d5 | frame_first | 1 | packed | warm | stim | 33,145.8 ns / 32,792.3 ns | 23,785.9 ns / 24,867.0 ns | 1.36 | loss | 3def83e3 |
| rot-d11-p0.01 | frame_first | 1024 | packed | first | stim | 10,771.5 ns / 10,878.2 ns | 9,175.3 ns / 8,767.5 ns | 1.21 | loss | 3def83e3 |
| rot-d11 | dem_first | 1 | packed | first | stim | 6,461,452.2 ns / 6,384,071.2 ns | 5,228,273.1 ns / 6,089,573.0 ns | 1.14 | loss | 3def83e3 |
| rot-d11-p0.01 | dem_first | 1 | packed | first | stim | 6,654,194.1 ns / 6,553,007.1 ns | 5,656,199.1 ns / 6,393,068.9 ns | 1.10 | tie | 3def83e3 |
| rot-d3 | frame_first | 1024 | packed | warm | stim | 100.4 ns / 101.0 ns | 93.0 ns / 92.4 ns | 1.09 | loss | 3def83e3 |
| rot-d11-p0.01 | frame_first | 1 | packed | warm | stim | 154,982.7 ns / 153,797.8 ns | 150,567.4 ns / 143,729.9 ns | 1.05 | tie | 3def83e3 |
| rep-d9 | frame_first | 65536 | packed | first | xtim | 155.1 ns / 158.7 ns | 144.3 ns / 163.9 ns | 1.02 | tie | 3def83e3 |
| rot-d3 | frame_first | 65536 | packed | first | xtim | 149.2 ns / 149.2 ns | 142.4 ns / 217.7 ns | 0.87 | tie | 3def83e3 |
| rep-d9 | frame_first | 1024 | packed | first | xtim | 8,926.0 ns / 8,937.4 ns | 7,809.6 ns / 19,914.4 ns | 0.80 | tie | 3def83e3 |
| fresh-rot-d5 | frame_first | 1024 | packed | first | xtim | 9,587.9 ns / 9,414.5 ns | 58,991.5 ns / 9,523.0 ns | 0.58 | tie | 3def83e3 |
