# Every test sdim does not win

919 of 2557 rows are not won. Factors are sdim over the other, so above 1 sdim is slower or larger.

| group | what it is | loss | tie | no time |
|---|---|---:|---:|---:|
| W1 | first detector samples of a new circuit | 161 | 9 | 0 |
| W2 | measurement samples | 56 | 0 | 0 |
| W3 | DEM sampler set-up and first shot | 14 | 0 | 0 |
| W4 | building a circuit | 6 | 0 | 0 |
| W5 | detector samples from a DEM sampler, and from a frame sampler that exists | 24 | 17 | 0 |
| W6 | decoder set-up, decoding, and the small decoding script | 7 | 0 | 0 |
| W7 | reading text with REPEAT, and the error model from it | 7 | 0 | 0 |
| W8 | one noiseless shot on the tableau | 9 | 3 | 0 |
| W12 | peak memory that the call adds | 29 | 1 | 0 |
| W13 | peak memory that is only loaded | 473 | 25 | 0 |
| W15 | rows without a time for one tool | 0 | 0 | 18 |
| none | no group | 54 | 6 | 0 |

## W1: first detector samples of a new circuit (170)

| circuit | step | batch | output | mode | against | sdim | other | factor | verdict | sdim commit |
|---|---|---:|---|---|---|---:|---:|---:|---|---|
| rot-d3 | frame_sample | 1 | default | first | xtim | 8,891,125.9 ns / 8,727,777.1 ns | 164,537.0 ns / 160,460.1 ns | 54.21 | loss | 7cc27865 |
| rot-d3 | frame_sample | 1 | packed | first | xtim | 8,655,213.1 ns / 8,688,750.9 ns | 164,537.0 ns / 160,460.1 ns | 53.38 | loss | 7cc27865 |
| rep-d9 | frame_sample | 1 | packed | first | xtim | 8,598,892.0 ns / 8,634,086.0 ns | 172,160.8 ns / 174,186.2 ns | 49.76 | loss | 7cc27865 |
| rep-d9 | frame_sample | 1 | default | first | xtim | 8,571,832.0 ns / 8,581,253.9 ns | 172,160.8 ns / 174,186.2 ns | 49.53 | loss | 7cc27865 |
| rot-d5 | frame_sample | 1 | packed | first | xtim | 8,600,683.2 ns / 8,666,604.1 ns | 205,897.0 ns / 207,590.2 ns | 41.76 | loss | 7cc27865 |
| rot-d5 | frame_sample | 1 | default | first | xtim | 8,585,979.0 ns / 8,576,398.9 ns | 205,897.0 ns / 207,590.2 ns | 41.51 | loss | 7cc27865 |
| rep-d9 | frame_sample | 64 | default | first | xtim | 134,274.6 ns / 137,212.0 ns | 3,410.6 ns / 3,523.4 ns | 39.16 | loss | 7cc27865 |
| rep-d9 | frame_sample | 64 | packed | first | xtim | 133,485.7 ns / 133,996.0 ns | 3,410.6 ns / 3,523.4 ns | 38.58 | loss | 7cc27865 |
| rep-d9 | frame_sample | 1024 | default | first | xtim | 8,613.7 ns / 8,679.2 ns | 228.8 ns / 239.0 ns | 36.98 | loss | 7cc27865 |
| rep-d9 | frame_sample | 1024 | packed | first | xtim | 8,635.2 ns / 8,559.5 ns | 228.8 ns / 239.0 ns | 36.78 | loss | 7cc27865 |
| rot-d5 | frame_sample | 64 | packed | first | xtim | 135,012.0 ns / 136,083.2 ns | 4,098.2 ns / 4,033.9 ns | 33.34 | loss | 7cc27865 |
| rot-d3 | frame_sample | 64 | default | first | xtim | 135,761.3 ns / 137,792.5 ns | 4,148.3 ns / 4,116.4 ns | 33.10 | loss | 7cc27865 |
| rot-d5 | frame_sample | 64 | default | first | xtim | 133,989.5 ns / 134,660.3 ns | 4,098.2 ns / 4,033.9 ns | 33.04 | loss | 7cc27865 |
| rot-d3 | frame_sample | 64 | packed | first | xtim | 136,525.3 ns / 136,001.6 ns | 4,148.3 ns / 4,116.4 ns | 32.98 | loss | 7cc27865 |
| rot-d3 | frame_sample | 1024 | packed | first | xtim | 8,675.7 ns / 8,850.7 ns | 268.1 ns / 280.5 ns | 31.96 | loss | 7cc27865 |
| rot-d3 | frame_sample | 1024 | default | first | xtim | 8,754.0 ns / 8,679.4 ns | 268.1 ns / 280.5 ns | 31.80 | loss | 7cc27865 |
| rot-d5 | frame_sample | 1024 | default | first | xtim | 8,753.8 ns / 8,730.9 ns | 283.8 ns / 285.2 ns | 30.73 | loss | 7cc27865 |
| rot-d5 | frame_sample | 1024 | packed | first | xtim | 8,648.1 ns / 8,700.7 ns | 283.8 ns / 285.2 ns | 30.49 | loss | 7cc27865 |
| fresh-rot-d5 | frame_sample | 1 | packed | first | xtim | 9,332,021.9 ns / 8,946,633.0 ns | 305,719.0 ns / 319,405.9 ns | 29.27 | loss | 7cc27865 |
| fresh-rot-d5 | frame_sample | 64 | packed | first | xtim | 143,959.9 ns / 141,757.0 ns | 5,088.7 ns / 4,800.7 ns | 28.91 | loss | 7cc27865 |
| fresh-rot-d5 | frame_sample | 1 | default | first | xtim | 8,861,589.9 ns / 8,957,112.9 ns | 305,719.0 ns / 319,405.9 ns | 28.51 | loss | 7cc27865 |
| fresh-rot-d5 | frame_sample | 64 | default | first | xtim | 139,700.7 ns / 141,524.0 ns | 5,088.7 ns / 4,800.7 ns | 28.47 | loss | 7cc27865 |
| fresh-rot-d5 | frame_sample | 1024 | packed | first | xtim | 9,234.6 ns / 9,041.6 ns | 351.0 ns / 335.3 ns | 26.64 | loss | 7cc27865 |
| fresh-rot-d5 | frame_sample | 1024 | default | first | xtim | 8,947.5 ns / 9,192.4 ns | 351.0 ns / 335.3 ns | 26.45 | loss | 7cc27865 |
| rot-d3 | frame_sample | 1 | default | first | stim | 8,891,125.9 ns / 8,727,777.1 ns | 832,845.0 ns / 835,821.0 ns | 10.56 | loss | 7cc27865 |
| rep-d9 | frame_sample | 1 | packed | first | stim | 8,598,892.0 ns / 8,634,086.0 ns | 832,965.1 ns / 830,801.0 ns | 10.36 | loss | 7cc27865 |
| rot-d3 | frame_setup |  |  | first | stim | 8.68 ms / 8.78 ms | 0.845 ms / 0.844 ms | 10.34 | loss | 7cc27865 |
| rep-d9 | frame_sample | 1 | default | first | stim | 8,571,832.0 ns / 8,581,253.9 ns | 830,300.2 ns / 830,801.0 ns | 10.33 | loss | 7cc27865 |
| rot-d3 | frame_sample | 1 | packed | first | stim | 8,655,213.1 ns / 8,688,750.9 ns | 832,845.0 ns / 853,536.2 ns | 10.29 | loss | 7cc27865 |
| rot-d3 | frame_sample | 64 | default | first | stim | 135,761.3 ns / 137,792.5 ns | 13,152.1 ns / 13,569.1 ns | 10.24 | loss | 7cc27865 |
| rot-d5 | frame_sample | 1 | packed | first | stim | 8,600,683.2 ns / 8,666,604.1 ns | 846,612.0 ns / 843,376.2 ns | 10.22 | loss | 7cc27865 |
| fresh-rot-d5 | frame_sample | 1 | default | first | stim | 8,861,589.9 ns / 8,957,112.9 ns | 862,191.9 ns / 883,423.0 ns | 10.21 | loss | 7cc27865 |
| rot-d5 | frame_sample | 1 | default | first | stim | 8,585,979.0 ns / 8,576,398.9 ns | 839,037.1 ns / 843,376.2 ns | 10.20 | loss | 7cc27865 |
| rot-d3 | frame_sample | 1024 | default | first | stim | 8,754.0 ns / 8,679.4 ns | 899.6 ns / 813.8 ns | 10.20 | loss | 7cc27865 |
| rep-d9 | frame_sample | 64 | default | first | stim | 134,274.6 ns / 137,212.0 ns | 13,324.3 ns / 13,355.0 ns | 10.18 | loss | 7cc27865 |
| rep-d9 | frame_setup |  |  | first | stim | 8.6 ms / 8.6 ms | 0.85 ms / 0.849 ms | 10.12 | loss | 7cc27865 |
| rot-d5 | frame_setup |  |  | first | stim | 8.62 ms / 8.65 ms | 0.86 ms / 0.852 ms | 10.09 | loss | 7cc27865 |
| fresh-rot-d5 | frame_sample | 64 | default | first | stim | 139,700.7 ns / 141,524.0 ns | 13,726.5 ns / 14,228.8 ns | 10.06 | loss | 7cc27865 |
| rot-d3 | frame_sample | 64 | packed | first | stim | 136,525.3 ns / 136,001.6 ns | 13,152.1 ns / 13,967.7 ns | 10.06 | loss | 7cc27865 |
| fresh-rot-d5 | frame_sample | 1 | packed | first | stim | 9,332,021.9 ns / 8,946,633.0 ns | 911,085.9 ns / 911,076.1 ns | 10.03 | loss | 7cc27865 |
| rot-d5 | frame_sample | 64 | default | first | stim | 133,989.5 ns / 134,660.3 ns | 13,371.5 ns / 13,497.1 ns | 10.00 | loss | 7cc27865 |
| rep-d9 | frame_sample | 64 | packed | first | stim | 133,485.7 ns / 133,996.0 ns | 13,419.9 ns / 13,392.9 ns | 9.98 | loss | 7cc27865 |
| fresh-rot-d5 | frame_setup |  |  | first | stim | 9.09 ms / 8.92 ms | 0.912 ms / 0.907 ms | 9.90 | loss | 7cc27865 |
| fresh-rot-d5 | frame_sample | 64 | packed | first | stim | 143,959.9 ns / 141,757.0 ns | 14,531.7 ns / 14,716.3 ns | 9.77 | loss | 7cc27865 |
| rot-d5 | frame_sample | 64 | packed | first | stim | 135,012.0 ns / 136,083.2 ns | 13,612.3 ns / 14,167.2 ns | 9.76 | loss | 7cc27865 |
| rot-d3 | frame_sample | 1024 | packed | first | stim | 8,675.7 ns / 8,850.7 ns | 899.6 ns / 910.8 ns | 9.68 | loss | 7cc27865 |
| rot-d11-p0.01 | frame_sample | 1 | default | first | stim | 8,995,879.0 ns / 8,967,814.0 ns | 964,008.0 ns / 958,887.9 ns | 9.34 | loss | 7cc27865 |
| fresh-rot-d11 | frame_sample | 1 | default | first | stim | 8,917,357.1 ns / 8,976,792.0 ns | 978,886.8 ns / 938,839.0 ns | 9.34 | loss | 7cc27865 |
| rot-d11 | frame_sample | 1 | packed | first | stim | 9,162,095.1 ns / 8,947,765.9 ns | 972,664.0 ns / 969,519.1 ns | 9.32 | loss | 7cc27865 |
| rot-d11 | frame_sample | 1 | default | first | stim | 8,798,457.0 ns / 8,651,092.9 ns | 940,083.1 ns / 938,429.0 ns | 9.29 | loss | 7cc27865 |
| fresh-rot-d11 | frame_sample | 1 | packed | first | stim | 9,650,596.9 ns / 8,964,920.2 ns | 1,053,780.1 ns / 960,422.0 ns | 9.25 | loss | 7cc27865 |
| rot-d11-p0.01 | frame_sample | 1 | packed | first | stim | 9,167,535.9 ns / 8,867,550.9 ns | 1,023,351.9 ns / 979,818.2 ns | 9.00 | loss | 7cc27865 |
| fresh-rot-d11 | frame_setup |  |  | first | stim | 9.77 ms / 9.08 ms | 1.12 ms / 1.01 ms | 8.87 | loss | 7cc27865 |
| rot-d11-p0.01 | frame_setup |  |  | first | stim | 9.36 ms / 8.93 ms | 1.1 ms / 1.05 ms | 8.53 | loss | 7cc27865 |
| rot-d11 | frame_setup |  |  | first | stim | 9.01 ms / 8.94 ms | 1.1 ms / 1.02 ms | 8.51 | loss | 7cc27865 |
| rep-d9 | frame_sample | 1024 | default | first | stim | 8,613.7 ns / 8,679.2 ns | 1,061.7 ns / 1,074.6 ns | 8.10 | loss | 7cc27865 |
| rep-d9 | frame_sample | 1024 | packed | first | stim | 8,635.2 ns / 8,559.5 ns | 1,063.9 ns / 1,074.6 ns | 8.04 | loss | 7cc27865 |
| rot-d11 | frame_sample | 1 | packed | first | xtim | 9,162,095.1 ns / 8,947,765.9 ns | 1,122,994.1 ns / 1,141,599.8 ns | 8.00 | loss | 7cc27865 |
| rot-d11 | frame_sample | 64 | packed | first | xtim | 146,295.0 ns / 140,502.5 ns | 18,626.2 ns / 18,018.0 ns | 7.83 | loss | 7cc27865 |
| rot-d11 | frame_sample | 1 | default | first | xtim | 8,798,457.0 ns / 8,651,092.9 ns | 1,122,994.1 ns / 1,141,599.8 ns | 7.71 | loss | 7cc27865 |
| rot-d11 | frame_sample | 1024 | default | first | xtim | 10,069.3 ns / 10,250.2 ns | 1,339.1 ns / 1,304.9 ns | 7.69 | loss | 7cc27865 |
| rot-d11 | frame_sample | 64 | default | first | xtim | 139,811.3 ns / 138,946.7 ns | 18,626.2 ns / 18,018.0 ns | 7.61 | loss | 7cc27865 |
| rep-d81 | frame_sample | 1 | default | first | stim | 9,020,393.9 ns / 9,313,070.9 ns | 1,203,378.9 ns / 1,227,635.9 ns | 7.54 | loss | 7cc27865 |
| rep-d81 | frame_sample | 1 | packed | first | stim | 9,001,395.9 ns / 9,312,059.0 ns | 1,203,378.9 ns / 1,227,635.9 ns | 7.53 | loss | 7cc27865 |
| rot-d11 | frame_sample | 64 | default | first | stim | 139,811.3 ns / 138,946.7 ns | 18,838.3 ns / 18,557.8 ns | 7.45 | loss | 7cc27865 |
| rot-d11 | frame_sample | 64 | packed | first | stim | 146,295.0 ns / 140,502.5 ns | 19,501.7 ns / 18,988.3 ns | 7.45 | loss | 7cc27865 |
| fresh-rot-d11 | frame_sample | 64 | default | first | stim | 145,019.0 ns / 141,998.5 ns | 19,459.7 ns / 19,134.1 ns | 7.44 | loss | 7cc27865 |
| fresh-rot-d11 | frame_sample | 1 | packed | first | xtim | 9,650,596.9 ns / 8,964,920.2 ns | 1,268,214.1 ns / 1,243,897.9 ns | 7.41 | loss | 7cc27865 |
| rot-d11 | frame_sample | 1024 | packed | first | xtim | 9,873.9 ns / 9,650.7 ns | 1,339.1 ns / 1,304.9 ns | 7.38 | loss | 7cc27865 |
| rot-d5 | frame_sample | 1024 | default | first | stim | 8,753.8 ns / 8,730.9 ns | 1,207.3 ns / 1,202.6 ns | 7.26 | loss | 7cc27865 |
| fresh-rot-d11 | frame_sample | 64 | packed | first | stim | 147,454.3 ns / 140,416.6 ns | 20,105.6 ns / 19,901.7 ns | 7.19 | loss | 7cc27865 |
| rot-d5 | frame_sample | 1024 | packed | first | stim | 8,648.1 ns / 8,700.7 ns | 1,215.2 ns / 1,202.6 ns | 7.18 | loss | 7cc27865 |
| fresh-rot-d11 | frame_sample | 1 | default | first | xtim | 8,917,357.1 ns / 8,976,792.0 ns | 1,268,214.1 ns / 1,243,897.9 ns | 7.12 | loss | 7cc27865 |
| fresh-rot-d5 | frame_sample | 1024 | default | first | stim | 8,947.5 ns / 9,192.4 ns | 1,255.2 ns / 1,295.4 ns | 7.11 | loss | 7cc27865 |
| fresh-rot-d5 | frame_sample | 1024 | packed | first | stim | 9,234.6 ns / 9,041.6 ns | 1,296.0 ns / 1,321.2 ns | 6.98 | loss | 7cc27865 |
| fresh-rot-d11 | frame_sample | 64 | packed | first | xtim | 147,454.3 ns / 140,416.6 ns | 20,572.5 ns / 20,650.6 ns | 6.98 | loss | 7cc27865 |
| fresh-rot-d11 | frame_sample | 64 | default | first | xtim | 145,019.0 ns / 141,998.5 ns | 20,572.5 ns / 20,650.6 ns | 6.96 | loss | 7cc27865 |
| fresh-rot-d11 | frame_sample | 1024 | default | first | xtim | 10,379.2 ns / 10,364.3 ns | 1,534.0 ns / 1,522.0 ns | 6.79 | loss | 7cc27865 |
| rot-d11-p0.01 | frame_sample | 64 | packed | first | stim | 149,125.0 ns / 145,320.9 ns | 22,793.1 ns / 21,868.1 ns | 6.59 | loss | 7cc27865 |
| rot-d11-p0.01 | frame_sample | 64 | default | first | stim | 147,034.2 ns / 146,883.7 ns | 22,791.6 ns / 21,868.1 ns | 6.58 | loss | 7cc27865 |
| fresh-rot-d11 | frame_sample | 1024 | packed | first | xtim | 10,104.2 ns / 9,946.3 ns | 1,534.0 ns / 1,522.0 ns | 6.56 | loss | 7cc27865 |
| rot-d21 | frame_sample | 1 | default | first | stim | 9,854,805.2 ns / 9,739,071.1 ns | 1,568,391.9 ns / 1,520,972.0 ns | 6.34 | loss | 7cc27865 |
| rot-d21 | frame_sample | 1 | packed | first | stim | 9,822,318.1 ns / 9,685,630.0 ns | 1,568,391.9 ns / 1,520,972.0 ns | 6.32 | loss | 7cc27865 |
| rot-d11-biased | frame_sample | 1024 | default | first | xtim | 12,301.2 ns / 12,300.6 ns | 2,012.6 ns / 1,995.0 ns | 6.14 | loss | 7cc27865 |
| rot-d11-biased | frame_sample | 64 | default | first | xtim | 172,448.5 ns / 170,661.1 ns | 29,029.4 ns / 28,974.8 ns | 5.92 | loss | 7cc27865 |
| rot-d11-biased | frame_sample | 1024 | packed | first | xtim | 11,801.5 ns / 11,740.8 ns | 2,012.6 ns / 1,995.0 ns | 5.87 | loss | 7cc27865 |
| rot-d11-biased | frame_sample | 1 | packed | first | xtim | 10,751,346.8 ns / 10,744,300.0 ns | 1,825,327.1 ns / 1,837,211.0 ns | 5.87 | loss | 7cc27865 |
| rot-d11-biased | frame_sample | 1 | default | first | xtim | 10,718,931.0 ns / 10,729,780.0 ns | 1,825,327.1 ns / 1,837,211.0 ns | 5.86 | loss | 7cc27865 |
| rot-d11-biased | frame_sample | 64 | packed | first | xtim | 170,008.5 ns / 168,547.1 ns | 29,029.4 ns / 28,974.8 ns | 5.84 | loss | 7cc27865 |
| rot-d3 | frame_sample | 65536 | default | first | xtim | 154.6 ns / 151.7 ns | 28.5 ns / 28.7 ns | 5.36 | loss | 7cc27865 |
| rep-d81 | frame_setup |  |  | first | stim | 9.02 ms / 9.05 ms | 1.77 ms / 1.77 ms | 5.11 | loss | 7cc27865 |
| rot-d3 | frame_sample | 65536 | packed | first | xtim | 144.3 ns / 142.8 ns | 28.5 ns / 28.7 ns | 5.02 | loss | 7cc27865 |
| rep-d9 | frame_sample | 65536 | default | first | xtim | 172.2 ns / 161.1 ns | 37.0 ns / 37.8 ns | 4.46 | loss | 7cc27865 |
| rot-d5-r1000 | frame_sample | 1 | default | first | stim | 12,134,660.0 ns / 12,349,942.0 ns | 3,006,146.1 ns / 3,016,313.1 ns | 4.07 | loss | 7cc27865 |
| rep-d9 | frame_sample | 65536 | packed | first | xtim | 150.0 ns / 151.6 ns | 37.0 ns / 37.8 ns | 4.03 | loss | 7cc27865 |
| rot-d5-r1000 | frame_sample | 1 | packed | first | stim | 12,083,096.0 ns / 12,070,474.2 ns | 3,006,146.1 ns / 3,016,313.1 ns | 4.01 | loss | 7cc27865 |
| rep-d81 | frame_sample | 64 | default | first | stim | 146,509.0 ns / 146,633.7 ns | 36,544.5 ns / 37,165.5 ns | 3.98 | loss | 7cc27865 |
| rep-d81 | frame_sample | 1 | default | first | xtim | 9,020,393.9 ns / 9,313,070.9 ns | 2,303,739.1 ns / 2,315,994.1 ns | 3.97 | loss | 7cc27865 |
| rep-d81 | frame_sample | 1 | packed | first | xtim | 9,001,395.9 ns / 9,312,059.0 ns | 2,303,739.1 ns / 2,315,994.1 ns | 3.96 | loss | 7cc27865 |
| rep-d81 | frame_sample | 64 | packed | first | stim | 142,620.1 ns / 147,324.5 ns | 36,544.5 ns / 37,165.5 ns | 3.93 | loss | 7cc27865 |
| rep-d81 | frame_sample | 1024 | default | first | xtim | 11,867.9 ns / 12,575.8 ns | 3,232.9 ns / 3,263.8 ns | 3.76 | loss | 7cc27865 |
| rep-d81 | frame_sample | 64 | default | first | xtim | 146,509.0 ns / 146,633.7 ns | 39,486.1 ns / 40,209.5 ns | 3.68 | loss | 7cc27865 |
| rep-d81 | frame_sample | 64 | packed | first | xtim | 142,620.1 ns / 147,324.5 ns | 39,486.1 ns / 40,209.5 ns | 3.64 | loss | 7cc27865 |
| rot-d21 | frame_setup |  |  | first | stim | 10.2 ms / 9.74 ms | 2.9 ms / 2.75 ms | 3.52 | loss | 7cc27865 |
| rep-d81 | frame_sample | 1024 | packed | first | xtim | 11,076.4 ns / 11,174.9 ns | 3,232.9 ns / 3,263.8 ns | 3.43 | loss | 7cc27865 |
| rot-d11-biased | frame_sample | 64 | default | first | stim | 172,448.5 ns / 170,661.1 ns | 51,954.3 ns / 51,679.1 ns | 3.31 | loss | 7cc27865 |
| rot-d11-biased | frame_sample | 64 | packed | first | stim | 170,008.5 ns / 168,547.1 ns | 51,954.3 ns / 51,789.7 ns | 3.26 | loss | 7cc27865 |
| rot-d11-biased | frame_sample | 1 | default | first | stim | 10,718,931.0 ns / 10,729,780.0 ns | 3,334,365.1 ns / 3,301,733.9 ns | 3.23 | loss | 7cc27865 |
| rot-d11-biased | frame_sample | 1 | packed | first | stim | 10,751,346.8 ns / 10,744,300.0 ns | 3,334,365.1 ns / 3,362,491.0 ns | 3.21 | loss | 7cc27865 |
| rot-d21 | frame_sample | 64 | default | first | stim | 165,053.9 ns / 160,183.9 ns | 50,643.4 ns / 50,692.1 ns | 3.21 | loss | 7cc27865 |
| rot-d11-biased | frame_setup |  |  | first | stim | 10.8 ms / 10.7 ms | 3.4 ms / 3.39 ms | 3.17 | loss | 7cc27865 |
| rot-d21 | frame_sample | 64 | packed | first | stim | 158,352.5 ns / 160,243.4 ns | 50,643.4 ns / 50,692.1 ns | 3.14 | loss | 7cc27865 |
| rot-d5 | frame_sample | 65536 | default | first | xtim | 175.9 ns / 175.9 ns | 57.4 ns / 57.6 ns | 3.06 | loss | 7cc27865 |
| rot-d5 | frame_sample | 65536 | packed | first | xtim | 164.6 ns / 164.3 ns | 57.4 ns / 57.6 ns | 2.86 | loss | 7cc27865 |
| fresh-rot-d5 | frame_sample | 65536 | default | first | xtim | 189.6 ns / 185.6 ns | 67.4 ns / 67.9 ns | 2.77 | loss | 7cc27865 |
| rot-d3-r5000 | frame_sample | 1 | packed | first | stim | 16,704,689.9 ns / 16,251,812.0 ns | 6,187,276.9 ns / 6,025,614.9 ns | 2.70 | loss | 7cc27865 |
| rot-d3-r5000 | frame_sample | 1 | default | first | stim | 16,718,203.9 ns / 15,954,105.0 ns | 6,187,276.9 ns / 6,025,614.9 ns | 2.67 | loss | 7cc27865 |
| fresh-rot-d5 | frame_sample | 65536 | packed | first | xtim | 175.2 ns / 175.7 ns | 67.4 ns / 67.9 ns | 2.59 | loss | 7cc27865 |
| rot-d3 | frame_setup |  |  | warm | stim | 0.0282 ms / 0.0284 ms | 0.0115 ms / 0.0115 ms | 2.46 | loss | 7cc27865 |
| rep-d9 | frame_setup |  |  | warm | stim | 0.0344 ms / 0.0331 ms | 0.0164 ms / 0.0166 ms | 2.05 | loss | 7cc27865 |
| rot-d11 | frame_sample | 1024 | default | first | stim | 10,069.3 ns / 10,250.2 ns | 5,115.1 ns / 5,048.7 ns | 2.00 | loss | 7cc27865 |
| fresh-rot-d11 | frame_sample | 1024 | default | first | stim | 10,379.2 ns / 10,364.3 ns | 5,345.5 ns / 5,440.4 ns | 1.92 | loss | 7cc27865 |
| rot-d11 | frame_sample | 1024 | packed | first | stim | 9,873.9 ns / 9,650.7 ns | 5,115.1 ns / 5,048.7 ns | 1.92 | loss | 7cc27865 |
| rot-d5-r1000 | frame_setup |  |  | first | stim | 12.4 ms / 12 ms | 6.29 ms / 6.57 ms | 1.90 | loss | 7cc27865 |
| rot-d5-r1000 | frame_sample | 64 | default | first | stim | 216,208.8 ns / 221,098.0 ns | 115,911.0 ns / 118,184.2 ns | 1.87 | loss | 7cc27865 |
| fresh-rot-d11 | frame_sample | 1024 | packed | first | stim | 10,104.2 ns / 9,946.3 ns | 5,345.5 ns / 5,440.4 ns | 1.86 | loss | 7cc27865 |
| rep-d81 | frame_sample | 65536 | default | first | xtim | 1,823.0 ns / 1,816.3 ns | 995.9 ns / 1,004.5 ns | 1.82 | loss | 7cc27865 |
| rot-d5-r1000 | frame_sample | 64 | packed | first | stim | 206,991.5 ns / 208,860.1 ns | 115,911.0 ns / 118,184.2 ns | 1.78 | loss | 7cc27865 |
| rot-d21 | frame_sample | 1024 | default | first | xtim | 17,029.9 ns / 16,560.0 ns | 9,571.6 ns / 9,476.6 ns | 1.76 | loss | 7cc27865 |
| rot-d5 | frame_setup |  |  | warm | stim | 0.0369 ms / 0.0383 ms | 0.0218 ms / 0.0223 ms | 1.71 | loss | 7cc27865 |
| rot-d11-biased | frame_sample | 1024 | default | first | stim | 12,301.2 ns / 12,300.6 ns | 7,480.3 ns / 7,477.3 ns | 1.64 | loss | 7cc27865 |
| rot-d21 | frame_sample | 1024 | packed | first | xtim | 15,198.3 ns / 15,324.2 ns | 9,571.6 ns / 9,476.6 ns | 1.60 | loss | 7cc27865 |
| rot-d11-biased | frame_sample | 65536 | default | first | xtim | 889.3 ns / 890.5 ns | 562.1 ns / 560.1 ns | 1.59 | loss | 7cc27865 |
| fresh-rot-d5 | frame_setup |  |  | warm | stim | 0.0412 ms / 0.0386 ms | 0.0257 ms / 0.0247 ms | 1.58 | loss | 7cc27865 |
| rot-d11-biased | frame_sample | 1024 | packed | first | stim | 11,801.5 ns / 11,740.8 ns | 7,480.3 ns / 7,477.3 ns | 1.57 | loss | 7cc27865 |
| rot-d21 | frame_sample | 1 | default | first | xtim | 9,854,805.2 ns / 9,739,071.1 ns | 6,577,094.1 ns / 6,533,192.0 ns | 1.49 | loss | 7cc27865 |
| rot-d21 | frame_sample | 1 | packed | first | xtim | 9,822,318.1 ns / 9,685,630.0 ns | 6,577,094.1 ns / 6,533,192.0 ns | 1.49 | loss | 7cc27865 |
| rot-d21 | frame_sample | 64 | default | first | xtim | 165,053.9 ns / 160,183.9 ns | 112,636.4 ns / 111,955.8 ns | 1.45 | loss | 7cc27865 |
| rot-d5-r1000 | frame_sample | 1024 | default | first | xtim | 32,752.5 ns / 32,351.8 ns | 22,585.4 ns / 22,791.5 ns | 1.43 | loss | 7cc27865 |
| rot-d3-r5000 | frame_sample | 64 | default | first | stim | 307,161.5 ns / 298,024.7 ns | 216,362.7 ns / 209,812.8 ns | 1.42 | loss | 7cc27865 |
| rot-d21 | frame_sample | 64 | packed | first | xtim | 158,352.5 ns / 160,243.4 ns | 112,636.4 ns / 111,955.8 ns | 1.42 | loss | 7cc27865 |
| rot-d11-p0.01 | frame_sample | 1024 | default | first | stim | 12,274.0 ns / 12,238.4 ns | 8,845.6 ns / 8,605.1 ns | 1.40 | loss | 7cc27865 |
| rot-d11 | frame_sample | 65536 | default | first | xtim | 599.2 ns / 617.3 ns | 440.9 ns / 431.4 ns | 1.39 | loss | 7cc27865 |
| rot-d3-r5000 | frame_sample | 64 | packed | first | stim | 300,935.1 ns / 292,338.0 ns | 216,362.7 ns / 209,812.8 ns | 1.39 | loss | 7cc27865 |
| rot-d11-p0.01 | frame_sample | 1024 | packed | first | stim | 12,259.8 ns / 11,746.9 ns | 8,845.6 ns / 8,605.1 ns | 1.38 | loss | 7cc27865 |
| rot-d5-r1000 | frame_sample | 1024 | packed | first | xtim | 31,567.7 ns / 30,556.8 ns | 22,585.4 ns / 22,791.5 ns | 1.37 | loss | 7cc27865 |
| rot-d11-biased | frame_sample | 1048576 | default | first | xtim | 728.2 ns / 732.1 ns | 545.3 ns / 541.9 ns | 1.34 | loss | 7cc27865 |
| rot-d3-r5000 | frame_sample | 1024 | default | first | xtim | 53,200.2 ns / 52,937.2 ns | 40,408.7 ns / 40,622.8 ns | 1.31 | loss | 7cc27865 |
| rot-d11-biased | frame_sample | 65536 | packed | first | xtim | 716.3 ns / 727.5 ns | 562.1 ns / 560.1 ns | 1.29 | loss | 7cc27865 |
| rot-d3-r5000 | frame_setup |  |  | first | stim | 16.9 ms / 16.8 ms | 13.2 ms / 13.2 ms | 1.28 | loss | 7cc27865 |
| rot-d11-p0.01 | frame_sample | 1024 | default | first | xtim | 12,274.0 ns / 12,238.4 ns | 10,297.1 ns / 9,857.7 ns | 1.22 | loss | 7cc27865 |
| fresh-rot-d11 | frame_sample | 65536 | default | first | xtim | 740.7 ns / 707.1 ns | 595.3 ns / 597.4 ns | 1.21 | loss | 7cc27865 |
| rot-d21 | frame_sample | 65536 | default | first | xtim | 3,993.7 ns / 4,077.8 ns | 3,336.2 ns / 3,324.9 ns | 1.21 | loss | 7cc27865 |
| rot-d3-r5000 | frame_sample | 1024 | packed | first | xtim | 49,055.6 ns / 49,041.4 ns | 40,408.7 ns / 40,622.8 ns | 1.21 | loss | 7cc27865 |
| rot-d11-p0.01 | frame_sample | 1024 | packed | first | xtim | 12,259.8 ns / 11,746.9 ns | 10,297.1 ns / 9,857.7 ns | 1.19 | loss | 7cc27865 |
| rot-d5-r1000 | frame_sample | 65536 | default | first | xtim | 9,622.2 ns / 9,509.9 ns | 8,420.7 ns / 8,408.9 ns | 1.14 | loss | 7cc27865 |
| rot-d11 | frame_sample | 1048576 | default | first | xtim | 469.3 ns / 464.5 ns | 417.0 ns / 413.3 ns | 1.12 | loss | 7cc27865 |
| rot-d11-p0.01 | frame_setup |  |  | warm | stim | 0.161 ms / 0.159 ms | 0.151 ms / 0.139 ms | 1.10 | loss | 7cc27865 |
| rep-d81 | frame_sample | 65536 | packed | first | xtim | 1,077.4 ns / 1,074.3 ns | 995.9 ns / 1,004.5 ns | 1.08 | loss | 7cc27865 |
| rot-d3 | frame_setup |  |  | first | xtim | 8.68 ms / 8.78 ms | 8.36 ms / 8.03 ms | 1.07 | loss | 7cc27865 |
| fresh-rot-d5 | frame_setup |  |  | first | xtim | 9.09 ms / 8.92 ms | 8.57 ms / 8.61 ms | 1.05 | loss | 7cc27865 |
| rot-d3 | frame_sample | 65536 | default | first | stim | 154.6 ns / 151.7 ns | 152.3 ns / 150.1 ns | 1.01 | tie | 7cc27865 |
| rot-d11-p0.01 | frame_sample | 64 | packed | first | xtim | 149,125.0 ns / 145,320.9 ns | 147,768.4 ns / 142,989.8 ns | 1.01 | tie | 7cc27865 |
| rot-d11-p0.01 | frame_sample | 64 | default | first | xtim | 147,034.2 ns / 146,883.7 ns | 147,768.4 ns / 142,989.8 ns | 1.01 | tie | 7cc27865 |
| fresh-rot-d11 | frame_sample | 1048576 | default | first | xtim | 574.3 ns / 559.0 ns | 571.9 ns / 565.2 ns | 1.00 | tie | 7cc27865 |
| rot-d11-biased | frame_sample | 1048576 | packed | first | xtim | 534.8 ns / 535.9 ns | 545.3 ns / 541.9 ns | 0.98 | tie | 7cc27865 |
| rep-d9 | frame_setup |  |  | first | xtim | 8.6 ms / 8.6 ms | 8.89 ms / 8.62 ms | 0.98 | tie | 7cc27865 |
| rot-d11-p0.01 | frame_sample | 1 | packed | first | xtim | 9,167,535.9 ns / 8,867,550.9 ns | 9,325,499.9 ns / 9,100,941.0 ns | 0.98 | tie | 7cc27865 |
| rot-d11 | frame_sample | 65536 | packed | first | xtim | 435.1 ns / 417.3 ns | 440.9 ns / 431.4 ns | 0.98 | tie | 7cc27865 |
| rot-d11-p0.01 | frame_sample | 1 | default | first | xtim | 8,995,879.0 ns / 8,967,814.0 ns | 9,325,499.9 ns / 9,100,941.0 ns | 0.98 | tie | 7cc27865 |

## W2: measurement samples (56)

| circuit | step | batch | output | mode | against | sdim | other | factor | verdict | sdim commit |
|---|---|---:|---|---|---|---:|---:|---:|---|---|
| rot-d21 | measure_sample | 1 | packed | first | stim | 6,083,905.9 ns / 5,996,939.0 ns | 1,725,807.1 ns / 1,668,686.0 ns | 3.56 | loss | 7cc27865 |
| rot-d21 | measure_sample | 1 | default | first | stim | 5,972,090.9 ns / 5,957,723.1 ns | 1,725,807.1 ns / 1,668,686.0 ns | 3.52 | loss | 7cc27865 |
| rot-d3-r5000 | measure_sample | 1 | packed | first | stim | 25,626,072.0 ns / 24,867,165.1 ns | 7,883,555.0 ns / 7,864,610.1 ns | 3.21 | loss | 7cc27865 |
| rot-d3-r5000 | measure_sample | 1 | default | first | stim | 25,282,729.9 ns / 24,670,081.0 ns | 7,883,555.0 ns / 7,864,610.1 ns | 3.17 | loss | 7cc27865 |
| rot-d5-r1000 | measure_sample | 1 | default | first | stim | 11,604,346.8 ns / 11,086,477.0 ns | 3,750,338.0 ns / 3,727,353.9 ns | 3.03 | loss | 7cc27865 |
| rot-d5-r1000 | measure_sample | 1 | packed | first | stim | 11,797,339.0 ns / 10,863,717.9 ns | 3,750,338.0 ns / 3,727,353.9 ns | 3.03 | loss | 7cc27865 |
| fresh-rot-d11 | measure_sample | 1 | default | first | stim | 3,039,278.1 ns / 2,887,426.2 ns | 1,007,410.9 ns / 957,686.0 ns | 3.02 | loss | 7cc27865 |
| fresh-rot-d11 | measure_sample | 1 | packed | first | stim | 2,959,884.9 ns / 2,950,306.1 ns | 1,007,410.9 ns / 997,241.8 ns | 2.95 | loss | 7cc27865 |
| fresh-rot-d11 | measure_sample | 64 | default | first | stim | 50,401.7 ns / 48,613.9 ns | 19,865.6 ns / 19,674.5 ns | 2.50 | loss | 7cc27865 |
| fresh-rot-d11 | measure_sample | 64 | packed | first | stim | 48,061.5 ns / 46,933.4 ns | 19,871.9 ns / 19,747.0 ns | 2.40 | loss | 7cc27865 |
| rep-d81 | measure_sample | 1 | default | first | stim | 2,636,221.0 ns / 2,749,359.0 ns | 1,298,283.0 ns / 1,308,473.1 ns | 2.07 | loss | 7cc27865 |
| rot-d11-p0.01 | measure_sample | 1 | packed | first | stim | 2,082,273.1 ns / 2,036,025.0 ns | 1,010,998.2 ns / 986,300.9 ns | 2.06 | loss | 7cc27865 |
| rot-d11-p0.01 | measure_sample | 1 | default | first | stim | 1,997,991.0 ns / 2,036,726.1 ns | 996,561.0 ns / 973,297.1 ns | 2.05 | loss | 7cc27865 |
| rep-d81 | measure_sample | 1 | packed | first | stim | 2,646,541.0 ns / 2,688,611.9 ns | 1,298,283.0 ns / 1,308,473.1 ns | 2.05 | loss | 7cc27865 |
| rot-d21 | measure_sample | 64 | default | first | stim | 110,786.3 ns / 107,117.1 ns | 55,637.2 ns / 53,704.3 ns | 1.99 | loss | 7cc27865 |
| rot-d11 | measure_sample | 1 | default | first | stim | 1,939,779.1 ns / 1,919,399.0 ns | 993,225.0 ns / 985,489.0 ns | 1.95 | loss | 7cc27865 |
| rot-d11 | measure_sample | 1 | packed | first | stim | 1,941,212.0 ns / 1,893,018.8 ns | 993,225.0 ns / 1,005,217.0 ns | 1.92 | loss | 7cc27865 |
| rot-d3-r5000 | measure_sample | 64 | packed | first | stim | 476,695.0 ns / 458,972.5 ns | 250,326.7 ns / 242,395.4 ns | 1.90 | loss | 7cc27865 |
| rot-d3-r5000 | measure_sample | 64 | default | first | stim | 466,311.2 ns / 451,554.6 ns | 245,468.9 ns / 242,395.4 ns | 1.88 | loss | 7cc27865 |
| rot-d21 | measure_sample | 64 | packed | first | stim | 100,896.2 ns / 98,400.1 ns | 55,637.2 ns / 53,704.3 ns | 1.82 | loss | 7cc27865 |
| rot-d11-p0.01 | measure_sample | 64 | default | first | stim | 40,247.4 ns / 39,479.7 ns | 23,020.6 ns / 22,895.7 ns | 1.74 | loss | 7cc27865 |
| rot-d5-r1000 | measure_sample | 64 | packed | first | stim | 229,634.2 ns / 215,548.9 ns | 128,936.5 ns / 127,495.0 ns | 1.74 | loss | 7cc27865 |
| rot-d11 | measure_sample | 64 | default | first | stim | 32,764.4 ns / 32,851.4 ns | 19,363.7 ns / 19,314.6 ns | 1.70 | loss | 7cc27865 |
| rot-d5-r1000 | measure_sample | 64 | default | first | stim | 212,342.1 ns / 215,511.2 ns | 128,936.5 ns / 127,495.0 ns | 1.67 | loss | 7cc27865 |
| fresh-rot-d5 | measure_sample | 1 | default | first | stim | 1,401,952.0 ns / 1,401,071.0 ns | 855,308.0 ns / 857,312.9 ns | 1.64 | loss | 7cc27865 |
| rot-d11-p0.01 | measure_sample | 64 | packed | first | stim | 37,815.1 ns / 37,647.1 ns | 23,762.4 ns / 22,936.3 ns | 1.62 | loss | 7cc27865 |
| rot-d11 | measure_sample | 64 | packed | first | stim | 31,446.7 ns / 30,415.8 ns | 19,363.7 ns / 19,314.6 ns | 1.60 | loss | 7cc27865 |
| fresh-rot-d5 | measure_sample | 64 | default | first | stim | 22,618.9 ns / 21,985.3 ns | 14,224.3 ns / 14,149.2 ns | 1.57 | loss | 7cc27865 |
| fresh-rot-d5 | measure_sample | 64 | packed | first | stim | 22,215.2 ns / 22,231.3 ns | 14,247.0 ns / 14,149.2 ns | 1.57 | loss | 7cc27865 |
| fresh-rot-d5 | measure_sample | 1 | packed | first | stim | 1,410,539.0 ns / 1,379,959.1 ns | 943,699.2 ns / 865,507.9 ns | 1.54 | loss | 7cc27865 |
| rot-d5 | measure_sample | 1 | default | first | stim | 1,276,791.1 ns / 1,278,654.0 ns | 837,394.0 ns / 839,869.0 ns | 1.52 | loss | 7cc27865 |
| rot-d5 | measure_sample | 1 | packed | first | stim | 1,252,134.1 ns / 1,265,958.9 ns | 837,394.0 ns / 839,869.0 ns | 1.50 | loss | 7cc27865 |
| rot-d5 | measure_sample | 64 | default | first | stim | 20,038.5 ns / 20,156.2 ns | 13,583.7 ns / 13,496.5 ns | 1.48 | loss | 7cc27865 |
| rot-d5 | measure_sample | 64 | packed | first | stim | 19,943.6 ns / 19,647.3 ns | 14,035.3 ns / 13,496.5 ns | 1.44 | loss | 7cc27865 |
| rep-d9 | measure_sample | 64 | default | first | stim | 18,883.9 ns / 19,100.7 ns | 13,236.6 ns / 13,181.5 ns | 1.44 | loss | 7cc27865 |
| rot-d3 | measure_sample | 1 | packed | first | stim | 1,201,266.0 ns / 1,206,565.9 ns | 845,158.9 ns / 834,058.0 ns | 1.43 | loss | 7cc27865 |
| rep-d9 | measure_sample | 1 | default | first | stim | 1,183,832.1 ns / 1,190,736.2 ns | 830,340.2 ns / 829,899.9 ns | 1.43 | loss | 7cc27865 |
| rot-d3 | measure_sample | 64 | default | first | stim | 18,837.1 ns / 18,984.1 ns | 13,450.6 ns / 13,164.1 ns | 1.42 | loss | 7cc27865 |
| rep-d9 | measure_sample | 1 | packed | first | stim | 1,170,605.9 ns / 1,173,883.2 ns | 830,340.2 ns / 829,899.9 ns | 1.41 | loss | 7cc27865 |
| rot-d3 | measure_sample | 1 | default | first | stim | 1,194,923.0 ns / 1,162,191.2 ns | 839,969.1 ns / 834,058.0 ns | 1.41 | loss | 7cc27865 |
| rep-d9 | measure_sample | 64 | packed | first | stim | 18,287.4 ns / 18,547.0 ns | 13,356.5 ns / 13,363.9 ns | 1.38 | loss | 7cc27865 |
| rot-d3 | measure_sample | 1024 | default | first | stim | 1,289.5 ns / 1,244.7 ns | 928.6 ns / 932.9 ns | 1.36 | loss | 7cc27865 |
| rot-d11-biased | measure_sample | 64 | default | first | stim | 71,120.5 ns / 70,696.0 ns | 52,240.5 ns / 52,164.6 ns | 1.36 | loss | 7cc27865 |
| rot-d3 | measure_sample | 64 | packed | first | stim | 18,340.0 ns / 18,101.6 ns | 13,450.6 ns / 13,570.2 ns | 1.35 | loss | 7cc27865 |
| rep-d81 | measure_sample | 64 | default | first | stim | 51,029.9 ns / 51,656.7 ns | 38,477.3 ns / 38,370.1 ns | 1.34 | loss | 7cc27865 |
| rot-d11-biased | measure_sample | 64 | packed | first | stim | 68,900.3 ns / 69,571.6 ns | 52,240.5 ns / 52,198.9 ns | 1.33 | loss | 7cc27865 |
| rot-d11-biased | measure_sample | 1 | default | first | stim | 4,336,057.9 ns / 4,358,500.0 ns | 3,347,323.0 ns / 3,322,975.0 ns | 1.30 | loss | 7cc27865 |
| rot-d11-biased | measure_sample | 1 | packed | first | stim | 4,337,040.0 ns / 4,365,374.1 ns | 3,347,323.0 ns / 3,330,911.0 ns | 1.30 | loss | 7cc27865 |
| rot-d3 | measure_sample | 1024 | packed | first | stim | 1,237.7 ns / 1,215.3 ns | 992.5 ns / 932.9 ns | 1.27 | loss | 7cc27865 |
| rep-d9 | measure_sample | 1024 | default | first | stim | 1,309.2 ns / 1,331.4 ns | 1,059.1 ns / 1,051.9 ns | 1.25 | loss | 7cc27865 |
| fresh-rot-d5 | measure_sample | 1024 | default | first | stim | 1,620.8 ns / 1,640.0 ns | 1,331.3 ns / 1,298.3 ns | 1.24 | loss | 7cc27865 |
| rot-d5 | measure_sample | 1024 | default | first | stim | 1,534.7 ns / 1,489.9 ns | 1,257.4 ns / 1,266.0 ns | 1.20 | loss | 7cc27865 |
| rep-d81 | measure_sample | 64 | packed | first | stim | 46,038.1 ns / 45,992.4 ns | 38,477.3 ns / 38,370.1 ns | 1.20 | loss | 7cc27865 |
| rep-d9 | measure_sample | 1024 | packed | first | stim | 1,272.2 ns / 1,230.9 ns | 1,064.9 ns / 1,051.9 ns | 1.18 | loss | 7cc27865 |
| fresh-rot-d5 | measure_sample | 1024 | packed | first | stim | 1,482.4 ns / 1,465.1 ns | 1,352.8 ns / 1,298.3 ns | 1.11 | loss | 7cc27865 |
| rot-d5 | measure_sample | 1024 | packed | first | stim | 1,316.2 ns / 1,357.8 ns | 1,257.4 ns / 1,266.0 ns | 1.06 | loss | 7cc27865 |

## W3: DEM sampler set-up and first shot (14)

| circuit | step | batch | output | mode | against | sdim | other | factor | verdict | sdim commit |
|---|---|---:|---|---|---|---:|---:|---:|---|---|
| rep-d9 | dem_setup |  |  | first | xtim | 7.02 ms / 7.09 ms | 0.307 ms / 0.307 ms | 22.98 | loss | 7cc27865 |
| rot-d3 | dem_setup |  |  | first | xtim | 7.06 ms / 7.04 ms | 0.357 ms / 0.347 ms | 20.05 | loss | 7cc27865 |
| rot-d5 | dem_setup |  |  | first | xtim | 7.04 ms / 7.03 ms | 0.789 ms / 0.799 ms | 8.86 | loss | 7cc27865 |
| rep-d9 | dem_setup |  |  | first | stim | 7.02 ms / 7.09 ms | 0.834 ms / 0.842 ms | 8.42 | loss | 7cc27865 |
| rot-d3 | dem_setup |  |  | first | stim | 7.06 ms / 7.04 ms | 0.86 ms / 0.853 ms | 8.23 | loss | 7cc27865 |
| rot-d5 | dem_setup |  |  | first | stim | 7.04 ms / 7.03 ms | 1.03 ms / 1.02 ms | 6.86 | loss | 7cc27865 |
| rot-d11-biased | dem_setup |  |  | first | stim | 7.64 ms / 7.59 ms | 3.93 ms / 3.91 ms | 1.94 | loss | 7cc27865 |
| rot-d11-biased | dem_setup |  |  | first | xtim | 7.64 ms / 7.59 ms | 4.34 ms / 4.34 ms | 1.75 | loss | 7cc27865 |
| rep-d81 | dem_setup |  |  | first | stim | 8.15 ms / 8.23 ms | 4.68 ms / 4.7 ms | 1.75 | loss | 7cc27865 |
| rep-d81 | dem_setup |  |  | first | xtim | 8.15 ms / 8.23 ms | 4.81 ms / 4.81 ms | 1.70 | loss | 7cc27865 |
| rot-d11 | dem_setup |  |  | first | stim | 7.71 ms / 7.64 ms | 5.34 ms / 6.1 ms | 1.35 | loss | 7cc27865 |
| rot-d11-p0.01 | dem_setup |  |  | first | stim | 7.88 ms / 7.77 ms | 6.28 ms / 5.54 ms | 1.33 | loss | 7cc27865 |
| rep-d9 | dem_setup |  |  | warm | stim | 0.0334 ms / 0.0339 ms | 0.0268 ms / 0.0279 ms | 1.23 | loss | 7cc27865 |
| rot-d3 | dem_setup |  |  | warm | stim | 0.0342 ms / 0.0311 ms | 0.0264 ms / 0.0281 ms | 1.20 | loss | 7cc27865 |

## W4: building a circuit (6)

| circuit | step | batch | output | mode | against | sdim | other | factor | verdict | sdim commit |
|---|---|---:|---|---|---|---:|---:|---:|---|---|
| rot-d3 | build |  |  | first | stim | 0.453 ms / 0.464 ms | 0.221 ms / 0.217 ms | 2.09 | loss | 7cc27865 |
| rep-d9 | build |  |  | first | stim | 0.573 ms / 0.569 ms | 0.384 ms / 0.376 ms | 1.50 | loss | 7cc27865 |
| rot-d3 | build |  |  | first | xtim | 0.453 ms / 0.464 ms | 0.324 ms / 0.325 ms | 1.41 | loss | 7cc27865 |
| rot-d5 | build |  |  | first | stim | 0.698 ms / 0.685 ms | 0.591 ms / 0.583 ms | 1.18 | loss | 7cc27865 |
| fresh-rot-d5 | build |  |  | first | stim | 0.701 ms / 0.689 ms | 0.643 ms / 0.597 ms | 1.12 | loss | 7cc27865 |
| rep-d9 | build |  |  | first | xtim | 0.573 ms / 0.569 ms | 0.533 ms / 0.525 ms | 1.08 | loss | 7cc27865 |

## W5: detector samples from a DEM sampler, and from a frame sampler that exists (41)

| circuit | step | batch | output | mode | against | sdim | other | factor | verdict | sdim commit |
|---|---|---:|---|---|---|---:|---:|---:|---|---|
| rep-d81 | dem_sample | 1024 | default | first | xtim | 2,344.3 ns / 2,380.8 ns | 873.3 ns / 869.4 ns | 2.71 | loss | 7cc27865 |
| rot-d11 | dem_sample | 1024 | default | first | xtim | 944.2 ns / 907.2 ns | 420.3 ns / 418.0 ns | 2.21 | loss | 7cc27865 |
| rot-d11-biased | dem_sample | 1024 | default | first | xtim | 946.9 ns / 948.6 ns | 481.6 ns / 462.0 ns | 2.01 | loss | 7cc27865 |
| rep-d9 | dem_sample | 1024 | default | warm | xtim | 20.7 ns / 19.3 ns | 11.0 ns / 10.9 ns | 1.83 | loss | 7cc27865 |
| rot-d3 | dem_sample | 65536 | default | first | xtim | 18.9 ns / 19.0 ns | 10.9 ns / 10.9 ns | 1.74 | loss | 7cc27865 |
| rep-d9 | dem_sample | 65536 | default | first | xtim | 34.8 ns / 23.2 ns | 18.5 ns / 18.7 ns | 1.56 | loss | 7cc27865 |
| rep-d81 | dem_sample | 65536 | default | first | xtim | 1,076.2 ns / 1,076.4 ns | 725.4 ns / 724.7 ns | 1.48 | loss | 7cc27865 |
| rot-d3 | frame_sample | 1 | default | warm | stim | 9,301.7 ns / 9,180.6 ns | 6,334.6 ns / 6,430.6 ns | 1.45 | loss | 7cc27865 |
| rot-d3 | frame_sample | 1 | packed | warm | stim | 9,106.4 ns / 9,026.4 ns | 6,334.6 ns / 6,493.9 ns | 1.41 | loss | 7cc27865 |
| rep-d9 | frame_sample | 1 | default | warm | stim | 12,571.4 ns / 11,611.0 ns | 9,438.2 ns / 9,408.3 ns | 1.28 | loss | 7cc27865 |
| rep-d81 | frame_sample | 65536 | default | warm | xtim | 1,187.3 ns / 1,089.3 ns | 927.3 ns / 877.2 ns | 1.26 | loss | 7cc27865 |
| rot-d21 | dem_sample | 1024 | default | first | xtim | 2,967.4 ns / 3,067.1 ns | 2,694.0 ns / 2,203.6 ns | 1.25 | loss | 7cc27865 |
| rot-d11-biased | frame_sample | 65536 | default | warm | xtim | 614.6 ns / 540.0 ns | 470.1 ns / 469.6 ns | 1.23 | loss | 7cc27865 |
| rep-d9 | frame_sample | 1 | packed | warm | stim | 11,325.1 ns / 11,471.5 ns | 9,438.2 ns / 9,408.3 ns | 1.21 | loss | 7cc27865 |
| rot-d11-biased | frame_sample | 1048576 | default | warm | xtim | 585.2 ns / 538.4 ns | 481.2 ns / 483.7 ns | 1.16 | loss | 7cc27865 |
| rep-d9 | dem_sample | 1048576 | default | first | xtim | 15.2 ns / 14.6 ns | 12.9 ns / 12.9 ns | 1.15 | loss | 7cc27865 |
| rot-d5-r1000 | dem_sample | 1024 | default | first | xtim | 6,870.8 ns / 6,807.4 ns | 6,116.1 ns / 6,139.8 ns | 1.12 | loss | 7cc27865 |
| rot-d11 | dem_sample | 65536 | default | first | xtim | 299.0 ns / 294.4 ns | 268.1 ns / 264.8 ns | 1.11 | loss | 7cc27865 |
| rot-d11 | dem_sample | 1048576 | default | first | xtim | 286.0 ns / 282.0 ns | 256.3 ns / 253.9 ns | 1.11 | loss | 7cc27865 |
| rep-d81 | dem_sample | 1024 | packed | first | xtim | 957.2 ns / 955.5 ns | 873.3 ns / 869.4 ns | 1.10 | loss | 7cc27865 |
| rep-d9 | dem_sample | 1024 | packed | warm | xtim | 12.5 ns / 11.2 ns | 11.0 ns / 10.9 ns | 1.08 | loss | 7cc27865 |
| rot-d5 | dem_sample | 1024 | default | warm | xtim | 26.2 ns / 24.9 ns | 22.8 ns / 25.2 ns | 1.07 | tie | 7cc27865 |
| rot-d11-p0.01 | frame_sample | 1 | default | warm | stim | 88,044.4 ns / 89,529.8 ns | 82,716.9 ns / 83,932.6 ns | 1.07 | loss | 7cc27865 |
| rot-d11-p0.01 | frame_sample | 1 | packed | warm | stim | 87,093.7 ns / 89,103.5 ns | 82,716.9 ns / 83,932.6 ns | 1.06 | loss | 7cc27865 |
| rot-d21 | frame_sample | 65536 | default | warm | xtim | 3,105.5 ns / 2,726.8 ns | 2,757.5 ns / 2,834.0 ns | 1.04 | tie | 7cc27865 |
| rot-d5 | dem_sample | 65536 | default | first | xtim | 35.3 ns / 35.4 ns | 33.7 ns / 34.1 ns | 1.04 | loss | 7cc27865 |
| rot-d3-r5000 | dem_sample | 1024 | default | first | xtim | 11,484.9 ns / 10,120.5 ns | 10,919.8 ns / 9,877.7 ns | 1.04 | tie | 7cc27865 |
| rot-d5 | dem_sample | 1024 | default | first | xtim | 176.4 ns / 182.2 ns | 171.9 ns / 174.4 ns | 1.04 | tie | 7cc27865 |
| rot-d3 | frame_sample | 64 | default | warm | stim | 172.7 ns / 171.9 ns | 167.7 ns / 168.9 ns | 1.02 | tie | 7cc27865 |
| rot-d5-r1000 | dem_sample | 65536 | default | first | xtim | 5,066.2 ns / 5,044.8 ns | 5,051.1 ns / 4,989.5 ns | 1.01 | tie | 7cc27865 |
| rot-d21 | dem_sample | 65536 | default | first | xtim | 1,962.0 ns / 1,924.4 ns | 2,001.3 ns / 1,950.4 ns | 0.98 | tie | 7cc27865 |
| rep-d9 | dem_sample | 1024 | default | first | xtim | 154.3 ns / 152.4 ns | 155.3 ns / 156.8 ns | 0.98 | tie | 7cc27865 |
| fresh-rot-d5 | frame_sample | 1 | default | warm | stim | 13,455.0 ns / 13,610.7 ns | 13,874.9 ns / 13,699.9 ns | 0.98 | tie | 7cc27865 |
| rot-d11-biased | frame_sample | 65536 | packed | warm | xtim | 463.1 ns / 454.0 ns | 470.1 ns / 469.6 ns | 0.98 | tie | 7cc27865 |
| rot-d11-biased | dem_sample | 1048576 | default | first | xtim | 293.2 ns / 294.1 ns | 300.3 ns / 301.9 ns | 0.98 | tie | 7cc27865 |
| rot-d5 | frame_sample | 1 | default | warm | stim | 12,253.8 ns / 12,183.3 ns | 12,424.2 ns / 12,681.9 ns | 0.97 | tie | 7cc27865 |
| rot-d11-biased | dem_sample | 65536 | default | first | xtim | 307.8 ns / 308.8 ns | 320.4 ns / 317.5 ns | 0.97 | tie | 7cc27865 |
| rot-d5 | frame_sample | 1 | packed | warm | stim | 12,217.7 ns / 12,034.6 ns | 12,424.2 ns / 12,681.9 ns | 0.97 | tie | 7cc27865 |
| fresh-rot-d5 | frame_sample | 1 | packed | warm | stim | 13,331.8 ns / 13,563.7 ns | 13,874.9 ns / 13,977.2 ns | 0.97 | tie | 7cc27865 |
| rot-d3 | frame_sample | 64 | packed | warm | stim | 167.1 ns / 167.4 ns | 172.1 ns / 177.7 ns | 0.96 | tie | 7cc27865 |
| rot-d11 | dem_sample | 65536 | default | warm | xtim | 201.5 ns / 180.2 ns | 206.2 ns / 207.2 ns | 0.92 | tie | 7cc27865 |

## W6: decoder set-up, decoding, and the small decoding script (7)

| circuit | step | batch | output | mode | against | sdim | other | factor | verdict | sdim commit |
|---|---|---:|---|---|---|---:|---:|---:|---|---|
| rot-d11-p0.01 | decode | 1024 |  | first | pymatching | 1,192,299.4 ns / 1,190,288.5 ns | 133,895.1 ns / 116,245.5 ns | 9.57 | loss | 7cc27865 |
| rot-d11-p0.01 | decode | 64 |  | first | pymatching | 232,519.6 ns / 205,371.9 ns | 175,087.5 ns / 153,093.3 ns | 1.33 | loss | 7cc27865 |
| rot-d11-biased | script |  |  | first | pymatching | 2.38e+03 ms / 2.56e+03 ms | 1.93e+03 ms / 1.8e+03 ms | 1.32 | loss | 7cc27865 |
| rot-d11-biased | decode | 1024 |  | first | pymatching | 12,318.5 ns / 12,290.5 ns | 9,491.3 ns / 9,455.8 ns | 1.30 | loss | 7cc27865 |
| rot-d11 | decode | 1024 |  | first | pymatching | 10,529.9 ns / 10,428.1 ns | 8,345.5 ns / 8,377.1 ns | 1.25 | loss | 7cc27865 |
| rep-d81 | decode | 1024 |  | first | pymatching | 22,606.5 ns / 22,653.4 ns | 18,994.7 ns / 19,046.2 ns | 1.19 | loss | 7cc27865 |
| rot-d11-biased | script |  |  | warm | pymatching | 2.34e+03 ms / 3.14e+03 ms | 2.02e+03 ms / 2.61e+03 ms | 1.18 | loss | 7cc27865 |

## W7: reading text with REPEAT, and the error model from it (7)

| circuit | step | batch | output | mode | against | sdim | other | factor | verdict | sdim commit |
|---|---|---:|---|---|---|---:|---:|---:|---|---|
| rot-d3-r5000 | loop_dem |  |  | first | stim | 210 ms / 205 ms | 1.11 ms / 1.06 ms | 191.33 | loss | 7cc27865 |
| rot-d3-r5000 | loop_dem |  |  | warm | stim | 139 ms / 138 ms | 0.865 ms / 0.766 ms | 170.54 | loss | 7cc27865 |
| rot-d5-r1000 | loop_dem |  |  | first | stim | 127 ms / 123 ms | 3.74 ms / 3.59 ms | 34.11 | loss | 7cc27865 |
| rot-d5-r1000 | loop_dem |  |  | warm | stim | 72.7 ms / 75.9 ms | 3.04 ms / 3.05 ms | 24.41 | loss | 7cc27865 |
| rot-d3-r5000 | read |  |  | first | stim | 0.175 ms / 0.162 ms | 0.0855 ms / 0.0799 ms | 2.04 | loss | 7cc27865 |
| rot-d5-r1000 | read |  |  | first | stim | 0.173 ms / 0.172 ms | 0.1 ms / 0.104 ms | 1.69 | loss | 7cc27865 |
| rot-d3-r5000 | read |  |  | warm | stim | 0.0228 ms / 0.0228 ms | 0.0188 ms / 0.0183 ms | 1.23 | loss | 7cc27865 |

## W8: one noiseless shot on the tableau (12)

| circuit | step | batch | output | mode | against | sdim | other | factor | verdict | sdim commit |
|---|---|---:|---|---|---|---:|---:|---:|---|---|
| rep-d9 | one_shot |  |  | first | stim | 0.124 ms / 0.123 ms | 0.0319 ms / 0.0335 ms | 3.78 | loss | 7cc27865 |
| rep-d9 | one_shot_again |  |  | first | stim | 0.112 ms / 0.112 ms | 0.0332 ms / 0.0335 ms | 3.35 | loss | 7cc27865 |
| rot-d3 | one_shot |  |  | first | stim | 0.131 ms / 0.13 ms | 0.0419 ms / 0.0417 ms | 3.12 | loss | 7cc27865 |
| rot-d3 | one_shot_again |  |  | first | stim | 0.121 ms / 0.115 ms | 0.0424 ms / 0.0388 ms | 2.90 | loss | 7cc27865 |
| rot-d5 | one_shot |  |  | first | stim | 0.141 ms / 0.14 ms | 0.0689 ms / 0.0694 ms | 2.04 | loss | 7cc27865 |
| rot-d5 | one_shot_again |  |  | first | stim | 0.128 ms / 0.126 ms | 0.069 ms / 0.0702 ms | 1.83 | loss | 7cc27865 |
| fresh-rot-d5 | one_shot |  |  | first | stim | 0.187 ms / 0.189 ms | 0.122 ms / 0.115 ms | 1.58 | loss | 7cc27865 |
| fresh-rot-d5 | one_shot_again |  |  | first | stim | 0.182 ms / 0.182 ms | 0.119 ms / 0.115 ms | 1.56 | loss | 7cc27865 |
| rep-d9 | one_shot |  |  | warm | stim | 0.0191 ms / 0.0172 ms | 0.0159 ms / 0.0145 ms | 1.20 | loss | 7cc27865 |
| rep-d81 | one_shot |  |  | first | stim | 0.944 ms / 0.969 ms | 0.941 ms / 0.943 ms | 1.02 | tie | 7cc27865 |
| rep-d81 | one_shot_again |  |  | first | stim | 0.931 ms / 0.937 ms | 0.955 ms / 0.938 ms | 0.99 | tie | 7cc27865 |
| rot-d11-p0.01 | one_shot |  |  | first | stim | 0.53 ms / 0.503 ms | 0.574 ms / 0.509 ms | 0.96 | tie | 7cc27865 |

## W12: peak memory that the call adds (30)

| circuit | step | batch | output | mode | against | sdim | other | factor | verdict | sdim commit |
|---|---|---:|---|---|---|---:|---:|---:|---|---|
| rot-d5-r1000 | loop_dem |  |  | memory | stim | 230 MiB / 231 MiB | 73 MiB / 72 MiB | 3.18 | loss | 7cc27865 |
| rot-d3-r5000 | loop_dem |  |  | memory | stim | 320 MiB / 321 MiB | 138 MiB / 138 MiB | 2.32 | loss | 7cc27865 |
| fresh-rot-d5 | one_shot |  |  | memory | stim | 62 MiB / 62 MiB | 30 MiB / 30 MiB | 2.07 | loss | 7cc27865 |
| rot-d11-biased | one_shot |  |  | memory | stim | 62 MiB / 62 MiB | 32 MiB / 32 MiB | 1.94 | loss | 7cc27865 |
| rot-d11-p0.01 | one_shot |  |  | memory | stim | 62 MiB / 62 MiB | 32 MiB / 32 MiB | 1.94 | loss | 7cc27865 |
| rep-d9 | measure_sample | 65536 | default | memory | stim | 70 MiB / 69 MiB | 36 MiB / 36 MiB | 1.91 | loss | 7cc27865 |
| fresh-rot-d5 | measure_sample | 65536 | default | memory | stim | 78 MiB / 79 MiB | 42 MiB / 42 MiB | 1.86 | loss | 7cc27865 |
| rot-d5 | measure_sample | 65536 | default | memory | stim | 78 MiB / 79 MiB | 43 MiB / 43 MiB | 1.83 | loss | 7cc27865 |
| rot-d21 | measure_sample | 1024 | default | memory | stim | 90 MiB / 91 MiB | 50 MiB / 50 MiB | 1.80 | loss | 7cc27865 |
| rep-d9 | measure_sample | 1048576 | default | memory | stim | 221 MiB / 222 MiB | 128 MiB / 128 MiB | 1.73 | loss | 7cc27865 |
| rep-d81 | measure_sample | 65536 | default | memory | stim | 883 MiB / 883 MiB | 510 MiB / 510 MiB | 1.73 | loss | 7cc27865 |
| rot-d21 | measure_sample | 65536 | default | memory | stim | 1,282 MiB / 1,282 MiB | 750 MiB / 750 MiB | 1.71 | loss | 7cc27865 |
| rot-d5-r1000 | measure_sample | 65536 | default | memory | stim | 3,104 MiB / 3,103 MiB | 1,818 MiB / 1,818 MiB | 1.71 | loss | 7cc27865 |
| rot-d11-biased | measure_sample | 65536 | default | memory | stim | 241 MiB / 241 MiB | 142 MiB / 141 MiB | 1.70 | loss | 7cc27865 |
| rot-d5-r1000 | measure_sample | 1024 | default | memory | stim | 146 MiB / 145 MiB | 86 MiB / 86 MiB | 1.70 | loss | 7cc27865 |
| rot-d11 | measure_sample | 65536 | default | memory | stim | 240 MiB / 240 MiB | 141 MiB / 141 MiB | 1.70 | loss | 7cc27865 |
| fresh-rot-d11 | measure_sample | 65536 | default | memory | stim | 240 MiB / 240 MiB | 143 MiB / 142 MiB | 1.69 | loss | 7cc27865 |
| rot-d11-p0.01 | measure_sample | 65536 | default | memory | stim | 240 MiB / 240 MiB | 142 MiB / 142 MiB | 1.69 | loss | 7cc27865 |
| rot-d3-r5000 | measure_sample | 1024 | default | memory | stim | 229 MiB / 229 MiB | 140 MiB / 140 MiB | 1.64 | loss | 7cc27865 |
| rot-d11-biased | measure_sample | 1048576 | default | memory | stim | 2,943 MiB / 2,941 MiB | 1,808 MiB / 1,808 MiB | 1.63 | loss | 7cc27865 |
| rot-d11 | measure_sample | 1048576 | default | memory | stim | 2,941 MiB / 2,943 MiB | 1,808 MiB / 1,807 MiB | 1.63 | loss | 7cc27865 |
| rot-d11-p0.01 | measure_sample | 1048576 | default | memory | stim | 2,941 MiB / 2,942 MiB | 1,808 MiB / 1,807 MiB | 1.63 | loss | 7cc27865 |
| fresh-rot-d11 | measure_sample | 1048576 | default | memory | stim | 2,942 MiB / 2,943 MiB | 1,809 MiB / 1,808 MiB | 1.63 | loss | 7cc27865 |
| fresh-rot-d5 | measure_sample | 1048576 | default | memory | stim | 349 MiB / 350 MiB | 224 MiB / 223 MiB | 1.56 | loss | 7cc27865 |
| rot-d5 | measure_sample | 1048576 | default | memory | stim | 350 MiB / 349 MiB | 224 MiB / 224 MiB | 1.56 | loss | 7cc27865 |
| rot-d5-r1000 | dem |  |  | memory | stim | 230 MiB / 231 MiB | 169 MiB / 169 MiB | 1.36 | loss | 7cc27865 |
| rep-d81 | decoder_setup |  |  | memory | pymatching | 116 MiB / 116 MiB | 86 MiB / 86 MiB | 1.34 | loss | 7cc27865 |
| rot-d11-p0.01 | decode | 1024 |  | memory | pymatching | 106 MiB / 105 MiB | 90 MiB / 90 MiB | 1.18 | loss | 7cc27865 |
| rot-d3-r5000 | dem |  |  | memory | stim | 311 MiB / 314 MiB | 267 MiB / 266 MiB | 1.17 | loss | 7cc27865 |
| rep-d81 | decode | 1024 |  | memory | pymatching | 98 MiB / 98 MiB | 102 MiB / 101 MiB | 0.97 | tie | 7cc27865 |

## W13: peak memory that is only loaded (498)

| circuit | step | batch | output | mode | against | sdim | other | factor | verdict | sdim commit |
|---|---|---:|---|---|---|---:|---:|---:|---|---|
| rot-d3 | dem_first | 1024 | packed | memory | stim | 70 MiB / 72 MiB | 30 MiB / 30 MiB | 2.37 | loss | 7cc27865 |
| rot-d5 | dem |  |  | memory | stim | 70 MiB / 72 MiB | 30 MiB / 30 MiB | 2.37 | loss | 7cc27865 |
| rot-d5 | dem_sample | 1 | default | memory | stim | 72 MiB / 70 MiB | 30 MiB / 30 MiB | 2.37 | loss | 7cc27865 |
| rot-d5 | dem_sample | 1024 | packed | memory | stim | 70 MiB / 72 MiB | 30 MiB / 30 MiB | 2.37 | loss | 7cc27865 |
| rep-d9 | dem |  |  | memory | stim | 70 MiB / 70 MiB | 30 MiB / 30 MiB | 2.33 | loss | 7cc27865 |
| rep-d9 | dem_first | 1 | packed | memory | stim | 70 MiB / 70 MiB | 30 MiB / 30 MiB | 2.33 | loss | 7cc27865 |
| rep-d9 | dem_first | 1024 | packed | memory | stim | 70 MiB / 70 MiB | 30 MiB / 30 MiB | 2.33 | loss | 7cc27865 |
| rep-d9 | dem_sample | 1 | default | memory | stim | 70 MiB / 70 MiB | 30 MiB / 30 MiB | 2.33 | loss | 7cc27865 |
| rep-d9 | dem_sample | 1 | packed | memory | stim | 70 MiB / 70 MiB | 30 MiB / 30 MiB | 2.33 | loss | 7cc27865 |
| rep-d9 | dem_sample | 1024 | default | memory | stim | 70 MiB / 70 MiB | 30 MiB / 30 MiB | 2.33 | loss | 7cc27865 |
| rep-d9 | dem_sample | 1024 | packed | memory | stim | 70 MiB / 70 MiB | 30 MiB / 30 MiB | 2.33 | loss | 7cc27865 |
| rep-d9 | dem_sample | 64 | default | memory | stim | 70 MiB / 70 MiB | 30 MiB / 30 MiB | 2.33 | loss | 7cc27865 |
| rep-d9 | dem_sample | 64 | packed | memory | stim | 70 MiB / 70 MiB | 30 MiB / 30 MiB | 2.33 | loss | 7cc27865 |
| rep-d9 | dem_setup |  |  | memory | stim | 70 MiB / 70 MiB | 30 MiB / 30 MiB | 2.33 | loss | 7cc27865 |
| rot-d3 | dem |  |  | memory | stim | 70 MiB / 70 MiB | 30 MiB / 30 MiB | 2.33 | loss | 7cc27865 |
| rot-d3 | dem_first | 1 | packed | memory | stim | 70 MiB / 70 MiB | 30 MiB / 30 MiB | 2.33 | loss | 7cc27865 |
| rot-d3 | dem_sample | 1 | default | memory | stim | 70 MiB / 70 MiB | 30 MiB / 30 MiB | 2.33 | loss | 7cc27865 |
| rot-d3 | dem_sample | 1 | packed | memory | stim | 70 MiB / 70 MiB | 30 MiB / 30 MiB | 2.33 | loss | 7cc27865 |
| rot-d3 | dem_sample | 1024 | default | memory | stim | 70 MiB / 70 MiB | 30 MiB / 30 MiB | 2.33 | loss | 7cc27865 |
| rot-d3 | dem_sample | 1024 | packed | memory | stim | 70 MiB / 70 MiB | 30 MiB / 30 MiB | 2.33 | loss | 7cc27865 |
| rot-d3 | dem_sample | 64 | default | memory | stim | 70 MiB / 70 MiB | 30 MiB / 30 MiB | 2.33 | loss | 7cc27865 |
| rot-d3 | dem_sample | 64 | packed | memory | stim | 70 MiB / 70 MiB | 30 MiB / 30 MiB | 2.33 | loss | 7cc27865 |
| rot-d3 | dem_setup |  |  | memory | stim | 70 MiB / 70 MiB | 30 MiB / 30 MiB | 2.33 | loss | 7cc27865 |
| rot-d5 | dem_first | 1 | packed | memory | stim | 70 MiB / 70 MiB | 30 MiB / 30 MiB | 2.33 | loss | 7cc27865 |
| rot-d5 | dem_first | 1024 | packed | memory | stim | 70 MiB / 70 MiB | 30 MiB / 30 MiB | 2.33 | loss | 7cc27865 |
| rot-d5 | dem_sample | 1 | packed | memory | stim | 70 MiB / 70 MiB | 30 MiB / 30 MiB | 2.33 | loss | 7cc27865 |
| rot-d5 | dem_sample | 1024 | default | memory | stim | 70 MiB / 70 MiB | 30 MiB / 30 MiB | 2.33 | loss | 7cc27865 |
| rot-d5 | dem_sample | 64 | default | memory | stim | 70 MiB / 70 MiB | 30 MiB / 30 MiB | 2.33 | loss | 7cc27865 |
| rot-d5 | dem_sample | 64 | packed | memory | stim | 70 MiB / 70 MiB | 30 MiB / 30 MiB | 2.33 | loss | 7cc27865 |
| rot-d5 | dem_setup |  |  | memory | stim | 70 MiB / 70 MiB | 30 MiB / 30 MiB | 2.33 | loss | 7cc27865 |
| rot-d11-biased | dem |  |  | memory | stim | 70 MiB / 70 MiB | 32 MiB / 32 MiB | 2.19 | loss | 7cc27865 |
| rep-d9 | measure_sample | 1 | packed | memory | stim | 64 MiB / 64 MiB | 30 MiB / 30 MiB | 2.13 | loss | 7cc27865 |
| fresh-rot-d5 | measure_sample | 1 | packed | memory | stim | 64 MiB / 62 MiB | 30 MiB / 30 MiB | 2.10 | loss | 7cc27865 |
| fresh-rot-d5 | measure_sample | 1024 | default | memory | stim | 62 MiB / 64 MiB | 30 MiB / 30 MiB | 2.10 | loss | 7cc27865 |
| rep-d9 | frame_first | 1 | packed | memory | stim | 62 MiB / 64 MiB | 30 MiB / 30 MiB | 2.10 | loss | 7cc27865 |
| rep-d9 | frame_sample | 1 | packed | memory | stim | 64 MiB / 62 MiB | 30 MiB / 30 MiB | 2.10 | loss | 7cc27865 |
| rep-d9 | frame_sample | 1024 | default | memory | stim | 64 MiB / 62 MiB | 30 MiB / 30 MiB | 2.10 | loss | 7cc27865 |
| rep-d9 | measure_sample | 1024 | default | memory | stim | 64 MiB / 62 MiB | 30 MiB / 30 MiB | 2.10 | loss | 7cc27865 |
| rot-d11-biased | measure_sample | 64 | packed | memory | stim | 62 MiB / 64 MiB | 30 MiB / 30 MiB | 2.10 | loss | 7cc27865 |
| rot-d3 | frame_sample | 64 | default | memory | stim | 64 MiB / 62 MiB | 30 MiB / 30 MiB | 2.10 | loss | 7cc27865 |
| rot-d3 | frame_setup |  |  | memory | stim | 62 MiB / 64 MiB | 30 MiB / 30 MiB | 2.10 | loss | 7cc27865 |
| rot-d3 | measure_sample | 1024 | default | memory | stim | 62 MiB / 64 MiB | 30 MiB / 30 MiB | 2.10 | loss | 7cc27865 |
| rot-d3 | measure_sample | 64 | default | memory | stim | 62 MiB / 64 MiB | 30 MiB / 30 MiB | 2.10 | loss | 7cc27865 |
| rot-d3 | one_shot |  |  | memory | stim | 64 MiB / 62 MiB | 30 MiB / 30 MiB | 2.10 | loss | 7cc27865 |
| rot-d5 | frame_sample | 1024 | packed | memory | stim | 64 MiB / 62 MiB | 30 MiB / 30 MiB | 2.10 | loss | 7cc27865 |
| rot-d5 | frame_setup |  |  | memory | stim | 62 MiB / 64 MiB | 30 MiB / 30 MiB | 2.10 | loss | 7cc27865 |
| rot-d5 | measure_sample | 1 | packed | memory | stim | 64 MiB / 62 MiB | 30 MiB / 30 MiB | 2.10 | loss | 7cc27865 |
| rot-d5 | measure_sample | 1024 | packed | memory | stim | 64 MiB / 62 MiB | 30 MiB / 30 MiB | 2.10 | loss | 7cc27865 |
| rot-d3 | dem_sample | 65536 | packed | memory | stim | 70 MiB / 72 MiB | 34 MiB / 34 MiB | 2.09 | loss | 7cc27865 |
| rot-d5 | dem |  |  | memory | xtim | 70 MiB / 72 MiB | 34 MiB / 34 MiB | 2.09 | loss | 7cc27865 |
| fresh-rot-d11 | frame_first | 1 | packed | memory | stim | 62 MiB / 62 MiB | 30 MiB / 30 MiB | 2.07 | loss | 7cc27865 |
| fresh-rot-d11 | frame_sample | 1 | default | memory | stim | 62 MiB / 62 MiB | 30 MiB / 30 MiB | 2.07 | loss | 7cc27865 |
| fresh-rot-d11 | frame_sample | 1 | packed | memory | stim | 62 MiB / 62 MiB | 30 MiB / 30 MiB | 2.07 | loss | 7cc27865 |
| fresh-rot-d11 | frame_sample | 1024 | packed | memory | stim | 62 MiB / 62 MiB | 30 MiB / 30 MiB | 2.07 | loss | 7cc27865 |
| fresh-rot-d11 | frame_sample | 64 | default | memory | stim | 62 MiB / 62 MiB | 30 MiB / 30 MiB | 2.07 | loss | 7cc27865 |
| fresh-rot-d11 | frame_sample | 64 | packed | memory | stim | 62 MiB / 62 MiB | 30 MiB / 30 MiB | 2.07 | loss | 7cc27865 |
| fresh-rot-d11 | frame_setup |  |  | memory | stim | 62 MiB / 62 MiB | 30 MiB / 30 MiB | 2.07 | loss | 7cc27865 |
| fresh-rot-d5 | frame_first | 1 | packed | memory | stim | 62 MiB / 62 MiB | 30 MiB / 30 MiB | 2.07 | loss | 7cc27865 |
| fresh-rot-d5 | frame_first | 1024 | packed | memory | stim | 62 MiB / 62 MiB | 30 MiB / 30 MiB | 2.07 | loss | 7cc27865 |
| fresh-rot-d5 | frame_sample | 1 | default | memory | stim | 62 MiB / 62 MiB | 30 MiB / 30 MiB | 2.07 | loss | 7cc27865 |
| fresh-rot-d5 | frame_sample | 1 | packed | memory | stim | 62 MiB / 62 MiB | 30 MiB / 30 MiB | 2.07 | loss | 7cc27865 |
| fresh-rot-d5 | frame_sample | 1024 | default | memory | stim | 62 MiB / 62 MiB | 30 MiB / 30 MiB | 2.07 | loss | 7cc27865 |
| fresh-rot-d5 | frame_sample | 1024 | packed | memory | stim | 62 MiB / 62 MiB | 30 MiB / 30 MiB | 2.07 | loss | 7cc27865 |
| fresh-rot-d5 | frame_sample | 64 | default | memory | stim | 62 MiB / 62 MiB | 30 MiB / 30 MiB | 2.07 | loss | 7cc27865 |
| fresh-rot-d5 | frame_sample | 64 | packed | memory | stim | 62 MiB / 62 MiB | 30 MiB / 30 MiB | 2.07 | loss | 7cc27865 |
| fresh-rot-d5 | frame_setup |  |  | memory | stim | 62 MiB / 62 MiB | 30 MiB / 30 MiB | 2.07 | loss | 7cc27865 |
| fresh-rot-d5 | measure_sample | 1 | default | memory | stim | 62 MiB / 62 MiB | 30 MiB / 30 MiB | 2.07 | loss | 7cc27865 |
| fresh-rot-d5 | measure_sample | 1024 | packed | memory | stim | 62 MiB / 62 MiB | 30 MiB / 30 MiB | 2.07 | loss | 7cc27865 |
| fresh-rot-d5 | measure_sample | 64 | default | memory | stim | 62 MiB / 62 MiB | 30 MiB / 30 MiB | 2.07 | loss | 7cc27865 |
| fresh-rot-d5 | measure_sample | 64 | packed | memory | stim | 62 MiB / 62 MiB | 30 MiB / 30 MiB | 2.07 | loss | 7cc27865 |
| fresh-rot-d5 | one_shot_again |  |  | memory | stim | 62 MiB / 62 MiB | 30 MiB / 30 MiB | 2.07 | loss | 7cc27865 |
| rep-d9 | frame_first | 1024 | packed | memory | stim | 62 MiB / 62 MiB | 30 MiB / 30 MiB | 2.07 | loss | 7cc27865 |
| rep-d9 | frame_sample | 1 | default | memory | stim | 62 MiB / 62 MiB | 30 MiB / 30 MiB | 2.07 | loss | 7cc27865 |
| rep-d9 | frame_sample | 1024 | packed | memory | stim | 62 MiB / 62 MiB | 30 MiB / 30 MiB | 2.07 | loss | 7cc27865 |
| rep-d9 | frame_sample | 64 | default | memory | stim | 62 MiB / 62 MiB | 30 MiB / 30 MiB | 2.07 | loss | 7cc27865 |
| rep-d9 | frame_sample | 64 | packed | memory | stim | 62 MiB / 62 MiB | 30 MiB / 30 MiB | 2.07 | loss | 7cc27865 |
| rep-d9 | frame_setup |  |  | memory | stim | 62 MiB / 62 MiB | 30 MiB / 30 MiB | 2.07 | loss | 7cc27865 |
| rep-d9 | measure_sample | 1 | default | memory | stim | 62 MiB / 62 MiB | 30 MiB / 30 MiB | 2.07 | loss | 7cc27865 |
| rep-d9 | measure_sample | 1024 | packed | memory | stim | 62 MiB / 62 MiB | 30 MiB / 30 MiB | 2.07 | loss | 7cc27865 |
| rep-d9 | measure_sample | 64 | default | memory | stim | 62 MiB / 62 MiB | 30 MiB / 30 MiB | 2.07 | loss | 7cc27865 |
| rep-d9 | measure_sample | 64 | packed | memory | stim | 62 MiB / 62 MiB | 30 MiB / 30 MiB | 2.07 | loss | 7cc27865 |
| rep-d9 | one_shot |  |  | memory | stim | 62 MiB / 62 MiB | 30 MiB / 30 MiB | 2.07 | loss | 7cc27865 |
| rep-d9 | one_shot_again |  |  | memory | stim | 62 MiB / 62 MiB | 30 MiB / 30 MiB | 2.07 | loss | 7cc27865 |
| rot-d11 | frame_first | 1 | packed | memory | stim | 62 MiB / 62 MiB | 30 MiB / 30 MiB | 2.07 | loss | 7cc27865 |
| rot-d11 | frame_sample | 1 | default | memory | stim | 62 MiB / 62 MiB | 30 MiB / 30 MiB | 2.07 | loss | 7cc27865 |
| rot-d11 | frame_sample | 1 | packed | memory | stim | 62 MiB / 62 MiB | 30 MiB / 30 MiB | 2.07 | loss | 7cc27865 |
| rot-d11 | frame_sample | 1024 | packed | memory | stim | 62 MiB / 62 MiB | 30 MiB / 30 MiB | 2.07 | loss | 7cc27865 |
| rot-d11 | frame_sample | 64 | default | memory | stim | 62 MiB / 62 MiB | 30 MiB / 30 MiB | 2.07 | loss | 7cc27865 |
| rot-d11 | frame_sample | 64 | packed | memory | stim | 62 MiB / 62 MiB | 30 MiB / 30 MiB | 2.07 | loss | 7cc27865 |
| rot-d11 | frame_setup |  |  | memory | stim | 62 MiB / 62 MiB | 30 MiB / 30 MiB | 2.07 | loss | 7cc27865 |
| rot-d11 | measure_sample | 1 | default | memory | stim | 62 MiB / 62 MiB | 30 MiB / 30 MiB | 2.07 | loss | 7cc27865 |
| rot-d11 | measure_sample | 1 | packed | memory | stim | 62 MiB / 62 MiB | 30 MiB / 30 MiB | 2.07 | loss | 7cc27865 |
| rot-d11 | measure_sample | 1024 | packed | memory | stim | 62 MiB / 62 MiB | 30 MiB / 30 MiB | 2.07 | loss | 7cc27865 |
| rot-d11 | measure_sample | 64 | default | memory | stim | 62 MiB / 62 MiB | 30 MiB / 30 MiB | 2.07 | loss | 7cc27865 |
| rot-d11 | measure_sample | 64 | packed | memory | stim | 62 MiB / 62 MiB | 30 MiB / 30 MiB | 2.07 | loss | 7cc27865 |
| rot-d11-biased | frame_first | 1 | packed | memory | stim | 62 MiB / 62 MiB | 30 MiB / 30 MiB | 2.07 | loss | 7cc27865 |
| rot-d11-biased | frame_first | 1024 | packed | memory | stim | 62 MiB / 62 MiB | 30 MiB / 30 MiB | 2.07 | loss | 7cc27865 |
| rot-d11-biased | frame_sample | 1 | default | memory | stim | 62 MiB / 62 MiB | 30 MiB / 30 MiB | 2.07 | loss | 7cc27865 |
| rot-d11-biased | frame_sample | 1 | packed | memory | stim | 62 MiB / 62 MiB | 30 MiB / 30 MiB | 2.07 | loss | 7cc27865 |
| rot-d11-biased | frame_sample | 1024 | packed | memory | stim | 62 MiB / 62 MiB | 30 MiB / 30 MiB | 2.07 | loss | 7cc27865 |
| rot-d11-biased | frame_sample | 64 | default | memory | stim | 62 MiB / 62 MiB | 30 MiB / 30 MiB | 2.07 | loss | 7cc27865 |
| rot-d11-biased | frame_sample | 64 | packed | memory | stim | 62 MiB / 62 MiB | 30 MiB / 30 MiB | 2.07 | loss | 7cc27865 |
| rot-d11-biased | frame_setup |  |  | memory | stim | 62 MiB / 62 MiB | 30 MiB / 30 MiB | 2.07 | loss | 7cc27865 |
| rot-d11-biased | measure_sample | 1 | default | memory | stim | 62 MiB / 62 MiB | 30 MiB / 30 MiB | 2.07 | loss | 7cc27865 |
| rot-d11-biased | measure_sample | 1 | packed | memory | stim | 62 MiB / 62 MiB | 30 MiB / 30 MiB | 2.07 | loss | 7cc27865 |
| rot-d11-biased | measure_sample | 1024 | packed | memory | stim | 62 MiB / 62 MiB | 30 MiB / 30 MiB | 2.07 | loss | 7cc27865 |
| rot-d11-biased | measure_sample | 64 | default | memory | stim | 62 MiB / 62 MiB | 30 MiB / 30 MiB | 2.07 | loss | 7cc27865 |
| rot-d11-p0.01 | frame_first | 1 | packed | memory | stim | 62 MiB / 62 MiB | 30 MiB / 30 MiB | 2.07 | loss | 7cc27865 |
| rot-d11-p0.01 | frame_sample | 1 | default | memory | stim | 62 MiB / 62 MiB | 30 MiB / 30 MiB | 2.07 | loss | 7cc27865 |
| rot-d11-p0.01 | frame_sample | 1 | packed | memory | stim | 62 MiB / 62 MiB | 30 MiB / 30 MiB | 2.07 | loss | 7cc27865 |
| rot-d11-p0.01 | frame_sample | 1024 | packed | memory | stim | 62 MiB / 62 MiB | 30 MiB / 30 MiB | 2.07 | loss | 7cc27865 |
| rot-d11-p0.01 | frame_sample | 64 | default | memory | stim | 62 MiB / 62 MiB | 30 MiB / 30 MiB | 2.07 | loss | 7cc27865 |
| rot-d11-p0.01 | frame_sample | 64 | packed | memory | stim | 62 MiB / 62 MiB | 30 MiB / 30 MiB | 2.07 | loss | 7cc27865 |
| rot-d11-p0.01 | frame_setup |  |  | memory | stim | 62 MiB / 62 MiB | 30 MiB / 30 MiB | 2.07 | loss | 7cc27865 |
| rot-d11-p0.01 | measure_sample | 1 | default | memory | stim | 62 MiB / 62 MiB | 30 MiB / 30 MiB | 2.07 | loss | 7cc27865 |
| rot-d11-p0.01 | measure_sample | 1 | packed | memory | stim | 62 MiB / 62 MiB | 30 MiB / 30 MiB | 2.07 | loss | 7cc27865 |
| rot-d11-p0.01 | measure_sample | 1024 | packed | memory | stim | 62 MiB / 62 MiB | 30 MiB / 30 MiB | 2.07 | loss | 7cc27865 |
| rot-d11-p0.01 | measure_sample | 64 | default | memory | stim | 62 MiB / 62 MiB | 30 MiB / 30 MiB | 2.07 | loss | 7cc27865 |
| rot-d11-p0.01 | measure_sample | 64 | packed | memory | stim | 62 MiB / 62 MiB | 30 MiB / 30 MiB | 2.07 | loss | 7cc27865 |
| rot-d3 | frame_first | 1 | packed | memory | stim | 62 MiB / 62 MiB | 30 MiB / 30 MiB | 2.07 | loss | 7cc27865 |
| rot-d3 | frame_first | 1024 | packed | memory | stim | 62 MiB / 62 MiB | 30 MiB / 30 MiB | 2.07 | loss | 7cc27865 |
| rot-d3 | frame_sample | 1 | default | memory | stim | 62 MiB / 62 MiB | 30 MiB / 30 MiB | 2.07 | loss | 7cc27865 |
| rot-d3 | frame_sample | 1 | packed | memory | stim | 62 MiB / 62 MiB | 30 MiB / 30 MiB | 2.07 | loss | 7cc27865 |
| rot-d3 | frame_sample | 1024 | default | memory | stim | 62 MiB / 62 MiB | 30 MiB / 30 MiB | 2.07 | loss | 7cc27865 |
| rot-d3 | frame_sample | 1024 | packed | memory | stim | 62 MiB / 62 MiB | 30 MiB / 30 MiB | 2.07 | loss | 7cc27865 |
| rot-d3 | frame_sample | 64 | packed | memory | stim | 62 MiB / 62 MiB | 30 MiB / 30 MiB | 2.07 | loss | 7cc27865 |
| rot-d3 | measure_sample | 1 | default | memory | stim | 62 MiB / 62 MiB | 30 MiB / 30 MiB | 2.07 | loss | 7cc27865 |
| rot-d3 | measure_sample | 1 | packed | memory | stim | 62 MiB / 62 MiB | 30 MiB / 30 MiB | 2.07 | loss | 7cc27865 |
| rot-d3 | measure_sample | 1024 | packed | memory | stim | 62 MiB / 62 MiB | 30 MiB / 30 MiB | 2.07 | loss | 7cc27865 |
| rot-d3 | measure_sample | 64 | packed | memory | stim | 62 MiB / 62 MiB | 30 MiB / 30 MiB | 2.07 | loss | 7cc27865 |
| rot-d3 | one_shot_again |  |  | memory | stim | 62 MiB / 62 MiB | 30 MiB / 30 MiB | 2.07 | loss | 7cc27865 |
| rot-d5 | frame_first | 1 | packed | memory | stim | 62 MiB / 62 MiB | 30 MiB / 30 MiB | 2.07 | loss | 7cc27865 |
| rot-d5 | frame_first | 1024 | packed | memory | stim | 62 MiB / 62 MiB | 30 MiB / 30 MiB | 2.07 | loss | 7cc27865 |
| rot-d5 | frame_sample | 1 | default | memory | stim | 62 MiB / 62 MiB | 30 MiB / 30 MiB | 2.07 | loss | 7cc27865 |
| rot-d5 | frame_sample | 1 | packed | memory | stim | 62 MiB / 62 MiB | 30 MiB / 30 MiB | 2.07 | loss | 7cc27865 |
| rot-d5 | frame_sample | 1024 | default | memory | stim | 62 MiB / 62 MiB | 30 MiB / 30 MiB | 2.07 | loss | 7cc27865 |
| rot-d5 | frame_sample | 64 | default | memory | stim | 62 MiB / 62 MiB | 30 MiB / 30 MiB | 2.07 | loss | 7cc27865 |
| rot-d5 | frame_sample | 64 | packed | memory | stim | 62 MiB / 62 MiB | 30 MiB / 30 MiB | 2.07 | loss | 7cc27865 |
| rot-d5 | measure_sample | 1 | default | memory | stim | 62 MiB / 62 MiB | 30 MiB / 30 MiB | 2.07 | loss | 7cc27865 |
| rot-d5 | measure_sample | 1024 | default | memory | stim | 62 MiB / 62 MiB | 30 MiB / 30 MiB | 2.07 | loss | 7cc27865 |
| rot-d5 | measure_sample | 64 | default | memory | stim | 62 MiB / 62 MiB | 30 MiB / 30 MiB | 2.07 | loss | 7cc27865 |
| rot-d5 | measure_sample | 64 | packed | memory | stim | 62 MiB / 62 MiB | 30 MiB / 30 MiB | 2.07 | loss | 7cc27865 |
| rot-d5 | one_shot |  |  | memory | stim | 62 MiB / 62 MiB | 30 MiB / 30 MiB | 2.07 | loss | 7cc27865 |
| rot-d5 | one_shot_again |  |  | memory | stim | 62 MiB / 62 MiB | 30 MiB / 30 MiB | 2.07 | loss | 7cc27865 |
| rep-d9 | dem |  |  | memory | xtim | 70 MiB / 70 MiB | 34 MiB / 34 MiB | 2.06 | loss | 7cc27865 |
| rot-d11-biased | dem_sample | 1 | default | memory | stim | 70 MiB / 70 MiB | 34 MiB / 34 MiB | 2.06 | loss | 7cc27865 |
| rot-d11-biased | dem_sample | 1 | packed | memory | stim | 70 MiB / 70 MiB | 34 MiB / 34 MiB | 2.06 | loss | 7cc27865 |
| rot-d11-biased | dem_sample | 1024 | packed | memory | stim | 70 MiB / 70 MiB | 34 MiB / 34 MiB | 2.06 | loss | 7cc27865 |
| rot-d11-biased | dem_sample | 64 | default | memory | stim | 70 MiB / 70 MiB | 34 MiB / 34 MiB | 2.06 | loss | 7cc27865 |
| rot-d11-biased | dem_sample | 64 | packed | memory | stim | 70 MiB / 70 MiB | 34 MiB / 34 MiB | 2.06 | loss | 7cc27865 |
| rot-d3 | dem_first | 65536 | packed | memory | stim | 70 MiB / 70 MiB | 34 MiB / 34 MiB | 2.06 | loss | 7cc27865 |
| rep-d81 | dem_sample | 1024 | packed | memory | stim | 82 MiB / 82 MiB | 40 MiB / 40 MiB | 2.04 | loss | 7cc27865 |
| rep-d81 | dem_sample | 1 | default | memory | stim | 82 MiB / 82 MiB | 40 MiB / 40 MiB | 2.04 | loss | 7cc27865 |
| rep-d81 | dem_sample | 64 | packed | memory | stim | 82 MiB / 82 MiB | 40 MiB / 40 MiB | 2.04 | loss | 7cc27865 |
| rep-d81 | dem_sample | 1 | packed | memory | stim | 82 MiB / 82 MiB | 40 MiB / 40 MiB | 2.04 | loss | 7cc27865 |
| rep-d81 | dem_sample | 64 | default | memory | stim | 82 MiB / 82 MiB | 40 MiB / 40 MiB | 2.04 | loss | 7cc27865 |
| rot-d3 | dem |  |  | memory | xtim | 70 MiB / 70 MiB | 34 MiB / 36 MiB | 2.00 | loss | 7cc27865 |
| rep-d81 | dem |  |  | memory | stim | 80 MiB / 80 MiB | 40 MiB / 40 MiB | 1.99 | loss | 7cc27865 |
| fresh-rot-d11 | measure_sample | 1024 | default | memory | stim | 64 MiB / 63 MiB | 32 MiB / 32 MiB | 1.98 | loss | 7cc27865 |
| rep-d9 | dem_first | 65536 | packed | memory | stim | 72 MiB / 70 MiB | 36 MiB / 36 MiB | 1.97 | loss | 7cc27865 |
| rep-d9 | dem_first | 65536 | packed | memory | xtim | 72 MiB / 70 MiB | 36 MiB / 36 MiB | 1.97 | loss | 7cc27865 |
| rot-d11-biased | dem_first | 1 | packed | memory | stim | 72 MiB / 70 MiB | 36 MiB / 36 MiB | 1.97 | loss | 7cc27865 |
| rot-d11-p0.01 | dem |  |  | memory | stim | 72 MiB / 70 MiB | 36 MiB / 36 MiB | 1.97 | loss | 7cc27865 |
| rot-d3 | dem_first | 1024 | packed | memory | xtim | 70 MiB / 72 MiB | 36 MiB / 36 MiB | 1.97 | loss | 7cc27865 |
| rot-d3 | dem_sample | 65536 | packed | memory | xtim | 70 MiB / 72 MiB | 36 MiB / 36 MiB | 1.97 | loss | 7cc27865 |
| rot-d5 | dem_sample | 1024 | packed | memory | xtim | 70 MiB / 72 MiB | 36 MiB / 36 MiB | 1.97 | loss | 7cc27865 |
| fresh-rot-d11 | measure_sample | 64 | default | memory | stim | 62 MiB / 64 MiB | 32 MiB / 32 MiB | 1.97 | loss | 7cc27865 |
| fresh-rot-d11 | one_shot |  |  | memory | stim | 62 MiB / 64 MiB | 32 MiB / 32 MiB | 1.97 | loss | 7cc27865 |
| fresh-rot-d11 | one_shot_again |  |  | memory | stim | 64 MiB / 62 MiB | 32 MiB / 32 MiB | 1.97 | loss | 7cc27865 |
| rot-d11 | frame_sample | 1024 | default | memory | stim | 62 MiB / 64 MiB | 32 MiB / 32 MiB | 1.97 | loss | 7cc27865 |
| rep-d9 | dem_first | 1 | packed | memory | xtim | 70 MiB / 70 MiB | 36 MiB / 36 MiB | 1.94 | loss | 7cc27865 |
| rep-d9 | dem_first | 1024 | packed | memory | xtim | 70 MiB / 70 MiB | 36 MiB / 36 MiB | 1.94 | loss | 7cc27865 |
| rep-d9 | dem_sample | 1 | packed | memory | xtim | 70 MiB / 70 MiB | 36 MiB / 36 MiB | 1.94 | loss | 7cc27865 |
| rep-d9 | dem_sample | 1024 | packed | memory | xtim | 70 MiB / 70 MiB | 36 MiB / 36 MiB | 1.94 | loss | 7cc27865 |
| rep-d9 | dem_sample | 64 | packed | memory | xtim | 70 MiB / 70 MiB | 36 MiB / 36 MiB | 1.94 | loss | 7cc27865 |
| rep-d9 | dem_sample | 65536 | packed | memory | stim | 70 MiB / 70 MiB | 36 MiB / 36 MiB | 1.94 | loss | 7cc27865 |
| rep-d9 | dem_sample | 65536 | packed | memory | xtim | 70 MiB / 70 MiB | 36 MiB / 36 MiB | 1.94 | loss | 7cc27865 |
| rep-d9 | dem_setup |  |  | memory | xtim | 70 MiB / 70 MiB | 36 MiB / 36 MiB | 1.94 | loss | 7cc27865 |
| rot-d11 | dem |  |  | memory | stim | 70 MiB / 70 MiB | 36 MiB / 36 MiB | 1.94 | loss | 7cc27865 |
| rot-d11-biased | dem_first | 1024 | packed | memory | stim | 70 MiB / 70 MiB | 36 MiB / 36 MiB | 1.94 | loss | 7cc27865 |
| rot-d11-biased | dem_sample | 1024 | default | memory | stim | 70 MiB / 70 MiB | 36 MiB / 36 MiB | 1.94 | loss | 7cc27865 |
| rot-d11-biased | dem_setup |  |  | memory | stim | 70 MiB / 70 MiB | 36 MiB / 36 MiB | 1.94 | loss | 7cc27865 |
| rot-d3 | dem_first | 1 | packed | memory | xtim | 70 MiB / 70 MiB | 36 MiB / 36 MiB | 1.94 | loss | 7cc27865 |
| rot-d3 | dem_first | 65536 | packed | memory | xtim | 70 MiB / 70 MiB | 36 MiB / 36 MiB | 1.94 | loss | 7cc27865 |
| rot-d3 | dem_sample | 1 | packed | memory | xtim | 70 MiB / 70 MiB | 36 MiB / 36 MiB | 1.94 | loss | 7cc27865 |
| rot-d3 | dem_sample | 1024 | packed | memory | xtim | 70 MiB / 70 MiB | 36 MiB / 36 MiB | 1.94 | loss | 7cc27865 |
| rot-d3 | dem_sample | 64 | packed | memory | xtim | 70 MiB / 70 MiB | 36 MiB / 36 MiB | 1.94 | loss | 7cc27865 |
| rot-d3 | dem_sample | 65536 | default | memory | stim | 70 MiB / 70 MiB | 36 MiB / 36 MiB | 1.94 | loss | 7cc27865 |
| rot-d3 | dem_setup |  |  | memory | xtim | 70 MiB / 70 MiB | 36 MiB / 36 MiB | 1.94 | loss | 7cc27865 |
| rot-d5 | dem_first | 1 | packed | memory | xtim | 70 MiB / 70 MiB | 36 MiB / 36 MiB | 1.94 | loss | 7cc27865 |
| rot-d5 | dem_first | 1024 | packed | memory | xtim | 70 MiB / 70 MiB | 36 MiB / 36 MiB | 1.94 | loss | 7cc27865 |
| rot-d5 | dem_sample | 1 | packed | memory | xtim | 70 MiB / 70 MiB | 36 MiB / 36 MiB | 1.94 | loss | 7cc27865 |
| rot-d5 | dem_sample | 64 | packed | memory | xtim | 70 MiB / 70 MiB | 36 MiB / 36 MiB | 1.94 | loss | 7cc27865 |
| rot-d5 | dem_setup |  |  | memory | xtim | 70 MiB / 70 MiB | 36 MiB / 36 MiB | 1.94 | loss | 7cc27865 |
| rep-d81 | dem_first | 1 | packed | memory | stim | 82 MiB / 82 MiB | 42 MiB / 42 MiB | 1.94 | loss | 7cc27865 |
| rep-d81 | dem_setup |  |  | memory | stim | 82 MiB / 82 MiB | 42 MiB / 42 MiB | 1.94 | loss | 7cc27865 |
| fresh-rot-d11 | frame_first | 1024 | packed | memory | stim | 62 MiB / 62 MiB | 32 MiB / 32 MiB | 1.94 | loss | 7cc27865 |
| fresh-rot-d11 | frame_sample | 1024 | default | memory | stim | 62 MiB / 62 MiB | 32 MiB / 32 MiB | 1.94 | loss | 7cc27865 |
| fresh-rot-d11 | measure_sample | 1 | default | memory | stim | 62 MiB / 62 MiB | 32 MiB / 32 MiB | 1.94 | loss | 7cc27865 |
| fresh-rot-d11 | measure_sample | 1 | packed | memory | stim | 62 MiB / 62 MiB | 32 MiB / 32 MiB | 1.94 | loss | 7cc27865 |
| fresh-rot-d11 | measure_sample | 1024 | packed | memory | stim | 62 MiB / 62 MiB | 32 MiB / 32 MiB | 1.94 | loss | 7cc27865 |
| fresh-rot-d11 | measure_sample | 64 | packed | memory | stim | 62 MiB / 62 MiB | 32 MiB / 32 MiB | 1.94 | loss | 7cc27865 |
| rot-d11 | frame_first | 1024 | packed | memory | stim | 62 MiB / 62 MiB | 32 MiB / 32 MiB | 1.94 | loss | 7cc27865 |
| rot-d11 | measure_sample | 1024 | default | memory | stim | 62 MiB / 62 MiB | 32 MiB / 32 MiB | 1.94 | loss | 7cc27865 |
| rot-d11 | one_shot |  |  | memory | stim | 62 MiB / 62 MiB | 32 MiB / 32 MiB | 1.94 | loss | 7cc27865 |
| rot-d11 | one_shot_again |  |  | memory | stim | 62 MiB / 62 MiB | 32 MiB / 32 MiB | 1.94 | loss | 7cc27865 |
| rot-d11-biased | frame_sample | 1024 | default | memory | stim | 62 MiB / 62 MiB | 32 MiB / 32 MiB | 1.94 | loss | 7cc27865 |
| rot-d11-biased | measure_sample | 1024 | default | memory | stim | 62 MiB / 62 MiB | 32 MiB / 32 MiB | 1.94 | loss | 7cc27865 |
| rot-d11-biased | one_shot_again |  |  | memory | stim | 62 MiB / 62 MiB | 32 MiB / 32 MiB | 1.94 | loss | 7cc27865 |
| rot-d11-p0.01 | frame_first | 1024 | packed | memory | stim | 62 MiB / 62 MiB | 32 MiB / 32 MiB | 1.94 | loss | 7cc27865 |
| rot-d11-p0.01 | frame_sample | 1024 | default | memory | stim | 62 MiB / 62 MiB | 32 MiB / 32 MiB | 1.94 | loss | 7cc27865 |
| rot-d11-p0.01 | measure_sample | 1024 | default | memory | stim | 62 MiB / 62 MiB | 32 MiB / 32 MiB | 1.94 | loss | 7cc27865 |
| rot-d11-p0.01 | one_shot_again |  |  | memory | stim | 62 MiB / 62 MiB | 32 MiB / 32 MiB | 1.94 | loss | 7cc27865 |
| rep-d81 | dem_sample | 1024 | default | memory | stim | 87 MiB / 88 MiB | 45 MiB / 47 MiB | 1.91 | loss | 7cc27865 |
| rep-d81 | dem_first | 1024 | packed | memory | stim | 82 MiB / 82 MiB | 44 MiB / 44 MiB | 1.86 | loss | 7cc27865 |
| rot-d3 | measure_sample | 65536 | packed | memory | stim | 64 MiB / 62 MiB | 34 MiB / 34 MiB | 1.85 | loss | 7cc27865 |
| rot-d11 | dem_sample | 64 | default | memory | stim | 72 MiB / 70 MiB | 38 MiB / 39 MiB | 1.85 | loss | 7cc27865 |
| rot-d11-p0.01 | dem_sample | 1 | packed | memory | stim | 72 MiB / 70 MiB | 39 MiB / 38 MiB | 1.84 | loss | 7cc27865 |
| rot-d11 | dem_sample | 64 | packed | memory | stim | 70 MiB / 70 MiB | 38 MiB / 38 MiB | 1.84 | loss | 7cc27865 |
| rot-d11-p0.01 | dem_sample | 1 | default | memory | stim | 70 MiB / 70 MiB | 38 MiB / 38 MiB | 1.84 | loss | 7cc27865 |
| rot-d5 | dem_first | 65536 | packed | memory | xtim | 70 MiB / 70 MiB | 38 MiB / 38 MiB | 1.84 | loss | 7cc27865 |
| rot-d5 | dem_sample | 65536 | packed | memory | xtim | 70 MiB / 70 MiB | 38 MiB / 38 MiB | 1.84 | loss | 7cc27865 |
| rot-d3 | measure_sample | 65536 | default | memory | stim | 63 MiB / 63 MiB | 34 MiB / 34 MiB | 1.84 | loss | 7cc27865 |
| rot-d11 | dem_sample | 1024 | default | memory | stim | 70 MiB / 70 MiB | 38 MiB / 39 MiB | 1.83 | loss | 7cc27865 |
| rot-d11-p0.01 | dem_sample | 64 | packed | memory | stim | 70 MiB / 70 MiB | 38 MiB / 39 MiB | 1.83 | loss | 7cc27865 |
| rot-d11-p0.01 | dem_sample | 1024 | default | memory | stim | 70 MiB / 70 MiB | 38 MiB / 39 MiB | 1.83 | loss | 7cc27865 |
| rep-d9 | dem_sample | 65536 | default | memory | stim | 72 MiB / 73 MiB | 39 MiB / 40 MiB | 1.83 | loss | 7cc27865 |
| rep-d9 | measure_sample | 65536 | packed | memory | stim | 62 MiB / 62 MiB | 34 MiB / 34 MiB | 1.82 | loss | 7cc27865 |
| rot-d11 | dem_sample | 1 | default | memory | stim | 70 MiB / 70 MiB | 39 MiB / 38 MiB | 1.82 | loss | 7cc27865 |
| rot-d11 | dem_sample | 1 | packed | memory | stim | 70 MiB / 70 MiB | 38 MiB / 39 MiB | 1.82 | loss | 7cc27865 |
| rot-d11-p0.01 | dem_sample | 64 | default | memory | stim | 70 MiB / 70 MiB | 39 MiB / 38 MiB | 1.81 | loss | 7cc27865 |
| rep-d81 | frame_first | 1 | packed | memory | stim | 64 MiB / 66 MiB | 36 MiB / 36 MiB | 1.81 | loss | 7cc27865 |
| rep-d81 | one_shot |  |  | memory | stim | 66 MiB / 64 MiB | 36 MiB / 36 MiB | 1.81 | loss | 7cc27865 |
| rot-d21 | measure_sample | 1024 | packed | memory | stim | 72 MiB / 72 MiB | 40 MiB / 40 MiB | 1.80 | loss | 7cc27865 |
| rot-d11 | dem_sample | 1024 | packed | memory | stim | 70 MiB / 70 MiB | 39 MiB / 39 MiB | 1.80 | loss | 7cc27865 |
| rot-d11-p0.01 | dem_sample | 1024 | packed | memory | stim | 70 MiB / 70 MiB | 39 MiB / 39 MiB | 1.80 | loss | 7cc27865 |
| rot-d3 | dem_sample | 1048576 | packed | memory | xtim | 72 MiB / 72 MiB | 40 MiB / 40 MiB | 1.79 | loss | 7cc27865 |
| rep-d81 | frame_sample | 1 | default | memory | stim | 64 MiB / 64 MiB | 36 MiB / 36 MiB | 1.78 | loss | 7cc27865 |
| rep-d81 | frame_sample | 1 | packed | memory | stim | 64 MiB / 64 MiB | 36 MiB / 36 MiB | 1.78 | loss | 7cc27865 |
| rep-d81 | frame_sample | 64 | default | memory | stim | 64 MiB / 64 MiB | 36 MiB / 36 MiB | 1.78 | loss | 7cc27865 |
| rep-d81 | frame_sample | 64 | packed | memory | stim | 64 MiB / 64 MiB | 36 MiB / 36 MiB | 1.78 | loss | 7cc27865 |
| rep-d81 | frame_setup |  |  | memory | stim | 64 MiB / 64 MiB | 36 MiB / 36 MiB | 1.78 | loss | 7cc27865 |
| rep-d81 | measure_sample | 1 | default | memory | stim | 64 MiB / 64 MiB | 36 MiB / 36 MiB | 1.78 | loss | 7cc27865 |
| rep-d81 | measure_sample | 1 | packed | memory | stim | 64 MiB / 64 MiB | 36 MiB / 36 MiB | 1.78 | loss | 7cc27865 |
| rep-d81 | measure_sample | 64 | default | memory | stim | 64 MiB / 64 MiB | 36 MiB / 36 MiB | 1.78 | loss | 7cc27865 |
| rep-d81 | measure_sample | 64 | packed | memory | stim | 64 MiB / 64 MiB | 36 MiB / 36 MiB | 1.78 | loss | 7cc27865 |
| rep-d81 | one_shot_again |  |  | memory | stim | 64 MiB / 64 MiB | 36 MiB / 36 MiB | 1.78 | loss | 7cc27865 |
| rot-d11 | dem_first | 1 | packed | memory | stim | 72 MiB / 70 MiB | 40 MiB / 40 MiB | 1.77 | loss | 7cc27865 |
| rot-d11-p0.01 | dem_first | 1 | packed | memory | stim | 70 MiB / 72 MiB | 40 MiB / 41 MiB | 1.76 | loss | 7cc27865 |
| rep-d9 | frame_first | 1 | packed | memory | xtim | 62 MiB / 64 MiB | 36 MiB / 36 MiB | 1.75 | loss | 7cc27865 |
| rep-d9 | frame_sample | 1 | packed | memory | xtim | 64 MiB / 62 MiB | 36 MiB / 36 MiB | 1.75 | loss | 7cc27865 |
| rot-d11-p0.01 | dem_first | 1024 | packed | memory | stim | 70 MiB / 70 MiB | 40 MiB / 40 MiB | 1.75 | loss | 7cc27865 |
| rot-d3 | frame_setup |  |  | memory | xtim | 62 MiB / 64 MiB | 36 MiB / 36 MiB | 1.75 | loss | 7cc27865 |
| rep-d81 | measure_sample | 1024 | default | memory | stim | 73 MiB / 74 MiB | 42 MiB / 42 MiB | 1.74 | loss | 7cc27865 |
| rot-d11 | dem_setup |  |  | memory | stim | 70 MiB / 70 MiB | 41 MiB / 40 MiB | 1.74 | loss | 7cc27865 |
| rot-d11 | dem_first | 1024 | packed | memory | stim | 70 MiB / 70 MiB | 40 MiB / 41 MiB | 1.74 | loss | 7cc27865 |
| rot-d11-p0.01 | dem_setup |  |  | memory | stim | 70 MiB / 70 MiB | 40 MiB / 41 MiB | 1.73 | loss | 7cc27865 |
| rep-d9 | frame_first | 1024 | packed | memory | xtim | 62 MiB / 62 MiB | 36 MiB / 36 MiB | 1.72 | loss | 7cc27865 |
| rep-d9 | frame_first | 65536 | packed | memory | stim | 62 MiB / 62 MiB | 36 MiB / 36 MiB | 1.72 | loss | 7cc27865 |
| rep-d9 | frame_sample | 1024 | packed | memory | xtim | 62 MiB / 62 MiB | 36 MiB / 36 MiB | 1.72 | loss | 7cc27865 |
| rep-d9 | frame_sample | 64 | packed | memory | xtim | 62 MiB / 62 MiB | 36 MiB / 36 MiB | 1.72 | loss | 7cc27865 |
| rep-d9 | frame_sample | 65536 | packed | memory | stim | 62 MiB / 62 MiB | 36 MiB / 36 MiB | 1.72 | loss | 7cc27865 |
| rep-d9 | frame_setup |  |  | memory | xtim | 62 MiB / 62 MiB | 36 MiB / 36 MiB | 1.72 | loss | 7cc27865 |
| rot-d3 | frame_first | 1 | packed | memory | xtim | 62 MiB / 62 MiB | 36 MiB / 36 MiB | 1.72 | loss | 7cc27865 |
| rot-d3 | frame_first | 1024 | packed | memory | xtim | 62 MiB / 62 MiB | 36 MiB / 36 MiB | 1.72 | loss | 7cc27865 |
| rot-d3 | frame_first | 65536 | packed | memory | stim | 62 MiB / 62 MiB | 36 MiB / 36 MiB | 1.72 | loss | 7cc27865 |
| rot-d3 | frame_first | 65536 | packed | memory | xtim | 62 MiB / 62 MiB | 36 MiB / 36 MiB | 1.72 | loss | 7cc27865 |
| rot-d3 | frame_sample | 1 | packed | memory | xtim | 62 MiB / 62 MiB | 36 MiB / 36 MiB | 1.72 | loss | 7cc27865 |
| rot-d3 | frame_sample | 1024 | packed | memory | xtim | 62 MiB / 62 MiB | 36 MiB / 36 MiB | 1.72 | loss | 7cc27865 |
| rot-d3 | frame_sample | 64 | packed | memory | xtim | 62 MiB / 62 MiB | 36 MiB / 36 MiB | 1.72 | loss | 7cc27865 |
| rot-d3 | frame_sample | 65536 | packed | memory | stim | 62 MiB / 62 MiB | 36 MiB / 36 MiB | 1.72 | loss | 7cc27865 |
| rot-d3 | frame_sample | 65536 | packed | memory | xtim | 62 MiB / 62 MiB | 36 MiB / 36 MiB | 1.72 | loss | 7cc27865 |
| rep-d81 | frame_first | 1024 | packed | memory | stim | 64 MiB / 64 MiB | 38 MiB / 38 MiB | 1.68 | loss | 7cc27865 |
| rep-d81 | frame_sample | 1024 | packed | memory | stim | 64 MiB / 64 MiB | 38 MiB / 38 MiB | 1.68 | loss | 7cc27865 |
| rep-d81 | measure_sample | 1024 | packed | memory | stim | 64 MiB / 64 MiB | 38 MiB / 38 MiB | 1.68 | loss | 7cc27865 |
| rot-d21 | frame_sample | 1 | packed | memory | stim | 68 MiB / 66 MiB | 40 MiB / 40 MiB | 1.67 | loss | 7cc27865 |
| rot-d21 | measure_sample | 1 | packed | memory | stim | 66 MiB / 68 MiB | 40 MiB / 40 MiB | 1.67 | loss | 7cc27865 |
| rot-d21 | measure_sample | 64 | packed | memory | stim | 67 MiB / 67 MiB | 40 MiB / 40 MiB | 1.67 | loss | 7cc27865 |
| rot-d21 | measure_sample | 64 | default | memory | stim | 67 MiB / 67 MiB | 40 MiB / 40 MiB | 1.67 | loss | 7cc27865 |
| rep-d9 | dem_sample | 1048576 | packed | memory | xtim | 79 MiB / 79 MiB | 48 MiB / 47 MiB | 1.67 | loss | 7cc27865 |
| fresh-rot-d5 | frame_sample | 65536 | packed | memory | xtim | 62 MiB / 64 MiB | 38 MiB / 38 MiB | 1.66 | loss | 7cc27865 |
| rot-d5 | frame_sample | 1024 | packed | memory | xtim | 64 MiB / 62 MiB | 38 MiB / 38 MiB | 1.66 | loss | 7cc27865 |
| rot-d5 | frame_setup |  |  | memory | xtim | 62 MiB / 64 MiB | 38 MiB / 38 MiB | 1.66 | loss | 7cc27865 |
| rot-d21 | frame_first | 1 | packed | memory | stim | 66 MiB / 66 MiB | 40 MiB / 40 MiB | 1.65 | loss | 7cc27865 |
| rot-d21 | frame_sample | 1 | default | memory | stim | 66 MiB / 66 MiB | 40 MiB / 40 MiB | 1.65 | loss | 7cc27865 |
| rot-d21 | frame_sample | 64 | default | memory | stim | 66 MiB / 66 MiB | 40 MiB / 40 MiB | 1.65 | loss | 7cc27865 |
| rot-d21 | frame_sample | 64 | packed | memory | stim | 66 MiB / 66 MiB | 40 MiB / 40 MiB | 1.65 | loss | 7cc27865 |
| rot-d21 | frame_setup |  |  | memory | stim | 66 MiB / 66 MiB | 40 MiB / 40 MiB | 1.65 | loss | 7cc27865 |
| rot-d21 | measure_sample | 1 | default | memory | stim | 66 MiB / 66 MiB | 40 MiB / 40 MiB | 1.65 | loss | 7cc27865 |
| rot-d5 | measure_sample | 65536 | packed | memory | stim | 62 MiB / 62 MiB | 38 MiB / 38 MiB | 1.64 | loss | 7cc27865 |
| fresh-rot-d5 | frame_first | 1 | packed | memory | xtim | 62 MiB / 62 MiB | 38 MiB / 38 MiB | 1.63 | loss | 7cc27865 |
| fresh-rot-d5 | frame_first | 1024 | packed | memory | xtim | 62 MiB / 62 MiB | 38 MiB / 38 MiB | 1.63 | loss | 7cc27865 |
| fresh-rot-d5 | frame_first | 65536 | packed | memory | xtim | 62 MiB / 62 MiB | 38 MiB / 38 MiB | 1.63 | loss | 7cc27865 |
| fresh-rot-d5 | frame_sample | 1 | packed | memory | xtim | 62 MiB / 62 MiB | 38 MiB / 38 MiB | 1.63 | loss | 7cc27865 |
| fresh-rot-d5 | frame_sample | 1024 | packed | memory | xtim | 62 MiB / 62 MiB | 38 MiB / 38 MiB | 1.63 | loss | 7cc27865 |
| fresh-rot-d5 | frame_sample | 64 | packed | memory | xtim | 62 MiB / 62 MiB | 38 MiB / 38 MiB | 1.63 | loss | 7cc27865 |
| fresh-rot-d5 | frame_setup |  |  | memory | xtim | 62 MiB / 62 MiB | 38 MiB / 38 MiB | 1.63 | loss | 7cc27865 |
| rep-d9 | frame_first | 65536 | packed | memory | xtim | 62 MiB / 62 MiB | 38 MiB / 38 MiB | 1.63 | loss | 7cc27865 |
| rep-d9 | frame_sample | 65536 | packed | memory | xtim | 62 MiB / 62 MiB | 38 MiB / 38 MiB | 1.63 | loss | 7cc27865 |
| rot-d3 | frame_sample | 65536 | default | memory | stim | 62 MiB / 62 MiB | 38 MiB / 38 MiB | 1.63 | loss | 7cc27865 |
| rot-d5 | frame_first | 1 | packed | memory | xtim | 62 MiB / 62 MiB | 38 MiB / 38 MiB | 1.63 | loss | 7cc27865 |
| rot-d5 | frame_first | 1024 | packed | memory | xtim | 62 MiB / 62 MiB | 38 MiB / 38 MiB | 1.63 | loss | 7cc27865 |
| rot-d5 | frame_first | 65536 | packed | memory | xtim | 62 MiB / 62 MiB | 38 MiB / 38 MiB | 1.63 | loss | 7cc27865 |
| rot-d5 | frame_sample | 1 | packed | memory | xtim | 62 MiB / 62 MiB | 38 MiB / 38 MiB | 1.63 | loss | 7cc27865 |
| rot-d5 | frame_sample | 64 | packed | memory | xtim | 62 MiB / 62 MiB | 38 MiB / 38 MiB | 1.63 | loss | 7cc27865 |
| rot-d5 | frame_sample | 65536 | packed | memory | xtim | 62 MiB / 62 MiB | 38 MiB / 38 MiB | 1.63 | loss | 7cc27865 |
| rot-d5 | frame_first | 65536 | packed | memory | stim | 62 MiB / 62 MiB | 39 MiB / 38 MiB | 1.61 | loss | 7cc27865 |
| rot-d5 | frame_sample | 65536 | packed | memory | stim | 62 MiB / 62 MiB | 39 MiB / 39 MiB | 1.60 | loss | 7cc27865 |
| rot-d5 | dem_sample | 1048576 | packed | memory | xtim | 83 MiB / 83 MiB | 53 MiB / 52 MiB | 1.59 | loss | 7cc27865 |
| rep-d81 | frame_sample | 1024 | default | memory | stim | 68 MiB / 67 MiB | 43 MiB / 43 MiB | 1.59 | loss | 7cc27865 |
| rep-d9 | frame_sample | 65536 | default | memory | stim | 64 MiB / 63 MiB | 41 MiB / 40 MiB | 1.58 | loss | 7cc27865 |
| fresh-rot-d5 | measure_sample | 65536 | packed | memory | stim | 64 MiB / 62 MiB | 40 MiB / 40 MiB | 1.57 | loss | 7cc27865 |
| rot-d21 | one_shot |  |  | memory | stim | 66 MiB / 66 MiB | 42 MiB / 42 MiB | 1.57 | loss | 7cc27865 |
| rot-d21 | one_shot_again |  |  | memory | stim | 66 MiB / 66 MiB | 42 MiB / 42 MiB | 1.57 | loss | 7cc27865 |
| rot-d3 | build |  |  | memory | stim | 46 MiB / 48 MiB | 30 MiB / 30 MiB | 1.57 | loss | 7cc27865 |
| fresh-rot-d5 | frame_sample | 65536 | packed | memory | stim | 62 MiB / 64 MiB | 40 MiB / 41 MiB | 1.56 | loss | 7cc27865 |
| fresh-rot-d5 | frame_first | 65536 | packed | memory | stim | 62 MiB / 62 MiB | 41 MiB / 40 MiB | 1.54 | loss | 7cc27865 |
| rot-d21 | frame_sample | 1024 | packed | memory | stim | 67 MiB / 68 MiB | 44 MiB / 44 MiB | 1.53 | loss | 7cc27865 |
| fresh-rot-d11 | build |  |  | memory | stim | 46 MiB / 46 MiB | 30 MiB / 30 MiB | 1.53 | loss | 7cc27865 |
| fresh-rot-d5 | build |  |  | memory | stim | 46 MiB / 46 MiB | 30 MiB / 30 MiB | 1.53 | loss | 7cc27865 |
| rep-d9 | build |  |  | memory | stim | 46 MiB / 46 MiB | 30 MiB / 30 MiB | 1.53 | loss | 7cc27865 |
| rot-d11 | build |  |  | memory | stim | 46 MiB / 46 MiB | 30 MiB / 30 MiB | 1.53 | loss | 7cc27865 |
| rot-d11-biased | build |  |  | memory | stim | 46 MiB / 46 MiB | 30 MiB / 30 MiB | 1.53 | loss | 7cc27865 |
| rot-d11-p0.01 | build |  |  | memory | stim | 46 MiB / 46 MiB | 30 MiB / 30 MiB | 1.53 | loss | 7cc27865 |
| rot-d5 | build |  |  | memory | stim | 46 MiB / 46 MiB | 30 MiB / 30 MiB | 1.53 | loss | 7cc27865 |
| rot-d3 | frame_sample | 1048576 | packed | memory | xtim | 63 MiB / 62 MiB | 41 MiB / 41 MiB | 1.53 | loss | 7cc27865 |
| rot-d11 | dem |  |  | memory | xtim | 70 MiB / 70 MiB | 46 MiB / 46 MiB | 1.52 | loss | 7cc27865 |
| rot-d11-p0.01 | dem |  |  | memory | xtim | 72 MiB / 70 MiB | 48 MiB / 46 MiB | 1.51 | loss | 7cc27865 |
| rot-d11-biased | dem |  |  | memory | xtim | 70 MiB / 70 MiB | 46 MiB / 48 MiB | 1.49 | loss | 7cc27865 |
| rot-d5-r1000 | measure_sample | 1024 | packed | memory | stim | 102 MiB / 101 MiB | 68 MiB / 69 MiB | 1.49 | loss | 7cc27865 |
| rot-d21 | frame_sample | 1024 | default | memory | stim | 76 MiB / 76 MiB | 51 MiB / 51 MiB | 1.48 | loss | 7cc27865 |
| rot-d11 | dem_first | 1 | packed | memory | xtim | 72 MiB / 70 MiB | 48 MiB / 48 MiB | 1.48 | loss | 7cc27865 |
| rot-d11-biased | dem_first | 1 | packed | memory | xtim | 72 MiB / 70 MiB | 48 MiB / 48 MiB | 1.48 | loss | 7cc27865 |
| rot-d11-p0.01 | dem_first | 1 | packed | memory | xtim | 70 MiB / 72 MiB | 48 MiB / 48 MiB | 1.48 | loss | 7cc27865 |
| rot-d11-p0.01 | dem_sample | 1 | packed | memory | xtim | 72 MiB / 70 MiB | 48 MiB / 48 MiB | 1.48 | loss | 7cc27865 |
| rot-d5 | dem_sample | 65536 | packed | memory | stim | 70 MiB / 70 MiB | 47 MiB / 47 MiB | 1.48 | loss | 7cc27865 |
| rot-d5 | dem_first | 65536 | packed | memory | stim | 70 MiB / 70 MiB | 48 MiB / 47 MiB | 1.47 | loss | 7cc27865 |
| rot-d3 | build |  |  | memory | xtim | 46 MiB / 48 MiB | 32 MiB / 32 MiB | 1.47 | loss | 7cc27865 |
| rep-d9 | frame_sample | 1048576 | packed | memory | xtim | 69 MiB / 70 MiB | 47 MiB / 47 MiB | 1.47 | loss | 7cc27865 |
| rot-d5 | frame_sample | 65536 | default | memory | stim | 66 MiB / 66 MiB | 45 MiB / 45 MiB | 1.46 | loss | 7cc27865 |
| rot-d11 | dem_first | 1024 | packed | memory | xtim | 70 MiB / 70 MiB | 48 MiB / 48 MiB | 1.46 | loss | 7cc27865 |
| rot-d11 | dem_sample | 1 | packed | memory | xtim | 70 MiB / 70 MiB | 48 MiB / 48 MiB | 1.46 | loss | 7cc27865 |
| rot-d11 | dem_sample | 1024 | packed | memory | xtim | 70 MiB / 70 MiB | 48 MiB / 48 MiB | 1.46 | loss | 7cc27865 |
| rot-d11 | dem_sample | 64 | packed | memory | xtim | 70 MiB / 70 MiB | 48 MiB / 48 MiB | 1.46 | loss | 7cc27865 |
| rot-d11 | dem_setup |  |  | memory | xtim | 70 MiB / 70 MiB | 48 MiB / 48 MiB | 1.46 | loss | 7cc27865 |
| rot-d11-biased | dem_first | 1024 | packed | memory | xtim | 70 MiB / 70 MiB | 48 MiB / 48 MiB | 1.46 | loss | 7cc27865 |
| rot-d11-biased | dem_sample | 1 | packed | memory | xtim | 70 MiB / 70 MiB | 48 MiB / 48 MiB | 1.46 | loss | 7cc27865 |
| rot-d11-biased | dem_sample | 1024 | packed | memory | xtim | 70 MiB / 70 MiB | 48 MiB / 48 MiB | 1.46 | loss | 7cc27865 |
| rot-d11-biased | dem_sample | 64 | packed | memory | xtim | 70 MiB / 70 MiB | 48 MiB / 48 MiB | 1.46 | loss | 7cc27865 |
| rot-d11-biased | dem_setup |  |  | memory | xtim | 70 MiB / 70 MiB | 48 MiB / 48 MiB | 1.46 | loss | 7cc27865 |
| rot-d11-p0.01 | dem_first | 1024 | packed | memory | xtim | 70 MiB / 70 MiB | 48 MiB / 48 MiB | 1.46 | loss | 7cc27865 |
| rot-d11-p0.01 | dem_sample | 1024 | packed | memory | xtim | 70 MiB / 70 MiB | 48 MiB / 48 MiB | 1.46 | loss | 7cc27865 |
| rot-d11-p0.01 | dem_sample | 64 | packed | memory | xtim | 70 MiB / 70 MiB | 48 MiB / 48 MiB | 1.46 | loss | 7cc27865 |
| rot-d11-p0.01 | dem_setup |  |  | memory | xtim | 70 MiB / 70 MiB | 48 MiB / 48 MiB | 1.46 | loss | 7cc27865 |
| rot-d21 | frame_first | 1024 | packed | memory | stim | 67 MiB / 67 MiB | 46 MiB / 46 MiB | 1.46 | loss | 7cc27865 |
| fresh-rot-d5 | build |  |  | memory | xtim | 46 MiB / 46 MiB | 32 MiB / 32 MiB | 1.44 | loss | 7cc27865 |
| rep-d9 | build |  |  | memory | xtim | 46 MiB / 46 MiB | 32 MiB / 32 MiB | 1.44 | loss | 7cc27865 |
| rot-d5 | build |  |  | memory | xtim | 46 MiB / 46 MiB | 32 MiB / 32 MiB | 1.44 | loss | 7cc27865 |
| rot-d11 | dem_sample | 65536 | packed | memory | xtim | 79 MiB / 79 MiB | 55 MiB / 55 MiB | 1.43 | loss | 7cc27865 |
| rot-d11 | dem_first | 65536 | packed | memory | xtim | 79 MiB / 79 MiB | 56 MiB / 55 MiB | 1.43 | loss | 7cc27865 |
| rot-d11-biased | dem_first | 65536 | packed | memory | xtim | 78 MiB / 79 MiB | 56 MiB / 55 MiB | 1.41 | loss | 7cc27865 |
| fresh-rot-d5 | frame_sample | 65536 | default | memory | stim | 66 MiB / 66 MiB | 47 MiB / 47 MiB | 1.41 | loss | 7cc27865 |
| rot-d5-r1000 | frame_sample | 1024 | packed | memory | stim | 91 MiB / 91 MiB | 65 MiB / 65 MiB | 1.41 | loss | 7cc27865 |
| fresh-rot-d5 | frame_sample | 1048576 | packed | memory | xtim | 75 MiB / 74 MiB | 53 MiB / 53 MiB | 1.40 | loss | 7cc27865 |
| rot-d11-biased | dem_sample | 65536 | packed | memory | xtim | 78 MiB / 77 MiB | 56 MiB / 56 MiB | 1.39 | loss | 7cc27865 |
| rot-d5 | dem_sample | 65536 | default | memory | stim | 75 MiB / 75 MiB | 54 MiB / 54 MiB | 1.39 | loss | 7cc27865 |
| rot-d3-r5000 | measure_sample | 1024 | packed | memory | stim | 154 MiB / 155 MiB | 112 MiB / 112 MiB | 1.38 | loss | 7cc27865 |
| rot-d5 | frame_sample | 1048576 | packed | memory | xtim | 74 MiB / 74 MiB | 53 MiB / 54 MiB | 1.38 | loss | 7cc27865 |
| fresh-rot-d11 | build |  |  | memory | xtim | 46 MiB / 46 MiB | 34 MiB / 34 MiB | 1.35 | loss | 7cc27865 |
| rot-d11 | build |  |  | memory | xtim | 46 MiB / 46 MiB | 34 MiB / 34 MiB | 1.35 | loss | 7cc27865 |
| rot-d11-biased | build |  |  | memory | xtim | 46 MiB / 46 MiB | 34 MiB / 34 MiB | 1.35 | loss | 7cc27865 |
| rot-d11-p0.01 | build |  |  | memory | xtim | 46 MiB / 46 MiB | 34 MiB / 34 MiB | 1.35 | loss | 7cc27865 |
| rot-d11-p0.01 | dem_sample | 65536 | packed | memory | xtim | 79 MiB / 79 MiB | 58 MiB / 59 MiB | 1.35 | loss | 7cc27865 |
| rot-d11-p0.01 | dem_first | 65536 | packed | memory | xtim | 79 MiB / 79 MiB | 58 MiB / 59 MiB | 1.35 | loss | 7cc27865 |
| rot-d5-r1000 | measure_sample | 64 | default | memory | stim | 92 MiB / 91 MiB | 69 MiB / 68 MiB | 1.34 | loss | 7cc27865 |
| rot-d5-r1000 | frame_sample | 1 | packed | memory | stim | 83 MiB / 83 MiB | 62 MiB / 62 MiB | 1.33 | loss | 7cc27865 |
| rot-d3 | measure_sample | 1048576 | default | memory | stim | 126 MiB / 126 MiB | 95 MiB / 94 MiB | 1.33 | loss | 7cc27865 |
| rot-d5-r1000 | frame_sample | 64 | default | memory | stim | 83 MiB / 83 MiB | 62 MiB / 62 MiB | 1.33 | loss | 7cc27865 |
| rot-d5-r1000 | frame_sample | 64 | packed | memory | stim | 82 MiB / 83 MiB | 62 MiB / 62 MiB | 1.32 | loss | 7cc27865 |
| rep-d9 | decoder_setup |  |  | memory | pymatching | 106 MiB / 106 MiB | 80 MiB / 80 MiB | 1.32 | loss | 7cc27865 |
| rot-d3 | decoder_setup |  |  | memory | pymatching | 106 MiB / 106 MiB | 80 MiB / 80 MiB | 1.32 | loss | 7cc27865 |
| rot-d5-r1000 | frame_sample | 1 | default | memory | stim | 83 MiB / 82 MiB | 62 MiB / 62 MiB | 1.32 | loss | 7cc27865 |
| rot-d5 | decoder_setup |  |  | memory | pymatching | 106 MiB / 105 MiB | 80 MiB / 80 MiB | 1.32 | loss | 7cc27865 |
| rot-d21 | build |  |  | memory | stim | 50 MiB / 50 MiB | 38 MiB / 38 MiB | 1.32 | loss | 7cc27865 |
| rot-d5-r1000 | one_shot_again |  |  | memory | stim | 87 MiB / 86 MiB | 66 MiB / 66 MiB | 1.31 | loss | 7cc27865 |
| rot-d5-r1000 | measure_sample | 64 | packed | memory | stim | 89 MiB / 88 MiB | 67 MiB / 68 MiB | 1.31 | loss | 7cc27865 |
| rep-d81 | build |  |  | memory | stim | 46 MiB / 48 MiB | 36 MiB / 36 MiB | 1.31 | loss | 7cc27865 |
| rot-d11-biased | decoder_setup |  |  | memory | pymatching | 106 MiB / 106 MiB | 82 MiB / 82 MiB | 1.29 | loss | 7cc27865 |
| rot-d5-r1000 | frame_setup |  |  | memory | stim | 82 MiB / 82 MiB | 64 MiB / 64 MiB | 1.28 | loss | 7cc27865 |
| rot-d5-r1000 | one_shot |  |  | memory | stim | 85 MiB / 85 MiB | 66 MiB / 66 MiB | 1.28 | loss | 7cc27865 |
| rot-d5-r1000 | frame_first | 1 | packed | memory | stim | 82 MiB / 82 MiB | 64 MiB / 64 MiB | 1.28 | loss | 7cc27865 |
| rot-d5-r1000 | frame_sample | 1024 | default | memory | stim | 113 MiB / 113 MiB | 88 MiB / 88 MiB | 1.28 | loss | 7cc27865 |
| rot-d5-r1000 | measure_sample | 1 | default | memory | stim | 84 MiB / 86 MiB | 68 MiB / 68 MiB | 1.25 | loss | 7cc27865 |
| rot-d5-r1000 | measure_sample | 1 | packed | memory | stim | 85 MiB / 85 MiB | 68 MiB / 68 MiB | 1.24 | loss | 7cc27865 |
| rot-d21 | dem |  |  | memory | stim | 118 MiB / 119 MiB | 95 MiB / 95 MiB | 1.24 | loss | 7cc27865 |
| rot-d11-biased | measure_sample | 65536 | packed | memory | stim | 82 MiB / 82 MiB | 67 MiB / 67 MiB | 1.23 | loss | 7cc27865 |
| rot-d11 | measure_sample | 65536 | packed | memory | stim | 82 MiB / 82 MiB | 67 MiB / 67 MiB | 1.23 | loss | 7cc27865 |
| rot-d5-r1000 | frame_first | 1024 | packed | memory | stim | 92 MiB / 92 MiB | 76 MiB / 76 MiB | 1.22 | loss | 7cc27865 |
| rot-d11-p0.01 | measure_sample | 65536 | packed | memory | stim | 82 MiB / 81 MiB | 67 MiB / 67 MiB | 1.21 | loss | 7cc27865 |
| rot-d3-r5000 | measure_sample | 64 | default | memory | stim | 136 MiB / 136 MiB | 112 MiB / 112 MiB | 1.21 | loss | 7cc27865 |
| rot-d5-r1000 | read |  |  | memory | stim | 87 MiB / 87 MiB | 72 MiB / 72 MiB | 1.21 | loss | 7cc27865 |
| rot-d11 | decoder_setup |  |  | memory | pymatching | 106 MiB / 106 MiB | 88 MiB / 88 MiB | 1.20 | loss | 7cc27865 |
| rot-d11-p0.01 | decoder_setup |  |  | memory | pymatching | 106 MiB / 106 MiB | 88 MiB / 88 MiB | 1.20 | loss | 7cc27865 |
| rot-d3-r5000 | frame_sample | 64 | default | memory | stim | 119 MiB / 119 MiB | 99 MiB / 99 MiB | 1.20 | loss | 7cc27865 |
| rot-d5-r1000 | dem_sample | 1024 | default | memory | stim | 235 MiB / 236 MiB | 196 MiB / 196 MiB | 1.20 | loss | 7cc27865 |
| rot-d3-r5000 | frame_sample | 64 | packed | memory | stim | 117 MiB / 117 MiB | 98 MiB / 98 MiB | 1.19 | loss | 7cc27865 |
| rot-d3-r5000 | frame_sample | 1024 | packed | memory | stim | 136 MiB / 138 MiB | 116 MiB / 115 MiB | 1.19 | loss | 7cc27865 |
| rot-d3-r5000 | frame_sample | 1 | packed | memory | stim | 117 MiB / 117 MiB | 98 MiB / 99 MiB | 1.19 | loss | 7cc27865 |
| rot-d3-r5000 | frame_sample | 1 | default | memory | stim | 117 MiB / 117 MiB | 99 MiB / 98 MiB | 1.18 | loss | 7cc27865 |
| rot-d3-r5000 | measure_sample | 64 | packed | memory | stim | 133 MiB / 132 MiB | 112 MiB / 112 MiB | 1.18 | loss | 7cc27865 |
| rot-d5-r1000 | dem_sample | 1024 | packed | memory | stim | 230 MiB / 229 MiB | 195 MiB / 194 MiB | 1.18 | loss | 7cc27865 |
| rot-d5-r1000 | dem_sample | 64 | default | memory | stim | 229 MiB / 231 MiB | 196 MiB / 195 MiB | 1.17 | loss | 7cc27865 |
| rot-d5-r1000 | dem_sample | 1 | packed | memory | stim | 229 MiB / 229 MiB | 195 MiB / 195 MiB | 1.17 | loss | 7cc27865 |
| rot-d5-r1000 | dem_sample | 1 | default | memory | stim | 228 MiB / 229 MiB | 196 MiB / 195 MiB | 1.17 | loss | 7cc27865 |
| rot-d5-r1000 | dem_sample | 64 | packed | memory | stim | 229 MiB / 228 MiB | 195 MiB / 196 MiB | 1.17 | loss | 7cc27865 |
| rot-d21 | dem_sample | 1024 | default | memory | stim | 122 MiB / 122 MiB | 106 MiB / 105 MiB | 1.16 | loss | 7cc27865 |
| rep-d81 | dem_sample | 1024 | packed | memory | xtim | 82 MiB / 82 MiB | 71 MiB / 71 MiB | 1.16 | loss | 7cc27865 |
| rep-d81 | dem_setup |  |  | memory | xtim | 82 MiB / 82 MiB | 71 MiB / 71 MiB | 1.15 | loss | 7cc27865 |
| rot-d5-r1000 | build |  |  | memory | stim | 66 MiB / 66 MiB | 57 MiB / 57 MiB | 1.15 | loss | 7cc27865 |
| rep-d81 | dem_first | 1 | packed | memory | xtim | 82 MiB / 82 MiB | 71 MiB / 71 MiB | 1.15 | loss | 7cc27865 |
| rep-d81 | dem_sample | 1 | packed | memory | xtim | 82 MiB / 82 MiB | 71 MiB / 71 MiB | 1.15 | loss | 7cc27865 |
| rep-d81 | dem_sample | 64 | packed | memory | xtim | 82 MiB / 82 MiB | 72 MiB / 71 MiB | 1.14 | loss | 7cc27865 |
| rep-d81 | dem_first | 1024 | packed | memory | xtim | 82 MiB / 82 MiB | 72 MiB / 72 MiB | 1.14 | loss | 7cc27865 |
| rot-d3-r5000 | one_shot_again |  |  | memory | stim | 131 MiB / 131 MiB | 116 MiB / 116 MiB | 1.13 | loss | 7cc27865 |
| rot-d3-r5000 | one_shot |  |  | memory | stim | 130 MiB / 130 MiB | 116 MiB / 116 MiB | 1.12 | loss | 7cc27865 |
| rot-d3-r5000 | measure_sample | 1 | default | memory | stim | 125 MiB / 125 MiB | 111 MiB / 112 MiB | 1.12 | loss | 7cc27865 |
| rot-d11 | dem_sample | 1048576 | packed | memory | xtim | 236 MiB / 236 MiB | 210 MiB / 210 MiB | 1.12 | loss | 7cc27865 |
| rot-d21 | dem_sample | 1 | packed | memory | stim | 118 MiB / 119 MiB | 106 MiB / 105 MiB | 1.12 | loss | 7cc27865 |
| rot-d21 | dem_sample | 1 | default | memory | stim | 119 MiB / 119 MiB | 106 MiB / 106 MiB | 1.12 | loss | 7cc27865 |
| rep-d81 | dem_first | 65536 | packed | memory | xtim | 134 MiB / 133 MiB | 119 MiB / 119 MiB | 1.12 | loss | 7cc27865 |
| rot-d21 | dem_sample | 64 | default | memory | stim | 120 MiB / 118 MiB | 106 MiB / 106 MiB | 1.12 | loss | 7cc27865 |
| rep-d81 | dem_sample | 65536 | packed | memory | xtim | 134 MiB / 133 MiB | 119 MiB / 119 MiB | 1.12 | loss | 7cc27865 |
| rep-d81 | dem |  |  | memory | xtim | 80 MiB / 80 MiB | 72 MiB / 71 MiB | 1.12 | loss | 7cc27865 |
| rot-d21 | dem_sample | 64 | packed | memory | stim | 119 MiB / 119 MiB | 107 MiB / 107 MiB | 1.12 | loss | 7cc27865 |
| rot-d3-r5000 | frame_first | 1024 | packed | memory | stim | 137 MiB / 136 MiB | 123 MiB / 122 MiB | 1.11 | loss | 7cc27865 |
| rot-d3-r5000 | measure_sample | 1 | packed | memory | stim | 125 MiB / 126 MiB | 112 MiB / 113 MiB | 1.11 | loss | 7cc27865 |
| rot-d21 | dem_sample | 1024 | packed | memory | stim | 118 MiB / 119 MiB | 106 MiB / 106 MiB | 1.11 | loss | 7cc27865 |
| rot-d11-biased | dem_sample | 1048576 | packed | memory | xtim | 234 MiB / 235 MiB | 211 MiB / 211 MiB | 1.11 | loss | 7cc27865 |
| rot-d3-r5000 | frame_first | 1 | packed | memory | stim | 117 MiB / 117 MiB | 105 MiB / 105 MiB | 1.11 | loss | 7cc27865 |
| rot-d3-r5000 | frame_setup |  |  | memory | stim | 117 MiB / 116 MiB | 105 MiB / 105 MiB | 1.11 | loss | 7cc27865 |
| rot-d11-p0.01 | dem_sample | 1048576 | packed | memory | xtim | 236 MiB / 236 MiB | 214 MiB / 213 MiB | 1.11 | loss | 7cc27865 |
| rot-d3-r5000 | frame_sample | 1024 | default | memory | stim | 170 MiB / 171 MiB | 155 MiB / 155 MiB | 1.10 | loss | 7cc27865 |
| rep-d81 | measure_sample | 65536 | packed | memory | stim | 165 MiB / 164 MiB | 152 MiB / 152 MiB | 1.09 | loss | 7cc27865 |
| rot-d3-r5000 | read |  |  | memory | stim | 150 MiB / 150 MiB | 138 MiB / 138 MiB | 1.09 | loss | 7cc27865 |
| rot-d3-r5000 | dem_sample | 1 | packed | memory | stim | 309 MiB / 312 MiB | 287 MiB / 287 MiB | 1.08 | loss | 7cc27865 |
| rot-d3-r5000 | dem_sample | 1024 | packed | memory | stim | 308 MiB / 310 MiB | 285 MiB / 286 MiB | 1.08 | loss | 7cc27865 |
| rot-d3-r5000 | dem_sample | 1 | default | memory | stim | 308 MiB / 311 MiB | 287 MiB / 287 MiB | 1.08 | loss | 7cc27865 |
| rot-d3-r5000 | dem_sample | 64 | default | memory | stim | 309 MiB / 311 MiB | 287 MiB / 287 MiB | 1.08 | loss | 7cc27865 |
| rot-d11-biased | frame_sample | 65536 | packed | memory | xtim | 69 MiB / 70 MiB | 65 MiB / 64 MiB | 1.08 | loss | 7cc27865 |
| rot-d3-r5000 | dem_sample | 64 | packed | memory | stim | 309 MiB / 309 MiB | 287 MiB / 287 MiB | 1.08 | loss | 7cc27865 |
| fresh-rot-d11 | frame_sample | 65536 | packed | memory | xtim | 70 MiB / 70 MiB | 65 MiB / 65 MiB | 1.08 | loss | 7cc27865 |
| fresh-rot-d11 | frame_first | 1 | packed | memory | xtim | 62 MiB / 62 MiB | 58 MiB / 58 MiB | 1.07 | loss | 7cc27865 |
| fresh-rot-d11 | frame_first | 1024 | packed | memory | xtim | 62 MiB / 62 MiB | 58 MiB / 58 MiB | 1.07 | loss | 7cc27865 |
| fresh-rot-d11 | frame_sample | 1 | packed | memory | xtim | 62 MiB / 62 MiB | 58 MiB / 58 MiB | 1.07 | loss | 7cc27865 |
| fresh-rot-d11 | frame_sample | 1024 | packed | memory | xtim | 62 MiB / 62 MiB | 58 MiB / 58 MiB | 1.07 | loss | 7cc27865 |
| fresh-rot-d11 | frame_sample | 64 | packed | memory | xtim | 62 MiB / 62 MiB | 58 MiB / 58 MiB | 1.07 | loss | 7cc27865 |
| fresh-rot-d11 | frame_setup |  |  | memory | xtim | 62 MiB / 62 MiB | 58 MiB / 58 MiB | 1.07 | loss | 7cc27865 |
| rot-d11-biased | frame_first | 1 | packed | memory | xtim | 62 MiB / 62 MiB | 58 MiB / 58 MiB | 1.07 | loss | 7cc27865 |
| rot-d11-biased | frame_first | 1024 | packed | memory | xtim | 62 MiB / 62 MiB | 58 MiB / 58 MiB | 1.07 | loss | 7cc27865 |
| rot-d11-biased | frame_sample | 1 | packed | memory | xtim | 62 MiB / 62 MiB | 58 MiB / 58 MiB | 1.07 | loss | 7cc27865 |
| rot-d11-biased | frame_sample | 1024 | packed | memory | xtim | 62 MiB / 62 MiB | 58 MiB / 58 MiB | 1.07 | loss | 7cc27865 |
| rot-d11-biased | frame_sample | 64 | packed | memory | xtim | 62 MiB / 62 MiB | 58 MiB / 58 MiB | 1.07 | loss | 7cc27865 |
| rot-d11-biased | frame_setup |  |  | memory | xtim | 62 MiB / 62 MiB | 58 MiB / 58 MiB | 1.07 | loss | 7cc27865 |
| rot-d5-r1000 | dem_sample | 65536 | packed | memory | xtim | 401 MiB / 400 MiB | 376 MiB / 376 MiB | 1.07 | loss | 7cc27865 |
| rot-d11-biased | frame_first | 65536 | packed | memory | xtim | 69 MiB / 69 MiB | 65 MiB / 65 MiB | 1.06 | loss | 7cc27865 |
| rot-d5-r1000 | decode | 1024 |  | memory | pymatching | 374 MiB / 374 MiB | 354 MiB / 352 MiB | 1.06 | loss | 7cc27865 |
| fresh-rot-d11 | frame_first | 65536 | packed | memory | xtim | 69 MiB / 69 MiB | 65 MiB / 66 MiB | 1.06 | loss | 7cc27865 |
| rot-d3-r5000 | dem_sample | 1024 | default | memory | stim | 310 MiB / 310 MiB | 295 MiB / 295 MiB | 1.05 | loss | 7cc27865 |
| rot-d5-r1000 | dem_first | 1024 | packed | memory | stim | 230 MiB / 230 MiB | 222 MiB / 222 MiB | 1.04 | loss | 7cc27865 |
| rot-d5-r1000 | dem_first | 1 | packed | memory | stim | 230 MiB / 230 MiB | 222 MiB / 222 MiB | 1.04 | loss | 7cc27865 |
| rot-d5-r1000 | dem_setup |  |  | memory | stim | 229 MiB / 229 MiB | 221 MiB / 221 MiB | 1.04 | loss | 7cc27865 |
| rot-d11-biased | frame_sample | 1048576 | packed | memory | xtim | 227 MiB / 227 MiB | 219 MiB / 220 MiB | 1.03 | loss | 7cc27865 |
| rot-d21 | dem_first | 65536 | packed | memory | xtim | 187 MiB / 187 MiB | 181 MiB / 182 MiB | 1.03 | loss | 7cc27865 |
| rot-d5-r1000 | dem_first | 65536 | packed | memory | xtim | 387 MiB / 387 MiB | 376 MiB / 376 MiB | 1.03 | tie | 7cc27865 |
| fresh-rot-d11 | frame_sample | 1048576 | packed | memory | xtim | 226 MiB / 227 MiB | 221 MiB / 220 MiB | 1.03 | tie | 7cc27865 |
| rot-d5-r1000 | decode | 1 |  | memory | pymatching | 375 MiB / 374 MiB | 375 MiB / 356 MiB | 1.02 | tie | 7cc27865 |
| rep-d81 | dem_sample | 1048576 | packed | memory | xtim | 904 MiB / 904 MiB | 888 MiB / 887 MiB | 1.02 | tie | 7cc27865 |
| rot-d21 | dem_first | 1 | packed | memory | stim | 119 MiB / 119 MiB | 117 MiB / 117 MiB | 1.01 | tie | 7cc27865 |
| rot-d21 | dem_first | 1024 | packed | memory | stim | 119 MiB / 119 MiB | 118 MiB / 117 MiB | 1.01 | tie | 7cc27865 |
| rot-d21 | dem_setup |  |  | memory | stim | 119 MiB / 118 MiB | 117 MiB / 117 MiB | 1.01 | tie | 7cc27865 |
| rot-d5-r1000 | decode | 64 |  | memory | pymatching | 358 MiB / 357 MiB | 354 MiB / 356 MiB | 1.01 | tie | 7cc27865 |
| rot-d21 | measure_sample | 65536 | packed | memory | stim | 222 MiB / 222 MiB | 220 MiB / 220 MiB | 1.01 | tie | 7cc27865 |
| rot-d21 | dem_sample | 1048576 | packed | memory | xtim | 1,271 MiB / 1,271 MiB | 1,264 MiB / 1,265 MiB | 1.01 | tie | 7cc27865 |
| rep-d81 | build |  |  | memory | xtim | 46 MiB / 48 MiB | 47 MiB / 47 MiB | 1.00 | tie | 7cc27865 |
| rot-d5-r1000 | decode | 65536 |  | memory | pymatching | 5,173 MiB / 5,173 MiB | 5,176 MiB / 5,176 MiB | 1.00 | tie | 7cc27865 |
| rot-d11 | decode | 1048576 |  | memory | pymatching | 4,656 MiB / 4,656 MiB | 4,670 MiB / 4,672 MiB | 1.00 | tie | 7cc27865 |
| rot-d11-biased | decode | 1048576 |  | memory | pymatching | 3,407 MiB / 3,408 MiB | 3,418 MiB / 3,419 MiB | 1.00 | tie | 7cc27865 |
| rot-d3-r5000 | build |  |  | memory | stim | 98 MiB / 98 MiB | 99 MiB / 99 MiB | 0.99 | tie | 7cc27865 |
| rot-d11-p0.01 | frame_sample | 1048576 | packed | memory | xtim | 226 MiB / 226 MiB | 228 MiB / 227 MiB | 0.99 | tie | 7cc27865 |
| rot-d21 | decode | 65536 |  | memory | pymatching | 2,295 MiB / 2,295 MiB | 2,311 MiB / 2,311 MiB | 0.99 | tie | 7cc27865 |
| rot-d11 | frame_sample | 1048576 | packed | memory | xtim | 226 MiB / 226 MiB | 227 MiB / 228 MiB | 0.99 | tie | 7cc27865 |
| rot-d3-r5000 | dem_setup |  |  | memory | stim | 312 MiB / 313 MiB | 316 MiB / 317 MiB | 0.99 | tie | 7cc27865 |
| rot-d3-r5000 | dem_first | 1024 | packed | memory | stim | 311 MiB / 314 MiB | 318 MiB / 315 MiB | 0.99 | tie | 7cc27865 |
| rot-d3-r5000 | decode | 1 |  | memory | pymatching | 479 MiB / 480 MiB | 487 MiB / 485 MiB | 0.99 | tie | 7cc27865 |
| rot-d3-r5000 | dem_first | 1 | packed | memory | stim | 312 MiB / 311 MiB | 317 MiB / 317 MiB | 0.98 | tie | 7cc27865 |
| rot-d5 | decode | 1048576 |  | memory | pymatching | 446 MiB / 446 MiB | 456 MiB / 455 MiB | 0.98 | tie | 7cc27865 |
| rot-d11 | frame_first | 65536 | packed | memory | xtim | 69 MiB / 69 MiB | 72 MiB / 71 MiB | 0.96 | tie | 7cc27865 |
| rot-d3-r5000 | decode | 1024 |  | memory | pymatching | 478 MiB / 481 MiB | 487 MiB / 525 MiB | 0.95 | tie | 7cc27865 |

## W15: rows without a time for one tool (18)

| circuit | step | batch | output | mode | against | sdim | other | factor | verdict | sdim commit |
|---|---|---:|---|---|---|---:|---:|---:|---|---|
| rep-d81 | dem_sample | 1048576 | default | warm | xtim | - / - | 652.5 ns / 653.2 ns | - | failed (too large: 6.9 GB, over 2.0 GB, packed output runs here) | 7cc27865 |
| rep-d81 | frame_sample | 1048576 | default | warm | xtim | - / - | 941.8 ns / 884.3 ns | - | failed (too large: 6.9 GB, over 2.0 GB, packed output runs here) | 7cc27865 |
| rot-d21 | dem_sample | 1048576 | default | warm | xtim | - / - | 1,728.5 ns / 1,720.2 ns | - | failed (too large: 9.7 GB, over 2.0 GB, packed output runs here) | 7cc27865 |
| rot-d21 | frame_sample | 1048576 | default | warm | xtim | - / - | 2,812.7 ns / 2,741.6 ns | - | failed (too large: 9.7 GB, over 2.0 GB, packed output runs here) | 7cc27865 |
| rot-d3-r5000 | dem_sample | 65536 | default | warm | stim | - / - | 155,710.1 ns / 174,499.1 ns | - | failed (too large: 2.6 GB, over 2.0 GB, packed output runs here) | 7cc27865 |
| rot-d3-r5000 | dem_sample | 65536 | default | warm | xtim | - / - | 6,770.1 ns / 6,753.7 ns | - | failed (too large: 2.6 GB, over 2.0 GB, packed output runs here) | 7cc27865 |
| rot-d3-r5000 | frame_sample | 65536 | default | warm | stim | - / - | 167,391.1 ns / 161,200.9 ns | - | failed (too large: 2.6 GB, over 2.0 GB, packed output runs here) | 7cc27865 |
| rot-d3-r5000 | frame_sample | 65536 | default | warm | xtim | - / - | 18,219.1 ns / 19,656.2 ns | - | failed (too large: 2.6 GB, over 2.0 GB, packed output runs here) | 7cc27865 |
| rot-d3-r5000 | measure_sample | 65536 | default | warm | stim | - / - | 154,843.7 ns / 154,776.2 ns | - | failed (too large: 2.6 GB, over 2.0 GB, packed output runs here) | 7cc27865 |
| rep-d81 | dem_sample | 1048576 | default | first | xtim | - / - | 701.1 ns / 700.7 ns | - | failed (too large: 6.9 GB, over 2.0 GB, packed output runs here) | 7cc27865 |
| rep-d81 | frame_sample | 1048576 | default | first | xtim | - / - | 982.5 ns / 979.9 ns | - | failed (too large: 6.9 GB, over 2.0 GB, packed output runs here) | 7cc27865 |
| rot-d21 | dem_sample | 1048576 | default | first | xtim | - / - | 1,961.3 ns / 1,945.7 ns | - | failed (too large: 9.7 GB, over 2.0 GB, packed output runs here) | 7cc27865 |
| rot-d21 | frame_sample | 1048576 | default | first | xtim | - / - | 3,292.9 ns / 3,259.4 ns | - | failed (too large: 9.7 GB, over 2.0 GB, packed output runs here) | 7cc27865 |
| rot-d3-r5000 | dem_sample | 65536 | default | first | stim | - / - | 185,962.4 ns / 165,489.3 ns | - | failed (too large: 2.6 GB, over 2.0 GB, packed output runs here) | 7cc27865 |
| rot-d3-r5000 | dem_sample | 65536 | default | first | xtim | - / - | 8,254.7 ns / 7,253.5 ns | - | failed (too large: 2.6 GB, over 2.0 GB, packed output runs here) | 7cc27865 |
| rot-d3-r5000 | frame_sample | 65536 | default | first | stim | - / - | 183,604.2 ns / 190,044.5 ns | - | failed (too large: 2.6 GB, over 2.0 GB, packed output runs here) | 7cc27865 |
| rot-d3-r5000 | frame_sample | 65536 | default | first | xtim | - / - | 20,246.8 ns / 20,178.4 ns | - | failed (too large: 2.6 GB, over 2.0 GB, packed output runs here) | 7cc27865 |
| rot-d3-r5000 | measure_sample | 65536 | default | first | stim | - / - | 178,647.2 ns / 180,866.4 ns | - | failed (too large: 2.6 GB, over 2.0 GB, packed output runs here) | 7cc27865 |

## No group: no group (60)

| circuit | step | batch | output | mode | against | sdim | other | factor | verdict | sdim commit |
|---|---|---:|---|---|---|---:|---:|---:|---|---|
| rep-d9 | dem_first | 1 | packed | first | xtim | 6,990,964.1 ns / 7,077,481.8 ns | 306,561.1 ns / 306,311.1 ns | 22.96 | loss | 7cc27865 |
| rep-d9 | dem_first | 1024 | packed | first | xtim | 6,843.1 ns / 6,880.1 ns | 309.0 ns / 304.6 ns | 22.37 | loss | 7cc27865 |
| rot-d3 | dem_first | 1 | packed | first | xtim | 7,104,784.0 ns / 7,109,263.0 ns | 369,651.9 ns / 351,318.2 ns | 19.73 | loss | 7cc27865 |
| rot-d3 | dem_first | 1024 | packed | first | xtim | 6,972.1 ns / 6,950.5 ns | 356.3 ns / 356.5 ns | 19.53 | loss | 7cc27865 |
| rot-d3 | frame_first | 1 | packed | first | stim | 8,876,267.1 ns / 8,674,772.9 ns | 867,001.9 ns / 856,540.9 ns | 10.18 | loss | 7cc27865 |
| rep-d9 | frame_first | 1 | packed | first | stim | 8,628,842.0 ns / 8,584,349.0 ns | 850,078.9 ns / 849,277.9 ns | 10.13 | loss | 7cc27865 |
| rot-d5 | frame_first | 1 | packed | first | stim | 8,625,630.1 ns / 8,660,468.0 ns | 856,100.1 ns / 864,696.0 ns | 10.05 | loss | 7cc27865 |
| fresh-rot-d5 | frame_first | 1 | packed | first | stim | 9,089,204.0 ns / 8,970,980.1 ns | 947,326.2 ns / 865,498.1 ns | 9.98 | loss | 7cc27865 |
| rot-d3 | frame_first | 1024 | packed | first | stim | 8,709.6 ns / 8,720.5 ns | 934.0 ns / 936.9 ns | 9.32 | loss | 7cc27865 |
| rot-d5 | dem_first | 1 | packed | first | xtim | 7,032,374.9 ns / 7,031,211.9 ns | 792,827.9 ns / 785,524.0 ns | 8.91 | loss | 7cc27865 |
| rot-d5 | dem_first | 1024 | packed | first | xtim | 6,909.6 ns / 6,885.8 ns | 781.9 ns / 782.5 ns | 8.82 | loss | 7cc27865 |
| rot-d11 | frame_first | 1 | packed | first | stim | 9,236,278.0 ns / 8,722,804.0 ns | 1,043,871.0 ns / 1,007,661.9 ns | 8.75 | loss | 7cc27865 |
| rot-d11-p0.01 | frame_first | 1 | packed | first | stim | 9,470,840.2 ns / 9,022,219.1 ns | 1,098,305.9 ns / 1,024,955.0 ns | 8.71 | loss | 7cc27865 |
| fresh-rot-d11 | frame_first | 1 | packed | first | stim | 9,127,127.0 ns / 8,994,908.1 ns | 1,122,834.2 ns / 1,051,697.2 ns | 8.34 | loss | 7cc27865 |
| rot-d3 | dem_first | 65536 | packed | first | xtim | 117.4 ns / 117.4 ns | 14.2 ns / 14.0 ns | 8.33 | loss | 7cc27865 |
| rep-d9 | dem_first | 1 | packed | first | stim | 6,990,964.1 ns / 7,077,481.8 ns | 841,230.9 ns / 850,630.0 ns | 8.32 | loss | 7cc27865 |
| rot-d3 | dem_first | 1 | packed | first | stim | 7,104,784.0 ns / 7,109,263.0 ns | 872,430.9 ns / 841,972.9 ns | 8.29 | loss | 7cc27865 |
| rep-d9 | frame_first | 1024 | packed | first | stim | 8,683.7 ns / 8,585.0 ns | 1,073.3 ns / 1,079.8 ns | 8.02 | loss | 7cc27865 |
| rot-d3 | dem_first | 1024 | packed | first | stim | 6,972.1 ns / 6,950.5 ns | 927.3 ns / 923.2 ns | 7.52 | loss | 7cc27865 |
| rot-d5 | frame_first | 1024 | packed | first | stim | 8,688.5 ns / 8,664.9 ns | 1,255.7 ns / 1,233.8 ns | 6.97 | loss | 7cc27865 |
| rot-d5 | dem_first | 1 | packed | first | stim | 7,032,374.9 ns / 7,031,211.9 ns | 1,025,496.1 ns / 1,020,286.0 ns | 6.87 | loss | 7cc27865 |
| fresh-rot-d5 | frame_first | 1024 | packed | first | stim | 9,162.8 ns / 8,837.9 ns | 1,321.8 ns / 1,308.7 ns | 6.84 | loss | 7cc27865 |
| rep-d9 | dem_first | 1024 | packed | first | stim | 6,843.1 ns / 6,880.1 ns | 1,057.2 ns / 1,049.4 ns | 6.51 | loss | 7cc27865 |
| rep-d9 | dem_first | 65536 | packed | first | xtim | 122.4 ns / 123.3 ns | 20.6 ns / 21.0 ns | 5.90 | loss | 7cc27865 |
| rep-d81 | frame_first | 1 | packed | first | stim | 9,048,876.1 ns / 9,040,234.1 ns | 1,753,208.9 ns / 1,791,042.0 ns | 5.10 | loss | 7cc27865 |
| rot-d5 | dem_first | 1024 | packed | first | stim | 6,909.6 ns / 6,885.8 ns | 1,380.3 ns / 1,380.3 ns | 5.00 | loss | 7cc27865 |
| rot-d21 | frame_first | 1 | packed | first | stim | 10,223,880.2 ns / 9,734,973.8 ns | 2,803,321.9 ns / 2,723,680.1 ns | 3.61 | loss | 7cc27865 |
| rot-d11-biased | frame_first | 1 | packed | first | stim | 10,753,842.1 ns / 10,738,248.9 ns | 3,398,309.0 ns / 3,411,425.0 ns | 3.16 | loss | 7cc27865 |
| rot-d5 | dem_first | 65536 | packed | first | xtim | 130.2 ns / 131.4 ns | 43.1 ns / 43.4 ns | 3.02 | loss | 7cc27865 |
| rot-d3 | frame_first | 1 | packed | warm | stim | 27,751.4 ns / 27,501.6 ns | 11,645.5 ns / 11,583.8 ns | 2.38 | loss | 7cc27865 |
| rep-d9 | frame_first | 1 | packed | warm | stim | 35,120.4 ns / 32,284.8 ns | 16,733.9 ns / 16,691.8 ns | 2.02 | loss | 7cc27865 |
| rot-d5-r1000 | frame_first | 1 | packed | first | stim | 12,557,077.9 ns / 12,107,567.2 ns | 6,892,231.1 ns / 5,967,692.0 ns | 1.93 | loss | 7cc27865 |
| rot-d11-biased | dem_first | 1 | packed | first | stim | 7,666,326.1 ns / 7,601,521.0 ns | 3,949,282.0 ns / 4,053,242.0 ns | 1.91 | loss | 7cc27865 |
| rot-d11 | frame_first | 1024 | packed | first | stim | 10,081.0 ns / 9,586.0 ns | 5,369.6 ns / 5,247.9 ns | 1.85 | loss | 7cc27865 |
| fresh-rot-d11 | frame_first | 1024 | packed | first | stim | 10,317.3 ns / 9,767.4 ns | 5,652.7 ns / 5,451.9 ns | 1.81 | loss | 7cc27865 |
| rep-d81 | dem_first | 1024 | packed | first | xtim | 8,866.3 ns / 8,862.1 ns | 4,971.1 ns / 4,978.6 ns | 1.78 | loss | 7cc27865 |
| rot-d11-biased | dem_first | 1 | packed | first | xtim | 7,666,326.1 ns / 7,601,521.0 ns | 4,381,946.1 ns / 4,335,806.9 ns | 1.75 | loss | 7cc27865 |
| rep-d81 | dem_first | 1 | packed | first | stim | 8,163,474.0 ns / 8,160,929.9 ns | 4,674,280.1 ns / 4,690,981.0 ns | 1.74 | loss | 7cc27865 |
| rot-d11-biased | dem_first | 1024 | packed | first | xtim | 7,744.0 ns / 7,709.0 ns | 4,444.8 ns / 4,430.0 ns | 1.74 | loss | 7cc27865 |
| rep-d81 | dem_first | 1 | packed | first | xtim | 8,163,474.0 ns / 8,160,929.9 ns | 4,818,837.9 ns / 4,797,978.1 ns | 1.70 | loss | 7cc27865 |
| rot-d5 | frame_first | 1 | packed | warm | stim | 36,078.0 ns / 36,993.7 ns | 21,586.1 ns / 22,907.7 ns | 1.64 | loss | 7cc27865 |
| rot-d11-biased | frame_first | 1024 | packed | first | stim | 11,829.6 ns / 11,718.8 ns | 7,585.9 ns / 7,516.2 ns | 1.56 | loss | 7cc27865 |
| fresh-rot-d5 | frame_first | 1 | packed | warm | stim | 37,137.3 ns / 37,905.0 ns | 25,338.9 ns / 24,964.7 ns | 1.49 | loss | 7cc27865 |
| rot-d11-p0.01 | dem_first | 1 | packed | first | stim | 8,224,190.9 ns / 7,661,042.0 ns | 6,483,156.0 ns / 5,670,957.0 ns | 1.31 | loss | 7cc27865 |
| rot-d11-p0.01 | frame_first | 1024 | packed | first | stim | 12,011.3 ns / 11,585.5 ns | 9,132.9 ns / 8,908.8 ns | 1.31 | loss | 7cc27865 |
| rot-d3-r5000 | frame_first | 1 | packed | first | stim | 16,058,350.0 ns / 17,278,832.8 ns | 13,054,187.9 ns / 12,636,825.9 ns | 1.30 | loss | 7cc27865 |
| rep-d9 | dem_first | 1 | packed | warm | stim | 36,835.7 ns / 33,443.1 ns | 26,303.8 ns / 28,313.1 ns | 1.29 | loss | 7cc27865 |
| rot-d11 | dem_first | 1 | packed | first | stim | 7,782,791.0 ns / 7,515,676.1 ns | 6,326,484.0 ns / 6,145,685.0 ns | 1.23 | loss | 7cc27865 |
| rot-d3 | dem_first | 1 | packed | warm | stim | 35,131.6 ns / 30,830.1 ns | 26,268.2 ns / 27,790.1 ns | 1.22 | loss | 7cc27865 |
| rot-d3 | frame_first | 1024 | packed | first | xtim | 8,709.6 ns / 8,720.5 ns | 6,933.4 ns / 7,521.7 ns | 1.21 | loss | 7cc27865 |
| rep-d9 | frame_first | 1024 | packed | first | xtim | 8,683.7 ns / 8,585.0 ns | 7,782.8 ns / 6,798.1 ns | 1.19 | loss | 7cc27865 |
| rot-d3 | frame_first | 1 | packed | first | xtim | 8,876,267.1 ns / 8,674,772.9 ns | 8,127,423.9 ns / 7,547,790.9 ns | 1.12 | loss | 7cc27865 |
| rot-d3 | frame_first | 1024 | packed | warm | stim | 104.2 ns / 103.5 ns | 93.2 ns / 92.4 ns | 1.12 | loss | 7cc27865 |
| rot-d11-p0.01 | frame_first | 1 | packed | warm | stim | 159,794.0 ns / 159,533.3 ns | 150,477.1 ns / 138,237.9 ns | 1.11 | loss | 7cc27865 |
| rot-d3 | frame_first | 65536 | packed | first | xtim | 144.5 ns / 139.5 ns | 147.1 ns / 139.1 ns | 0.99 | tie | 7cc27865 |
| rot-d11-biased | dem_first | 1024 | packed | first | stim | 7,744.0 ns / 7,709.0 ns | 7,904.7 ns / 7,897.0 ns | 0.98 | tie | 7cc27865 |
| fresh-rot-d5 | frame_first | 1024 | packed | first | xtim | 9,162.8 ns / 8,837.9 ns | 9,247.9 ns / 9,400.5 ns | 0.97 | tie | 7cc27865 |
| rep-d9 | frame_first | 65536 | packed | first | xtim | 152.2 ns / 150.4 ns | 163.6 ns / 151.1 ns | 0.96 | tie | 7cc27865 |
| fresh-rot-d5 | frame_first | 1 | packed | first | xtim | 9,089,204.0 ns / 8,970,980.1 ns | 8,923,555.0 ns / 10,498,935.1 ns | 0.94 | tie | 7cc27865 |
| rep-d9 | frame_first | 1 | packed | first | xtim | 8,628,842.0 ns / 8,584,349.0 ns | 14,165,272.9 ns / 7,583,992.1 ns | 0.87 | tie | 7cc27865 |
