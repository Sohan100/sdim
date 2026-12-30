# Every test sdim does not win

664 of 1665 rows are not won. Factors are sdim over the other, so above 1 sdim is slower or larger.

| group | what it is | loss | tie | no time |
|---|---|---:|---:|---:|
| W1 | first detector samples of a new circuit | 45 | 6 | 0 |
| W2 | measurement samples | 51 | 2 | 0 |
| W3 | DEM sampler set-up and first shot | 5 | 1 | 0 |
| W4 | building a circuit | 5 | 1 | 0 |
| W5 | detector samples from a DEM sampler, and from a frame sampler that exists | 10 | 4 | 0 |
| W6 | decoder set-up, decoding, and the small decoding script | 6 | 0 | 0 |
| W7 | reading text with REPEAT, and the error model from it | 4 | 0 | 0 |
| W8 | one noiseless shot on the tableau | 8 | 2 | 0 |
| W12 | peak memory that the call adds | 80 | 0 | 0 |
| W13 | peak memory that is only loaded | 380 | 28 | 0 |
| W15 | rows without a time for one tool | 0 | 0 | 9 |
| none | no group | 17 | 0 | 0 |

## W1: first detector samples of a new circuit (51)

| circuit | step | batch | output | mode | against | sdim | other | factor | verdict | sdim commit |
|---|---|---:|---|---|---|---:|---:|---:|---|---|
| rot-d3 | frame_sample | 1024 | default | first | xtim | 1,093.8 ns / 1,054.1 ns | 293.5 ns / 274.4 ns | 3.78 | loss | 3def83e3 |
| rot-d3 | frame_sample | 1024 | packed | first | xtim | 1,057.0 ns / 1,023.4 ns | 293.5 ns / 274.4 ns | 3.67 | loss | 3def83e3 |
| fresh-rot-d5 | frame_sample | 1024 | default | first | xtim | 1,201.3 ns / 1,265.0 ns | 388.6 ns / 385.2 ns | 3.19 | loss | 3def83e3 |
| fresh-rot-d5 | frame_sample | 1024 | packed | first | xtim | 1,197.6 ns / 1,179.3 ns | 388.6 ns / 385.2 ns | 3.07 | loss | 3def83e3 |
| rep-d9 | frame_sample | 1024 | default | first | xtim | 1,090.8 ns / 1,067.8 ns | 368.0 ns / 361.9 ns | 2.96 | loss | 3def83e3 |
| rot-d5 | frame_sample | 1024 | default | first | xtim | 1,191.5 ns / 1,194.7 ns | 419.9 ns / 416.9 ns | 2.85 | loss | 3def83e3 |
| rep-d9 | frame_sample | 1024 | packed | first | xtim | 1,034.7 ns / 1,012.2 ns | 368.0 ns / 361.9 ns | 2.80 | loss | 3def83e3 |
| rot-d5 | frame_sample | 1024 | packed | first | xtim | 1,148.4 ns / 1,121.4 ns | 419.9 ns / 416.9 ns | 2.71 | loss | 3def83e3 |
| rot-d11 | frame_sample | 1024 | default | first | xtim | 2,954.6 ns / 2,942.4 ns | 1,416.7 ns / 1,364.1 ns | 2.12 | loss | 3def83e3 |
| fresh-rot-d11 | frame_sample | 1024 | default | first | xtim | 3,021.1 ns / 2,938.2 ns | 1,514.9 ns / 1,533.9 ns | 1.95 | loss | 3def83e3 |
| rot-d3 | frame_sample | 1024 | default | first | stim | 1,093.8 ns / 1,054.1 ns | 578.1 ns / 575.4 ns | 1.86 | loss | 3def83e3 |
| rep-d81 | frame_sample | 1024 | default | first | xtim | 5,930.7 ns / 5,924.8 ns | 3,235.7 ns / 3,238.3 ns | 1.83 | loss | 3def83e3 |
| rot-d11-biased | frame_sample | 1024 | default | first | xtim | 3,599.9 ns / 3,601.9 ns | 2,000.0 ns / 1,991.0 ns | 1.80 | loss | 3def83e3 |
| rot-d5-r1000 | frame_sample | 1 | default | first | stim | 4,543,042.0 ns / 4,532,221.9 ns | 2,575,082.0 ns / 2,563,461.0 ns | 1.77 | loss | 3def83e3 |
| rot-d3 | frame_sample | 1024 | packed | first | stim | 1,057.0 ns / 1,023.4 ns | 602.8 ns / 575.4 ns | 1.77 | loss | 3def83e3 |
| rot-d5-r1000 | frame_sample | 1 | packed | first | stim | 4,485,080.0 ns / 4,565,706.9 ns | 2,575,082.0 ns / 2,563,461.0 ns | 1.76 | loss | 3def83e3 |
| rot-d3-r5000 | frame_sample | 1 | default | first | stim | 9,703,890.0 ns / 9,534,018.9 ns | 5,589,387.0 ns / 5,501,032.0 ns | 1.73 | loss | 3def83e3 |
| rot-d3-r5000 | frame_sample | 1 | packed | first | stim | 9,765,458.1 ns / 9,408,027.1 ns | 5,589,387.0 ns / 5,501,032.0 ns | 1.73 | loss | 3def83e3 |
| rot-d11 | frame_sample | 1024 | packed | first | xtim | 2,384.5 ns / 2,320.3 ns | 1,416.7 ns / 1,364.1 ns | 1.69 | loss | 3def83e3 |
| rot-d21 | frame_sample | 1 | packed | first | stim | 1,906,401.9 ns / 1,842,338.0 ns | 1,124,932.0 ns / 1,120,643.9 ns | 1.67 | loss | 3def83e3 |
| fresh-rot-d11 | frame_sample | 1024 | packed | first | xtim | 2,480.2 ns / 2,394.0 ns | 1,514.9 ns / 1,533.9 ns | 1.60 | loss | 3def83e3 |
| rot-d11-biased | frame_sample | 1024 | packed | first | xtim | 3,040.0 ns / 3,053.9 ns | 2,000.0 ns / 1,991.0 ns | 1.53 | loss | 3def83e3 |
| rep-d9 | frame_sample | 1024 | default | first | stim | 1,090.8 ns / 1,067.8 ns | 725.6 ns / 722.4 ns | 1.49 | loss | 3def83e3 |
| rot-d21 | frame_sample | 1 | default | first | stim | 1,850,122.9 ns / 1,447,435.0 ns | 1,124,932.0 ns / 1,120,643.9 ns | 1.47 | loss | 3def83e3 |
| rep-d9 | frame_sample | 1024 | packed | first | stim | 1,034.7 ns / 1,012.2 ns | 725.6 ns / 722.4 ns | 1.41 | loss | 3def83e3 |
| rot-d3 | frame_sample | 1 | default | first | xtim | 237,509.0 ns / 238,871.1 ns | 168,385.9 ns / 169,888.0 ns | 1.41 | loss | 3def83e3 |
| rep-d81 | frame_sample | 1024 | packed | first | xtim | 4,404.0 ns / 4,481.0 ns | 3,235.7 ns / 3,238.3 ns | 1.37 | loss | 3def83e3 |
| rot-d3 | frame_sample | 1 | packed | first | xtim | 228,590.9 ns / 230,173.9 ns | 168,385.9 ns / 169,888.0 ns | 1.36 | loss | 3def83e3 |
| rot-d5 | frame_sample | 1024 | default | first | stim | 1,191.5 ns / 1,194.7 ns | 893.7 ns / 893.9 ns | 1.33 | loss | 3def83e3 |
| rot-d5 | frame_sample | 1024 | packed | first | stim | 1,148.4 ns / 1,121.4 ns | 893.7 ns / 893.9 ns | 1.27 | loss | 3def83e3 |
| fresh-rot-d5 | frame_sample | 1024 | default | first | stim | 1,201.3 ns / 1,265.0 ns | 986.4 ns / 966.9 ns | 1.26 | loss | 3def83e3 |
| rep-d9 | frame_sample | 1 | default | first | xtim | 228,210.0 ns / 232,668.9 ns | 188,204.0 ns / 177,633.0 ns | 1.26 | loss | 3def83e3 |
| rot-d5-r1000 | frame_sample | 1024 | default | first | xtim | 28,079.2 ns / 27,455.7 ns | 22,191.7 ns / 22,134.5 ns | 1.25 | loss | 3def83e3 |
| rep-d9 | frame_sample | 1 | packed | first | xtim | 229,673.9 ns / 226,818.0 ns | 188,204.0 ns / 177,633.0 ns | 1.25 | loss | 3def83e3 |
| fresh-rot-d5 | frame_sample | 1024 | packed | first | stim | 1,197.6 ns / 1,179.3 ns | 986.4 ns / 966.9 ns | 1.22 | loss | 3def83e3 |
| rot-d3-r5000 | frame_sample | 1024 | default | first | xtim | 48,796.4 ns / 46,905.1 ns | 40,034.9 ns / 38,648.1 ns | 1.22 | loss | 3def83e3 |
| rot-d3 | frame_sample | 65536 | default | first | xtim | 34.3 ns / 33.5 ns | 28.8 ns / 29.2 ns | 1.17 | loss | 3def83e3 |
| rot-d11-p0.01 | frame_sample | 64 | default | first | stim | 18,698.1 ns / 18,205.5 ns | 15,916.5 ns / 15,798.0 ns | 1.16 | loss | 3def83e3 |
| rot-d5 | frame_sample | 1 | default | first | xtim | 245,153.0 ns / 242,348.1 ns | 214,714.0 ns / 210,927.0 ns | 1.15 | loss | 3def83e3 |
| rot-d5 | frame_sample | 1 | packed | first | xtim | 243,681.0 ns / 241,406.0 ns | 214,714.0 ns / 210,927.0 ns | 1.14 | loss | 3def83e3 |
| rep-d81 | frame_sample | 65536 | default | first | xtim | 1,140.8 ns / 1,138.0 ns | 996.8 ns / 1,010.2 ns | 1.14 | loss | 3def83e3 |
| rot-d21 | frame_sample | 1024 | default | first | xtim | 11,829.8 ns / 11,161.0 ns | 10,314.4 ns / 10,274.4 ns | 1.12 | loss | 3def83e3 |
| rot-d5-r1000 | frame_sample | 1024 | packed | first | xtim | 24,685.7 ns / 24,295.0 ns | 22,191.7 ns / 22,134.5 ns | 1.10 | loss | 3def83e3 |
| rot-d11-p0.01 | frame_sample | 64 | packed | first | stim | 17,828.0 ns / 18,089.8 ns | 17,397.0 ns / 15,798.0 ns | 1.08 | tie | 3def83e3 |
| rot-d3-r5000 | frame_sample | 1024 | packed | first | xtim | 42,396.0 ns / 42,317.9 ns | 40,034.9 ns / 38,648.1 ns | 1.08 | loss | 3def83e3 |
| fresh-rot-d5 | frame_sample | 65536 | default | first | xtim | 71.3 ns / 76.2 ns | 68.7 ns / 68.3 ns | 1.08 | loss | 3def83e3 |
| rep-d81 | frame_sample | 1 | packed | first | stim | 825,544.0 ns / 826,516.0 ns | 803,832.1 ns / 798,412.0 ns | 1.03 | tie | 3def83e3 |
| rot-d3-r5000 | frame_sample | 64 | default | first | stim | 207,027.0 ns / 205,258.7 ns | 206,362.5 ns / 204,000.2 ns | 1.00 | tie | 3def83e3 |
| rep-d9 | frame_sample | 65536 | default | first | xtim | 39.2 ns / 38.2 ns | 39.4 ns / 38.8 ns | 0.99 | tie | 3def83e3 |
| rot-d5 | frame_sample | 65536 | default | first | xtim | 59.1 ns / 57.5 ns | 59.4 ns / 59.5 ns | 0.98 | tie | 3def83e3 |
| rot-d21 | frame_sample | 1024 | packed | first | xtim | 10,131.2 ns / 9,996.6 ns | 10,314.4 ns / 10,274.4 ns | 0.98 | tie | 3def83e3 |

## W2: measurement samples (53)

| circuit | step | batch | output | mode | against | sdim | other | factor | verdict | sdim commit |
|---|---|---:|---|---|---|---:|---:|---:|---|---|
| fresh-rot-d11 | measure_sample | 1 | default | first | stim | 3,732,377.0 ns / 3,686,277.1 ns | 587,385.0 ns / 593,195.0 ns | 6.28 | loss | 3def83e3 |
| fresh-rot-d11 | measure_sample | 1 | packed | first | stim | 3,684,705.0 ns / 3,705,957.1 ns | 587,385.0 ns / 593,195.0 ns | 6.26 | loss | 3def83e3 |
| rot-d21 | measure_sample | 1 | packed | first | stim | 8,042,663.9 ns / 7,160,948.9 ns | 1,308,067.0 ns / 1,253,610.0 ns | 5.93 | loss | 3def83e3 |
| rot-d21 | measure_sample | 1 | default | first | stim | 7,363,661.0 ns / 7,663,248.0 ns | 1,308,067.0 ns / 1,253,610.0 ns | 5.87 | loss | 3def83e3 |
| fresh-rot-d11 | measure_sample | 64 | default | first | stim | 61,719.7 ns / 60,214.4 ns | 13,237.4 ns / 13,221.0 ns | 4.61 | loss | 3def83e3 |
| fresh-rot-d11 | measure_sample | 64 | packed | first | stim | 59,112.3 ns / 58,913.0 ns | 13,544.1 ns / 13,295.2 ns | 4.40 | loss | 3def83e3 |
| rot-d5-r1000 | measure_sample | 1 | default | first | stim | 14,069,302.0 ns / 14,192,856.0 ns | 3,230,289.0 ns / 3,248,133.0 ns | 4.36 | loss | 3def83e3 |
| rot-d5-r1000 | measure_sample | 1 | packed | first | stim | 13,642,330.1 ns / 14,209,068.0 ns | 3,230,289.0 ns / 3,248,133.0 ns | 4.30 | loss | 3def83e3 |
| rot-d3-r5000 | measure_sample | 1 | default | first | stim | 28,708,640.0 ns / 26,943,400.0 ns | 7,528,989.0 ns / 6,808,246.0 ns | 3.89 | loss | 3def83e3 |
| rot-d3-r5000 | measure_sample | 1 | packed | first | stim | 28,090,728.0 ns / 27,304,254.0 ns | 7,528,989.0 ns / 6,808,246.0 ns | 3.87 | loss | 3def83e3 |
| rep-d81 | measure_sample | 1 | packed | first | stim | 2,876,745.0 ns / 2,884,911.0 ns | 919,996.1 ns / 914,867.0 ns | 3.14 | loss | 3def83e3 |
| rep-d81 | measure_sample | 1 | default | first | stim | 2,821,269.0 ns / 2,877,477.1 ns | 914,446.1 ns / 914,867.0 ns | 3.12 | loss | 3def83e3 |
| rot-d11-p0.01 | measure_sample | 1 | packed | first | stim | 1,775,389.0 ns / 1,731,663.9 ns | 568,087.0 ns / 573,708.0 ns | 3.07 | loss | 3def83e3 |
| rot-d11-p0.01 | measure_sample | 1 | default | first | stim | 1,747,675.0 ns / 1,701,606.0 ns | 568,087.0 ns / 562,386.0 ns | 3.05 | loss | 3def83e3 |
| rot-d11 | measure_sample | 1 | default | first | stim | 1,730,090.9 ns / 1,731,763.9 ns | 591,642.0 ns / 581,622.9 ns | 2.95 | loss | 3def83e3 |
| rot-d21 | measure_sample | 64 | default | first | stim | 141,186.6 ns / 142,736.2 ns | 48,848.9 ns / 47,547.9 ns | 2.95 | loss | 3def83e3 |
| rot-d11 | measure_sample | 1 | packed | first | stim | 1,707,818.0 ns / 1,718,459.0 ns | 591,642.0 ns / 610,719.0 ns | 2.85 | loss | 3def83e3 |
| rot-d21 | measure_sample | 64 | packed | first | stim | 142,138.8 ns / 130,486.8 ns | 48,897.4 ns / 47,547.9 ns | 2.83 | loss | 3def83e3 |
| rot-d11-p0.01 | measure_sample | 64 | default | first | stim | 40,823.5 ns / 39,853.2 ns | 16,497.0 ns / 16,461.3 ns | 2.45 | loss | 3def83e3 |
| rot-d11 | measure_sample | 64 | default | first | stim | 30,820.5 ns / 30,873.0 ns | 12,949.4 ns / 13,211.9 ns | 2.36 | loss | 3def83e3 |
| rot-d11-p0.01 | measure_sample | 64 | packed | first | stim | 37,634.3 ns / 37,974.4 ns | 16,497.0 ns / 16,769.7 ns | 2.27 | loss | 3def83e3 |
| rot-d5-r1000 | measure_sample | 64 | default | first | stim | 265,983.5 ns / 275,851.6 ns | 121,046.3 ns / 120,511.9 ns | 2.24 | loss | 3def83e3 |
| rot-d3-r5000 | measure_sample | 64 | default | first | stim | 540,435.9 ns / 489,251.0 ns | 246,570.9 ns / 221,291.0 ns | 2.20 | loss | 3def83e3 |
| rot-d11 | measure_sample | 64 | packed | first | stim | 29,688.4 ns / 28,512.1 ns | 13,575.1 ns / 13,211.9 ns | 2.17 | loss | 3def83e3 |
| rot-d5-r1000 | measure_sample | 64 | packed | first | stim | 258,581.2 ns / 259,915.2 ns | 121,046.3 ns / 120,511.9 ns | 2.15 | loss | 3def83e3 |
| rot-d3-r5000 | measure_sample | 64 | packed | first | stim | 518,364.2 ns / 487,129.5 ns | 246,570.9 ns / 226,380.9 ns | 2.13 | loss | 3def83e3 |
| fresh-rot-d5 | measure_sample | 1 | default | first | stim | 936,868.9 ns / 941,789.0 ns | 479,546.0 ns / 462,232.0 ns | 2.00 | loss | 3def83e3 |
| fresh-rot-d5 | measure_sample | 1 | packed | first | stim | 899,196.0 ns / 919,205.0 ns | 479,546.0 ns / 462,232.0 ns | 1.93 | loss | 3def83e3 |
| rep-d81 | measure_sample | 64 | default | first | stim | 60,730.7 ns / 61,407.5 ns | 32,233.0 ns / 32,344.5 ns | 1.89 | loss | 3def83e3 |
| fresh-rot-d5 | measure_sample | 64 | default | first | stim | 14,762.0 ns / 14,300.7 ns | 7,839.4 ns / 7,721.9 ns | 1.87 | loss | 3def83e3 |
| fresh-rot-d5 | measure_sample | 64 | packed | first | stim | 14,448.5 ns / 14,392.8 ns | 8,008.1 ns / 7,855.3 ns | 1.82 | loss | 3def83e3 |
| rep-d81 | measure_sample | 64 | packed | first | stim | 55,478.9 ns / 54,894.8 ns | 32,321.8 ns / 32,344.5 ns | 1.71 | loss | 3def83e3 |
| rot-d5 | measure_sample | 64 | default | first | stim | 11,682.9 ns / 12,118.4 ns | 7,356.4 ns / 7,478.7 ns | 1.60 | loss | 3def83e3 |
| rot-d5 | measure_sample | 1 | default | first | stim | 716,503.9 ns / 739,579.0 ns | 451,922.1 ns / 456,672.0 ns | 1.60 | loss | 3def83e3 |
| rot-d5 | measure_sample | 1 | packed | first | stim | 732,835.0 ns / 719,910.0 ns | 451,922.1 ns / 458,746.0 ns | 1.60 | loss | 3def83e3 |
| rot-d5 | measure_sample | 64 | packed | first | stim | 11,474.8 ns / 11,567.2 ns | 7,496.5 ns / 7,533.3 ns | 1.53 | loss | 3def83e3 |
| rep-d9 | measure_sample | 1 | default | first | stim | 617,262.0 ns / 605,820.0 ns | 452,223.0 ns / 448,145.1 ns | 1.36 | loss | 3def83e3 |
| rep-d9 | measure_sample | 64 | default | first | stim | 10,107.2 ns / 9,608.4 ns | 7,247.6 ns / 7,315.7 ns | 1.35 | loss | 3def83e3 |
| rep-d9 | measure_sample | 1 | packed | first | stim | 614,387.0 ns / 598,806.0 ns | 452,223.0 ns / 448,145.1 ns | 1.35 | loss | 3def83e3 |
| rot-d3 | measure_sample | 64 | packed | first | stim | 9,745.9 ns / 9,609.0 ns | 7,424.8 ns / 7,257.3 ns | 1.32 | loss | 3def83e3 |
| rot-d3 | measure_sample | 1 | default | first | stim | 585,721.0 ns / 604,848.0 ns | 447,443.9 ns / 460,660.0 ns | 1.31 | loss | 3def83e3 |
| rep-d9 | measure_sample | 64 | packed | first | stim | 9,729.9 ns / 9,626.3 ns | 7,432.2 ns / 7,344.5 ns | 1.31 | loss | 3def83e3 |
| rot-d3 | measure_sample | 1024 | default | first | stim | 735.0 ns / 747.2 ns | 574.6 ns / 567.6 ns | 1.30 | loss | 3def83e3 |
| rot-d3 | measure_sample | 64 | default | first | stim | 9,422.3 ns / 9,414.0 ns | 7,351.2 ns / 7,180.3 ns | 1.30 | loss | 3def83e3 |
| rot-d3 | measure_sample | 1 | packed | first | stim | 591,342.0 ns / 582,255.1 ns | 450,930.9 ns / 460,660.0 ns | 1.29 | loss | 3def83e3 |
| fresh-rot-d5 | measure_sample | 1024 | default | first | stim | 1,181.6 ns / 1,205.3 ns | 994.9 ns / 979.7 ns | 1.21 | loss | 3def83e3 |
| rot-d3 | measure_sample | 1024 | packed | first | stim | 678.6 ns / 674.8 ns | 574.6 ns / 567.6 ns | 1.18 | loss | 3def83e3 |
| rep-d9 | measure_sample | 1024 | default | first | stim | 847.8 ns / 848.6 ns | 724.7 ns / 716.0 ns | 1.18 | loss | 3def83e3 |
| rot-d5 | measure_sample | 1024 | default | first | stim | 1,040.4 ns / 1,052.5 ns | 904.2 ns / 940.6 ns | 1.13 | loss | 3def83e3 |
| fresh-rot-d11 | measure_sample | 1024 | default | first | stim | 5,643.4 ns / 6,172.0 ns | 5,506.3 ns / 5,426.5 ns | 1.08 | tie | 3def83e3 |
| fresh-rot-d5 | measure_sample | 1024 | packed | first | stim | 1,038.5 ns / 1,030.7 ns | 994.9 ns / 979.7 ns | 1.05 | loss | 3def83e3 |
| rep-d9 | measure_sample | 1024 | packed | first | stim | 753.1 ns / 753.3 ns | 724.7 ns / 716.0 ns | 1.05 | loss | 3def83e3 |
| rot-d5 | measure_sample | 1024 | packed | first | stim | 882.2 ns / 877.4 ns | 904.2 ns / 940.6 ns | 0.95 | tie | 3def83e3 |

## W3: DEM sampler set-up and first shot (6)

| circuit | step | batch | output | mode | against | sdim | other | factor | verdict | sdim commit |
|---|---|---:|---|---|---|---:|---:|---:|---|---|
| rep-d9 | dem_setup |  |  | first | xtim | 0.827 ms / 0.839 ms | 0.317 ms / 0.317 ms | 2.63 | loss | 3def83e3 |
| rot-d3 | dem_setup |  |  | first | xtim | 0.85 ms / 0.832 ms | 0.378 ms / 0.382 ms | 2.21 | loss | 3def83e3 |
| rep-d9 | dem_setup |  |  | first | stim | 0.827 ms / 0.839 ms | 0.476 ms / 0.474 ms | 1.75 | loss | 3def83e3 |
| rot-d3 | dem_setup |  |  | first | stim | 0.85 ms / 0.832 ms | 0.489 ms / 0.516 ms | 1.67 | loss | 3def83e3 |
| rot-d5 | dem_setup |  |  | first | stim | 0.848 ms / 0.835 ms | 0.815 ms / 0.802 ms | 1.04 | loss | 3def83e3 |
| rot-d5 | dem_setup |  |  | first | xtim | 0.848 ms / 0.835 ms | 0.831 ms / 0.824 ms | 1.02 | tie | 3def83e3 |

## W4: building a circuit (6)

| circuit | step | batch | output | mode | against | sdim | other | factor | verdict | sdim commit |
|---|---|---:|---|---|---|---:|---:|---:|---|---|
| rot-d3 | build |  |  | first | stim | 0.467 ms / 0.468 ms | 0.235 ms / 0.237 ms | 1.98 | loss | 3def83e3 |
| rep-d9 | build |  |  | first | stim | 0.591 ms / 0.579 ms | 0.393 ms / 0.394 ms | 1.49 | loss | 3def83e3 |
| rot-d3 | build |  |  | first | xtim | 0.467 ms / 0.468 ms | 0.368 ms / 0.36 ms | 1.28 | loss | 3def83e3 |
| rot-d5 | build |  |  | first | stim | 0.708 ms / 0.709 ms | 0.607 ms / 0.606 ms | 1.17 | loss | 3def83e3 |
| fresh-rot-d5 | build |  |  | first | stim | 0.75 ms / 0.677 ms | 0.651 ms / 0.639 ms | 1.11 | loss | 3def83e3 |
| rep-d9 | build |  |  | first | xtim | 0.591 ms / 0.579 ms | 0.591 ms / 0.614 ms | 0.97 | tie | 3def83e3 |

## W5: detector samples from a DEM sampler, and from a frame sampler that exists (14)

| circuit | step | batch | output | mode | against | sdim | other | factor | verdict | sdim commit |
|---|---|---:|---|---|---|---:|---:|---:|---|---|
| rep-d81 | dem_sample | 1024 | default | first | xtim | 2,221.0 ns / 2,243.1 ns | 867.9 ns / 866.0 ns | 2.57 | loss | 3def83e3 |
| rot-d11 | dem_sample | 1024 | default | first | xtim | 888.0 ns / 863.7 ns | 427.3 ns / 414.4 ns | 2.08 | loss | 3def83e3 |
| rot-d11-biased | dem_sample | 1024 | default | first | xtim | 888.2 ns / 864.7 ns | 460.3 ns / 452.0 ns | 1.92 | loss | 3def83e3 |
| rot-d3 | dem_sample | 65536 | default | first | xtim | 18.9 ns / 18.8 ns | 11.8 ns / 11.6 ns | 1.61 | loss | 3def83e3 |
| rep-d9 | dem_sample | 65536 | default | first | xtim | 22.4 ns / 33.4 ns | 18.1 ns / 18.0 ns | 1.55 | loss | 3def83e3 |
| rep-d81 | dem_sample | 65536 | default | first | xtim | 1,058.7 ns / 1,057.2 ns | 725.6 ns / 734.6 ns | 1.45 | loss | 3def83e3 |
| rot-d21 | dem_sample | 1024 | default | first | xtim | 2,797.4 ns / 2,895.1 ns | 2,218.2 ns / 2,195.6 ns | 1.29 | loss | 3def83e3 |
| rot-d5-r1000 | dem_sample | 1024 | default | first | xtim | 7,961.3 ns / 7,873.8 ns | 6,861.1 ns / 6,867.3 ns | 1.15 | loss | 3def83e3 |
| rep-d9 | dem_sample | 1048576 | default | first | xtim | 14.0 ns / 13.2 ns | 12.7 ns / 12.7 ns | 1.07 | loss | 3def83e3 |
| rot-d5 | dem_sample | 65536 | default | first | xtim | 34.2 ns / 35.3 ns | 33.1 ns / 33.4 ns | 1.05 | loss | 3def83e3 |
| rep-d81 | dem_sample | 1024 | packed | first | xtim | 882.4 ns / 872.4 ns | 867.9 ns / 866.0 ns | 1.01 | tie | 3def83e3 |
| rot-d3-r5000 | dem_sample | 1024 | default | first | xtim | 11,226.0 ns / 10,082.6 ns | 11,163.4 ns / 10,075.9 ns | 1.00 | tie | 3def83e3 |
| rot-d5-r1000 | dem_sample | 65536 | default | first | xtim | 4,950.2 ns / 4,859.7 ns | 5,051.6 ns / 4,948.4 ns | 0.98 | tie | 3def83e3 |
| rot-d21 | dem_sample | 65536 | default | first | xtim | 1,928.5 ns / 1,897.2 ns | 2,020.3 ns / 1,954.3 ns | 0.96 | tie | 3def83e3 |

## W6: decoder set-up, decoding, and the small decoding script (6)

| circuit | step | batch | output | mode | against | sdim | other | factor | verdict | sdim commit |
|---|---|---:|---|---|---|---:|---:|---:|---|---|
| rot-d11-p0.01 | decode | 1024 |  | first | pymatching | 454,990.6 ns / 594,761.9 ns | 136,875.2 ns / 129,576.9 ns | 3.96 | loss | 3def83e3 |
| rot-d11-biased | script |  |  | first | pymatching | 1.41e+03 ms / 1.7e+03 ms | 933 ms / 1.29e+03 ms | 1.41 | loss | 3def83e3 |
| rot-d11-p0.01 | decode | 64 |  | first | pymatching | 234,801.1 ns / 200,942.7 ns | 179,013.0 ns / 151,626.7 ns | 1.32 | loss | 3def83e3 |
| rot-d11-biased | decode | 1024 |  | first | pymatching | 12,117.1 ns / 12,091.3 ns | 9,344.7 ns / 9,344.4 ns | 1.30 | loss | 3def83e3 |
| rot-d11 | decode | 1024 |  | first | pymatching | 10,650.4 ns / 10,614.5 ns | 8,386.0 ns / 8,179.4 ns | 1.28 | loss | 3def83e3 |
| rep-d81 | decode | 1024 |  | first | pymatching | 22,342.2 ns / 22,814.7 ns | 19,000.9 ns / 19,137.4 ns | 1.18 | loss | 3def83e3 |

## W7: reading text with REPEAT, and the error model from it (4)

| circuit | step | batch | output | mode | against | sdim | other | factor | verdict | sdim commit |
|---|---|---:|---|---|---|---:|---:|---:|---|---|
| rot-d3-r5000 | loop_dem |  |  | first | stim | 189 ms / 175 ms | 1.12 ms / 1.07 ms | 166.73 | loss | 3def83e3 |
| rot-d5-r1000 | loop_dem |  |  | first | stim | 113 ms / 111 ms | 3.6 ms / 3.56 ms | 31.21 | loss | 3def83e3 |
| rot-d3-r5000 | read |  |  | first | stim | 0.17 ms / 0.166 ms | 0.0736 ms / 0.0711 ms | 2.32 | loss | 3def83e3 |
| rot-d5-r1000 | read |  |  | first | stim | 0.175 ms / 0.166 ms | 0.0928 ms / 0.091 ms | 1.86 | loss | 3def83e3 |

## W8: one noiseless shot on the tableau (10)

| circuit | step | batch | output | mode | against | sdim | other | factor | verdict | sdim commit |
|---|---|---:|---|---|---|---:|---:|---:|---|---|
| rep-d9 | one_shot |  |  | first | stim | 0.118 ms / 0.125 ms | 0.0379 ms / 0.0346 ms | 3.36 | loss | 3def83e3 |
| rep-d9 | one_shot_again |  |  | first | stim | 0.109 ms / 0.105 ms | 0.0365 ms / 0.0357 ms | 2.96 | loss | 3def83e3 |
| rot-d3 | one_shot |  |  | first | stim | 0.126 ms / 0.122 ms | 0.043 ms / 0.0445 ms | 2.83 | loss | 3def83e3 |
| rot-d3 | one_shot_again |  |  | first | stim | 0.108 ms / 0.115 ms | 0.0455 ms / 0.0442 ms | 2.49 | loss | 3def83e3 |
| rot-d5 | one_shot |  |  | first | stim | 0.128 ms / 0.131 ms | 0.0733 ms / 0.0723 ms | 1.78 | loss | 3def83e3 |
| fresh-rot-d5 | one_shot |  |  | first | stim | 0.184 ms / 0.195 ms | 0.119 ms / 0.116 ms | 1.61 | loss | 3def83e3 |
| fresh-rot-d5 | one_shot_again |  |  | first | stim | 0.183 ms / 0.166 ms | 0.119 ms / 0.117 ms | 1.48 | loss | 3def83e3 |
| rot-d5 | one_shot_again |  |  | first | stim | 0.11 ms / 0.108 ms | 0.0741 ms / 0.0739 ms | 1.48 | loss | 3def83e3 |
| rep-d81 | one_shot |  |  | first | stim | 0.92 ms / 0.923 ms | 0.95 ms / 0.945 ms | 0.97 | tie | 3def83e3 |
| rep-d81 | one_shot_again |  |  | first | stim | 0.911 ms / 0.9 ms | 0.933 ms / 0.949 ms | 0.96 | tie | 3def83e3 |

## W12: peak memory that the call adds (80)

| circuit | step | batch | output | mode | against | sdim | other | factor | verdict | sdim commit |
|---|---|---:|---|---|---|---:|---:|---:|---|---|
| rot-d5-r1000 | loop_dem |  |  | memory | stim | 204 MiB / 203 MiB | 70 MiB / 70 MiB | 2.91 | loss | 3def83e3 |
| rot-d3-r5000 | loop_dem |  |  | memory | stim | 275 MiB / 276 MiB | 136 MiB / 136 MiB | 2.02 | loss | 3def83e3 |
| rep-d81 | dem |  |  | memory | stim | 72 MiB / 72 MiB | 38 MiB / 38 MiB | 1.89 | loss | 3def83e3 |
| rot-d11-biased | dem |  |  | memory | stim | 58 MiB / 58 MiB | 32 MiB / 32 MiB | 1.81 | loss | 3def83e3 |
| rep-d81 | dem_sample | 1 | default | memory | stim | 72 MiB / 72 MiB | 40 MiB / 40 MiB | 1.80 | loss | 3def83e3 |
| rep-d81 | dem_sample | 1 | packed | memory | stim | 72 MiB / 72 MiB | 40 MiB / 40 MiB | 1.80 | loss | 3def83e3 |
| rep-d81 | dem_sample | 1024 | packed | memory | stim | 72 MiB / 72 MiB | 40 MiB / 40 MiB | 1.80 | loss | 3def83e3 |
| rep-d81 | dem_sample | 64 | default | memory | stim | 72 MiB / 72 MiB | 40 MiB / 40 MiB | 1.80 | loss | 3def83e3 |
| rep-d81 | dem_sample | 64 | packed | memory | stim | 72 MiB / 72 MiB | 40 MiB / 40 MiB | 1.80 | loss | 3def83e3 |
| rot-d11-biased | dem_sample | 1024 | default | memory | stim | 60 MiB / 60 MiB | 34 MiB / 34 MiB | 1.76 | loss | 3def83e3 |
| rep-d81 | measure_sample | 65536 | default | memory | stim | 874 MiB / 874 MiB | 509 MiB / 509 MiB | 1.72 | loss | 3def83e3 |
| rep-d81 | dem_first | 1 | packed | memory | stim | 72 MiB / 72 MiB | 42 MiB / 42 MiB | 1.71 | loss | 3def83e3 |
| rep-d81 | dem_first | 1024 | packed | memory | stim | 72 MiB / 72 MiB | 42 MiB / 42 MiB | 1.71 | loss | 3def83e3 |
| rep-d81 | dem_setup |  |  | memory | stim | 72 MiB / 72 MiB | 42 MiB / 42 MiB | 1.71 | loss | 3def83e3 |
| rot-d11-biased | dem_first | 1 | packed | memory | stim | 58 MiB / 58 MiB | 34 MiB / 34 MiB | 1.71 | loss | 3def83e3 |
| rot-d11-biased | dem_first | 1024 | packed | memory | stim | 58 MiB / 58 MiB | 34 MiB / 34 MiB | 1.71 | loss | 3def83e3 |
| rot-d11-biased | dem_sample | 1 | default | memory | stim | 58 MiB / 58 MiB | 34 MiB / 34 MiB | 1.71 | loss | 3def83e3 |
| rot-d11-biased | dem_sample | 1 | packed | memory | stim | 58 MiB / 58 MiB | 34 MiB / 34 MiB | 1.71 | loss | 3def83e3 |
| rot-d11-biased | dem_sample | 1024 | packed | memory | stim | 58 MiB / 58 MiB | 34 MiB / 34 MiB | 1.71 | loss | 3def83e3 |
| rot-d11-biased | dem_sample | 64 | default | memory | stim | 58 MiB / 58 MiB | 34 MiB / 34 MiB | 1.71 | loss | 3def83e3 |
| rot-d11-biased | dem_sample | 64 | packed | memory | stim | 58 MiB / 58 MiB | 34 MiB / 34 MiB | 1.71 | loss | 3def83e3 |
| rot-d11-biased | dem_setup |  |  | memory | stim | 58 MiB / 58 MiB | 34 MiB / 34 MiB | 1.71 | loss | 3def83e3 |
| rot-d5-r1000 | measure_sample | 65536 | default | memory | stim | 3,097 MiB / 3,096 MiB | 1,818 MiB / 1,818 MiB | 1.70 | loss | 3def83e3 |
| rot-d21 | measure_sample | 65536 | default | memory | stim | 1,274 MiB / 1,274 MiB | 750 MiB / 750 MiB | 1.70 | loss | 3def83e3 |
| rep-d81 | dem_sample | 1024 | default | memory | stim | 77 MiB / 77 MiB | 46 MiB / 45 MiB | 1.68 | loss | 3def83e3 |
| rep-d9 | measure_sample | 1048576 | default | memory | stim | 206 MiB / 206 MiB | 124 MiB / 124 MiB | 1.66 | loss | 3def83e3 |
| rot-d11-biased | measure_sample | 1024 | packed | memory | stim | 46 MiB / 46 MiB | 28 MiB / 28 MiB | 1.64 | loss | 3def83e3 |
| rot-d21 | measure_sample | 1024 | default | memory | stim | 81 MiB / 82 MiB | 50 MiB / 50 MiB | 1.63 | loss | 3def83e3 |
| rot-d11-p0.01 | measure_sample | 65536 | default | memory | stim | 227 MiB / 227 MiB | 139 MiB / 140 MiB | 1.63 | loss | 3def83e3 |
| fresh-rot-d11 | measure_sample | 65536 | default | memory | stim | 227 MiB / 227 MiB | 139 MiB / 139 MiB | 1.63 | loss | 3def83e3 |
| rot-d11-biased | measure_sample | 65536 | default | memory | stim | 227 MiB / 227 MiB | 139 MiB / 139 MiB | 1.63 | loss | 3def83e3 |
| rot-d11 | measure_sample | 65536 | default | memory | stim | 226 MiB / 226 MiB | 139 MiB / 140 MiB | 1.62 | loss | 3def83e3 |
| fresh-rot-d11 | measure_sample | 1048576 | default | memory | stim | 2,929 MiB / 2,929 MiB | 1,806 MiB / 1,806 MiB | 1.62 | loss | 3def83e3 |
| rot-d11-biased | measure_sample | 1048576 | default | memory | stim | 2,929 MiB / 2,929 MiB | 1,806 MiB / 1,806 MiB | 1.62 | loss | 3def83e3 |
| rot-d11-p0.01 | measure_sample | 1048576 | default | memory | stim | 2,928 MiB / 2,929 MiB | 1,806 MiB / 1,805 MiB | 1.62 | loss | 3def83e3 |
| rot-d11 | measure_sample | 1048576 | default | memory | stim | 2,928 MiB / 2,928 MiB | 1,806 MiB / 1,806 MiB | 1.62 | loss | 3def83e3 |
| rep-d9 | measure_sample | 65536 | default | memory | stim | 53 MiB / 53 MiB | 33 MiB / 33 MiB | 1.62 | loss | 3def83e3 |
| rot-d3-r5000 | measure_sample | 1024 | default | memory | stim | 221 MiB / 222 MiB | 138 MiB / 138 MiB | 1.61 | loss | 3def83e3 |
| rot-d5-r1000 | measure_sample | 1024 | default | memory | stim | 139 MiB / 139 MiB | 86 MiB / 86 MiB | 1.61 | loss | 3def83e3 |
| rot-d5 | measure_sample | 65536 | default | memory | stim | 62 MiB / 62 MiB | 39 MiB / 38 MiB | 1.60 | loss | 3def83e3 |
| rot-d11-biased | measure_sample | 1024 | default | memory | stim | 48 MiB / 48 MiB | 30 MiB / 30 MiB | 1.60 | loss | 3def83e3 |
| fresh-rot-d11 | measure_sample | 1024 | default | memory | stim | 48 MiB / 48 MiB | 30 MiB / 30 MiB | 1.60 | loss | 3def83e3 |
| rot-d11 | measure_sample | 1024 | default | memory | stim | 48 MiB / 48 MiB | 30 MiB / 30 MiB | 1.60 | loss | 3def83e3 |
| rot-d11-p0.01 | measure_sample | 1024 | default | memory | stim | 48 MiB / 48 MiB | 30 MiB / 30 MiB | 1.60 | loss | 3def83e3 |
| fresh-rot-d5 | measure_sample | 65536 | default | memory | stim | 62 MiB / 62 MiB | 39 MiB / 39 MiB | 1.60 | loss | 3def83e3 |
| rep-d81 | measure_sample | 1024 | default | memory | stim | 66 MiB / 66 MiB | 41 MiB / 42 MiB | 1.57 | loss | 3def83e3 |
| rot-d11 | measure_sample | 1024 | packed | memory | stim | 44 MiB / 44 MiB | 28 MiB / 28 MiB | 1.57 | loss | 3def83e3 |
| rot-d11-biased | measure_sample | 64 | default | memory | stim | 44 MiB / 44 MiB | 28 MiB / 28 MiB | 1.57 | loss | 3def83e3 |
| rot-d11-p0.01 | measure_sample | 1024 | packed | memory | stim | 44 MiB / 44 MiB | 28 MiB / 28 MiB | 1.57 | loss | 3def83e3 |
| rot-d21 | measure_sample | 1024 | packed | memory | stim | 62 MiB / 62 MiB | 40 MiB / 40 MiB | 1.55 | loss | 3def83e3 |
| rot-d3 | measure_sample | 65536 | default | memory | stim | 46 MiB / 47 MiB | 30 MiB / 30 MiB | 1.54 | loss | 3def83e3 |
| fresh-rot-d11 | measure_sample | 1 | default | memory | stim | 46 MiB / 46 MiB | 30 MiB / 30 MiB | 1.53 | loss | 3def83e3 |
| fresh-rot-d11 | measure_sample | 1 | packed | memory | stim | 46 MiB / 46 MiB | 30 MiB / 30 MiB | 1.53 | loss | 3def83e3 |
| fresh-rot-d11 | measure_sample | 1024 | packed | memory | stim | 46 MiB / 46 MiB | 30 MiB / 30 MiB | 1.53 | loss | 3def83e3 |
| fresh-rot-d11 | measure_sample | 64 | default | memory | stim | 46 MiB / 46 MiB | 30 MiB / 30 MiB | 1.53 | loss | 3def83e3 |
| fresh-rot-d11 | measure_sample | 64 | packed | memory | stim | 46 MiB / 46 MiB | 30 MiB / 30 MiB | 1.53 | loss | 3def83e3 |
| rot-d5 | measure_sample | 1048576 | default | memory | stim | 334 MiB / 334 MiB | 220 MiB / 220 MiB | 1.52 | loss | 3def83e3 |
| fresh-rot-d5 | measure_sample | 1048576 | default | memory | stim | 334 MiB / 335 MiB | 220 MiB / 221 MiB | 1.52 | loss | 3def83e3 |
| rep-d81 | measure_sample | 1024 | packed | memory | stim | 54 MiB / 54 MiB | 36 MiB / 36 MiB | 1.50 | loss | 3def83e3 |
| rot-d11 | one_shot_again |  |  | memory | stim | 44 MiB / 44 MiB | 30 MiB / 30 MiB | 1.47 | loss | 3def83e3 |
| rot-d11-biased | frame_first | 1024 | packed | memory | stim | 44 MiB / 44 MiB | 30 MiB / 30 MiB | 1.47 | loss | 3def83e3 |
| rot-d11-p0.01 | frame_first | 1024 | packed | memory | stim | 44 MiB / 44 MiB | 30 MiB / 30 MiB | 1.47 | loss | 3def83e3 |
| rot-d11-p0.01 | frame_sample | 1024 | packed | memory | stim | 44 MiB / 44 MiB | 30 MiB / 30 MiB | 1.47 | loss | 3def83e3 |
| rot-d11-p0.01 | one_shot_again |  |  | memory | stim | 44 MiB / 44 MiB | 30 MiB / 30 MiB | 1.47 | loss | 3def83e3 |
| rot-d21 | measure_sample | 64 | default | memory | stim | 58 MiB / 58 MiB | 40 MiB / 40 MiB | 1.45 | loss | 3def83e3 |
| rot-d5-r1000 | measure_sample | 1024 | packed | memory | stim | 94 MiB / 94 MiB | 67 MiB / 66 MiB | 1.42 | loss | 3def83e3 |
| rot-d11-biased | dem_first | 65536 | packed | memory | xtim | 69 MiB / 70 MiB | 51 MiB / 51 MiB | 1.35 | loss | 3def83e3 |
| rot-d3-r5000 | measure_sample | 1024 | packed | memory | stim | 146 MiB / 147 MiB | 109 MiB / 109 MiB | 1.34 | loss | 3def83e3 |
| rot-d11-biased | dem_sample | 65536 | packed | memory | xtim | 69 MiB / 68 MiB | 51 MiB / 52 MiB | 1.34 | loss | 3def83e3 |
| rot-d11-biased | dem_sample | 1 | packed | memory | xtim | 58 MiB / 58 MiB | 44 MiB / 44 MiB | 1.32 | loss | 3def83e3 |
| rot-d5-r1000 | frame_sample | 1024 | packed | memory | stim | 83 MiB / 83 MiB | 65 MiB / 65 MiB | 1.26 | loss | 3def83e3 |
| rep-d81 | decoder_setup |  |  | memory | pymatching | 106 MiB / 106 MiB | 86 MiB / 86 MiB | 1.23 | loss | 3def83e3 |
| rot-d3 | measure_sample | 1048576 | default | memory | stim | 110 MiB / 110 MiB | 91 MiB / 91 MiB | 1.21 | loss | 3def83e3 |
| rot-d11-biased | decoder_setup |  |  | memory | pymatching | 92 MiB / 92 MiB | 78 MiB / 78 MiB | 1.18 | loss | 3def83e3 |
| rot-d5-r1000 | dem |  |  | memory | stim | 202 MiB / 202 MiB | 172 MiB / 172 MiB | 1.18 | loss | 3def83e3 |
| rot-d5-r1000 | frame_first | 1 | packed | memory | stim | 72 MiB / 72 MiB | 62 MiB / 63 MiB | 1.15 | loss | 3def83e3 |
| rot-d11-p0.01 | decode | 1024 |  | memory | pymatching | 98 MiB / 98 MiB | 88 MiB / 88 MiB | 1.12 | loss | 3def83e3 |
| rot-d5-r1000 | frame_first | 1024 | packed | memory | stim | 83 MiB / 83 MiB | 76 MiB / 75 MiB | 1.10 | loss | 3def83e3 |
| rot-d11-biased | dem_sample | 1048576 | packed | memory | xtim | 227 MiB / 226 MiB | 206 MiB / 206 MiB | 1.10 | loss | 3def83e3 |
| rot-d3-r5000 | frame_first | 1024 | packed | memory | stim | 126 MiB / 127 MiB | 121 MiB / 121 MiB | 1.04 | loss | 3def83e3 |

## W13: peak memory that is only loaded (408)

| circuit | step | batch | output | mode | against | sdim | other | factor | verdict | sdim commit |
|---|---|---:|---|---|---|---:|---:|---:|---|---|
| rep-d9 | dem_first | 1 | packed | memory | stim | 44 MiB / 44 MiB | 26 MiB / 26 MiB | 1.69 | loss | 3def83e3 |
| rep-d9 | dem_first | 1024 | packed | memory | stim | 44 MiB / 44 MiB | 26 MiB / 26 MiB | 1.69 | loss | 3def83e3 |
| rep-d9 | dem_sample | 1 | default | memory | stim | 44 MiB / 44 MiB | 26 MiB / 26 MiB | 1.69 | loss | 3def83e3 |
| rep-d9 | dem_sample | 1 | packed | memory | stim | 44 MiB / 44 MiB | 26 MiB / 26 MiB | 1.69 | loss | 3def83e3 |
| rep-d9 | dem_sample | 1024 | default | memory | stim | 44 MiB / 44 MiB | 26 MiB / 26 MiB | 1.69 | loss | 3def83e3 |
| rep-d9 | dem_sample | 1024 | packed | memory | stim | 44 MiB / 44 MiB | 26 MiB / 26 MiB | 1.69 | loss | 3def83e3 |
| rep-d9 | dem_sample | 64 | default | memory | stim | 44 MiB / 44 MiB | 26 MiB / 26 MiB | 1.69 | loss | 3def83e3 |
| rep-d9 | dem_sample | 64 | packed | memory | stim | 44 MiB / 44 MiB | 26 MiB / 26 MiB | 1.69 | loss | 3def83e3 |
| rep-d9 | dem_setup |  |  | memory | stim | 44 MiB / 44 MiB | 26 MiB / 26 MiB | 1.69 | loss | 3def83e3 |
| rot-d3 | dem |  |  | memory | stim | 44 MiB / 44 MiB | 26 MiB / 26 MiB | 1.69 | loss | 3def83e3 |
| rot-d3 | dem_first | 1 | packed | memory | stim | 44 MiB / 44 MiB | 26 MiB / 26 MiB | 1.69 | loss | 3def83e3 |
| rot-d3 | dem_first | 1024 | packed | memory | stim | 44 MiB / 44 MiB | 26 MiB / 26 MiB | 1.69 | loss | 3def83e3 |
| rot-d3 | dem_sample | 1 | default | memory | stim | 44 MiB / 44 MiB | 26 MiB / 26 MiB | 1.69 | loss | 3def83e3 |
| rot-d3 | dem_sample | 1 | packed | memory | stim | 44 MiB / 44 MiB | 26 MiB / 26 MiB | 1.69 | loss | 3def83e3 |
| rot-d3 | dem_sample | 1024 | default | memory | stim | 44 MiB / 44 MiB | 26 MiB / 26 MiB | 1.69 | loss | 3def83e3 |
| rot-d3 | dem_sample | 1024 | packed | memory | stim | 44 MiB / 44 MiB | 26 MiB / 26 MiB | 1.69 | loss | 3def83e3 |
| rot-d3 | dem_sample | 64 | default | memory | stim | 44 MiB / 44 MiB | 26 MiB / 26 MiB | 1.69 | loss | 3def83e3 |
| rot-d3 | dem_sample | 64 | packed | memory | stim | 44 MiB / 44 MiB | 26 MiB / 26 MiB | 1.69 | loss | 3def83e3 |
| rot-d3 | dem_setup |  |  | memory | stim | 44 MiB / 44 MiB | 26 MiB / 26 MiB | 1.69 | loss | 3def83e3 |
| rep-d9 | dem |  |  | memory | stim | 42 MiB / 44 MiB | 26 MiB / 26 MiB | 1.65 | loss | 3def83e3 |
| fresh-rot-d5 | frame_first | 1 | packed | memory | stim | 42 MiB / 42 MiB | 26 MiB / 26 MiB | 1.62 | loss | 3def83e3 |
| fresh-rot-d5 | frame_sample | 1 | default | memory | stim | 42 MiB / 42 MiB | 26 MiB / 26 MiB | 1.62 | loss | 3def83e3 |
| fresh-rot-d5 | frame_sample | 1 | packed | memory | stim | 42 MiB / 42 MiB | 26 MiB / 26 MiB | 1.62 | loss | 3def83e3 |
| fresh-rot-d5 | frame_sample | 1024 | packed | memory | stim | 42 MiB / 42 MiB | 26 MiB / 26 MiB | 1.62 | loss | 3def83e3 |
| fresh-rot-d5 | frame_sample | 64 | default | memory | stim | 42 MiB / 42 MiB | 26 MiB / 26 MiB | 1.62 | loss | 3def83e3 |
| fresh-rot-d5 | frame_sample | 64 | packed | memory | stim | 42 MiB / 42 MiB | 26 MiB / 26 MiB | 1.62 | loss | 3def83e3 |
| fresh-rot-d5 | frame_setup |  |  | memory | stim | 42 MiB / 42 MiB | 26 MiB / 26 MiB | 1.62 | loss | 3def83e3 |
| fresh-rot-d5 | measure_sample | 1 | default | memory | stim | 42 MiB / 42 MiB | 26 MiB / 26 MiB | 1.62 | loss | 3def83e3 |
| fresh-rot-d5 | measure_sample | 1 | packed | memory | stim | 42 MiB / 42 MiB | 26 MiB / 26 MiB | 1.62 | loss | 3def83e3 |
| fresh-rot-d5 | measure_sample | 1024 | packed | memory | stim | 42 MiB / 42 MiB | 26 MiB / 26 MiB | 1.62 | loss | 3def83e3 |
| fresh-rot-d5 | measure_sample | 64 | default | memory | stim | 42 MiB / 42 MiB | 26 MiB / 26 MiB | 1.62 | loss | 3def83e3 |
| fresh-rot-d5 | measure_sample | 64 | packed | memory | stim | 42 MiB / 42 MiB | 26 MiB / 26 MiB | 1.62 | loss | 3def83e3 |
| rep-d9 | frame_first | 1 | packed | memory | stim | 42 MiB / 42 MiB | 26 MiB / 26 MiB | 1.62 | loss | 3def83e3 |
| rep-d9 | frame_first | 1024 | packed | memory | stim | 42 MiB / 42 MiB | 26 MiB / 26 MiB | 1.62 | loss | 3def83e3 |
| rep-d9 | frame_sample | 1 | default | memory | stim | 42 MiB / 42 MiB | 26 MiB / 26 MiB | 1.62 | loss | 3def83e3 |
| rep-d9 | frame_sample | 1 | packed | memory | stim | 42 MiB / 42 MiB | 26 MiB / 26 MiB | 1.62 | loss | 3def83e3 |
| rep-d9 | frame_sample | 1024 | default | memory | stim | 42 MiB / 42 MiB | 26 MiB / 26 MiB | 1.62 | loss | 3def83e3 |
| rep-d9 | frame_sample | 1024 | packed | memory | stim | 42 MiB / 42 MiB | 26 MiB / 26 MiB | 1.62 | loss | 3def83e3 |
| rep-d9 | frame_sample | 64 | default | memory | stim | 42 MiB / 42 MiB | 26 MiB / 26 MiB | 1.62 | loss | 3def83e3 |
| rep-d9 | frame_sample | 64 | packed | memory | stim | 42 MiB / 42 MiB | 26 MiB / 26 MiB | 1.62 | loss | 3def83e3 |
| rep-d9 | frame_setup |  |  | memory | stim | 42 MiB / 42 MiB | 26 MiB / 26 MiB | 1.62 | loss | 3def83e3 |
| rep-d9 | measure_sample | 1 | default | memory | stim | 42 MiB / 42 MiB | 26 MiB / 26 MiB | 1.62 | loss | 3def83e3 |
| rep-d9 | measure_sample | 1 | packed | memory | stim | 42 MiB / 42 MiB | 26 MiB / 26 MiB | 1.62 | loss | 3def83e3 |
| rep-d9 | measure_sample | 1024 | default | memory | stim | 42 MiB / 42 MiB | 26 MiB / 26 MiB | 1.62 | loss | 3def83e3 |
| rep-d9 | measure_sample | 1024 | packed | memory | stim | 42 MiB / 42 MiB | 26 MiB / 26 MiB | 1.62 | loss | 3def83e3 |
| rep-d9 | measure_sample | 64 | default | memory | stim | 42 MiB / 42 MiB | 26 MiB / 26 MiB | 1.62 | loss | 3def83e3 |
| rep-d9 | measure_sample | 64 | packed | memory | stim | 42 MiB / 42 MiB | 26 MiB / 26 MiB | 1.62 | loss | 3def83e3 |
| rot-d3 | frame_first | 1 | packed | memory | stim | 42 MiB / 42 MiB | 26 MiB / 26 MiB | 1.62 | loss | 3def83e3 |
| rot-d3 | frame_first | 1024 | packed | memory | stim | 42 MiB / 42 MiB | 26 MiB / 26 MiB | 1.62 | loss | 3def83e3 |
| rot-d3 | frame_sample | 1 | default | memory | stim | 42 MiB / 42 MiB | 26 MiB / 26 MiB | 1.62 | loss | 3def83e3 |
| rot-d3 | frame_sample | 1 | packed | memory | stim | 42 MiB / 42 MiB | 26 MiB / 26 MiB | 1.62 | loss | 3def83e3 |
| rot-d3 | frame_sample | 1024 | default | memory | stim | 42 MiB / 42 MiB | 26 MiB / 26 MiB | 1.62 | loss | 3def83e3 |
| rot-d3 | frame_sample | 1024 | packed | memory | stim | 42 MiB / 42 MiB | 26 MiB / 26 MiB | 1.62 | loss | 3def83e3 |
| rot-d3 | frame_sample | 64 | default | memory | stim | 42 MiB / 42 MiB | 26 MiB / 26 MiB | 1.62 | loss | 3def83e3 |
| rot-d3 | frame_sample | 64 | packed | memory | stim | 42 MiB / 42 MiB | 26 MiB / 26 MiB | 1.62 | loss | 3def83e3 |
| rot-d3 | frame_setup |  |  | memory | stim | 42 MiB / 42 MiB | 26 MiB / 26 MiB | 1.62 | loss | 3def83e3 |
| rot-d3 | measure_sample | 1 | default | memory | stim | 42 MiB / 42 MiB | 26 MiB / 26 MiB | 1.62 | loss | 3def83e3 |
| rot-d3 | measure_sample | 1 | packed | memory | stim | 42 MiB / 42 MiB | 26 MiB / 26 MiB | 1.62 | loss | 3def83e3 |
| rot-d3 | measure_sample | 1024 | default | memory | stim | 42 MiB / 42 MiB | 26 MiB / 26 MiB | 1.62 | loss | 3def83e3 |
| rot-d3 | measure_sample | 1024 | packed | memory | stim | 42 MiB / 42 MiB | 26 MiB / 26 MiB | 1.62 | loss | 3def83e3 |
| rot-d3 | measure_sample | 64 | default | memory | stim | 42 MiB / 42 MiB | 26 MiB / 26 MiB | 1.62 | loss | 3def83e3 |
| rot-d3 | measure_sample | 64 | packed | memory | stim | 42 MiB / 42 MiB | 26 MiB / 26 MiB | 1.62 | loss | 3def83e3 |
| rot-d3 | one_shot |  |  | memory | stim | 42 MiB / 42 MiB | 26 MiB / 26 MiB | 1.62 | loss | 3def83e3 |
| rot-d3 | one_shot_again |  |  | memory | stim | 42 MiB / 42 MiB | 26 MiB / 26 MiB | 1.62 | loss | 3def83e3 |
| rot-d5 | frame_first | 1 | packed | memory | stim | 42 MiB / 42 MiB | 26 MiB / 26 MiB | 1.62 | loss | 3def83e3 |
| rot-d5 | frame_first | 1024 | packed | memory | stim | 42 MiB / 42 MiB | 26 MiB / 26 MiB | 1.62 | loss | 3def83e3 |
| rot-d5 | frame_sample | 1 | default | memory | stim | 42 MiB / 42 MiB | 26 MiB / 26 MiB | 1.62 | loss | 3def83e3 |
| rot-d5 | frame_sample | 1 | packed | memory | stim | 42 MiB / 42 MiB | 26 MiB / 26 MiB | 1.62 | loss | 3def83e3 |
| rot-d5 | frame_sample | 1024 | packed | memory | stim | 42 MiB / 42 MiB | 26 MiB / 26 MiB | 1.62 | loss | 3def83e3 |
| rot-d5 | frame_sample | 64 | default | memory | stim | 42 MiB / 42 MiB | 26 MiB / 26 MiB | 1.62 | loss | 3def83e3 |
| rot-d5 | frame_sample | 64 | packed | memory | stim | 42 MiB / 42 MiB | 26 MiB / 26 MiB | 1.62 | loss | 3def83e3 |
| rot-d5 | frame_setup |  |  | memory | stim | 42 MiB / 42 MiB | 26 MiB / 26 MiB | 1.62 | loss | 3def83e3 |
| rot-d5 | measure_sample | 1 | default | memory | stim | 42 MiB / 42 MiB | 26 MiB / 26 MiB | 1.62 | loss | 3def83e3 |
| rot-d5 | measure_sample | 1 | packed | memory | stim | 42 MiB / 42 MiB | 26 MiB / 26 MiB | 1.62 | loss | 3def83e3 |
| rot-d5 | measure_sample | 1024 | packed | memory | stim | 42 MiB / 42 MiB | 26 MiB / 26 MiB | 1.62 | loss | 3def83e3 |
| rot-d5 | measure_sample | 64 | default | memory | stim | 42 MiB / 42 MiB | 26 MiB / 26 MiB | 1.62 | loss | 3def83e3 |
| rot-d5 | measure_sample | 64 | packed | memory | stim | 42 MiB / 42 MiB | 26 MiB / 26 MiB | 1.62 | loss | 3def83e3 |
| fresh-rot-d11 | frame_first | 1 | packed | memory | stim | 44 MiB / 44 MiB | 28 MiB / 28 MiB | 1.57 | loss | 3def83e3 |
| fresh-rot-d11 | frame_sample | 1 | default | memory | stim | 44 MiB / 44 MiB | 28 MiB / 28 MiB | 1.57 | loss | 3def83e3 |
| fresh-rot-d11 | frame_sample | 1 | packed | memory | stim | 44 MiB / 44 MiB | 28 MiB / 28 MiB | 1.57 | loss | 3def83e3 |
| fresh-rot-d11 | frame_sample | 64 | default | memory | stim | 44 MiB / 44 MiB | 28 MiB / 28 MiB | 1.57 | loss | 3def83e3 |
| fresh-rot-d11 | frame_sample | 64 | packed | memory | stim | 44 MiB / 44 MiB | 28 MiB / 28 MiB | 1.57 | loss | 3def83e3 |
| fresh-rot-d11 | frame_setup |  |  | memory | stim | 44 MiB / 44 MiB | 28 MiB / 28 MiB | 1.57 | loss | 3def83e3 |
| rot-d11 | frame_first | 1 | packed | memory | stim | 44 MiB / 44 MiB | 28 MiB / 28 MiB | 1.57 | loss | 3def83e3 |
| rot-d11 | frame_sample | 1 | default | memory | stim | 44 MiB / 44 MiB | 28 MiB / 28 MiB | 1.57 | loss | 3def83e3 |
| rot-d11 | frame_sample | 1 | packed | memory | stim | 44 MiB / 44 MiB | 28 MiB / 28 MiB | 1.57 | loss | 3def83e3 |
| rot-d11 | frame_sample | 64 | default | memory | stim | 44 MiB / 44 MiB | 28 MiB / 28 MiB | 1.57 | loss | 3def83e3 |
| rot-d11 | frame_sample | 64 | packed | memory | stim | 44 MiB / 44 MiB | 28 MiB / 28 MiB | 1.57 | loss | 3def83e3 |
| rot-d11 | frame_setup |  |  | memory | stim | 44 MiB / 44 MiB | 28 MiB / 28 MiB | 1.57 | loss | 3def83e3 |
| rot-d11 | measure_sample | 1 | default | memory | stim | 44 MiB / 44 MiB | 28 MiB / 28 MiB | 1.57 | loss | 3def83e3 |
| rot-d11 | measure_sample | 1 | packed | memory | stim | 44 MiB / 44 MiB | 28 MiB / 28 MiB | 1.57 | loss | 3def83e3 |
| rot-d11 | measure_sample | 64 | default | memory | stim | 44 MiB / 44 MiB | 28 MiB / 28 MiB | 1.57 | loss | 3def83e3 |
| rot-d11 | measure_sample | 64 | packed | memory | stim | 44 MiB / 44 MiB | 28 MiB / 28 MiB | 1.57 | loss | 3def83e3 |
| rot-d11-biased | frame_first | 1 | packed | memory | stim | 44 MiB / 44 MiB | 28 MiB / 28 MiB | 1.57 | loss | 3def83e3 |
| rot-d11-biased | frame_sample | 1 | default | memory | stim | 44 MiB / 44 MiB | 28 MiB / 28 MiB | 1.57 | loss | 3def83e3 |
| rot-d11-biased | frame_sample | 1 | packed | memory | stim | 44 MiB / 44 MiB | 28 MiB / 28 MiB | 1.57 | loss | 3def83e3 |
| rot-d11-biased | frame_sample | 64 | default | memory | stim | 44 MiB / 44 MiB | 28 MiB / 28 MiB | 1.57 | loss | 3def83e3 |
| rot-d11-biased | frame_sample | 64 | packed | memory | stim | 44 MiB / 44 MiB | 28 MiB / 28 MiB | 1.57 | loss | 3def83e3 |
| rot-d11-biased | frame_setup |  |  | memory | stim | 44 MiB / 44 MiB | 28 MiB / 28 MiB | 1.57 | loss | 3def83e3 |
| rot-d11-biased | measure_sample | 1 | default | memory | stim | 44 MiB / 44 MiB | 28 MiB / 28 MiB | 1.57 | loss | 3def83e3 |
| rot-d11-biased | measure_sample | 1 | packed | memory | stim | 44 MiB / 44 MiB | 28 MiB / 28 MiB | 1.57 | loss | 3def83e3 |
| rot-d11-biased | measure_sample | 64 | packed | memory | stim | 44 MiB / 44 MiB | 28 MiB / 28 MiB | 1.57 | loss | 3def83e3 |
| rot-d11-p0.01 | frame_first | 1 | packed | memory | stim | 44 MiB / 44 MiB | 28 MiB / 28 MiB | 1.57 | loss | 3def83e3 |
| rot-d11-p0.01 | frame_sample | 1 | default | memory | stim | 44 MiB / 44 MiB | 28 MiB / 28 MiB | 1.57 | loss | 3def83e3 |
| rot-d11-p0.01 | frame_sample | 1 | packed | memory | stim | 44 MiB / 44 MiB | 28 MiB / 28 MiB | 1.57 | loss | 3def83e3 |
| rot-d11-p0.01 | frame_sample | 64 | default | memory | stim | 44 MiB / 44 MiB | 28 MiB / 28 MiB | 1.57 | loss | 3def83e3 |
| rot-d11-p0.01 | frame_sample | 64 | packed | memory | stim | 44 MiB / 44 MiB | 28 MiB / 28 MiB | 1.57 | loss | 3def83e3 |
| rot-d11-p0.01 | frame_setup |  |  | memory | stim | 44 MiB / 44 MiB | 28 MiB / 28 MiB | 1.57 | loss | 3def83e3 |
| rot-d11-p0.01 | measure_sample | 1 | default | memory | stim | 44 MiB / 44 MiB | 28 MiB / 28 MiB | 1.57 | loss | 3def83e3 |
| rot-d11-p0.01 | measure_sample | 1 | packed | memory | stim | 44 MiB / 44 MiB | 28 MiB / 28 MiB | 1.57 | loss | 3def83e3 |
| rot-d11-p0.01 | measure_sample | 64 | default | memory | stim | 44 MiB / 44 MiB | 28 MiB / 28 MiB | 1.57 | loss | 3def83e3 |
| rot-d11-p0.01 | measure_sample | 64 | packed | memory | stim | 44 MiB / 44 MiB | 28 MiB / 28 MiB | 1.57 | loss | 3def83e3 |
| rot-d5 | dem |  |  | memory | stim | 44 MiB / 44 MiB | 28 MiB / 28 MiB | 1.57 | loss | 3def83e3 |
| rot-d5 | dem_first | 1 | packed | memory | stim | 44 MiB / 44 MiB | 28 MiB / 28 MiB | 1.57 | loss | 3def83e3 |
| rot-d5 | dem_first | 1024 | packed | memory | stim | 44 MiB / 44 MiB | 28 MiB / 28 MiB | 1.57 | loss | 3def83e3 |
| rot-d5 | dem_sample | 1 | default | memory | stim | 44 MiB / 44 MiB | 28 MiB / 28 MiB | 1.57 | loss | 3def83e3 |
| rot-d5 | dem_sample | 1 | packed | memory | stim | 44 MiB / 44 MiB | 28 MiB / 28 MiB | 1.57 | loss | 3def83e3 |
| rot-d5 | dem_sample | 1024 | default | memory | stim | 44 MiB / 44 MiB | 28 MiB / 28 MiB | 1.57 | loss | 3def83e3 |
| rot-d5 | dem_sample | 1024 | packed | memory | stim | 44 MiB / 44 MiB | 28 MiB / 28 MiB | 1.57 | loss | 3def83e3 |
| rot-d5 | dem_sample | 64 | default | memory | stim | 44 MiB / 44 MiB | 28 MiB / 28 MiB | 1.57 | loss | 3def83e3 |
| rot-d5 | dem_sample | 64 | packed | memory | stim | 44 MiB / 44 MiB | 28 MiB / 28 MiB | 1.57 | loss | 3def83e3 |
| rot-d5 | dem_setup |  |  | memory | stim | 44 MiB / 44 MiB | 28 MiB / 28 MiB | 1.57 | loss | 3def83e3 |
| fresh-rot-d11 | frame_sample | 1024 | default | memory | stim | 46 MiB / 46 MiB | 30 MiB / 30 MiB | 1.53 | loss | 3def83e3 |
| rot-d11 | frame_sample | 1024 | default | memory | stim | 46 MiB / 46 MiB | 30 MiB / 30 MiB | 1.53 | loss | 3def83e3 |
| rot-d11-biased | frame_sample | 1024 | default | memory | stim | 46 MiB / 46 MiB | 30 MiB / 30 MiB | 1.53 | loss | 3def83e3 |
| rot-d11-p0.01 | frame_sample | 1024 | default | memory | stim | 46 MiB / 46 MiB | 30 MiB / 30 MiB | 1.53 | loss | 3def83e3 |
| rep-d81 | measure_sample | 64 | default | memory | stim | 52 MiB / 52 MiB | 34 MiB / 34 MiB | 1.53 | loss | 3def83e3 |
| rot-d11 | dem |  |  | memory | stim | 52 MiB / 52 MiB | 34 MiB / 34 MiB | 1.53 | loss | 3def83e3 |
| rot-d11-p0.01 | dem |  |  | memory | stim | 52 MiB / 52 MiB | 34 MiB / 34 MiB | 1.53 | loss | 3def83e3 |
| fresh-rot-d5 | frame_first | 1024 | packed | memory | stim | 42 MiB / 42 MiB | 28 MiB / 28 MiB | 1.50 | loss | 3def83e3 |
| fresh-rot-d5 | frame_sample | 1024 | default | memory | stim | 42 MiB / 42 MiB | 28 MiB / 28 MiB | 1.50 | loss | 3def83e3 |
| fresh-rot-d5 | measure_sample | 1024 | default | memory | stim | 42 MiB / 42 MiB | 28 MiB / 28 MiB | 1.50 | loss | 3def83e3 |
| fresh-rot-d5 | one_shot |  |  | memory | stim | 42 MiB / 42 MiB | 28 MiB / 28 MiB | 1.50 | loss | 3def83e3 |
| fresh-rot-d5 | one_shot_again |  |  | memory | stim | 42 MiB / 42 MiB | 28 MiB / 28 MiB | 1.50 | loss | 3def83e3 |
| rep-d9 | one_shot |  |  | memory | stim | 42 MiB / 42 MiB | 28 MiB / 28 MiB | 1.50 | loss | 3def83e3 |
| rep-d9 | one_shot_again |  |  | memory | stim | 42 MiB / 42 MiB | 28 MiB / 28 MiB | 1.50 | loss | 3def83e3 |
| rot-d5 | frame_sample | 1024 | default | memory | stim | 42 MiB / 42 MiB | 28 MiB / 28 MiB | 1.50 | loss | 3def83e3 |
| rot-d5 | measure_sample | 1024 | default | memory | stim | 42 MiB / 42 MiB | 28 MiB / 28 MiB | 1.50 | loss | 3def83e3 |
| rot-d5 | one_shot |  |  | memory | stim | 42 MiB / 42 MiB | 28 MiB / 28 MiB | 1.50 | loss | 3def83e3 |
| rot-d5 | one_shot_again |  |  | memory | stim | 42 MiB / 42 MiB | 28 MiB / 28 MiB | 1.50 | loss | 3def83e3 |
| rot-d11 | dem_sample | 1024 | default | memory | stim | 54 MiB / 54 MiB | 36 MiB / 37 MiB | 1.48 | loss | 3def83e3 |
| rep-d81 | measure_sample | 1 | default | memory | stim | 50 MiB / 50 MiB | 34 MiB / 34 MiB | 1.47 | loss | 3def83e3 |
| rep-d81 | measure_sample | 1 | packed | memory | stim | 50 MiB / 50 MiB | 34 MiB / 34 MiB | 1.47 | loss | 3def83e3 |
| rep-d81 | measure_sample | 64 | packed | memory | stim | 50 MiB / 50 MiB | 34 MiB / 34 MiB | 1.47 | loss | 3def83e3 |
| fresh-rot-d11 | frame_first | 1024 | packed | memory | stim | 44 MiB / 44 MiB | 30 MiB / 30 MiB | 1.47 | loss | 3def83e3 |
| fresh-rot-d11 | frame_sample | 1024 | packed | memory | stim | 44 MiB / 44 MiB | 30 MiB / 30 MiB | 1.47 | loss | 3def83e3 |
| fresh-rot-d11 | one_shot |  |  | memory | stim | 44 MiB / 44 MiB | 30 MiB / 30 MiB | 1.47 | loss | 3def83e3 |
| fresh-rot-d11 | one_shot_again |  |  | memory | stim | 44 MiB / 44 MiB | 30 MiB / 30 MiB | 1.47 | loss | 3def83e3 |
| rep-d9 | measure_sample | 65536 | packed | memory | stim | 44 MiB / 44 MiB | 30 MiB / 30 MiB | 1.47 | loss | 3def83e3 |
| rot-d11 | frame_first | 1024 | packed | memory | stim | 44 MiB / 44 MiB | 30 MiB / 30 MiB | 1.47 | loss | 3def83e3 |
| rot-d11 | frame_sample | 1024 | packed | memory | stim | 44 MiB / 44 MiB | 30 MiB / 30 MiB | 1.47 | loss | 3def83e3 |
| rot-d11 | one_shot |  |  | memory | stim | 44 MiB / 44 MiB | 30 MiB / 30 MiB | 1.47 | loss | 3def83e3 |
| rot-d11-biased | frame_sample | 1024 | packed | memory | stim | 44 MiB / 44 MiB | 30 MiB / 30 MiB | 1.47 | loss | 3def83e3 |
| rot-d11-biased | one_shot |  |  | memory | stim | 44 MiB / 44 MiB | 30 MiB / 30 MiB | 1.47 | loss | 3def83e3 |
| rot-d11-biased | one_shot_again |  |  | memory | stim | 44 MiB / 44 MiB | 30 MiB / 30 MiB | 1.47 | loss | 3def83e3 |
| rot-d11-p0.01 | one_shot |  |  | memory | stim | 44 MiB / 44 MiB | 30 MiB / 30 MiB | 1.47 | loss | 3def83e3 |
| rot-d3 | dem |  |  | memory | xtim | 44 MiB / 44 MiB | 30 MiB / 30 MiB | 1.47 | loss | 3def83e3 |
| rot-d5 | dem |  |  | memory | xtim | 44 MiB / 44 MiB | 30 MiB / 30 MiB | 1.47 | loss | 3def83e3 |
| fresh-rot-d5 | build |  |  | memory | stim | 38 MiB / 38 MiB | 26 MiB / 26 MiB | 1.46 | loss | 3def83e3 |
| rep-d9 | build |  |  | memory | stim | 38 MiB / 38 MiB | 26 MiB / 26 MiB | 1.46 | loss | 3def83e3 |
| rot-d3 | build |  |  | memory | stim | 38 MiB / 38 MiB | 26 MiB / 26 MiB | 1.46 | loss | 3def83e3 |
| rot-d5 | build |  |  | memory | stim | 38 MiB / 38 MiB | 26 MiB / 26 MiB | 1.46 | loss | 3def83e3 |
| rot-d11-p0.01 | dem_sample | 1024 | default | memory | stim | 54 MiB / 54 MiB | 37 MiB / 37 MiB | 1.46 | loss | 3def83e3 |
| rot-d11 | dem_sample | 1 | packed | memory | stim | 52 MiB / 52 MiB | 36 MiB / 36 MiB | 1.44 | loss | 3def83e3 |
| rot-d11 | dem_sample | 64 | default | memory | stim | 52 MiB / 52 MiB | 36 MiB / 36 MiB | 1.44 | loss | 3def83e3 |
| rep-d9 | dem |  |  | memory | xtim | 42 MiB / 44 MiB | 30 MiB / 30 MiB | 1.43 | loss | 3def83e3 |
| rot-d11-p0.01 | dem_sample | 1024 | packed | memory | stim | 52 MiB / 52 MiB | 37 MiB / 36 MiB | 1.43 | loss | 3def83e3 |
| rot-d11 | dem_sample | 1 | default | memory | stim | 52 MiB / 52 MiB | 36 MiB / 37 MiB | 1.43 | loss | 3def83e3 |
| rot-d11 | dem_sample | 1024 | packed | memory | stim | 52 MiB / 52 MiB | 37 MiB / 36 MiB | 1.43 | loss | 3def83e3 |
| rot-d11-p0.01 | dem_sample | 64 | packed | memory | stim | 52 MiB / 52 MiB | 37 MiB / 36 MiB | 1.43 | loss | 3def83e3 |
| rot-d11-biased | build |  |  | memory | stim | 40 MiB / 40 MiB | 28 MiB / 28 MiB | 1.43 | loss | 3def83e3 |
| rot-d11-p0.01 | dem_sample | 64 | default | memory | stim | 52 MiB / 52 MiB | 36 MiB / 37 MiB | 1.43 | loss | 3def83e3 |
| rot-d11-p0.01 | dem_sample | 1 | default | memory | stim | 52 MiB / 52 MiB | 37 MiB / 36 MiB | 1.43 | loss | 3def83e3 |
| rot-d11 | dem_sample | 64 | packed | memory | stim | 52 MiB / 52 MiB | 36 MiB / 37 MiB | 1.42 | loss | 3def83e3 |
| rot-d21 | frame_sample | 64 | default | memory | stim | 54 MiB / 54 MiB | 38 MiB / 38 MiB | 1.42 | loss | 3def83e3 |
| rot-d11-p0.01 | dem_sample | 1 | packed | memory | stim | 52 MiB / 52 MiB | 37 MiB / 36 MiB | 1.42 | loss | 3def83e3 |
| rep-d81 | frame_first | 1 | packed | memory | stim | 48 MiB / 48 MiB | 34 MiB / 34 MiB | 1.41 | loss | 3def83e3 |
| rep-d81 | frame_sample | 1 | default | memory | stim | 48 MiB / 48 MiB | 34 MiB / 34 MiB | 1.41 | loss | 3def83e3 |
| rep-d81 | frame_sample | 1 | packed | memory | stim | 48 MiB / 48 MiB | 34 MiB / 34 MiB | 1.41 | loss | 3def83e3 |
| rep-d81 | frame_sample | 64 | default | memory | stim | 48 MiB / 48 MiB | 34 MiB / 34 MiB | 1.41 | loss | 3def83e3 |
| rep-d81 | frame_sample | 64 | packed | memory | stim | 48 MiB / 48 MiB | 34 MiB / 34 MiB | 1.41 | loss | 3def83e3 |
| rep-d81 | frame_setup |  |  | memory | stim | 48 MiB / 48 MiB | 34 MiB / 34 MiB | 1.41 | loss | 3def83e3 |
| rot-d21 | measure_sample | 1 | default | memory | stim | 56 MiB / 56 MiB | 40 MiB / 40 MiB | 1.40 | loss | 3def83e3 |
| rot-d21 | measure_sample | 1 | packed | memory | stim | 56 MiB / 56 MiB | 40 MiB / 40 MiB | 1.40 | loss | 3def83e3 |
| rot-d21 | measure_sample | 64 | packed | memory | stim | 56 MiB / 56 MiB | 40 MiB / 40 MiB | 1.40 | loss | 3def83e3 |
| rot-d3 | measure_sample | 65536 | packed | memory | stim | 42 MiB / 42 MiB | 30 MiB / 30 MiB | 1.40 | loss | 3def83e3 |
| rep-d81 | frame_sample | 1024 | packed | memory | stim | 50 MiB / 50 MiB | 36 MiB / 36 MiB | 1.39 | loss | 3def83e3 |
| rep-d81 | one_shot |  |  | memory | stim | 50 MiB / 50 MiB | 36 MiB / 36 MiB | 1.39 | loss | 3def83e3 |
| rep-d81 | one_shot_again |  |  | memory | stim | 50 MiB / 50 MiB | 36 MiB / 36 MiB | 1.39 | loss | 3def83e3 |
| rep-d9 | dem_first | 1 | packed | memory | xtim | 44 MiB / 44 MiB | 32 MiB / 32 MiB | 1.38 | loss | 3def83e3 |
| rep-d9 | dem_first | 1024 | packed | memory | xtim | 44 MiB / 44 MiB | 32 MiB / 32 MiB | 1.38 | loss | 3def83e3 |
| rep-d9 | dem_first | 65536 | packed | memory | stim | 44 MiB / 44 MiB | 32 MiB / 32 MiB | 1.38 | loss | 3def83e3 |
| rep-d9 | dem_first | 65536 | packed | memory | xtim | 44 MiB / 44 MiB | 32 MiB / 32 MiB | 1.38 | loss | 3def83e3 |
| rep-d9 | dem_sample | 1 | packed | memory | xtim | 44 MiB / 44 MiB | 32 MiB / 32 MiB | 1.38 | loss | 3def83e3 |
| rep-d9 | dem_sample | 1024 | packed | memory | xtim | 44 MiB / 44 MiB | 32 MiB / 32 MiB | 1.38 | loss | 3def83e3 |
| rep-d9 | dem_sample | 64 | packed | memory | xtim | 44 MiB / 44 MiB | 32 MiB / 32 MiB | 1.38 | loss | 3def83e3 |
| rep-d9 | dem_sample | 65536 | packed | memory | stim | 44 MiB / 44 MiB | 32 MiB / 32 MiB | 1.38 | loss | 3def83e3 |
| rep-d9 | dem_sample | 65536 | packed | memory | xtim | 44 MiB / 44 MiB | 32 MiB / 32 MiB | 1.38 | loss | 3def83e3 |
| rep-d9 | dem_setup |  |  | memory | xtim | 44 MiB / 44 MiB | 32 MiB / 32 MiB | 1.38 | loss | 3def83e3 |
| rot-d3 | dem_first | 1 | packed | memory | xtim | 44 MiB / 44 MiB | 32 MiB / 32 MiB | 1.38 | loss | 3def83e3 |
| rot-d3 | dem_first | 1024 | packed | memory | xtim | 44 MiB / 44 MiB | 32 MiB / 32 MiB | 1.38 | loss | 3def83e3 |
| rot-d3 | dem_first | 65536 | packed | memory | stim | 44 MiB / 44 MiB | 32 MiB / 32 MiB | 1.38 | loss | 3def83e3 |
| rot-d3 | dem_first | 65536 | packed | memory | xtim | 44 MiB / 44 MiB | 32 MiB / 32 MiB | 1.38 | loss | 3def83e3 |
| rot-d3 | dem_sample | 1 | packed | memory | xtim | 44 MiB / 44 MiB | 32 MiB / 32 MiB | 1.38 | loss | 3def83e3 |
| rot-d3 | dem_sample | 1024 | packed | memory | xtim | 44 MiB / 44 MiB | 32 MiB / 32 MiB | 1.38 | loss | 3def83e3 |
| rot-d3 | dem_sample | 64 | packed | memory | xtim | 44 MiB / 44 MiB | 32 MiB / 32 MiB | 1.38 | loss | 3def83e3 |
| rot-d3 | dem_sample | 65536 | default | memory | stim | 44 MiB / 44 MiB | 32 MiB / 32 MiB | 1.38 | loss | 3def83e3 |
| rot-d3 | dem_sample | 65536 | packed | memory | stim | 44 MiB / 44 MiB | 32 MiB / 32 MiB | 1.38 | loss | 3def83e3 |
| rot-d3 | dem_sample | 65536 | packed | memory | xtim | 44 MiB / 44 MiB | 32 MiB / 32 MiB | 1.38 | loss | 3def83e3 |
| rot-d3 | dem_setup |  |  | memory | xtim | 44 MiB / 44 MiB | 32 MiB / 32 MiB | 1.38 | loss | 3def83e3 |
| rot-d5 | dem_first | 1 | packed | memory | xtim | 44 MiB / 44 MiB | 32 MiB / 32 MiB | 1.38 | loss | 3def83e3 |
| rot-d5 | dem_first | 1024 | packed | memory | xtim | 44 MiB / 44 MiB | 32 MiB / 32 MiB | 1.38 | loss | 3def83e3 |
| rot-d5 | dem_sample | 1 | packed | memory | xtim | 44 MiB / 44 MiB | 32 MiB / 32 MiB | 1.38 | loss | 3def83e3 |
| rot-d5 | dem_sample | 1024 | packed | memory | xtim | 44 MiB / 44 MiB | 32 MiB / 32 MiB | 1.38 | loss | 3def83e3 |
| rot-d5 | dem_sample | 64 | packed | memory | xtim | 44 MiB / 44 MiB | 32 MiB / 32 MiB | 1.38 | loss | 3def83e3 |
| rot-d5 | dem_setup |  |  | memory | xtim | 44 MiB / 44 MiB | 32 MiB / 32 MiB | 1.38 | loss | 3def83e3 |
| rot-d21 | frame_sample | 1 | default | memory | stim | 52 MiB / 52 MiB | 38 MiB / 38 MiB | 1.37 | loss | 3def83e3 |
| rot-d21 | frame_sample | 1 | packed | memory | stim | 52 MiB / 52 MiB | 38 MiB / 38 MiB | 1.37 | loss | 3def83e3 |
| rot-d21 | frame_sample | 64 | packed | memory | stim | 52 MiB / 52 MiB | 38 MiB / 38 MiB | 1.37 | loss | 3def83e3 |
| rot-d11 | dem_first | 1024 | packed | memory | stim | 52 MiB / 52 MiB | 38 MiB / 38 MiB | 1.36 | loss | 3def83e3 |
| rot-d11 | dem_first | 1 | packed | memory | stim | 52 MiB / 52 MiB | 38 MiB / 38 MiB | 1.36 | loss | 3def83e3 |
| rot-d11 | dem_setup |  |  | memory | stim | 52 MiB / 52 MiB | 38 MiB / 39 MiB | 1.36 | loss | 3def83e3 |
| fresh-rot-d11 | build |  |  | memory | stim | 38 MiB / 38 MiB | 28 MiB / 28 MiB | 1.36 | loss | 3def83e3 |
| fresh-rot-d5 | build |  |  | memory | xtim | 38 MiB / 38 MiB | 28 MiB / 28 MiB | 1.36 | loss | 3def83e3 |
| rep-d9 | build |  |  | memory | xtim | 38 MiB / 38 MiB | 28 MiB / 28 MiB | 1.36 | loss | 3def83e3 |
| rot-d11 | build |  |  | memory | stim | 38 MiB / 38 MiB | 28 MiB / 28 MiB | 1.36 | loss | 3def83e3 |
| rot-d11-p0.01 | build |  |  | memory | stim | 38 MiB / 38 MiB | 28 MiB / 28 MiB | 1.36 | loss | 3def83e3 |
| rot-d21 | frame_sample | 1024 | packed | memory | stim | 56 MiB / 58 MiB | 42 MiB / 42 MiB | 1.36 | loss | 3def83e3 |
| rot-d3 | build |  |  | memory | xtim | 38 MiB / 38 MiB | 28 MiB / 28 MiB | 1.36 | loss | 3def83e3 |
| rot-d5 | build |  |  | memory | xtim | 38 MiB / 38 MiB | 28 MiB / 28 MiB | 1.36 | loss | 3def83e3 |
| rot-d11-p0.01 | dem_first | 1024 | packed | memory | stim | 52 MiB / 52 MiB | 38 MiB / 39 MiB | 1.35 | loss | 3def83e3 |
| rep-d9 | dem_sample | 65536 | default | memory | stim | 49 MiB / 48 MiB | 36 MiB / 36 MiB | 1.35 | loss | 3def83e3 |
| rot-d11-p0.01 | dem_first | 1 | packed | memory | stim | 52 MiB / 52 MiB | 38 MiB / 39 MiB | 1.35 | loss | 3def83e3 |
| rot-d11-p0.01 | dem_setup |  |  | memory | stim | 52 MiB / 52 MiB | 39 MiB / 38 MiB | 1.35 | loss | 3def83e3 |
| rot-d21 | one_shot |  |  | memory | stim | 56 MiB / 56 MiB | 42 MiB / 42 MiB | 1.33 | loss | 3def83e3 |
| rot-d21 | one_shot_again |  |  | memory | stim | 56 MiB / 56 MiB | 42 MiB / 42 MiB | 1.33 | loss | 3def83e3 |
| rot-d3 | dem_sample | 1048576 | packed | memory | xtim | 48 MiB / 47 MiB | 36 MiB / 36 MiB | 1.33 | loss | 3def83e3 |
| rot-d11-biased | dem |  |  | memory | xtim | 58 MiB / 58 MiB | 44 MiB / 44 MiB | 1.32 | loss | 3def83e3 |
| rot-d11-biased | dem_first | 1 | packed | memory | xtim | 58 MiB / 58 MiB | 44 MiB / 44 MiB | 1.32 | loss | 3def83e3 |
| rot-d11-biased | dem_first | 1024 | packed | memory | xtim | 58 MiB / 58 MiB | 44 MiB / 44 MiB | 1.32 | loss | 3def83e3 |
| rot-d11-biased | dem_sample | 1024 | packed | memory | xtim | 58 MiB / 58 MiB | 44 MiB / 44 MiB | 1.32 | loss | 3def83e3 |
| rot-d11-biased | dem_sample | 64 | packed | memory | xtim | 58 MiB / 58 MiB | 44 MiB / 44 MiB | 1.32 | loss | 3def83e3 |
| rep-d81 | frame_first | 1024 | packed | memory | stim | 50 MiB / 50 MiB | 38 MiB / 38 MiB | 1.32 | loss | 3def83e3 |
| rep-d9 | frame_first | 65536 | packed | memory | stim | 42 MiB / 42 MiB | 32 MiB / 32 MiB | 1.31 | loss | 3def83e3 |
| rep-d9 | frame_sample | 65536 | packed | memory | stim | 42 MiB / 42 MiB | 32 MiB / 32 MiB | 1.31 | loss | 3def83e3 |
| rot-d3 | frame_first | 1 | packed | memory | xtim | 42 MiB / 42 MiB | 32 MiB / 32 MiB | 1.31 | loss | 3def83e3 |
| rot-d3 | frame_first | 1024 | packed | memory | xtim | 42 MiB / 42 MiB | 32 MiB / 32 MiB | 1.31 | loss | 3def83e3 |
| rot-d3 | frame_first | 65536 | packed | memory | stim | 42 MiB / 42 MiB | 32 MiB / 32 MiB | 1.31 | loss | 3def83e3 |
| rot-d3 | frame_sample | 1 | packed | memory | xtim | 42 MiB / 42 MiB | 32 MiB / 32 MiB | 1.31 | loss | 3def83e3 |
| rot-d3 | frame_sample | 1024 | packed | memory | xtim | 42 MiB / 42 MiB | 32 MiB / 32 MiB | 1.31 | loss | 3def83e3 |
| rot-d3 | frame_sample | 64 | packed | memory | xtim | 42 MiB / 42 MiB | 32 MiB / 32 MiB | 1.31 | loss | 3def83e3 |
| rot-d3 | frame_sample | 65536 | packed | memory | stim | 42 MiB / 42 MiB | 32 MiB / 32 MiB | 1.31 | loss | 3def83e3 |
| rot-d3 | frame_setup |  |  | memory | xtim | 42 MiB / 42 MiB | 32 MiB / 32 MiB | 1.31 | loss | 3def83e3 |
| rot-d5 | measure_sample | 65536 | packed | memory | stim | 44 MiB / 45 MiB | 34 MiB / 35 MiB | 1.30 | loss | 3def83e3 |
| rot-d21 | frame_first | 1 | packed | memory | stim | 52 MiB / 52 MiB | 40 MiB / 40 MiB | 1.30 | loss | 3def83e3 |
| rot-d21 | frame_setup |  |  | memory | stim | 52 MiB / 52 MiB | 40 MiB / 40 MiB | 1.30 | loss | 3def83e3 |
| rep-d81 | frame_sample | 1024 | default | memory | stim | 55 MiB / 56 MiB | 43 MiB / 43 MiB | 1.30 | loss | 3def83e3 |
| rot-d21 | frame_sample | 1024 | default | memory | stim | 67 MiB / 66 MiB | 51 MiB / 51 MiB | 1.30 | loss | 3def83e3 |
| rep-d9 | frame_sample | 65536 | default | memory | stim | 48 MiB / 48 MiB | 37 MiB / 37 MiB | 1.30 | loss | 3def83e3 |
| rot-d3 | frame_sample | 1048576 | packed | memory | xtim | 46 MiB / 47 MiB | 36 MiB / 36 MiB | 1.29 | loss | 3def83e3 |
| fresh-rot-d5 | frame_first | 65536 | packed | memory | xtim | 44 MiB / 44 MiB | 34 MiB / 34 MiB | 1.29 | loss | 3def83e3 |
| fresh-rot-d5 | frame_sample | 65536 | packed | memory | xtim | 44 MiB / 44 MiB | 34 MiB / 34 MiB | 1.29 | loss | 3def83e3 |
| rep-d81 | build |  |  | memory | stim | 44 MiB / 44 MiB | 34 MiB / 34 MiB | 1.29 | loss | 3def83e3 |
| rot-d3 | frame_sample | 65536 | default | memory | stim | 44 MiB / 44 MiB | 34 MiB / 34 MiB | 1.29 | loss | 3def83e3 |
| rot-d5 | dem_first | 65536 | packed | memory | xtim | 44 MiB / 44 MiB | 34 MiB / 34 MiB | 1.29 | loss | 3def83e3 |
| rot-d5 | dem_sample | 65536 | packed | memory | xtim | 44 MiB / 44 MiB | 34 MiB / 34 MiB | 1.29 | loss | 3def83e3 |
| rot-d11-biased | dem_setup |  |  | memory | xtim | 58 MiB / 58 MiB | 46 MiB / 44 MiB | 1.29 | loss | 3def83e3 |
| rot-d5-r1000 | measure_sample | 64 | default | memory | stim | 84 MiB / 84 MiB | 66 MiB / 66 MiB | 1.27 | loss | 3def83e3 |
| rot-d5 | frame_sample | 65536 | packed | memory | stim | 44 MiB / 44 MiB | 35 MiB / 34 MiB | 1.27 | loss | 3def83e3 |
| rot-d21 | frame_first | 1024 | packed | memory | stim | 58 MiB / 58 MiB | 46 MiB / 46 MiB | 1.26 | loss | 3def83e3 |
| rep-d9 | dem_sample | 1048576 | packed | memory | xtim | 54 MiB / 54 MiB | 43 MiB / 43 MiB | 1.25 | loss | 3def83e3 |
| rot-d11-biased | build |  |  | memory | xtim | 40 MiB / 40 MiB | 32 MiB / 32 MiB | 1.25 | loss | 3def83e3 |
| rot-d5 | frame_first | 65536 | packed | memory | stim | 44 MiB / 44 MiB | 35 MiB / 36 MiB | 1.24 | loss | 3def83e3 |
| rot-d5 | dem_sample | 1048576 | packed | memory | xtim | 60 MiB / 60 MiB | 48 MiB / 49 MiB | 1.24 | loss | 3def83e3 |
| fresh-rot-d5 | frame_first | 1 | packed | memory | xtim | 42 MiB / 42 MiB | 34 MiB / 34 MiB | 1.24 | loss | 3def83e3 |
| fresh-rot-d5 | frame_first | 1024 | packed | memory | xtim | 42 MiB / 42 MiB | 34 MiB / 34 MiB | 1.24 | loss | 3def83e3 |
| fresh-rot-d5 | frame_sample | 1 | packed | memory | xtim | 42 MiB / 42 MiB | 34 MiB / 34 MiB | 1.24 | loss | 3def83e3 |
| fresh-rot-d5 | frame_sample | 1024 | packed | memory | xtim | 42 MiB / 42 MiB | 34 MiB / 34 MiB | 1.24 | loss | 3def83e3 |
| fresh-rot-d5 | frame_sample | 64 | packed | memory | xtim | 42 MiB / 42 MiB | 34 MiB / 34 MiB | 1.24 | loss | 3def83e3 |
| fresh-rot-d5 | frame_setup |  |  | memory | xtim | 42 MiB / 42 MiB | 34 MiB / 34 MiB | 1.24 | loss | 3def83e3 |
| rep-d9 | frame_first | 1 | packed | memory | xtim | 42 MiB / 42 MiB | 34 MiB / 34 MiB | 1.24 | loss | 3def83e3 |
| rep-d9 | frame_first | 1024 | packed | memory | xtim | 42 MiB / 42 MiB | 34 MiB / 34 MiB | 1.24 | loss | 3def83e3 |
| rep-d9 | frame_first | 65536 | packed | memory | xtim | 42 MiB / 42 MiB | 34 MiB / 34 MiB | 1.24 | loss | 3def83e3 |
| rep-d9 | frame_sample | 1 | packed | memory | xtim | 42 MiB / 42 MiB | 34 MiB / 34 MiB | 1.24 | loss | 3def83e3 |
| rep-d9 | frame_sample | 1024 | packed | memory | xtim | 42 MiB / 42 MiB | 34 MiB / 34 MiB | 1.24 | loss | 3def83e3 |
| rep-d9 | frame_sample | 64 | packed | memory | xtim | 42 MiB / 42 MiB | 34 MiB / 34 MiB | 1.24 | loss | 3def83e3 |
| rep-d9 | frame_sample | 65536 | packed | memory | xtim | 42 MiB / 42 MiB | 34 MiB / 34 MiB | 1.24 | loss | 3def83e3 |
| rep-d9 | frame_setup |  |  | memory | xtim | 42 MiB / 42 MiB | 34 MiB / 34 MiB | 1.24 | loss | 3def83e3 |
| rot-d3 | frame_first | 65536 | packed | memory | xtim | 42 MiB / 42 MiB | 34 MiB / 34 MiB | 1.24 | loss | 3def83e3 |
| rot-d3 | frame_sample | 65536 | packed | memory | xtim | 42 MiB / 42 MiB | 34 MiB / 34 MiB | 1.24 | loss | 3def83e3 |
| rot-d5 | frame_first | 1 | packed | memory | xtim | 42 MiB / 42 MiB | 34 MiB / 34 MiB | 1.24 | loss | 3def83e3 |
| rot-d5 | frame_first | 1024 | packed | memory | xtim | 42 MiB / 42 MiB | 34 MiB / 34 MiB | 1.24 | loss | 3def83e3 |
| rot-d5 | frame_sample | 1 | packed | memory | xtim | 42 MiB / 42 MiB | 34 MiB / 34 MiB | 1.24 | loss | 3def83e3 |
| rot-d5 | frame_sample | 1024 | packed | memory | xtim | 42 MiB / 42 MiB | 34 MiB / 34 MiB | 1.24 | loss | 3def83e3 |
| rot-d5 | frame_sample | 64 | packed | memory | xtim | 42 MiB / 42 MiB | 34 MiB / 34 MiB | 1.24 | loss | 3def83e3 |
| rot-d5 | frame_setup |  |  | memory | xtim | 42 MiB / 42 MiB | 34 MiB / 34 MiB | 1.24 | loss | 3def83e3 |
| fresh-rot-d5 | measure_sample | 65536 | packed | memory | stim | 45 MiB / 44 MiB | 36 MiB / 37 MiB | 1.23 | loss | 3def83e3 |
| rot-d5-r1000 | frame_sample | 64 | default | memory | stim | 74 MiB / 74 MiB | 60 MiB / 60 MiB | 1.23 | loss | 3def83e3 |
| rot-d5 | frame_first | 65536 | packed | memory | xtim | 44 MiB / 44 MiB | 36 MiB / 36 MiB | 1.22 | loss | 3def83e3 |
| rot-d5 | frame_sample | 65536 | packed | memory | xtim | 44 MiB / 44 MiB | 36 MiB / 36 MiB | 1.22 | loss | 3def83e3 |
| rot-d21 | build |  |  | memory | stim | 46 MiB / 46 MiB | 38 MiB / 38 MiB | 1.21 | loss | 3def83e3 |
| fresh-rot-d5 | frame_sample | 65536 | packed | memory | stim | 44 MiB / 44 MiB | 37 MiB / 36 MiB | 1.21 | loss | 3def83e3 |
| fresh-rot-d5 | frame_first | 65536 | packed | memory | stim | 44 MiB / 44 MiB | 37 MiB / 36 MiB | 1.21 | loss | 3def83e3 |
| rep-d9 | frame_sample | 1048576 | packed | memory | xtim | 52 MiB / 53 MiB | 44 MiB / 44 MiB | 1.20 | loss | 3def83e3 |
| rot-d5-r1000 | one_shot |  |  | memory | stim | 78 MiB / 78 MiB | 65 MiB / 65 MiB | 1.20 | loss | 3def83e3 |
| rot-d5-r1000 | one_shot_again |  |  | memory | stim | 78 MiB / 78 MiB | 65 MiB / 65 MiB | 1.20 | loss | 3def83e3 |
| rot-d5 | frame_sample | 65536 | default | memory | stim | 50 MiB / 50 MiB | 42 MiB / 41 MiB | 1.20 | loss | 3def83e3 |
| rot-d5-r1000 | measure_sample | 64 | packed | memory | stim | 80 MiB / 80 MiB | 67 MiB / 66 MiB | 1.20 | loss | 3def83e3 |
| rot-d5-r1000 | frame_sample | 1 | packed | memory | stim | 72 MiB / 72 MiB | 60 MiB / 60 MiB | 1.20 | loss | 3def83e3 |
| rot-d5-r1000 | frame_sample | 1 | default | memory | stim | 72 MiB / 72 MiB | 60 MiB / 61 MiB | 1.19 | loss | 3def83e3 |
| fresh-rot-d11 | build |  |  | memory | xtim | 38 MiB / 38 MiB | 32 MiB / 32 MiB | 1.19 | loss | 3def83e3 |
| rot-d11 | build |  |  | memory | xtim | 38 MiB / 38 MiB | 32 MiB / 32 MiB | 1.19 | loss | 3def83e3 |
| rot-d11-p0.01 | build |  |  | memory | xtim | 38 MiB / 38 MiB | 32 MiB / 32 MiB | 1.19 | loss | 3def83e3 |
| rot-d5-r1000 | frame_sample | 64 | packed | memory | stim | 72 MiB / 72 MiB | 61 MiB / 61 MiB | 1.19 | loss | 3def83e3 |
| rot-d3-r5000 | measure_sample | 64 | default | memory | stim | 130 MiB / 129 MiB | 109 MiB / 110 MiB | 1.19 | loss | 3def83e3 |
| rot-d11 | dem |  |  | memory | xtim | 52 MiB / 52 MiB | 44 MiB / 44 MiB | 1.18 | loss | 3def83e3 |
| rot-d11-p0.01 | dem |  |  | memory | xtim | 52 MiB / 52 MiB | 44 MiB / 44 MiB | 1.18 | loss | 3def83e3 |
| rot-d5-r1000 | read |  |  | memory | stim | 82 MiB / 82 MiB | 70 MiB / 70 MiB | 1.17 | loss | 3def83e3 |
| rot-d5-r1000 | frame_sample | 1024 | default | memory | stim | 104 MiB / 103 MiB | 89 MiB / 89 MiB | 1.17 | loss | 3def83e3 |
| fresh-rot-d5 | frame_sample | 1048576 | packed | memory | xtim | 58 MiB / 58 MiB | 50 MiB / 50 MiB | 1.16 | loss | 3def83e3 |
| rot-d5-r1000 | measure_sample | 1 | packed | memory | stim | 76 MiB / 76 MiB | 66 MiB / 65 MiB | 1.16 | loss | 3def83e3 |
| rot-d5-r1000 | measure_sample | 1 | default | memory | stim | 76 MiB / 76 MiB | 66 MiB / 66 MiB | 1.16 | loss | 3def83e3 |
| fresh-rot-d5 | frame_sample | 65536 | default | memory | stim | 50 MiB / 49 MiB | 43 MiB / 43 MiB | 1.15 | loss | 3def83e3 |
| rot-d5-r1000 | frame_setup |  |  | memory | stim | 72 MiB / 72 MiB | 63 MiB / 63 MiB | 1.14 | loss | 3def83e3 |
| rot-d5 | frame_sample | 1048576 | packed | memory | xtim | 58 MiB / 58 MiB | 50 MiB / 51 MiB | 1.14 | loss | 3def83e3 |
| rot-d3-r5000 | frame_sample | 64 | default | memory | stim | 110 MiB / 110 MiB | 96 MiB / 97 MiB | 1.14 | loss | 3def83e3 |
| rot-d3-r5000 | measure_sample | 64 | packed | memory | stim | 125 MiB / 125 MiB | 110 MiB / 109 MiB | 1.14 | loss | 3def83e3 |
| rot-d11-p0.01 | dem_sample | 65536 | packed | memory | xtim | 64 MiB / 63 MiB | 56 MiB / 56 MiB | 1.13 | loss | 3def83e3 |
| rot-d11 | dem_first | 1 | packed | memory | xtim | 52 MiB / 52 MiB | 46 MiB / 46 MiB | 1.13 | loss | 3def83e3 |
| rot-d11 | dem_first | 1024 | packed | memory | xtim | 52 MiB / 52 MiB | 46 MiB / 46 MiB | 1.13 | loss | 3def83e3 |
| rot-d11 | dem_sample | 1 | packed | memory | xtim | 52 MiB / 52 MiB | 46 MiB / 46 MiB | 1.13 | loss | 3def83e3 |
| rot-d11 | dem_sample | 1024 | packed | memory | xtim | 52 MiB / 52 MiB | 46 MiB / 46 MiB | 1.13 | loss | 3def83e3 |
| rot-d11 | dem_sample | 64 | packed | memory | xtim | 52 MiB / 52 MiB | 46 MiB / 46 MiB | 1.13 | loss | 3def83e3 |
| rot-d11 | dem_setup |  |  | memory | xtim | 52 MiB / 52 MiB | 46 MiB / 46 MiB | 1.13 | loss | 3def83e3 |
| rot-d11-p0.01 | dem_first | 1 | packed | memory | xtim | 52 MiB / 52 MiB | 46 MiB / 46 MiB | 1.13 | loss | 3def83e3 |
| rot-d11-p0.01 | dem_first | 1024 | packed | memory | xtim | 52 MiB / 52 MiB | 46 MiB / 46 MiB | 1.13 | loss | 3def83e3 |
| rot-d11-p0.01 | dem_sample | 1 | packed | memory | xtim | 52 MiB / 52 MiB | 46 MiB / 46 MiB | 1.13 | loss | 3def83e3 |
| rot-d11-p0.01 | dem_sample | 1024 | packed | memory | xtim | 52 MiB / 52 MiB | 46 MiB / 46 MiB | 1.13 | loss | 3def83e3 |
| rot-d11-p0.01 | dem_sample | 64 | packed | memory | xtim | 52 MiB / 52 MiB | 46 MiB / 46 MiB | 1.13 | loss | 3def83e3 |
| rot-d11-p0.01 | dem_setup |  |  | memory | xtim | 52 MiB / 52 MiB | 46 MiB / 46 MiB | 1.13 | loss | 3def83e3 |
| rot-d3-r5000 | frame_sample | 64 | packed | memory | stim | 108 MiB / 108 MiB | 97 MiB / 96 MiB | 1.12 | loss | 3def83e3 |
| rot-d11-p0.01 | dem_first | 65536 | packed | memory | xtim | 63 MiB / 63 MiB | 57 MiB / 56 MiB | 1.12 | loss | 3def83e3 |
| rot-d5-r1000 | build |  |  | memory | stim | 62 MiB / 62 MiB | 56 MiB / 56 MiB | 1.12 | loss | 3def83e3 |
| rot-d11 | dem_first | 65536 | packed | memory | xtim | 63 MiB / 63 MiB | 57 MiB / 56 MiB | 1.12 | loss | 3def83e3 |
| rot-d5 | decoder_setup |  |  | memory | pymatching | 78 MiB / 78 MiB | 70 MiB / 70 MiB | 1.11 | loss | 3def83e3 |
| rot-d3-r5000 | frame_sample | 1024 | packed | memory | stim | 126 MiB / 126 MiB | 113 MiB / 113 MiB | 1.11 | loss | 3def83e3 |
| rot-d11 | dem_sample | 65536 | packed | memory | xtim | 63 MiB / 63 MiB | 57 MiB / 57 MiB | 1.11 | loss | 3def83e3 |
| rot-d21 | dem |  |  | memory | stim | 106 MiB / 106 MiB | 96 MiB / 96 MiB | 1.11 | loss | 3def83e3 |
| rot-d3-r5000 | frame_sample | 1 | default | memory | stim | 106 MiB / 106 MiB | 97 MiB / 96 MiB | 1.10 | loss | 3def83e3 |
| rot-d3-r5000 | frame_sample | 1 | packed | memory | stim | 106 MiB / 106 MiB | 97 MiB / 96 MiB | 1.10 | loss | 3def83e3 |
| rot-d3-r5000 | measure_sample | 1 | default | memory | stim | 119 MiB / 119 MiB | 109 MiB / 110 MiB | 1.09 | loss | 3def83e3 |
| rot-d3-r5000 | one_shot |  |  | memory | stim | 124 MiB / 124 MiB | 114 MiB / 114 MiB | 1.09 | loss | 3def83e3 |
| rot-d3-r5000 | one_shot_again |  |  | memory | stim | 124 MiB / 124 MiB | 114 MiB / 114 MiB | 1.09 | loss | 3def83e3 |
| rep-d9 | decoder_setup |  |  | memory | pymatching | 76 MiB / 76 MiB | 70 MiB / 70 MiB | 1.09 | loss | 3def83e3 |
| rot-d3 | decoder_setup |  |  | memory | pymatching | 76 MiB / 76 MiB | 70 MiB / 70 MiB | 1.09 | loss | 3def83e3 |
| rot-d3-r5000 | measure_sample | 1 | packed | memory | stim | 119 MiB / 119 MiB | 110 MiB / 110 MiB | 1.09 | loss | 3def83e3 |
| rot-d3-r5000 | read |  |  | memory | stim | 146 MiB / 146 MiB | 136 MiB / 136 MiB | 1.07 | loss | 3def83e3 |
| rot-d3-r5000 | frame_sample | 1024 | default | memory | stim | 162 MiB / 162 MiB | 151 MiB / 151 MiB | 1.07 | loss | 3def83e3 |
| rot-d11-biased | measure_sample | 65536 | packed | memory | stim | 68 MiB / 69 MiB | 65 MiB / 65 MiB | 1.06 | loss | 3def83e3 |
| rot-d11 | measure_sample | 65536 | packed | memory | stim | 68 MiB / 68 MiB | 64 MiB / 65 MiB | 1.06 | loss | 3def83e3 |
| rot-d11-p0.01 | measure_sample | 65536 | packed | memory | stim | 68 MiB / 68 MiB | 65 MiB / 65 MiB | 1.05 | loss | 3def83e3 |
| rep-d81 | dem_sample | 65536 | packed | memory | xtim | 122 MiB / 123 MiB | 117 MiB / 116 MiB | 1.05 | loss | 3def83e3 |
| rep-d81 | dem_first | 1 | packed | memory | xtim | 72 MiB / 72 MiB | 69 MiB / 69 MiB | 1.05 | loss | 3def83e3 |
| rep-d81 | dem_first | 65536 | packed | memory | xtim | 122 MiB / 122 MiB | 116 MiB / 117 MiB | 1.04 | loss | 3def83e3 |
| rep-d81 | dem_sample | 64 | packed | memory | xtim | 72 MiB / 72 MiB | 69 MiB / 69 MiB | 1.04 | loss | 3def83e3 |
| rot-d3-r5000 | frame_first | 1 | packed | memory | stim | 106 MiB / 106 MiB | 102 MiB / 102 MiB | 1.04 | loss | 3def83e3 |
| rep-d81 | dem |  |  | memory | xtim | 72 MiB / 72 MiB | 68 MiB / 70 MiB | 1.04 | loss | 3def83e3 |
| rep-d81 | dem_setup |  |  | memory | xtim | 72 MiB / 72 MiB | 69 MiB / 70 MiB | 1.04 | loss | 3def83e3 |
| rot-d11 | dem_sample | 1048576 | packed | memory | xtim | 220 MiB / 220 MiB | 211 MiB / 211 MiB | 1.04 | loss | 3def83e3 |
| rep-d81 | dem_sample | 1 | packed | memory | xtim | 72 MiB / 72 MiB | 69 MiB / 69 MiB | 1.04 | loss | 3def83e3 |
| rot-d3-r5000 | frame_setup |  |  | memory | stim | 106 MiB / 106 MiB | 102 MiB / 102 MiB | 1.04 | loss | 3def83e3 |
| rot-d11-p0.01 | dem_sample | 1048576 | packed | memory | xtim | 220 MiB / 220 MiB | 212 MiB / 212 MiB | 1.04 | loss | 3def83e3 |
| rep-d81 | dem_first | 1024 | packed | memory | xtim | 72 MiB / 72 MiB | 70 MiB / 69 MiB | 1.04 | loss | 3def83e3 |
| rep-d81 | measure_sample | 65536 | packed | memory | stim | 157 MiB / 156 MiB | 150 MiB / 150 MiB | 1.04 | loss | 3def83e3 |
| rep-d81 | dem_sample | 1024 | packed | memory | xtim | 72 MiB / 72 MiB | 69 MiB / 70 MiB | 1.04 | loss | 3def83e3 |
| rot-d5-r1000 | dem_sample | 1 | packed | memory | stim | 202 MiB / 202 MiB | 195 MiB / 195 MiB | 1.04 | loss | 3def83e3 |
| rot-d5-r1000 | dem_sample | 1024 | default | memory | stim | 202 MiB / 202 MiB | 195 MiB / 195 MiB | 1.04 | loss | 3def83e3 |
| rot-d5-r1000 | dem_sample | 1024 | packed | memory | stim | 202 MiB / 202 MiB | 195 MiB / 195 MiB | 1.03 | loss | 3def83e3 |
| rot-d5-r1000 | dem_sample | 1 | default | memory | stim | 202 MiB / 202 MiB | 195 MiB / 196 MiB | 1.03 | loss | 3def83e3 |
| rot-d5-r1000 | dem_sample | 64 | default | memory | stim | 201 MiB / 201 MiB | 195 MiB / 195 MiB | 1.03 | loss | 3def83e3 |
| rot-d21 | dem_sample | 1024 | default | memory | stim | 109 MiB / 109 MiB | 106 MiB / 106 MiB | 1.03 | tie | 3def83e3 |
| rot-d5-r1000 | dem_sample | 64 | packed | memory | stim | 202 MiB / 201 MiB | 196 MiB / 195 MiB | 1.03 | tie | 3def83e3 |
| rot-d11 | decoder_setup |  |  | memory | pymatching | 86 MiB / 86 MiB | 84 MiB / 84 MiB | 1.02 | tie | 3def83e3 |
| rot-d11-p0.01 | decoder_setup |  |  | memory | pymatching | 86 MiB / 86 MiB | 84 MiB / 84 MiB | 1.02 | tie | 3def83e3 |
| rot-d5 | dem_sample | 65536 | default | memory | stim | 51 MiB / 52 MiB | 50 MiB / 52 MiB | 1.01 | tie | 3def83e3 |
| rot-d21 | dem_sample | 65536 | packed | memory | xtim | 174 MiB / 174 MiB | 178 MiB / 168 MiB | 1.01 | tie | 3def83e3 |
| rep-d81 | dem_sample | 1048576 | packed | memory | xtim | 893 MiB / 893 MiB | 886 MiB / 885 MiB | 1.01 | tie | 3def83e3 |
| rot-d3-r5000 | dem |  |  | memory | stim | 269 MiB / 268 MiB | 268 MiB / 266 MiB | 1.01 | tie | 3def83e3 |
| rot-d5-r1000 | dem_sample | 65536 | packed | memory | xtim | 365 MiB / 364 MiB | 363 MiB / 363 MiB | 1.00 | tie | 3def83e3 |
| rot-d5-r1000 | decode | 1024 |  | memory | pymatching | 352 MiB / 353 MiB | 352 MiB / 352 MiB | 1.00 | tie | 3def83e3 |
| rot-d5-r1000 | decode | 1 |  | memory | pymatching | 353 MiB / 354 MiB | 352 MiB / 353 MiB | 1.00 | tie | 3def83e3 |
| rot-d21 | dem_sample | 1 | packed | memory | stim | 106 MiB / 107 MiB | 107 MiB / 106 MiB | 1.00 | tie | 3def83e3 |
| rot-d21 | dem_sample | 1 | default | memory | stim | 106 MiB / 106 MiB | 106 MiB / 106 MiB | 1.00 | tie | 3def83e3 |
| rot-d21 | dem_sample | 1024 | packed | memory | stim | 107 MiB / 106 MiB | 106 MiB / 107 MiB | 1.00 | tie | 3def83e3 |
| rot-d21 | dem_sample | 64 | packed | memory | stim | 106 MiB / 106 MiB | 106 MiB / 106 MiB | 1.00 | tie | 3def83e3 |
| rot-d21 | dem_sample | 64 | default | memory | stim | 106 MiB / 106 MiB | 106 MiB / 107 MiB | 1.00 | tie | 3def83e3 |
| rot-d5 | dem_first | 65536 | packed | memory | stim | 44 MiB / 44 MiB | 44 MiB / 45 MiB | 1.00 | tie | 3def83e3 |
| rot-d5-r1000 | decode | 65536 |  | memory | pymatching | 5,153 MiB / 5,152 MiB | 5,175 MiB / 5,175 MiB | 1.00 | tie | 3def83e3 |
| rot-d11-biased | decode | 1048576 |  | memory | pymatching | 3,400 MiB / 3,399 MiB | 3,415 MiB / 3,415 MiB | 1.00 | tie | 3def83e3 |
| rot-d11 | decode | 1048576 |  | memory | pymatching | 4,646 MiB / 4,647 MiB | 4,667 MiB / 4,668 MiB | 1.00 | tie | 3def83e3 |
| rot-d5 | dem_sample | 65536 | packed | memory | stim | 44 MiB / 44 MiB | 44 MiB / 45 MiB | 0.99 | tie | 3def83e3 |
| rep-d81 | build |  |  | memory | xtim | 44 MiB / 44 MiB | 44 MiB / 45 MiB | 0.99 | tie | 3def83e3 |
| rot-d21 | decode | 65536 |  | memory | pymatching | 2,285 MiB / 2,285 MiB | 2,315 MiB / 2,315 MiB | 0.99 | tie | 3def83e3 |
| rot-d21 | dem_sample | 1048576 | packed | memory | xtim | 1,258 MiB / 1,258 MiB | 1,281 MiB / 1,280 MiB | 0.98 | tie | 3def83e3 |
| rot-d11-biased | frame_sample | 1048576 | packed | memory | xtim | 213 MiB / 212 MiB | 217 MiB / 217 MiB | 0.98 | tie | 3def83e3 |
| rot-d3-r5000 | build |  |  | memory | stim | 94 MiB / 94 MiB | 97 MiB / 96 MiB | 0.98 | tie | 3def83e3 |
| fresh-rot-d11 | frame_sample | 1048576 | packed | memory | xtim | 213 MiB / 213 MiB | 218 MiB / 219 MiB | 0.98 | tie | 3def83e3 |
| rot-d21 | measure_sample | 65536 | packed | memory | stim | 214 MiB / 215 MiB | 221 MiB / 221 MiB | 0.97 | tie | 3def83e3 |

## W15: rows without a time for one tool (9)

| circuit | step | batch | output | mode | against | sdim | other | factor | verdict | sdim commit |
|---|---|---:|---|---|---|---:|---:|---:|---|---|
| rep-d81 | dem_sample | 1048576 | default | first | xtim | - / - | 727.4 ns / 714.6 ns | - | failed (too large: 6.9 GB, over 2.0 GB, packed output runs here) | 3def83e3 |
| rep-d81 | frame_sample | 1048576 | default | first | xtim | - / - | 984.5 ns / 982.2 ns | - | failed (too large: 6.9 GB, over 2.0 GB, packed output runs here) | 3def83e3 |
| rot-d21 | dem_sample | 1048576 | default | first | xtim | - / - | 1,971.9 ns / 1,953.8 ns | - | failed (too large: 9.7 GB, over 2.0 GB, packed output runs here) | 3def83e3 |
| rot-d21 | frame_sample | 1048576 | default | first | xtim | - / - | 3,345.5 ns / 3,292.2 ns | - | failed (too large: 9.7 GB, over 2.0 GB, packed output runs here) | 3def83e3 |
| rot-d3-r5000 | dem_sample | 65536 | default | first | stim | - / - | 193,369.8 ns / 179,874.3 ns | - | failed (too large: 2.6 GB, over 2.0 GB, packed output runs here) | 3def83e3 |
| rot-d3-r5000 | dem_sample | 65536 | default | first | xtim | - / - | 9,432.5 ns / 7,926.8 ns | - | failed (too large: 2.6 GB, over 2.0 GB, packed output runs here) | 3def83e3 |
| rot-d3-r5000 | frame_sample | 65536 | default | first | stim | - / - | 186,882.3 ns / 198,779.4 ns | - | failed (too large: 2.6 GB, over 2.0 GB, packed output runs here) | 3def83e3 |
| rot-d3-r5000 | frame_sample | 65536 | default | first | xtim | - / - | 20,643.6 ns / 21,095.4 ns | - | failed (too large: 2.6 GB, over 2.0 GB, packed output runs here) | 3def83e3 |
| rot-d3-r5000 | measure_sample | 65536 | default | first | stim | - / - | 183,168.8 ns / 170,925.7 ns | - | failed (too large: 2.6 GB, over 2.0 GB, packed output runs here) | 3def83e3 |

## No group: no group (17)

| circuit | step | batch | output | mode | against | sdim | other | factor | verdict | sdim commit |
|---|---|---:|---|---|---|---:|---:|---:|---|---|
| rep-d9 | dem_first | 1 | packed | first | xtim | 830,123.0 ns / 837,667.0 ns | 317,494.0 ns / 319,277.1 ns | 2.62 | loss | 3def83e3 |
| rep-d9 | dem_first | 1024 | packed | first | xtim | 821.2 ns / 824.6 ns | 320.5 ns / 317.4 ns | 2.58 | loss | 3def83e3 |
| rot-d3 | dem_first | 1024 | packed | first | xtim | 832.1 ns / 858.7 ns | 368.5 ns / 381.2 ns | 2.26 | loss | 3def83e3 |
| rot-d3 | dem_first | 1 | packed | first | xtim | 831,606.0 ns / 841,804.9 ns | 376,217.0 ns / 377,879.0 ns | 2.22 | loss | 3def83e3 |
| rot-d3 | frame_first | 1024 | packed | first | stim | 1,047.9 ns / 1,057.5 ns | 606.5 ns / 580.0 ns | 1.78 | loss | 3def83e3 |
| rep-d9 | dem_first | 1 | packed | first | stim | 830,123.0 ns / 837,667.0 ns | 472,673.0 ns / 478,975.0 ns | 1.75 | loss | 3def83e3 |
| rot-d3 | dem_first | 1 | packed | first | stim | 831,606.0 ns / 841,804.9 ns | 487,811.0 ns / 505,717.0 ns | 1.68 | loss | 3def83e3 |
| rot-d3 | dem_first | 1024 | packed | first | stim | 832.1 ns / 858.7 ns | 590.0 ns / 565.5 ns | 1.46 | loss | 3def83e3 |
| rot-d3 | dem_first | 65536 | packed | first | xtim | 22.5 ns / 21.9 ns | 15.5 ns / 15.3 ns | 1.44 | loss | 3def83e3 |
| rep-d9 | frame_first | 1024 | packed | first | stim | 1,037.0 ns / 1,029.7 ns | 753.9 ns / 748.0 ns | 1.38 | loss | 3def83e3 |
| rep-d9 | dem_first | 65536 | packed | first | xtim | 27.3 ns / 27.1 ns | 20.6 ns / 20.7 ns | 1.31 | loss | 3def83e3 |
| rot-d5 | frame_first | 1024 | packed | first | stim | 1,149.4 ns / 1,147.3 ns | 940.5 ns / 923.0 ns | 1.23 | loss | 3def83e3 |
| fresh-rot-d5 | frame_first | 1024 | packed | first | stim | 1,189.0 ns / 1,184.5 ns | 1,044.6 ns / 977.3 ns | 1.18 | loss | 3def83e3 |
| rep-d9 | dem_first | 1024 | packed | first | stim | 821.2 ns / 824.6 ns | 713.0 ns / 702.1 ns | 1.16 | loss | 3def83e3 |
| rot-d5 | dem_first | 1 | packed | first | stim | 838,740.0 ns / 859,851.0 ns | 804,533.9 ns / 805,476.0 ns | 1.06 | loss | 3def83e3 |
| rot-d5 | dem_first | 1024 | packed | first | xtim | 838.7 ns / 843.0 ns | 802.9 ns / 807.1 ns | 1.04 | loss | 3def83e3 |
| rot-d5 | dem_first | 1 | packed | first | xtim | 838,740.0 ns / 859,851.0 ns | 811,407.0 ns / 821,026.0 ns | 1.04 | loss | 3def83e3 |
