# Peak memory of the cells not won, total and what the cell adds (MiB)

d is what the cell's input and call add after everything they load is loaded. "Only loading" says that sdim's d is not above the other's by more than 3 % of the other's total.

- pymatching: 16 of 19 cells not won come only from what is loaded
- stim: 342 of 369 cells not won come only from what is loaded
- xtim: 140 of 140 cells not won come only from what is loaded

In the measure_sample and one_shot rows the outputs are not equal. sdim returns a column for every RESET as well as for every M, where Stim returns one for every M only (rot-d21: 19,362 columns against 9,681 from measure_sample). QuickQudits also returns one per M, on the circuit checked (fresh-rot-d5). xtim has no rows for these steps. Time and memory of these rows compare unequal outputs. `wins.py --reference sdim_measured` compares equal columns.

| cell | against | sdim total | other total | sdim d | other d | only loading |
|---|---|---:|---:|---:|---:|---|
| fresh-rot-d11 build | stim | 48 | 32 | 0.0 | 2.0 | yes |
| fresh-rot-d11 build | xtim | 48 | 36 | 0.0 | 4.0 | yes |
| fresh-rot-d11 frame_first 1 packed | stim | 60 | 32 | 0.0 | 2.0 | yes |
| fresh-rot-d11 frame_first 1 packed | xtim | 60 | 60 | 0.0 | 24.0 | yes |
| fresh-rot-d11 frame_first 1024 packed | stim | 60 | 32 | 0.0 | 2.0 | yes |
| fresh-rot-d11 frame_first 1024 packed | xtim | 60 | 60 | 0.0 | 24.0 | yes |
| fresh-rot-d11 frame_first 65536 packed | xtim | 69 | 66 | 9.0 | 29.5 | yes |
| fresh-rot-d11 frame_sample 1 default | stim | 60 | 32 | 0.0 | 2.0 | yes |
| fresh-rot-d11 frame_sample 1 packed | stim | 60 | 32 | 0.0 | 2.0 | yes |
| fresh-rot-d11 frame_sample 1 packed | xtim | 60 | 60 | 0.0 | 24.0 | yes |
| fresh-rot-d11 frame_sample 1024 default | stim | 60 | 32 | 0.0 | 2.0 | yes |
| fresh-rot-d11 frame_sample 1024 packed | stim | 60 | 32 | 0.0 | 2.0 | yes |
| fresh-rot-d11 frame_sample 1024 packed | xtim | 60 | 60 | 0.0 | 24.0 | yes |
| fresh-rot-d11 frame_sample 1048576 packed | xtim | 226 | 221 | 166.5 | 184.6 | yes |
| fresh-rot-d11 frame_sample 64 default | stim | 60 | 32 | 0.0 | 2.0 | yes |
| fresh-rot-d11 frame_sample 64 packed | stim | 60 | 32 | 0.0 | 2.0 | yes |
| fresh-rot-d11 frame_sample 64 packed | xtim | 60 | 60 | 0.0 | 24.0 | yes |
| fresh-rot-d11 frame_sample 65536 packed | xtim | 70 | 65 | 9.5 | 28.8 | yes |
| fresh-rot-d11 frame_setup | stim | 60 | 32 | 0.0 | 2.0 | yes |
| fresh-rot-d11 frame_setup | xtim | 60 | 60 | 0.0 | 24.0 | yes |
| fresh-rot-d11 measure_sample 1 default | stim | 60 | 32 | 0.0 | 2.0 | yes |
| fresh-rot-d11 measure_sample 1 packed | stim | 60 | 32 | 0.0 | 2.0 | yes |
| fresh-rot-d11 measure_sample 1024 default | stim | 62 | 32 | 2.0 | 2.0 | yes |
| fresh-rot-d11 measure_sample 1024 packed | stim | 60 | 32 | 0.0 | 2.0 | yes |
| fresh-rot-d11 measure_sample 1048576 default | stim | 2942 | 1808 | 2882.3 | 1777.9 | no |
| fresh-rot-d11 measure_sample 64 default | stim | 60 | 32 | 0.0 | 2.0 | yes |
| fresh-rot-d11 measure_sample 64 packed | stim | 60 | 32 | 0.0 | 2.0 | yes |
| fresh-rot-d11 measure_sample 65536 default | stim | 241 | 142 | 181.2 | 111.6 | no |
| fresh-rot-d11 one_shot | stim | 60 | 32 | 0.0 | 0.0 | yes |
| fresh-rot-d11 one_shot_again | stim | 60 | 32 | 0.0 | 2.0 | yes |
| fresh-rot-d5 build | stim | 48 | 30 | 0.0 | 0.0 | yes |
| fresh-rot-d5 build | xtim | 48 | 32 | 0.0 | 0.0 | yes |
| fresh-rot-d5 frame_first 1 packed | stim | 60 | 30 | 0.0 | 0.0 | yes |
| fresh-rot-d5 frame_first 1 packed | xtim | 60 | 38 | 0.0 | 2.0 | yes |
| fresh-rot-d5 frame_first 1024 packed | stim | 60 | 30 | 0.0 | 0.0 | yes |
| fresh-rot-d5 frame_first 1024 packed | xtim | 60 | 38 | 0.0 | 2.0 | yes |
| fresh-rot-d5 frame_first 65536 packed | stim | 60 | 41 | 0.0 | 10.8 | yes |
| fresh-rot-d5 frame_first 65536 packed | xtim | 60 | 38 | 0.0 | 2.0 | yes |
| fresh-rot-d5 frame_sample 1 default | stim | 60 | 30 | 0.0 | 0.0 | yes |
| fresh-rot-d5 frame_sample 1 packed | stim | 60 | 30 | 0.0 | 0.0 | yes |
| fresh-rot-d5 frame_sample 1 packed | xtim | 60 | 38 | 0.0 | 2.0 | yes |
| fresh-rot-d5 frame_sample 1024 default | stim | 60 | 30 | 0.0 | 0.0 | yes |
| fresh-rot-d5 frame_sample 1024 packed | stim | 60 | 30 | 0.0 | 0.0 | yes |
| fresh-rot-d5 frame_sample 1024 packed | xtim | 60 | 38 | 0.0 | 2.0 | yes |
| fresh-rot-d5 frame_sample 1048576 packed | xtim | 75 | 52 | 15.4 | 16.5 | yes |
| fresh-rot-d5 frame_sample 64 default | stim | 60 | 30 | 0.0 | 0.0 | yes |
| fresh-rot-d5 frame_sample 64 packed | stim | 60 | 30 | 0.0 | 0.0 | yes |
| fresh-rot-d5 frame_sample 64 packed | xtim | 60 | 38 | 0.0 | 2.0 | yes |
| fresh-rot-d5 frame_sample 65536 default | stim | 67 | 47 | 6.5 | 16.7 | yes |
| fresh-rot-d5 frame_sample 65536 packed | stim | 60 | 40 | 0.0 | 10.0 | yes |
| fresh-rot-d5 frame_sample 65536 packed | xtim | 60 | 38 | 0.0 | 2.0 | yes |
| fresh-rot-d5 frame_setup | stim | 60 | 30 | 0.0 | 0.0 | yes |
| fresh-rot-d5 frame_setup | xtim | 60 | 38 | 0.0 | 2.0 | yes |
| fresh-rot-d5 measure_sample 1 default | stim | 60 | 30 | 0.0 | 0.0 | yes |
| fresh-rot-d5 measure_sample 1 packed | stim | 60 | 30 | 0.0 | 0.0 | yes |
| fresh-rot-d5 measure_sample 1024 default | stim | 60 | 30 | 0.0 | 0.0 | yes |
| fresh-rot-d5 measure_sample 1024 packed | stim | 60 | 30 | 0.0 | 0.0 | yes |
| fresh-rot-d5 measure_sample 1048576 default | stim | 351 | 224 | 291.0 | 193.6 | no |
| fresh-rot-d5 measure_sample 64 default | stim | 60 | 30 | 0.0 | 0.0 | yes |
| fresh-rot-d5 measure_sample 64 packed | stim | 60 | 30 | 0.0 | 0.0 | yes |
| fresh-rot-d5 measure_sample 65536 default | stim | 79 | 43 | 19.5 | 13.2 | no |
| fresh-rot-d5 measure_sample 65536 packed | stim | 62 | 40 | 2.0 | 10.3 | yes |
| fresh-rot-d5 one_shot | stim | 60 | 32 | 2.0 | 0.0 | no |
| fresh-rot-d5 one_shot_again | stim | 60 | 30 | 0.0 | 0.0 | yes |
| rep-d81 build | stim | 48 | 36 | 0.0 | 6.0 | yes |
| rep-d81 build | xtim | 48 | 47 | 0.0 | 14.8 | yes |
| rep-d81 decode 1024 | pymatching | 94 | 100 | 26.2 | 20.5 | no |
| rep-d81 decoder_setup | pymatching | 112 | 85 | 10.0 | 4.0 | no |
| rep-d81 dem | stim | 76 | 40 | 10.0 | 10.0 | yes |
| rep-d81 dem | xtim | 76 | 71 | 10.0 | 37.2 | yes |
| rep-d81 dem_first 1 packed | stim | 76 | 42 | 10.0 | 12.0 | yes |
| rep-d81 dem_first 1 packed | xtim | 76 | 73 | 10.0 | 37.4 | yes |
| rep-d81 dem_first 1024 packed | stim | 78 | 42 | 12.0 | 12.4 | yes |
| rep-d81 dem_first 1024 packed | xtim | 78 | 73 | 12.0 | 37.0 | yes |
| rep-d81 dem_first 65536 packed | xtim | 128 | 119 | 62.2 | 82.7 | yes |
| rep-d81 dem_sample 1 default | stim | 76 | 42 | 10.0 | 12.0 | yes |
| rep-d81 dem_sample 1 packed | stim | 76 | 42 | 10.0 | 12.0 | yes |
| rep-d81 dem_sample 1 packed | xtim | 76 | 73 | 10.0 | 36.8 | yes |
| rep-d81 dem_sample 1024 default | stim | 82 | 47 | 16.2 | 16.6 | yes |
| rep-d81 dem_sample 1024 packed | stim | 78 | 43 | 12.0 | 12.7 | yes |
| rep-d81 dem_sample 1024 packed | xtim | 78 | 73 | 12.0 | 36.9 | yes |
| rep-d81 dem_sample 1048576 packed | xtim | 900 | 889 | 833.7 | 852.6 | yes |
| rep-d81 dem_sample 64 default | stim | 78 | 42 | 12.0 | 12.0 | yes |
| rep-d81 dem_sample 64 packed | stim | 76 | 42 | 10.0 | 12.0 | yes |
| rep-d81 dem_sample 64 packed | xtim | 76 | 74 | 10.0 | 38.2 | yes |
| rep-d81 dem_sample 65536 packed | xtim | 128 | 120 | 61.9 | 84.1 | yes |
| rep-d81 dem_setup | stim | 76 | 42 | 10.0 | 12.0 | yes |
| rep-d81 dem_setup | xtim | 76 | 73 | 10.0 | 37.0 | yes |
| rep-d81 frame_first 1 packed | stim | 60 | 36 | 0.0 | 6.0 | yes |
| rep-d81 frame_first 1024 packed | stim | 60 | 40 | 0.0 | 10.0 | yes |
| rep-d81 frame_sample 1 default | stim | 60 | 36 | 0.0 | 6.0 | yes |
| rep-d81 frame_sample 1 packed | stim | 60 | 36 | 0.0 | 6.0 | yes |
| rep-d81 frame_sample 1024 default | stim | 65 | 43 | 5.2 | 13.5 | yes |
| rep-d81 frame_sample 1024 packed | stim | 60 | 38 | 0.0 | 8.0 | yes |
| rep-d81 frame_sample 64 default | stim | 60 | 36 | 0.0 | 6.0 | yes |
| rep-d81 frame_sample 64 packed | stim | 60 | 36 | 0.0 | 6.0 | yes |
| rep-d81 frame_setup | stim | 60 | 36 | 0.0 | 6.0 | yes |
| rep-d81 measure_sample 1 default | stim | 60 | 36 | 0.0 | 6.0 | yes |
| rep-d81 measure_sample 1 packed | stim | 60 | 36 | 0.0 | 6.0 | yes |
| rep-d81 measure_sample 1024 default | stim | 73 | 44 | 12.7 | 14.1 | yes |
| rep-d81 measure_sample 1024 packed | stim | 60 | 38 | 0.0 | 8.0 | yes |
| rep-d81 measure_sample 64 default | stim | 60 | 36 | 0.0 | 6.0 | yes |
| rep-d81 measure_sample 64 packed | stim | 60 | 36 | 0.0 | 6.0 | yes |
| rep-d81 measure_sample 65536 default | stim | 882 | 511 | 821.9 | 481.2 | no |
| rep-d81 measure_sample 65536 packed | stim | 162 | 153 | 102.2 | 122.8 | yes |
| rep-d81 one_shot | stim | 60 | 38 | 0.0 | 8.0 | yes |
| rep-d81 one_shot_again | stim | 60 | 38 | 2.0 | 6.0 | yes |
| rep-d9 build | stim | 48 | 30 | 0.0 | 0.0 | yes |
| rep-d9 build | xtim | 48 | 32 | 0.0 | 0.0 | yes |
| rep-d9 decoder_setup | pymatching | 102 | 82 | 0.0 | 0.0 | yes |
| rep-d9 dem | stim | 66 | 30 | 0.0 | 0.0 | yes |
| rep-d9 dem | xtim | 66 | 36 | 0.0 | 0.0 | yes |
| rep-d9 dem_first 1 packed | stim | 66 | 30 | 0.0 | 0.0 | yes |
| rep-d9 dem_first 1 packed | xtim | 66 | 36 | 0.0 | 0.0 | yes |
| rep-d9 dem_first 1024 packed | stim | 66 | 30 | 0.0 | 0.0 | yes |
| rep-d9 dem_first 1024 packed | xtim | 66 | 36 | 0.0 | 0.0 | yes |
| rep-d9 dem_first 65536 packed | stim | 66 | 36 | 0.0 | 6.0 | yes |
| rep-d9 dem_first 65536 packed | xtim | 66 | 36 | 0.0 | 0.0 | yes |
| rep-d9 dem_sample 1 default | stim | 66 | 30 | 0.0 | 0.0 | yes |
| rep-d9 dem_sample 1 packed | stim | 66 | 30 | 0.0 | 0.0 | yes |
| rep-d9 dem_sample 1 packed | xtim | 66 | 36 | 0.0 | 0.0 | yes |
| rep-d9 dem_sample 1024 default | stim | 66 | 30 | 0.0 | 0.0 | yes |
| rep-d9 dem_sample 1024 packed | stim | 66 | 30 | 0.0 | 0.0 | yes |
| rep-d9 dem_sample 1024 packed | xtim | 66 | 36 | 0.0 | 0.0 | yes |
| rep-d9 dem_sample 1048576 packed | xtim | 74 | 47 | 7.7 | 10.5 | yes |
| rep-d9 dem_sample 64 default | stim | 66 | 30 | 0.0 | 0.0 | yes |
| rep-d9 dem_sample 64 packed | stim | 66 | 30 | 0.0 | 0.0 | yes |
| rep-d9 dem_sample 64 packed | xtim | 66 | 36 | 0.0 | 0.0 | yes |
| rep-d9 dem_sample 65536 default | stim | 68 | 40 | 2.1 | 9.9 | yes |
| rep-d9 dem_sample 65536 packed | stim | 66 | 36 | 0.0 | 6.0 | yes |
| rep-d9 dem_sample 65536 packed | xtim | 66 | 38 | 0.0 | 2.0 | yes |
| rep-d9 dem_setup | stim | 66 | 30 | 0.0 | 0.0 | yes |
| rep-d9 dem_setup | xtim | 66 | 36 | 0.0 | 0.0 | yes |
| rep-d9 frame_first 1 packed | stim | 60 | 30 | 0.0 | 0.0 | yes |
| rep-d9 frame_first 1 packed | xtim | 60 | 36 | 0.0 | 0.0 | yes |
| rep-d9 frame_first 1024 packed | stim | 60 | 30 | 0.0 | 0.0 | yes |
| rep-d9 frame_first 1024 packed | xtim | 60 | 36 | 0.0 | 0.0 | yes |
| rep-d9 frame_first 65536 packed | stim | 60 | 36 | 0.0 | 6.0 | yes |
| rep-d9 frame_first 65536 packed | xtim | 60 | 38 | 0.0 | 2.0 | yes |
| rep-d9 frame_sample 1 default | stim | 60 | 30 | 0.0 | 0.0 | yes |
| rep-d9 frame_sample 1 packed | stim | 60 | 30 | 0.0 | 0.0 | yes |
| rep-d9 frame_sample 1 packed | xtim | 60 | 36 | 0.0 | 0.0 | yes |
| rep-d9 frame_sample 1024 default | stim | 60 | 30 | 0.0 | 0.0 | yes |
| rep-d9 frame_sample 1024 packed | stim | 60 | 30 | 0.0 | 0.0 | yes |
| rep-d9 frame_sample 1024 packed | xtim | 60 | 36 | 0.0 | 0.0 | yes |
| rep-d9 frame_sample 1048576 packed | xtim | 71 | 47 | 10.6 | 11.0 | yes |
| rep-d9 frame_sample 64 default | stim | 60 | 30 | 0.0 | 0.0 | yes |
| rep-d9 frame_sample 64 packed | stim | 60 | 30 | 0.0 | 0.0 | yes |
| rep-d9 frame_sample 64 packed | xtim | 60 | 36 | 0.0 | 0.0 | yes |
| rep-d9 frame_sample 65536 default | stim | 65 | 41 | 4.5 | 11.2 | yes |
| rep-d9 frame_sample 65536 packed | stim | 60 | 36 | 0.0 | 6.0 | yes |
| rep-d9 frame_sample 65536 packed | xtim | 60 | 38 | 0.0 | 2.0 | yes |
| rep-d9 frame_setup | stim | 60 | 30 | 0.0 | 0.0 | yes |
| rep-d9 frame_setup | xtim | 60 | 36 | 0.0 | 0.0 | yes |
| rep-d9 measure_sample 1 default | stim | 60 | 30 | 0.0 | 0.0 | yes |
| rep-d9 measure_sample 1 packed | stim | 60 | 30 | 0.0 | 0.0 | yes |
| rep-d9 measure_sample 1024 default | stim | 60 | 30 | 0.0 | 0.0 | yes |
| rep-d9 measure_sample 1024 packed | stim | 60 | 30 | 0.0 | 0.0 | yes |
| rep-d9 measure_sample 1048576 default | stim | 223 | 129 | 163.3 | 98.9 | no |
| rep-d9 measure_sample 64 default | stim | 60 | 30 | 0.0 | 0.0 | yes |
| rep-d9 measure_sample 64 packed | stim | 60 | 30 | 0.0 | 0.0 | yes |
| rep-d9 measure_sample 65536 default | stim | 72 | 36 | 11.8 | 6.0 | no |
| rep-d9 measure_sample 65536 packed | stim | 60 | 34 | 0.0 | 4.0 | yes |
| rep-d9 one_shot | stim | 58 | 32 | 0.0 | 0.0 | yes |
| rep-d9 one_shot_again | stim | 60 | 32 | 0.0 | 0.0 | yes |
| rot-d11-biased build | stim | 50 | 32 | 0.0 | 2.0 | yes |
| rot-d11-biased build | xtim | 50 | 36 | 0.0 | 4.0 | yes |
| rot-d11-biased decode 1048576 | pymatching | 3406 | 3419 | 3338.0 | 3337.4 | yes |
| rot-d11-biased decoder_setup | pymatching | 102 | 82 | 0.0 | 2.0 | yes |
| rot-d11-biased dem | stim | 64 | 34 | 0.0 | 4.0 | yes |
| rot-d11-biased dem | xtim | 64 | 46 | 0.0 | 11.9 | yes |
| rot-d11-biased dem_first 1 packed | stim | 66 | 36 | 0.0 | 6.0 | yes |
| rot-d11-biased dem_first 1 packed | xtim | 66 | 48 | 0.0 | 12.0 | yes |
| rot-d11-biased dem_first 1024 packed | stim | 66 | 36 | 0.0 | 6.0 | yes |
| rot-d11-biased dem_first 1024 packed | xtim | 66 | 48 | 0.0 | 12.0 | yes |
| rot-d11-biased dem_first 65536 packed | xtim | 74 | 53 | 7.9 | 17.0 | yes |
| rot-d11-biased dem_sample 1 default | stim | 66 | 36 | 0.0 | 6.0 | yes |
| rot-d11-biased dem_sample 1 packed | stim | 66 | 36 | 0.0 | 6.0 | yes |
| rot-d11-biased dem_sample 1 packed | xtim | 66 | 48 | 0.0 | 12.0 | yes |
| rot-d11-biased dem_sample 1024 default | stim | 66 | 36 | 0.0 | 6.0 | yes |
| rot-d11-biased dem_sample 1024 packed | stim | 66 | 36 | 0.0 | 6.0 | yes |
| rot-d11-biased dem_sample 1024 packed | xtim | 66 | 48 | 0.0 | 12.0 | yes |
| rot-d11-biased dem_sample 1048576 packed | xtim | 231 | 208 | 165.3 | 172.3 | yes |
| rot-d11-biased dem_sample 64 default | stim | 66 | 36 | 0.0 | 6.0 | yes |
| rot-d11-biased dem_sample 64 packed | stim | 66 | 36 | 0.0 | 6.0 | yes |
| rot-d11-biased dem_sample 64 packed | xtim | 66 | 48 | 0.0 | 11.9 | yes |
| rot-d11-biased dem_sample 65536 packed | xtim | 75 | 54 | 8.7 | 17.6 | yes |
| rot-d11-biased dem_setup | stim | 66 | 36 | 0.0 | 6.0 | yes |
| rot-d11-biased dem_setup | xtim | 66 | 48 | 0.0 | 12.0 | yes |
| rot-d11-biased frame_first 1 packed | stim | 60 | 32 | 0.0 | 2.0 | yes |
| rot-d11-biased frame_first 1 packed | xtim | 60 | 58 | 0.0 | 22.0 | yes |
| rot-d11-biased frame_first 1024 packed | stim | 60 | 32 | 0.0 | 2.0 | yes |
| rot-d11-biased frame_first 1024 packed | xtim | 60 | 58 | 0.0 | 22.0 | yes |
| rot-d11-biased frame_first 65536 packed | xtim | 69 | 66 | 9.3 | 29.5 | yes |
| rot-d11-biased frame_sample 1 default | stim | 60 | 32 | 0.0 | 2.0 | yes |
| rot-d11-biased frame_sample 1 packed | stim | 60 | 32 | 0.0 | 2.0 | yes |
| rot-d11-biased frame_sample 1 packed | xtim | 60 | 58 | 0.0 | 22.0 | yes |
| rot-d11-biased frame_sample 1024 default | stim | 60 | 32 | 0.0 | 2.0 | yes |
| rot-d11-biased frame_sample 1024 packed | stim | 60 | 32 | 0.0 | 2.0 | yes |
| rot-d11-biased frame_sample 1024 packed | xtim | 60 | 58 | 0.0 | 22.0 | yes |
| rot-d11-biased frame_sample 1048576 packed | xtim | 227 | 221 | 167.3 | 185.4 | yes |
| rot-d11-biased frame_sample 64 default | stim | 60 | 32 | 0.0 | 2.0 | yes |
| rot-d11-biased frame_sample 64 packed | stim | 60 | 32 | 0.0 | 2.0 | yes |
| rot-d11-biased frame_sample 64 packed | xtim | 60 | 58 | 0.0 | 22.0 | yes |
| rot-d11-biased frame_sample 65536 packed | xtim | 70 | 65 | 9.7 | 29.5 | yes |
| rot-d11-biased frame_setup | stim | 60 | 32 | 0.0 | 2.0 | yes |
| rot-d11-biased frame_setup | xtim | 60 | 58 | 0.0 | 22.0 | yes |
| rot-d11-biased measure_sample 1 default | stim | 60 | 32 | 0.0 | 2.0 | yes |
| rot-d11-biased measure_sample 1 packed | stim | 62 | 32 | 2.0 | 2.0 | yes |
| rot-d11-biased measure_sample 1024 default | stim | 62 | 32 | 2.0 | 2.0 | yes |
| rot-d11-biased measure_sample 1024 packed | stim | 62 | 32 | 2.0 | 2.0 | yes |
| rot-d11-biased measure_sample 1048576 default | stim | 2942 | 1809 | 2881.8 | 1778.6 | no |
| rot-d11-biased measure_sample 64 default | stim | 60 | 32 | 0.0 | 2.0 | yes |
| rot-d11-biased measure_sample 64 packed | stim | 60 | 32 | 0.0 | 2.0 | yes |
| rot-d11-biased measure_sample 65536 default | stim | 242 | 142 | 181.7 | 112.3 | no |
| rot-d11-biased measure_sample 65536 packed | stim | 83 | 68 | 22.7 | 37.8 | yes |
| rot-d11-biased one_shot | stim | 60 | 32 | 2.0 | 0.0 | no |
| rot-d11-biased one_shot_again | stim | 60 | 32 | 2.0 | 2.0 | yes |
| rot-d11-p0.01 build | stim | 48 | 32 | 0.0 | 2.0 | yes |
| rot-d11-p0.01 build | xtim | 48 | 36 | 0.0 | 4.0 | yes |
| rot-d11-p0.01 decode 1024 | pymatching | 106 | 90 | 35.8 | 10.0 | no |
| rot-d11-p0.01 decoder_setup | pymatching | 102 | 88 | 0.0 | 6.0 | yes |
| rot-d11-p0.01 dem | stim | 64 | 36 | 0.0 | 6.0 | yes |
| rot-d11-p0.01 dem | xtim | 64 | 46 | 0.0 | 11.9 | yes |
| rot-d11-p0.01 dem_first 1 packed | stim | 66 | 41 | 0.0 | 11.1 | yes |
| rot-d11-p0.01 dem_first 1 packed | xtim | 66 | 48 | 0.0 | 11.9 | yes |
| rot-d11-p0.01 dem_first 1024 packed | stim | 66 | 40 | 2.0 | 10.2 | yes |
| rot-d11-p0.01 dem_first 1024 packed | xtim | 66 | 48 | 2.0 | 11.9 | yes |
| rot-d11-p0.01 dem_first 65536 packed | xtim | 74 | 59 | 8.0 | 23.5 | yes |
| rot-d11-p0.01 dem_sample 1 default | stim | 66 | 38 | 0.0 | 8.0 | yes |
| rot-d11-p0.01 dem_sample 1 packed | stim | 66 | 40 | 0.0 | 10.5 | yes |
| rot-d11-p0.01 dem_sample 1 packed | xtim | 66 | 48 | 0.0 | 12.0 | yes |
| rot-d11-p0.01 dem_sample 1024 default | stim | 66 | 39 | 0.0 | 8.9 | yes |
| rot-d11-p0.01 dem_sample 1024 packed | stim | 66 | 40 | 0.0 | 10.0 | yes |
| rot-d11-p0.01 dem_sample 1024 packed | xtim | 66 | 48 | 0.0 | 12.0 | yes |
| rot-d11-p0.01 dem_sample 1048576 packed | xtim | 232 | 213 | 166.4 | 177.0 | yes |
| rot-d11-p0.01 dem_sample 64 default | stim | 66 | 38 | 0.0 | 8.0 | yes |
| rot-d11-p0.01 dem_sample 64 packed | stim | 66 | 40 | 0.0 | 10.0 | yes |
| rot-d11-p0.01 dem_sample 64 packed | xtim | 66 | 48 | 0.0 | 12.0 | yes |
| rot-d11-p0.01 dem_sample 65536 packed | xtim | 75 | 60 | 9.5 | 23.9 | yes |
| rot-d11-p0.01 dem_setup | stim | 66 | 42 | 0.0 | 12.0 | yes |
| rot-d11-p0.01 dem_setup | xtim | 66 | 50 | 0.0 | 13.9 | yes |
| rot-d11-p0.01 frame_first 1 packed | stim | 60 | 32 | 0.0 | 2.0 | yes |
| rot-d11-p0.01 frame_first 1024 packed | stim | 60 | 32 | 0.0 | 2.0 | yes |
| rot-d11-p0.01 frame_sample 1 default | stim | 60 | 32 | 0.0 | 2.0 | yes |
| rot-d11-p0.01 frame_sample 1 packed | stim | 60 | 32 | 0.0 | 2.0 | yes |
| rot-d11-p0.01 frame_sample 1024 default | stim | 60 | 32 | 0.0 | 2.0 | yes |
| rot-d11-p0.01 frame_sample 1024 packed | stim | 60 | 32 | 0.0 | 2.0 | yes |
| rot-d11-p0.01 frame_sample 1048576 packed | xtim | 227 | 229 | 167.2 | 192.5 | yes |
| rot-d11-p0.01 frame_sample 64 default | stim | 60 | 32 | 0.0 | 2.0 | yes |
| rot-d11-p0.01 frame_sample 64 packed | stim | 60 | 32 | 0.0 | 2.0 | yes |
| rot-d11-p0.01 frame_setup | stim | 60 | 32 | 0.0 | 2.0 | yes |
| rot-d11-p0.01 measure_sample 1 default | stim | 60 | 32 | 0.0 | 2.0 | yes |
| rot-d11-p0.01 measure_sample 1 packed | stim | 60 | 32 | 0.0 | 2.0 | yes |
| rot-d11-p0.01 measure_sample 1024 default | stim | 62 | 32 | 2.0 | 2.0 | yes |
| rot-d11-p0.01 measure_sample 1024 packed | stim | 60 | 32 | 0.0 | 2.0 | yes |
| rot-d11-p0.01 measure_sample 1048576 default | stim | 2943 | 1808 | 2883.3 | 1777.6 | no |
| rot-d11-p0.01 measure_sample 64 default | stim | 60 | 32 | 0.0 | 2.0 | yes |
| rot-d11-p0.01 measure_sample 64 packed | stim | 60 | 32 | 0.0 | 2.0 | yes |
| rot-d11-p0.01 measure_sample 65536 default | stim | 241 | 141 | 181.2 | 111.2 | no |
| rot-d11-p0.01 measure_sample 65536 packed | stim | 83 | 67 | 23.0 | 37.4 | yes |
| rot-d11-p0.01 one_shot | stim | 60 | 32 | 2.0 | 0.0 | no |
| rot-d11-p0.01 one_shot_again | stim | 60 | 32 | 2.0 | 2.0 | yes |
| rot-d11 build | stim | 48 | 32 | 0.0 | 2.0 | yes |
| rot-d11 build | xtim | 48 | 36 | 0.0 | 4.0 | yes |
| rot-d11 decode 1048576 | pymatching | 4653 | 4672 | 4582.7 | 4592.4 | yes |
| rot-d11 decoder_setup | pymatching | 101 | 88 | 0.0 | 8.0 | yes |
| rot-d11 dem | stim | 66 | 36 | 0.0 | 6.0 | yes |
| rot-d11 dem | xtim | 66 | 46 | 0.0 | 11.9 | yes |
| rot-d11 dem_first 1 packed | stim | 66 | 41 | 0.0 | 11.3 | yes |
| rot-d11 dem_first 1 packed | xtim | 66 | 48 | 0.0 | 11.9 | yes |
| rot-d11 dem_first 1024 packed | stim | 66 | 42 | 0.0 | 12.1 | yes |
| rot-d11 dem_first 1024 packed | xtim | 66 | 48 | 0.0 | 11.9 | yes |
| rot-d11 dem_first 65536 packed | xtim | 75 | 60 | 8.8 | 23.8 | yes |
| rot-d11 dem_sample 1 default | stim | 66 | 40 | 0.0 | 10.1 | yes |
| rot-d11 dem_sample 1 packed | stim | 66 | 40 | 0.0 | 10.4 | yes |
| rot-d11 dem_sample 1 packed | xtim | 66 | 48 | 0.0 | 11.9 | yes |
| rot-d11 dem_sample 1024 default | stim | 66 | 40 | 0.0 | 10.0 | yes |
| rot-d11 dem_sample 1024 packed | stim | 66 | 40 | 0.0 | 9.8 | yes |
| rot-d11 dem_sample 1024 packed | xtim | 66 | 48 | 0.0 | 11.9 | yes |
| rot-d11 dem_sample 1048576 packed | xtim | 232 | 215 | 165.8 | 178.7 | yes |
| rot-d11 dem_sample 64 default | stim | 66 | 40 | 0.0 | 10.0 | yes |
| rot-d11 dem_sample 64 packed | stim | 66 | 40 | 0.0 | 10.4 | yes |
| rot-d11 dem_sample 64 packed | xtim | 66 | 48 | 0.0 | 12.0 | yes |
| rot-d11 dem_sample 65536 packed | xtim | 75 | 60 | 9.4 | 24.0 | yes |
| rot-d11 dem_setup | stim | 66 | 42 | 0.0 | 12.0 | yes |
| rot-d11 dem_setup | xtim | 66 | 50 | 0.0 | 13.9 | yes |
| rot-d11 frame_first 1 packed | stim | 60 | 32 | 0.0 | 2.0 | yes |
| rot-d11 frame_first 1024 packed | stim | 60 | 32 | 0.0 | 2.0 | yes |
| rot-d11 frame_first 65536 packed | xtim | 70 | 73 | 10.4 | 36.5 | yes |
| rot-d11 frame_sample 1 default | stim | 60 | 32 | 0.0 | 2.0 | yes |
| rot-d11 frame_sample 1 packed | stim | 60 | 32 | 0.0 | 2.0 | yes |
| rot-d11 frame_sample 1024 default | stim | 60 | 32 | 0.0 | 2.0 | yes |
| rot-d11 frame_sample 1024 packed | stim | 60 | 32 | 0.0 | 2.0 | yes |
| rot-d11 frame_sample 1048576 packed | xtim | 226 | 228 | 166.1 | 192.4 | yes |
| rot-d11 frame_sample 64 default | stim | 60 | 32 | 0.0 | 2.0 | yes |
| rot-d11 frame_sample 64 packed | stim | 60 | 32 | 0.0 | 2.0 | yes |
| rot-d11 frame_setup | stim | 60 | 32 | 0.0 | 2.0 | yes |
| rot-d11 measure_sample 1 default | stim | 60 | 32 | 0.0 | 2.0 | yes |
| rot-d11 measure_sample 1 packed | stim | 60 | 32 | 0.0 | 2.0 | yes |
| rot-d11 measure_sample 1024 default | stim | 62 | 32 | 2.4 | 2.0 | yes |
| rot-d11 measure_sample 1024 packed | stim | 60 | 32 | 0.0 | 2.0 | yes |
| rot-d11 measure_sample 1048576 default | stim | 2943 | 1808 | 2883.1 | 1777.7 | no |
| rot-d11 measure_sample 64 default | stim | 60 | 32 | 0.0 | 2.0 | yes |
| rot-d11 measure_sample 64 packed | stim | 60 | 32 | 0.0 | 2.0 | yes |
| rot-d11 measure_sample 65536 default | stim | 240 | 142 | 180.1 | 112.4 | no |
| rot-d11 measure_sample 65536 packed | stim | 82 | 67 | 22.5 | 36.5 | yes |
| rot-d11 one_shot | stim | 60 | 32 | 0.0 | 0.0 | yes |
| rot-d11 one_shot_again | stim | 60 | 32 | 2.0 | 2.0 | yes |
| rot-d21 build | stim | 50 | 40 | 2.0 | 10.0 | yes |
| rot-d21 decode 65536 | pymatching | 2293 | 2313 | 2225.0 | 2232.6 | yes |
| rot-d21 dem | stim | 115 | 94 | 50.8 | 63.6 | yes |
| rot-d21 dem_first 1 packed | stim | 115 | 117 | 49.5 | 87.3 | yes |
| rot-d21 dem_first 1024 packed | stim | 117 | 119 | 51.1 | 88.8 | yes |
| rot-d21 dem_first 65536 packed | xtim | 184 | 178 | 118.1 | 142.0 | yes |
| rot-d21 dem_sample 1 default | stim | 116 | 106 | 50.1 | 76.0 | yes |
| rot-d21 dem_sample 1 packed | stim | 117 | 108 | 51.0 | 78.3 | yes |
| rot-d21 dem_sample 1024 default | stim | 121 | 106 | 54.8 | 75.6 | yes |
| rot-d21 dem_sample 1024 packed | stim | 117 | 107 | 50.7 | 77.1 | yes |
| rot-d21 dem_sample 1048576 packed | xtim | 1269 | 1285 | 1203.5 | 1248.7 | yes |
| rot-d21 dem_sample 64 default | stim | 117 | 107 | 50.7 | 77.1 | yes |
| rot-d21 dem_sample 64 packed | stim | 118 | 107 | 53.7 | 77.3 | yes |
| rot-d21 dem_setup | stim | 117 | 117 | 51.4 | 87.4 | yes |
| rot-d21 frame_first 1 packed | stim | 60 | 40 | 0.0 | 10.0 | yes |
| rot-d21 frame_first 1024 packed | stim | 60 | 46 | 0.0 | 16.0 | yes |
| rot-d21 frame_sample 1 default | stim | 60 | 40 | 0.0 | 10.0 | yes |
| rot-d21 frame_sample 1 packed | stim | 60 | 40 | 0.0 | 10.0 | yes |
| rot-d21 frame_sample 1024 default | stim | 69 | 52 | 8.7 | 22.2 | yes |
| rot-d21 frame_sample 1024 packed | stim | 60 | 44 | 0.0 | 14.0 | yes |
| rot-d21 frame_sample 64 default | stim | 60 | 40 | 0.0 | 10.0 | yes |
| rot-d21 frame_sample 64 packed | stim | 60 | 40 | 0.0 | 10.0 | yes |
| rot-d21 frame_setup | stim | 60 | 42 | 0.0 | 12.0 | yes |
| rot-d21 measure_sample 1 default | stim | 60 | 42 | 0.0 | 12.0 | yes |
| rot-d21 measure_sample 1 packed | stim | 60 | 42 | 0.0 | 12.0 | yes |
| rot-d21 measure_sample 1024 default | stim | 83 | 51 | 23.2 | 20.9 | no |
| rot-d21 measure_sample 1024 packed | stim | 65 | 42 | 4.5 | 12.0 | yes |
| rot-d21 measure_sample 64 default | stim | 60 | 42 | 0.0 | 12.0 | yes |
| rot-d21 measure_sample 64 packed | stim | 60 | 42 | 0.0 | 12.0 | yes |
| rot-d21 measure_sample 65536 default | stim | 1276 | 751 | 1215.7 | 720.9 | no |
| rot-d21 measure_sample 65536 packed | stim | 216 | 221 | 156.0 | 191.1 | yes |
| rot-d21 one_shot | stim | 62 | 42 | 2.0 | 12.0 | yes |
| rot-d21 one_shot_again | stim | 62 | 42 | 4.0 | 10.0 | yes |
| rot-d3-r5000 build | stim | 100 | 99 | 52.0 | 69.5 | yes |
| rot-d3-r5000 decode 1 | pymatching | 478 | 523 | 407.8 | 441.8 | yes |
| rot-d3-r5000 decode 1024 | pymatching | 477 | 487 | 407.4 | 404.9 | yes |
| rot-d3-r5000 dem | stim | 307 | 247 | 242.8 | 217.4 | no |
| rot-d3-r5000 dem_first 1 packed | stim | 304 | 298 | 238.3 | 268.1 | yes |
| rot-d3-r5000 dem_first 1024 packed | stim | 307 | 299 | 241.2 | 268.7 | yes |
| rot-d3-r5000 dem_sample 1 default | stim | 306 | 289 | 240.0 | 258.6 | yes |
| rot-d3-r5000 dem_sample 1 packed | stim | 307 | 289 | 241.2 | 259.2 | yes |
| rot-d3-r5000 dem_sample 1024 default | stim | 309 | 288 | 243.5 | 257.6 | yes |
| rot-d3-r5000 dem_sample 1024 packed | stim | 307 | 288 | 240.7 | 257.8 | yes |
| rot-d3-r5000 dem_sample 64 default | stim | 308 | 289 | 242.5 | 259.4 | yes |
| rot-d3-r5000 dem_sample 64 packed | stim | 309 | 289 | 243.3 | 258.7 | yes |
| rot-d3-r5000 dem_setup | stim | 305 | 296 | 239.2 | 265.9 | yes |
| rot-d3-r5000 frame_first 1 packed | stim | 111 | 98 | 51.5 | 68.0 | yes |
| rot-d3-r5000 frame_first 1024 packed | stim | 132 | 102 | 72.4 | 71.8 | yes |
| rot-d3-r5000 frame_sample 1 default | stim | 110 | 100 | 50.0 | 69.7 | yes |
| rot-d3-r5000 frame_sample 1 packed | stim | 110 | 98 | 50.0 | 68.5 | yes |
| rot-d3-r5000 frame_sample 1024 default | stim | 150 | 134 | 90.5 | 104.2 | yes |
| rot-d3-r5000 frame_sample 1024 packed | stim | 114 | 98 | 54.4 | 68.0 | yes |
| rot-d3-r5000 frame_sample 64 default | stim | 110 | 98 | 50.0 | 68.0 | yes |
| rot-d3-r5000 frame_sample 64 packed | stim | 109 | 100 | 49.4 | 70.3 | yes |
| rot-d3-r5000 frame_setup | stim | 114 | 98 | 53.7 | 68.0 | yes |
| rot-d3-r5000 loop_dem | stim | 276 | 138 | 210.4 | 108.0 | no |
| rot-d3-r5000 measure_sample 1 default | stim | 109 | 112 | 49.4 | 81.5 | yes |
| rot-d3-r5000 measure_sample 1 packed | stim | 110 | 112 | 50.2 | 82.2 | yes |
| rot-d3-r5000 measure_sample 1024 default | stim | 207 | 120 | 147.3 | 89.9 | no |
| rot-d3-r5000 measure_sample 1024 packed | stim | 133 | 113 | 72.8 | 82.7 | yes |
| rot-d3-r5000 measure_sample 64 default | stim | 115 | 112 | 55.1 | 82.4 | yes |
| rot-d3-r5000 measure_sample 64 packed | stim | 110 | 113 | 49.9 | 82.6 | yes |
| rot-d3-r5000 one_shot | stim | 128 | 118 | 68.0 | 86.0 | yes |
| rot-d3-r5000 one_shot_again | stim | 128 | 118 | 68.0 | 88.0 | yes |
| rot-d3-r5000 read | stim | 150 | 138 | 100.0 | 108.0 | yes |
| rot-d3 build | stim | 48 | 30 | 0.0 | 0.0 | yes |
| rot-d3 build | xtim | 48 | 32 | 0.0 | 0.0 | yes |
| rot-d3 decoder_setup | pymatching | 102 | 80 | 0.0 | 0.0 | yes |
| rot-d3 dem | stim | 64 | 30 | 0.0 | 0.0 | yes |
| rot-d3 dem | xtim | 64 | 36 | 0.0 | 2.0 | yes |
| rot-d3 dem_first 1 packed | stim | 66 | 30 | 0.0 | 0.0 | yes |
| rot-d3 dem_first 1 packed | xtim | 66 | 36 | 0.0 | 0.0 | yes |
| rot-d3 dem_first 1024 packed | stim | 66 | 30 | 0.0 | 0.0 | yes |
| rot-d3 dem_first 1024 packed | xtim | 66 | 36 | 0.0 | 0.0 | yes |
| rot-d3 dem_first 65536 packed | stim | 66 | 34 | 0.0 | 4.0 | yes |
| rot-d3 dem_first 65536 packed | xtim | 66 | 36 | 0.0 | 0.0 | yes |
| rot-d3 dem_sample 1 default | stim | 66 | 30 | 0.0 | 0.0 | yes |
| rot-d3 dem_sample 1 packed | stim | 66 | 30 | 0.0 | 0.0 | yes |
| rot-d3 dem_sample 1 packed | xtim | 66 | 36 | 0.0 | 0.0 | yes |
| rot-d3 dem_sample 1024 default | stim | 66 | 30 | 0.0 | 0.0 | yes |
| rot-d3 dem_sample 1024 packed | stim | 66 | 30 | 0.0 | 0.0 | yes |
| rot-d3 dem_sample 1024 packed | xtim | 66 | 36 | 0.0 | 0.0 | yes |
| rot-d3 dem_sample 1048576 packed | xtim | 68 | 40 | 2.0 | 4.0 | yes |
| rot-d3 dem_sample 64 default | stim | 66 | 30 | 0.0 | 0.0 | yes |
| rot-d3 dem_sample 64 packed | stim | 66 | 30 | 0.0 | 0.0 | yes |
| rot-d3 dem_sample 64 packed | xtim | 66 | 36 | 0.0 | 0.0 | yes |
| rot-d3 dem_sample 65536 default | stim | 66 | 36 | 0.0 | 6.0 | yes |
| rot-d3 dem_sample 65536 packed | stim | 66 | 34 | 0.0 | 4.0 | yes |
| rot-d3 dem_sample 65536 packed | xtim | 66 | 36 | 0.0 | 0.0 | yes |
| rot-d3 dem_setup | stim | 66 | 30 | 0.0 | 0.0 | yes |
| rot-d3 dem_setup | xtim | 66 | 36 | 0.0 | 0.0 | yes |
| rot-d3 frame_first 1 packed | stim | 60 | 30 | 0.0 | 0.0 | yes |
| rot-d3 frame_first 1 packed | xtim | 60 | 36 | 0.0 | 0.0 | yes |
| rot-d3 frame_first 1024 packed | stim | 60 | 30 | 0.0 | 0.0 | yes |
| rot-d3 frame_first 1024 packed | xtim | 60 | 36 | 0.0 | 0.0 | yes |
| rot-d3 frame_first 65536 packed | stim | 60 | 36 | 0.0 | 6.0 | yes |
| rot-d3 frame_first 65536 packed | xtim | 60 | 36 | 0.0 | 0.0 | yes |
| rot-d3 frame_sample 1 default | stim | 60 | 30 | 0.0 | 0.0 | yes |
| rot-d3 frame_sample 1 packed | stim | 60 | 30 | 0.0 | 0.0 | yes |
| rot-d3 frame_sample 1 packed | xtim | 60 | 36 | 0.0 | 0.0 | yes |
| rot-d3 frame_sample 1024 default | stim | 60 | 30 | 0.0 | 0.0 | yes |
| rot-d3 frame_sample 1024 packed | stim | 60 | 30 | 0.0 | 0.0 | yes |
| rot-d3 frame_sample 1024 packed | xtim | 60 | 36 | 0.0 | 0.0 | yes |
| rot-d3 frame_sample 1048576 packed | xtim | 62 | 41 | 2.2 | 5.3 | yes |
| rot-d3 frame_sample 64 default | stim | 60 | 30 | 0.0 | 0.0 | yes |
| rot-d3 frame_sample 64 packed | stim | 60 | 30 | 0.0 | 0.0 | yes |
| rot-d3 frame_sample 64 packed | xtim | 60 | 36 | 0.0 | 0.0 | yes |
| rot-d3 frame_sample 65536 default | stim | 60 | 38 | 0.0 | 8.0 | yes |
| rot-d3 frame_sample 65536 packed | stim | 60 | 36 | 0.0 | 6.0 | yes |
| rot-d3 frame_sample 65536 packed | xtim | 60 | 36 | 0.0 | 0.0 | yes |
| rot-d3 frame_setup | stim | 60 | 30 | 0.0 | 0.0 | yes |
| rot-d3 frame_setup | xtim | 60 | 36 | 0.0 | 0.0 | yes |
| rot-d3 measure_sample 1 default | stim | 60 | 30 | 0.0 | 0.0 | yes |
| rot-d3 measure_sample 1 packed | stim | 60 | 30 | 0.0 | 0.0 | yes |
| rot-d3 measure_sample 1024 default | stim | 60 | 30 | 0.0 | 0.0 | yes |
| rot-d3 measure_sample 1024 packed | stim | 60 | 30 | 0.0 | 0.0 | yes |
| rot-d3 measure_sample 1048576 default | stim | 126 | 95 | 66.3 | 64.6 | yes |
| rot-d3 measure_sample 64 default | stim | 60 | 30 | 0.0 | 0.0 | yes |
| rot-d3 measure_sample 64 packed | stim | 60 | 30 | 0.0 | 0.0 | yes |
| rot-d3 measure_sample 65536 default | stim | 64 | 34 | 4.2 | 4.0 | yes |
| rot-d3 measure_sample 65536 packed | stim | 60 | 34 | 0.0 | 4.0 | yes |
| rot-d3 one_shot | stim | 58 | 32 | 0.0 | 0.0 | yes |
| rot-d3 one_shot_again | stim | 60 | 30 | 0.0 | 0.0 | yes |
| rot-d5-r1000 build | stim | 68 | 57 | 20.0 | 26.6 | yes |
| rot-d5-r1000 decode 1 | pymatching | 373 | 382 | 305.6 | 299.7 | yes |
| rot-d5-r1000 decode 1024 | pymatching | 373 | 382 | 302.6 | 300.2 | yes |
| rot-d5-r1000 decode 64 | pymatching | 355 | 359 | 285.5 | 277.1 | yes |
| rot-d5-r1000 decode 65536 | pymatching | 5172 | 5175 | 5103.7 | 5093.4 | yes |
| rot-d5-r1000 dem | stim | 224 | 163 | 160.0 | 132.6 | no |
| rot-d5-r1000 dem_first 1 packed | stim | 225 | 233 | 159.5 | 202.9 | yes |
| rot-d5-r1000 dem_first 1024 packed | stim | 226 | 232 | 159.6 | 201.9 | yes |
| rot-d5-r1000 dem_first 65536 packed | xtim | 379 | 366 | 313.1 | 329.7 | yes |
| rot-d5-r1000 dem_sample 1 default | stim | 225 | 195 | 158.6 | 164.7 | yes |
| rot-d5-r1000 dem_sample 1 packed | stim | 225 | 194 | 159.3 | 164.4 | yes |
| rot-d5-r1000 dem_sample 1024 default | stim | 224 | 196 | 158.5 | 165.5 | yes |
| rot-d5-r1000 dem_sample 1024 packed | stim | 224 | 195 | 158.3 | 165.2 | yes |
| rot-d5-r1000 dem_sample 64 default | stim | 224 | 196 | 157.9 | 165.5 | yes |
| rot-d5-r1000 dem_sample 64 packed | stim | 224 | 196 | 158.1 | 165.7 | yes |
| rot-d5-r1000 dem_sample 65536 packed | xtim | 376 | 376 | 309.8 | 339.8 | yes |
| rot-d5-r1000 dem_setup | stim | 226 | 218 | 160.2 | 188.3 | yes |
| rot-d5-r1000 frame_first 1 packed | stim | 74 | 58 | 14.0 | 27.7 | yes |
| rot-d5-r1000 frame_first 1024 packed | stim | 86 | 69 | 25.9 | 39.0 | yes |
| rot-d5-r1000 frame_sample 1 default | stim | 74 | 64 | 14.0 | 33.7 | yes |
| rot-d5-r1000 frame_sample 1 packed | stim | 74 | 63 | 14.0 | 33.3 | yes |
| rot-d5-r1000 frame_sample 1024 default | stim | 102 | 80 | 42.4 | 50.2 | yes |
| rot-d5-r1000 frame_sample 1024 packed | stim | 83 | 62 | 23.0 | 31.9 | yes |
| rot-d5-r1000 frame_sample 64 default | stim | 74 | 62 | 14.0 | 32.1 | yes |
| rot-d5-r1000 frame_sample 64 packed | stim | 74 | 61 | 14.0 | 31.5 | yes |
| rot-d5-r1000 frame_setup | stim | 78 | 58 | 17.6 | 27.7 | yes |
| rot-d5-r1000 loop_dem | stim | 215 | 74 | 149.1 | 43.8 | no |
| rot-d5-r1000 measure_sample 1 default | stim | 76 | 66 | 16.0 | 35.8 | yes |
| rot-d5-r1000 measure_sample 1 packed | stim | 76 | 66 | 16.1 | 36.1 | yes |
| rot-d5-r1000 measure_sample 1024 default | stim | 138 | 82 | 77.9 | 51.6 | no |
| rot-d5-r1000 measure_sample 1024 packed | stim | 93 | 65 | 33.1 | 35.5 | yes |
| rot-d5-r1000 measure_sample 64 default | stim | 84 | 65 | 23.7 | 35.1 | yes |
| rot-d5-r1000 measure_sample 64 packed | stim | 81 | 66 | 21.1 | 36.5 | yes |
| rot-d5-r1000 measure_sample 65536 default | stim | 3095 | 1813 | 3035.2 | 1782.6 | no |
| rot-d5-r1000 one_shot | stim | 84 | 68 | 24.0 | 36.5 | yes |
| rot-d5-r1000 one_shot_again | stim | 84 | 68 | 24.0 | 38.4 | yes |
| rot-d5-r1000 read | stim | 86 | 74 | 36.0 | 43.7 | yes |
| rot-d5 build | stim | 48 | 30 | 0.0 | 0.0 | yes |
| rot-d5 build | xtim | 48 | 32 | 0.0 | 0.0 | yes |
| rot-d5 decode 1048576 | pymatching | 441 | 457 | 373.5 | 375.0 | yes |
| rot-d5 decoder_setup | pymatching | 102 | 82 | 0.0 | 0.0 | yes |
| rot-d5 dem | stim | 64 | 30 | 0.0 | 0.0 | yes |
| rot-d5 dem | xtim | 64 | 34 | 0.0 | 0.0 | yes |
| rot-d5 dem_first 1 packed | stim | 66 | 30 | 0.0 | 0.0 | yes |
| rot-d5 dem_first 1 packed | xtim | 66 | 36 | 0.0 | 0.0 | yes |
| rot-d5 dem_first 1024 packed | stim | 66 | 30 | 0.0 | 0.0 | yes |
| rot-d5 dem_first 1024 packed | xtim | 66 | 36 | 0.0 | 0.0 | yes |
| rot-d5 dem_first 65536 packed | stim | 66 | 47 | 0.0 | 17.3 | yes |
| rot-d5 dem_first 65536 packed | xtim | 66 | 38 | 0.0 | 2.0 | yes |
| rot-d5 dem_sample 1 default | stim | 66 | 30 | 0.0 | 0.0 | yes |
| rot-d5 dem_sample 1 packed | stim | 66 | 30 | 0.0 | 0.0 | yes |
| rot-d5 dem_sample 1 packed | xtim | 66 | 36 | 0.0 | 0.0 | yes |
| rot-d5 dem_sample 1024 default | stim | 66 | 30 | 0.0 | 0.0 | yes |
| rot-d5 dem_sample 1024 packed | stim | 66 | 30 | 0.0 | 0.0 | yes |
| rot-d5 dem_sample 1024 packed | xtim | 66 | 36 | 0.0 | 0.0 | yes |
| rot-d5 dem_sample 1048576 packed | xtim | 79 | 53 | 13.2 | 16.7 | yes |
| rot-d5 dem_sample 64 default | stim | 66 | 30 | 0.0 | 0.0 | yes |
| rot-d5 dem_sample 64 packed | stim | 66 | 30 | 0.0 | 0.0 | yes |
| rot-d5 dem_sample 64 packed | xtim | 66 | 36 | 0.0 | 0.0 | yes |
| rot-d5 dem_sample 65536 default | stim | 71 | 54 | 4.9 | 23.6 | yes |
| rot-d5 dem_sample 65536 packed | stim | 66 | 47 | 0.0 | 17.3 | yes |
| rot-d5 dem_sample 65536 packed | xtim | 66 | 38 | 0.0 | 2.0 | yes |
| rot-d5 dem_setup | stim | 66 | 30 | 0.0 | 0.0 | yes |
| rot-d5 dem_setup | xtim | 66 | 36 | 0.0 | 0.0 | yes |
| rot-d5 frame_first 1 packed | stim | 60 | 30 | 0.0 | 0.0 | yes |
| rot-d5 frame_first 1 packed | xtim | 60 | 38 | 0.0 | 2.0 | yes |
| rot-d5 frame_first 1024 packed | stim | 60 | 30 | 0.0 | 0.0 | yes |
| rot-d5 frame_first 1024 packed | xtim | 60 | 38 | 0.0 | 2.0 | yes |
| rot-d5 frame_first 65536 packed | stim | 60 | 39 | 0.0 | 8.8 | yes |
| rot-d5 frame_first 65536 packed | xtim | 60 | 38 | 0.0 | 2.0 | yes |
| rot-d5 frame_sample 1 default | stim | 60 | 30 | 0.0 | 0.0 | yes |
| rot-d5 frame_sample 1 packed | stim | 60 | 30 | 0.0 | 0.0 | yes |
| rot-d5 frame_sample 1 packed | xtim | 60 | 38 | 0.0 | 2.0 | yes |
| rot-d5 frame_sample 1024 default | stim | 60 | 30 | 0.0 | 0.0 | yes |
| rot-d5 frame_sample 1024 packed | stim | 60 | 30 | 0.0 | 0.0 | yes |
| rot-d5 frame_sample 1024 packed | xtim | 60 | 38 | 0.0 | 2.0 | yes |
| rot-d5 frame_sample 1048576 packed | xtim | 74 | 55 | 13.8 | 18.6 | yes |
| rot-d5 frame_sample 64 default | stim | 60 | 30 | 0.0 | 0.0 | yes |
| rot-d5 frame_sample 64 packed | stim | 60 | 30 | 0.0 | 0.0 | yes |
| rot-d5 frame_sample 64 packed | xtim | 60 | 38 | 0.0 | 2.0 | yes |
| rot-d5 frame_sample 65536 default | stim | 66 | 45 | 6.4 | 15.1 | yes |
| rot-d5 frame_sample 65536 packed | stim | 60 | 38 | 0.0 | 8.0 | yes |
| rot-d5 frame_sample 65536 packed | xtim | 60 | 38 | 0.0 | 2.0 | yes |
| rot-d5 frame_setup | stim | 60 | 30 | 0.0 | 0.0 | yes |
| rot-d5 frame_setup | xtim | 60 | 38 | 0.0 | 2.0 | yes |
| rot-d5 measure_sample 1 default | stim | 60 | 30 | 0.0 | 0.0 | yes |
| rot-d5 measure_sample 1 packed | stim | 60 | 30 | 0.0 | 0.0 | yes |
| rot-d5 measure_sample 1024 default | stim | 60 | 30 | 0.0 | 0.0 | yes |
| rot-d5 measure_sample 1024 packed | stim | 60 | 30 | 0.0 | 0.0 | yes |
| rot-d5 measure_sample 1048576 default | stim | 350 | 223 | 290.4 | 193.3 | no |
| rot-d5 measure_sample 64 default | stim | 60 | 30 | 0.0 | 0.0 | yes |
| rot-d5 measure_sample 64 packed | stim | 60 | 30 | 0.0 | 0.0 | yes |
| rot-d5 measure_sample 65536 default | stim | 79 | 43 | 18.7 | 12.9 | no |
| rot-d5 measure_sample 65536 packed | stim | 62 | 38 | 2.0 | 8.0 | yes |
| rot-d5 one_shot | stim | 60 | 32 | 0.0 | 0.0 | yes |
| rot-d5 one_shot_again | stim | 60 | 30 | 0.0 | 0.0 | yes |
