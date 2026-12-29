# Peak memory of the cells not won, total and what the cell adds (MiB)

d is what the cell's input and call add after everything they load is loaded. "Only loading" says that sdim's d is not above the other's by more than 3 % of the other's total.

- pymatching: 14 of 15 cells not won come only from what is loaded
- stim: 333 of 360 cells not won come only from what is loaded
- xtim: 147 of 147 cells not won come only from what is loaded

In the measure_sample and one_shot rows the outputs are not equal. sdim returns a column for every RESET as well as for every M, where Stim returns one for every M only (rot-d21: 19,362 columns against 9,681 from measure_sample). QuickQudits also returns one per M, on the circuit checked (fresh-rot-d5). xtim has no rows for these steps. Time and memory of these rows compare unequal outputs. `wins.py --reference sdim_measured` compares equal columns.

| cell | against | sdim total | other total | sdim d | other d | only loading |
|---|---|---:|---:|---:|---:|---|
| fresh-rot-d11 build | stim | 48 | 32 | 0.0 | 2.0 | yes |
| fresh-rot-d11 build | xtim | 48 | 36 | 0.0 | 4.0 | yes |
| fresh-rot-d11 frame_first 1 packed | stim | 61 | 32 | 0.0 | 2.0 | yes |
| fresh-rot-d11 frame_first 1 packed | xtim | 61 | 60 | 0.0 | 24.0 | yes |
| fresh-rot-d11 frame_first 1024 packed | stim | 61 | 32 | 0.0 | 2.0 | yes |
| fresh-rot-d11 frame_first 1024 packed | xtim | 61 | 60 | 0.0 | 24.0 | yes |
| fresh-rot-d11 frame_first 65536 packed | xtim | 71 | 66 | 9.2 | 30.0 | yes |
| fresh-rot-d11 frame_sample 1 default | stim | 61 | 32 | 0.0 | 2.0 | yes |
| fresh-rot-d11 frame_sample 1 packed | stim | 62 | 32 | 0.0 | 2.0 | yes |
| fresh-rot-d11 frame_sample 1 packed | xtim | 62 | 60 | 0.0 | 24.0 | yes |
| fresh-rot-d11 frame_sample 1024 default | stim | 61 | 32 | 0.0 | 2.0 | yes |
| fresh-rot-d11 frame_sample 1024 packed | stim | 61 | 32 | 0.0 | 2.0 | yes |
| fresh-rot-d11 frame_sample 1024 packed | xtim | 61 | 60 | 0.0 | 24.0 | yes |
| fresh-rot-d11 frame_sample 1048576 packed | xtim | 228 | 221 | 167.0 | 184.6 | yes |
| fresh-rot-d11 frame_sample 64 default | stim | 61 | 32 | 0.0 | 2.0 | yes |
| fresh-rot-d11 frame_sample 64 packed | stim | 61 | 32 | 0.0 | 2.0 | yes |
| fresh-rot-d11 frame_sample 64 packed | xtim | 61 | 60 | 0.0 | 24.0 | yes |
| fresh-rot-d11 frame_sample 65536 packed | xtim | 70 | 66 | 8.4 | 30.4 | yes |
| fresh-rot-d11 frame_setup | stim | 62 | 32 | 0.0 | 2.0 | yes |
| fresh-rot-d11 frame_setup | xtim | 62 | 60 | 0.0 | 24.0 | yes |
| fresh-rot-d11 measure_sample 1 default | stim | 61 | 32 | 0.0 | 2.0 | yes |
| fresh-rot-d11 measure_sample 1 packed | stim | 61 | 32 | 0.0 | 2.0 | yes |
| fresh-rot-d11 measure_sample 1024 default | stim | 63 | 32 | 2.0 | 2.0 | yes |
| fresh-rot-d11 measure_sample 1024 packed | stim | 61 | 32 | 0.0 | 2.0 | yes |
| fresh-rot-d11 measure_sample 1048576 default | stim | 2944 | 1807 | 2882.6 | 1777.4 | no |
| fresh-rot-d11 measure_sample 64 default | stim | 62 | 32 | 0.0 | 2.0 | yes |
| fresh-rot-d11 measure_sample 64 packed | stim | 62 | 32 | 0.0 | 2.0 | yes |
| fresh-rot-d11 measure_sample 65536 default | stim | 242 | 143 | 180.7 | 113.2 | no |
| fresh-rot-d11 measure_sample 65536 packed | stim | 83 | 88 | 21.6 | 57.8 | yes |
| fresh-rot-d11 one_shot | stim | 61 | 32 | 2.0 | 0.0 | no |
| fresh-rot-d11 one_shot_again | stim | 62 | 32 | 0.0 | 2.0 | yes |
| fresh-rot-d5 build | stim | 48 | 30 | 0.0 | 0.0 | yes |
| fresh-rot-d5 build | xtim | 48 | 32 | 0.0 | 0.0 | yes |
| fresh-rot-d5 frame_first 1 packed | stim | 62 | 30 | 0.0 | 0.0 | yes |
| fresh-rot-d5 frame_first 1 packed | xtim | 62 | 38 | 0.0 | 2.0 | yes |
| fresh-rot-d5 frame_first 1024 packed | stim | 62 | 30 | 0.0 | 0.0 | yes |
| fresh-rot-d5 frame_first 1024 packed | xtim | 62 | 38 | 0.0 | 2.0 | yes |
| fresh-rot-d5 frame_first 65536 packed | stim | 61 | 40 | 0.0 | 10.0 | yes |
| fresh-rot-d5 frame_first 65536 packed | xtim | 61 | 38 | 0.0 | 2.0 | yes |
| fresh-rot-d5 frame_sample 1 default | stim | 62 | 30 | 0.0 | 0.0 | yes |
| fresh-rot-d5 frame_sample 1 packed | stim | 61 | 30 | 0.0 | 0.0 | yes |
| fresh-rot-d5 frame_sample 1 packed | xtim | 61 | 38 | 0.0 | 2.0 | yes |
| fresh-rot-d5 frame_sample 1024 default | stim | 61 | 30 | 0.0 | 0.0 | yes |
| fresh-rot-d5 frame_sample 1024 packed | stim | 61 | 30 | 0.0 | 0.0 | yes |
| fresh-rot-d5 frame_sample 1024 packed | xtim | 61 | 38 | 0.0 | 2.0 | yes |
| fresh-rot-d5 frame_sample 1048576 packed | xtim | 76 | 54 | 14.5 | 17.5 | yes |
| fresh-rot-d5 frame_sample 64 default | stim | 61 | 30 | 0.0 | 0.0 | yes |
| fresh-rot-d5 frame_sample 64 packed | stim | 61 | 30 | 0.0 | 0.0 | yes |
| fresh-rot-d5 frame_sample 64 packed | xtim | 61 | 38 | 0.0 | 2.0 | yes |
| fresh-rot-d5 frame_sample 65536 default | stim | 67 | 48 | 5.4 | 17.6 | yes |
| fresh-rot-d5 frame_sample 65536 packed | stim | 62 | 40 | 0.0 | 10.0 | yes |
| fresh-rot-d5 frame_sample 65536 packed | xtim | 62 | 38 | 0.0 | 2.0 | yes |
| fresh-rot-d5 frame_setup | stim | 62 | 30 | 0.0 | 0.0 | yes |
| fresh-rot-d5 frame_setup | xtim | 62 | 38 | 0.0 | 2.0 | yes |
| fresh-rot-d5 measure_sample 1 default | stim | 61 | 30 | 0.0 | 0.0 | yes |
| fresh-rot-d5 measure_sample 1 packed | stim | 62 | 30 | 0.0 | 0.0 | yes |
| fresh-rot-d5 measure_sample 1024 default | stim | 62 | 30 | 0.0 | 0.0 | yes |
| fresh-rot-d5 measure_sample 1024 packed | stim | 61 | 30 | 0.0 | 0.0 | yes |
| fresh-rot-d5 measure_sample 1048576 default | stim | 352 | 223 | 290.8 | 193.2 | no |
| fresh-rot-d5 measure_sample 64 default | stim | 61 | 30 | 0.0 | 0.0 | yes |
| fresh-rot-d5 measure_sample 64 packed | stim | 61 | 30 | 0.0 | 0.0 | yes |
| fresh-rot-d5 measure_sample 65536 default | stim | 80 | 42 | 18.5 | 12.4 | no |
| fresh-rot-d5 measure_sample 65536 packed | stim | 63 | 40 | 2.0 | 10.0 | yes |
| fresh-rot-d5 one_shot | stim | 61 | 32 | 0.0 | 0.0 | yes |
| fresh-rot-d5 one_shot_again | stim | 61 | 30 | 2.0 | 0.0 | no |
| rep-d81 build | stim | 48 | 36 | 0.0 | 6.0 | yes |
| rep-d81 build | xtim | 48 | 48 | 0.0 | 15.9 | yes |
| rep-d81 decoder_setup | pymatching | 110 | 86 | 6.0 | 4.0 | yes |
| rep-d81 dem | stim | 71 | 40 | 8.0 | 10.0 | yes |
| rep-d81 dem | xtim | 71 | 72 | 8.0 | 37.6 | yes |
| rep-d81 dem_first 1 packed | stim | 74 | 42 | 6.0 | 12.0 | yes |
| rep-d81 dem_first 1 packed | xtim | 74 | 75 | 6.0 | 38.6 | yes |
| rep-d81 dem_first 1024 packed | stim | 74 | 42 | 6.0 | 12.0 | yes |
| rep-d81 dem_first 1024 packed | xtim | 74 | 73 | 6.0 | 37.3 | yes |
| rep-d81 dem_first 65536 packed | xtim | 127 | 119 | 58.6 | 83.0 | yes |
| rep-d81 dem_sample 1 default | stim | 74 | 42 | 6.0 | 12.5 | yes |
| rep-d81 dem_sample 1 packed | stim | 74 | 42 | 6.0 | 12.5 | yes |
| rep-d81 dem_sample 1 packed | xtim | 74 | 74 | 6.0 | 37.6 | yes |
| rep-d81 dem_sample 1024 default | stim | 81 | 48 | 12.7 | 17.8 | yes |
| rep-d81 dem_sample 1024 packed | stim | 74 | 43 | 6.0 | 12.6 | yes |
| rep-d81 dem_sample 1024 packed | xtim | 74 | 74 | 6.0 | 37.9 | yes |
| rep-d81 dem_sample 1048576 packed | xtim | 898 | 888 | 828.1 | 852.4 | yes |
| rep-d81 dem_sample 64 default | stim | 74 | 42 | 6.0 | 12.0 | yes |
| rep-d81 dem_sample 64 packed | stim | 74 | 42 | 6.0 | 12.0 | yes |
| rep-d81 dem_sample 64 packed | xtim | 74 | 73 | 6.0 | 36.9 | yes |
| rep-d81 dem_sample 65536 packed | xtim | 126 | 119 | 58.2 | 83.2 | yes |
| rep-d81 dem_setup | stim | 74 | 42 | 6.0 | 12.0 | yes |
| rep-d81 dem_setup | xtim | 74 | 74 | 6.0 | 38.3 | yes |
| rep-d81 frame_first 1 packed | stim | 62 | 36 | 0.0 | 6.0 | yes |
| rep-d81 frame_first 1024 packed | stim | 61 | 40 | 0.0 | 10.0 | yes |
| rep-d81 frame_sample 1 default | stim | 61 | 36 | 0.0 | 6.0 | yes |
| rep-d81 frame_sample 1 packed | stim | 61 | 36 | 0.0 | 6.0 | yes |
| rep-d81 frame_sample 1024 default | stim | 66 | 43 | 5.1 | 13.3 | yes |
| rep-d81 frame_sample 1024 packed | stim | 61 | 38 | 0.0 | 8.0 | yes |
| rep-d81 frame_sample 64 default | stim | 61 | 36 | 0.0 | 6.0 | yes |
| rep-d81 frame_sample 64 packed | stim | 62 | 36 | 0.0 | 6.0 | yes |
| rep-d81 frame_setup | stim | 61 | 36 | 0.0 | 6.0 | yes |
| rep-d81 measure_sample 1 default | stim | 61 | 36 | 0.0 | 6.0 | yes |
| rep-d81 measure_sample 1 packed | stim | 62 | 36 | 0.0 | 6.0 | yes |
| rep-d81 measure_sample 1024 default | stim | 73 | 43 | 12.0 | 13.0 | yes |
| rep-d81 measure_sample 1024 packed | stim | 61 | 38 | 0.0 | 8.0 | yes |
| rep-d81 measure_sample 64 default | stim | 62 | 36 | 0.0 | 6.0 | yes |
| rep-d81 measure_sample 64 packed | stim | 62 | 36 | 0.0 | 6.0 | yes |
| rep-d81 measure_sample 65536 default | stim | 881 | 511 | 820.4 | 481.1 | no |
| rep-d81 measure_sample 65536 packed | stim | 164 | 153 | 102.5 | 122.6 | yes |
| rep-d81 one_shot | stim | 62 | 38 | 0.0 | 6.0 | yes |
| rep-d81 one_shot_again | stim | 61 | 38 | 2.0 | 6.0 | yes |
| rep-d9 build | stim | 48 | 30 | 0.0 | 0.0 | yes |
| rep-d9 build | xtim | 48 | 32 | 0.0 | 0.0 | yes |
| rep-d9 decoder_setup | pymatching | 104 | 82 | 0.0 | 0.0 | yes |
| rep-d9 dem | stim | 63 | 30 | 0.0 | 0.0 | yes |
| rep-d9 dem | xtim | 63 | 34 | 0.0 | 0.0 | yes |
| rep-d9 dem_first 1 packed | stim | 68 | 30 | 0.0 | 0.0 | yes |
| rep-d9 dem_first 1 packed | xtim | 68 | 36 | 0.0 | 0.0 | yes |
| rep-d9 dem_first 1024 packed | stim | 68 | 30 | 0.0 | 0.0 | yes |
| rep-d9 dem_first 1024 packed | xtim | 68 | 36 | 0.0 | 0.0 | yes |
| rep-d9 dem_first 65536 packed | stim | 68 | 36 | 0.0 | 6.0 | yes |
| rep-d9 dem_first 65536 packed | xtim | 68 | 36 | 0.0 | 0.0 | yes |
| rep-d9 dem_sample 1 default | stim | 68 | 30 | 0.0 | 0.0 | yes |
| rep-d9 dem_sample 1 packed | stim | 68 | 30 | 0.0 | 0.0 | yes |
| rep-d9 dem_sample 1 packed | xtim | 68 | 36 | 0.0 | 0.0 | yes |
| rep-d9 dem_sample 1024 default | stim | 68 | 30 | 0.0 | 0.0 | yes |
| rep-d9 dem_sample 1024 packed | stim | 68 | 30 | 0.0 | 0.0 | yes |
| rep-d9 dem_sample 1024 packed | xtim | 68 | 36 | 0.0 | 0.0 | yes |
| rep-d9 dem_sample 1048576 packed | xtim | 78 | 47 | 8.2 | 10.7 | yes |
| rep-d9 dem_sample 64 default | stim | 68 | 30 | 0.0 | 0.0 | yes |
| rep-d9 dem_sample 64 packed | stim | 68 | 30 | 0.0 | 0.0 | yes |
| rep-d9 dem_sample 64 packed | xtim | 68 | 36 | 0.0 | 0.0 | yes |
| rep-d9 dem_sample 65536 default | stim | 70 | 39 | 2.0 | 9.1 | yes |
| rep-d9 dem_sample 65536 packed | stim | 68 | 36 | 0.0 | 6.0 | yes |
| rep-d9 dem_sample 65536 packed | xtim | 68 | 38 | 0.0 | 2.0 | yes |
| rep-d9 dem_setup | stim | 68 | 30 | 0.0 | 0.0 | yes |
| rep-d9 dem_setup | xtim | 68 | 36 | 0.0 | 0.0 | yes |
| rep-d9 frame_first 1 packed | stim | 61 | 30 | 0.0 | 0.0 | yes |
| rep-d9 frame_first 1 packed | xtim | 61 | 36 | 0.0 | 0.0 | yes |
| rep-d9 frame_first 1024 packed | stim | 62 | 30 | 0.0 | 0.0 | yes |
| rep-d9 frame_first 1024 packed | xtim | 62 | 36 | 0.0 | 0.0 | yes |
| rep-d9 frame_first 65536 packed | stim | 61 | 36 | 0.0 | 6.0 | yes |
| rep-d9 frame_first 65536 packed | xtim | 61 | 38 | 0.0 | 2.0 | yes |
| rep-d9 frame_sample 1 default | stim | 61 | 30 | 0.0 | 0.0 | yes |
| rep-d9 frame_sample 1 packed | stim | 62 | 30 | 0.0 | 0.0 | yes |
| rep-d9 frame_sample 1 packed | xtim | 62 | 36 | 0.0 | 0.0 | yes |
| rep-d9 frame_sample 1024 default | stim | 62 | 30 | 0.0 | 0.0 | yes |
| rep-d9 frame_sample 1024 packed | stim | 61 | 30 | 0.0 | 0.0 | yes |
| rep-d9 frame_sample 1024 packed | xtim | 61 | 36 | 0.0 | 0.0 | yes |
| rep-d9 frame_sample 1048576 packed | xtim | 72 | 48 | 10.5 | 12.1 | yes |
| rep-d9 frame_sample 64 default | stim | 62 | 30 | 0.0 | 0.0 | yes |
| rep-d9 frame_sample 64 packed | stim | 61 | 30 | 0.0 | 0.0 | yes |
| rep-d9 frame_sample 64 packed | xtim | 61 | 36 | 0.0 | 0.0 | yes |
| rep-d9 frame_sample 65536 default | stim | 65 | 40 | 3.4 | 9.8 | yes |
| rep-d9 frame_sample 65536 packed | stim | 61 | 36 | 0.0 | 6.0 | yes |
| rep-d9 frame_sample 65536 packed | xtim | 61 | 38 | 0.0 | 2.0 | yes |
| rep-d9 frame_setup | stim | 61 | 30 | 0.0 | 0.0 | yes |
| rep-d9 frame_setup | xtim | 61 | 36 | 0.0 | 0.0 | yes |
| rep-d9 measure_sample 1 default | stim | 62 | 30 | 0.0 | 0.0 | yes |
| rep-d9 measure_sample 1 packed | stim | 61 | 30 | 0.0 | 0.0 | yes |
| rep-d9 measure_sample 1024 default | stim | 61 | 30 | 0.0 | 0.0 | yes |
| rep-d9 measure_sample 1024 packed | stim | 61 | 30 | 0.0 | 0.0 | yes |
| rep-d9 measure_sample 1048576 default | stim | 223 | 127 | 161.9 | 97.5 | no |
| rep-d9 measure_sample 64 default | stim | 61 | 30 | 0.0 | 0.0 | yes |
| rep-d9 measure_sample 64 packed | stim | 61 | 30 | 0.0 | 0.0 | yes |
| rep-d9 measure_sample 65536 default | stim | 72 | 37 | 9.9 | 7.1 | no |
| rep-d9 measure_sample 65536 packed | stim | 62 | 34 | 0.0 | 4.0 | yes |
| rep-d9 one_shot | stim | 61 | 32 | 0.0 | 0.0 | yes |
| rep-d9 one_shot_again | stim | 59 | 32 | 0.0 | 0.0 | yes |
| rot-d11-biased build | stim | 48 | 32 | 0.0 | 2.0 | yes |
| rot-d11-biased build | xtim | 48 | 36 | 0.0 | 4.0 | yes |
| rot-d11-biased decode 1048576 | pymatching | 3404 | 3418 | 3334.4 | 3336.5 | yes |
| rot-d11-biased decoder_setup | pymatching | 104 | 82 | 0.0 | 0.0 | yes |
| rot-d11-biased dem | stim | 68 | 34 | 0.0 | 4.0 | yes |
| rot-d11-biased dem | xtim | 68 | 48 | 0.0 | 11.9 | yes |
| rot-d11-biased dem_first 1 packed | stim | 68 | 36 | 0.0 | 6.0 | yes |
| rot-d11-biased dem_first 1 packed | xtim | 68 | 48 | 0.0 | 12.0 | yes |
| rot-d11-biased dem_first 1024 packed | stim | 68 | 36 | 0.0 | 6.0 | yes |
| rot-d11-biased dem_first 1024 packed | xtim | 68 | 48 | 0.0 | 12.0 | yes |
| rot-d11-biased dem_first 65536 packed | xtim | 77 | 54 | 9.5 | 18.2 | yes |
| rot-d11-biased dem_sample 1 default | stim | 65 | 36 | 0.0 | 6.0 | yes |
| rot-d11-biased dem_sample 1 packed | stim | 68 | 36 | 0.0 | 6.0 | yes |
| rot-d11-biased dem_sample 1 packed | xtim | 68 | 48 | 0.0 | 12.0 | yes |
| rot-d11-biased dem_sample 1024 default | stim | 68 | 36 | 0.0 | 6.0 | yes |
| rot-d11-biased dem_sample 1024 packed | stim | 66 | 36 | 0.0 | 6.0 | yes |
| rot-d11-biased dem_sample 1024 packed | xtim | 66 | 48 | 0.0 | 12.0 | yes |
| rot-d11-biased dem_sample 1048576 packed | xtim | 234 | 209 | 166.2 | 172.8 | yes |
| rot-d11-biased dem_sample 64 default | stim | 68 | 36 | 0.0 | 6.0 | yes |
| rot-d11-biased dem_sample 64 packed | stim | 65 | 36 | 0.0 | 6.0 | yes |
| rot-d11-biased dem_sample 64 packed | xtim | 65 | 48 | 0.0 | 11.9 | yes |
| rot-d11-biased dem_sample 65536 packed | xtim | 76 | 55 | 8.4 | 18.7 | yes |
| rot-d11-biased dem_setup | stim | 68 | 36 | 0.0 | 6.0 | yes |
| rot-d11-biased dem_setup | xtim | 68 | 48 | 0.0 | 12.0 | yes |
| rot-d11-biased frame_first 1 packed | stim | 61 | 32 | 0.0 | 2.0 | yes |
| rot-d11-biased frame_first 1 packed | xtim | 61 | 58 | 0.0 | 22.0 | yes |
| rot-d11-biased frame_first 1024 packed | stim | 61 | 32 | 0.0 | 2.0 | yes |
| rot-d11-biased frame_first 1024 packed | xtim | 61 | 58 | 0.0 | 22.0 | yes |
| rot-d11-biased frame_first 65536 packed | xtim | 71 | 66 | 9.7 | 30.0 | yes |
| rot-d11-biased frame_sample 1 default | stim | 61 | 32 | 0.0 | 2.0 | yes |
| rot-d11-biased frame_sample 1 packed | stim | 61 | 32 | 0.0 | 2.0 | yes |
| rot-d11-biased frame_sample 1 packed | xtim | 61 | 58 | 0.0 | 22.0 | yes |
| rot-d11-biased frame_sample 1024 default | stim | 61 | 32 | 0.0 | 2.0 | yes |
| rot-d11-biased frame_sample 1024 packed | stim | 61 | 32 | 0.0 | 2.0 | yes |
| rot-d11-biased frame_sample 1024 packed | xtim | 61 | 58 | 0.0 | 22.0 | yes |
| rot-d11-biased frame_sample 1048576 packed | xtim | 228 | 221 | 166.0 | 185.3 | yes |
| rot-d11-biased frame_sample 64 default | stim | 61 | 32 | 0.0 | 2.0 | yes |
| rot-d11-biased frame_sample 64 packed | stim | 62 | 32 | 0.0 | 2.0 | yes |
| rot-d11-biased frame_sample 64 packed | xtim | 62 | 58 | 0.0 | 22.0 | yes |
| rot-d11-biased frame_sample 65536 packed | xtim | 70 | 65 | 9.4 | 28.7 | yes |
| rot-d11-biased frame_setup | stim | 61 | 32 | 0.0 | 2.0 | yes |
| rot-d11-biased frame_setup | xtim | 61 | 58 | 0.0 | 22.0 | yes |
| rot-d11-biased measure_sample 1 default | stim | 63 | 32 | 2.0 | 2.0 | yes |
| rot-d11-biased measure_sample 1 packed | stim | 61 | 32 | 0.0 | 2.0 | yes |
| rot-d11-biased measure_sample 1024 default | stim | 63 | 32 | 2.0 | 2.0 | yes |
| rot-d11-biased measure_sample 1024 packed | stim | 61 | 32 | 0.0 | 2.0 | yes |
| rot-d11-biased measure_sample 1048576 default | stim | 2946 | 1807 | 2884.9 | 1777.4 | no |
| rot-d11-biased measure_sample 64 default | stim | 61 | 32 | 0.0 | 2.0 | yes |
| rot-d11-biased measure_sample 64 packed | stim | 61 | 32 | 0.0 | 2.0 | yes |
| rot-d11-biased measure_sample 65536 default | stim | 243 | 142 | 181.7 | 111.5 | no |
| rot-d11-biased measure_sample 65536 packed | stim | 84 | 67 | 22.7 | 37.1 | yes |
| rot-d11-biased one_shot | stim | 61 | 32 | 2.0 | 2.0 | yes |
| rot-d11-biased one_shot_again | stim | 62 | 32 | 0.0 | 0.0 | yes |
| rot-d11-p0.01 build | stim | 48 | 32 | 0.0 | 2.0 | yes |
| rot-d11-p0.01 build | xtim | 48 | 36 | 0.0 | 4.0 | yes |
| rot-d11-p0.01 decode 1024 | pymatching | 102 | 91 | 31.9 | 9.8 | no |
| rot-d11-p0.01 decoder_setup | pymatching | 104 | 88 | 0.0 | 6.0 | yes |
| rot-d11-p0.01 dem | stim | 68 | 36 | 0.0 | 6.0 | yes |
| rot-d11-p0.01 dem | xtim | 68 | 46 | 0.0 | 11.9 | yes |
| rot-d11-p0.01 dem_first 1 packed | stim | 68 | 40 | 0.0 | 10.0 | yes |
| rot-d11-p0.01 dem_first 1 packed | xtim | 68 | 48 | 0.0 | 11.9 | yes |
| rot-d11-p0.01 dem_first 1024 packed | stim | 68 | 40 | 0.0 | 10.0 | yes |
| rot-d11-p0.01 dem_first 1024 packed | xtim | 68 | 48 | 0.0 | 11.9 | yes |
| rot-d11-p0.01 dem_first 65536 packed | xtim | 76 | 59 | 8.4 | 23.5 | yes |
| rot-d11-p0.01 dem_sample 1 default | stim | 68 | 39 | 0.0 | 9.1 | yes |
| rot-d11-p0.01 dem_sample 1 packed | stim | 68 | 40 | 0.0 | 10.2 | yes |
| rot-d11-p0.01 dem_sample 1 packed | xtim | 68 | 48 | 0.0 | 12.0 | yes |
| rot-d11-p0.01 dem_sample 1024 default | stim | 68 | 39 | 0.0 | 9.0 | yes |
| rot-d11-p0.01 dem_sample 1024 packed | stim | 68 | 40 | 0.0 | 9.9 | yes |
| rot-d11-p0.01 dem_sample 1024 packed | xtim | 68 | 48 | 0.0 | 12.0 | yes |
| rot-d11-p0.01 dem_sample 1048576 packed | xtim | 234 | 214 | 165.6 | 177.7 | yes |
| rot-d11-p0.01 dem_sample 64 default | stim | 68 | 38 | 0.0 | 8.0 | yes |
| rot-d11-p0.01 dem_sample 64 packed | stim | 68 | 40 | 0.0 | 10.0 | yes |
| rot-d11-p0.01 dem_sample 64 packed | xtim | 68 | 48 | 0.0 | 12.0 | yes |
| rot-d11-p0.01 dem_sample 65536 packed | xtim | 77 | 58 | 8.8 | 22.3 | yes |
| rot-d11-p0.01 dem_setup | stim | 65 | 42 | 0.0 | 12.0 | yes |
| rot-d11-p0.01 dem_setup | xtim | 65 | 50 | 0.0 | 13.9 | yes |
| rot-d11-p0.01 frame_first 1 packed | stim | 61 | 32 | 0.0 | 2.0 | yes |
| rot-d11-p0.01 frame_first 1024 packed | stim | 61 | 32 | 0.0 | 2.0 | yes |
| rot-d11-p0.01 frame_first 65536 packed | xtim | 70 | 73 | 9.0 | 37.3 | yes |
| rot-d11-p0.01 frame_sample 1 default | stim | 62 | 32 | 0.0 | 2.0 | yes |
| rot-d11-p0.01 frame_sample 1 packed | stim | 61 | 32 | 0.0 | 2.0 | yes |
| rot-d11-p0.01 frame_sample 1024 default | stim | 61 | 32 | 0.0 | 2.0 | yes |
| rot-d11-p0.01 frame_sample 1024 packed | stim | 62 | 32 | 0.0 | 2.0 | yes |
| rot-d11-p0.01 frame_sample 1048576 packed | xtim | 227 | 229 | 165.8 | 193.0 | yes |
| rot-d11-p0.01 frame_sample 64 default | stim | 62 | 32 | 0.0 | 2.0 | yes |
| rot-d11-p0.01 frame_sample 64 packed | stim | 61 | 32 | 0.0 | 2.0 | yes |
| rot-d11-p0.01 frame_sample 65536 packed | xtim | 71 | 73 | 9.5 | 37.4 | yes |
| rot-d11-p0.01 frame_setup | stim | 61 | 32 | 0.0 | 2.0 | yes |
| rot-d11-p0.01 measure_sample 1 default | stim | 61 | 32 | 0.0 | 2.0 | yes |
| rot-d11-p0.01 measure_sample 1 packed | stim | 61 | 32 | 0.0 | 2.0 | yes |
| rot-d11-p0.01 measure_sample 1024 default | stim | 63 | 32 | 2.0 | 2.0 | yes |
| rot-d11-p0.01 measure_sample 1024 packed | stim | 61 | 32 | 0.0 | 2.0 | yes |
| rot-d11-p0.01 measure_sample 1048576 default | stim | 2944 | 1808 | 2882.5 | 1778.1 | no |
| rot-d11-p0.01 measure_sample 64 default | stim | 62 | 32 | 0.0 | 2.0 | yes |
| rot-d11-p0.01 measure_sample 64 packed | stim | 61 | 32 | 0.0 | 2.0 | yes |
| rot-d11-p0.01 measure_sample 65536 default | stim | 241 | 143 | 180.3 | 112.7 | no |
| rot-d11-p0.01 measure_sample 65536 packed | stim | 83 | 67 | 21.6 | 37.3 | yes |
| rot-d11-p0.01 one_shot | stim | 61 | 32 | 2.0 | 0.0 | no |
| rot-d11-p0.01 one_shot_again | stim | 61 | 32 | 2.0 | 2.0 | yes |
| rot-d11 build | stim | 48 | 32 | 0.0 | 2.0 | yes |
| rot-d11 build | xtim | 48 | 36 | 0.0 | 4.0 | yes |
| rot-d11 decode 1048576 | pymatching | 4653 | 4671 | 4582.9 | 4591.0 | yes |
| rot-d11 decoder_setup | pymatching | 104 | 88 | 0.0 | 8.0 | yes |
| rot-d11 dem | stim | 68 | 36 | 0.0 | 6.0 | yes |
| rot-d11 dem | xtim | 68 | 46 | 0.0 | 11.9 | yes |
| rot-d11 dem_first 1 packed | stim | 68 | 42 | 0.0 | 12.0 | yes |
| rot-d11 dem_first 1 packed | xtim | 68 | 48 | 0.0 | 11.9 | yes |
| rot-d11 dem_first 1024 packed | stim | 68 | 42 | 0.0 | 12.0 | yes |
| rot-d11 dem_first 1024 packed | xtim | 68 | 48 | 0.0 | 11.9 | yes |
| rot-d11 dem_first 65536 packed | xtim | 77 | 59 | 8.5 | 22.8 | yes |
| rot-d11 dem_sample 1 default | stim | 68 | 40 | 0.0 | 10.0 | yes |
| rot-d11 dem_sample 1 packed | stim | 68 | 40 | 0.0 | 9.6 | yes |
| rot-d11 dem_sample 1 packed | xtim | 68 | 48 | 0.0 | 11.9 | yes |
| rot-d11 dem_sample 1024 default | stim | 68 | 40 | 0.0 | 9.9 | yes |
| rot-d11 dem_sample 1024 packed | stim | 68 | 40 | 0.0 | 10.0 | yes |
| rot-d11 dem_sample 1024 packed | xtim | 68 | 48 | 0.0 | 11.9 | yes |
| rot-d11 dem_sample 1048576 packed | xtim | 236 | 214 | 166.3 | 177.8 | yes |
| rot-d11 dem_sample 64 default | stim | 68 | 40 | 0.0 | 9.6 | yes |
| rot-d11 dem_sample 64 packed | stim | 68 | 40 | 0.0 | 10.1 | yes |
| rot-d11 dem_sample 64 packed | xtim | 68 | 48 | 0.0 | 11.9 | yes |
| rot-d11 dem_sample 65536 packed | xtim | 77 | 59 | 8.9 | 23.0 | yes |
| rot-d11 dem_setup | stim | 68 | 42 | 0.0 | 11.6 | yes |
| rot-d11 dem_setup | xtim | 68 | 50 | 0.0 | 13.9 | yes |
| rot-d11 frame_first 1 packed | stim | 61 | 32 | 0.0 | 2.0 | yes |
| rot-d11 frame_first 1024 packed | stim | 61 | 32 | 0.0 | 2.0 | yes |
| rot-d11 frame_first 1024 packed | xtim | 61 | 69 | 0.0 | 32.8 | yes |
| rot-d11 frame_first 65536 packed | xtim | 70 | 71 | 8.9 | 35.4 | yes |
| rot-d11 frame_sample 1 default | stim | 61 | 32 | 0.0 | 2.0 | yes |
| rot-d11 frame_sample 1 packed | stim | 62 | 32 | 0.0 | 2.0 | yes |
| rot-d11 frame_sample 1024 default | stim | 61 | 32 | 0.0 | 2.0 | yes |
| rot-d11 frame_sample 1024 packed | stim | 61 | 32 | 0.0 | 2.0 | yes |
| rot-d11 frame_sample 1024 packed | xtim | 61 | 69 | 0.0 | 33.0 | yes |
| rot-d11 frame_sample 1048576 packed | xtim | 228 | 228 | 166.7 | 191.9 | yes |
| rot-d11 frame_sample 64 default | stim | 62 | 32 | 0.0 | 2.0 | yes |
| rot-d11 frame_sample 64 packed | stim | 61 | 32 | 0.0 | 2.0 | yes |
| rot-d11 frame_sample 64 packed | xtim | 61 | 68 | 0.0 | 31.8 | yes |
| rot-d11 frame_sample 65536 packed | xtim | 70 | 72 | 8.8 | 36.3 | yes |
| rot-d11 frame_setup | stim | 61 | 32 | 0.0 | 2.0 | yes |
| rot-d11 frame_setup | xtim | 61 | 69 | 0.0 | 32.8 | yes |
| rot-d11 measure_sample 1 default | stim | 61 | 32 | 0.0 | 2.0 | yes |
| rot-d11 measure_sample 1 packed | stim | 61 | 32 | 0.0 | 2.0 | yes |
| rot-d11 measure_sample 1024 default | stim | 63 | 32 | 2.0 | 2.0 | yes |
| rot-d11 measure_sample 1024 packed | stim | 61 | 32 | 0.0 | 2.0 | yes |
| rot-d11 measure_sample 1048576 default | stim | 2943 | 1809 | 2882.3 | 1778.9 | no |
| rot-d11 measure_sample 64 default | stim | 61 | 32 | 0.0 | 2.0 | yes |
| rot-d11 measure_sample 64 packed | stim | 61 | 32 | 0.0 | 2.0 | yes |
| rot-d11 measure_sample 65536 default | stim | 242 | 143 | 180.9 | 112.9 | no |
| rot-d11 measure_sample 65536 packed | stim | 84 | 67 | 22.7 | 37.4 | yes |
| rot-d11 one_shot | stim | 61 | 32 | 0.0 | 0.0 | yes |
| rot-d11 one_shot_again | stim | 61 | 32 | 0.0 | 0.0 | yes |
| rot-d21 build | stim | 50 | 40 | 2.0 | 10.0 | yes |
| rot-d21 decode 65536 | pymatching | 2286 | 2313 | 2214.4 | 2233.5 | yes |
| rot-d21 dem | stim | 108 | 92 | 44.9 | 62.1 | yes |
| rot-d21 dem_first 65536 packed | xtim | 175 | 178 | 109.9 | 142.3 | yes |
| rot-d21 dem_sample 1 default | stim | 107 | 108 | 38.7 | 77.8 | yes |
| rot-d21 dem_sample 1 packed | stim | 107 | 109 | 38.9 | 78.8 | yes |
| rot-d21 dem_sample 1024 default | stim | 110 | 107 | 41.9 | 77.1 | yes |
| rot-d21 dem_sample 1024 packed | stim | 106 | 109 | 38.5 | 79.0 | yes |
| rot-d21 dem_sample 1048576 packed | xtim | 1261 | 1285 | 1191.3 | 1248.9 | yes |
| rot-d21 dem_sample 64 default | stim | 107 | 106 | 38.7 | 76.5 | yes |
| rot-d21 dem_sample 64 packed | stim | 108 | 109 | 39.7 | 78.7 | yes |
| rot-d21 frame_first 1 packed | stim | 61 | 40 | 0.0 | 10.0 | yes |
| rot-d21 frame_first 1024 packed | stim | 61 | 46 | 0.0 | 16.0 | yes |
| rot-d21 frame_sample 1 default | stim | 61 | 40 | 0.0 | 10.0 | yes |
| rot-d21 frame_sample 1 packed | stim | 61 | 40 | 0.0 | 10.0 | yes |
| rot-d21 frame_sample 1024 default | stim | 69 | 52 | 8.0 | 22.0 | yes |
| rot-d21 frame_sample 1024 packed | stim | 61 | 44 | 0.0 | 14.0 | yes |
| rot-d21 frame_sample 64 default | stim | 61 | 40 | 0.0 | 10.0 | yes |
| rot-d21 frame_sample 64 packed | stim | 61 | 40 | 0.0 | 10.0 | yes |
| rot-d21 frame_setup | stim | 61 | 42 | 0.0 | 12.0 | yes |
| rot-d21 measure_sample 1 default | stim | 61 | 42 | 0.0 | 12.0 | yes |
| rot-d21 measure_sample 1 packed | stim | 61 | 42 | 0.0 | 12.0 | yes |
| rot-d21 measure_sample 1024 default | stim | 83 | 51 | 22.0 | 21.2 | yes |
| rot-d21 measure_sample 1024 packed | stim | 65 | 42 | 3.6 | 12.0 | yes |
| rot-d21 measure_sample 64 default | stim | 61 | 42 | 0.0 | 12.0 | yes |
| rot-d21 measure_sample 64 packed | stim | 61 | 42 | 0.0 | 12.0 | yes |
| rot-d21 measure_sample 65536 default | stim | 1276 | 751 | 1214.3 | 720.8 | no |
| rot-d21 measure_sample 65536 packed | stim | 216 | 221 | 155.1 | 190.8 | yes |
| rot-d21 one_shot | stim | 63 | 42 | 2.0 | 10.0 | yes |
| rot-d21 one_shot_again | stim | 63 | 42 | 2.0 | 10.0 | yes |
| rot-d3-r5000 build | stim | 98 | 98 | 50.0 | 68.0 | yes |
| rot-d3-r5000 dem | stim | 273 | 248 | 207.3 | 218.2 | yes |
| rot-d3-r5000 dem_sample 1 default | stim | 280 | 289 | 211.9 | 259.0 | yes |
| rot-d3-r5000 dem_sample 1 packed | stim | 275 | 289 | 209.6 | 258.8 | yes |
| rot-d3-r5000 dem_sample 1024 packed | stim | 274 | 288 | 206.1 | 257.6 | yes |
| rot-d3-r5000 dem_sample 64 default | stim | 279 | 288 | 210.7 | 258.0 | yes |
| rot-d3-r5000 dem_sample 64 packed | stim | 275 | 289 | 207.0 | 259.0 | yes |
| rot-d3-r5000 frame_first 1 packed | stim | 112 | 98 | 51.0 | 68.0 | yes |
| rot-d3-r5000 frame_first 1024 packed | stim | 132 | 104 | 71.4 | 73.8 | yes |
| rot-d3-r5000 frame_sample 1 default | stim | 109 | 98 | 48.0 | 68.0 | yes |
| rot-d3-r5000 frame_sample 1 packed | stim | 110 | 99 | 48.8 | 68.9 | yes |
| rot-d3-r5000 frame_sample 1024 default | stim | 152 | 134 | 90.6 | 104.1 | yes |
| rot-d3-r5000 frame_sample 1024 packed | stim | 116 | 99 | 55.1 | 68.8 | yes |
| rot-d3-r5000 frame_sample 64 default | stim | 109 | 98 | 48.0 | 68.0 | yes |
| rot-d3-r5000 frame_sample 64 packed | stim | 110 | 101 | 48.0 | 70.6 | yes |
| rot-d3-r5000 frame_setup | stim | 112 | 98 | 50.4 | 68.0 | yes |
| rot-d3-r5000 loop_dem | stim | 242 | 138 | 173.9 | 108.0 | no |
| rot-d3-r5000 measure_sample 1 default | stim | 110 | 113 | 48.6 | 83.0 | yes |
| rot-d3-r5000 measure_sample 1 packed | stim | 110 | 113 | 49.1 | 82.8 | yes |
| rot-d3-r5000 measure_sample 1024 default | stim | 209 | 119 | 147.6 | 89.1 | no |
| rot-d3-r5000 measure_sample 1024 packed | stim | 133 | 112 | 71.2 | 82.3 | yes |
| rot-d3-r5000 measure_sample 64 default | stim | 117 | 112 | 55.3 | 82.4 | yes |
| rot-d3-r5000 measure_sample 64 packed | stim | 111 | 112 | 50.3 | 82.4 | yes |
| rot-d3-r5000 one_shot | stim | 129 | 118 | 70.0 | 86.0 | yes |
| rot-d3-r5000 one_shot_again | stim | 129 | 118 | 68.0 | 88.0 | yes |
| rot-d3-r5000 read | stim | 150 | 138 | 100.0 | 108.0 | yes |
| rot-d3 build | stim | 50 | 30 | 0.0 | 0.0 | yes |
| rot-d3 build | xtim | 50 | 32 | 0.0 | 0.0 | yes |
| rot-d3 decoder_setup | pymatching | 103 | 81 | 0.0 | 0.0 | yes |
| rot-d3 dem | stim | 65 | 30 | 0.0 | 0.0 | yes |
| rot-d3 dem | xtim | 65 | 34 | 0.0 | 0.0 | yes |
| rot-d3 dem_first 1 packed | stim | 65 | 30 | 0.0 | 0.0 | yes |
| rot-d3 dem_first 1 packed | xtim | 65 | 36 | 0.0 | 0.0 | yes |
| rot-d3 dem_first 1024 packed | stim | 68 | 30 | 0.0 | 0.0 | yes |
| rot-d3 dem_first 1024 packed | xtim | 68 | 36 | 0.0 | 0.0 | yes |
| rot-d3 dem_first 65536 packed | stim | 68 | 34 | 0.0 | 4.0 | yes |
| rot-d3 dem_first 65536 packed | xtim | 68 | 36 | 0.0 | 0.0 | yes |
| rot-d3 dem_sample 1 default | stim | 68 | 30 | 0.0 | 0.0 | yes |
| rot-d3 dem_sample 1 packed | stim | 68 | 30 | 0.0 | 0.0 | yes |
| rot-d3 dem_sample 1 packed | xtim | 68 | 36 | 0.0 | 0.0 | yes |
| rot-d3 dem_sample 1024 default | stim | 68 | 30 | 0.0 | 0.0 | yes |
| rot-d3 dem_sample 1024 packed | stim | 68 | 30 | 0.0 | 0.0 | yes |
| rot-d3 dem_sample 1024 packed | xtim | 68 | 36 | 0.0 | 0.0 | yes |
| rot-d3 dem_sample 1048576 packed | xtim | 72 | 40 | 2.0 | 4.0 | yes |
| rot-d3 dem_sample 64 default | stim | 68 | 30 | 0.0 | 0.0 | yes |
| rot-d3 dem_sample 64 packed | stim | 68 | 30 | 0.0 | 0.0 | yes |
| rot-d3 dem_sample 64 packed | xtim | 68 | 36 | 0.0 | 0.0 | yes |
| rot-d3 dem_sample 65536 default | stim | 68 | 36 | 0.0 | 6.0 | yes |
| rot-d3 dem_sample 65536 packed | stim | 68 | 34 | 0.0 | 4.0 | yes |
| rot-d3 dem_sample 65536 packed | xtim | 68 | 36 | 0.0 | 0.0 | yes |
| rot-d3 dem_setup | stim | 68 | 30 | 0.0 | 0.0 | yes |
| rot-d3 dem_setup | xtim | 68 | 36 | 0.0 | 0.0 | yes |
| rot-d3 frame_first 1 packed | stim | 61 | 30 | 0.0 | 0.0 | yes |
| rot-d3 frame_first 1 packed | xtim | 61 | 36 | 0.0 | 0.0 | yes |
| rot-d3 frame_first 1024 packed | stim | 61 | 30 | 0.0 | 0.0 | yes |
| rot-d3 frame_first 1024 packed | xtim | 61 | 36 | 0.0 | 0.0 | yes |
| rot-d3 frame_first 65536 packed | stim | 62 | 36 | 0.0 | 6.0 | yes |
| rot-d3 frame_first 65536 packed | xtim | 62 | 36 | 0.0 | 0.0 | yes |
| rot-d3 frame_sample 1 default | stim | 62 | 30 | 0.0 | 0.0 | yes |
| rot-d3 frame_sample 1 packed | stim | 61 | 30 | 0.0 | 0.0 | yes |
| rot-d3 frame_sample 1 packed | xtim | 61 | 36 | 0.0 | 0.0 | yes |
| rot-d3 frame_sample 1024 default | stim | 61 | 30 | 0.0 | 0.0 | yes |
| rot-d3 frame_sample 1024 packed | stim | 61 | 30 | 0.0 | 0.0 | yes |
| rot-d3 frame_sample 1024 packed | xtim | 61 | 36 | 0.0 | 0.0 | yes |
| rot-d3 frame_sample 1048576 packed | xtim | 64 | 40 | 2.0 | 4.0 | yes |
| rot-d3 frame_sample 64 default | stim | 61 | 30 | 0.0 | 0.0 | yes |
| rot-d3 frame_sample 64 packed | stim | 61 | 30 | 0.0 | 0.0 | yes |
| rot-d3 frame_sample 64 packed | xtim | 61 | 36 | 0.0 | 0.0 | yes |
| rot-d3 frame_sample 65536 default | stim | 61 | 38 | 0.0 | 8.0 | yes |
| rot-d3 frame_sample 65536 packed | stim | 61 | 36 | 0.0 | 6.0 | yes |
| rot-d3 frame_sample 65536 packed | xtim | 61 | 36 | 0.0 | 0.0 | yes |
| rot-d3 frame_setup | stim | 61 | 30 | 0.0 | 0.0 | yes |
| rot-d3 frame_setup | xtim | 61 | 36 | 0.0 | 0.0 | yes |
| rot-d3 measure_sample 1 default | stim | 61 | 30 | 0.0 | 0.0 | yes |
| rot-d3 measure_sample 1 packed | stim | 62 | 30 | 0.0 | 0.0 | yes |
| rot-d3 measure_sample 1024 default | stim | 64 | 30 | 2.0 | 0.0 | no |
| rot-d3 measure_sample 1024 packed | stim | 62 | 30 | 0.0 | 0.0 | yes |
| rot-d3 measure_sample 1048576 default | stim | 129 | 94 | 66.9 | 62.4 | no |
| rot-d3 measure_sample 64 default | stim | 61 | 30 | 0.0 | 0.0 | yes |
| rot-d3 measure_sample 64 packed | stim | 61 | 30 | 0.0 | 0.0 | yes |
| rot-d3 measure_sample 65536 default | stim | 64 | 34 | 2.8 | 4.0 | yes |
| rot-d3 measure_sample 65536 packed | stim | 61 | 34 | 0.0 | 4.0 | yes |
| rot-d3 one_shot | stim | 59 | 32 | 0.0 | 0.0 | yes |
| rot-d3 one_shot_again | stim | 61 | 32 | 0.0 | 0.0 | yes |
| rot-d5-r1000 build | stim | 66 | 57 | 18.0 | 27.5 | yes |
| rot-d5-r1000 decode 1 | pymatching | 356 | 377 | 286.2 | 295.6 | yes |
| rot-d5-r1000 decode 1024 | pymatching | 355 | 381 | 282.8 | 299.3 | yes |
| rot-d5-r1000 decode 65536 | pymatching | 5154 | 5182 | 5082.1 | 5102.1 | yes |
| rot-d5-r1000 dem | stim | 206 | 163 | 139.9 | 132.8 | no |
| rot-d5-r1000 dem_first 65536 packed | xtim | 362 | 376 | 293.8 | 339.8 | yes |
| rot-d5-r1000 dem_sample 1 default | stim | 205 | 196 | 137.2 | 166.0 | yes |
| rot-d5-r1000 dem_sample 1 packed | stim | 206 | 197 | 138.1 | 166.7 | yes |
| rot-d5-r1000 dem_sample 1024 default | stim | 205 | 196 | 137.1 | 165.9 | yes |
| rot-d5-r1000 dem_sample 1024 packed | stim | 206 | 196 | 138.3 | 165.9 | yes |
| rot-d5-r1000 dem_sample 64 default | stim | 205 | 197 | 136.7 | 166.9 | yes |
| rot-d5-r1000 dem_sample 64 packed | stim | 206 | 196 | 138.0 | 166.0 | yes |
| rot-d5-r1000 dem_sample 65536 packed | xtim | 358 | 376 | 289.6 | 339.6 | yes |
| rot-d5-r1000 frame_first 1 packed | stim | 75 | 58 | 14.0 | 28.0 | yes |
| rot-d5-r1000 frame_first 1024 packed | stim | 87 | 70 | 26.2 | 39.7 | yes |
| rot-d5-r1000 frame_sample 1 default | stim | 75 | 61 | 14.0 | 31.5 | yes |
| rot-d5-r1000 frame_sample 1 packed | stim | 75 | 62 | 13.9 | 32.0 | yes |
| rot-d5-r1000 frame_sample 1024 default | stim | 105 | 80 | 43.6 | 50.0 | yes |
| rot-d5-r1000 frame_sample 1024 packed | stim | 84 | 61 | 21.7 | 31.4 | yes |
| rot-d5-r1000 frame_sample 64 default | stim | 75 | 61 | 13.9 | 31.5 | yes |
| rot-d5-r1000 frame_sample 64 packed | stim | 75 | 63 | 13.1 | 32.8 | yes |
| rot-d5-r1000 frame_setup | stim | 75 | 57 | 14.0 | 26.9 | yes |
| rot-d5-r1000 loop_dem | stim | 198 | 74 | 130.4 | 43.8 | no |
| rot-d5-r1000 measure_sample 1 default | stim | 78 | 67 | 16.0 | 36.8 | yes |
| rot-d5-r1000 measure_sample 1 packed | stim | 79 | 67 | 17.4 | 37.2 | yes |
| rot-d5-r1000 measure_sample 1024 default | stim | 140 | 81 | 78.3 | 51.5 | no |
| rot-d5-r1000 measure_sample 1024 packed | stim | 93 | 67 | 32.2 | 36.5 | yes |
| rot-d5-r1000 measure_sample 64 default | stim | 84 | 67 | 23.2 | 36.9 | yes |
| rot-d5-r1000 measure_sample 64 packed | stim | 80 | 67 | 19.2 | 36.7 | yes |
| rot-d5-r1000 measure_sample 65536 default | stim | 3095 | 1814 | 3033.9 | 1783.5 | no |
| rot-d5-r1000 one_shot | stim | 83 | 68 | 22.0 | 35.7 | yes |
| rot-d5-r1000 one_shot_again | stim | 83 | 68 | 22.0 | 37.7 | yes |
| rot-d5-r1000 read | stim | 86 | 74 | 36.0 | 43.7 | yes |
| rot-d5 build | stim | 48 | 30 | 0.0 | 0.0 | yes |
| rot-d5 build | xtim | 48 | 32 | 0.0 | 0.0 | yes |
| rot-d5 decode 1048576 | pymatching | 442 | 456 | 374.7 | 374.0 | yes |
| rot-d5 decoder_setup | pymatching | 103 | 82 | 0.0 | 0.0 | yes |
| rot-d5 dem | stim | 65 | 30 | 0.0 | 0.0 | yes |
| rot-d5 dem | xtim | 65 | 36 | 0.0 | 2.0 | yes |
| rot-d5 dem_first 1 packed | stim | 68 | 30 | 0.0 | 0.0 | yes |
| rot-d5 dem_first 1 packed | xtim | 68 | 36 | 0.0 | 0.0 | yes |
| rot-d5 dem_first 1024 packed | stim | 68 | 30 | 0.0 | 0.0 | yes |
| rot-d5 dem_first 1024 packed | xtim | 68 | 36 | 0.0 | 0.0 | yes |
| rot-d5 dem_first 65536 packed | stim | 68 | 46 | 0.0 | 16.5 | yes |
| rot-d5 dem_first 65536 packed | xtim | 68 | 38 | 0.0 | 2.0 | yes |
| rot-d5 dem_sample 1 default | stim | 68 | 30 | 0.0 | 0.0 | yes |
| rot-d5 dem_sample 1 packed | stim | 65 | 30 | 0.0 | 0.0 | yes |
| rot-d5 dem_sample 1 packed | xtim | 65 | 36 | 0.0 | 0.0 | yes |
| rot-d5 dem_sample 1024 default | stim | 68 | 30 | 0.0 | 0.0 | yes |
| rot-d5 dem_sample 1024 packed | stim | 68 | 30 | 0.0 | 0.0 | yes |
| rot-d5 dem_sample 1024 packed | xtim | 68 | 36 | 0.0 | 0.0 | yes |
| rot-d5 dem_sample 1048576 packed | xtim | 83 | 52 | 12.7 | 15.7 | yes |
| rot-d5 dem_sample 64 default | stim | 68 | 30 | 0.0 | 0.0 | yes |
| rot-d5 dem_sample 64 packed | stim | 68 | 30 | 0.0 | 0.0 | yes |
| rot-d5 dem_sample 64 packed | xtim | 68 | 36 | 0.0 | 0.0 | yes |
| rot-d5 dem_sample 65536 default | stim | 73 | 54 | 4.7 | 24.0 | yes |
| rot-d5 dem_sample 65536 packed | stim | 68 | 47 | 0.0 | 17.3 | yes |
| rot-d5 dem_sample 65536 packed | xtim | 68 | 38 | 0.0 | 2.0 | yes |
| rot-d5 dem_setup | stim | 68 | 30 | 0.0 | 0.0 | yes |
| rot-d5 dem_setup | xtim | 68 | 36 | 0.0 | 0.0 | yes |
| rot-d5 frame_first 1 packed | stim | 61 | 30 | 0.0 | 0.0 | yes |
| rot-d5 frame_first 1 packed | xtim | 61 | 38 | 0.0 | 2.0 | yes |
| rot-d5 frame_first 1024 packed | stim | 61 | 30 | 0.0 | 0.0 | yes |
| rot-d5 frame_first 1024 packed | xtim | 61 | 38 | 0.0 | 2.0 | yes |
| rot-d5 frame_first 65536 packed | stim | 61 | 38 | 0.0 | 8.0 | yes |
| rot-d5 frame_first 65536 packed | xtim | 61 | 38 | 0.0 | 2.0 | yes |
| rot-d5 frame_sample 1 default | stim | 61 | 30 | 0.0 | 0.0 | yes |
| rot-d5 frame_sample 1 packed | stim | 61 | 30 | 0.0 | 0.0 | yes |
| rot-d5 frame_sample 1 packed | xtim | 61 | 38 | 0.0 | 2.0 | yes |
| rot-d5 frame_sample 1024 default | stim | 61 | 30 | 0.0 | 0.0 | yes |
| rot-d5 frame_sample 1024 packed | stim | 61 | 30 | 0.0 | 0.0 | yes |
| rot-d5 frame_sample 1024 packed | xtim | 61 | 38 | 0.0 | 2.0 | yes |
| rot-d5 frame_sample 1048576 packed | xtim | 76 | 55 | 14.6 | 18.7 | yes |
| rot-d5 frame_sample 64 default | stim | 61 | 30 | 0.0 | 0.0 | yes |
| rot-d5 frame_sample 64 packed | stim | 62 | 30 | 0.0 | 0.0 | yes |
| rot-d5 frame_sample 64 packed | xtim | 62 | 38 | 0.0 | 2.0 | yes |
| rot-d5 frame_sample 65536 default | stim | 66 | 46 | 5.1 | 16.0 | yes |
| rot-d5 frame_sample 65536 packed | stim | 61 | 38 | 0.0 | 8.0 | yes |
| rot-d5 frame_sample 65536 packed | xtim | 61 | 38 | 0.0 | 2.0 | yes |
| rot-d5 frame_setup | stim | 62 | 30 | 0.0 | 0.0 | yes |
| rot-d5 frame_setup | xtim | 62 | 38 | 0.0 | 2.0 | yes |
| rot-d5 measure_sample 1 default | stim | 61 | 30 | 0.0 | 0.0 | yes |
| rot-d5 measure_sample 1 packed | stim | 61 | 30 | 0.0 | 0.0 | yes |
| rot-d5 measure_sample 1024 default | stim | 62 | 30 | 0.0 | 0.0 | yes |
| rot-d5 measure_sample 1024 packed | stim | 61 | 30 | 0.0 | 0.0 | yes |
| rot-d5 measure_sample 1048576 default | stim | 352 | 224 | 290.5 | 194.3 | no |
| rot-d5 measure_sample 64 default | stim | 61 | 30 | 0.0 | 0.0 | yes |
| rot-d5 measure_sample 64 packed | stim | 61 | 30 | 0.0 | 0.0 | yes |
| rot-d5 measure_sample 65536 default | stim | 80 | 43 | 18.9 | 13.4 | no |
| rot-d5 measure_sample 65536 packed | stim | 62 | 38 | 0.0 | 8.4 | yes |
| rot-d5 one_shot | stim | 61 | 32 | 0.0 | 0.0 | yes |
| rot-d5 one_shot_again | stim | 61 | 32 | 0.0 | 0.0 | yes |
