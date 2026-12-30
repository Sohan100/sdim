# Peak memory of the cells not won, total and what the cell adds (MiB)

d is what the cell's input and call add after everything they load is loaded. "Only loading" says that sdim's d is not above the other's by more than 3 % of the other's total.

- pymatching: 9 of 12 cells not won come only from what is loaded
- stim: 284 of 351 cells not won come only from what is loaded
- xtim: 105 of 108 cells not won come only from what is loaded

In the measure_sample and one_shot rows the outputs are not equal. sdim returns a column for every RESET as well as for every M, where Stim returns one for every M only (rot-d21: 19,362 columns against 9,681 from measure_sample). QuickQudits also returns one per M, on the circuit checked (fresh-rot-d5). xtim has no rows for these steps. Time and memory of these rows compare unequal outputs. `wins.py --reference sdim_measured` compares equal columns.

| cell | against | sdim total | other total | sdim d | other d | only loading |
|---|---|---:|---:|---:|---:|---|
| fresh-rot-d11 build | stim | 36 | 30 | 2.0 | 2.0 | yes |
| fresh-rot-d11 build | xtim | 36 | 32 | 2.0 | 4.0 | yes |
| fresh-rot-d11 frame_first 1 packed | stim | 40 | 30 | 2.0 | 2.0 | yes |
| fresh-rot-d11 frame_first 1024 packed | stim | 40 | 30 | 2.0 | 2.0 | yes |
| fresh-rot-d11 frame_sample 1 default | stim | 40 | 30 | 2.0 | 2.0 | yes |
| fresh-rot-d11 frame_sample 1 packed | stim | 40 | 30 | 2.0 | 2.0 | yes |
| fresh-rot-d11 frame_sample 1024 default | stim | 42 | 32 | 4.0 | 4.0 | yes |
| fresh-rot-d11 frame_sample 1024 packed | stim | 40 | 30 | 2.0 | 2.0 | yes |
| fresh-rot-d11 frame_sample 64 default | stim | 40 | 30 | 2.0 | 2.0 | yes |
| fresh-rot-d11 frame_sample 64 packed | stim | 40 | 30 | 2.0 | 2.0 | yes |
| fresh-rot-d11 frame_setup | stim | 40 | 30 | 2.0 | 2.0 | yes |
| fresh-rot-d11 measure_sample 1 default | stim | 42 | 30 | 4.0 | 2.0 | no |
| fresh-rot-d11 measure_sample 1 packed | stim | 42 | 30 | 4.0 | 2.0 | no |
| fresh-rot-d11 measure_sample 1024 default | stim | 44 | 32 | 6.0 | 4.0 | no |
| fresh-rot-d11 measure_sample 1024 packed | stim | 42 | 30 | 4.0 | 2.0 | no |
| fresh-rot-d11 measure_sample 1048576 default | stim | 2924 | 1808 | 2885.9 | 1779.7 | no |
| fresh-rot-d11 measure_sample 64 default | stim | 42 | 30 | 4.0 | 2.0 | no |
| fresh-rot-d11 measure_sample 64 packed | stim | 42 | 30 | 4.0 | 2.0 | no |
| fresh-rot-d11 measure_sample 65536 default | stim | 224 | 140 | 185.6 | 112.3 | no |
| fresh-rot-d11 one_shot | stim | 40 | 32 | 2.0 | 4.0 | yes |
| fresh-rot-d11 one_shot_again | stim | 40 | 32 | 2.0 | 4.0 | yes |
| fresh-rot-d5 build | stim | 34 | 28 | 0.0 | 0.0 | yes |
| fresh-rot-d5 build | xtim | 34 | 28 | 0.0 | 0.0 | yes |
| fresh-rot-d5 frame_first 1 packed | stim | 38 | 28 | 0.0 | 0.0 | yes |
| fresh-rot-d5 frame_first 1 packed | xtim | 38 | 34 | 0.0 | 2.0 | yes |
| fresh-rot-d5 frame_first 1024 packed | stim | 38 | 28 | 0.0 | 0.0 | yes |
| fresh-rot-d5 frame_first 1024 packed | xtim | 38 | 34 | 0.0 | 2.0 | yes |
| fresh-rot-d5 frame_first 65536 packed | stim | 40 | 38 | 2.0 | 10.0 | yes |
| fresh-rot-d5 frame_first 65536 packed | xtim | 40 | 36 | 2.0 | 4.0 | yes |
| fresh-rot-d5 frame_sample 1 default | stim | 38 | 28 | 0.0 | 0.0 | yes |
| fresh-rot-d5 frame_sample 1 packed | stim | 38 | 28 | 0.0 | 0.0 | yes |
| fresh-rot-d5 frame_sample 1 packed | xtim | 38 | 34 | 0.0 | 2.0 | yes |
| fresh-rot-d5 frame_sample 1024 default | stim | 38 | 28 | 0.0 | 0.0 | yes |
| fresh-rot-d5 frame_sample 1024 packed | stim | 38 | 28 | 0.0 | 0.0 | yes |
| fresh-rot-d5 frame_sample 1024 packed | xtim | 38 | 34 | 0.0 | 2.0 | yes |
| fresh-rot-d5 frame_sample 1048576 packed | xtim | 54 | 51 | 16.2 | 19.1 | yes |
| fresh-rot-d5 frame_sample 64 default | stim | 38 | 28 | 0.0 | 0.0 | yes |
| fresh-rot-d5 frame_sample 64 packed | stim | 38 | 28 | 0.0 | 0.0 | yes |
| fresh-rot-d5 frame_sample 64 packed | xtim | 38 | 34 | 0.0 | 2.0 | yes |
| fresh-rot-d5 frame_sample 65536 default | stim | 46 | 45 | 8.4 | 17.2 | yes |
| fresh-rot-d5 frame_sample 65536 packed | stim | 40 | 38 | 2.0 | 10.0 | yes |
| fresh-rot-d5 frame_sample 65536 packed | xtim | 40 | 36 | 2.0 | 4.0 | yes |
| fresh-rot-d5 frame_setup | stim | 38 | 28 | 0.0 | 0.0 | yes |
| fresh-rot-d5 frame_setup | xtim | 38 | 34 | 0.0 | 2.0 | yes |
| fresh-rot-d5 measure_sample 1 default | stim | 38 | 28 | 0.0 | 0.0 | yes |
| fresh-rot-d5 measure_sample 1 packed | stim | 38 | 28 | 0.0 | 0.0 | yes |
| fresh-rot-d5 measure_sample 1024 default | stim | 38 | 28 | 0.0 | 0.0 | yes |
| fresh-rot-d5 measure_sample 1024 packed | stim | 38 | 28 | 0.0 | 0.0 | yes |
| fresh-rot-d5 measure_sample 1048576 default | stim | 330 | 221 | 292.0 | 193.4 | no |
| fresh-rot-d5 measure_sample 64 default | stim | 38 | 28 | 0.0 | 0.0 | yes |
| fresh-rot-d5 measure_sample 64 packed | stim | 38 | 28 | 0.0 | 0.0 | yes |
| fresh-rot-d5 measure_sample 65536 default | stim | 59 | 40 | 20.7 | 12.0 | no |
| fresh-rot-d5 measure_sample 65536 packed | stim | 41 | 36 | 3.3 | 8.0 | yes |
| fresh-rot-d5 one_shot | stim | 38 | 28 | 0.0 | 0.0 | yes |
| fresh-rot-d5 one_shot_again | stim | 38 | 28 | 0.0 | 0.0 | yes |
| rep-d81 build | stim | 38 | 34 | 4.0 | 6.0 | yes |
| rep-d81 decoder_setup | pymatching | 104 | 82 | 28.0 | 12.0 | no |
| rep-d81 dem | stim | 68 | 40 | 28.0 | 12.0 | no |
| rep-d81 dem_first 1 packed | stim | 68 | 42 | 28.0 | 14.0 | no |
| rep-d81 dem_first 1024 packed | stim | 68 | 42 | 28.0 | 14.0 | no |
| rep-d81 dem_first 65536 packed | xtim | 119 | 118 | 78.8 | 85.9 | yes |
| rep-d81 dem_sample 1 default | stim | 68 | 42 | 28.0 | 14.0 | no |
| rep-d81 dem_sample 1 packed | stim | 68 | 42 | 28.0 | 14.0 | no |
| rep-d81 dem_sample 1024 default | stim | 72 | 46 | 32.3 | 17.8 | no |
| rep-d81 dem_sample 1024 packed | stim | 68 | 42 | 28.0 | 14.0 | no |
| rep-d81 dem_sample 1048576 packed | xtim | 890 | 886 | 849.7 | 854.0 | yes |
| rep-d81 dem_sample 64 default | stim | 68 | 42 | 28.0 | 14.1 | no |
| rep-d81 dem_sample 64 packed | stim | 68 | 42 | 28.0 | 14.0 | no |
| rep-d81 dem_sample 65536 packed | xtim | 119 | 118 | 79.0 | 86.3 | yes |
| rep-d81 dem_setup | stim | 68 | 42 | 30.0 | 14.0 | no |
| rep-d81 frame_first 1 packed | stim | 44 | 34 | 6.0 | 6.0 | yes |
| rep-d81 frame_first 1024 packed | stim | 46 | 38 | 8.0 | 10.0 | yes |
| rep-d81 frame_sample 1 default | stim | 44 | 34 | 6.0 | 6.0 | yes |
| rep-d81 frame_sample 1 packed | stim | 44 | 34 | 6.0 | 6.0 | yes |
| rep-d81 frame_sample 1024 default | stim | 52 | 44 | 14.4 | 16.2 | yes |
| rep-d81 frame_sample 1024 packed | stim | 46 | 36 | 8.0 | 8.0 | yes |
| rep-d81 frame_sample 64 default | stim | 44 | 34 | 6.0 | 6.0 | yes |
| rep-d81 frame_sample 64 packed | stim | 44 | 34 | 6.0 | 6.0 | yes |
| rep-d81 frame_setup | stim | 44 | 34 | 6.0 | 6.0 | yes |
| rep-d81 measure_sample 1 default | stim | 44 | 36 | 6.0 | 8.0 | yes |
| rep-d81 measure_sample 1 packed | stim | 44 | 36 | 6.0 | 8.0 | yes |
| rep-d81 measure_sample 1024 default | stim | 62 | 42 | 23.6 | 14.0 | no |
| rep-d81 measure_sample 1024 packed | stim | 48 | 36 | 10.0 | 8.0 | no |
| rep-d81 measure_sample 64 default | stim | 46 | 36 | 8.0 | 8.0 | yes |
| rep-d81 measure_sample 64 packed | stim | 46 | 36 | 8.0 | 8.0 | yes |
| rep-d81 measure_sample 65536 default | stim | 871 | 510 | 833.1 | 481.6 | no |
| rep-d81 measure_sample 65536 packed | stim | 151 | 151 | 112.6 | 122.7 | yes |
| rep-d81 one_shot | stim | 46 | 36 | 8.0 | 8.0 | yes |
| rep-d81 one_shot_again | stim | 46 | 36 | 10.0 | 8.0 | no |
| rep-d9 build | stim | 34 | 28 | 0.0 | 0.0 | yes |
| rep-d9 build | xtim | 34 | 28 | 0.0 | 0.0 | yes |
| rep-d9 decoder_setup | pymatching | 76 | 70 | 0.0 | 0.0 | yes |
| rep-d9 dem | stim | 40 | 28 | 0.0 | 0.0 | yes |
| rep-d9 dem | xtim | 40 | 30 | 0.0 | 0.0 | yes |
| rep-d9 dem_first 1 packed | stim | 40 | 28 | 0.0 | 0.0 | yes |
| rep-d9 dem_first 1 packed | xtim | 40 | 32 | 0.0 | 0.0 | yes |
| rep-d9 dem_first 1024 packed | stim | 40 | 28 | 0.0 | 0.0 | yes |
| rep-d9 dem_first 1024 packed | xtim | 40 | 32 | 0.0 | 0.0 | yes |
| rep-d9 dem_first 65536 packed | stim | 40 | 32 | 0.0 | 4.0 | yes |
| rep-d9 dem_first 65536 packed | xtim | 40 | 32 | 0.0 | 0.0 | yes |
| rep-d9 dem_sample 1 default | stim | 40 | 28 | 0.0 | 0.0 | yes |
| rep-d9 dem_sample 1 packed | stim | 40 | 28 | 0.0 | 0.0 | yes |
| rep-d9 dem_sample 1 packed | xtim | 40 | 32 | 0.0 | 0.0 | yes |
| rep-d9 dem_sample 1024 default | stim | 40 | 28 | 0.0 | 0.0 | yes |
| rep-d9 dem_sample 1024 packed | stim | 40 | 28 | 0.0 | 0.0 | yes |
| rep-d9 dem_sample 1024 packed | xtim | 40 | 32 | 0.0 | 0.0 | yes |
| rep-d9 dem_sample 1048576 packed | xtim | 51 | 44 | 10.5 | 11.6 | yes |
| rep-d9 dem_sample 64 default | stim | 40 | 28 | 0.0 | 0.0 | yes |
| rep-d9 dem_sample 64 packed | stim | 40 | 28 | 0.0 | 0.0 | yes |
| rep-d9 dem_sample 64 packed | xtim | 40 | 32 | 0.0 | 0.0 | yes |
| rep-d9 dem_sample 65536 default | stim | 45 | 36 | 4.8 | 8.1 | yes |
| rep-d9 dem_sample 65536 packed | stim | 40 | 32 | 0.0 | 4.0 | yes |
| rep-d9 dem_sample 65536 packed | xtim | 40 | 34 | 0.0 | 2.0 | yes |
| rep-d9 dem_setup | stim | 40 | 28 | 0.0 | 0.0 | yes |
| rep-d9 dem_setup | xtim | 40 | 32 | 0.0 | 0.0 | yes |
| rep-d9 frame_first 1 packed | stim | 38 | 28 | 0.0 | 0.0 | yes |
| rep-d9 frame_first 1 packed | xtim | 38 | 34 | 0.0 | 2.0 | yes |
| rep-d9 frame_first 1024 packed | stim | 38 | 28 | 0.0 | 0.0 | yes |
| rep-d9 frame_first 1024 packed | xtim | 38 | 34 | 0.0 | 2.0 | yes |
| rep-d9 frame_first 65536 packed | stim | 38 | 34 | 0.0 | 6.0 | yes |
| rep-d9 frame_first 65536 packed | xtim | 38 | 34 | 0.0 | 2.0 | yes |
| rep-d9 frame_sample 1 default | stim | 38 | 28 | 0.0 | 0.0 | yes |
| rep-d9 frame_sample 1 packed | stim | 38 | 28 | 0.0 | 0.0 | yes |
| rep-d9 frame_sample 1 packed | xtim | 38 | 34 | 0.0 | 2.0 | yes |
| rep-d9 frame_sample 1024 default | stim | 38 | 28 | 0.0 | 0.0 | yes |
| rep-d9 frame_sample 1024 packed | stim | 38 | 28 | 0.0 | 0.0 | yes |
| rep-d9 frame_sample 1024 packed | xtim | 38 | 34 | 0.0 | 2.0 | yes |
| rep-d9 frame_sample 1048576 packed | xtim | 50 | 46 | 11.6 | 13.7 | yes |
| rep-d9 frame_sample 64 default | stim | 38 | 28 | 0.0 | 0.0 | yes |
| rep-d9 frame_sample 64 packed | stim | 38 | 28 | 0.0 | 0.0 | yes |
| rep-d9 frame_sample 64 packed | xtim | 38 | 34 | 0.0 | 2.0 | yes |
| rep-d9 frame_sample 65536 default | stim | 43 | 37 | 5.0 | 9.5 | yes |
| rep-d9 frame_sample 65536 packed | stim | 38 | 34 | 0.0 | 6.0 | yes |
| rep-d9 frame_sample 65536 packed | xtim | 38 | 34 | 0.0 | 2.0 | yes |
| rep-d9 frame_setup | stim | 38 | 28 | 0.0 | 0.0 | yes |
| rep-d9 frame_setup | xtim | 38 | 34 | 0.0 | 2.0 | yes |
| rep-d9 measure_sample 1 default | stim | 38 | 28 | 0.0 | 0.0 | yes |
| rep-d9 measure_sample 1 packed | stim | 38 | 28 | 0.0 | 0.0 | yes |
| rep-d9 measure_sample 1024 default | stim | 38 | 28 | 0.0 | 0.0 | yes |
| rep-d9 measure_sample 1024 packed | stim | 38 | 28 | 0.0 | 0.0 | yes |
| rep-d9 measure_sample 1048576 default | stim | 204 | 125 | 166.4 | 96.7 | no |
| rep-d9 measure_sample 64 default | stim | 38 | 28 | 0.0 | 0.0 | yes |
| rep-d9 measure_sample 64 packed | stim | 38 | 28 | 0.0 | 0.0 | yes |
| rep-d9 measure_sample 65536 default | stim | 48 | 35 | 10.3 | 6.7 | no |
| rep-d9 measure_sample 65536 packed | stim | 40 | 32 | 2.0 | 4.0 | yes |
| rep-d9 one_shot | stim | 38 | 28 | 0.0 | 0.0 | yes |
| rep-d9 one_shot_again | stim | 38 | 28 | 0.0 | 0.0 | yes |
| rot-d11-biased build | stim | 34 | 30 | 0.0 | 2.0 | yes |
| rot-d11-biased build | xtim | 34 | 32 | 0.0 | 4.0 | yes |
| rot-d11-biased decode 1048576 | pymatching | 3398 | 3415 | 3351.6 | 3344.7 | yes |
| rot-d11-biased decoder_setup | pymatching | 94 | 76 | 18.0 | 6.0 | no |
| rot-d11-biased dem | stim | 54 | 32 | 14.0 | 4.0 | no |
| rot-d11-biased dem | xtim | 54 | 44 | 14.0 | 14.0 | yes |
| rot-d11-biased dem_first 1 packed | stim | 54 | 36 | 14.0 | 8.0 | no |
| rot-d11-biased dem_first 1 packed | xtim | 54 | 46 | 14.0 | 14.0 | yes |
| rot-d11-biased dem_first 1024 packed | stim | 54 | 36 | 14.0 | 8.0 | no |
| rot-d11-biased dem_first 1024 packed | xtim | 54 | 46 | 14.0 | 14.0 | yes |
| rot-d11-biased dem_first 65536 packed | xtim | 65 | 51 | 25.4 | 18.8 | no |
| rot-d11-biased dem_sample 1 default | stim | 54 | 34 | 14.0 | 6.0 | no |
| rot-d11-biased dem_sample 1 packed | stim | 54 | 34 | 14.0 | 6.0 | no |
| rot-d11-biased dem_sample 1 packed | xtim | 54 | 46 | 14.0 | 14.0 | yes |
| rot-d11-biased dem_sample 1024 default | stim | 56 | 34 | 16.0 | 6.0 | no |
| rot-d11-biased dem_sample 1024 packed | stim | 54 | 34 | 14.0 | 6.0 | no |
| rot-d11-biased dem_sample 1024 packed | xtim | 54 | 46 | 14.0 | 14.0 | yes |
| rot-d11-biased dem_sample 1048576 packed | xtim | 223 | 206 | 183.2 | 173.8 | no |
| rot-d11-biased dem_sample 64 default | stim | 54 | 34 | 14.0 | 6.0 | no |
| rot-d11-biased dem_sample 64 packed | stim | 54 | 34 | 14.0 | 6.0 | no |
| rot-d11-biased dem_sample 64 packed | xtim | 54 | 46 | 14.0 | 14.0 | yes |
| rot-d11-biased dem_sample 65536 packed | xtim | 65 | 52 | 24.6 | 19.8 | no |
| rot-d11-biased dem_setup | stim | 54 | 36 | 14.0 | 8.0 | no |
| rot-d11-biased dem_setup | xtim | 54 | 46 | 14.0 | 14.0 | yes |
| rot-d11-biased frame_first 1 packed | stim | 40 | 30 | 2.0 | 2.0 | yes |
| rot-d11-biased frame_first 1024 packed | stim | 40 | 30 | 2.0 | 2.0 | yes |
| rot-d11-biased frame_sample 1 default | stim | 40 | 30 | 2.0 | 2.0 | yes |
| rot-d11-biased frame_sample 1 packed | stim | 40 | 30 | 2.0 | 2.0 | yes |
| rot-d11-biased frame_sample 1024 default | stim | 42 | 32 | 4.0 | 4.0 | yes |
| rot-d11-biased frame_sample 1024 packed | stim | 40 | 30 | 2.0 | 2.0 | yes |
| rot-d11-biased frame_sample 64 default | stim | 40 | 30 | 2.0 | 2.0 | yes |
| rot-d11-biased frame_sample 64 packed | stim | 40 | 30 | 2.0 | 2.0 | yes |
| rot-d11-biased frame_setup | stim | 40 | 30 | 2.0 | 2.0 | yes |
| rot-d11-biased measure_sample 1 default | stim | 40 | 30 | 2.0 | 2.0 | yes |
| rot-d11-biased measure_sample 1 packed | stim | 40 | 30 | 2.0 | 2.0 | yes |
| rot-d11-biased measure_sample 1024 default | stim | 44 | 32 | 6.0 | 4.0 | no |
| rot-d11-biased measure_sample 1024 packed | stim | 44 | 30 | 6.0 | 2.0 | no |
| rot-d11-biased measure_sample 1048576 default | stim | 2927 | 1808 | 2888.8 | 1779.8 | no |
| rot-d11-biased measure_sample 64 default | stim | 42 | 30 | 4.0 | 2.0 | no |
| rot-d11-biased measure_sample 64 packed | stim | 40 | 30 | 2.0 | 2.0 | yes |
| rot-d11-biased measure_sample 65536 default | stim | 225 | 141 | 187.4 | 112.7 | no |
| rot-d11-biased measure_sample 65536 packed | stim | 67 | 66 | 29.0 | 37.9 | yes |
| rot-d11-biased one_shot | stim | 40 | 30 | 2.0 | 2.0 | yes |
| rot-d11-biased one_shot_again | stim | 40 | 30 | 2.0 | 2.0 | yes |
| rot-d11-p0.01 build | stim | 34 | 30 | 0.0 | 2.0 | yes |
| rot-d11-p0.01 build | xtim | 34 | 32 | 0.0 | 4.0 | yes |
| rot-d11-p0.01 decode 1024 | pymatching | 96 | 88 | 47.5 | 18.0 | no |
| rot-d11-p0.01 decoder_setup | pymatching | 86 | 82 | 10.0 | 12.0 | yes |
| rot-d11-p0.01 dem | stim | 48 | 36 | 8.0 | 8.0 | yes |
| rot-d11-p0.01 dem | xtim | 48 | 46 | 8.0 | 14.0 | yes |
| rot-d11-p0.01 dem_first 1 packed | stim | 48 | 40 | 8.0 | 12.0 | yes |
| rot-d11-p0.01 dem_first 1 packed | xtim | 48 | 46 | 8.0 | 14.0 | yes |
| rot-d11-p0.01 dem_first 1024 packed | stim | 48 | 40 | 8.0 | 12.0 | yes |
| rot-d11-p0.01 dem_first 1024 packed | xtim | 48 | 46 | 8.0 | 14.0 | yes |
| rot-d11-p0.01 dem_first 65536 packed | xtim | 60 | 57 | 19.9 | 24.5 | yes |
| rot-d11-p0.01 dem_sample 1 default | stim | 48 | 38 | 8.0 | 10.4 | yes |
| rot-d11-p0.01 dem_sample 1 packed | stim | 48 | 38 | 8.0 | 10.1 | yes |
| rot-d11-p0.01 dem_sample 1 packed | xtim | 48 | 46 | 8.0 | 14.0 | yes |
| rot-d11-p0.01 dem_sample 1024 default | stim | 50 | 38 | 10.0 | 10.0 | yes |
| rot-d11-p0.01 dem_sample 1024 packed | stim | 48 | 38 | 8.0 | 10.0 | yes |
| rot-d11-p0.01 dem_sample 1024 packed | xtim | 48 | 46 | 8.0 | 14.0 | yes |
| rot-d11-p0.01 dem_sample 1048576 packed | xtim | 217 | 211 | 176.9 | 179.4 | yes |
| rot-d11-p0.01 dem_sample 64 default | stim | 48 | 38 | 8.0 | 10.0 | yes |
| rot-d11-p0.01 dem_sample 64 packed | stim | 48 | 38 | 8.0 | 10.0 | yes |
| rot-d11-p0.01 dem_sample 64 packed | xtim | 48 | 46 | 8.0 | 14.0 | yes |
| rot-d11-p0.01 dem_sample 65536 packed | xtim | 59 | 58 | 19.0 | 25.6 | yes |
| rot-d11-p0.01 dem_setup | stim | 48 | 40 | 8.0 | 12.0 | yes |
| rot-d11-p0.01 dem_setup | xtim | 48 | 46 | 8.0 | 14.0 | yes |
| rot-d11-p0.01 frame_first 1 packed | stim | 40 | 30 | 2.0 | 2.0 | yes |
| rot-d11-p0.01 frame_first 1024 packed | stim | 40 | 30 | 2.0 | 2.0 | yes |
| rot-d11-p0.01 frame_sample 1 default | stim | 40 | 30 | 2.0 | 2.0 | yes |
| rot-d11-p0.01 frame_sample 1 packed | stim | 40 | 30 | 2.0 | 2.0 | yes |
| rot-d11-p0.01 frame_sample 1024 default | stim | 42 | 32 | 4.0 | 4.0 | yes |
| rot-d11-p0.01 frame_sample 1024 packed | stim | 40 | 30 | 2.0 | 2.0 | yes |
| rot-d11-p0.01 frame_sample 64 default | stim | 40 | 30 | 2.0 | 2.0 | yes |
| rot-d11-p0.01 frame_sample 64 packed | stim | 40 | 30 | 2.0 | 2.0 | yes |
| rot-d11-p0.01 frame_setup | stim | 40 | 30 | 2.0 | 2.0 | yes |
| rot-d11-p0.01 measure_sample 1 default | stim | 40 | 30 | 2.0 | 2.0 | yes |
| rot-d11-p0.01 measure_sample 1 packed | stim | 40 | 30 | 2.0 | 2.0 | yes |
| rot-d11-p0.01 measure_sample 1024 default | stim | 44 | 32 | 6.0 | 4.0 | no |
| rot-d11-p0.01 measure_sample 1024 packed | stim | 40 | 30 | 2.0 | 2.0 | yes |
| rot-d11-p0.01 measure_sample 1048576 default | stim | 2924 | 1807 | 2886.0 | 1778.5 | no |
| rot-d11-p0.01 measure_sample 64 default | stim | 40 | 30 | 2.0 | 2.0 | yes |
| rot-d11-p0.01 measure_sample 64 packed | stim | 40 | 30 | 2.0 | 2.0 | yes |
| rot-d11-p0.01 measure_sample 65536 default | stim | 223 | 141 | 185.2 | 112.7 | no |
| rot-d11-p0.01 measure_sample 65536 packed | stim | 65 | 65 | 26.8 | 37.3 | yes |
| rot-d11-p0.01 one_shot | stim | 40 | 30 | 4.0 | 2.0 | no |
| rot-d11-p0.01 one_shot_again | stim | 40 | 30 | 4.0 | 2.0 | no |
| rot-d11 build | stim | 34 | 30 | 0.0 | 2.0 | yes |
| rot-d11 build | xtim | 34 | 32 | 0.0 | 4.0 | yes |
| rot-d11 decode 1048576 | pymatching | 4646 | 4667 | 4597.9 | 4596.6 | yes |
| rot-d11 decoder_setup | pymatching | 86 | 82 | 10.0 | 12.0 | yes |
| rot-d11 dem | stim | 48 | 36 | 8.0 | 8.0 | yes |
| rot-d11 dem | xtim | 48 | 46 | 8.0 | 14.0 | yes |
| rot-d11 dem_first 1 packed | stim | 48 | 39 | 8.0 | 11.5 | yes |
| rot-d11 dem_first 1 packed | xtim | 48 | 46 | 8.0 | 14.0 | yes |
| rot-d11 dem_first 1024 packed | stim | 48 | 40 | 8.0 | 12.0 | yes |
| rot-d11 dem_first 1024 packed | xtim | 48 | 46 | 8.0 | 14.0 | yes |
| rot-d11 dem_first 65536 packed | xtim | 59 | 56 | 19.4 | 24.0 | yes |
| rot-d11 dem_sample 1 default | stim | 48 | 38 | 8.0 | 10.0 | yes |
| rot-d11 dem_sample 1 packed | stim | 48 | 38 | 8.0 | 10.0 | yes |
| rot-d11 dem_sample 1 packed | xtim | 48 | 46 | 8.0 | 14.0 | yes |
| rot-d11 dem_sample 1024 default | stim | 50 | 38 | 10.0 | 10.0 | yes |
| rot-d11 dem_sample 1024 packed | stim | 48 | 39 | 8.0 | 10.5 | yes |
| rot-d11 dem_sample 1024 packed | xtim | 48 | 46 | 8.0 | 14.0 | yes |
| rot-d11 dem_sample 1048576 packed | xtim | 216 | 211 | 175.5 | 179.5 | yes |
| rot-d11 dem_sample 64 default | stim | 48 | 38 | 8.0 | 10.1 | yes |
| rot-d11 dem_sample 64 packed | stim | 48 | 38 | 8.0 | 10.0 | yes |
| rot-d11 dem_sample 64 packed | xtim | 48 | 46 | 8.0 | 14.0 | yes |
| rot-d11 dem_sample 65536 packed | xtim | 60 | 56 | 19.6 | 24.3 | yes |
| rot-d11 dem_setup | stim | 48 | 40 | 8.0 | 12.2 | yes |
| rot-d11 dem_setup | xtim | 48 | 46 | 8.0 | 14.0 | yes |
| rot-d11 frame_first 1 packed | stim | 40 | 30 | 2.0 | 2.0 | yes |
| rot-d11 frame_first 1024 packed | stim | 40 | 30 | 2.0 | 2.0 | yes |
| rot-d11 frame_sample 1 default | stim | 40 | 30 | 2.0 | 2.0 | yes |
| rot-d11 frame_sample 1 packed | stim | 40 | 30 | 2.0 | 2.0 | yes |
| rot-d11 frame_sample 1024 default | stim | 42 | 32 | 4.0 | 4.0 | yes |
| rot-d11 frame_sample 1024 packed | stim | 40 | 30 | 2.0 | 2.0 | yes |
| rot-d11 frame_sample 64 default | stim | 40 | 30 | 2.0 | 2.0 | yes |
| rot-d11 frame_sample 64 packed | stim | 40 | 30 | 2.0 | 2.0 | yes |
| rot-d11 frame_setup | stim | 40 | 30 | 2.0 | 2.0 | yes |
| rot-d11 measure_sample 1 default | stim | 40 | 30 | 2.0 | 2.0 | yes |
| rot-d11 measure_sample 1 packed | stim | 40 | 30 | 2.0 | 2.0 | yes |
| rot-d11 measure_sample 1024 default | stim | 44 | 32 | 6.0 | 4.0 | no |
| rot-d11 measure_sample 1024 packed | stim | 40 | 30 | 2.0 | 2.0 | yes |
| rot-d11 measure_sample 1048576 default | stim | 2924 | 1808 | 2885.6 | 1779.6 | no |
| rot-d11 measure_sample 64 default | stim | 40 | 30 | 2.0 | 2.0 | yes |
| rot-d11 measure_sample 64 packed | stim | 40 | 30 | 2.0 | 2.0 | yes |
| rot-d11 measure_sample 65536 default | stim | 223 | 141 | 185.1 | 113.4 | no |
| rot-d11 measure_sample 65536 packed | stim | 65 | 65 | 26.9 | 36.7 | yes |
| rot-d11 one_shot | stim | 40 | 30 | 2.0 | 2.0 | yes |
| rot-d11 one_shot_again | stim | 40 | 30 | 4.0 | 2.0 | no |
| rot-d21 build | stim | 42 | 40 | 8.0 | 12.0 | yes |
| rot-d21 decode 65536 | pymatching | 2283 | 2313 | 2236.5 | 2243.1 | yes |
| rot-d21 dem | stim | 100 | 95 | 61.9 | 66.6 | yes |
| rot-d21 dem_sample 1 default | stim | 102 | 107 | 62.0 | 78.9 | yes |
| rot-d21 dem_sample 1 packed | stim | 102 | 107 | 62.0 | 79.3 | yes |
| rot-d21 dem_sample 1024 default | stim | 102 | 105 | 62.0 | 77.4 | yes |
| rot-d21 dem_sample 1024 packed | stim | 102 | 107 | 62.1 | 78.9 | yes |
| rot-d21 dem_sample 1048576 packed | xtim | 1249 | 1282 | 1209.1 | 1249.6 | yes |
| rot-d21 dem_sample 64 default | stim | 102 | 106 | 62.0 | 78.0 | yes |
| rot-d21 dem_sample 64 packed | stim | 102 | 108 | 62.0 | 80.1 | yes |
| rot-d21 frame_first 1 packed | stim | 48 | 40 | 10.0 | 12.0 | yes |
| rot-d21 frame_first 1024 packed | stim | 54 | 46 | 16.0 | 18.0 | yes |
| rot-d21 frame_sample 1 default | stim | 48 | 40 | 10.0 | 12.0 | yes |
| rot-d21 frame_sample 1 packed | stim | 48 | 40 | 10.0 | 12.0 | yes |
| rot-d21 frame_sample 1024 default | stim | 61 | 52 | 23.2 | 23.8 | yes |
| rot-d21 frame_sample 1024 packed | stim | 52 | 44 | 14.0 | 16.0 | yes |
| rot-d21 frame_sample 64 default | stim | 48 | 40 | 10.0 | 12.0 | yes |
| rot-d21 frame_sample 64 packed | stim | 48 | 40 | 10.0 | 12.0 | yes |
| rot-d21 frame_setup | stim | 48 | 40 | 10.0 | 12.0 | yes |
| rot-d21 measure_sample 1 default | stim | 50 | 42 | 12.0 | 14.0 | yes |
| rot-d21 measure_sample 1 packed | stim | 50 | 42 | 12.0 | 14.0 | yes |
| rot-d21 measure_sample 1024 default | stim | 77 | 51 | 38.9 | 23.5 | no |
| rot-d21 measure_sample 1024 packed | stim | 58 | 42 | 20.0 | 14.0 | no |
| rot-d21 measure_sample 64 default | stim | 52 | 42 | 14.0 | 14.0 | yes |
| rot-d21 measure_sample 64 packed | stim | 52 | 42 | 14.0 | 14.0 | yes |
| rot-d21 measure_sample 65536 default | stim | 1268 | 751 | 1230.4 | 722.8 | no |
| rot-d21 measure_sample 65536 packed | stim | 210 | 222 | 171.7 | 194.1 | yes |
| rot-d21 one_shot | stim | 52 | 42 | 14.0 | 14.0 | yes |
| rot-d21 one_shot_again | stim | 52 | 42 | 14.0 | 14.0 | yes |
| rot-d3-r5000 build | stim | 90 | 97 | 56.0 | 69.3 | yes |
| rot-d3-r5000 dem | stim | 264 | 250 | 225.7 | 221.6 | yes |
| rot-d3-r5000 frame_first 1 packed | stim | 103 | 96 | 64.6 | 68.0 | yes |
| rot-d3-r5000 frame_first 1024 packed | stim | 125 | 102 | 87.5 | 73.9 | no |
| rot-d3-r5000 frame_sample 1 default | stim | 96 | 98 | 58.0 | 70.1 | yes |
| rot-d3-r5000 frame_sample 1 packed | stim | 96 | 99 | 58.0 | 70.6 | yes |
| rot-d3-r5000 frame_sample 1024 default | stim | 138 | 131 | 99.5 | 103.4 | yes |
| rot-d3-r5000 frame_sample 1024 packed | stim | 101 | 97 | 63.1 | 69.1 | yes |
| rot-d3-r5000 frame_sample 64 default | stim | 96 | 97 | 58.0 | 69.1 | yes |
| rot-d3-r5000 frame_sample 64 packed | stim | 96 | 99 | 58.0 | 70.7 | yes |
| rot-d3-r5000 frame_setup | stim | 102 | 96 | 64.0 | 68.0 | yes |
| rot-d3-r5000 loop_dem | stim | 232 | 136 | 192.2 | 108.0 | no |
| rot-d3-r5000 measure_sample 1 default | stim | 94 | 111 | 56.0 | 83.1 | yes |
| rot-d3-r5000 measure_sample 1 packed | stim | 94 | 110 | 56.3 | 81.8 | yes |
| rot-d3-r5000 measure_sample 1024 default | stim | 197 | 119 | 159.1 | 91.1 | no |
| rot-d3-r5000 measure_sample 1024 packed | stim | 122 | 110 | 83.6 | 82.4 | yes |
| rot-d3-r5000 measure_sample 64 default | stim | 106 | 110 | 68.2 | 81.9 | yes |
| rot-d3-r5000 measure_sample 64 packed | stim | 101 | 110 | 63.5 | 81.8 | yes |
| rot-d3-r5000 one_shot | stim | 120 | 116 | 82.0 | 88.0 | yes |
| rot-d3-r5000 one_shot_again | stim | 118 | 116 | 80.0 | 88.0 | yes |
| rot-d3-r5000 read | stim | 142 | 136 | 108.0 | 108.0 | yes |
| rot-d3 build | stim | 36 | 28 | 0.0 | 0.0 | yes |
| rot-d3 build | xtim | 36 | 28 | 0.0 | 0.0 | yes |
| rot-d3 decoder_setup | pymatching | 76 | 70 | 0.0 | 0.0 | yes |
| rot-d3 dem | stim | 38 | 28 | 0.0 | 0.0 | yes |
| rot-d3 dem | xtim | 38 | 32 | 0.0 | 0.0 | yes |
| rot-d3 dem_first 1 packed | stim | 40 | 28 | 0.0 | 0.0 | yes |
| rot-d3 dem_first 1 packed | xtim | 40 | 32 | 0.0 | 0.0 | yes |
| rot-d3 dem_first 1024 packed | stim | 40 | 28 | 0.0 | 0.0 | yes |
| rot-d3 dem_first 1024 packed | xtim | 40 | 32 | 0.0 | 0.0 | yes |
| rot-d3 dem_first 65536 packed | stim | 40 | 32 | 0.0 | 4.0 | yes |
| rot-d3 dem_first 65536 packed | xtim | 40 | 32 | 0.0 | 0.0 | yes |
| rot-d3 dem_sample 1 default | stim | 40 | 28 | 0.0 | 0.0 | yes |
| rot-d3 dem_sample 1 packed | stim | 40 | 28 | 0.0 | 0.0 | yes |
| rot-d3 dem_sample 1 packed | xtim | 40 | 32 | 0.0 | 0.0 | yes |
| rot-d3 dem_sample 1024 default | stim | 40 | 28 | 0.0 | 0.0 | yes |
| rot-d3 dem_sample 1024 packed | stim | 40 | 28 | 0.0 | 0.0 | yes |
| rot-d3 dem_sample 1024 packed | xtim | 40 | 32 | 0.0 | 0.0 | yes |
| rot-d3 dem_sample 1048576 packed | xtim | 44 | 36 | 4.3 | 4.2 | yes |
| rot-d3 dem_sample 64 default | stim | 40 | 28 | 0.0 | 0.0 | yes |
| rot-d3 dem_sample 64 packed | stim | 40 | 28 | 0.0 | 0.0 | yes |
| rot-d3 dem_sample 64 packed | xtim | 40 | 32 | 0.0 | 0.0 | yes |
| rot-d3 dem_sample 65536 default | stim | 40 | 34 | 0.0 | 6.0 | yes |
| rot-d3 dem_sample 65536 packed | stim | 40 | 32 | 0.0 | 4.0 | yes |
| rot-d3 dem_sample 65536 packed | xtim | 40 | 32 | 0.0 | 0.0 | yes |
| rot-d3 dem_setup | stim | 40 | 28 | 0.0 | 0.0 | yes |
| rot-d3 dem_setup | xtim | 40 | 32 | 0.0 | 0.0 | yes |
| rot-d3 frame_first 1 packed | stim | 38 | 28 | 0.0 | 0.0 | yes |
| rot-d3 frame_first 1 packed | xtim | 38 | 34 | 0.0 | 2.0 | yes |
| rot-d3 frame_first 1024 packed | stim | 38 | 28 | 0.0 | 0.0 | yes |
| rot-d3 frame_first 1024 packed | xtim | 38 | 34 | 0.0 | 2.0 | yes |
| rot-d3 frame_first 65536 packed | stim | 38 | 34 | 0.0 | 6.0 | yes |
| rot-d3 frame_first 65536 packed | xtim | 38 | 34 | 0.0 | 2.0 | yes |
| rot-d3 frame_sample 1 default | stim | 38 | 28 | 0.0 | 0.0 | yes |
| rot-d3 frame_sample 1 packed | stim | 38 | 28 | 0.0 | 0.0 | yes |
| rot-d3 frame_sample 1 packed | xtim | 38 | 34 | 0.0 | 2.0 | yes |
| rot-d3 frame_sample 1024 default | stim | 38 | 28 | 0.0 | 0.0 | yes |
| rot-d3 frame_sample 1024 packed | stim | 38 | 28 | 0.0 | 0.0 | yes |
| rot-d3 frame_sample 1024 packed | xtim | 38 | 34 | 0.0 | 2.0 | yes |
| rot-d3 frame_sample 1048576 packed | xtim | 41 | 38 | 3.4 | 6.0 | yes |
| rot-d3 frame_sample 64 default | stim | 38 | 28 | 0.0 | 0.0 | yes |
| rot-d3 frame_sample 64 packed | stim | 38 | 28 | 0.0 | 0.0 | yes |
| rot-d3 frame_sample 64 packed | xtim | 38 | 34 | 0.0 | 2.0 | yes |
| rot-d3 frame_sample 65536 default | stim | 40 | 34 | 2.0 | 6.0 | yes |
| rot-d3 frame_sample 65536 packed | stim | 38 | 34 | 0.0 | 6.0 | yes |
| rot-d3 frame_sample 65536 packed | xtim | 38 | 34 | 0.0 | 2.0 | yes |
| rot-d3 frame_setup | stim | 38 | 28 | 0.0 | 0.0 | yes |
| rot-d3 frame_setup | xtim | 38 | 34 | 0.0 | 2.0 | yes |
| rot-d3 measure_sample 1 default | stim | 38 | 28 | 0.0 | 0.0 | yes |
| rot-d3 measure_sample 1 packed | stim | 38 | 28 | 0.0 | 0.0 | yes |
| rot-d3 measure_sample 1024 default | stim | 38 | 28 | 0.0 | 0.0 | yes |
| rot-d3 measure_sample 1024 packed | stim | 38 | 28 | 0.0 | 0.0 | yes |
| rot-d3 measure_sample 1048576 default | stim | 106 | 93 | 68.2 | 65.2 | no |
| rot-d3 measure_sample 64 default | stim | 38 | 28 | 0.0 | 0.0 | yes |
| rot-d3 measure_sample 64 packed | stim | 38 | 28 | 0.0 | 0.0 | yes |
| rot-d3 measure_sample 65536 default | stim | 43 | 32 | 5.4 | 4.0 | no |
| rot-d3 measure_sample 65536 packed | stim | 38 | 32 | 0.0 | 4.0 | yes |
| rot-d3 one_shot | stim | 36 | 28 | 0.0 | 0.0 | yes |
| rot-d3 one_shot_again | stim | 38 | 28 | 0.0 | 0.0 | yes |
| rot-d5-r1000 build | stim | 58 | 57 | 24.0 | 28.9 | yes |
| rot-d5-r1000 decode 65536 | pymatching | 5153 | 5169 | 5105.2 | 5098.9 | yes |
| rot-d5-r1000 dem | stim | 198 | 164 | 158.4 | 136.2 | no |
| rot-d5-r1000 dem_sample 1 default | stim | 198 | 196 | 157.7 | 168.2 | yes |
| rot-d5-r1000 dem_sample 1 packed | stim | 197 | 196 | 157.3 | 167.7 | yes |
| rot-d5-r1000 dem_sample 1024 default | stim | 197 | 195 | 157.4 | 167.1 | yes |
| rot-d5-r1000 dem_sample 1024 packed | stim | 198 | 194 | 158.4 | 166.0 | yes |
| rot-d5-r1000 dem_sample 64 default | stim | 198 | 196 | 158.2 | 167.9 | yes |
| rot-d5-r1000 dem_sample 64 packed | stim | 198 | 194 | 158.4 | 165.8 | yes |
| rot-d5-r1000 frame_first 1 packed | stim | 68 | 56 | 30.0 | 28.5 | yes |
| rot-d5-r1000 frame_first 1024 packed | stim | 79 | 68 | 40.7 | 40.1 | yes |
| rot-d5-r1000 frame_sample 1 default | stim | 64 | 60 | 26.0 | 32.4 | yes |
| rot-d5-r1000 frame_sample 1 packed | stim | 64 | 60 | 26.0 | 32.0 | yes |
| rot-d5-r1000 frame_sample 1024 default | stim | 94 | 83 | 55.8 | 55.1 | yes |
| rot-d5-r1000 frame_sample 1024 packed | stim | 74 | 59 | 36.3 | 31.3 | no |
| rot-d5-r1000 frame_sample 64 default | stim | 64 | 59 | 26.0 | 31.4 | yes |
| rot-d5-r1000 frame_sample 64 packed | stim | 64 | 60 | 26.0 | 32.3 | yes |
| rot-d5-r1000 frame_setup | stim | 68 | 56 | 30.0 | 28.0 | no |
| rot-d5-r1000 loop_dem | stim | 185 | 72 | 144.7 | 44.0 | no |
| rot-d5-r1000 measure_sample 1 default | stim | 66 | 66 | 28.3 | 38.4 | yes |
| rot-d5-r1000 measure_sample 1 packed | stim | 66 | 66 | 28.1 | 38.4 | yes |
| rot-d5-r1000 measure_sample 1024 default | stim | 129 | 79 | 91.0 | 51.2 | no |
| rot-d5-r1000 measure_sample 1024 packed | stim | 84 | 67 | 46.2 | 39.4 | no |
| rot-d5-r1000 measure_sample 64 default | stim | 73 | 66 | 35.4 | 38.3 | yes |
| rot-d5-r1000 measure_sample 64 packed | stim | 70 | 66 | 31.8 | 38.1 | yes |
| rot-d5-r1000 measure_sample 65536 default | stim | 3087 | 1812 | 3048.6 | 1784.2 | no |
| rot-d5-r1000 one_shot | stim | 72 | 66 | 34.0 | 38.0 | yes |
| rot-d5-r1000 one_shot_again | stim | 72 | 66 | 34.0 | 38.2 | yes |
| rot-d5-r1000 read | stim | 78 | 72 | 44.0 | 44.4 | yes |
| rot-d5 build | stim | 34 | 28 | 0.0 | 0.0 | yes |
| rot-d5 build | xtim | 34 | 28 | 0.0 | 0.0 | yes |
| rot-d5 decoder_setup | pymatching | 76 | 70 | 0.0 | 0.0 | yes |
| rot-d5 dem | stim | 40 | 28 | 0.0 | 0.0 | yes |
| rot-d5 dem | xtim | 40 | 32 | 0.0 | 2.0 | yes |
| rot-d5 dem_first 1 packed | stim | 40 | 28 | 0.0 | 0.0 | yes |
| rot-d5 dem_first 1 packed | xtim | 40 | 34 | 0.0 | 2.0 | yes |
| rot-d5 dem_first 1024 packed | stim | 40 | 28 | 0.0 | 0.0 | yes |
| rot-d5 dem_first 1024 packed | xtim | 40 | 34 | 0.0 | 2.0 | yes |
| rot-d5 dem_first 65536 packed | xtim | 40 | 34 | 0.0 | 2.0 | yes |
| rot-d5 dem_sample 1 default | stim | 40 | 28 | 0.0 | 0.0 | yes |
| rot-d5 dem_sample 1 packed | stim | 40 | 28 | 0.0 | 0.0 | yes |
| rot-d5 dem_sample 1 packed | xtim | 40 | 34 | 0.0 | 2.0 | yes |
| rot-d5 dem_sample 1024 default | stim | 40 | 28 | 0.0 | 0.0 | yes |
| rot-d5 dem_sample 1024 packed | stim | 40 | 28 | 0.0 | 0.0 | yes |
| rot-d5 dem_sample 1024 packed | xtim | 40 | 34 | 0.0 | 2.0 | yes |
| rot-d5 dem_sample 1048576 packed | xtim | 56 | 50 | 16.1 | 17.9 | yes |
| rot-d5 dem_sample 64 default | stim | 40 | 28 | 0.0 | 0.0 | yes |
| rot-d5 dem_sample 64 packed | stim | 40 | 28 | 0.0 | 0.0 | yes |
| rot-d5 dem_sample 64 packed | xtim | 40 | 34 | 0.0 | 2.0 | yes |
| rot-d5 dem_sample 65536 packed | xtim | 40 | 34 | 0.0 | 2.0 | yes |
| rot-d5 dem_setup | stim | 40 | 28 | 0.0 | 0.0 | yes |
| rot-d5 dem_setup | xtim | 40 | 34 | 0.0 | 2.0 | yes |
| rot-d5 frame_first 1 packed | stim | 38 | 28 | 0.0 | 0.0 | yes |
| rot-d5 frame_first 1 packed | xtim | 38 | 36 | 0.0 | 4.0 | yes |
| rot-d5 frame_first 1024 packed | stim | 38 | 28 | 0.0 | 0.0 | yes |
| rot-d5 frame_first 1024 packed | xtim | 38 | 36 | 0.0 | 4.0 | yes |
| rot-d5 frame_first 65536 packed | stim | 40 | 36 | 2.0 | 8.2 | yes |
| rot-d5 frame_first 65536 packed | xtim | 40 | 36 | 2.0 | 4.0 | yes |
| rot-d5 frame_sample 1 default | stim | 38 | 28 | 0.0 | 0.0 | yes |
| rot-d5 frame_sample 1 packed | stim | 38 | 28 | 0.0 | 0.0 | yes |
| rot-d5 frame_sample 1 packed | xtim | 38 | 36 | 0.0 | 4.0 | yes |
| rot-d5 frame_sample 1024 default | stim | 38 | 28 | 0.0 | 0.0 | yes |
| rot-d5 frame_sample 1024 packed | stim | 38 | 28 | 0.0 | 0.0 | yes |
| rot-d5 frame_sample 1024 packed | xtim | 38 | 36 | 0.0 | 4.0 | yes |
| rot-d5 frame_sample 1048576 packed | xtim | 55 | 52 | 16.7 | 20.0 | yes |
| rot-d5 frame_sample 64 default | stim | 38 | 28 | 0.0 | 0.0 | yes |
| rot-d5 frame_sample 64 packed | stim | 38 | 28 | 0.0 | 0.0 | yes |
| rot-d5 frame_sample 64 packed | xtim | 38 | 36 | 0.0 | 4.0 | yes |
| rot-d5 frame_sample 65536 default | stim | 46 | 43 | 7.7 | 15.4 | yes |
| rot-d5 frame_sample 65536 packed | stim | 40 | 37 | 2.0 | 8.6 | yes |
| rot-d5 frame_sample 65536 packed | xtim | 40 | 36 | 2.0 | 4.0 | yes |
| rot-d5 frame_setup | stim | 38 | 28 | 0.0 | 0.0 | yes |
| rot-d5 frame_setup | xtim | 38 | 36 | 0.0 | 4.0 | yes |
| rot-d5 measure_sample 1 default | stim | 38 | 28 | 0.0 | 0.0 | yes |
| rot-d5 measure_sample 1 packed | stim | 38 | 28 | 0.0 | 0.0 | yes |
| rot-d5 measure_sample 1024 default | stim | 38 | 28 | 0.0 | 0.0 | yes |
| rot-d5 measure_sample 1024 packed | stim | 38 | 28 | 0.0 | 0.0 | yes |
| rot-d5 measure_sample 1048576 default | stim | 331 | 222 | 292.8 | 194.1 | no |
| rot-d5 measure_sample 64 default | stim | 38 | 28 | 0.0 | 0.0 | yes |
| rot-d5 measure_sample 64 packed | stim | 38 | 28 | 0.0 | 0.0 | yes |
| rot-d5 measure_sample 65536 default | stim | 58 | 41 | 20.4 | 13.0 | no |
| rot-d5 measure_sample 65536 packed | stim | 40 | 35 | 2.0 | 7.1 | yes |
| rot-d5 one_shot | stim | 36 | 28 | 0.0 | 0.0 | yes |
| rot-d5 one_shot_again | stim | 38 | 28 | 0.0 | 0.0 | yes |
