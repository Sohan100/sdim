# Peak memory of the cells not won, total and what the cell adds (MiB)

d is what the cell's input and call add after everything they load is loaded. "Only loading" says that sdim's d is not above the other's by more than 3 % of the other's total.

- pymatching: 11 of 14 cells not won come only from what is loaded
- stim: 281 of 354 cells not won come only from what is loaded
- xtim: 116 of 120 cells not won come only from what is loaded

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
| fresh-rot-d11 frame_sample 1048576 packed | xtim | 210 | 219 | 171.8 | 187.1 | yes |
| fresh-rot-d11 frame_sample 64 default | stim | 40 | 30 | 2.0 | 2.0 | yes |
| fresh-rot-d11 frame_sample 64 packed | stim | 40 | 30 | 2.0 | 2.0 | yes |
| fresh-rot-d11 frame_setup | stim | 40 | 30 | 2.0 | 2.0 | yes |
| fresh-rot-d11 measure_sample 1 default | stim | 42 | 30 | 4.0 | 2.0 | no |
| fresh-rot-d11 measure_sample 1 packed | stim | 42 | 30 | 4.0 | 2.0 | no |
| fresh-rot-d11 measure_sample 1024 default | stim | 45 | 32 | 7.1 | 4.0 | no |
| fresh-rot-d11 measure_sample 1024 packed | stim | 42 | 30 | 4.0 | 2.0 | no |
| fresh-rot-d11 measure_sample 1048576 default | stim | 2925 | 1806 | 2886.8 | 1778.4 | no |
| fresh-rot-d11 measure_sample 64 default | stim | 42 | 30 | 4.0 | 2.0 | no |
| fresh-rot-d11 measure_sample 64 packed | stim | 42 | 30 | 4.0 | 2.0 | no |
| fresh-rot-d11 measure_sample 65536 default | stim | 222 | 141 | 184.4 | 113.2 | no |
| fresh-rot-d11 one_shot | stim | 40 | 32 | 4.0 | 4.0 | yes |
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
| fresh-rot-d5 frame_sample 1048576 packed | xtim | 54 | 50 | 15.8 | 18.0 | yes |
| fresh-rot-d5 frame_sample 64 default | stim | 38 | 28 | 0.0 | 0.0 | yes |
| fresh-rot-d5 frame_sample 64 packed | stim | 38 | 28 | 0.0 | 0.0 | yes |
| fresh-rot-d5 frame_sample 64 packed | xtim | 38 | 34 | 0.0 | 2.0 | yes |
| fresh-rot-d5 frame_sample 65536 default | stim | 47 | 45 | 8.7 | 16.9 | yes |
| fresh-rot-d5 frame_sample 65536 packed | stim | 40 | 38 | 2.0 | 10.1 | yes |
| fresh-rot-d5 frame_sample 65536 packed | xtim | 40 | 36 | 2.0 | 4.0 | yes |
| fresh-rot-d5 frame_setup | stim | 38 | 28 | 0.0 | 0.0 | yes |
| fresh-rot-d5 frame_setup | xtim | 38 | 34 | 0.0 | 2.0 | yes |
| fresh-rot-d5 measure_sample 1 default | stim | 38 | 28 | 0.0 | 0.0 | yes |
| fresh-rot-d5 measure_sample 1 packed | stim | 38 | 28 | 0.0 | 0.0 | yes |
| fresh-rot-d5 measure_sample 1024 default | stim | 38 | 28 | 0.0 | 0.0 | yes |
| fresh-rot-d5 measure_sample 1024 packed | stim | 38 | 28 | 0.0 | 0.0 | yes |
| fresh-rot-d5 measure_sample 1048576 default | stim | 330 | 221 | 291.7 | 193.2 | no |
| fresh-rot-d5 measure_sample 64 default | stim | 38 | 28 | 0.0 | 0.0 | yes |
| fresh-rot-d5 measure_sample 64 packed | stim | 38 | 28 | 0.0 | 0.0 | yes |
| fresh-rot-d5 measure_sample 65536 default | stim | 59 | 41 | 20.7 | 12.6 | no |
| fresh-rot-d5 measure_sample 65536 packed | stim | 40 | 36 | 2.0 | 8.0 | yes |
| fresh-rot-d5 one_shot | stim | 38 | 28 | 0.0 | 0.0 | yes |
| fresh-rot-d5 one_shot_again | stim | 38 | 28 | 0.0 | 0.0 | yes |
| rep-d81 build | stim | 38 | 34 | 4.0 | 6.0 | yes |
| rep-d81 build | xtim | 38 | 45 | 4.0 | 17.1 | yes |
| rep-d81 decoder_setup | pymatching | 104 | 82 | 28.0 | 12.0 | no |
| rep-d81 dem | stim | 68 | 40 | 28.0 | 12.0 | no |
| rep-d81 dem | xtim | 68 | 68 | 28.0 | 38.1 | yes |
| rep-d81 dem_first 1 packed | stim | 68 | 42 | 28.0 | 14.1 | no |
| rep-d81 dem_first 1 packed | xtim | 68 | 72 | 28.0 | 39.6 | yes |
| rep-d81 dem_first 1024 packed | stim | 68 | 42 | 28.0 | 14.0 | no |
| rep-d81 dem_first 1024 packed | xtim | 68 | 71 | 28.0 | 38.9 | yes |
| rep-d81 dem_first 65536 packed | xtim | 118 | 118 | 77.9 | 86.1 | yes |
| rep-d81 dem_sample 1 default | stim | 68 | 42 | 28.0 | 14.0 | no |
| rep-d81 dem_sample 1 packed | stim | 68 | 42 | 28.0 | 14.0 | no |
| rep-d81 dem_sample 1 packed | xtim | 68 | 72 | 28.0 | 39.7 | yes |
| rep-d81 dem_sample 1024 default | stim | 73 | 47 | 33.4 | 19.5 | no |
| rep-d81 dem_sample 1024 packed | stim | 68 | 42 | 28.0 | 14.0 | no |
| rep-d81 dem_sample 1024 packed | xtim | 68 | 72 | 28.0 | 39.5 | yes |
| rep-d81 dem_sample 1048576 packed | xtim | 889 | 886 | 849.0 | 853.9 | yes |
| rep-d81 dem_sample 64 default | stim | 68 | 42 | 28.0 | 14.0 | no |
| rep-d81 dem_sample 64 packed | stim | 68 | 42 | 28.0 | 14.0 | no |
| rep-d81 dem_sample 64 packed | xtim | 68 | 72 | 28.0 | 40.3 | yes |
| rep-d81 dem_sample 65536 packed | xtim | 119 | 117 | 78.6 | 85.2 | yes |
| rep-d81 dem_setup | stim | 68 | 42 | 28.0 | 14.0 | no |
| rep-d81 dem_setup | xtim | 68 | 72 | 28.0 | 40.0 | yes |
| rep-d81 frame_first 1 packed | stim | 44 | 34 | 6.0 | 6.0 | yes |
| rep-d81 frame_first 1024 packed | stim | 46 | 38 | 8.0 | 10.0 | yes |
| rep-d81 frame_sample 1 default | stim | 44 | 34 | 6.0 | 6.0 | yes |
| rep-d81 frame_sample 1 packed | stim | 44 | 34 | 6.0 | 6.0 | yes |
| rep-d81 frame_sample 1024 default | stim | 51 | 44 | 13.4 | 16.0 | yes |
| rep-d81 frame_sample 1024 packed | stim | 46 | 36 | 8.0 | 8.0 | yes |
| rep-d81 frame_sample 64 default | stim | 44 | 34 | 6.0 | 6.0 | yes |
| rep-d81 frame_sample 64 packed | stim | 44 | 34 | 6.0 | 6.0 | yes |
| rep-d81 frame_setup | stim | 44 | 36 | 6.0 | 8.0 | yes |
| rep-d81 measure_sample 1 default | stim | 44 | 36 | 6.0 | 8.0 | yes |
| rep-d81 measure_sample 1 packed | stim | 44 | 36 | 6.0 | 8.0 | yes |
| rep-d81 measure_sample 1024 default | stim | 62 | 43 | 24.3 | 15.5 | no |
| rep-d81 measure_sample 1024 packed | stim | 50 | 36 | 12.0 | 8.0 | no |
| rep-d81 measure_sample 64 default | stim | 46 | 36 | 8.0 | 8.0 | yes |
| rep-d81 measure_sample 64 packed | stim | 46 | 36 | 8.0 | 8.0 | yes |
| rep-d81 measure_sample 65536 default | stim | 870 | 509 | 832.2 | 481.5 | no |
| rep-d81 measure_sample 65536 packed | stim | 151 | 151 | 112.5 | 122.9 | yes |
| rep-d81 one_shot | stim | 46 | 36 | 8.0 | 8.0 | yes |
| rep-d81 one_shot_again | stim | 46 | 36 | 8.0 | 8.0 | yes |
| rep-d9 build | stim | 34 | 28 | 0.0 | 0.0 | yes |
| rep-d9 build | xtim | 34 | 28 | 0.0 | 0.0 | yes |
| rep-d9 decoder_setup | pymatching | 76 | 70 | 0.0 | 0.0 | yes |
| rep-d9 dem | stim | 40 | 28 | 0.0 | 0.0 | yes |
| rep-d9 dem | xtim | 40 | 30 | 0.0 | 0.0 | yes |
| rep-d9 dem_first 1 packed | stim | 40 | 28 | 0.0 | 0.0 | yes |
| rep-d9 dem_first 1 packed | xtim | 40 | 32 | 0.0 | 0.0 | yes |
| rep-d9 dem_first 1024 packed | stim | 38 | 28 | 0.0 | 0.0 | yes |
| rep-d9 dem_first 1024 packed | xtim | 38 | 32 | 0.0 | 0.0 | yes |
| rep-d9 dem_first 65536 packed | stim | 40 | 32 | 0.0 | 4.0 | yes |
| rep-d9 dem_first 65536 packed | xtim | 40 | 34 | 0.0 | 2.0 | yes |
| rep-d9 dem_sample 1 default | stim | 40 | 28 | 0.0 | 0.0 | yes |
| rep-d9 dem_sample 1 packed | stim | 38 | 28 | 0.0 | 0.0 | yes |
| rep-d9 dem_sample 1 packed | xtim | 38 | 32 | 0.0 | 0.0 | yes |
| rep-d9 dem_sample 1024 default | stim | 40 | 28 | 0.0 | 0.0 | yes |
| rep-d9 dem_sample 1024 packed | stim | 40 | 28 | 0.0 | 0.0 | yes |
| rep-d9 dem_sample 1024 packed | xtim | 40 | 32 | 0.0 | 0.0 | yes |
| rep-d9 dem_sample 1048576 packed | xtim | 51 | 44 | 11.4 | 12.0 | yes |
| rep-d9 dem_sample 64 default | stim | 40 | 28 | 0.0 | 0.0 | yes |
| rep-d9 dem_sample 64 packed | stim | 40 | 28 | 0.0 | 0.0 | yes |
| rep-d9 dem_sample 64 packed | xtim | 40 | 32 | 0.0 | 0.0 | yes |
| rep-d9 dem_sample 65536 default | stim | 46 | 37 | 5.6 | 8.6 | yes |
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
| rep-d9 frame_sample 1048576 packed | xtim | 50 | 46 | 11.9 | 13.8 | yes |
| rep-d9 frame_sample 64 default | stim | 38 | 28 | 0.0 | 0.0 | yes |
| rep-d9 frame_sample 64 packed | stim | 38 | 28 | 0.0 | 0.0 | yes |
| rep-d9 frame_sample 64 packed | xtim | 38 | 34 | 0.0 | 2.0 | yes |
| rep-d9 frame_sample 65536 default | stim | 44 | 38 | 6.1 | 10.2 | yes |
| rep-d9 frame_sample 65536 packed | stim | 38 | 34 | 0.0 | 6.0 | yes |
| rep-d9 frame_sample 65536 packed | xtim | 38 | 34 | 0.0 | 2.0 | yes |
| rep-d9 frame_setup | stim | 38 | 28 | 0.0 | 0.0 | yes |
| rep-d9 frame_setup | xtim | 38 | 34 | 0.0 | 2.0 | yes |
| rep-d9 measure_sample 1 default | stim | 38 | 28 | 0.0 | 0.0 | yes |
| rep-d9 measure_sample 1 packed | stim | 38 | 28 | 0.0 | 0.0 | yes |
| rep-d9 measure_sample 1024 default | stim | 38 | 28 | 0.0 | 0.0 | yes |
| rep-d9 measure_sample 1024 packed | stim | 38 | 28 | 0.0 | 0.0 | yes |
| rep-d9 measure_sample 1048576 default | stim | 201 | 126 | 163.4 | 98.3 | no |
| rep-d9 measure_sample 64 default | stim | 38 | 28 | 0.0 | 0.0 | yes |
| rep-d9 measure_sample 64 packed | stim | 38 | 28 | 0.0 | 0.0 | yes |
| rep-d9 measure_sample 65536 default | stim | 49 | 34 | 11.3 | 5.8 | no |
| rep-d9 measure_sample 65536 packed | stim | 40 | 32 | 2.0 | 4.0 | yes |
| rep-d9 one_shot | stim | 38 | 28 | 0.0 | 0.0 | yes |
| rep-d9 one_shot_again | stim | 38 | 28 | 0.0 | 0.0 | yes |
| rot-d11-biased build | stim | 36 | 30 | 2.0 | 2.0 | yes |
| rot-d11-biased build | xtim | 36 | 32 | 2.0 | 4.0 | yes |
| rot-d11-biased decode 1048576 | pymatching | 3401 | 3415 | 3354.9 | 3344.9 | yes |
| rot-d11-biased decoder_setup | pymatching | 92 | 76 | 16.0 | 6.0 | no |
| rot-d11-biased dem | stim | 54 | 32 | 14.0 | 4.0 | no |
| rot-d11-biased dem | xtim | 54 | 46 | 14.0 | 14.0 | yes |
| rot-d11-biased dem_first 1 packed | stim | 54 | 36 | 14.0 | 8.0 | no |
| rot-d11-biased dem_first 1 packed | xtim | 54 | 46 | 14.0 | 14.0 | yes |
| rot-d11-biased dem_first 1024 packed | stim | 54 | 36 | 14.0 | 8.0 | no |
| rot-d11-biased dem_first 1024 packed | xtim | 54 | 46 | 14.0 | 14.0 | yes |
| rot-d11-biased dem_first 65536 packed | xtim | 65 | 52 | 25.4 | 19.5 | no |
| rot-d11-biased dem_sample 1 default | stim | 54 | 34 | 14.0 | 6.0 | no |
| rot-d11-biased dem_sample 1 packed | stim | 54 | 34 | 16.0 | 6.0 | no |
| rot-d11-biased dem_sample 1 packed | xtim | 54 | 46 | 16.0 | 14.0 | no |
| rot-d11-biased dem_sample 1024 default | stim | 56 | 34 | 16.0 | 6.0 | no |
| rot-d11-biased dem_sample 1024 packed | stim | 54 | 34 | 14.0 | 6.0 | no |
| rot-d11-biased dem_sample 1024 packed | xtim | 54 | 46 | 14.0 | 14.0 | yes |
| rot-d11-biased dem_sample 1048576 packed | xtim | 223 | 207 | 183.3 | 174.7 | no |
| rot-d11-biased dem_sample 64 default | stim | 54 | 34 | 14.0 | 6.0 | no |
| rot-d11-biased dem_sample 64 packed | stim | 54 | 34 | 14.0 | 6.0 | no |
| rot-d11-biased dem_sample 64 packed | xtim | 54 | 46 | 14.0 | 14.0 | yes |
| rot-d11-biased dem_sample 65536 packed | xtim | 67 | 52 | 26.6 | 20.0 | no |
| rot-d11-biased dem_setup | stim | 54 | 36 | 14.0 | 8.0 | no |
| rot-d11-biased dem_setup | xtim | 54 | 46 | 14.0 | 14.0 | yes |
| rot-d11-biased frame_first 1 packed | stim | 40 | 30 | 2.0 | 2.0 | yes |
| rot-d11-biased frame_first 1024 packed | stim | 42 | 30 | 4.0 | 2.0 | no |
| rot-d11-biased frame_sample 1 default | stim | 40 | 30 | 2.0 | 2.0 | yes |
| rot-d11-biased frame_sample 1 packed | stim | 40 | 30 | 2.0 | 2.0 | yes |
| rot-d11-biased frame_sample 1024 default | stim | 42 | 32 | 4.0 | 4.0 | yes |
| rot-d11-biased frame_sample 1024 packed | stim | 40 | 30 | 2.0 | 2.0 | yes |
| rot-d11-biased frame_sample 1048576 packed | xtim | 209 | 219 | 171.2 | 187.2 | yes |
| rot-d11-biased frame_sample 64 default | stim | 40 | 30 | 2.0 | 2.0 | yes |
| rot-d11-biased frame_sample 64 packed | stim | 40 | 30 | 2.0 | 2.0 | yes |
| rot-d11-biased frame_setup | stim | 40 | 30 | 2.0 | 2.0 | yes |
| rot-d11-biased measure_sample 1 default | stim | 40 | 30 | 2.0 | 2.0 | yes |
| rot-d11-biased measure_sample 1 packed | stim | 40 | 30 | 2.0 | 2.0 | yes |
| rot-d11-biased measure_sample 1024 default | stim | 46 | 32 | 8.0 | 4.0 | no |
| rot-d11-biased measure_sample 1024 packed | stim | 42 | 30 | 4.0 | 2.0 | no |
| rot-d11-biased measure_sample 1048576 default | stim | 2925 | 1808 | 2886.9 | 1779.7 | no |
| rot-d11-biased measure_sample 64 default | stim | 42 | 30 | 4.0 | 2.0 | no |
| rot-d11-biased measure_sample 64 packed | stim | 40 | 30 | 2.0 | 2.0 | yes |
| rot-d11-biased measure_sample 65536 default | stim | 223 | 140 | 185.0 | 112.3 | no |
| rot-d11-biased measure_sample 65536 packed | stim | 65 | 66 | 26.5 | 37.9 | yes |
| rot-d11-biased one_shot | stim | 40 | 30 | 2.0 | 2.0 | yes |
| rot-d11-biased one_shot_again | stim | 40 | 30 | 2.0 | 2.0 | yes |
| rot-d11-p0.01 build | stim | 34 | 30 | 0.0 | 2.0 | yes |
| rot-d11-p0.01 build | xtim | 34 | 32 | 0.0 | 4.0 | yes |
| rot-d11-p0.01 decode 1024 | pymatching | 96 | 88 | 50.4 | 17.5 | no |
| rot-d11-p0.01 decoder_setup | pymatching | 86 | 82 | 10.0 | 11.8 | yes |
| rot-d11-p0.01 dem | stim | 48 | 36 | 8.0 | 8.0 | yes |
| rot-d11-p0.01 dem | xtim | 48 | 44 | 8.0 | 14.0 | yes |
| rot-d11-p0.01 dem_first 1 packed | stim | 48 | 40 | 8.0 | 12.0 | yes |
| rot-d11-p0.01 dem_first 1 packed | xtim | 48 | 46 | 8.0 | 14.0 | yes |
| rot-d11-p0.01 dem_first 1024 packed | stim | 48 | 40 | 8.0 | 11.6 | yes |
| rot-d11-p0.01 dem_first 1024 packed | xtim | 48 | 46 | 8.0 | 14.0 | yes |
| rot-d11-p0.01 dem_first 65536 packed | xtim | 59 | 57 | 18.8 | 25.0 | yes |
| rot-d11-p0.01 dem_sample 1 default | stim | 48 | 38 | 8.0 | 10.0 | yes |
| rot-d11-p0.01 dem_sample 1 packed | stim | 48 | 38 | 8.0 | 10.0 | yes |
| rot-d11-p0.01 dem_sample 1 packed | xtim | 48 | 46 | 8.0 | 14.0 | yes |
| rot-d11-p0.01 dem_sample 1024 default | stim | 50 | 38 | 10.0 | 10.2 | yes |
| rot-d11-p0.01 dem_sample 1024 packed | stim | 48 | 38 | 8.0 | 10.0 | yes |
| rot-d11-p0.01 dem_sample 1024 packed | xtim | 48 | 46 | 8.0 | 14.0 | yes |
| rot-d11-p0.01 dem_sample 1048576 packed | xtim | 217 | 211 | 176.6 | 179.2 | yes |
| rot-d11-p0.01 dem_sample 64 default | stim | 48 | 38 | 8.0 | 10.0 | yes |
| rot-d11-p0.01 dem_sample 64 packed | stim | 48 | 38 | 8.0 | 10.0 | yes |
| rot-d11-p0.01 dem_sample 64 packed | xtim | 48 | 46 | 8.0 | 14.0 | yes |
| rot-d11-p0.01 dem_sample 65536 packed | xtim | 60 | 53 | 19.8 | 20.7 | yes |
| rot-d11-p0.01 dem_setup | stim | 48 | 40 | 10.0 | 12.0 | yes |
| rot-d11-p0.01 dem_setup | xtim | 48 | 46 | 10.0 | 14.0 | yes |
| rot-d11-p0.01 frame_first 1 packed | stim | 40 | 30 | 2.0 | 2.0 | yes |
| rot-d11-p0.01 frame_first 1024 packed | stim | 42 | 30 | 4.0 | 2.0 | no |
| rot-d11-p0.01 frame_sample 1 default | stim | 40 | 30 | 2.0 | 2.0 | yes |
| rot-d11-p0.01 frame_sample 1 packed | stim | 40 | 30 | 2.0 | 2.0 | yes |
| rot-d11-p0.01 frame_sample 1024 default | stim | 42 | 32 | 4.0 | 4.0 | yes |
| rot-d11-p0.01 frame_sample 1024 packed | stim | 42 | 30 | 4.0 | 2.0 | no |
| rot-d11-p0.01 frame_sample 64 default | stim | 40 | 30 | 2.0 | 2.0 | yes |
| rot-d11-p0.01 frame_sample 64 packed | stim | 40 | 30 | 2.0 | 2.0 | yes |
| rot-d11-p0.01 frame_setup | stim | 40 | 30 | 2.0 | 2.0 | yes |
| rot-d11-p0.01 measure_sample 1 default | stim | 40 | 30 | 2.0 | 2.0 | yes |
| rot-d11-p0.01 measure_sample 1 packed | stim | 40 | 30 | 2.0 | 2.0 | yes |
| rot-d11-p0.01 measure_sample 1024 default | stim | 45 | 32 | 6.8 | 4.0 | no |
| rot-d11-p0.01 measure_sample 1024 packed | stim | 42 | 30 | 4.0 | 2.0 | no |
| rot-d11-p0.01 measure_sample 1048576 default | stim | 2924 | 1807 | 2886.1 | 1779.0 | no |
| rot-d11-p0.01 measure_sample 64 default | stim | 40 | 30 | 2.0 | 2.0 | yes |
| rot-d11-p0.01 measure_sample 64 packed | stim | 40 | 30 | 2.0 | 2.0 | yes |
| rot-d11-p0.01 measure_sample 65536 default | stim | 223 | 140 | 185.1 | 112.1 | no |
| rot-d11-p0.01 measure_sample 65536 packed | stim | 64 | 65 | 25.9 | 37.2 | yes |
| rot-d11-p0.01 one_shot | stim | 40 | 30 | 2.0 | 2.0 | yes |
| rot-d11-p0.01 one_shot_again | stim | 40 | 30 | 4.0 | 2.0 | no |
| rot-d11 build | stim | 34 | 30 | 0.0 | 2.0 | yes |
| rot-d11 build | xtim | 34 | 32 | 0.0 | 4.0 | yes |
| rot-d11 decode 1048576 | pymatching | 4644 | 4668 | 4598.4 | 4597.5 | yes |
| rot-d11 decoder_setup | pymatching | 86 | 82 | 10.0 | 12.0 | yes |
| rot-d11 dem | stim | 46 | 36 | 8.0 | 8.0 | yes |
| rot-d11 dem | xtim | 46 | 44 | 8.0 | 14.0 | yes |
| rot-d11 dem_first 1 packed | stim | 48 | 40 | 8.0 | 12.0 | yes |
| rot-d11 dem_first 1 packed | xtim | 48 | 46 | 8.0 | 14.0 | yes |
| rot-d11 dem_first 1024 packed | stim | 48 | 40 | 8.0 | 11.9 | yes |
| rot-d11 dem_first 1024 packed | xtim | 48 | 46 | 8.0 | 14.0 | yes |
| rot-d11 dem_first 65536 packed | xtim | 60 | 57 | 20.0 | 25.3 | yes |
| rot-d11 dem_sample 1 default | stim | 48 | 38 | 8.0 | 10.0 | yes |
| rot-d11 dem_sample 1 packed | stim | 48 | 38 | 8.0 | 10.0 | yes |
| rot-d11 dem_sample 1 packed | xtim | 48 | 46 | 8.0 | 14.0 | yes |
| rot-d11 dem_sample 1024 default | stim | 50 | 38 | 10.0 | 10.0 | yes |
| rot-d11 dem_sample 1024 packed | stim | 48 | 38 | 8.0 | 10.0 | yes |
| rot-d11 dem_sample 1024 packed | xtim | 48 | 46 | 8.0 | 14.0 | yes |
| rot-d11 dem_sample 1048576 packed | xtim | 216 | 211 | 177.8 | 179.3 | yes |
| rot-d11 dem_sample 64 default | stim | 48 | 38 | 10.0 | 10.2 | yes |
| rot-d11 dem_sample 64 packed | stim | 48 | 38 | 8.0 | 10.5 | yes |
| rot-d11 dem_sample 64 packed | xtim | 48 | 46 | 8.0 | 14.0 | yes |
| rot-d11 dem_sample 65536 packed | xtim | 60 | 57 | 20.5 | 24.7 | yes |
| rot-d11 dem_setup | stim | 48 | 40 | 10.0 | 11.7 | yes |
| rot-d11 dem_setup | xtim | 48 | 46 | 10.0 | 14.0 | yes |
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
| rot-d11 measure_sample 1024 default | stim | 45 | 32 | 6.6 | 4.0 | no |
| rot-d11 measure_sample 1024 packed | stim | 42 | 30 | 4.0 | 2.0 | no |
| rot-d11 measure_sample 1048576 default | stim | 2925 | 1806 | 2887.0 | 1778.0 | no |
| rot-d11 measure_sample 64 default | stim | 40 | 30 | 2.0 | 2.0 | yes |
| rot-d11 measure_sample 64 packed | stim | 40 | 30 | 2.0 | 2.0 | yes |
| rot-d11 measure_sample 65536 default | stim | 224 | 140 | 185.7 | 111.7 | no |
| rot-d11 measure_sample 65536 packed | stim | 65 | 66 | 26.7 | 38.0 | yes |
| rot-d11 one_shot | stim | 40 | 30 | 2.0 | 2.0 | yes |
| rot-d11 one_shot_again | stim | 40 | 30 | 4.0 | 2.0 | no |
| rot-d21 build | stim | 42 | 40 | 8.0 | 12.0 | yes |
| rot-d21 decode 65536 | pymatching | 2286 | 2314 | 2237.8 | 2243.6 | yes |
| rot-d21 dem | stim | 102 | 95 | 62.5 | 66.6 | yes |
| rot-d21 dem_sample 1 default | stim | 103 | 105 | 65.5 | 77.0 | yes |
| rot-d21 dem_sample 1 packed | stim | 102 | 106 | 62.0 | 77.9 | yes |
| rot-d21 dem_sample 1024 default | stim | 103 | 106 | 63.3 | 78.2 | yes |
| rot-d21 dem_sample 1024 packed | stim | 102 | 107 | 62.0 | 79.1 | yes |
| rot-d21 dem_sample 1048576 packed | xtim | 1250 | 1250 | 1210.2 | 1217.8 | yes |
| rot-d21 dem_sample 64 default | stim | 103 | 106 | 63.0 | 77.8 | yes |
| rot-d21 dem_sample 64 packed | stim | 102 | 107 | 61.9 | 79.1 | yes |
| rot-d21 dem_sample 65536 packed | xtim | 167 | 202 | 126.9 | 169.8 | yes |
| rot-d21 frame_first 1 packed | stim | 48 | 40 | 10.0 | 12.0 | yes |
| rot-d21 frame_first 1024 packed | stim | 54 | 46 | 16.0 | 18.0 | yes |
| rot-d21 frame_sample 1 default | stim | 48 | 40 | 10.0 | 12.0 | yes |
| rot-d21 frame_sample 1 packed | stim | 48 | 40 | 10.0 | 12.0 | yes |
| rot-d21 frame_sample 1024 default | stim | 62 | 52 | 24.3 | 23.7 | yes |
| rot-d21 frame_sample 1024 packed | stim | 52 | 44 | 14.0 | 16.0 | yes |
| rot-d21 frame_sample 64 default | stim | 48 | 40 | 10.0 | 12.0 | yes |
| rot-d21 frame_sample 64 packed | stim | 48 | 40 | 10.0 | 12.0 | yes |
| rot-d21 frame_setup | stim | 48 | 40 | 10.0 | 12.0 | yes |
| rot-d21 measure_sample 1 default | stim | 50 | 42 | 12.0 | 14.0 | yes |
| rot-d21 measure_sample 1 packed | stim | 50 | 42 | 12.0 | 14.0 | yes |
| rot-d21 measure_sample 1024 default | stim | 77 | 51 | 38.9 | 22.9 | no |
| rot-d21 measure_sample 1024 packed | stim | 58 | 42 | 20.2 | 14.0 | no |
| rot-d21 measure_sample 64 default | stim | 54 | 42 | 16.0 | 14.0 | no |
| rot-d21 measure_sample 64 packed | stim | 52 | 42 | 14.0 | 14.0 | yes |
| rot-d21 measure_sample 65536 default | stim | 1271 | 751 | 1232.5 | 722.8 | no |
| rot-d21 measure_sample 65536 packed | stim | 210 | 221 | 172.1 | 192.9 | yes |
| rot-d21 one_shot | stim | 52 | 42 | 14.0 | 14.0 | yes |
| rot-d21 one_shot_again | stim | 52 | 42 | 14.0 | 14.0 | yes |
| rot-d3-r5000 build | stim | 90 | 98 | 56.0 | 69.6 | yes |
| rot-d3-r5000 dem | stim | 263 | 249 | 223.0 | 220.9 | yes |
| rot-d3-r5000 frame_first 1 packed | stim | 102 | 96 | 64.0 | 68.0 | yes |
| rot-d3-r5000 frame_first 1024 packed | stim | 123 | 99 | 85.0 | 71.1 | no |
| rot-d3-r5000 frame_sample 1 default | stim | 96 | 98 | 58.0 | 69.6 | yes |
| rot-d3-r5000 frame_sample 1 packed | stim | 96 | 97 | 58.0 | 69.5 | yes |
| rot-d3-r5000 frame_sample 1024 default | stim | 138 | 131 | 99.8 | 103.3 | yes |
| rot-d3-r5000 frame_sample 1024 packed | stim | 106 | 99 | 67.8 | 70.9 | yes |
| rot-d3-r5000 frame_sample 64 default | stim | 96 | 98 | 58.0 | 69.7 | yes |
| rot-d3-r5000 frame_sample 64 packed | stim | 96 | 98 | 58.0 | 70.3 | yes |
| rot-d3-r5000 frame_setup | stim | 102 | 96 | 64.0 | 68.0 | yes |
| rot-d3-r5000 loop_dem | stim | 233 | 136 | 192.6 | 108.0 | no |
| rot-d3-r5000 measure_sample 1 default | stim | 96 | 110 | 57.7 | 82.3 | yes |
| rot-d3-r5000 measure_sample 1 packed | stim | 96 | 110 | 57.7 | 81.9 | yes |
| rot-d3-r5000 measure_sample 1024 default | stim | 198 | 118 | 159.9 | 89.8 | no |
| rot-d3-r5000 measure_sample 1024 packed | stim | 124 | 110 | 85.6 | 82.0 | no |
| rot-d3-r5000 measure_sample 64 default | stim | 107 | 111 | 69.4 | 82.5 | yes |
| rot-d3-r5000 measure_sample 64 packed | stim | 102 | 110 | 64.5 | 81.8 | yes |
| rot-d3-r5000 one_shot | stim | 118 | 116 | 82.5 | 88.0 | yes |
| rot-d3-r5000 one_shot_again | stim | 118 | 116 | 82.0 | 88.0 | yes |
| rot-d3-r5000 read | stim | 142 | 136 | 108.0 | 108.0 | yes |
| rot-d3 build | stim | 34 | 28 | 0.0 | 0.0 | yes |
| rot-d3 build | xtim | 34 | 28 | 0.0 | 0.0 | yes |
| rot-d3 decoder_setup | pymatching | 76 | 70 | 0.0 | 0.0 | yes |
| rot-d3 dem | stim | 40 | 28 | 0.0 | 0.0 | yes |
| rot-d3 dem | xtim | 40 | 30 | 0.0 | 0.0 | yes |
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
| rot-d3 dem_sample 1048576 packed | xtim | 45 | 36 | 4.5 | 4.0 | yes |
| rot-d3 dem_sample 64 default | stim | 40 | 28 | 0.0 | 0.0 | yes |
| rot-d3 dem_sample 64 packed | stim | 40 | 28 | 0.0 | 0.0 | yes |
| rot-d3 dem_sample 64 packed | xtim | 40 | 32 | 0.0 | 0.0 | yes |
| rot-d3 dem_sample 65536 default | stim | 42 | 34 | 2.0 | 6.0 | yes |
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
| rot-d3 frame_sample 1048576 packed | xtim | 42 | 38 | 4.1 | 5.6 | yes |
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
| rot-d3 measure_sample 1048576 default | stim | 106 | 93 | 68.2 | 64.8 | no |
| rot-d3 measure_sample 64 default | stim | 38 | 28 | 0.0 | 0.0 | yes |
| rot-d3 measure_sample 64 packed | stim | 38 | 28 | 0.0 | 0.0 | yes |
| rot-d3 measure_sample 65536 default | stim | 43 | 32 | 5.3 | 4.0 | no |
| rot-d3 measure_sample 65536 packed | stim | 38 | 32 | 0.0 | 4.0 | yes |
| rot-d3 one_shot | stim | 38 | 28 | 0.0 | 0.0 | yes |
| rot-d3 one_shot_again | stim | 36 | 28 | 0.0 | 0.0 | yes |
| rot-d5-r1000 build | stim | 58 | 56 | 24.0 | 28.0 | yes |
| rot-d5-r1000 decode 1 | pymatching | 354 | 373 | 305.5 | 302.5 | yes |
| rot-d5-r1000 decode 1024 | pymatching | 353 | 369 | 304.9 | 299.4 | yes |
| rot-d5-r1000 decode 65536 | pymatching | 5154 | 5168 | 5105.7 | 5098.4 | yes |
| rot-d5-r1000 dem | stim | 198 | 164 | 158.3 | 136.1 | no |
| rot-d5-r1000 dem_sample 1 default | stim | 198 | 196 | 158.4 | 167.9 | yes |
| rot-d5-r1000 dem_sample 1 packed | stim | 198 | 195 | 158.1 | 167.2 | yes |
| rot-d5-r1000 dem_sample 1024 default | stim | 199 | 196 | 158.9 | 168.1 | yes |
| rot-d5-r1000 dem_sample 1024 packed | stim | 199 | 197 | 158.9 | 168.7 | yes |
| rot-d5-r1000 dem_sample 64 default | stim | 199 | 195 | 159.4 | 167.0 | yes |
| rot-d5-r1000 dem_sample 64 packed | stim | 198 | 195 | 158.4 | 166.7 | yes |
| rot-d5-r1000 dem_sample 65536 packed | xtim | 338 | 400 | 297.8 | 367.6 | yes |
| rot-d5-r1000 frame_first 1 packed | stim | 68 | 56 | 30.0 | 28.1 | no |
| rot-d5-r1000 frame_first 1024 packed | stim | 79 | 66 | 41.1 | 38.2 | no |
| rot-d5-r1000 frame_sample 1 default | stim | 63 | 59 | 25.1 | 31.1 | yes |
| rot-d5-r1000 frame_sample 1 packed | stim | 62 | 59 | 24.0 | 31.0 | yes |
| rot-d5-r1000 frame_sample 1024 default | stim | 95 | 84 | 57.4 | 56.1 | yes |
| rot-d5-r1000 frame_sample 1024 packed | stim | 74 | 60 | 35.5 | 32.0 | no |
| rot-d5-r1000 frame_sample 64 default | stim | 64 | 60 | 26.0 | 32.4 | yes |
| rot-d5-r1000 frame_sample 64 packed | stim | 62 | 60 | 24.0 | 31.9 | yes |
| rot-d5-r1000 frame_setup | stim | 68 | 58 | 30.0 | 29.6 | yes |
| rot-d5-r1000 loop_dem | stim | 184 | 72 | 144.5 | 44.0 | no |
| rot-d5-r1000 measure_sample 1 default | stim | 67 | 65 | 29.1 | 36.8 | yes |
| rot-d5-r1000 measure_sample 1 packed | stim | 66 | 68 | 28.3 | 39.6 | yes |
| rot-d5-r1000 measure_sample 1024 default | stim | 130 | 80 | 92.5 | 52.1 | no |
| rot-d5-r1000 measure_sample 1024 packed | stim | 85 | 65 | 47.2 | 37.2 | no |
| rot-d5-r1000 measure_sample 64 default | stim | 73 | 66 | 35.1 | 38.1 | yes |
| rot-d5-r1000 measure_sample 64 packed | stim | 71 | 66 | 33.1 | 37.5 | yes |
| rot-d5-r1000 measure_sample 65536 default | stim | 3088 | 1812 | 3049.6 | 1784.0 | no |
| rot-d5-r1000 one_shot | stim | 74 | 67 | 36.0 | 38.9 | yes |
| rot-d5-r1000 one_shot_again | stim | 70 | 67 | 34.0 | 38.9 | yes |
| rot-d5-r1000 read | stim | 78 | 72 | 44.0 | 44.0 | yes |
| rot-d5 build | stim | 34 | 28 | 0.0 | 0.0 | yes |
| rot-d5 build | xtim | 34 | 28 | 0.0 | 0.0 | yes |
| rot-d5 decoder_setup | pymatching | 78 | 70 | 2.0 | 0.0 | yes |
| rot-d5 dem | stim | 38 | 28 | 0.0 | 0.0 | yes |
| rot-d5 dem | xtim | 38 | 32 | 0.0 | 2.0 | yes |
| rot-d5 dem_first 1 packed | stim | 40 | 28 | 0.0 | 0.0 | yes |
| rot-d5 dem_first 1 packed | xtim | 40 | 34 | 0.0 | 2.0 | yes |
| rot-d5 dem_first 1024 packed | stim | 40 | 28 | 0.0 | 0.0 | yes |
| rot-d5 dem_first 1024 packed | xtim | 40 | 34 | 0.0 | 2.0 | yes |
| rot-d5 dem_first 65536 packed | stim | 42 | 46 | 2.0 | 17.8 | yes |
| rot-d5 dem_first 65536 packed | xtim | 42 | 34 | 2.0 | 2.0 | yes |
| rot-d5 dem_sample 1 default | stim | 40 | 28 | 0.0 | 0.0 | yes |
| rot-d5 dem_sample 1 packed | stim | 40 | 28 | 0.0 | 0.0 | yes |
| rot-d5 dem_sample 1 packed | xtim | 40 | 34 | 0.0 | 2.0 | yes |
| rot-d5 dem_sample 1024 default | stim | 40 | 28 | 0.0 | 0.0 | yes |
| rot-d5 dem_sample 1024 packed | stim | 40 | 28 | 0.0 | 0.0 | yes |
| rot-d5 dem_sample 1024 packed | xtim | 40 | 34 | 0.0 | 2.0 | yes |
| rot-d5 dem_sample 1048576 packed | xtim | 55 | 49 | 15.5 | 17.4 | yes |
| rot-d5 dem_sample 64 default | stim | 40 | 28 | 0.0 | 0.0 | yes |
| rot-d5 dem_sample 64 packed | stim | 40 | 28 | 0.0 | 0.0 | yes |
| rot-d5 dem_sample 64 packed | xtim | 40 | 34 | 0.0 | 2.0 | yes |
| rot-d5 dem_sample 65536 default | stim | 47 | 51 | 7.3 | 23.2 | yes |
| rot-d5 dem_sample 65536 packed | stim | 42 | 45 | 2.0 | 16.5 | yes |
| rot-d5 dem_sample 65536 packed | xtim | 42 | 34 | 2.0 | 2.0 | yes |
| rot-d5 dem_setup | stim | 40 | 28 | 0.0 | 0.0 | yes |
| rot-d5 dem_setup | xtim | 40 | 34 | 0.0 | 2.0 | yes |
| rot-d5 frame_first 1 packed | stim | 38 | 28 | 0.0 | 0.0 | yes |
| rot-d5 frame_first 1 packed | xtim | 38 | 36 | 0.0 | 4.0 | yes |
| rot-d5 frame_first 1024 packed | stim | 38 | 28 | 0.0 | 0.0 | yes |
| rot-d5 frame_first 1024 packed | xtim | 38 | 36 | 0.0 | 4.0 | yes |
| rot-d5 frame_first 65536 packed | stim | 40 | 37 | 2.0 | 8.8 | yes |
| rot-d5 frame_first 65536 packed | xtim | 40 | 36 | 2.0 | 4.0 | yes |
| rot-d5 frame_sample 1 default | stim | 38 | 28 | 0.0 | 0.0 | yes |
| rot-d5 frame_sample 1 packed | stim | 38 | 28 | 0.0 | 0.0 | yes |
| rot-d5 frame_sample 1 packed | xtim | 38 | 36 | 0.0 | 4.0 | yes |
| rot-d5 frame_sample 1024 default | stim | 38 | 28 | 0.0 | 0.0 | yes |
| rot-d5 frame_sample 1024 packed | stim | 38 | 28 | 0.0 | 0.0 | yes |
| rot-d5 frame_sample 1024 packed | xtim | 38 | 36 | 0.0 | 4.0 | yes |
| rot-d5 frame_sample 1048576 packed | xtim | 55 | 51 | 17.1 | 19.0 | yes |
| rot-d5 frame_sample 64 default | stim | 38 | 28 | 0.0 | 0.0 | yes |
| rot-d5 frame_sample 64 packed | stim | 38 | 28 | 0.0 | 0.0 | yes |
| rot-d5 frame_sample 64 packed | xtim | 38 | 36 | 0.0 | 4.0 | yes |
| rot-d5 frame_sample 65536 default | stim | 47 | 42 | 8.7 | 14.5 | yes |
| rot-d5 frame_sample 65536 packed | stim | 40 | 37 | 2.0 | 8.8 | yes |
| rot-d5 frame_sample 65536 packed | xtim | 40 | 36 | 2.0 | 4.0 | yes |
| rot-d5 frame_setup | stim | 38 | 28 | 0.0 | 0.0 | yes |
| rot-d5 frame_setup | xtim | 38 | 36 | 0.0 | 4.0 | yes |
| rot-d5 measure_sample 1 default | stim | 38 | 28 | 0.0 | 0.0 | yes |
| rot-d5 measure_sample 1 packed | stim | 38 | 28 | 0.0 | 0.0 | yes |
| rot-d5 measure_sample 1024 default | stim | 38 | 28 | 0.0 | 0.0 | yes |
| rot-d5 measure_sample 1024 packed | stim | 38 | 28 | 0.0 | 0.0 | yes |
| rot-d5 measure_sample 1048576 default | stim | 331 | 222 | 292.7 | 194.0 | no |
| rot-d5 measure_sample 64 default | stim | 38 | 28 | 0.0 | 0.0 | yes |
| rot-d5 measure_sample 64 packed | stim | 38 | 28 | 0.0 | 0.0 | yes |
| rot-d5 measure_sample 65536 default | stim | 58 | 41 | 20.2 | 12.8 | no |
| rot-d5 measure_sample 65536 packed | stim | 40 | 34 | 2.0 | 6.0 | yes |
| rot-d5 one_shot | stim | 38 | 28 | 0.0 | 0.0 | yes |
| rot-d5 one_shot_again | stim | 38 | 28 | 0.0 | 0.0 | yes |
