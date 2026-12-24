# Peak memory of the lost cells, total and what the cell adds (MiB)

sdim 495ad40c with SDIM_DEM_EVENTS=1 SDIM_FRAME_EVENTS=1 SDIM_RECORD_FILLS=1, one process per cell, 4-core Intel Xeon 2.10GHz AVX-512. The cells are those lost in first-495ad40c-switches.jsonl.

d is what the cell's input and call add after everything they load is loaded. "Only loading" says that sdim's d is not above the other's by more than 3 % of the other's total.

- pymatching: 14 of 27 lost cells are lost only by what is loaded
- stim: 119 of 168 lost cells are lost only by what is loaded
- xtim: 48 of 53 lost cells are lost only by what is loaded

In the measure_sample and one_shot rows the outputs are not equal. sdim returns a column for every RESET as well as for every M, where Stim returns one for every M only (rot-d21: 19,362 columns against 9,681 from measure_sample). QuickQudits also returns one per M, on the circuit checked (fresh-rot-d5). xtim has no rows for these steps. Time and memory of these rows compare unequal outputs.

| cell | against | sdim total | other total | sdim d | other d | only loading |
|---|---|---:|---:|---:|---:|---|
| rep-d81 build | stim | 45 | 41 | 5.0 | 6.4 | yes |
| rep-d81 decode 1 | pymatching | 136 | 106 | 50.6 | 31.2 | no |
| rep-d81 decode 1024 | pymatching | 136 | 106 | 50.6 | 31.2 | no |
| rep-d81 decoder_setup | pymatching | 114 | 87 | 32.9 | 13.1 | no |
| rep-d81 dem | stim | 75 | 46 | 31.8 | 11.2 | no |
| rep-d81 dem | xtim | 75 | 75 | 31.8 | 36.6 | yes |
| rep-d81 dem_sample 1 default | stim | 76 | 48 | 31.8 | 13.5 | no |
| rep-d81 dem_sample 1 packed | stim | 76 | 48 | 31.9 | 13.1 | no |
| rep-d81 dem_sample 1 packed | xtim | 76 | 77 | 31.9 | 37.3 | yes |
| rep-d81 dem_sample 1024 default | stim | 81 | 53 | 37.1 | 18.9 | no |
| rep-d81 dem_sample 1024 packed | stim | 76 | 48 | 31.8 | 13.1 | no |
| rep-d81 dem_sample 1024 packed | xtim | 76 | 77 | 31.8 | 37.5 | yes |
| rep-d81 dem_sample 65536 packed | xtim | 128 | 124 | 84.5 | 85.2 | yes |
| rep-d81 dem_setup | stim | 75 | 48 | 31.8 | 13.4 | no |
| rep-d81 dem_setup | xtim | 75 | 77 | 31.8 | 37.3 | yes |
| rep-d81 frame_sample 1 default | stim | 48 | 41 | 5.5 | 6.9 | yes |
| rep-d81 frame_sample 1 packed | stim | 48 | 41 | 5.5 | 6.8 | yes |
| rep-d81 frame_sample 1024 default | stim | 57 | 50 | 14.6 | 15.2 | yes |
| rep-d81 frame_sample 1024 packed | stim | 51 | 43 | 9.0 | 8.9 | yes |
| rep-d81 frame_setup | stim | 48 | 42 | 6.0 | 7.0 | yes |
| rep-d81 measure_sample 1 default | stim | 51 | 43 | 7.5 | 7.7 | yes |
| rep-d81 measure_sample 1 packed | stim | 51 | 42 | 7.5 | 7.8 | yes |
| rep-d81 measure_sample 1024 default | stim | 69 | 49 | 24.7 | 14.8 | no |
| rep-d81 measure_sample 1024 packed | stim | 56 | 43 | 12.4 | 8.2 | no |
| rep-d81 measure_sample 65536 default | stim | 880 | 517 | 836.2 | 482.4 | no |
| rep-d81 measure_sample 65536 packed | stim | 174 | 158 | 129.6 | 123.7 | no |
| rep-d81 one_shot | stim | 50 | 43 | 7.8 | 8.4 | yes |
| rep-d81 one_shot_again | stim | 50 | 43 | 7.9 | 8.2 | yes |
| rep-d9 build | stim | 40 | 34 | 0.1 | 0.0 | yes |
| rep-d9 build | xtim | 40 | 36 | 0.1 | 0.1 | yes |
| rep-d9 decode 1 | pymatching | 86 | 75 | 0.5 | 0.3 | yes |
| rep-d9 decode 1024 | pymatching | 86 | 75 | 0.6 | 0.2 | yes |
| rep-d9 decode 65536 | pymatching | 97 | 85 | 10.7 | 10.4 | yes |
| rep-d9 decoder_setup | pymatching | 81 | 74 | 0.2 | 0.1 | yes |
| rep-d9 dem | stim | 43 | 34 | 0.3 | 0.1 | yes |
| rep-d9 dem | xtim | 43 | 38 | 0.3 | 0.3 | yes |
| rep-d9 dem_sample 1 default | stim | 44 | 35 | 0.3 | 0.1 | yes |
| rep-d9 dem_sample 1 packed | stim | 44 | 35 | 0.3 | 0.0 | yes |
| rep-d9 dem_sample 1 packed | xtim | 44 | 40 | 0.3 | 0.3 | yes |
| rep-d9 dem_sample 1024 default | stim | 44 | 35 | 0.4 | 0.1 | yes |
| rep-d9 dem_sample 1024 packed | stim | 44 | 35 | 0.3 | 0.1 | yes |
| rep-d9 dem_sample 1024 packed | xtim | 44 | 39 | 0.3 | 0.4 | yes |
| rep-d9 dem_sample 65536 default | stim | 49 | 44 | 5.5 | 9.0 | yes |
| rep-d9 dem_sample 65536 packed | stim | 45 | 39 | 1.2 | 4.5 | yes |
| rep-d9 dem_sample 65536 packed | xtim | 45 | 40 | 1.2 | 0.8 | yes |
| rep-d9 dem_setup | stim | 44 | 35 | 0.3 | 0.0 | yes |
| rep-d9 dem_setup | xtim | 44 | 40 | 0.3 | 0.3 | yes |
| rep-d9 frame_sample 1 default | stim | 42 | 35 | 0.1 | 0.1 | yes |
| rep-d9 frame_sample 1 packed | stim | 42 | 35 | 0.1 | 0.1 | yes |
| rep-d9 frame_sample 1 packed | xtim | 42 | 41 | 0.1 | 1.5 | yes |
| rep-d9 frame_sample 1024 default | stim | 44 | 35 | 1.6 | 0.1 | no |
| rep-d9 frame_sample 1024 packed | stim | 44 | 35 | 1.6 | 0.0 | no |
| rep-d9 frame_sample 1024 packed | xtim | 44 | 41 | 1.6 | 1.7 | yes |
| rep-d9 frame_sample 65536 default | stim | 49 | 44 | 7.1 | 9.9 | yes |
| rep-d9 frame_sample 65536 packed | stim | 45 | 40 | 2.7 | 5.5 | yes |
| rep-d9 frame_sample 65536 packed | xtim | 45 | 41 | 2.7 | 2.3 | yes |
| rep-d9 frame_setup | stim | 42 | 35 | 0.1 | 0.1 | yes |
| rep-d9 frame_setup | xtim | 42 | 41 | 0.1 | 1.5 | yes |
| rep-d9 measure_sample 1 default | stim | 44 | 35 | 0.0 | 0.1 | yes |
| rep-d9 measure_sample 1 packed | stim | 44 | 35 | 0.0 | 0.0 | yes |
| rep-d9 measure_sample 1024 default | stim | 44 | 35 | 0.4 | 0.1 | yes |
| rep-d9 measure_sample 1024 packed | stim | 44 | 35 | 0.3 | 0.0 | yes |
| rep-d9 measure_sample 65536 default | stim | 55 | 41 | 11.4 | 5.9 | no |
| rep-d9 measure_sample 65536 packed | stim | 46 | 38 | 2.6 | 3.9 | yes |
| rep-d9 one_shot | stim | 42 | 35 | 0.1 | 0.1 | yes |
| rep-d9 one_shot_again | stim | 42 | 35 | 0.1 | 0.1 | yes |
| rot-d11 build | stim | 41 | 36 | 1.3 | 1.5 | yes |
| rot-d11 build | xtim | 41 | 40 | 1.3 | 4.5 | yes |
| rot-d11 decode 1 | pymatching | 107 | 91 | 20.7 | 16.2 | no |
| rot-d11 decode 1024 | pymatching | 107 | 92 | 20.7 | 17.0 | no |
| rot-d11 decode 65536 | pymatching | 389 | 373 | 303.1 | 298.5 | yes |
| rot-d11 dem | stim | 53 | 42 | 10.3 | 7.7 | no |
| rot-d11 dem | xtim | 53 | 52 | 10.3 | 14.3 | yes |
| rot-d11 dem_sample 1 default | stim | 54 | 44 | 10.5 | 9.7 | yes |
| rot-d11 dem_sample 1 packed | stim | 54 | 44 | 10.5 | 9.7 | yes |
| rot-d11 dem_sample 1 packed | xtim | 54 | 54 | 10.5 | 14.5 | yes |
| rot-d11 dem_sample 1024 default | stim | 56 | 44 | 11.8 | 9.8 | no |
| rot-d11 dem_sample 1024 packed | stim | 54 | 44 | 10.7 | 9.7 | yes |
| rot-d11 dem_sample 1024 packed | xtim | 54 | 54 | 10.7 | 14.5 | yes |
| rot-d11 dem_sample 65536 packed | xtim | 66 | 64 | 21.8 | 24.7 | yes |
| rot-d11 dem_setup | stim | 54 | 46 | 10.5 | 11.2 | yes |
| rot-d11 dem_setup | xtim | 54 | 54 | 10.5 | 14.5 | yes |
| rot-d11 frame_sample 1 default | stim | 44 | 36 | 1.7 | 1.5 | yes |
| rot-d11 frame_sample 1 packed | stim | 44 | 36 | 1.7 | 1.5 | yes |
| rot-d11 frame_sample 1024 default | stim | 47 | 38 | 4.6 | 3.2 | no |
| rot-d11 frame_sample 1024 packed | stim | 46 | 37 | 3.5 | 2.1 | no |
| rot-d11 frame_setup | stim | 44 | 36 | 1.6 | 1.6 | yes |
| rot-d11 measure_sample 1 default | stim | 46 | 36 | 2.1 | 1.6 | yes |
| rot-d11 measure_sample 1 packed | stim | 46 | 36 | 2.1 | 1.6 | yes |
| rot-d11 measure_sample 1024 default | stim | 50 | 38 | 5.9 | 3.1 | no |
| rot-d11 measure_sample 1024 packed | stim | 47 | 36 | 3.3 | 1.7 | no |
| rot-d11 measure_sample 65536 default | stim | 234 | 147 | 189.8 | 112.4 | no |
| rot-d11 measure_sample 65536 packed | stim | 75 | 72 | 31.0 | 37.3 | yes |
| rot-d11 one_shot | stim | 44 | 36 | 2.2 | 1.9 | yes |
| rot-d11 one_shot_again | stim | 44 | 36 | 2.1 | 1.8 | yes |
| rot-d11-biased build | stim | 41 | 36 | 1.4 | 1.4 | yes |
| rot-d11-biased build | xtim | 41 | 40 | 1.4 | 4.5 | yes |
| rot-d11-biased decode 1 | pymatching | 108 | 86 | 21.6 | 11.5 | no |
| rot-d11-biased decode 1024 | pymatching | 108 | 86 | 21.6 | 11.3 | no |
| rot-d11-biased decode 65536 | pymatching | 313 | 291 | 227.1 | 216.7 | no |
| rot-d11-biased decoder_setup | pymatching | 98 | 81 | 16.6 | 6.5 | no |
| rot-d11-biased dem | stim | 60 | 39 | 16.8 | 4.8 | no |
| rot-d11-biased dem | xtim | 60 | 52 | 16.8 | 14.0 | no |
| rot-d11-biased dem_sample 1 default | stim | 61 | 41 | 17.0 | 6.4 | no |
| rot-d11-biased dem_sample 1 packed | stim | 61 | 41 | 17.0 | 6.3 | no |
| rot-d11-biased dem_sample 1 packed | xtim | 61 | 53 | 17.0 | 14.3 | no |
| rot-d11-biased dem_sample 1024 default | stim | 62 | 41 | 18.3 | 6.9 | no |
| rot-d11-biased dem_sample 1024 packed | stim | 61 | 41 | 17.2 | 6.3 | no |
| rot-d11-biased dem_sample 1024 packed | xtim | 61 | 53 | 17.2 | 14.2 | no |
| rot-d11-biased dem_sample 65536 packed | xtim | 72 | 59 | 28.8 | 20.1 | no |
| rot-d11-biased dem_setup | stim | 61 | 41 | 16.9 | 6.6 | no |
| rot-d11-biased dem_setup | xtim | 61 | 53 | 16.9 | 14.2 | no |
| rot-d11-biased frame_sample 1 default | stim | 45 | 36 | 2.4 | 1.5 | yes |
| rot-d11-biased frame_sample 1 packed | stim | 45 | 36 | 2.4 | 1.6 | yes |
| rot-d11-biased frame_sample 1024 default | stim | 48 | 38 | 5.5 | 3.2 | no |
| rot-d11-biased frame_sample 1024 packed | stim | 47 | 37 | 4.4 | 2.1 | no |
| rot-d11-biased frame_setup | stim | 45 | 36 | 2.5 | 1.8 | yes |
| rot-d11-biased measure_sample 1 default | stim | 47 | 36 | 2.8 | 1.8 | yes |
| rot-d11-biased measure_sample 1 packed | stim | 47 | 36 | 2.8 | 1.6 | no |
| rot-d11-biased measure_sample 1024 default | stim | 51 | 38 | 6.6 | 3.2 | no |
| rot-d11-biased measure_sample 1024 packed | stim | 48 | 36 | 4.0 | 1.8 | no |
| rot-d11-biased measure_sample 65536 default | stim | 234 | 147 | 190.5 | 112.4 | no |
| rot-d11-biased measure_sample 65536 packed | stim | 76 | 72 | 31.8 | 37.4 | yes |
| rot-d11-biased one_shot | stim | 44 | 37 | 2.2 | 1.9 | yes |
| rot-d11-biased one_shot_again | stim | 44 | 37 | 2.2 | 1.9 | yes |
| rot-d11-p0.01 build | stim | 41 | 36 | 1.3 | 1.3 | yes |
| rot-d11-p0.01 build | xtim | 41 | 40 | 1.3 | 4.4 | yes |
| rot-d11-p0.01 decode 1 | pymatching | 107 | 92 | 20.7 | 16.9 | no |
| rot-d11-p0.01 decode 1024 | pymatching | 107 | 91 | 20.8 | 16.2 | no |
| rot-d11-p0.01 decode 65536 | pymatching | 389 | 373 | 302.9 | 298.7 | yes |
| rot-d11-p0.01 dem | stim | 54 | 42 | 10.4 | 7.8 | no |
| rot-d11-p0.01 dem | xtim | 54 | 52 | 10.4 | 14.3 | yes |
| rot-d11-p0.01 dem_sample 1 default | stim | 54 | 44 | 10.5 | 9.7 | yes |
| rot-d11-p0.01 dem_sample 1 packed | stim | 54 | 44 | 10.5 | 9.7 | yes |
| rot-d11-p0.01 dem_sample 1 packed | xtim | 54 | 54 | 10.5 | 14.5 | yes |
| rot-d11-p0.01 dem_sample 1024 default | stim | 55 | 44 | 11.8 | 9.9 | no |
| rot-d11-p0.01 dem_sample 1024 packed | stim | 54 | 44 | 10.7 | 9.7 | yes |
| rot-d11-p0.01 dem_sample 1024 packed | xtim | 54 | 54 | 10.7 | 14.6 | yes |
| rot-d11-p0.01 dem_sample 65536 packed | xtim | 66 | 64 | 22.5 | 24.9 | yes |
| rot-d11-p0.01 dem_setup | stim | 54 | 46 | 10.5 | 11.2 | yes |
| rot-d11-p0.01 dem_setup | xtim | 54 | 54 | 10.5 | 14.6 | yes |
| rot-d11-p0.01 frame_sample 1 default | stim | 44 | 36 | 1.6 | 1.5 | yes |
| rot-d11-p0.01 frame_sample 1 packed | stim | 44 | 36 | 1.6 | 1.6 | yes |
| rot-d11-p0.01 frame_sample 1024 default | stim | 47 | 38 | 4.6 | 3.2 | no |
| rot-d11-p0.01 frame_sample 1024 packed | stim | 46 | 37 | 3.5 | 2.1 | no |
| rot-d11-p0.01 frame_setup | stim | 44 | 36 | 1.7 | 1.7 | yes |
| rot-d11-p0.01 measure_sample 1 default | stim | 46 | 36 | 2.1 | 1.7 | yes |
| rot-d11-p0.01 measure_sample 1 packed | stim | 46 | 36 | 2.2 | 1.7 | yes |
| rot-d11-p0.01 measure_sample 1024 default | stim | 50 | 38 | 5.9 | 3.2 | no |
| rot-d11-p0.01 measure_sample 1024 packed | stim | 47 | 36 | 3.3 | 1.8 | no |
| rot-d11-p0.01 measure_sample 65536 default | stim | 234 | 147 | 189.8 | 112.4 | no |
| rot-d11-p0.01 measure_sample 65536 packed | stim | 75 | 72 | 31.1 | 37.3 | yes |
| rot-d11-p0.01 one_shot | stim | 44 | 37 | 2.2 | 1.9 | yes |
| rot-d11-p0.01 one_shot_again | stim | 44 | 37 | 2.1 | 1.9 | yes |
| rot-d21 build | stim | 49 | 46 | 8.8 | 11.6 | yes |
| rot-d21 decode 1 | pymatching | 237 | 205 | 151.3 | 130.3 | no |
| rot-d21 decode 1024 | pymatching | 237 | 205 | 151.3 | 130.3 | no |
| rot-d21 dem | stim | 115 | 96 | 72.2 | 61.3 | no |
| rot-d21 dem_sample 1 default | stim | 116 | 111 | 72.3 | 76.1 | yes |
| rot-d21 dem_sample 1 packed | stim | 116 | 111 | 72.3 | 76.2 | yes |
| rot-d21 dem_sample 1024 default | stim | 116 | 111 | 72.5 | 76.2 | yes |
| rot-d21 dem_sample 1024 packed | stim | 116 | 111 | 72.2 | 76.1 | yes |
| rot-d21 frame_sample 1 default | stim | 52 | 47 | 9.8 | 12.1 | yes |
| rot-d21 frame_sample 1 packed | stim | 52 | 47 | 9.8 | 12.1 | yes |
| rot-d21 frame_sample 1024 default | stim | 66 | 58 | 23.4 | 23.8 | yes |
| rot-d21 frame_sample 1024 packed | stim | 57 | 50 | 14.5 | 15.9 | yes |
| rot-d21 frame_setup | stim | 53 | 47 | 10.7 | 12.5 | yes |
| rot-d21 measure_sample 1 default | stim | 58 | 48 | 14.3 | 13.5 | yes |
| rot-d21 measure_sample 1 packed | stim | 58 | 48 | 14.4 | 13.5 | yes |
| rot-d21 measure_sample 1024 default | stim | 85 | 58 | 40.8 | 23.2 | no |
| rot-d21 measure_sample 1024 packed | stim | 66 | 48 | 21.9 | 13.7 | no |
| rot-d21 measure_sample 65536 default | stim | 1290 | 757 | 1246.2 | 722.6 | no |
| rot-d21 one_shot | stim | 55 | 49 | 13.0 | 14.3 | yes |
| rot-d21 one_shot_again | stim | 55 | 49 | 12.9 | 14.3 | yes |
| rot-d3 build | stim | 40 | 34 | 0.0 | 0.0 | yes |
| rot-d3 build | xtim | 40 | 36 | 0.0 | 0.0 | yes |
| rot-d3 decode 1 | pymatching | 86 | 75 | 0.3 | 0.0 | yes |
| rot-d3 decode 1024 | pymatching | 86 | 75 | 0.2 | 0.1 | yes |
| rot-d3 decode 65536 | pymatching | 91 | 80 | 5.4 | 5.3 | yes |
| rot-d3 decoder_setup | pymatching | 81 | 74 | 0.0 | 0.0 | yes |
| rot-d3 dem | stim | 43 | 35 | 0.1 | 0.0 | yes |
| rot-d3 dem | xtim | 43 | 38 | 0.1 | 0.1 | yes |
| rot-d3 dem_sample 1 default | stim | 44 | 35 | 0.1 | 0.0 | yes |
| rot-d3 dem_sample 1 packed | stim | 44 | 35 | 0.1 | 0.0 | yes |
| rot-d3 dem_sample 1 packed | xtim | 44 | 39 | 0.1 | 0.2 | yes |
| rot-d3 dem_sample 1024 default | stim | 44 | 35 | 0.1 | 0.0 | yes |
| rot-d3 dem_sample 1024 packed | stim | 44 | 35 | 0.1 | 0.0 | yes |
| rot-d3 dem_sample 1024 packed | xtim | 44 | 39 | 0.1 | 0.1 | yes |
| rot-d3 dem_sample 65536 default | stim | 46 | 40 | 1.8 | 5.3 | yes |
| rot-d3 dem_sample 65536 packed | stim | 44 | 39 | 0.5 | 4.2 | yes |
| rot-d3 dem_sample 65536 packed | xtim | 44 | 39 | 0.5 | 0.2 | yes |
| rot-d3 dem_setup | stim | 44 | 35 | 0.1 | 0.0 | yes |
| rot-d3 dem_setup | xtim | 44 | 39 | 0.1 | 0.2 | yes |
| rot-d3 frame_sample 1 default | stim | 42 | 34 | 0.0 | 0.0 | yes |
| rot-d3 frame_sample 1 packed | stim | 42 | 35 | 0.0 | 0.0 | yes |
| rot-d3 frame_sample 1 packed | xtim | 42 | 40 | 0.0 | 1.0 | yes |
| rot-d3 frame_sample 1024 default | stim | 44 | 35 | 1.6 | 0.0 | no |
| rot-d3 frame_sample 1024 packed | stim | 44 | 35 | 1.6 | 0.0 | no |
| rot-d3 frame_sample 1024 packed | xtim | 44 | 40 | 1.6 | 1.2 | yes |
| rot-d3 frame_sample 65536 default | stim | 46 | 41 | 3.5 | 6.3 | yes |
| rot-d3 frame_sample 65536 packed | stim | 45 | 40 | 2.1 | 5.2 | yes |
| rot-d3 frame_sample 65536 packed | xtim | 45 | 41 | 2.1 | 1.4 | yes |
| rot-d3 frame_setup | stim | 42 | 35 | 0.0 | 0.0 | yes |
| rot-d3 frame_setup | xtim | 42 | 40 | 0.0 | 1.0 | yes |
| rot-d3 measure_sample 1 default | stim | 44 | 35 | 0.1 | 0.0 | yes |
| rot-d3 measure_sample 1 packed | stim | 44 | 35 | 0.1 | 0.0 | yes |
| rot-d3 measure_sample 1024 default | stim | 44 | 35 | 0.3 | 0.0 | yes |
| rot-d3 measure_sample 1024 packed | stim | 44 | 35 | 0.3 | 0.0 | yes |
| rot-d3 measure_sample 65536 default | stim | 49 | 38 | 5.3 | 3.9 | no |
| rot-d3 measure_sample 65536 packed | stim | 46 | 39 | 1.7 | 3.9 | yes |
| rot-d3 one_shot | stim | 42 | 35 | 0.1 | 0.0 | yes |
| rot-d3 one_shot_again | stim | 42 | 35 | 0.1 | 0.0 | yes |
| rot-d5 build | stim | 40 | 34 | 0.2 | 0.1 | yes |
| rot-d5 build | xtim | 40 | 36 | 0.2 | 0.3 | yes |
| rot-d5 decode 1 | pymatching | 87 | 76 | 1.6 | 1.0 | yes |
| rot-d5 decode 1024 | pymatching | 87 | 76 | 1.6 | 0.9 | yes |
| rot-d5 decode 65536 | pymatching | 111 | 99 | 24.7 | 24.1 | yes |
| rot-d5 decoder_setup | pymatching | 82 | 75 | 0.6 | 0.8 | yes |
| rot-d5 dem | stim | 44 | 35 | 0.7 | 0.5 | yes |
| rot-d5 dem | xtim | 44 | 39 | 0.7 | 1.1 | yes |
| rot-d5 dem_sample 1 default | stim | 44 | 35 | 0.7 | 0.5 | yes |
| rot-d5 dem_sample 1 packed | stim | 44 | 35 | 0.7 | 0.5 | yes |
| rot-d5 dem_sample 1 packed | xtim | 44 | 40 | 0.7 | 1.1 | yes |
| rot-d5 dem_sample 1024 default | stim | 45 | 35 | 0.8 | 0.7 | yes |
| rot-d5 dem_sample 1024 packed | stim | 44 | 35 | 0.7 | 0.7 | yes |
| rot-d5 dem_sample 1024 packed | xtim | 44 | 40 | 0.7 | 1.1 | yes |
| rot-d5 dem_sample 65536 packed | xtim | 45 | 41 | 1.9 | 1.6 | yes |
| rot-d5 dem_setup | stim | 44 | 35 | 0.7 | 0.5 | yes |
| rot-d5 dem_setup | xtim | 44 | 40 | 0.7 | 1.1 | yes |
| rot-d5 frame_sample 1 default | stim | 42 | 35 | 0.1 | 0.1 | yes |
| rot-d5 frame_sample 1 packed | stim | 42 | 35 | 0.1 | 0.1 | yes |
| rot-d5 frame_sample 1 packed | xtim | 42 | 42 | 0.1 | 3.2 | yes |
| rot-d5 frame_sample 1024 default | stim | 44 | 35 | 1.9 | 0.2 | no |
| rot-d5 frame_sample 1024 packed | stim | 44 | 35 | 1.7 | 0.1 | no |
| rot-d5 frame_sample 1024 packed | xtim | 44 | 43 | 1.7 | 3.4 | yes |
| rot-d5 frame_sample 65536 default | stim | 52 | 49 | 9.5 | 14.5 | yes |
| rot-d5 frame_sample 65536 packed | stim | 45 | 43 | 3.0 | 8.1 | yes |
| rot-d5 frame_sample 65536 packed | xtim | 45 | 44 | 3.0 | 4.3 | yes |
| rot-d5 frame_setup | stim | 43 | 35 | 0.1 | 0.1 | yes |
| rot-d5 frame_setup | xtim | 43 | 43 | 0.1 | 3.2 | yes |
| rot-d5 measure_sample 1 default | stim | 44 | 35 | 0.2 | 0.1 | yes |
| rot-d5 measure_sample 1 packed | stim | 44 | 35 | 0.2 | 0.1 | yes |
| rot-d5 measure_sample 1024 default | stim | 45 | 35 | 0.7 | 0.2 | yes |
| rot-d5 measure_sample 1024 packed | stim | 44 | 35 | 0.5 | 0.1 | yes |
| rot-d5 measure_sample 65536 default | stim | 65 | 46 | 21.4 | 11.9 | no |
| rot-d5 measure_sample 65536 packed | stim | 48 | 42 | 3.7 | 7.0 | yes |
| rot-d5 one_shot | stim | 42 | 35 | 0.2 | 0.1 | yes |
| rot-d5 one_shot_again | stim | 42 | 35 | 0.2 | 0.1 | yes |
