# Peak memory of the cells not won, total and what the cell adds (MiB)

d is what the cell's input and call add after everything they load is loaded. "Only loading" says that sdim's d is not above the other's by more than 3 % of the other's total.

- pymatching: 10 of 16 cells not won come only from what is loaded
- stim: 45 of 60 cells not won come only from what is loaded
- xtim: 20 of 22 cells not won come only from what is loaded

| cell | against | sdim total | other total | sdim d | other d | only loading |
|---|---|---:|---:|---:|---:|---|
| fresh-rot-d11 build | stim | 42 | 36 | 1.7 | 1.6 | yes |
| fresh-rot-d11 build | xtim | 42 | 41 | 1.7 | 4.7 | yes |
| fresh-rot-d11 one_shot | stim | 47 | 39 | 3.6 | 3.2 | yes |
| fresh-rot-d11 one_shot_again | stim | 47 | 39 | 3.2 | 3.2 | yes |
| fresh-rot-d5 build | stim | 42 | 35 | 0.2 | 0.1 | yes |
| fresh-rot-d5 build | xtim | 42 | 37 | 0.2 | 0.3 | yes |
| fresh-rot-d5 one_shot | stim | 44 | 36 | 0.4 | 0.1 | yes |
| fresh-rot-d5 one_shot_again | stim | 44 | 35 | 0.4 | 0.1 | yes |
| rep-d81 build | stim | 47 | 41 | 5.6 | 6.5 | yes |
| rep-d81 decoder_setup | pymatching | 114 | 87 | 32.3 | 13.0 | no |
| rep-d81 dem | stim | 78 | 46 | 32.4 | 11.2 | no |
| rep-d81 dem | xtim | 78 | 75 | 32.4 | 36.6 | yes |
| rep-d81 dem_setup | stim | 79 | 49 | 32.5 | 13.5 | no |
| rep-d81 dem_setup | xtim | 79 | 77 | 32.5 | 37.4 | yes |
| rep-d81 one_shot | stim | 54 | 44 | 10.5 | 8.3 | no |
| rep-d81 one_shot_again | stim | 52 | 44 | 8.2 | 8.4 | yes |
| rep-d9 build | stim | 42 | 35 | 0.1 | 0.1 | yes |
| rep-d9 build | xtim | 42 | 37 | 0.1 | 0.1 | yes |
| rep-d9 decoder_setup | pymatching | 82 | 74 | 0.3 | 0.1 | yes |
| rep-d9 dem | stim | 46 | 35 | 0.3 | 0.1 | yes |
| rep-d9 dem | xtim | 46 | 39 | 0.3 | 0.4 | yes |
| rep-d9 dem_setup | stim | 46 | 36 | 0.3 | 0.1 | yes |
| rep-d9 dem_setup | xtim | 46 | 40 | 0.3 | 0.4 | yes |
| rep-d9 one_shot | stim | 44 | 36 | 0.2 | 0.1 | yes |
| rep-d9 one_shot_again | stim | 44 | 36 | 0.2 | 0.1 | yes |
| rot-d11 build | stim | 43 | 37 | 1.4 | 1.5 | yes |
| rot-d11 build | xtim | 43 | 41 | 1.4 | 4.5 | yes |
| rot-d11 decode 1048576 | pymatching | 4653 | 4672 | 4601.4 | 4597.1 | yes |
| rot-d11 decoder_setup | pymatching | 92 | 86 | 10.5 | 11.7 | yes |
| rot-d11 dem | stim | 56 | 43 | 10.6 | 7.7 | no |
| rot-d11 dem | xtim | 56 | 53 | 10.6 | 14.3 | yes |
| rot-d11 dem_setup | stim | 57 | 47 | 10.3 | 11.2 | yes |
| rot-d11 dem_setup | xtim | 57 | 54 | 10.3 | 14.6 | yes |
| rot-d11 one_shot | stim | 47 | 37 | 2.7 | 1.8 | yes |
| rot-d11 one_shot_again | stim | 46 | 38 | 2.3 | 1.9 | yes |
| rot-d11-biased build | stim | 43 | 37 | 1.5 | 1.4 | yes |
| rot-d11-biased build | xtim | 43 | 41 | 1.5 | 4.6 | yes |
| rot-d11-biased decode 1048576 | pymatching | 3407 | 3420 | 3354.6 | 3345.2 | yes |
| rot-d11-biased decoder_setup | pymatching | 99 | 80 | 16.8 | 6.3 | no |
| rot-d11-biased dem | stim | 63 | 40 | 16.8 | 5.0 | no |
| rot-d11-biased dem | xtim | 63 | 53 | 16.8 | 14.1 | no |
| rot-d11-biased dem_setup | stim | 63 | 42 | 16.9 | 6.6 | no |
| rot-d11-biased dem_setup | xtim | 63 | 54 | 16.9 | 14.6 | no |
| rot-d11-biased one_shot | stim | 47 | 37 | 2.7 | 1.8 | yes |
| rot-d11-biased one_shot_again | stim | 46 | 37 | 2.3 | 1.8 | yes |
| rot-d11-p0.01 build | stim | 43 | 37 | 1.4 | 1.6 | yes |
| rot-d11-p0.01 build | xtim | 43 | 41 | 1.4 | 4.5 | yes |
| rot-d11-p0.01 decode 1024 | pymatching | 103 | 90 | 51.5 | 15.9 | no |
| rot-d11-p0.01 decoder_setup | pymatching | 93 | 86 | 10.6 | 11.3 | yes |
| rot-d11-p0.01 dem | stim | 56 | 43 | 10.5 | 7.8 | no |
| rot-d11-p0.01 dem | xtim | 56 | 53 | 10.5 | 14.4 | yes |
| rot-d11-p0.01 dem_setup | stim | 57 | 47 | 10.5 | 11.4 | yes |
| rot-d11-p0.01 dem_setup | xtim | 57 | 54 | 10.5 | 14.4 | yes |
| rot-d11-p0.01 one_shot | stim | 47 | 37 | 2.7 | 1.8 | yes |
| rot-d11-p0.01 one_shot_again | stim | 46 | 37 | 2.3 | 1.8 | yes |
| rot-d21 build | stim | 51 | 46 | 9.7 | 11.3 | yes |
| rot-d21 decode 65536 | pymatching | 2297 | 2315 | 2244.7 | 2240.3 | yes |
| rot-d21 dem | stim | 119 | 96 | 72.9 | 61.0 | no |
| rot-d21 dem_setup | stim | 119 | 125 | 73.0 | 89.3 | yes |
| rot-d21 one_shot | stim | 62 | 50 | 17.5 | 14.5 | no |
| rot-d21 one_shot_again | stim | 59 | 50 | 14.6 | 14.4 | yes |
| rot-d3 build | stim | 42 | 35 | 0.0 | 0.0 | yes |
| rot-d3 build | xtim | 42 | 37 | 0.0 | 0.0 | yes |
| rot-d3 decoder_setup | pymatching | 82 | 74 | 0.1 | 0.0 | yes |
| rot-d3 dem | stim | 46 | 35 | 0.1 | 0.0 | yes |
| rot-d3 dem | xtim | 46 | 39 | 0.1 | 0.2 | yes |
| rot-d3 dem_setup | stim | 46 | 36 | 0.1 | 0.0 | yes |
| rot-d3 dem_setup | xtim | 46 | 40 | 0.1 | 0.2 | yes |
| rot-d3 one_shot | stim | 44 | 36 | 0.0 | 0.0 | yes |
| rot-d3 one_shot_again | stim | 44 | 36 | 0.1 | 0.0 | yes |
| rot-d3-r5000 build | stim | 110 | 104 | 68.0 | 68.4 | yes |
| rot-d3-r5000 decode 1024 | pymatching | 480 | 505 | 427.6 | 430.1 | yes |
| rot-d3-r5000 dem | stim | 312 | 246 | 265.9 | 210.5 | no |
| rot-d3-r5000 dem_setup | stim | 312 | 301 | 265.8 | 265.2 | yes |
| rot-d3-r5000 loop_dem | stim | 276 | 144 | 229.7 | 108.4 | no |
| rot-d3-r5000 one_shot | stim | 154 | 124 | 110.4 | 88.1 | no |
| rot-d3-r5000 one_shot_again | stim | 132 | 124 | 88.3 | 87.9 | yes |
| rot-d3-r5000 read | stim | 151 | 144 | 108.4 | 108.3 | yes |
| rot-d5 build | stim | 42 | 35 | 0.2 | 0.1 | yes |
| rot-d5 build | xtim | 42 | 37 | 0.2 | 0.3 | yes |
| rot-d5 decoder_setup | pymatching | 83 | 75 | 0.8 | 0.7 | yes |
| rot-d5 dem | stim | 47 | 36 | 0.8 | 0.4 | yes |
| rot-d5 dem | xtim | 47 | 40 | 0.8 | 1.1 | yes |
| rot-d5 dem_setup | stim | 47 | 36 | 0.7 | 0.7 | yes |
| rot-d5 dem_setup | xtim | 47 | 41 | 0.7 | 1.1 | yes |
| rot-d5 one_shot | stim | 44 | 36 | 0.2 | 0.1 | yes |
| rot-d5 one_shot_again | stim | 44 | 36 | 0.2 | 0.1 | yes |
| rot-d5-r1000 build | stim | 70 | 64 | 28.5 | 28.8 | yes |
| rot-d5-r1000 decode 1 | pymatching | 375 | 384 | 323.3 | 308.9 | no |
| rot-d5-r1000 decode 1024 | pymatching | 375 | 370 | 323.3 | 295.8 | no |
| rot-d5-r1000 decode 64 | pymatching | 358 | 360 | 306.0 | 285.4 | no |
| rot-d5-r1000 decode 65536 | pymatching | 5175 | 5168 | 5123.0 | 5093.6 | yes |
| rot-d5-r1000 dem | stim | 226 | 168 | 180.1 | 132.7 | no |
| rot-d5-r1000 dem_setup | stim | 226 | 223 | 179.5 | 187.9 | yes |
| rot-d5-r1000 loop_dem | stim | 209 | 79 | 163.4 | 43.5 | no |
| rot-d5-r1000 one_shot | stim | 93 | 73 | 48.4 | 37.4 | no |
| rot-d5-r1000 one_shot_again | stim | 82 | 73 | 38.1 | 37.2 | yes |
| rot-d5-r1000 read | stim | 86 | 79 | 43.9 | 43.5 | yes |
