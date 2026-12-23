# Non-Clifford comparison

Machine: Intel(R) Xeon(R) Processor @ 2.10GHz, 4 cores, Linux-6.18.44-fc-v5705-x86_64-with-glibc2.39.

| Tool | Versions and instruction set |
|---|---|
| sdim_int | commit 750c0bfead75, isa avx512 |
| sdim_tg | commit c88910c93d6c, isa avx512 |
| sdim_2c | commit 2c6c7887d570, isa avx512 |
| clifft | clifft 0.15.0, isa avx512 |
| clifft_share | clifft 0.15.0, isa avx512 |
| clifft_recon | clifft 0.15.0, isa avx512 |
| sdim_tg_avx2 | commit c88910c93d6c, isa avx2 |
| sdim_2c_avx2 | commit 2c6c7887d570, isa avx2 |
| clifft_avx2 | clifft 0.15.0, isa avx2 |
| clifft_share_avx2 | clifft 0.15.0, isa avx2 |
| clifft_recon_avx2 | clifft 0.15.0, isa avx2 |

## Wins, ties and losses

| sdim | against | threads | wins | ties | losses |
|---|---|---:|---:|---:|---:|
| sdim_2c | clifft | 1 | 48 | 5 | 3 |
| sdim_2c | clifft_recon | 1 | 49 | 3 | 4 |
| sdim_2c | clifft_share | 1 | 48 | 2 | 6 |
| sdim_2c_avx2 | clifft_avx2 | 1 | 48 | 5 | 3 |
| sdim_2c_avx2 | clifft_recon_avx2 | 1 | 47 | 4 | 5 |
| sdim_2c_avx2 | clifft_share_avx2 | 1 | 49 | 2 | 5 |
| sdim_int | clifft | 1 | 50 | 3 | 3 |
| sdim_int | clifft_recon | 1 | 49 | 2 | 5 |
| sdim_int | clifft_share | 1 | 49 | 1 | 6 |
| sdim_tg | clifft | 1 | 46 | 7 | 3 |
| sdim_tg | clifft_recon | 1 | 50 | 1 | 5 |
| sdim_tg | clifft_share | 1 | 50 | 0 | 6 |
| sdim_tg_avx2 | clifft_avx2 | 1 | 50 | 3 | 3 |
| sdim_tg_avx2 | clifft_recon_avx2 | 1 | 48 | 3 | 5 |
| sdim_tg_avx2 | clifft_share_avx2 | 1 | 48 | 2 | 6 |

## Losses, largest first

Each line is one cell and the tool with the largest gap to that sdim variant.

| times | sdim | against | circuit | step | threads | sdim | other |
|---:|---|---|---|---|---:|---:|---:|
| 2.39 | sdim_tg_avx2 | clifft_recon_avx2 | surface_d11_no_t | per shot, post-selected | 1 | 918 ns | 384 ns |
| 2.37 | sdim_2c_avx2 | clifft_recon_avx2 | surface_d11_no_t | per shot, post-selected | 1 | 911 ns | 384 ns |
| 2.17 | sdim_tg | clifft_share | surface_d11_no_t | per shot, post-selected | 1 | 820 ns | 378 ns |
| 2.15 | sdim_2c | clifft_share | surface_d11_no_t | per shot, post-selected | 1 | 814 ns | 378 ns |
| 1.70 | sdim_int | clifft_share | surface_d11_no_t | per shot, post-selected | 1 | 644 ns | 378 ns |
| 1.43 | sdim_tg_avx2 | clifft_share_avx2 | surface_d5_no_t | per shot, 1000 | 1 | 114 ns | 79.4 ns |
| 1.43 | sdim_2c_avx2 | clifft_share_avx2 | surface_d5_no_t | per shot, 1000 | 1 | 113 ns | 79.4 ns |
| 1.38 | sdim_int | clifft_share | memory_d5_t5 | per shot, 1000 | 1 | 115 ns | 82.9 ns |
| 1.37 | sdim_tg | clifft_share | memory_d5_t5 | per shot, 1000 | 1 | 113 ns | 82.9 ns |
| 1.33 | sdim_2c | clifft_share | memory_d5_t5 | per shot, 1000 | 1 | 110 ns | 82.9 ns |
| 1.32 | sdim_2c_avx2 | clifft_share_avx2 | memory_d5_t5 | per shot, 1000 | 1 | 113 ns | 85.1 ns |
| 1.32 | sdim_2c_avx2 | clifft_recon_avx2 | cultivation_d3_no_t | per shot, 1000 | 1 | 64.1 ns | 48.4 ns |
| 1.32 | sdim_tg_avx2 | clifft_recon_avx2 | cultivation_d3_no_t | per shot, 1000 | 1 | 63.8 ns | 48.4 ns |
| 1.31 | sdim_tg | clifft_share | surface_d5_no_t | per shot, 1000 | 1 | 106 ns | 80.9 ns |
| 1.31 | sdim_2c | clifft_share | surface_d5_no_t | per shot, 1000 | 1 | 106 ns | 80.9 ns |
| 1.29 | sdim_int | clifft_share | surface_d5_no_t | per shot, 1000 | 1 | 104 ns | 80.9 ns |
| 1.28 | sdim_tg_avx2 | clifft_share_avx2 | memory_d3_t3 | per shot, 1000 | 1 | 41.8 ns | 32.6 ns |
| 1.25 | sdim_tg_avx2 | clifft_share_avx2 | memory_d5_t5 | per shot, 1000 | 1 | 107 ns | 85.1 ns |
| 1.25 | sdim_2c_avx2 | clifft_share_avx2 | memory_d3_t3 | per shot, 1000 | 1 | 40.8 ns | 32.6 ns |
| 1.20 | sdim_tg | clifft_share | memory_d3_t3 | per shot, 1000 | 1 | 38.3 ns | 31.9 ns |
| 1.19 | sdim_int | clifft_share | cultivation_d3_no_t | per shot, 1000 | 1 | 57.2 ns | 48 ns |
| 1.19 | sdim_int | clifft_share | memory_d3_t3 | per shot, 1000 | 1 | 37.9 ns | 31.9 ns |
| 1.18 | sdim_2c | clifft_share | memory_d3_t3 | per shot, 1000 | 1 | 37.6 ns | 31.9 ns |
| 1.17 | sdim_2c | clifft_share | cultivation_d3_no_t | per shot, 1000 | 1 | 56.1 ns | 48 ns |
| 1.17 | sdim_tg | clifft_share | cultivation_d3_no_t | per shot, 1000 | 1 | 56.1 ns | 48 ns |
| 1.08 | sdim_tg | clifft_share | color5_cultivation | per shot, 1000 | 1 | 680 ns | 628 ns |
| 1.08 | sdim_2c | clifft_share | color5_cultivation | per shot, 1000 | 1 | 677 ns | 628 ns |
| 1.06 | sdim_tg_avx2 | clifft_share_avx2 | color5_cultivation | per shot, 1000 | 1 | 677 ns | 640 ns |
| 1.03 | sdim_int | clifft_share | color5_cultivation | per shot, 1000 | 1 | 646 ns | 628 ns |

## What a tool does not take

| circuit | tool | reason |
|---|---|---|
| random_n12_t8 | sdim_int | not supported: MagicCircuitError: NONCOMMUTING_T_GATES: T at instruction 101 (qudit 2) and T at instruction 334 (qudit 6) hav |
| random_n12_t8 | sdim_tg | not supported: MagicCircuitError: NONCOMMUTING_T_GATES: T at instruction 101 (qudit 2) and T at instruction 334 (qudit 6) hav |
| random_n12_t8 | sdim_2c | not supported: MagicCircuitError: NONCOMMUTING_T_GATES: T at instruction 101 (qudit 2) and T at instruction 334 (qudit 6) hav |
| random_n20_t12 | sdim_int | not supported: MagicCircuitError: NONCOMMUTING_T_GATES: T at instruction 101 (qudit 15) and T at instruction 429 (qudit 19) h |
| random_n20_t12 | sdim_tg | not supported: MagicCircuitError: NONCOMMUTING_T_GATES: T at instruction 101 (qudit 15) and T at instruction 429 (qudit 19) h |
| random_n20_t12 | sdim_2c | not supported: MagicCircuitError: NONCOMMUTING_T_GATES: T at instruction 101 (qudit 15) and T at instruction 429 (qudit 19) h |

## Every cell

Median of all samples, with the spread as a percentage in brackets.

### cultivation_d3, 1 thread

| step | sdim_int | sdim_tg | sdim_2c | clifft | clifft_share | clifft_recon | sdim_tg_avx2 | sdim_2c_avx2 | clifft_avx2 | clifft_share_avx2 | clifft_recon_avx2 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| per shot, 1 | 3.8 us (1) | 5.05 us (1) | 5.3 us (2) | 5.61 us (1) | 8.11 us (1) | 11.3 us (3) | 5.33 us (3) | 5.42 us (2) | 5.57 us (3) | 7.91 us (2) | 11.2 us (3) |
| per shot, 1000 | 67.5 ns (39) | 65.9 ns (25) | 65.7 ns (29) | 81.8 ns (13) | 79.8 ns (4) | 76 ns (14) | 71.5 ns (24) | 72.8 ns (23) | 77.5 ns (13) | 75.6 ns (10) | 74.2 ns (10) |
| per shot, large batch | 23.5 ns (10) | 23.1 ns (11) | 23.2 ns (17) | 58.5 ns (5) | 57.6 ns (10) | 52.8 ns (8) | 30.7 ns (11) | 29.8 ns (9) | 57.7 ns (11) | 57 ns (7) | 49.9 ns (9) |
| per shot, post-selected | 11.8 ns (22) | 10.5 ns (29) | 11.2 ns (16) | 58 ns (5) | 59.3 ns (8) | 58 ns (4) | 15.4 ns (13) | 15 ns (10) | 59.5 ns (6) | 57.4 ns (12) | 56.7 ns (5) |

### cultivation_d3_p0.0005, 1 thread

| step | sdim_int | sdim_tg | sdim_2c | clifft | clifft_share | clifft_recon | sdim_tg_avx2 | sdim_2c_avx2 | clifft_avx2 | clifft_share_avx2 | clifft_recon_avx2 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| per shot, 1 | 4.04 us (1) | 5.12 us (2) | 5.07 us (2) | 5.41 us (6) | 6.97 us (3) | 10.4 us (2) | 5.18 us (10) | 5.12 us (10) | 5.33 us (6) | 7.48 us (1) | 10.7 us (1) |
| per shot, 1000 | 44.5 ns (36) | 44.3 ns (22) | 43.2 ns (24) | 63.5 ns (14) | 60.7 ns (11) | 55.4 ns (11) | 46.4 ns (25) | 48.6 ns (38) | 66.3 ns (18) | 63.5 ns (9) | 55.5 ns (16) |
| per shot, large batch | 14.6 ns (11) | 15 ns (13) | 14.9 ns (13) | 47.3 ns (7) | 46.3 ns (13) | 38.2 ns (7) | 17.8 ns (15) | 17.5 ns (7) | 46.2 ns (13) | 45.4 ns (10) | 36.6 ns (11) |
| per shot, post-selected | 8.94 ns (14) | 8.02 ns (23) | 8.27 ns (25) | 54.5 ns (9) | 53.3 ns (9) | 48.6 ns (11) | 10.1 ns (17) | 9.6 ns (22) | 55.2 ns (10) | 54.1 ns (12) | 49.2 ns (8) |

### cultivation_d5, 1 thread

| step | sdim_int | sdim_tg | sdim_2c | clifft | clifft_share | clifft_recon | sdim_tg_avx2 | sdim_2c_avx2 | clifft_avx2 | clifft_share_avx2 | clifft_recon_avx2 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| per shot, 1 | 4.76 us (2) | 6.07 us (2) | 6.05 us (2) | 9.04 us (5) | 19.4 us (2) | 19.6 us (2) | 5.88 us (1) | 5.65 us (12) | 8.75 us (2) | 19.3 us (7) | 19.4 us (2) |
| per shot, 1000 | 695 ns (17) | 702 ns (13) | 718 ns (5) | 1.57 us (14) | 1.2 us (9) | 1.26 us (15) | 693 ns (10) | 679 ns (14) | 1.84 us (7) | 1.09 us (17) | 1.09 us (10) |
| per shot, large batch | 370 ns (8) | 192 ns (6) | 192 ns (4) | 1.59 us (6) | 959 ns (8) | 953 ns (6) | 208 ns (4) | 208 ns (9) | 1.9 us (2) | 904 ns (6) | 877 ns (3) |
| per shot, post-selected | 62.4 ns (13) | 50.5 ns (8) | 49.1 ns (10) | 124 ns (9) | 121 ns (9) | 122 ns (9) | 66.3 ns (11) | 65.5 ns (12) | 125 ns (6) | 125 ns (8) | 120 ns (7) |

### cultivation_d5_p0.0005, 1 thread

| step | sdim_int | sdim_tg | sdim_2c | clifft | clifft_share | clifft_recon | sdim_tg_avx2 | sdim_2c_avx2 | clifft_avx2 | clifft_share_avx2 | clifft_recon_avx2 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| per shot, 1 | 4.06 us (5) | 5.58 us (7) | 5.15 us (10) | 8.61 us (2) | 19.1 us (1) | 18.8 us (5) | 5.55 us (5) | 5.58 us (0) | 7.68 us (3) | 18.2 us (3) | 18.9 us (1) |
| per shot, 1000 | 367 ns (77) | 404 ns (53) | 368 ns (53) | 1.36 us (5) | 785 ns (10) | 744 ns (51) | 393 ns (68) | 379 ns (19) | 1.68 us (10) | 643 ns (16) | 696 ns (16) |
| per shot, large batch | 154 ns (9) | 95.6 ns (11) | 91.8 ns (6) | 1.46 us (4) | 481 ns (6) | 498 ns (7) | 110 ns (8) | 107 ns (8) | 1.67 us (8) | 451 ns (10) | 455 ns (8) |
| per shot, post-selected | 30.3 ns (11) | 25.4 ns (5) | 24.4 ns (8) | 155 ns (8) | 156 ns (6) | 161 ns (10) | 36.8 ns (9) | 37.4 ns (14) | 151 ns (8) | 157 ns (12) | 156 ns (6) |

### color5_cultivation, 1 thread

| step | sdim_int | sdim_tg | sdim_2c | clifft | clifft_share | clifft_recon | sdim_tg_avx2 | sdim_2c_avx2 | clifft_avx2 | clifft_share_avx2 | clifft_recon_avx2 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| per shot, 1 | 4.39 us (13) | 5.88 us (3) | 5.77 us (4) | 8 us (1) | 18.1 us (4) | 18.4 us (0) | 5.84 us (13) | 5.87 us (3) | 7.9 us (3) | 18.5 us (2) | 18.3 us (4) |
| per shot, 1000 | 646 ns (22) | 680 ns (16) | 677 ns (19) | 687 ns (14) | 628 ns (15) | 631 ns (4) | 677 ns (18) | 680 ns (11) | 842 ns (5) | 640 ns (8) | 632 ns (8) |
| per shot, large batch | 347 ns (12) | 168 ns (11) | 164 ns (8) | 734 ns (7) | 478 ns (3) | 489 ns (7) | 196 ns (6) | 194 ns (4) | 893 ns (8) | 477 ns (4) | 479 ns (5) |
| per shot, post-selected | 49.3 ns (12) | 47.9 ns (12) | 47.6 ns (16) | 118 ns (8) | 120 ns (3) | 120 ns (11) | 65.8 ns (8) | 65.3 ns (8) | 118 ns (10) | 118 ns (11) | 125 ns (47) |

### ch_cultivation, 1 thread

| step | sdim_int | sdim_tg | sdim_2c | clifft | clifft_share | clifft_recon | sdim_tg_avx2 | sdim_2c_avx2 | clifft_avx2 | clifft_share_avx2 | clifft_recon_avx2 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| per shot, 1 | 4.36 us (0) | 5.06 us (2) | 5.05 us (1) | 5.4 us (3) | 5.54 us (13) | 5.62 us (11) | 4.67 us (9) | 5.17 us (10) | 5.3 us (6) | 5.61 us (1) | 5.79 us (1) |
| per shot, 1000 | 16.4 ns (13) | 17.2 ns (4) | 16.5 ns (12) | 29.7 ns (5) | 20 ns (11) | 20.1 ns (17) | 16.1 ns (18) | 16.9 ns (14) | 33.6 ns (16) | 20.1 ns (5) | 19.9 ns (9) |
| per shot, large batch | 0.845 ns (11) | 0.89 ns (6) | 0.918 ns (7) | 27 ns (8) | 13.4 ns (11) | 12.9 ns (11) | 0.926 ns (15) | 0.954 ns (17) | 28.2 ns (7) | 13.4 ns (6) | 13.5 ns (4) |
| per shot, post-selected | 0.986 ns (14) | 1.05 ns (19) | 1.07 ns (11) | 22.1 ns (12) | 22.9 ns (11) | 21.6 ns (11) | 1.06 ns (12) | 1.06 ns (21) | 21.6 ns (6) | 22.1 ns (4) | 22.8 ns (8) |

### distillation_15_1_3, 1 thread

| step | sdim_int | sdim_tg | sdim_2c | clifft | clifft_share | clifft_recon | sdim_tg_avx2 | sdim_2c_avx2 | clifft_avx2 | clifft_share_avx2 | clifft_recon_avx2 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| per shot, 1 | 4.35 us (1) | 5.11 us (3) | 5.33 us (5) | 5.32 us (6) | 6.61 us (0) | 7.2 us (2) | 5.01 us (2) | 5.17 us (3) | 5.44 us (0) | 6.43 us (2) | 7.16 us (4) |
| per shot, 1000 | 30.8 ns (8) | 30.3 ns (13) | 31.2 ns (7) | 41.9 ns (10) | 41.3 ns (7) | 33.6 ns (6) | 31.9 ns (14) | 33.1 ns (6) | 40.8 ns (12) | 45.8 ns (7) | 34.4 ns (8) |
| per shot, large batch | 6.63 ns (7) | 6.67 ns (8) | 6.79 ns (7) | 31.5 ns (9) | 31.2 ns (8) | 20.8 ns (6) | 8.01 ns (8) | 7.91 ns (6) | 30.6 ns (5) | 29.2 ns (11) | 20.8 ns (10) |
| per shot, post-selected | 6.61 ns (15) | 6.6 ns (14) | 6.77 ns (5) | 38.6 ns (12) | 38 ns (8) | 27.9 ns (8) | 7.28 ns (17) | 7.24 ns (10) | 39 ns (9) | 37.7 ns (6) | 28.4 ns (7) |

### memory_d3_t3, 1 thread

| step | sdim_int | sdim_tg | sdim_2c | clifft | clifft_share | clifft_recon | sdim_tg_avx2 | sdim_2c_avx2 | clifft_avx2 | clifft_share_avx2 | clifft_recon_avx2 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| per shot, 1 | 4.05 us (2) | 5.26 us (11) | 5.25 us (3) | 5.52 us (3) | 7.21 us (3) | 8.01 us (1) | 5.45 us (1) | 5.1 us (2) | 5.74 us (7) | 7.26 us (0) | 8 us (1) |
| per shot, 1000 | 37.9 ns (29) | 38.3 ns (4) | 37.6 ns (16) | 40 ns (8) | 31.9 ns (6) | 35.7 ns (6) | 41.8 ns (13) | 40.8 ns (17) | 44.7 ns (5) | 32.6 ns (4) | 35.7 ns (3) |
| per shot, large batch | 11.1 ns (3) | 10.8 ns (9) | 10.8 ns (13) | 37.6 ns (6) | 25.6 ns (3) | 27.2 ns (6) | 13.4 ns (7) | 13.2 ns (3) | 39.7 ns (3) | 24.4 ns (9) | 27.1 ns (7) |
| per shot, post-selected | 7.28 ns (24) | 7.49 ns (34) | 7.68 ns (27) | 48 ns (5) | 47.6 ns (6) | 50.1 ns (4) | 9.73 ns (22) | 9.82 ns (20) | 47.6 ns (5) | 47.4 ns (7) | 50.2 ns (7) |

### memory_d5_t5, 1 thread

| step | sdim_int | sdim_tg | sdim_2c | clifft | clifft_share | clifft_recon | sdim_tg_avx2 | sdim_2c_avx2 | clifft_avx2 | clifft_share_avx2 | clifft_recon_avx2 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| per shot, 1 | 4.08 us (17) | 5.51 us (6) | 5.25 us (8) | 6.3 us (11) | 13.4 us (2) | 16.6 us (2) | 5.22 us (3) | 4.97 us (3) | 6.27 us (3) | 14 us (1) | 16.5 us (0) |
| per shot, 1000 | 115 ns (38) | 113 ns (28) | 110 ns (31) | 115 ns (20) | 82.9 ns (9) | 92.6 ns (14) | 107 ns (36) | 113 ns (26) | 118 ns (16) | 85.1 ns (13) | 96.2 ns (4) |
| per shot, large batch | 43.5 ns (10) | 42.5 ns (5) | 42.8 ns (8) | 156 ns (5) | 120 ns (8) | 124 ns (9) | 47.4 ns (11) | 46.2 ns (10) | 158 ns (5) | 121 ns (5) | 127 ns (7) |
| per shot, post-selected | 20.6 ns (11) | 19 ns (15) | 19.2 ns (7) | 147 ns (8) | 147 ns (5) | 152 ns (9) | 26.6 ns (15) | 25.5 ns (12) | 145 ns (5) | 145 ns (5) | 155 ns (7) |

### random_n12_t8, 1 thread

| step | clifft | clifft_share | clifft_recon | clifft_avx2 | clifft_share_avx2 | clifft_recon_avx2 |
|---|---:|---:|---:|---:|---:|---:|
| per shot, 1 | 5.43 us (8) | 6.91 us (2) | 6.49 us (6) | 5.32 us (3) | 6.76 us (1) | 6.61 us (3) |
| per shot, 1000 | 78.7 ns (11) | 85.5 ns (8) | 83.2 ns (11) | 84.7 ns (12) | 83 ns (15) | 81.9 ns (14) |
| per shot, large batch | 66.9 ns (11) | 67 ns (7) | 66.6 ns (12) | 69 ns (9) | 68.3 ns (7) | 67.8 ns (6) |
| per shot, post-selected | 27.2 ns (13) | 28 ns (11) | 27.9 ns (16) | 28.2 ns (12) | 28.9 ns (11) | 29.5 ns (13) |

### random_n20_t12, 1 thread

| step | clifft | clifft_share | clifft_recon | clifft_avx2 | clifft_share_avx2 | clifft_recon_avx2 |
|---|---:|---:|---:|---:|---:|---:|
| per shot, 1 | 5.85 us (5) | 8.76 us (2) | 9.07 us (3) | 5.62 us (3) | 9.51 us (0) | 9.62 us (1) |
| per shot, 1000 | 106 ns (14) | 104 ns (12) | 101 ns (15) | 112 ns (7) | 106 ns (10) | 109 ns (9) |
| per shot, large batch | 89.1 ns (12) | 86.3 ns (9) | 86.7 ns (8) | 87.4 ns (14) | 91.2 ns (9) | 89.7 ns (8) |
| per shot, post-selected | 38.3 ns (11) | 36.4 ns (14) | 29.4 ns (10) | 39.3 ns (22) | 38.9 ns (15) | 29 ns (12) |

### mirror_n12_t8, 1 thread

| step | sdim_int | sdim_tg | sdim_2c | clifft | clifft_share | clifft_recon | sdim_tg_avx2 | sdim_2c_avx2 | clifft_avx2 | clifft_share_avx2 | clifft_recon_avx2 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| per shot, 1 | 4.02 us (3) | 4.83 us (9) | 4.67 us (3) | 5.18 us (0) | 6.77 us (11) | 6.42 us (2) | 4.92 us (1) | 5.12 us (3) | 5.31 us (6) | 6.49 us (4) | 6.38 us (3) |
| per shot, 1000 | 28.7 ns (47) | 27.2 ns (31) | 27.4 ns (33) | 51.9 ns (15) | 30.7 ns (18) | 32.3 ns (11) | 31.2 ns (24) | 29.5 ns (34) | 54.5 ns (14) | 31.7 ns (15) | 30.9 ns (10) |
| per shot, large batch | 6.96 ns (27) | 6.69 ns (11) | 6.91 ns (21) | 45.9 ns (7) | 23.6 ns (11) | 23.3 ns (9) | 8.96 ns (14) | 9.05 ns (23) | 52.1 ns (9) | 22.6 ns (10) | 23.2 ns (9) |
| per shot, post-selected | 6.56 ns (30) | 6.15 ns (25) | 6.03 ns (23) | 35.9 ns (8) | 36 ns (8) | 38 ns (12) | 6.65 ns (24) | 6.96 ns (18) | 37.9 ns (16) | 36.8 ns (5) | 35.7 ns (6) |

### mirror_n20_t12, 1 thread

| step | sdim_int | sdim_tg | sdim_2c | clifft | clifft_share | clifft_recon | sdim_tg_avx2 | sdim_2c_avx2 | clifft_avx2 | clifft_share_avx2 | clifft_recon_avx2 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| per shot, 1 | 3.75 us (3) | 5.02 us (12) | 5.14 us (3) | 6.12 us (1) | 9.01 us (10) | 9.13 us (2) | 5.22 us (8) | 5.09 us (8) | 5.92 us (6) | 8.95 us (3) | 9.16 us (4) |
| per shot, 1000 | 53.7 ns (60) | 52.1 ns (50) | 51.7 ns (43) | 94.6 ns (12) | 89.8 ns (14) | 90.3 ns (11) | 57.7 ns (40) | 54.3 ns (45) | 90.8 ns (8) | 85.9 ns (7) | 93.2 ns (15) |
| per shot, large batch | 24.4 ns (9) | 23 ns (14) | 24.1 ns (13) | 66 ns (7) | 64.3 ns (13) | 65.3 ns (14) | 27.8 ns (17) | 27.2 ns (10) | 64 ns (9) | 61.7 ns (8) | 62.9 ns (10) |
| per shot, post-selected | 22.2 ns (17) | 20.7 ns (19) | 21.2 ns (12) | 59.2 ns (11) | 59 ns (13) | 59.4 ns (7) | 23 ns (11) | 22.5 ns (23) | 56.9 ns (9) | 57.9 ns (8) | 57 ns (12) |

### surface_d5_no_t, 1 thread

| step | sdim_int | sdim_tg | sdim_2c | clifft | clifft_share | clifft_recon | sdim_tg_avx2 | sdim_2c_avx2 | clifft_avx2 | clifft_share_avx2 | clifft_recon_avx2 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| per shot, 1 | 3.99 us (4) | 5.24 us (7) | 5.18 us (4) | 6.42 us (3) | 14.7 us (6) | 14.8 us (5) | 5.54 us (2) | 5.44 us (1) | 6.6 us (1) | 15.2 us (1) | 14.6 us (4) |
| per shot, 1000 | 104 ns (11) | 106 ns (8) | 106 ns (12) | 84.6 ns (11) | 80.9 ns (11) | 81 ns (15) | 114 ns (11) | 113 ns (14) | 85.8 ns (6) | 79.4 ns (10) | 81.5 ns (10) |
| per shot, large batch | 41.8 ns (12) | 40.6 ns (10) | 41.1 ns (7) | 128 ns (3) | 117 ns (6) | 117 ns (2) | 47.1 ns (5) | 46.5 ns (7) | 125 ns (10) | 115 ns (9) | 113 ns (6) |
| per shot, post-selected | 18.6 ns (11) | 18.5 ns (16) | 18.1 ns (9) | 150 ns (4) | 142 ns (6) | 141 ns (5) | 26.7 ns (8) | 27.2 ns (5) | 145 ns (10) | 139 ns (7) | 139 ns (6) |

### surface_d11_no_t, 1 thread

| step | sdim_int | sdim_tg | sdim_2c | clifft | clifft_share | clifft_recon | sdim_tg_avx2 | sdim_2c_avx2 | clifft_avx2 | clifft_share_avx2 | clifft_recon_avx2 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| per shot, 1 | 5.64 us (1) | 7.13 us (1) | 6.46 us (16) | 20.4 us (17) | 113 us (14) | 113 us (9) | 5.91 us (13) | 5.75 us (16) | 20.1 us (16) | 112 us (2) | 116 us (5) |
| per shot, 1000 | 839 ns (6) | 785 ns (14) | 756 ns (38) | 1.17 us (17) | 850 ns (17) | 842 ns (16) | 507 ns (20) | 524 ns (14) | 1.19 us (17) | 855 ns (39) | 875 ns (26) |
| per shot, large batch | 431 ns (10) | 602 ns (9) | 597 ns (15) | 1.39 us (10) | 1.26 us (9) | 1.28 us (11) | 711 ns (9) | 692 ns (6) | 1.35 us (11) | 1.27 us (6) | 1.25 us (3) |
| per shot, post-selected | 644 ns (8) | 820 ns (12) | 814 ns (11) | 489 ns (16) | 378 ns (18) | 385 ns (17) | 918 ns (7) | 911 ns (10) | 496 ns (8) | 394 ns (10) | 384 ns (7) |

### cultivation_d3_no_t, 1 thread

| step | sdim_int | sdim_tg | sdim_2c | clifft | clifft_share | clifft_recon | sdim_tg_avx2 | sdim_2c_avx2 | clifft_avx2 | clifft_share_avx2 | clifft_recon_avx2 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| per shot, 1 | 4.19 us (1) | 5.65 us (3) | 5.4 us (5) | 6.06 us (2) | 10.6 us (1) | 10.6 us (1) | 5.46 us (2) | 5.56 us (5) | 5.95 us (5) | 10.6 us (1) | 10.6 us (0) |
| per shot, 1000 | 57.2 ns (10) | 56.1 ns (9) | 56.1 ns (13) | 51.5 ns (5) | 48 ns (7) | 48.4 ns (7) | 63.8 ns (15) | 64.1 ns (14) | 50.7 ns (11) | 48.8 ns (14) | 48.4 ns (7) |
| per shot, large batch | 15.8 ns (3) | 15.6 ns (2) | 15.7 ns (6) | 38 ns (4) | 30.2 ns (10) | 30.3 ns (5) | 21.9 ns (6) | 21.9 ns (7) | 37.8 ns (5) | 30.3 ns (5) | 30.2 ns (5) |
| per shot, post-selected | 10.7 ns (13) | 10.4 ns (14) | 10.7 ns (8) | 53 ns (5) | 46.5 ns (5) | 46.1 ns (3) | 14.3 ns (8) | 14.1 ns (6) | 53.8 ns (4) | 46 ns (5) | 46.7 ns (5) |

