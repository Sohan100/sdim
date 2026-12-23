# Non-Clifford comparison

Machine: Intel(R) Xeon(R) Processor @ 2.10GHz, 4 cores, Linux-6.18.44-fc-v5705-x86_64-with-glibc2.39.

| Tool | Versions and instruction set |
|---|---|
| sdim_int | commit 750c0bfead75, isa avx512 |
| sdim_tg | commit c88910c93d6c, isa avx512 |
| clifft | clifft 0.15.0, isa avx512 |
| tsim | bloqade-tsim 1.1.0, jax 0.12.2, numba 0.68.1, isa host CPU through numba and XLA |
| xtim | xtim 4.4.0, engine xtim-engine-19, isa avx2 (the wheel has no AVX-512 code) |
| sdim_int_avx2 | commit 750c0bfead75, isa avx2 |
| sdim_tg_avx2 | commit c88910c93d6c, isa avx2 |
| clifft_avx2 | clifft 0.15.0, isa avx2 |
| sdim_int_phase | commit 750c0bfead75, isa avx512 |
| sdim_tg_phase | commit c88910c93d6c, isa avx512 |
| lagsim | lagsim 0.1.0, numpy 2.5.5, isa NumPy's own dispatch |

## Wins, ties and losses

| sdim | against | threads | wins | ties | losses |
|---|---|---:|---:|---:|---:|
| sdim_int | clifft | 1 | 63 | 2 | 49 |
| sdim_int | clifft | 4 | 61 | 3 | 50 |
| sdim_int | lagsim | 1 | 17 | 0 | 8 |
| sdim_int | tsim | 1 | 90 | 0 | 16 |
| sdim_int | tsim | 4 | 90 | 0 | 16 |
| sdim_int | xtim | 1 | 70 | 0 | 44 |
| sdim_int | xtim | 4 | 70 | 0 | 44 |
| sdim_int_avx2 | clifft_avx2 | 1 | 62 | 2 | 50 |
| sdim_int_avx2 | xtim | 1 | 67 | 2 | 45 |
| sdim_int_phase | lagsim | 1 | 22 | 0 | 3 |
| sdim_tg | clifft | 1 | 74 | 7 | 33 |
| sdim_tg | clifft | 4 | 75 | 5 | 34 |
| sdim_tg | lagsim | 1 | 17 | 0 | 8 |
| sdim_tg | tsim | 1 | 90 | 0 | 16 |
| sdim_tg | tsim | 4 | 90 | 0 | 16 |
| sdim_tg | xtim | 1 | 90 | 0 | 24 |
| sdim_tg | xtim | 4 | 90 | 0 | 24 |
| sdim_tg_avx2 | clifft_avx2 | 1 | 74 | 7 | 33 |
| sdim_tg_avx2 | xtim | 1 | 90 | 0 | 24 |
| sdim_tg_phase | lagsim | 1 | 22 | 0 | 3 |

## Losses, largest first

Each line is one cell and the tool with the largest gap to that sdim variant.

| times | sdim | against | circuit | step | threads | sdim | other |
|---:|---|---|---|---|---:|---:|---:|
| 97.57 | sdim_int | lagsim | surface_d3_q3 | first shot | 1 | 183 ms | 1.88 ms |
| 97.25 | sdim_tg | lagsim | surface_d3_q3 | first shot | 1 | 183 ms | 1.88 ms |
| 23.46 | sdim_tg | lagsim | surface_d5_q3 | first shot | 1 | 181 ms | 7.71 ms |
| 23.40 | sdim_int | lagsim | surface_d5_q3 | first shot | 1 | 180 ms | 7.71 ms |
| 20.02 | sdim_tg | lagsim | random_n50_q5 | first shot | 1 | 172 ms | 8.58 ms |
| 19.90 | sdim_int | lagsim | random_n50_q5 | first shot | 1 | 171 ms | 8.58 ms |
| 14.20 | sdim_int_avx2 | clifft_avx2 | ch_cultivation | parse | 1 | 495 us | 34.9 us |
| 13.99 | sdim_tg_avx2 | clifft_avx2 | ch_cultivation | parse | 1 | 488 us | 34.9 us |
| 13.95 | sdim_tg | clifft | ch_cultivation | parse | 1 | 489 us | 35.1 us |
| 13.57 | sdim_int | clifft | ch_cultivation | parse | 1 | 476 us | 35.1 us |
| 13.19 | sdim_tg | tsim | cultivation_d5 | parse | 4 | 13.5 ms | 1.02 ms |
| 12.95 | sdim_tg | clifft | ch_cultivation | parse | 4 | 494 us | 38.1 us |
| 12.63 | sdim_int | clifft | ch_cultivation | parse | 4 | 481 us | 38.1 us |
| 11.65 | sdim_int | clifft | cultivation_d3 | parse | 4 | 2.88 ms | 247 us |
| 10.45 | sdim_int | clifft | memory_d3_t3 | parse | 4 | 1.29 ms | 124 us |
| 10.42 | sdim_int_avx2 | clifft_avx2 | memory_d3_t3 | parse | 1 | 1.24 ms | 119 us |
| 10.41 | sdim_tg_avx2 | clifft_avx2 | memory_d3_t3 | parse | 1 | 1.24 ms | 119 us |
| 10.27 | sdim_int | clifft | memory_d3_t3 | parse | 1 | 1.24 ms | 121 us |
| 10.15 | sdim_tg_avx2 | clifft_avx2 | mirror_n12_t8 | parse | 1 | 1.46 ms | 144 us |
| 10.11 | sdim_tg | clifft | memory_d3_t3 | parse | 1 | 1.22 ms | 121 us |
| 10.07 | sdim_int | clifft | mirror_n12_t8 | parse | 1 | 1.49 ms | 148 us |
| 10.05 | sdim_int | tsim | surface_d11_no_t | parse | 1 | 29.9 ms | 2.97 ms |
| 10.03 | sdim_tg | tsim | surface_d11_no_t | parse | 1 | 29.8 ms | 2.97 ms |
| 10.03 | sdim_int_avx2 | clifft_avx2 | mirror_n12_t8 | parse | 1 | 1.44 ms | 144 us |
| 9.94 | sdim_tg | tsim | surface_d11_no_t | parse | 4 | 28.9 ms | 2.91 ms |
| 9.92 | sdim_tg | clifft | mirror_n12_t8 | parse | 4 | 1.53 ms | 154 us |
| 9.87 | sdim_int | tsim | surface_d11_no_t | parse | 4 | 28.7 ms | 2.91 ms |
| 9.77 | sdim_tg | clifft | memory_d3_t3 | parse | 4 | 1.21 ms | 124 us |
| 9.70 | sdim_tg | tsim | color5_cultivation | parse | 4 | 8.98 ms | 926 us |
| 9.70 | sdim_int | tsim | color5_cultivation | parse | 4 | 8.98 ms | 926 us |
| 9.69 | sdim_tg | clifft | mirror_n20_t12 | parse | 1 | 2.91 ms | 300 us |
| 9.67 | sdim_tg | clifft | random_n12_t8 | parse | 1 | 1.54 ms | 159 us |
| 9.62 | sdim_tg | clifft | mirror_n12_t8 | parse | 1 | 1.42 ms | 148 us |
| 9.57 | sdim_int | clifft | cultivation_d3_p0.0005 | parse | 1 | 2.09 ms | 219 us |
| 9.52 | sdim_tg_avx2 | clifft_avx2 | mirror_n20_t12 | parse | 1 | 2.94 ms | 308 us |
| 9.49 | sdim_int | clifft | random_n12_t8 | parse | 1 | 1.51 ms | 159 us |
| 9.47 | sdim_tg | clifft | cultivation_d3_p0.0005 | parse | 1 | 2.07 ms | 219 us |
| 9.44 | sdim_int | clifft | mirror_n20_t12 | parse | 1 | 2.83 ms | 300 us |
| 9.36 | sdim_int | clifft | mirror_n12_t8 | parse | 4 | 1.45 ms | 154 us |
| 9.30 | sdim_int | tsim | color5_cultivation | parse | 1 | 8.88 ms | 955 us |
| 9.25 | sdim_tg | tsim | color5_cultivation | parse | 1 | 8.83 ms | 955 us |
| 9.24 | sdim_int | clifft | random_n12_t8 | parse | 4 | 1.56 ms | 168 us |
| 9.12 | sdim_int_avx2 | clifft_avx2 | mirror_n20_t12 | parse | 1 | 2.81 ms | 308 us |
| 9.07 | sdim_int_avx2 | clifft_avx2 | cultivation_d3 | parse | 1 | 2.12 ms | 234 us |
| 9.05 | sdim_int_avx2 | clifft_avx2 | cultivation_d3_p0.0005 | parse | 1 | 2.17 ms | 239 us |
| 9.05 | sdim_int | tsim | cultivation_d5_p0.0005 | parse | 4 | 9.3 ms | 1.03 ms |
| 9.02 | sdim_int | tsim | cultivation_d5 | parse | 4 | 9.25 ms | 1.02 ms |
| 8.98 | sdim_tg_avx2 | clifft_avx2 | cultivation_d3 | parse | 1 | 2.1 ms | 234 us |
| 8.95 | sdim_tg | clifft | random_n12_t8 | parse | 4 | 1.51 ms | 168 us |
| 8.92 | sdim_tg | clifft | mirror_n20_t12 | parse | 4 | 3.05 ms | 342 us |
| 8.89 | sdim_tg | tsim | cultivation_d5_p0.0005 | parse | 4 | 9.13 ms | 1.03 ms |
| 8.88 | sdim_int | xtim | cultivation_d5 | parse | 1 | 9.31 ms | 1.05 ms |
| 8.86 | sdim_tg | xtim | cultivation_d5 | parse | 1 | 9.29 ms | 1.05 ms |
| 8.84 | sdim_int_avx2 | xtim | cultivation_d5 | parse | 1 | 9.27 ms | 1.05 ms |
| 8.84 | sdim_int_avx2 | xtim | color5_cultivation | parse | 1 | 8.86 ms | 1 ms |
| 8.83 | sdim_tg | clifft | cultivation_d3 | parse | 4 | 2.19 ms | 247 us |
| 8.78 | sdim_tg_avx2 | clifft_avx2 | cultivation_d3_p0.0005 | parse | 1 | 2.1 ms | 239 us |
| 8.77 | sdim_tg_avx2 | xtim | cultivation_d5 | parse | 1 | 9.2 ms | 1.05 ms |
| 8.77 | sdim_tg | xtim | cultivation_d5_p0.0005 | parse | 1 | 9.29 ms | 1.06 ms |
| 8.72 | sdim_int | xtim | cultivation_d5_p0.0005 | parse | 1 | 9.24 ms | 1.06 ms |
| 8.71 | sdim_tg_avx2 | xtim | cultivation_d5_p0.0005 | parse | 1 | 9.22 ms | 1.06 ms |
| 8.70 | sdim_int_avx2 | xtim | cultivation_d5_p0.0005 | parse | 1 | 9.21 ms | 1.06 ms |
| 8.68 | sdim_int_avx2 | clifft_avx2 | cultivation_d3_no_t | parse | 1 | 2.15 ms | 248 us |
| 8.67 | sdim_int_avx2 | clifft_avx2 | random_n12_t8 | parse | 1 | 1.51 ms | 175 us |
| 8.66 | sdim_tg_avx2 | xtim | surface_d11_no_t | parse | 1 | 30 ms | 3.46 ms |
| 8.66 | sdim_int | clifft | cultivation_d3_no_t | parse | 4 | 2.04 ms | 236 us |
| 8.65 | sdim_tg_avx2 | xtim | color5_cultivation | parse | 1 | 8.67 ms | 1 ms |
| 8.61 | sdim_tg_avx2 | clifft_avx2 | random_n12_t8 | parse | 1 | 1.5 ms | 175 us |
| 8.57 | sdim_int | clifft | mirror_n20_t12 | parse | 4 | 2.93 ms | 342 us |
| 8.56 | sdim_tg | clifft | cultivation_d3_no_t | parse | 4 | 2.02 ms | 236 us |
| 8.54 | sdim_int_avx2 | xtim | surface_d11_no_t | parse | 1 | 29.6 ms | 3.46 ms |
| 8.52 | sdim_tg | clifft | cultivation_d3 | parse | 1 | 2.13 ms | 250 us |
| 8.51 | sdim_int | clifft | cultivation_d3 | parse | 1 | 2.12 ms | 250 us |
| 8.47 | sdim_tg_avx2 | clifft_avx2 | cultivation_d3_no_t | parse | 1 | 2.1 ms | 248 us |
| 8.16 | sdim_int | xtim | distillation_15_1_3 | parse | 4 | 1.44 ms | 177 us |
| 8.15 | sdim_int_avx2 | xtim | distillation_15_1_3 | parse | 1 | 1.36 ms | 167 us |
| 8.14 | sdim_tg | xtim | distillation_15_1_3 | parse | 1 | 1.36 ms | 167 us |
| 8.12 | sdim_int | xtim | distillation_15_1_3 | parse | 1 | 1.36 ms | 167 us |
| 8.05 | sdim_tg | clifft | memory_d5_t5 | parse | 1 | 3.54 ms | 440 us |
| 8.03 | sdim_int_avx2 | clifft_avx2 | memory_d5_t5 | parse | 1 | 3.57 ms | 445 us |
| 7.86 | sdim_int | clifft | memory_d5_t5 | parse | 1 | 3.45 ms | 440 us |
| 7.84 | sdim_int | clifft | cultivation_d3_no_t | parse | 1 | 2.11 ms | 268 us |
| 7.84 | sdim_tg | xtim | distillation_15_1_3 | parse | 4 | 1.39 ms | 177 us |
| 7.82 | sdim_tg_avx2 | clifft_avx2 | memory_d5_t5 | parse | 1 | 3.48 ms | 445 us |
| 7.80 | sdim_tg | tsim | surface_d5_no_t | parse | 4 | 3.41 ms | 437 us |
| 7.79 | sdim_tg | clifft | cultivation_d3_no_t | parse | 1 | 2.09 ms | 268 us |
| 7.76 | sdim_int | xtim | surface_d5_no_t | parse | 1 | 3.46 ms | 446 us |
| 7.73 | sdim_tg | xtim | surface_d5_no_t | parse | 1 | 3.44 ms | 446 us |
| 7.72 | sdim_int | tsim | surface_d5_no_t | parse | 4 | 3.37 ms | 437 us |
| 7.71 | sdim_tg_avx2 | xtim | surface_d5_no_t | parse | 1 | 3.44 ms | 446 us |
| 7.69 | sdim_int_avx2 | xtim | surface_d5_no_t | parse | 1 | 3.43 ms | 446 us |
| 7.68 | sdim_tg_avx2 | xtim | distillation_15_1_3 | parse | 1 | 1.29 ms | 167 us |
| 7.57 | sdim_tg_avx2 | clifft_avx2 | random_n20_t12 | parse | 1 | 3.06 ms | 405 us |
| 7.46 | sdim_int_avx2 | clifft_avx2 | random_n20_t12 | parse | 1 | 3.02 ms | 405 us |
| 7.37 | sdim_int | clifft | random_n20_t12 | parse | 1 | 3.09 ms | 420 us |
| 7.34 | sdim_int | tsim | memory_d5_t5 | parse | 4 | 3.41 ms | 464 us |
| 7.31 | sdim_tg | tsim | memory_d5_t5 | parse | 4 | 3.39 ms | 464 us |
| 7.10 | sdim_tg | clifft | random_n20_t12 | parse | 1 | 2.98 ms | 420 us |
| 6.82 | sdim_tg | clifft | cultivation_d3_p0.0005 | parse | 4 | 2.17 ms | 318 us |
| 6.78 | sdim_int | clifft | cultivation_d3_p0.0005 | parse | 4 | 2.16 ms | 318 us |
| 6.75 | sdim_int | clifft | random_n20_t12 | parse | 4 | 3.01 ms | 446 us |
| 6.66 | sdim_tg | clifft | random_n20_t12 | parse | 4 | 2.97 ms | 446 us |
| 6.26 | sdim_int_phase | lagsim | surface_d3_q3 | first shot | 1 | 11.8 ms | 1.88 ms |
| 6.25 | sdim_tg_phase | lagsim | surface_d3_q3 | first shot | 1 | 11.7 ms | 1.88 ms |
| 4.79 | sdim_int_avx2 | clifft_avx2 | ch_cultivation | compile | 1 | 9.05 ms | 1.89 ms |
| 4.70 | sdim_int | clifft | ch_cultivation | compile | 1 | 8.91 ms | 1.89 ms |
| 4.64 | sdim_int_avx2 | clifft_avx2 | ch_cultivation | first shot | 1 | 9.2 ms | 1.98 ms |
| 4.58 | sdim_int | clifft | ch_cultivation | first shot | 1 | 9.04 ms | 1.97 ms |
| 4.49 | sdim_int | clifft | ch_cultivation | compile | 4 | 9.07 ms | 2.02 ms |
| 4.38 | sdim_int | clifft | ch_cultivation | first shot | 4 | 9.21 ms | 2.1 ms |
| 3.64 | sdim_int_avx2 | clifft_avx2 | ch_cultivation | memory | 1 | 165 MiB | 45 MiB |
| 3.64 | sdim_int | clifft | ch_cultivation | memory | 1 | 165 MiB | 45 MiB |
| 3.57 | sdim_tg_avx2 | clifft_avx2 | ch_cultivation | memory | 1 | 162 MiB | 45 MiB |
| 3.57 | sdim_tg | clifft | ch_cultivation | memory | 1 | 162 MiB | 45 MiB |
| 3.49 | sdim_int | clifft | distillation_15_1_3 | memory | 1 | 167 MiB | 48 MiB |
| 3.48 | sdim_int_avx2 | clifft_avx2 | distillation_15_1_3 | memory | 1 | 167 MiB | 48 MiB |
| 3.47 | sdim_int | clifft | ch_cultivation | memory | 4 | 165 MiB | 48 MiB |
| 3.43 | sdim_tg | clifft | distillation_15_1_3 | memory | 1 | 164 MiB | 48 MiB |
| 3.42 | sdim_tg_avx2 | clifft_avx2 | distillation_15_1_3 | memory | 1 | 164 MiB | 48 MiB |
| 3.41 | sdim_tg | clifft | ch_cultivation | memory | 4 | 162 MiB | 48 MiB |
| 3.39 | sdim_int | clifft | distillation_15_1_3 | memory | 4 | 177 MiB | 52 MiB |
| 3.16 | sdim_tg | clifft | distillation_15_1_3 | memory | 4 | 165 MiB | 52 MiB |
| 2.90 | sdim_tg | clifft | mirror_n12_t8 | memory | 4 | 186 MiB | 64 MiB |
| 2.90 | sdim_int | clifft | mirror_n12_t8 | memory | 1 | 180 MiB | 62 MiB |
| 2.87 | sdim_tg | clifft | mirror_n12_t8 | memory | 1 | 178 MiB | 62 MiB |
| 2.87 | sdim_int | clifft | mirror_n12_t8 | memory | 4 | 184 MiB | 64 MiB |
| 2.85 | sdim_int_avx2 | clifft_avx2 | mirror_n12_t8 | memory | 1 | 179 MiB | 63 MiB |
| 2.84 | sdim_tg_avx2 | clifft_avx2 | mirror_n12_t8 | memory | 1 | 179 MiB | 63 MiB |
| 2.78 | sdim_int | clifft | distillation_15_1_3 | compile | 1 | 10.9 ms | 3.91 ms |
| 2.76 | sdim_int | clifft | distillation_15_1_3 | compile | 4 | 11.7 ms | 4.23 ms |
| 2.75 | sdim_int | clifft | cultivation_d3 | memory | 1 | 190 MiB | 69 MiB |
| 2.74 | sdim_int | clifft | cultivation_d3 | memory | 4 | 203 MiB | 74 MiB |
| 2.73 | sdim_int | clifft | cultivation_d3_no_t | memory | 1 | 183 MiB | 67 MiB |
| 2.73 | sdim_int_avx2 | clifft_avx2 | cultivation_d3_no_t | memory | 1 | 183 MiB | 67 MiB |
| 2.72 | sdim_int | clifft | distillation_15_1_3 | first shot | 1 | 11 ms | 4.05 ms |
| 2.71 | sdim_tg | clifft | cultivation_d3_no_t | memory | 1 | 182 MiB | 67 MiB |
| 2.71 | sdim_tg_avx2 | clifft_avx2 | cultivation_d3_no_t | memory | 1 | 182 MiB | 67 MiB |
| 2.71 | sdim_tg | clifft | cultivation_d3_no_t | memory | 4 | 184 MiB | 68 MiB |
| 2.70 | sdim_int | clifft | distillation_15_1_3 | first shot | 4 | 11.9 ms | 4.39 ms |
| 2.68 | sdim_int_avx2 | clifft_avx2 | mirror_n20_t12 | memory | 1 | 196 MiB | 73 MiB |
| 2.68 | sdim_int_avx2 | clifft_avx2 | distillation_15_1_3 | compile | 1 | 10.6 ms | 3.94 ms |
| 2.68 | sdim_int | clifft | cultivation_d3_no_t | memory | 4 | 182 MiB | 68 MiB |
| 2.67 | sdim_int | clifft | mirror_n20_t12 | memory | 1 | 195 MiB | 73 MiB |
| 2.64 | sdim_tg | clifft | cultivation_d3 | memory | 1 | 182 MiB | 69 MiB |
| 2.63 | sdim_tg_avx2 | clifft_avx2 | cultivation_d3 | memory | 1 | 182 MiB | 69 MiB |
| 2.62 | sdim_int | clifft | mirror_n20_t12 | memory | 4 | 207 MiB | 79 MiB |
| 2.61 | sdim_int_avx2 | clifft_avx2 | distillation_15_1_3 | first shot | 1 | 10.7 ms | 4.11 ms |
| 2.53 | sdim_tg | clifft | mirror_n20_t12 | memory | 1 | 185 MiB | 73 MiB |
| 2.53 | sdim_int | clifft | cultivation_d3_p0.0005 | memory | 1 | 189 MiB | 75 MiB |
| 2.52 | sdim_tg_avx2 | clifft_avx2 | mirror_n20_t12 | memory | 1 | 184 MiB | 73 MiB |
| 2.51 | sdim_int | clifft | cultivation_d3_p0.0005 | memory | 4 | 199 MiB | 79 MiB |
| 2.51 | sdim_tg | clifft | cultivation_d3 | memory | 4 | 186 MiB | 74 MiB |
| 2.44 | sdim_tg_avx2 | clifft_avx2 | cultivation_d3_p0.0005 | memory | 1 | 182 MiB | 75 MiB |
| 2.44 | sdim_tg | clifft | cultivation_d3_p0.0005 | memory | 1 | 182 MiB | 75 MiB |
| 2.40 | sdim_tg | clifft | mirror_n20_t12 | memory | 4 | 190 MiB | 79 MiB |
| 2.40 | sdim_int | clifft | memory_d3_t3 | memory | 4 | 197 MiB | 82 MiB |
| 2.38 | sdim_int | lagsim | surface_d11_q3 | first shot | 1 | 194 ms | 81.6 ms |
| 2.38 | sdim_int | clifft | memory_d3_t3 | memory | 1 | 190 MiB | 80 MiB |
| 2.36 | sdim_int_avx2 | clifft_avx2 | cultivation_d3 | memory | 1 | 163 MiB | 69 MiB |
| 2.35 | sdim_tg | lagsim | surface_d11_q3 | first shot | 1 | 192 ms | 81.6 ms |
| 2.35 | sdim_int_avx2 | clifft_avx2 | memory_d3_t3 | memory | 1 | 188 MiB | 80 MiB |
| 2.33 | sdim_tg | clifft | memory_d3_t3 | memory | 1 | 187 MiB | 80 MiB |
| 2.33 | sdim_tg | clifft | cultivation_d3_p0.0005 | memory | 4 | 185 MiB | 79 MiB |
| 2.31 | sdim_tg_avx2 | clifft_avx2 | memory_d3_t3 | memory | 1 | 185 MiB | 80 MiB |
| 2.27 | sdim_tg | clifft | memory_d3_t3 | memory | 4 | 187 MiB | 82 MiB |
| 2.23 | sdim_tg | lagsim | surface_d11_q65537 | first shot | 1 | 180 ms | 80.8 ms |
| 2.19 | sdim_int_avx2 | clifft_avx2 | cultivation_d3_p0.0005 | memory | 1 | 163 MiB | 75 MiB |
| 2.17 | sdim_int_avx2 | clifft_avx2 | memory_d3_t3 | compile | 1 | 10.9 ms | 5.03 ms |
| 2.13 | sdim_int | lagsim | surface_d11_q65537 | first shot | 1 | 172 ms | 80.8 ms |
| 2.12 | sdim_int | clifft | memory_d3_t3 | compile | 1 | 10.9 ms | 5.13 ms |
| 2.11 | sdim_tg | clifft | color5_cultivation | memory | 4 | 324 MiB | 153 MiB |
| 2.10 | sdim_int | clifft | memory_d3_t3 | compile | 4 | 11.1 ms | 5.29 ms |
| 2.09 | sdim_tg | clifft | cultivation_d5 | memory | 4 | 325 MiB | 156 MiB |
| 2.07 | sdim_int_avx2 | clifft_avx2 | memory_d3_t3 | first shot | 1 | 11.1 ms | 5.34 ms |
| 2.03 | sdim_int | clifft | memory_d3_t3 | first shot | 1 | 11.1 ms | 5.43 ms |
| 2.01 | sdim_int | clifft | memory_d3_t3 | first shot | 4 | 11.3 ms | 5.62 ms |
| 1.98 | sdim_int | clifft | color5_cultivation | memory | 4 | 304 MiB | 153 MiB |
| 1.98 | sdim_int | clifft | cultivation_d5_p0.0005 | memory | 4 | 306 MiB | 155 MiB |
| 1.95 | sdim_int | clifft | cultivation_d5 | memory | 4 | 304 MiB | 156 MiB |
| 1.93 | sdim_int_avx2 | xtim | cultivation_d3_p0.0005 | compile | 1 | 13.5 ms | 7.01 ms |
| 1.93 | sdim_int | clifft | color5_cultivation | memory | 1 | 294 MiB | 152 MiB |
| 1.93 | sdim_int_avx2 | clifft_avx2 | color5_cultivation | memory | 1 | 294 MiB | 153 MiB |
| 1.92 | sdim_int | clifft | cultivation_d5_p0.0005 | memory | 1 | 295 MiB | 154 MiB |
| 1.90 | sdim_int | clifft | cultivation_d5 | memory | 1 | 293 MiB | 154 MiB |
| 1.90 | sdim_int_avx2 | clifft_avx2 | cultivation_d5 | memory | 1 | 293 MiB | 154 MiB |
| 1.90 | sdim_int | xtim | cultivation_d3_p0.0005 | compile | 4 | 13.3 ms | 7.03 ms |
| 1.90 | sdim_int_phase | lagsim | surface_d5_q3 | first shot | 1 | 14.6 ms | 7.71 ms |
| 1.89 | sdim_tg_phase | lagsim | surface_d5_q3 | first shot | 1 | 14.6 ms | 7.71 ms |
| 1.88 | sdim_int | xtim | cultivation_d3_p0.0005 | compile | 1 | 13.2 ms | 7.01 ms |
| 1.88 | sdim_int | xtim | cultivation_d3 | compile | 1 | 13.4 ms | 7.14 ms |
| 1.88 | sdim_int_avx2 | xtim | cultivation_d3_p0.0005 | first shot | 1 | 13.7 ms | 7.31 ms |
| 1.87 | sdim_int | clifft | memory_d5_t5 | memory | 4 | 298 MiB | 159 MiB |
| 1.87 | sdim_tg | clifft | color5_cultivation | memory | 1 | 285 MiB | 152 MiB |
| 1.87 | sdim_int | clifft | cultivation_d3_no_t | compile | 1 | 6.31 ms | 3.38 ms |
| 1.87 | sdim_tg_avx2 | clifft_avx2 | color5_cultivation | memory | 1 | 285 MiB | 153 MiB |
| 1.86 | sdim_tg_avx2 | clifft_avx2 | surface_d11_no_t | per shot, post-selected | 1 | 963 ns | 517 ns |
| 1.86 | sdim_tg | clifft | cultivation_d5 | memory | 1 | 286 MiB | 154 MiB |
| 1.86 | sdim_tg | clifft | cultivation_d5_p0.0005 | memory | 4 | 288 MiB | 155 MiB |
| 1.86 | sdim_tg_avx2 | clifft_avx2 | cultivation_d5 | memory | 1 | 286 MiB | 154 MiB |
| 1.85 | sdim_tg | clifft | cultivation_d5_p0.0005 | memory | 1 | 284 MiB | 154 MiB |
| 1.85 | sdim_tg_avx2 | clifft_avx2 | cultivation_d5_p0.0005 | memory | 1 | 285 MiB | 154 MiB |
| 1.85 | sdim_int_avx2 | clifft_avx2 | cultivation_d3_no_t | compile | 1 | 6.32 ms | 3.42 ms |
| 1.84 | sdim_int_avx2 | xtim | cultivation_d3 | compile | 1 | 13.1 ms | 7.14 ms |
| 1.84 | sdim_int | clifft | cultivation_d3_no_t | compile | 4 | 6.25 ms | 3.4 ms |
| 1.83 | sdim_int | xtim | cultivation_d3 | first shot | 1 | 13.6 ms | 7.41 ms |
| 1.83 | sdim_int | xtim | cultivation_d3_p0.0005 | first shot | 1 | 13.4 ms | 7.31 ms |
| 1.82 | sdim_int | xtim | cultivation_d3 | compile | 4 | 16.4 ms | 8.99 ms |
| 1.80 | sdim_int_avx2 | xtim | cultivation_d3 | first shot | 1 | 13.3 ms | 7.41 ms |
| 1.80 | sdim_tg | clifft | surface_d5_no_t | memory | 4 | 283 MiB | 158 MiB |
| 1.79 | sdim_int | clifft | memory_d5_t5 | memory | 1 | 285 MiB | 159 MiB |
| 1.79 | sdim_tg | clifft | surface_d5_no_t | memory | 1 | 281 MiB | 157 MiB |
| 1.79 | sdim_int | clifft | surface_d5_no_t | memory | 4 | 281 MiB | 158 MiB |
| 1.78 | sdim_tg | clifft | memory_d5_t5 | memory | 4 | 283 MiB | 159 MiB |
| 1.78 | sdim_int_avx2 | clifft_avx2 | surface_d5_no_t | memory | 1 | 280 MiB | 157 MiB |
| 1.77 | sdim_tg_avx2 | clifft_avx2 | surface_d5_no_t | memory | 1 | 279 MiB | 157 MiB |
| 1.77 | sdim_int | clifft | surface_d5_no_t | memory | 1 | 279 MiB | 157 MiB |
| 1.77 | sdim_tg | clifft | memory_d5_t5 | memory | 1 | 281 MiB | 159 MiB |
| 1.76 | sdim_tg_avx2 | clifft_avx2 | memory_d5_t5 | memory | 1 | 279 MiB | 159 MiB |
| 1.72 | sdim_tg | clifft | surface_d11_no_t | per shot, post-selected | 1 | 895 ns | 520 ns |
| 1.72 | sdim_int | xtim | mirror_n12_t8 | compile | 1 | 11 ms | 6.41 ms |
| 1.70 | sdim_int_avx2 | xtim | mirror_n12_t8 | compile | 1 | 10.9 ms | 6.41 ms |
| 1.70 | sdim_int | xtim | mirror_n12_t8 | compile | 4 | 11.2 ms | 6.6 ms |
| 1.69 | sdim_int | clifft | cultivation_d3 | first shot | 4 | 16.6 ms | 9.78 ms |
| 1.68 | sdim_int | xtim | mirror_n12_t8 | first shot | 1 | 11.2 ms | 6.63 ms |
| 1.67 | sdim_int_avx2 | xtim | mirror_n12_t8 | first shot | 1 | 11.1 ms | 6.63 ms |
| 1.63 | sdim_int_avx2 | xtim | memory_d5_t5 | compile | 1 | 16.8 ms | 10.3 ms |
| 1.62 | sdim_int | clifft | surface_d5_no_t | compile | 1 | 9.9 ms | 6.12 ms |
| 1.61 | sdim_int_avx2 | xtim | memory_d5_t5 | first shot | 1 | 17 ms | 10.6 ms |
| 1.60 | sdim_int_avx2 | clifft_avx2 | surface_d11_no_t | per shot, post-selected | 1 | 830 ns | 517 ns |
| 1.58 | sdim_int_avx2 | clifft_avx2 | surface_d5_no_t | compile | 1 | 9.75 ms | 6.18 ms |
| 1.58 | sdim_int | xtim | memory_d5_t5 | compile | 1 | 16.2 ms | 10.3 ms |
| 1.56 | sdim_tg | lagsim | surface_d3_q3 | memory | 1 | 225 MiB | 144 MiB |
| 1.56 | sdim_int | lagsim | surface_d3_q3 | memory | 1 | 224 MiB | 144 MiB |
| 1.55 | sdim_int | xtim | memory_d5_t5 | first shot | 1 | 16.5 ms | 10.6 ms |
| 1.53 | sdim_int | clifft | surface_d5_no_t | compile | 4 | 9.44 ms | 6.17 ms |
| 1.53 | sdim_int | xtim | memory_d5_t5 | compile | 4 | 15.9 ms | 10.4 ms |
| 1.49 | sdim_int_phase | lagsim | random_n50_q5 | first shot | 1 | 12.8 ms | 8.58 ms |
| 1.47 | sdim_tg_phase | lagsim | random_n50_q5 | first shot | 1 | 12.6 ms | 8.58 ms |
| 1.46 | sdim_int | clifft | cultivation_d3_no_t | first shot | 1 | 6.47 ms | 4.42 ms |
| 1.45 | sdim_int_avx2 | clifft_avx2 | cultivation_d3_no_t | first shot | 1 | 6.48 ms | 4.46 ms |
| 1.42 | sdim_int | clifft | cultivation_d3_no_t | first shot | 4 | 6.4 ms | 4.51 ms |
| 1.41 | sdim_int | tsim | surface_d11_no_t | per shot, post-selected | 4 | 191 ns | 136 ns |
| 1.40 | sdim_int | xtim | cultivation_d3_p0.0005 | first shot | 4 | 13.5 ms | 9.65 ms |
| 1.37 | sdim_tg | tsim | surface_d11_no_t | per shot, post-selected | 4 | 186 ns | 136 ns |
| 1.36 | sdim_int | xtim | surface_d11_no_t | compile | 1 | 79.6 ms | 58.5 ms |
| 1.36 | sdim_int_avx2 | xtim | surface_d11_no_t | compile | 1 | 79.5 ms | 58.5 ms |
| 1.35 | sdim_int | xtim | surface_d5_no_t | first shot | 1 | 10.1 ms | 7.46 ms |
| 1.35 | sdim_int | xtim | surface_d11_no_t | first shot | 1 | 80.5 ms | 59.6 ms |
| 1.35 | sdim_int_avx2 | xtim | surface_d11_no_t | first shot | 1 | 80.2 ms | 59.6 ms |
| 1.33 | sdim_tg_avx2 | clifft_avx2 | surface_d5_no_t | per shot, 1000 | 1 | 118 ns | 88.5 ns |
| 1.33 | sdim_int | clifft | cultivation_d5 | per shot, 1000 | 4 | 713 ns | 535 ns |
| 1.33 | sdim_int_avx2 | xtim | surface_d5_no_t | first shot | 1 | 9.91 ms | 7.46 ms |
| 1.32 | sdim_tg | clifft | cultivation_d5 | per shot, 1000 | 4 | 706 ns | 535 ns |
| 1.31 | sdim_int | clifft | surface_d5_no_t | per shot, 1000 | 1 | 116 ns | 88.6 ns |
| 1.29 | sdim_int | clifft | surface_d5_no_t | per shot, 1000 | 4 | 113 ns | 87.6 ns |
| 1.29 | sdim_int | clifft | mirror_n12_t8 | first shot | 4 | 11.4 ms | 8.81 ms |
| 1.28 | sdim_int | clifft | surface_d11_no_t | per shot, post-selected | 1 | 666 ns | 520 ns |
| 1.27 | sdim_tg | clifft | surface_d5_no_t | per shot, 1000 | 1 | 113 ns | 88.6 ns |
| 1.27 | sdim_int | xtim | surface_d11_no_t | compile | 4 | 75.9 ms | 59.9 ms |
| 1.26 | sdim_tg | clifft | surface_d5_no_t | per shot, 1000 | 4 | 110 ns | 87.6 ns |
| 1.25 | sdim_tg_avx2 | clifft_avx2 | cultivation_d3_no_t | per shot, 1000 | 1 | 64.3 ns | 51.5 ns |
| 1.24 | sdim_tg | lagsim | surface_d11_q3 | memory | 1 | 451 MiB | 363 MiB |
| 1.24 | sdim_int | lagsim | surface_d11_q3 | memory | 1 | 451 MiB | 363 MiB |
| 1.23 | sdim_int | xtim | memory_d5_t5 | first shot | 4 | 16.1 ms | 13.1 ms |
| 1.21 | sdim_int | xtim | surface_d11_no_t | first shot | 4 | 76.7 ms | 63.5 ms |
| 1.15 | sdim_int_avx2 | xtim | cultivation_d5_p0.0005 | per shot, large batch | 1 | 356 ns | 309 ns |
| 1.14 | sdim_int | clifft | cultivation_d3_no_t | per shot, 1000 | 1 | 58.3 ns | 51.1 ns |
| 1.13 | sdim_int_avx2 | clifft_avx2 | memory_d5_t5 | per shot, 1000 | 1 | 139 ns | 122 ns |
| 1.12 | sdim_int | xtim | surface_d5_no_t | first shot | 4 | 9.63 ms | 8.59 ms |
| 1.12 | sdim_int_avx2 | clifft_avx2 | cultivation_d5_p0.0005 | memory | 1 | 172 MiB | 154 MiB |
| 1.12 | sdim_int_avx2 | clifft_avx2 | cultivation_d3 | per shot, 1000 | 1 | 91.9 ns | 82.2 ns |
| 1.11 | sdim_int | clifft | cultivation_d3_no_t | per shot, 1000 | 4 | 57.1 ns | 51.7 ns |
| 1.10 | sdim_tg | clifft | cultivation_d3_no_t | per shot, 1000 | 1 | 56.2 ns | 51.1 ns |
| 1.10 | sdim_tg | clifft | cultivation_d3_no_t | per shot, 1000 | 4 | 56.6 ns | 51.7 ns |
| 1.09 | sdim_int_avx2 | clifft_avx2 | cultivation_d5 | per shot, post-selected | 1 | 140 ns | 129 ns |
| 1.07 | sdim_tg | clifft | surface_d11_no_t | memory | 4 | 1440 MiB | 1346 MiB |
| 1.07 | sdim_int | clifft | surface_d11_no_t | memory | 4 | 1440 MiB | 1346 MiB |
| 1.07 | sdim_int_avx2 | clifft_avx2 | surface_d11_no_t | memory | 1 | 1437 MiB | 1346 MiB |
| 1.07 | sdim_int | clifft | surface_d11_no_t | memory | 1 | 1437 MiB | 1346 MiB |
| 1.07 | sdim_tg | clifft | surface_d11_no_t | memory | 1 | 1437 MiB | 1346 MiB |
| 1.07 | sdim_tg_avx2 | clifft_avx2 | surface_d11_no_t | memory | 1 | 1436 MiB | 1346 MiB |
| 1.06 | sdim_int_avx2 | clifft_avx2 | memory_d5_t5 | memory | 1 | 169 MiB | 159 MiB |
| 1.05 | sdim_tg | lagsim | surface_d5_q3 | memory | 1 | 439 MiB | 418 MiB |
| 1.05 | sdim_int | lagsim | surface_d5_q3 | memory | 1 | 439 MiB | 418 MiB |

## What a tool does not take

| circuit | tool | reason |
|---|---|---|
| ch_cultivation | tsim | not supported: ValueError: Gate not found: 'CH' |
| random_n12_t8 | sdim_int | not supported: MagicCircuitError: NONCOMMUTING_T_GATES: T at instruction 101 (qudit 2) and T at instruction 334 (qudit 6) hav |
| random_n12_t8 | sdim_tg | not supported: MagicCircuitError: NONCOMMUTING_T_GATES: T at instruction 101 (qudit 2) and T at instruction 334 (qudit 6) hav |
| random_n12_t8 | xtim | not supported: XtimTwirlRefusal: bare state rejected: non-commuting magic: Z12X13X16Y17Z18Z19X20Z21 and X12Z13Z14Y15Z16Z20X21 |
| random_n20_t12 | sdim_int | not supported: MagicCircuitError: NONCOMMUTING_T_GATES: T at instruction 101 (qudit 15) and T at instruction 429 (qudit 19) h |
| random_n20_t12 | sdim_tg | not supported: MagicCircuitError: NONCOMMUTING_T_GATES: T at instruction 101 (qudit 15) and T at instruction 429 (qudit 19) h |
| random_n20_t12 | xtim | not supported: XtimTwirlRefusal: bare state rejected: non-commuting magic: Z26X27Z32X38X39 and Y21Y24Y25X27Y28Y29Z30X31Z32Z35 |

## Every cell

Median of all samples, with the spread as a percentage in brackets.

### cultivation_d3, 1 thread

| step | sdim_int | sdim_tg | clifft | tsim | xtim | sdim_int_avx2 | sdim_tg_avx2 | clifft_avx2 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| parse | 2.12 ms (21) | 2.13 ms (15) | 250 us (49) | 423 us (39) | 391 us (31) | 2.12 ms (10) | 2.1 ms (6) | 234 us (66) |
| compile | 13.4 ms (8) | 3.04 ms (13) | 8.78 ms (10) | 42.6 ms (5) | 7.14 ms (18) | 13.1 ms (9) | 3.03 ms (7) | 8.68 ms (22) |
| first shot | 13.6 ms (8) | 3.27 ms (13) | 9.46 ms (9) | 265 ms (11) | 7.41 ms (19) | 13.3 ms (9) | 3.28 ms (8) | 9.34 ms (22) |
| per shot, 1 | 4.2 us (3) | 5.53 us (2) | 5.63 us (0) | 449 us (0) | 34.4 us (2) | 3.92 us (7) | 5.45 us (1) | 5.64 us (2) |
| per shot, 1000 | 68.1 ns (32) | 68 ns (22) | 82.6 ns (6) | 648 ns (10) | 101 ns (7) | 91.9 ns (18) | 73.5 ns (20) | 82.2 ns (9) |
| per shot, large batch | 24 ns (6) | 24.4 ns (10) | 59.2 ns (9) | 93.1 ns (6) | 73.5 ns (6) | 36.2 ns (9) | 29.2 ns (15) | 56.8 ns (6) |
| per shot, post-selected | 11.9 ns (8) | 11.4 ns (15) | 60.6 ns (3) | 82.8 ns (8) | 116 ns (8) | 24.9 ns (6) | 15.6 ns (9) | 58.6 ns (6) |
| memory | 190 MiB (1) | 182 MiB (1) | 69 MiB (0) | 356 MiB (0) | 98 MiB (0) | 163 MiB (0) | 182 MiB (1) | 69 MiB (0) |

### cultivation_d3_p0.0005, 1 thread

| step | sdim_int | sdim_tg | clifft | tsim | xtim | sdim_int_avx2 | sdim_tg_avx2 | clifft_avx2 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| parse | 2.09 ms (32) | 2.07 ms (10) | 219 us (73) | 462 us (44) | 340 us (48) | 2.17 ms (9) | 2.1 ms (13) | 239 us (39) |
| compile | 13.2 ms (24) | 3.08 ms (7) | 8.76 ms (7) | 42.5 ms (25) | 7.01 ms (9) | 13.5 ms (10) | 3.07 ms (16) | 8.84 ms (8) |
| first shot | 13.4 ms (24) | 3.31 ms (7) | 9.45 ms (8) | 271 ms (15) | 7.31 ms (8) | 13.7 ms (10) | 3.28 ms (15) | 9.5 ms (9) |
| per shot, 1 | 4.13 us (3) | 5.5 us (0) | 5.66 us (1) | 450 us (0) | 22.5 us (6) | 4.23 us (0) | 5.53 us (4) | 5.76 us (3) |
| per shot, 1000 | 43.9 ns (30) | 44.9 ns (18) | 64.9 ns (41) | 609 ns (10) | 75.5 ns (5) | 65.9 ns (7) | 48.3 ns (20) | 67.9 ns (7) |
| per shot, large batch | 15.7 ns (6) | 16 ns (7) | 49.2 ns (4) | 79.3 ns (7) | 60.9 ns (9) | 20.9 ns (5) | 19.2 ns (2) | 49.5 ns (5) |
| per shot, post-selected | 9.25 ns (14) | 8.73 ns (12) | 58.8 ns (6) | 81.6 ns (6) | 113 ns (4) | 14 ns (4) | 10.8 ns (8) | 58.8 ns (5) |
| memory | 189 MiB (1) | 182 MiB (1) | 75 MiB (0) | 359 MiB (0) | 114 MiB (0) | 163 MiB (0) | 182 MiB (1) | 75 MiB (0) |

### cultivation_d5, 1 thread

| step | sdim_int | sdim_tg | clifft | tsim | xtim | sdim_int_avx2 | sdim_tg_avx2 | clifft_avx2 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| parse | 9.31 ms (7) | 9.29 ms (10) | 1.75 ms (16) | 1.08 ms (17) | 1.05 ms (12) | 9.27 ms (9) | 9.2 ms (10) | 1.64 ms (20) |
| compile | 34.4 ms (8) | 14.9 ms (10) | 71.3 ms (6) | 352 ms (3) | 49.9 ms (3) | 34.5 ms (8) | 14.8 ms (13) | 71.7 ms (13) |
| first shot | 34.9 ms (8) | 15.5 ms (11) | 79.2 ms (5) | 497 ms (4) | 50.4 ms (3) | 35.1 ms (8) | 15.3 ms (13) | 79.8 ms (12) |
| per shot, 1 | 4.95 us (4) | 6.24 us (5) | 9.6 us (1) | 446 us (2) | 138 us (3) | 4.72 us (5) | 6.31 us (5) | 8.77 us (2) |
| per shot, 1000 | 710 ns (9) | 706 ns (15) | 1.63 us (8) | 4.66 us (8) | 1.35 us (29) | 724 ns (9) | 728 ns (5) | 1.93 us (2) |
| per shot, large batch | 382 ns (3) | 198 ns (6) | 1.67 us (7) | 2.25 us (6) | 646 ns (22) | 475 ns (4) | 222 ns (4) | 1.94 us (1) |
| per shot, post-selected | 62.9 ns (10) | 50.4 ns (6) | 129 ns (6) | 122 ns (10) | 702 ns (19) | 140 ns (4) | 69.1 ns (5) | 129 ns (6) |
| memory | 293 MiB (1) | 286 MiB (1) | 154 MiB (0) | 477 MiB (0) | 365 MiB (0) | 293 MiB (1) | 286 MiB (1) | 154 MiB (0) |

### cultivation_d5_p0.0005, 1 thread

| step | sdim_int | sdim_tg | clifft | tsim | xtim | sdim_int_avx2 | sdim_tg_avx2 | clifft_avx2 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| parse | 9.24 ms (8) | 9.29 ms (5) | 1.66 ms (23) | 1.13 ms (18) | 1.06 ms (24) | 9.21 ms (10) | 9.22 ms (24) | 1.7 ms (13) |
| compile | 34.6 ms (6) | 15 ms (10) | 71.7 ms (9) | 347 ms (9) | 49.8 ms (4) | 34.4 ms (15) | 14.9 ms (6) | 71.6 ms (7) |
| first shot | 35 ms (6) | 15.5 ms (10) | 79.4 ms (9) | 492 ms (7) | 50.1 ms (4) | 34.9 ms (15) | 15.4 ms (6) | 79.5 ms (6) |
| per shot, 1 | 4.52 us (1) | 5.88 us (2) | 9.49 us (1) | 454 us (1) | 76.7 us (0) | 4.5 us (3) | 5.85 us (3) | 8.84 us (4) |
| per shot, 1000 | 406 ns (29) | 419 ns (18) | 1.59 us (6) | 3.1 us (51) | 545 ns (39) | 420 ns (3) | 425 ns (20) | 1.8 us (6) |
| per shot, large batch | 167 ns (4) | 102 ns (3) | 1.6 us (0) | 1.01 us (2) | 309 ns (12) | 356 ns (5) | 116 ns (6) | 1.85 us (2) |
| per shot, post-selected | 33 ns (5) | 28.5 ns (3) | 167 ns (2) | 121 ns (5) | 389 ns (5) | 78.5 ns (8) | 39.4 ns (4) | 166 ns (3) |
| memory | 295 MiB (1) | 284 MiB (1) | 154 MiB (0) | 461 MiB (0) | 311 MiB (0) | 172 MiB (1) | 285 MiB (1) | 154 MiB (0) |

### color5_cultivation, 1 thread

| step | sdim_int | sdim_tg | clifft | tsim | xtim | sdim_int_avx2 | sdim_tg_avx2 | clifft_avx2 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| parse | 8.88 ms (7) | 8.83 ms (9) | 1.58 ms (18) | 955 us (17) | 1 ms (18) | 8.86 ms (10) | 8.67 ms (10) | 1.62 ms (14) |
| compile | 33.1 ms (7) | 14.5 ms (8) | 65 ms (34) | 318 ms (4) | 49.1 ms (6) | 33.4 ms (15) | 14.6 ms (11) | 64.5 ms (3) |
| first shot | 33.7 ms (7) | 15 ms (8) | 70.7 ms (44) | 460 ms (5) | 49.5 ms (6) | 33.9 ms (15) | 15.1 ms (11) | 70.3 ms (4) |
| per shot, 1 | 4.6 us (6) | 5.97 us (2) | 7.74 us (7) | 457 us (15) | 138 us (4) | 4.68 us (3) | 6.04 us (0) | 7.58 us (5) |
| per shot, 1000 | 671 ns (5) | 687 ns (9) | 721 ns (13) | 2.25 us (20) | 1.56 us (16) | 654 ns (15) | 686 ns (8) | 858 ns (10) |
| per shot, large batch | 360 ns (8) | 174 ns (8) | 742 ns (7) | 918 ns (14) | 1.76 us (69) | 437 ns (4) | 195 ns (5) | 904 ns (4) |
| per shot, post-selected | 50.6 ns (15) | 50.2 ns (11) | 121 ns (7) | 117 ns (7) | 1.76 us (75) | 120 ns (7) | 65.3 ns (6) | 117 ns (8) |
| memory | 294 MiB (1) | 285 MiB (1) | 152 MiB (0) | 462 MiB (0) | 364 MiB (0) | 294 MiB (1) | 285 MiB (1) | 153 MiB (0) |

### ch_cultivation, 1 thread

| step | sdim_int | sdim_tg | clifft | xtim | sdim_int_avx2 | sdim_tg_avx2 | clifft_avx2 |
|---|---:|---:|---:|---:|---:|---:|---:|
| parse | 476 us (37) | 489 us (22) | 35.1 us (74) | 106 us (43) | 495 us (23) | 488 us (22) | 34.9 us (82) |
| compile | 8.91 ms (8) | 819 us (32) | 1.89 ms (15) | 3.06 ms (9) | 9.05 ms (9) | 831 us (14) | 1.89 ms (10) |
| first shot | 9.04 ms (8) | 1e+03 us (33) | 1.97 ms (15) | 3.27 ms (9) | 9.2 ms (9) | 1.01 ms (16) | 1.98 ms (11) |
| per shot, 1 | 4.58 us (5) | 5.3 us (1) | 5.31 us (4) | 7.22 us (1) | 4.37 us (1) | 5.2 us (2) | 5.18 us (7) |
| per shot, 1000 | 16.5 ns (24) | 17.1 ns (5) | 30.1 ns (5) | 34.4 ns (9) | 15.3 ns (11) | 17 ns (5) | 34.8 ns (5) |
| per shot, large batch | 0.832 ns (14) | 0.896 ns (8) | 27 ns (5) | 23.4 ns (14) | 1.09 ns (2) | 0.961 ns (10) | 29.2 ns (4) |
| per shot, post-selected | 0.963 ns (17) | 1.06 ns (9) | 22.7 ns (7) | 56.8 ns (8) | 1.19 ns (15) | 1.08 ns (12) | 22.3 ns (7) |
| memory | 165 MiB (0) | 162 MiB (0) | 45 MiB (0) | 63 MiB (0) | 165 MiB (0) | 162 MiB (0) | 45 MiB (0) |

### distillation_15_1_3, 1 thread

| step | sdim_int | sdim_tg | clifft | tsim | xtim | sdim_int_avx2 | sdim_tg_avx2 | clifft_avx2 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| parse | 1.36 ms (9) | 1.36 ms (14) | 658 us (22) | 200 us (971) | 167 us (22) | 1.36 ms (15) | 1.29 ms (14) | 659 us (18) |
| compile | 10.9 ms (11) | 1.77 ms (9) | 3.91 ms (11) | 17.9 ms (7) | 4.34 ms (5) | 10.6 ms (14) | 1.72 ms (10) | 3.94 ms (7) |
| first shot | 11 ms (11) | 1.97 ms (10) | 4.05 ms (11) | 233 ms (6) | 4.57 ms (6) | 10.7 ms (14) | 1.93 ms (9) | 4.11 ms (7) |
| per shot, 1 | 4.34 us (2) | 5.3 us (3) | 5.29 us (1) | 389 us (1) | 12.9 us (2) | 4.35 us (8) | 5.43 us (2) | 5.35 us (2) |
| per shot, 1000 | 30.4 ns (7) | 30.9 ns (5) | 41.7 ns (9) | 464 ns (11) | 47.1 ns (4) | 25 ns (7) | 32.8 ns (6) | 43.1 ns (8) |
| per shot, large batch | 6.72 ns (10) | 6.8 ns (7) | 30.4 ns (3) | 46.9 ns (13) | 31 ns (9) | 8.51 ns (9) | 8.01 ns (6) | 31.2 ns (4) |
| per shot, post-selected | 6.53 ns (15) | 6.87 ns (9) | 38.2 ns (10) | 65 ns (5) | 71.9 ns (6) | 8.28 ns (12) | 7.41 ns (17) | 38.4 ns (3) |
| memory | 167 MiB (0) | 164 MiB (0) | 48 MiB (0) | 343 MiB (0) | 65 MiB (0) | 167 MiB (0) | 164 MiB (0) | 48 MiB (0) |

### memory_d3_t3, 1 thread

| step | sdim_int | sdim_tg | clifft | tsim | xtim | sdim_int_avx2 | sdim_tg_avx2 | clifft_avx2 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| parse | 1.24 ms (10) | 1.22 ms (10) | 121 us (33) | 226 us (48) | 205 us (36) | 1.24 ms (9) | 1.24 ms (20) | 119 us (33) |
| compile | 10.9 ms (7) | 1.84 ms (10) | 5.13 ms (7) | 21 ms (5) | 7.79 ms (10) | 10.9 ms (8) | 1.85 ms (10) | 5.03 ms (5) |
| first shot | 11.1 ms (7) | 2.03 ms (11) | 5.43 ms (7) | 245 ms (7) | 8.03 ms (10) | 11.1 ms (8) | 2.04 ms (8) | 5.34 ms (5) |
| per shot, 1 | 3.95 us (8) | 5.52 us (17) | 5.41 us (4) | 391 us (2) | 18.5 us (1) | 4.03 us (2) | 5.32 us (6) | 5.14 us (2) |
| per shot, 1000 | 38.7 ns (12) | 37.4 ns (37) | 39.1 ns (7) | 441 ns (8) | 60 ns (13) | 28.9 ns (28) | 39.2 ns (18) | 43.4 ns (4) |
| per shot, large batch | 11 ns (7) | 10.8 ns (22) | 37.2 ns (6) | 46.9 ns (8) | 49.3 ns (8) | 13.8 ns (10) | 13.1 ns (8) | 38.8 ns (8) |
| per shot, post-selected | 8.22 ns (33) | 7.59 ns (34) | 47.9 ns (5) | 53.4 ns (6) | 103 ns (8) | 12.1 ns (17) | 9.65 ns (17) | 46.5 ns (5) |
| memory | 190 MiB (1) | 187 MiB (1) | 80 MiB (0) | 364 MiB (0) | 119 MiB (0) | 188 MiB (1) | 185 MiB (1) | 80 MiB (0) |

### memory_d5_t5, 1 thread

| step | sdim_int | sdim_tg | clifft | tsim | xtim | sdim_int_avx2 | sdim_tg_avx2 | clifft_avx2 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| parse | 3.45 ms (18) | 3.54 ms (11) | 440 us (32) | 464 us (31) | 546 us (17) | 3.57 ms (13) | 3.48 ms (11) | 445 us (49) |
| compile | 16.2 ms (12) | 5.18 ms (13) | 21.4 ms (7) | 78.9 ms (5) | 10.3 ms (10) | 16.8 ms (10) | 5.06 ms (8) | 21.9 ms (7) |
| first shot | 16.5 ms (12) | 5.41 ms (12) | 22.7 ms (7) | 295 ms (7) | 10.6 ms (9) | 17 ms (10) | 5.3 ms (8) | 23.3 ms (7) |
| per shot, 1 | 4.22 us (6) | 5.6 us (3) | 6.43 us (3) | 407 us (3) | 63.6 us (3) | 4.18 us (4) | 5.6 us (1) | 6.54 us (1) |
| per shot, 1000 | 113 ns (32) | 113 ns (29) | 118 ns (14) | 560 ns (17) | 140 ns (16) | 139 ns (6) | 120 ns (27) | 122 ns (4) |
| per shot, large batch | 44.1 ns (9) | 43.1 ns (3) | 162 ns (3) | 119 ns (3) | 131 ns (6) | 82.3 ns (5) | 48.6 ns (5) | 166 ns (3) |
| per shot, post-selected | 19.8 ns (7) | 19.2 ns (4) | 153 ns (6) | 93.5 ns (7) | 221 ns (4) | 44.9 ns (11) | 27.7 ns (7) | 152 ns (3) |
| memory | 285 MiB (1) | 281 MiB (1) | 159 MiB (0) | 463 MiB (0) | 301 MiB (0) | 169 MiB (0) | 279 MiB (1) | 159 MiB (0) |

### random_n12_t8, 1 thread

| step | sdim_int | sdim_tg | clifft | tsim | xtim | sdim_int_avx2 | sdim_tg_avx2 | clifft_avx2 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| parse | 1.51 ms (23) | 1.54 ms (13) | 159 us (40) | 657 us (22) | 348 us (21) | 1.51 ms (9) | 1.5 ms (17) | 175 us (50) |
| compile |  |  | 8.17 ms (5) | 35 ms (8) |  |  |  | 8.19 ms (5) |
| first shot |  |  | 9.08 ms (5) | 246 ms (5) |  |  |  | 9.11 ms (6) |
| per shot, 1 |  |  | 5.61 us (4) | 388 us (1) |  |  |  | 5.85 us (1) |
| per shot, 1000 |  |  | 85.6 ns (10) | 586 ns (9) |  |  |  | 94 ns (5) |
| per shot, large batch |  |  | 72.6 ns (6) | 106 ns (5) |  |  |  | 73.4 ns (3) |
| per shot, post-selected |  |  | 30.8 ns (6) | 55.5 ns (8) |  |  |  | 31 ns (6) |
| memory |  |  | 53 MiB (0) | 348 MiB (0) |  |  |  | 53 MiB (0) |

### random_n20_t12, 1 thread

| step | sdim_int | sdim_tg | clifft | tsim | xtim | sdim_int_avx2 | sdim_tg_avx2 | clifft_avx2 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| parse | 3.09 ms (10) | 2.98 ms (17) | 420 us (29) | 1.44 ms (9) | 729 us (17) | 3.02 ms (8) | 3.06 ms (17) | 405 us (33) |
| compile |  |  | 21.6 ms (11) | 106 ms (5) |  |  |  | 21.3 ms (7) |
| first shot |  |  | 25.5 ms (10) | 322 ms (8) |  |  |  | 25.1 ms (7) |
| per shot, 1 |  |  | 6.2 us (0) | 400 us (1) |  |  |  | 6.28 us (1) |
| per shot, 1000 |  |  | 112 ns (9) | 652 ns (11) |  |  |  | 124 ns (19) |
| per shot, large batch |  |  | 92 ns (2) | 184 ns (3) |  |  |  | 93.3 ns (5) |
| per shot, post-selected |  |  | 40.5 ns (12) | 64.6 ns (6) |  |  |  | 40.4 ns (7) |
| memory |  |  | 63 MiB (0) | 356 MiB (0) |  |  |  | 64 MiB (0) |

### mirror_n12_t8, 1 thread

| step | sdim_int | sdim_tg | clifft | tsim | xtim | sdim_int_avx2 | sdim_tg_avx2 | clifft_avx2 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| parse | 1.49 ms (15) | 1.42 ms (17) | 148 us (59) | 568 us (10) | 379 us (17) | 1.44 ms (12) | 1.46 ms (16) | 144 us (31) |
| compile | 11 ms (11) | 2.1 ms (19) | 7.36 ms (10) | 35 ms (4) | 6.41 ms (5) | 10.9 ms (11) | 2.16 ms (9) | 7.27 ms (15) |
| first shot | 11.2 ms (11) | 2.29 ms (18) | 8.19 ms (10) | 248 ms (8) | 6.63 ms (5) | 11.1 ms (10) | 2.35 ms (10) | 8.1 ms (14) |
| per shot, 1 | 4.07 us (3) | 5.51 us (0) | 5.81 us (1) | 392 us (3) | 16.7 us (2) | 4.25 us (2) | 5.55 us (3) | 5.68 us (1) |
| per shot, 1000 | 30.2 ns (25) | 30.2 ns (43) | 53.8 ns (8) | 468 ns (11) | 65.4 ns (5) | 26.4 ns (27) | 32.8 ns (23) | 62.1 ns (8) |
| per shot, large batch | 8.02 ns (14) | 7.86 ns (9) | 52.9 ns (10) | 50.2 ns (12) | 46.4 ns (6) | 9.52 ns (14) | 9.75 ns (9) | 57.5 ns (6) |
| per shot, post-selected | 7.01 ns (16) | 6.82 ns (20) | 40.6 ns (5) | 66 ns (5) | 94.8 ns (5) | 7.95 ns (15) | 7.78 ns (18) | 40.9 ns (4) |
| memory | 180 MiB (1) | 178 MiB (1) | 62 MiB (0) | 348 MiB (0) | 91 MiB (0) | 179 MiB (1) | 179 MiB (0) | 63 MiB (0) |

### mirror_n20_t12, 1 thread

| step | sdim_int | sdim_tg | clifft | tsim | xtim | sdim_int_avx2 | sdim_tg_avx2 | clifft_avx2 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| parse | 2.83 ms (14) | 2.91 ms (20) | 300 us (51) | 1.23 ms (10) | 737 us (14) | 2.81 ms (8) | 2.94 ms (13) | 308 us (18) |
| compile | 14.7 ms (9) | 4.32 ms (12) | 20.4 ms (9) | 127 ms (5) | 20 ms (15) | 14.7 ms (16) | 4.37 ms (7) | 20.4 ms (6) |
| first shot | 14.9 ms (10) | 4.6 ms (11) | 23.7 ms (7) | 345 ms (9) | 20.3 ms (15) | 14.9 ms (16) | 4.65 ms (6) | 23.7 ms (6) |
| per shot, 1 | 4.38 us (3) | 5.77 us (4) | 6.49 us (3) | 423 us (6) | 29.9 us (0) | 4.21 us (2) | 5.72 us (3) | 6.51 us (0) |
| per shot, 1000 | 60.9 ns (79) | 56.2 ns (36) | 104 ns (7) | 681 ns (17) | 145 ns (22) | 52.9 ns (67) | 62.2 ns (31) | 100 ns (11) |
| per shot, large batch | 26.8 ns (5) | 25.2 ns (8) | 71.4 ns (2) | 105 ns (4) | 90 ns (3) | 33.6 ns (2) | 29.8 ns (8) | 69.6 ns (2) |
| per shot, post-selected | 24 ns (12) | 24 ns (15) | 64.5 ns (1) | 118 ns (4) | 139 ns (4) | 28.8 ns (7) | 25 ns (9) | 64.1 ns (3) |
| memory | 195 MiB (1) | 185 MiB (1) | 73 MiB (0) | 359 MiB (0) | 104 MiB (0) | 196 MiB (1) | 184 MiB (1) | 73 MiB (0) |

### surface_d5_no_t, 1 thread

| step | sdim_int | sdim_tg | clifft | tsim | xtim | sdim_int_avx2 | sdim_tg_avx2 | clifft_avx2 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| parse | 3.46 ms (6) | 3.44 ms (66) | 461 us (23) | 486 us (29) | 446 us (22) | 3.43 ms (26) | 3.44 ms (4) | 457 us (33) |
| compile | 9.9 ms (8) | 4.93 ms (46) | 6.12 ms (9) | 72 ms (20) | 7.09 ms (7) | 9.75 ms (6) | 4.96 ms (9) | 6.18 ms (12) |
| first shot | 10.1 ms (8) | 5.15 ms (44) | 8.78 ms (10) | 267 ms (19) | 7.46 ms (7) | 9.91 ms (6) | 5.15 ms (7) | 8.84 ms (12) |
| per shot, 1 | 4.49 us (4) | 5.74 us (1) | 6.74 us (0) | 108 us (0) | 62.6 us (0) | 4.32 us (1) | 5.53 us (3) | 6.75 us (0) |
| per shot, 1000 | 116 ns (4) | 113 ns (3) | 88.6 ns (6) | 171 ns (8) | 129 ns (2) | 83.2 ns (4) | 118 ns (9) | 88.5 ns (1) |
| per shot, large batch | 43.5 ns (1) | 43.4 ns (3) | 130 ns (3) | 65.9 ns (4) | 125 ns (5) | 71.6 ns (2) | 48 ns (9) | 129 ns (8) |
| per shot, post-selected | 20.3 ns (5) | 19.4 ns (3) | 155 ns (2) | 69.1 ns (4) | 214 ns (4) | 44.7 ns (4) | 28 ns (4) | 155 ns (2) |
| memory | 279 MiB (1) | 281 MiB (1) | 157 MiB (0) | 430 MiB (0) | 294 MiB (0) | 280 MiB (1) | 279 MiB (1) | 157 MiB (0) |

### surface_d11_no_t, 1 thread

| step | sdim_int | sdim_tg | clifft | tsim | xtim | sdim_int_avx2 | sdim_tg_avx2 | clifft_avx2 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| parse | 29.9 ms (15) | 29.8 ms (4) | 3.98 ms (11) | 2.97 ms (8) | 3.46 ms (7) | 29.6 ms (5) | 30 ms (6) | 4.05 ms (4) |
| compile | 79.6 ms (3) | 50.1 ms (13) | 93.6 ms (7) | 1.01 s (6) | 58.5 ms (12) | 79.5 ms (4) | 49.7 ms (4) | 94.3 ms (5) |
| first shot | 80.5 ms (3) | 51 ms (13) | 148 ms (5) | 1.12 s (6) | 59.6 ms (11) | 80.2 ms (4) | 50.4 ms (4) | 149 ms (5) |
| per shot, 1 | 5.74 us (0) | 6.91 us (1) | 21.7 us (2) | 228 us (1) | 622 us (0) | 4.94 us (0) | 6.42 us (0) | 22 us (4) |
| per shot, 1000 | 846 ns (2) | 815 ns (7) | 1.22 us (20) | 982 ns (9) | 1.18 us (9) | 564 ns (3) | 541 ns (16) | 1.21 us (5) |
| per shot, large batch | 458 ns (13) | 662 ns (10) | 1.43 us (5) | 1.01 us (3) | 1.17 us (5) | 611 ns (5) | 718 ns (3) | 1.43 us (4) |
| per shot, post-selected | 666 ns (7) | 895 ns (11) | 520 ns (9) | 521 ns (5) | 1.34 us (2) | 830 ns (5) | 963 ns (6) | 517 ns (5) |
| memory | 1437 MiB (0) | 1437 MiB (0) | 1346 MiB (0) | 1600 MiB (0) | 2772 MiB (0) | 1437 MiB (0) | 1436 MiB (0) | 1346 MiB (0) |

### cultivation_d3_no_t, 1 thread

| step | sdim_int | sdim_tg | clifft | tsim | xtim | sdim_int_avx2 | sdim_tg_avx2 | clifft_avx2 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| parse | 2.11 ms (8) | 2.09 ms (11) | 268 us (47) | 490 us (82) | 409 us (14) | 2.15 ms (36) | 2.1 ms (12) | 248 us (59) |
| compile | 6.31 ms (7) | 2.96 ms (32) | 3.38 ms (8) | 34.7 ms (11) | 4.62 ms (9) | 6.32 ms (95) | 2.94 ms (10) | 3.42 ms (11) |
| first shot | 6.47 ms (6) | 3.17 ms (30) | 4.42 ms (7) | 264 ms (8) | 5.03 ms (8) | 6.48 ms (93) | 3.14 ms (10) | 4.46 ms (8) |
| per shot, 1 | 4.25 us (1) | 5.58 us (1) | 5.93 us (0) | 374 us (1) | 34.6 us (1) | 4.24 us (5) | 5.53 us (1) | 5.96 us (1) |
| per shot, 1000 | 58.3 ns (6) | 56.2 ns (8) | 51.1 ns (5) | 447 ns (10) | 87.4 ns (4) | 43.3 ns (12) | 64.3 ns (6) | 51.5 ns (2) |
| per shot, large batch | 16 ns (2) | 15.7 ns (2) | 38.6 ns (2) | 47.2 ns (11) | 62.1 ns (3) | 26.8 ns (4) | 22.3 ns (2) | 38.7 ns (4) |
| per shot, post-selected | 11 ns (13) | 10.8 ns (7) | 54.6 ns (3) | 47.1 ns (8) | 106 ns (5) | 21.9 ns (14) | 14.2 ns (10) | 54.8 ns (1) |
| memory | 183 MiB (1) | 182 MiB (1) | 67 MiB (0) | 346 MiB (0) | 94 MiB (0) | 183 MiB (1) | 182 MiB (1) | 67 MiB (0) |

### surface_d3_q3, 1 thread

| step | sdim_int | sdim_tg | sdim_int_avx2 | sdim_tg_avx2 | sdim_int_phase | sdim_tg_phase | lagsim |
|---|---:|---:|---:|---:|---:|---:|---:|
| compile | 9.97 ms (4) | 9.99 ms (9) | 9.86 ms (14) | 10.2 ms (10) | 9.97 ms (16) | 9.97 ms (7) | 1.28 us (67) |
| first shot | 183 ms (4) | 183 ms (8) | 182 ms (15) | 183 ms (5) | 11.8 ms (17) | 11.7 ms (6) | 1.88 ms (9) |
| per shot, 1 | 91.6 us (1) | 94.8 us (4) | 91.1 us (1) | 90.7 us (3) | 22.7 us (0) | 22.3 us (6) | 1.52 ms (6) |
| per shot, 1000 | 285 ns (7) | 291 ns (7) | 277 ns (6) | 277 ns (6) | 38.4 ns (8) | 38.4 ns (12) | 2.05 us (10) |
| per shot, large batch | 190 ns (3) | 192 ns (2) | 187 ns (4) | 187 ns (5) | 20.2 ns (6) | 20 ns (7) | 562 ns (4) |
| memory | 224 MiB (0) | 225 MiB (0) | 224 MiB (0) | 224 MiB (0) | 109 MiB (0) | 109 MiB (0) | 144 MiB (0) |

### surface_d5_q3, 1 thread

| step | sdim_int | sdim_tg | sdim_int_avx2 | sdim_tg_avx2 | sdim_int_phase | sdim_tg_phase | lagsim |
|---|---:|---:|---:|---:|---:|---:|---:|
| compile | 9.91 ms (10) | 9.92 ms (10) | 9.9 ms (18) | 9.73 ms (8) | 10 ms (13) | 9.94 ms (11) | 1.07 us (69) |
| first shot | 180 ms (8) | 181 ms (8) | 179 ms (9) | 180 ms (6) | 14.6 ms (10) | 14.6 ms (10) | 7.71 ms (12) |
| per shot, 1 | 128 us (2) | 129 us (1) | 128 us (2) | 131 us (1) | 31.9 us (1) | 32.3 us (5) | 7.45 ms (5) |
| per shot, 1000 | 918 ns (4) | 926 ns (7) | 896 ns (14) | 904 ns (7) | 83.2 ns (4) | 83.7 ns (3) | 10.2 us (21) |
| per shot, large batch | 829 ns (4) | 825 ns (3) | 797 ns (4) | 803 ns (3) | 77.8 ns (2) | 78.3 ns (4) | 2.59 us (3) |
| memory | 439 MiB (0) | 439 MiB (0) | 439 MiB (0) | 439 MiB (0) | 323 MiB (0) | 323 MiB (0) | 418 MiB (0) |

### surface_d11_q3, 1 thread

| step | sdim_int | sdim_tg | sdim_int_avx2 | sdim_tg_avx2 | sdim_int_phase | sdim_tg_phase | lagsim |
|---|---:|---:|---:|---:|---:|---:|---:|
| compile | 15.4 ms (14) | 15.6 ms (10) | 15.4 ms (9) | 15.5 ms (10) | 15.4 ms (11) | 15.6 ms (12) | 854 ns (66) |
| first shot | 194 ms (10) | 192 ms (10) | 195 ms (4) | 190 ms (9) | 18.6 ms (11) | 18.5 ms (11) | 81.6 ms (6) |
| per shot, 1 | 998 us (0) | 999 us (2) | 995 us (3) | 992 us (4) | 140 us (2) | 144 us (2) | 79.5 ms (3) |
| per shot, 1000 | 9.39 us (7) | 9.2 us (10) | 8.78 us (11) | 8.7 us (7) | 744 ns (7) | 765 ns (9) | 104 us (7) |
| per shot, large batch | 8.81 us (1) | 8.79 us (1) | 8.59 us (3) | 8.54 us (2) | 805 ns (5) | 797 ns (4) | 25.7 us (3) |
| memory | 451 MiB (0) | 451 MiB (0) | 451 MiB (0) | 451 MiB (0) | 324 MiB (0) | 324 MiB (0) | 363 MiB (0) |

### surface_d11_q65537, 1 thread

| step | sdim_int | sdim_tg | sdim_int_avx2 | sdim_tg_avx2 | sdim_int_phase | sdim_tg_phase | lagsim |
|---|---:|---:|---:|---:|---:|---:|---:|
| compile | 15.2 ms (8) | 15.7 ms (107) | 15.2 ms (8) | 15.3 ms (16) | 15.2 ms (5) | 15.3 ms (9) | 944 ns (53) |
| first shot | 172 ms (9) | 180 ms (12) | 170 ms (7) | 174 ms (8) | 18.3 ms (5) | 18.3 ms (8) | 80.8 ms (4) |
| per shot, 1 | 1.57 ms (3) | 1.55 ms (0) | 1.53 ms (1) | 1.56 ms (1) | 138 us (0) | 140 us (1) | 82.3 ms (3) |
| per shot, 1000 | 17.1 us (14) | 16.4 us (4) | 15.3 us (30) | 15.9 us (7) | 5.52 us (18) | 5.22 us (17) | 141 us (9) |
| per shot, large batch | 14.7 us (4) | 14.5 us (2) | 13.2 us (5) | 13.6 us (3) | 6.82 us (4) | 6.83 us (5) | 73 us (3) |
| memory | 1263 MiB (0) | 1264 MiB (0) | 1264 MiB (0) | 1264 MiB (0) | 1149 MiB (0) | 1150 MiB (0) | 2609 MiB (0) |

### random_n50_q5, 1 thread

| step | sdim_int | sdim_tg | sdim_int_avx2 | sdim_tg_avx2 | sdim_int_phase | sdim_tg_phase | lagsim |
|---|---:|---:|---:|---:|---:|---:|---:|
| compile | 10.9 ms (12) | 10.9 ms (7) | 10.8 ms (10) | 10.9 ms (8) | 10.6 ms (15) | 10.7 ms (9) | 1.26 us (51) |
| first shot | 171 ms (2) | 172 ms (7) | 172 ms (10) | 169 ms (6) | 12.8 ms (15) | 12.6 ms (9) | 8.58 ms (8) |
| per shot, 1 | 149 us (3) | 157 us (4) | 151 us (2) | 153 us (1) | 34.3 us (0) | 35.8 us (1) | 8.15 ms (1) |
| per shot, 1000 | 895 ns (4) | 894 ns (5) | 893 ns (10) | 906 ns (4) | 306 ns (2) | 266 ns (5) | 9.93 us (3) |
| per shot, large batch | 557 ns (4) | 564 ns (3) | 567 ns (2) | 565 ns (4) | 257 ns (3) | 219 ns (2) | 1.92 us (3) |
| memory | 206 MiB (0) | 206 MiB (0) | 206 MiB (0) | 206 MiB (0) | 93 MiB (0) | 93 MiB (0) | 238 MiB (0) |

### cultivation_d3, 4 threads

| step | sdim_int | sdim_tg | clifft | tsim | xtim |
|---|---:|---:|---:|---:|---:|
| parse | 2.88 ms (32) | 2.19 ms (37) | 247 us (29) | 445 us (26) | 449 us (27) |
| compile | 16.4 ms (25) | 3.16 ms (38) | 9.08 ms (32) | 42.7 ms (3) | 8.99 ms (23) |
| first shot | 16.6 ms (25) | 3.39 ms (38) | 9.78 ms (32) | 266 ms (4) | 12.1 ms (21) |
| per shot, 1 | 4.17 us (2) | 5.86 us (8) | 7.9 us (1) | 475 us (4) | 357 us (1) |
| per shot, 1000 | 69 ns (37) | 68.6 ns (22) | 81.4 ns (7) | 1.52 us (175) | 444 ns (9) |
| per shot, large batch | 7.06 ns (17) | 6.64 ns (8) | 16.9 ns (21) | 34.8 ns (47) | 50.9 ns (8) |
| per shot, post-selected | 4.5 ns (23) | 4.56 ns (28) | 17.6 ns (23) | 32.3 ns (37) | 93.6 ns (5) |
| memory | 203 MiB (1) | 186 MiB (1) | 74 MiB (0) | 370 MiB (0) | 108 MiB (0) |

### cultivation_d3_p0.0005, 4 threads

| step | sdim_int | sdim_tg | clifft | tsim | xtim |
|---|---:|---:|---:|---:|---:|
| parse | 2.16 ms (43) | 2.17 ms (41) | 318 us (38) | 423 us (35) | 344 us (15) |
| compile | 13.3 ms (27) | 3.33 ms (36) | 10.5 ms (23) | 41.3 ms (6) | 7.03 ms (4) |
| first shot | 13.5 ms (28) | 3.56 ms (35) | 11.4 ms (24) | 254 ms (2) | 9.65 ms (8) |
| per shot, 1 | 4.09 us (0) | 5.89 us (1) | 5.71 us (1) | 459 us (1) | 333 us (2) |
| per shot, 1000 | 44.4 ns (33) | 45.3 ns (50) | 66.6 ns (4) | 1.55 us (185) | 406 ns (12) |
| per shot, large batch | 4.37 ns (11) | 4.35 ns (12) | 13.7 ns (23) | 26.5 ns (48) | 38.3 ns (21) |
| per shot, post-selected | 3.46 ns (38) | 3.55 ns (31) | 17.8 ns (32) | 28.1 ns (17) | 94.6 ns (2) |
| memory | 199 MiB (1) | 185 MiB (1) | 79 MiB (0) | 376 MiB (0) | 124 MiB (0) |

### cultivation_d5, 4 threads

| step | sdim_int | sdim_tg | clifft | tsim | xtim |
|---|---:|---:|---:|---:|---:|
| parse | 9.25 ms (56) | 13.5 ms (37) | 2.1 ms (31) | 1.02 ms (14) | 1.31 ms (30) |
| compile | 34.1 ms (18) | 16.7 ms (22) | 81.9 ms (25) | 346 ms (4) | 50.8 ms (21) |
| first shot | 34.6 ms (18) | 17.2 ms (21) | 89.7 ms (23) | 488 ms (4) | 53.8 ms (19) |
| per shot, 1 | 4.85 us (5) | 6.28 us (8) | 9.34 us (9) | 448 us (8) | 531 us (0) |
| per shot, 1000 | 713 ns (8) | 706 ns (10) | 535 ns (33) | 5.21 us (40) | 1.96 us (27) |
| per shot, large batch | 96.8 ns (16) | 51.6 ns (5) | 459 ns (24) | 597 ns (5) | 267 ns (34) |
| per shot, post-selected | 19.5 ns (16) | 15.4 ns (49) | 36.1 ns (25) | 37.4 ns (35) | 365 ns (22) |
| memory | 304 MiB (1) | 325 MiB (1) | 156 MiB (0) | 571 MiB (0) | 365 MiB (2) |

### cultivation_d5_p0.0005, 4 threads

| step | sdim_int | sdim_tg | clifft | tsim | xtim |
|---|---:|---:|---:|---:|---:|
| parse | 9.3 ms (52) | 9.13 ms (54) | 1.8 ms (62) | 1.03 ms (18) | 1.14 ms (30) |
| compile | 34.3 ms (8) | 14.7 ms (7) | 72.9 ms (26) | 337 ms (7) | 50.5 ms (23) |
| first shot | 34.8 ms (8) | 15.2 ms (7) | 80.6 ms (24) | 478 ms (5) | 53.3 ms (22) |
| per shot, 1 | 4.54 us (0) | 5.98 us (1) | 9.32 us (2) | 444 us (4) | 414 us (9) |
| per shot, 1000 | 415 ns (14) | 417 ns (57) | 520 ns (49) | 3.74 us (82) | 1.05 us (24) |
| per shot, large batch | 42.6 ns (25) | 27.3 ns (28) | 456 ns (67) | 272 ns (81) | 168 ns (17) |
| per shot, post-selected | 10.2 ns (25) | 8.47 ns (21) | 65.2 ns (31) | 40.1 ns (22) | 240 ns (13) |
| memory | 306 MiB (1) | 288 MiB (3) | 155 MiB (0) | 507 MiB (0) | 320 MiB (0) |

### color5_cultivation, 4 threads

| step | sdim_int | sdim_tg | clifft | tsim | xtim |
|---|---:|---:|---:|---:|---:|
| parse | 8.98 ms (3) | 8.98 ms (55) | 2.31 ms (28) | 926 us (16) | 1.22 ms (33) |
| compile | 33.5 ms (6) | 14.8 ms (13) | 83.9 ms (27) | 315 ms (10) | 55.8 ms (23) |
| first shot | 34.1 ms (6) | 15.3 ms (13) | 89.8 ms (25) | 457 ms (8) | 58.9 ms (22) |
| per shot, 1 | 4.68 us (1) | 5.96 us (7) | 7.69 us (5) | 422 us (3) | 534 us (6) |
| per shot, 1000 | 670 ns (9) | 689 ns (9) | 692 ns (12) | 2.59 us (50) | 2.15 us (36) |
| per shot, large batch | 90.7 ns (8) | 45.3 ns (6) | 230 ns (3) | 241 ns (9) | 1.38 us (90) |
| per shot, post-selected | 15.4 ns (19) | 15.1 ns (7) | 34.1 ns (20) | 35.9 ns (14) | 1.39 us (91) |
| memory | 304 MiB (1) | 324 MiB (1) | 153 MiB (0) | 510 MiB (0) | 362 MiB (0) |

### ch_cultivation, 4 threads

| step | sdim_int | sdim_tg | clifft | xtim |
|---|---:|---:|---:|---:|
| parse | 481 us (23) | 494 us (7) | 38.1 us (103) | 104 us (33) |
| compile | 9.07 ms (6) | 866 us (19) | 2.02 ms (4) | 3.02 ms (8) |
| first shot | 9.21 ms (6) | 1.05 ms (19) | 2.1 ms (5) | 5.57 ms (8) |
| per shot, 1 | 4.39 us (0) | 5.3 us (3) | 5.3 us (3) | 304 us (5) |
| per shot, 1000 | 16.8 ns (11) | 17.4 ns (3) | 30.7 ns (5) | 311 ns (4) |
| per shot, large batch | 0.844 ns (5) | 0.922 ns (8) | 7.58 ns (9) | 21.1 ns (9) |
| per shot, post-selected | 0.978 ns (18) | 1.04 ns (18) | 5.61 ns (8) | 57.1 ns (13) |
| memory | 165 MiB (0) | 162 MiB (0) | 48 MiB (0) | 73 MiB (1) |

### distillation_15_1_3, 4 threads

| step | sdim_int | sdim_tg | clifft | tsim | xtim |
|---|---:|---:|---:|---:|---:|
| parse | 1.44 ms (37) | 1.39 ms (37) | 693 us (37) | 201 us (18) | 177 us (34) |
| compile | 11.7 ms (27) | 1.91 ms (40) | 4.23 ms (27) | 18.2 ms (6) | 4.61 ms (27) |
| first shot | 11.9 ms (27) | 2.12 ms (39) | 4.39 ms (27) | 242 ms (5) | 7.33 ms (27) |
| per shot, 1 | 4.46 us (2) | 5.56 us (6) | 5.44 us (1) | 390 us (1) | 311 us (2) |
| per shot, 1000 | 30.9 ns (11) | 31.2 ns (19) | 42.2 ns (16) | 1.08 us (11) | 362 ns (8) |
| per shot, large batch | 2.33 ns (8) | 2.34 ns (14) | 8.33 ns (15) | 17.1 ns (14) | 22.8 ns (12) |
| per shot, post-selected | 2.55 ns (17) | 2.62 ns (16) | 10.5 ns (5) | 26 ns (48) | 59.9 ns (6) |
| memory | 177 MiB (4) | 165 MiB (1) | 52 MiB (0) | 360 MiB (0) | 75 MiB (1) |

### memory_d3_t3, 4 threads

| step | sdim_int | sdim_tg | clifft | tsim | xtim |
|---|---:|---:|---:|---:|---:|
| parse | 1.29 ms (32) | 1.21 ms (6) | 124 us (7) | 225 us (18) | 219 us (26) |
| compile | 11.1 ms (32) | 1.93 ms (10) | 5.29 ms (4) | 19.6 ms (15) | 7.94 ms (7) |
| first shot | 11.3 ms (32) | 2.11 ms (9) | 5.62 ms (3) | 245 ms (8) | 10.6 ms (7) |
| per shot, 1 | 4.07 us (2) | 5.26 us (2) | 5.12 us (1) | 372 us (4) | 296 us (1) |
| per shot, 1000 | 38.3 ns (14) | 36.1 ns (19) | 38.7 ns (9) | 1.39 us (78) | 334 ns (11) |
| per shot, large batch | 3.26 ns (16) | 3.02 ns (12) | 10.3 ns (12) | 17.2 ns (97) | 38.4 ns (13) |
| per shot, post-selected | 3.16 ns (31) | 2.9 ns (39) | 14 ns (8) | 21.7 ns (56) | 89.6 ns (7) |
| memory | 197 MiB (3) | 187 MiB (1) | 82 MiB (0) | 381 MiB (0) | 129 MiB (1) |

### memory_d5_t5, 4 threads

| step | sdim_int | sdim_tg | clifft | tsim | xtim |
|---|---:|---:|---:|---:|---:|
| parse | 3.41 ms (16) | 3.39 ms (14) | 472 us (23) | 464 us (10) | 557 us (10) |
| compile | 15.9 ms (11) | 4.83 ms (11) | 22.2 ms (13) | 75.4 ms (6) | 10.4 ms (13) |
| first shot | 16.1 ms (11) | 5.06 ms (10) | 23.5 ms (13) | 278 ms (5) | 13.1 ms (11) |
| per shot, 1 | 4.19 us (3) | 5.31 us (1) | 6.3 us (2) | 389 us (2) | 361 us (1) |
| per shot, 1000 | 113 ns (29) | 108 ns (30) | 116 ns (12) | 1.36 us (55) | 449 ns (14) |
| per shot, large batch | 11.4 ns (12) | 11.2 ns (6) | 81 ns (15) | 33.8 ns (22) | 94.7 ns (6) |
| per shot, post-selected | 6.09 ns (7) | 5.97 ns (6) | 61.5 ns (9) | 32.3 ns (50) | 178 ns (4) |
| memory | 298 MiB (0) | 283 MiB (1) | 159 MiB (0) | 477 MiB (0) | 311 MiB (0) |

### random_n12_t8, 4 threads

| step | sdim_int | sdim_tg | clifft | tsim | xtim |
|---|---:|---:|---:|---:|---:|
| parse | 1.56 ms (44) | 1.51 ms (7) | 168 us (24) | 628 us (11) | 350 us (21) |
| compile |  |  | 8.65 ms (10) | 33.7 ms (9) |  |
| first shot |  |  | 9.6 ms (10) | 243 ms (12) |  |
| per shot, 1 |  |  | 5.91 us (1) | 389 us (2) |  |
| per shot, 1000 |  |  | 84.4 ns (6) | 1.35 us (103) |  |
| per shot, large batch |  |  | 19.7 ns (9) | 32.8 ns (8) |  |
| per shot, post-selected |  |  | 8.25 ns (6) | 19.8 ns (4) |  |
| memory |  |  | 55 MiB (0) | 362 MiB (2) |  |

### random_n20_t12, 4 threads

| step | sdim_int | sdim_tg | clifft | tsim | xtim |
|---|---:|---:|---:|---:|---:|
| parse | 3.01 ms (11) | 2.97 ms (13) | 446 us (13) | 1.39 ms (9) | 775 us (12) |
| compile |  |  | 21.7 ms (9) | 103 ms (6) |  |
| first shot |  |  | 25.5 ms (8) | 317 ms (8) |  |
| per shot, 1 |  |  | 6.28 us (1) | 392 us (0) |  |
| per shot, 1000 |  |  | 108 ns (9) | 1.27 us (147) |  |
| per shot, large batch |  |  | 25.7 ns (5) | 53.2 ns (3) |  |
| per shot, post-selected |  |  | 10.9 ns (3) | 22.4 ns (10) |  |
| memory |  |  | 66 MiB (0) | 372 MiB (1) |  |

### mirror_n12_t8, 4 threads

| step | sdim_int | sdim_tg | clifft | tsim | xtim |
|---|---:|---:|---:|---:|---:|
| parse | 1.45 ms (11) | 1.53 ms (32) | 154 us (19) | 542 us (17) | 409 us (23) |
| compile | 11.2 ms (7) | 2.29 ms (36) | 7.94 ms (2) | 33.6 ms (9) | 6.6 ms (20) |
| first shot | 11.4 ms (7) | 2.48 ms (35) | 8.81 ms (3) | 250 ms (8) | 9.39 ms (19) |
| per shot, 1 | 3.99 us (2) | 5.71 us (1) | 6.94 us (30) | 387 us (4) | 367 us (0) |
| per shot, 1000 | 29.8 ns (27) | 30.6 ns (32) | 54.3 ns (6) | 955 ns (104) | 413 ns (20) |
| per shot, large batch | 2.5 ns (14) | 2.62 ns (13) | 14.5 ns (8) | 18.2 ns (19) | 39.8 ns (16) |
| per shot, post-selected | 2.83 ns (30) | 2.84 ns (26) | 11.7 ns (10) | 25.4 ns (69) | 86.4 ns (13) |
| memory | 184 MiB (3) | 186 MiB (2) | 64 MiB (0) | 364 MiB (1) | 100 MiB (0) |

### mirror_n20_t12, 4 threads

| step | sdim_int | sdim_tg | clifft | tsim | xtim |
|---|---:|---:|---:|---:|---:|
| parse | 2.93 ms (21) | 3.05 ms (47) | 342 us (39) | 1.25 ms (11) | 1 ms (46) |
| compile | 15.7 ms (12) | 5.03 ms (47) | 21.7 ms (35) | 126 ms (5) | 24.2 ms (21) |
| first shot | 15.9 ms (11) | 5.31 ms (45) | 25 ms (35) | 351 ms (4) | 27.4 ms (20) |
| per shot, 1 | 4.19 us (2) | 5.59 us (0) | 6.41 us (1) | 383 us (2) | 315 us (0) |
| per shot, 1000 | 56.2 ns (62) | 55.6 ns (40) | 99.9 ns (11) | 1.24 us (200) | 483 ns (19) |
| per shot, large batch | 6.89 ns (15) | 6.96 ns (11) | 19.3 ns (9) | 31 ns (29) | 45.5 ns (11) |
| per shot, post-selected | 7.21 ns (27) | 7.14 ns (31) | 17.7 ns (21) | 35 ns (77) | 93.3 ns (9) |
| memory | 207 MiB (1) | 190 MiB (1) | 79 MiB (0) | 374 MiB (0) | 115 MiB (1) |

### surface_d5_no_t, 4 threads

| step | sdim_int | sdim_tg | clifft | tsim | xtim |
|---|---:|---:|---:|---:|---:|
| parse | 3.37 ms (6) | 3.41 ms (58) | 480 us (14) | 437 us (22) | 454 us (5) |
| compile | 9.44 ms (14) | 4.92 ms (58) | 6.17 ms (11) | 66.4 ms (14) | 7.11 ms (6) |
| first shot | 9.63 ms (14) | 5.13 ms (56) | 8.82 ms (11) | 248 ms (10) | 8.59 ms (5) |
| per shot, 1 | 4.27 us (1) | 5.43 us (5) | 6.62 us (0) | 105 us (1) | 154 us (2) |
| per shot, 1000 | 113 ns (8) | 110 ns (8) | 87.6 ns (7) | 189 ns (27) | 234 ns (3) |
| per shot, large batch | 11.7 ns (9) | 11.9 ns (17) | 72.4 ns (6) | 16.9 ns (44) | 89.6 ns (5) |
| per shot, post-selected | 6.49 ns (19) | 5.86 ns (6) | 60.1 ns (7) | 17.6 ns (7) | 175 ns (7) |
| memory | 281 MiB (1) | 283 MiB (0) | 158 MiB (0) | 431 MiB (0) | 301 MiB (0) |

### surface_d11_no_t, 4 threads

| step | sdim_int | sdim_tg | clifft | tsim | xtim |
|---|---:|---:|---:|---:|---:|
| parse | 28.7 ms (8) | 28.9 ms (21) | 4.38 ms (17) | 2.91 ms (16) | 3.42 ms (14) |
| compile | 75.9 ms (9) | 48 ms (11) | 95.4 ms (11) | 983 ms (3) | 59.9 ms (10) |
| first shot | 76.7 ms (9) | 48.9 ms (11) | 150 ms (10) | 1.09 s (2) | 63.5 ms (9) |
| per shot, 1 | 5.6 us (1) | 6.96 us (4) | 21.5 us (2) | 235 us (0) | 1.34 ms (3) |
| per shot, 1000 | 839 ns (9) | 816 ns (3) | 1.23 us (4) | 1.16 us (6) | 2.03 us (15) |
| per shot, large batch | 132 ns (7) | 134 ns (21) | 847 ns (11) | 268 ns (50) | 859 ns (6) |
| per shot, post-selected | 191 ns (43) | 186 ns (9) | 148 ns (37) | 136 ns (18) | 1.02 us (4) |
| memory | 1440 MiB (0) | 1440 MiB (0) | 1346 MiB (0) | 1600 MiB (0) | 2789 MiB (0) |

### cultivation_d3_no_t, 4 threads

| step | sdim_int | sdim_tg | clifft | tsim | xtim |
|---|---:|---:|---:|---:|---:|
| parse | 2.04 ms (19) | 2.02 ms (12) | 236 us (10) | 402 us (22) | 359 us (11) |
| compile | 6.25 ms (15) | 2.87 ms (12) | 3.4 ms (5) | 33.7 ms (18) | 4.47 ms (71) |
| first shot | 6.4 ms (14) | 3.05 ms (10) | 4.51 ms (5) | 247 ms (13) | 5.31 ms (63) |
| per shot, 1 | 4.13 us (4) | 5.47 us (5) | 7.06 us (32) | 375 us (2) | 111 us (9) |
| per shot, 1000 | 57.1 ns (10) | 56.6 ns (9) | 51.7 ns (8) | 1.1 us (265) | 179 ns (28) |
| per shot, large batch | 4.4 ns (9) | 4.26 ns (27) | 10.7 ns (6) | 17.4 ns (38) | 40.9 ns (20) |
| per shot, post-selected | 3.85 ns (41) | 3.76 ns (36) | 15 ns (5) | 18 ns (45) | 85 ns (4) |
| memory | 182 MiB (0) | 184 MiB (1) | 68 MiB (0) | 360 MiB (0) | 99 MiB (1) |

