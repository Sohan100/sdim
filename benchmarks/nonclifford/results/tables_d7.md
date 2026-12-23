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
| tsim | bloqade-tsim 1.1.0, jax 0.12.2, numba 0.68.1, isa host CPU through numba and XLA |
| sdim_tg_avx2 | commit c88910c93d6c, isa avx2 |
| sdim_2c_avx2 | commit 2c6c7887d570, isa avx2 |
| clifft_avx2 | clifft 0.15.0, isa avx2 |
| clifft_share_avx2 | clifft 0.15.0, isa avx2 |
| clifft_recon_avx2 | clifft 0.15.0, isa avx2 |

## Wins, ties and losses

| sdim | against | threads | wins | ties | losses |
|---|---|---:|---:|---:|---:|
| sdim_2c | clifft | 1 | 5 | 0 | 3 |
| sdim_2c | clifft_recon | 1 | 5 | 0 | 3 |
| sdim_2c | clifft_share | 1 | 5 | 0 | 3 |
| sdim_2c | tsim | 1 | 6 | 0 | 2 |
| sdim_2c_avx2 | clifft_avx2 | 1 | 5 | 0 | 3 |
| sdim_2c_avx2 | clifft_recon_avx2 | 1 | 5 | 0 | 3 |
| sdim_2c_avx2 | clifft_share_avx2 | 1 | 5 | 0 | 3 |
| sdim_int | clifft | 1 | 4 | 0 | 4 |
| sdim_int | clifft_recon | 1 | 2 | 0 | 6 |
| sdim_int | clifft_share | 1 | 2 | 0 | 6 |
| sdim_int | tsim | 1 | 6 | 0 | 2 |
| sdim_tg | clifft | 1 | 4 | 0 | 4 |
| sdim_tg | clifft_recon | 1 | 2 | 0 | 6 |
| sdim_tg | clifft_share | 1 | 2 | 0 | 6 |
| sdim_tg | tsim | 1 | 6 | 0 | 2 |
| sdim_tg_avx2 | clifft_avx2 | 1 | 4 | 0 | 4 |
| sdim_tg_avx2 | clifft_recon_avx2 | 1 | 2 | 0 | 6 |
| sdim_tg_avx2 | clifft_share_avx2 | 1 | 2 | 0 | 6 |

## Losses, largest first

Each line is one cell and the tool with the largest gap to that sdim variant.

| times | sdim | against | circuit | step | threads | sdim | other |
|---:|---|---|---|---|---:|---:|---:|
| 7.08 | sdim_2c | tsim | built_cultivation_d7_fixed | parse | 1 | 10.2 ms | 1.44 ms |
| 6.92 | sdim_tg | tsim | built_cultivation_d7_fixed | parse | 1 | 9.95 ms | 1.44 ms |
| 6.84 | sdim_int | tsim | built_cultivation_d7_fixed | parse | 1 | 9.84 ms | 1.44 ms |
| 6.80 | sdim_2c_avx2 | clifft_avx2 | built_cultivation_d7_fixed | parse | 1 | 10.1 ms | 1.49 ms |
| 6.67 | sdim_tg_avx2 | clifft_avx2 | built_cultivation_d7_fixed | parse | 1 | 9.95 ms | 1.49 ms |
| 4.12 | sdim_int | clifft_recon | built_cultivation_d7_fixed | per shot, post-selected | 1 | 770 ns | 187 ns |
| 4.06 | sdim_tg_avx2 | clifft_avx2 | built_cultivation_d7_fixed | per shot, post-selected | 1 | 737 ns | 181 ns |
| 4.04 | sdim_tg | clifft_recon | built_cultivation_d7_fixed | per shot, post-selected | 1 | 756 ns | 187 ns |
| 2.27 | sdim_2c | clifft_recon | built_cultivation_d7_fixed | per shot, post-selected | 1 | 425 ns | 187 ns |
| 2.26 | sdim_2c_avx2 | clifft_avx2 | built_cultivation_d7_fixed | per shot, post-selected | 1 | 409 ns | 181 ns |
| 1.82 | sdim_int | clifft_share | built_cultivation_d7_fixed | first shot | 1 | 264 ms | 145 ms |
| 1.71 | sdim_tg | clifft_share | built_cultivation_d7_fixed | first shot | 1 | 249 ms | 145 ms |
| 1.69 | sdim_tg_avx2 | clifft_avx2 | built_cultivation_d7_fixed | memory | 1 | 446 MiB | 264 MiB |
| 1.69 | sdim_tg | clifft | built_cultivation_d7_fixed | memory | 1 | 446 MiB | 264 MiB |
| 1.67 | sdim_tg_avx2 | clifft_share_avx2 | built_cultivation_d7_fixed | first shot | 1 | 245 ms | 147 ms |
| 1.67 | sdim_tg | clifft_share | built_cultivation_d7_fixed | per shot, 1000 | 1 | 2.91 us | 1.75 us |
| 1.66 | sdim_int | clifft_share | built_cultivation_d7_fixed | per shot, 1000 | 1 | 2.91 us | 1.75 us |
| 1.57 | sdim_tg | clifft_share | built_cultivation_d7_fixed | per shot, large batch | 1 | 2.8 us | 1.78 us |
| 1.56 | sdim_int | clifft_share | built_cultivation_d7_fixed | per shot, large batch | 1 | 2.78 us | 1.78 us |
| 1.52 | sdim_tg_avx2 | clifft_recon_avx2 | built_cultivation_d7_fixed | per shot, large batch | 1 | 2.6 us | 1.71 us |
| 1.51 | sdim_2c_avx2 | clifft_avx2 | built_cultivation_d7_fixed | memory | 1 | 399 MiB | 264 MiB |
| 1.51 | sdim_2c | clifft | built_cultivation_d7_fixed | memory | 1 | 399 MiB | 264 MiB |
| 1.46 | sdim_tg_avx2 | clifft_recon_avx2 | built_cultivation_d7_fixed | per shot, 1000 | 1 | 2.57 us | 1.76 us |
| 1.37 | sdim_int | clifft | built_cultivation_d7_fixed | memory | 1 | 360 MiB | 264 MiB |

## What a tool does not take

| circuit | tool | reason |
|---|---|---|

## Every cell

Median of all samples, with the spread as a percentage in brackets.

### built_cultivation_d7_fixed, 1 thread

| step | sdim_int | sdim_tg | sdim_2c | clifft | clifft_share | clifft_recon | tsim | sdim_tg_avx2 | sdim_2c_avx2 | clifft_avx2 | clifft_share_avx2 | clifft_recon_avx2 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| parse | 9.84 ms (16) | 9.95 ms (17) | 10.2 ms (19) | 1.48 ms (24) | 1.51 ms (18) | 1.49 ms (13) | 1.44 ms (20) | 9.95 ms (22) | 10.1 ms (26) | 1.49 ms (15) | 1.53 ms (10) | 1.5 ms (15) |
| compile | 35.3 ms (13) | 16 ms (16) | 15.8 ms (22) | 137 ms (13) | 133 ms (13) | 135 ms (12) | 491 ms (11) | 15.9 ms (20) | 15.9 ms (11) | 138 ms (11) | 134 ms (10) | 137 ms (10) |
| first shot | 264 ms (10) | 249 ms (11) | 18.1 ms (20) | 149 ms (13) | 145 ms (12) | 147 ms (12) | 623 ms (12) | 245 ms (13) | 18.3 ms (10) | 151 ms (11) | 147 ms (9) | 150 ms (9) |
| per shot, 1 | 6.78 us (3) | 8.33 us (2) | 9.58 us (0) | 13.2 us (3) | 29.1 us (3) | 28.9 us (1) | 490 us (2) | 7.84 us (5) | 8.81 us (13) | 12.5 us (5) | 29.2 us (4) | 29.5 us (4) |
| per shot, 1000 | 2.91 us (15) | 2.91 us (8) | 1.2 us (76) | 4.7 us (5) | 1.75 us (21) | 1.75 us (30) | 9.35 us (16) | 2.57 us (22) | 1.22 us (77) | 6.01 us (12) | 1.78 us (24) | 1.76 us (9) |
| per shot, large batch | 2.78 us (7) | 2.8 us (3) | 1.06 us (2) | 4.64 us (5) | 1.78 us (3) | 1.82 us (8) | 4.81 us (10) | 2.6 us (8) | 1.04 us (12) | 6.06 us (11) | 1.74 us (6) | 1.71 us (5) |
| per shot, post-selected | 770 ns (4) | 756 ns (3) | 425 ns (3) | 192 ns (4) | 188 ns (8) | 187 ns (7) | 290 ns (14) | 737 ns (7) | 409 ns (10) | 181 ns (12) | 189 ns (6) | 184 ns (6) |
| memory | 360 MiB (0) | 446 MiB (0) | 399 MiB (1) | 264 MiB (0) | 295 MiB (0) | 295 MiB (0) | 544 MiB (0) | 446 MiB (0) | 399 MiB (1) | 264 MiB (0) | 295 MiB (0) | 295 MiB (0) |

