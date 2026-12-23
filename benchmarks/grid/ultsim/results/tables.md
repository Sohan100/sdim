Times are in ms unless marked: median of all processes (fastest to slowest, n = processes).

### T2 one Pauli string, 1 thread

Paper up to 1e8 qubits, here up to 3e5 qubits (Python-side circuit objects of 2e8 gates).

| Size | Call | Kind | sdim | sdim-avx2 | sdim-symbols | sdim-batched | stim | ultsim | sdim against |
|---:|---|---|---:|---:|---:|---:|---:|---:|---|
| 100 | one string | new | - | - | 0.859 (0.814 to 0.99, n=10) | - | 0.0925 (0.0886 to 0.141, n=10) | 0.0636 (0.0544 to 0.0723, n=10) |  |
| 100 | one string | prepared | - | - | 0.041 (0.0403 to 0.0417, n=10) | - | 0.0489 (0.0487 to 0.0491, n=10) | 0.0104 (0.0104 to 0.0107, n=10) |  |
| 300 | one string | new | - | - | 1.27 (1.21 to 1.49, n=10) | - | 0.325 (0.299 to 0.369, n=10) | 0.086 (0.0776 to 0.121, n=10) |  |
| 300 | one string | prepared | - | - | 0.0673 (0.0668 to 0.0702, n=10) | - | 0.16 (0.159 to 0.161, n=10) | 0.0189 (0.0187 to 0.0197, n=10) |  |
| 1000 | one string | new | - | - | 2.16 (2.06 to 2.26, n=10) | - | 1.03 (0.984 to 1.09, n=10) | 0.161 (0.149 to 0.193, n=10) |  |
| 1000 | one string | prepared | - | - | 0.171 (0.17 to 0.174, n=10) | - | 0.609 (0.607 to 0.61, n=10) | 0.0506 (0.0499 to 0.0515, n=10) |  |
| 3000 | one string | new | - | - | 4.86 (4.8 to 5.12, n=10) | - | 3.05 (2.95 to 3.16, n=10) | 0.293 (0.273 to 0.316, n=10) |  |
| 3000 | one string | prepared | - | - | 0.456 (0.454 to 0.458, n=10) | - | 1.95 (1.94 to 1.96, n=10) | 0.169 (0.168 to 0.171, n=10) |  |
| 10000 | one string | new | - | - | 14.5 (14.2 to 14.9, n=10) | - | 10 (9.84 to 10.4, n=10) | 0.789 (0.748 to 0.872, n=10) |  |
| 10000 | one string | prepared | - | - | 1.53 (1.52 to 1.54, n=10) | - | 6.79 (6.58 to 6.95, n=10) | 0.601 (0.597 to 0.605, n=10) |  |
| 30000 | one string | new | - | - | 42.6 (42.1 to 44, n=10) | - | 30 (29.4 to 31.1, n=10) | 2.2 (2.12 to 2.3, n=10) |  |
| 30000 | one string | prepared | - | - | 4.8 (4.79 to 4.88, n=10) | - | 22.9 (21 to 23.7, n=10) | 1.78 (1.76 to 1.81, n=10) |  |
| 100000 | one string | new | - | - | 126 (122 to 128, n=10) | - | 95.5 (93.7 to 97.5, n=10) | 7.12 (6.98 to 7.38, n=10) |  |
| 100000 | one string | prepared | - | - | 15.6 (15.5 to 15.8, n=10) | - | 95.1 (94.3 to 96.4, n=10) | 6.03 (5.9 to 6.55, n=10) |  |
| 300000 | one string | new | - | - | 423 (416 to 431, n=10) | - | 303 (298 to 309, n=10) | 21.5 (21.2 to 22, n=10) |  |
| 300000 | one string | prepared | - | - | 55.9 (52.7 to 58.8, n=10) | - | 303 (293 to 305, n=10) | 21.5 (21.2 to 21.9, n=10) |  |

### T3 gates alone, 1 thread

Paper up to 1.2e6 qubits, here up to 20,000 qubits (time of five runs of four tools).

| Size | Call | Kind | sdim | sdim-avx2 | sdim-symbols | sdim-batched | stim | ultsim | sdim against |
|---:|---|---|---:|---:|---:|---:|---:|---:|---|
| 100 | gates alone | new | 0.891 (0.855 to 0.997, n=10) | 0.919 (0.809 to 0.966, n=10) | 0.979 (0.94 to 1, n=10) | 0.361 (0.349 to 0.409, n=10) | 0.0743 (0.0718 to 0.108, n=10) | 0.0868 (0.0821 to 0.097, n=10) | sdim vs stim: loss 11.99x; sdim vs ultsim: loss 10.26x |
| 100 | gates alone | prepared | 0.147 (0.146 to 0.148, n=10) | 0.147 (0.146 to 0.15, n=10) | 0.112 (0.112 to 0.113, n=10) | 0.143 (0.142 to 0.157, n=10) | 0.045 (0.0447 to 0.0454, n=10) | 0.0229 (0.0226 to 0.0235, n=10) | sdim vs stim: loss 3.26x; sdim vs ultsim: loss 6.41x |
| 300 | gates alone | new | 1.9 (1.8 to 1.98, n=10) | 1.88 (1.73 to 2.03, n=10) | 2.33 (2.22 to 2.4, n=10) | 0.916 (0.899 to 0.955, n=10) | 0.188 (0.183 to 0.228, n=10) | 0.172 (0.147 to 0.196, n=10) | sdim vs stim: loss 10.09x; sdim vs ultsim: loss 11.06x |
| 300 | gates alone | prepared | 0.599 (0.593 to 0.603, n=10) | 0.594 (0.59 to 0.598, n=10) | 1.12 (1.11 to 1.14, n=10) | 0.591 (0.586 to 0.594, n=10) | 0.149 (0.149 to 0.15, n=10) | 0.0758 (0.0751 to 0.0772, n=10) | sdim vs stim: loss 4.01x; sdim vs ultsim: loss 7.91x |
| 1000 | gates alone | new | 4.54 (4.34 to 4.74, n=10) | 4.48 (4.29 to 4.63, n=10) | 15.6 (14.8 to 16.2, n=10) | 3.68 (3.64 to 3.78, n=10) | 0.87 (0.813 to 0.916, n=10) | 0.475 (0.443 to 0.543, n=10) | sdim vs stim: loss 5.22x; sdim vs ultsim: loss 9.56x |
| 1000 | gates alone | prepared | 2.61 (2.59 to 2.63, n=10) | 2.6 (2.59 to 2.63, n=10) | 10.7 (10.4 to 11.3, n=10) | 2.6 (2.59 to 2.6, n=10) | 0.673 (0.667 to 0.678, n=10) | 0.292 (0.291 to 0.296, n=10) | sdim vs stim: loss 3.87x; sdim vs ultsim: loss 8.93x |
| 3000 | gates alone | new | 26.5 (25.8 to 29.3, n=10) | 27.2 (24.8 to 29.7, n=10) | 158 (148 to 167, n=10) | 16.3 (16 to 20.1, n=10) | 7.86 (7.53 to 8.61, n=10) | 4.08 (3.9 to 4.26, n=10) | sdim vs stim: loss 3.37x; sdim vs ultsim: loss 6.49x |
| 3000 | gates alone | prepared | 15.2 (14.5 to 15.7, n=10) | 14.9 (14.6 to 15.8, n=10) | 143 (132 to 150, n=10) | 13.7 (13.7 to 13.8, n=10) | 5.33 (5.2 to 5.43, n=10) | 2.75 (2.55 to 2.82, n=10) | sdim vs stim: loss 2.85x; sdim vs ultsim: loss 5.53x |
| 10000 | gates alone | new | 170 (162 to 191, n=10) | 171 (161 to 192, n=10) | 1.9 s (1.87 s to 1.95 s, n=10) | 119 (115 to 143, n=10) | 80.4 (73.4 to 86.9, n=10) | 52 (50.9 to 54.6, n=10) | sdim vs stim: loss 2.11x; sdim vs ultsim: loss 3.27x |
| 10000 | gates alone | prepared | 143 (137 to 149, n=10) | 144 (136 to 157, n=10) | 1.86 s (1.83 s to 1.9 s, n=10) | 118 (115 to 124, n=10) | 76.7 (73.1 to 83.8, n=10) | 34.9 (34.1 to 36.7, n=10) | sdim vs stim: loss 1.86x; sdim vs ultsim: loss 4.09x |
| 20000 | gates alone | new | - | - | - | - | 396 (386 to 414, n=10) | 303 (269 to 309, n=10) |  |
| 20000 | gates alone | prepared | - | - | - | - | 398 (389 to 412, n=10) | 309 (291 to 317, n=10) |  |

### T4 every qubit measured, 1 thread

Paper up to 5e5 qubits, here up to 10,000 qubits (time of five runs of four tools).

| Size | Call | Kind | sdim | sdim-avx2 | sdim-symbols | sdim-batched | stim | ultsim | sdim against |
|---:|---|---|---:|---:|---:|---:|---:|---:|---|
| 100 | one shot | new | 1.09 (0.986 to 1.15, n=10) | 1.05 (0.987 to 1.11, n=10) | 0.635 (0.571 to 0.703, n=10) | 0.569 (0.529 to 0.59, n=10) | 0.161 (0.157 to 0.197, n=10) | 0.201 (0.197 to 0.222, n=10) | sdim vs stim: loss 6.74x; sdim vs ultsim: loss 5.40x |
| 100 | one shot | prepared | 0.3 (0.299 to 0.303, n=10) | 0.301 (0.299 to 0.304, n=10) | 0.251 (0.25 to 0.254, n=10) | 0.295 (0.293 to 0.299, n=10) | 0.12 (0.12 to 0.121, n=10) | 0.0854 (0.0841 to 0.0862, n=10) | sdim vs stim: loss 2.49x; sdim vs ultsim: loss 3.52x |
| 100 | 1,000 shots | new | 3.28 (3.22 to 3.36, n=10) | 3.32 (3.28 to 3.4, n=10) | 0.681 (0.609 to 0.708, n=10) | 2.44 (2.4 to 2.48, n=10) | 0.851 (0.805 to 1.07, n=10) | 5.09 (4.92 to 5.37, n=10) | sdim vs stim: loss 3.85x; sdim vs ultsim: win 0.64x |
| 100 | 1,000 shots | prepared | 0.487 (0.48 to 0.492, n=10) | 0.504 (0.497 to 0.525, n=10) | 0.0218 (0.0216 to 0.0219, n=10) | 0.493 (0.484 to 0.501, n=10) | 0.23 (0.227 to 0.233, n=10) | 0.0296 (0.0293 to 0.0304, n=10) | sdim vs stim: loss 2.12x; sdim vs ultsim: loss 16.45x |
| 300 | one shot | new | 3 (2.8 to 3.11, n=10) | 2.95 (2.86 to 3.91, n=10) | 2.45 (2.38 to 2.99, n=10) | 2.24 (2.22 to 2.3, n=10) | 1.05 (1.03 to 1.09, n=10) | 0.892 (0.868 to 0.935, n=10) | sdim vs stim: loss 2.87x; sdim vs ultsim: loss 3.36x |
| 300 | one shot | prepared | 1.93 (1.92 to 1.94, n=10) | 1.93 (1.93 to 2.29, n=10) | 1.83 (1.83 to 1.9, n=10) | 1.92 (1.92 to 1.93, n=10) | 0.98 (0.978 to 0.982, n=10) | 0.753 (0.748 to 0.771, n=10) | sdim vs stim: loss 1.97x; sdim vs ultsim: loss 2.56x |
| 300 | 1,000 shots | new | 8.07 (7.89 to 8.28, n=10) | 8.12 (7.95 to 8.33, n=10) | 2.53 (2.49 to 3.06, n=10) | 6.78 (6.72 to 6.99, n=10) | 2.53 (2.46 to 2.63, n=10) | 6.01 (5.83 to 6.4, n=10) | sdim vs stim: loss 3.19x; sdim vs ultsim: loss 1.34x |
| 300 | 1,000 shots | prepared | 1.21 (1.2 to 1.21, n=10) | 1.26 (1.26 to 1.27, n=10) | 0.0591 (0.0584 to 0.0602, n=10) | 1.21 (1.2 to 1.24, n=10) | 0.734 (0.731 to 0.738, n=10) | 0.0538 (0.0531 to 0.0543, n=10) | sdim vs stim: loss 1.64x; sdim vs ultsim: loss 22.41x |
| 1000 | one shot | new | 25.7 (25.2 to 30.2, n=10) | 25.7 (25.4 to 32.5, n=10) | 20.4 (20.3 to 20.5, n=10) | 24 (23.9 to 24.3, n=10) | 14.1 (14 to 14.3, n=10) | 7.96 (7.92 to 8.41, n=10) | sdim vs stim: loss 1.81x; sdim vs ultsim: loss 3.22x |
| 1000 | one shot | prepared | 24 (23.8 to 27.5, n=10) | 24.1 (23.9 to 24.3, n=10) | 19 (18.9 to 19.1, n=10) | 23.6 (23.5 to 23.6, n=10) | 13.9 (13.9 to 14, n=10) | 7.61 (7.61 to 8.1, n=10) | sdim vs stim: loss 1.73x; sdim vs ultsim: loss 3.16x |
| 1000 | 1,000 shots | new | 58.1 (55.6 to 63.1, n=10) | 58 (56 to 59.2, n=10) | 20.6 (20.5 to 20.9, n=10) | 55.6 (55.1 to 56.7, n=10) | 18.2 (18.1 to 20.4, n=10) | 14.3 (14.2 to 14.4, n=10) | sdim vs stim: loss 3.19x; sdim vs ultsim: loss 4.07x |
| 1000 | 1,000 shots | prepared | 3.69 (3.65 to 3.74, n=10) | 3.85 (3.83 to 3.88, n=10) | 0.173 (0.172 to 0.174, n=10) | 3.73 (3.7 to 3.76, n=10) | 2.47 (2.46 to 2.48, n=10) | 0.13 (0.129 to 0.131, n=10) | sdim vs stim: loss 1.49x; sdim vs ultsim: loss 28.41x |
| 3000 | one shot | new | 417 (412 to 435, n=10) | 423 (414 to 443, n=10) | 207 (206 to 209, n=10) | 406 (404 to 407, n=10) | 350 (343 to 384, n=10) | 78.2 (77.8 to 78.8, n=10) | sdim vs stim: loss 1.19x; sdim vs ultsim: loss 5.34x |
| 3000 | one shot | prepared | 415 (413 to 430, n=10) | 420 (412 to 443, n=10) | 203 (202 to 203, n=10) | 405 (404 to 406, n=10) | 347 (341 to 380, n=10) | 76.7 (76.5 to 77.4, n=10) | sdim vs stim: loss 1.20x; sdim vs ultsim: loss 5.42x |
| 3000 | 1,000 shots | new | 599 (582 to 610, n=10) | 598 (583 to 614, n=10) | 208 (206 to 214, n=10) | 594 (578 to 602, n=10) | 356 (340 to 364, n=10) | 94.3 (93.5 to 99.8, n=10) | sdim vs stim: loss 1.68x; sdim vs ultsim: loss 6.34x |
| 3000 | 1,000 shots | prepared | 573 (557 to 579, n=10) | 573 (557 to 577, n=10) | 0.546 (0.544 to 0.55, n=10) | 565 (553 to 656, n=10) | 7.09 (7.02 to 7.11, n=10) | 0.537 (0.512 to 0.552, n=10) | sdim vs stim: loss 80.79x; sdim vs ultsim: loss 1065.75x |
| 6000 | one shot | new | 3.64 s (3.57 s to 3.77 s, n=10) | 3.61 s (3.57 s to 3.78 s, n=10) | 1.27 s (1.25 s to 1.32 s, n=10) | 3.58 s (3.49 s to 3.72 s, n=10) | 2.52 s (2.49 s to 2.56 s, n=10) | 542 (529 to 580, n=10) | sdim vs stim: loss 1.44x; sdim vs ultsim: loss 6.71x |
| 6000 | one shot | prepared | 3.63 s (3.56 s to 3.71 s, n=10) | 3.61 s (3.56 s to 3.67 s, n=10) | 1.26 s (1.25 s to 1.29 s, n=10) | 3.59 s (3.5 s to 4.01 s, n=10) | 2.51 s (2.49 s to 2.54 s, n=10) | 542 (524 to 573, n=10) | sdim vs stim: loss 1.44x; sdim vs ultsim: loss 6.69x |
| 10000 | one shot | new | 18.3 s (17.9 s to 20.4 s, n=10) | 18.3 s (16.8 s to 20.2 s, n=10) | 5.67 s (4.99 s to 6.04 s, n=10) | 16.5 s (15.9 s to 17.4 s, n=10) | 12.8 s (11.1 s to 15.4 s, n=10) | 2.19 s (2.16 s to 2.24 s, n=10) | sdim vs stim: loss 1.43x; sdim vs ultsim: loss 8.33x |
| 10000 | one shot | prepared | - | - | 5.83 s (5.07 s to 6.3 s, n=10) | - | - | 2.18 s (2.15 s to 2.24 s, n=10) |  |

### T5 1000 qubits measured, 1 thread

Paper up to 1.2e6 qubits, here up to 20,000 qubits (time of five runs of four tools).

| Size | Call | Kind | sdim | sdim-avx2 | sdim-symbols | sdim-batched | stim | ultsim | sdim against |
|---:|---|---|---:|---:|---:|---:|---:|---:|---|
| 3000 | one shot | new | 128 (121 to 134, n=10) | 129 (122 to 133, n=10) | 50.2 (49.7 to 50.8, n=10) | 110 (109 to 111, n=10) | 111 (106 to 120, n=10) | 19.2 (18.7 to 19.9, n=10) | sdim vs stim: loss 1.16x; sdim vs ultsim: loss 6.66x |
| 3000 | one shot | prepared | 117 (111 to 122, n=10) | 118 (113 to 121, n=10) | 47.1 (46.4 to 47.3, n=10) | 109 (109 to 110, n=10) | 108 (105 to 119, n=10) | 17.8 (17.3 to 18.7, n=10) | sdim vs stim: loss 1.09x; sdim vs ultsim: loss 6.59x |
| 10000 | one shot | new | 306 (266 to 330, n=10) | 301 (275 to 334, n=10) | 168 (144 to 184, n=10) | 258 (246 to 265, n=10) | 663 (619 to 751, n=10) | 92.2 (86.3 to 99.5, n=10) | sdim vs stim: win 0.46x; sdim vs ultsim: loss 3.31x |
| 10000 | one shot | prepared | 288 (266 to 331, n=10) | 297 (264 to 352, n=10) | 155 (141 to 171, n=10) | 256 (243 to 277, n=10) | 650 (606 to 684, n=10) | 74.7 (68.5 to 82.6, n=10) | sdim vs stim: win 0.44x; sdim vs ultsim: loss 3.85x |
| 20000 | one shot | new | 896 (846 to 1.04 s, n=10) | 891 (852 to 1.03 s, n=10) | 472 (433 to 519, n=10) | 820 (806 to 846, n=10) | 2.21 s (1.92 s to 2.91 s, n=10) | 527 (432 to 568, n=10) | sdim vs stim: win 0.41x; sdim vs ultsim: loss 1.70x |
| 20000 | one shot | prepared | 873 (825 to 1.05 s, n=10) | 898 (855 to 1.05 s, n=10) | 451 (426 to 529, n=10) | 816 (798 to 847, n=10) | 2.28 s (1.9 s to 2.52 s, n=10) | 503 (452 to 565, n=10) | sdim vs stim: win 0.38x; sdim vs ultsim: loss 1.74x |

### T6 scrambled state, 1 thread

Paper up to 5e5 qubits, here up to 6,000 qubits (time of five runs of four tools).

| Size | Call | Kind | sdim | sdim-avx2 | sdim-symbols | sdim-batched | stim | ultsim | sdim against |
|---:|---|---|---:|---:|---:|---:|---:|---:|---|
| 300 | one shot | new | 13.1 (12.8 to 13.6, n=10) | 13.1 (12.8 to 13.5, n=10) | 7.79 (7.69 to 7.85, n=10) | 11.4 (11.3 to 11.5, n=10) | 2.98 (2.94 to 2.99, n=10) | 2.69 (2.63 to 4.05, n=10) | sdim vs stim: loss 4.41x; sdim vs ultsim: loss 4.87x |
| 300 | one shot | prepared | 10.2 (10.2 to 10.3, n=10) | 10.2 (10.2 to 10.2, n=10) | 4.73 (4.71 to 4.74, n=10) | 10.2 (10.2 to 10.2, n=10) | 2.8 (2.79 to 2.8, n=10) | 2.48 (2.48 to 2.49, n=10) | sdim vs stim: loss 3.65x; sdim vs ultsim: loss 4.11x |
| 300 | 1,000 shots | new | 54.4 (52.1 to 56, n=10) | 54.1 (51.2 to 56.8, n=10) | 7.93 (7.69 to 8, n=10) | 44.6 (44.1 to 46.1, n=10) | 9.75 (9.57 to 10, n=10) | 8.45 (8.35 to 8.51, n=10) | sdim vs stim: loss 5.57x; sdim vs ultsim: loss 6.44x |
| 300 | 1,000 shots | prepared | 8.91 (8.73 to 9.01, n=10) | 8.96 (8.82 to 9.39, n=10) | 0.0593 (0.0587 to 0.0599, n=10) | 8.77 (8.7 to 8.84, n=10) | 1.68 (1.67 to 1.69, n=10) | 0.054 (0.0529 to 0.0556, n=10) | sdim vs stim: loss 5.31x; sdim vs ultsim: loss 164.92x |
| 1000 | one shot | new | 138 (136 to 141, n=10) | 138 (137 to 141, n=10) | 58.6 (57.8 to 59.9, n=10) | 130 (129 to 131, n=10) | 26.4 (26.3 to 26.6, n=10) | 23.6 (23.5 to 23.7, n=10) | sdim vs stim: loss 5.21x; sdim vs ultsim: loss 5.84x |
| 1000 | one shot | prepared | 130 (128 to 132, n=10) | 131 (129 to 217, n=10) | 50 (49.6 to 50.2, n=10) | 129 (128 to 130, n=10) | 26.4 (26.4 to 26.5, n=10) | 23.3 (23.2 to 23.5, n=10) | sdim vs stim: loss 4.91x; sdim vs ultsim: loss 5.56x |
| 1000 | 1,000 shots | new | 174 (171 to 180, n=10) | 174 (169 to 182, n=10) | 58.8 (58.1 to 59.2, n=10) | 177 (175 to 181, n=10) | 46.1 (45.3 to 49, n=10) | 30.6 (30.2 to 31, n=10) | sdim vs stim: loss 3.79x; sdim vs ultsim: loss 5.71x |
| 1000 | 1,000 shots | prepared | 32 (30.9 to 34.6, n=10) | 32 (31.5 to 34.2, n=10) | 0.176 (0.175 to 0.177, n=10) | 33.9 (33.7 to 34.6, n=10) | 5.65 (5.64 to 5.68, n=10) | 0.132 (0.13 to 0.135, n=10) | sdim vs stim: loss 5.66x; sdim vs ultsim: loss 242.49x |
| 3000 | one shot | new | 2.57 s (2.53 s to 2.58 s, n=10) | 2.56 s (2.55 s to 2.57 s, n=10) | 703 (693 to 763, n=10) | 2.5 s (2.49 s to 2.52 s, n=10) | 558 (548 to 568, n=10) | 267 (265 to 268, n=10) | sdim vs stim: loss 4.60x; sdim vs ultsim: loss 9.63x |
| 3000 | one shot | prepared | 2.64 s (2.61 s to 2.65 s, n=10) | 2.64 s (2.62 s to 3.18 s, n=10) | 677 (668 to 734, n=10) | 2.49 s (2.48 s to 2.76 s, n=10) | 553 (539 to 562, n=10) | 266 (265 to 270, n=10) | sdim vs stim: loss 4.78x; sdim vs ultsim: loss 9.92x |
| 3000 | 1,000 shots | new | 2.73 s (2.7 s to 2.75 s, n=10) | 2.73 s (2.7 s to 2.88 s, n=10) | 708 (700 to 718, n=10) | 2.72 s (2.7 s to 3.41 s, n=10) | 593 (561 to 623, n=10) | 301 (297 to 306, n=10) | sdim vs stim: loss 4.60x; sdim vs ultsim: loss 9.08x |
| 3000 | 1,000 shots | prepared | 2.75 s (2.72 s to 2.92 s, n=10) | 2.76 s (2.72 s to 2.78 s, n=10) | 0.549 (0.545 to 0.554, n=10) | 2.71 s (2.7 s to 3.52 s, n=10) | 17.2 (16.9 to 17.4, n=10) | 0.521 (0.491 to 0.535, n=10) | sdim vs stim: loss 160.08x; sdim vs ultsim: loss 5275.56x |
| 6000 | one shot | new | 19.7 s (19.4 s to 20.9 s, n=10) | 20 s (19.4 s to 20.5 s, n=10) | 4.53 s (4.29 s to 4.69 s, n=10) | 19.5 s (18.8 s to 23.3 s, n=10) | 3.94 s (3.81 s to 4.11 s, n=10) | 1.68 s (1.64 s to 1.71 s, n=10) | sdim vs stim: loss 5.00x; sdim vs ultsim: loss 11.71x |
| 6000 | one shot | prepared | - | - | 4.56 s (4.21 s to 4.77 s, n=10) | - | 3.93 s (3.78 s to 4.32 s, n=10) | 1.68 s (1.65 s to 1.7 s, n=10) |  |

### T7 all generators, 1 thread

Paper up to 1.5e6 qubits, here up to 10,000 qubits (time of five runs of four tools).

| Size | Call | Kind | sdim | sdim-avx2 | sdim-symbols | sdim-batched | stim | ultsim | sdim against |
|---:|---|---|---:|---:|---:|---:|---:|---:|---|
| 100 | all n generators | new | 1.03 (0.971 to 1.17, n=10) | 1.02 (0.934 to 1.71, n=10) | 0.993 (0.969 to 1.04, n=10) | 0.492 (0.451 to 0.514, n=10) | 0.359 (0.347 to 0.382, n=10) | 0.0681 (0.0608 to 0.0866, n=10) | sdim vs stim: loss 2.86x; sdim vs ultsim: loss 15.09x |
| 100 | all n generators | prepared | 0.189 (0.187 to 0.192, n=10) | 0.19 (0.187 to 0.193, n=10) | 0.112 (0.112 to 0.113, n=10) | 0.184 (0.181 to 0.186, n=10) | 0.327 (0.324 to 0.332, n=10) | 0.0302 (0.0298 to 0.0311, n=10) | sdim vs stim: win 0.58x; sdim vs ultsim: loss 6.25x |
| 300 | all n generators | new | 3 (2.87 to 3.17, n=10) | 3.05 (2.93 to 3.19, n=10) | 2.32 (2.16 to 2.42, n=10) | 1.68 (1.65 to 1.72, n=10) | 1.97 (1.91 to 2.06, n=10) | 0.123 (0.114 to 0.143, n=10) | sdim vs stim: loss 1.52x; sdim vs ultsim: loss 24.44x |
| 300 | all n generators | prepared | 0.941 (0.908 to 0.975, n=10) | 0.978 (0.958 to 0.989, n=10) | 1.12 (1.1 to 1.14, n=10) | 1.17 (1.16 to 1.18, n=10) | 1.92 (1.89 to 1.94, n=10) | 0.0741 (0.0726 to 0.0748, n=10) | sdim vs stim: win 0.49x; sdim vs ultsim: loss 12.70x |
| 1000 | all n generators | new | 12.2 (11.8 to 12.9, n=10) | 12.3 (11.8 to 12.6, n=10) | 15.5 (14.8 to 16.8, n=10) | 10.3 (9.88 to 14.4, n=10) | 15 (14.8 to 15.9, n=10) | 0.354 (0.326 to 0.486, n=10) | sdim vs stim: win 0.81x; sdim vs ultsim: loss 34.52x |
| 1000 | all n generators | prepared | 5.53 (5.42 to 5.7, n=10) | 5.54 (5.39 to 5.7, n=10) | 11 (10.8 to 12.4, n=10) | 7.83 (7.68 to 7.95, n=10) | 14.7 (14.5 to 14.9, n=10) | 0.263 (0.259 to 0.268, n=10) | sdim vs stim: win 0.38x; sdim vs ultsim: loss 20.98x |
| 3000 | all n generators | new | 84.4 (79.8 to 91.8, n=10) | 84.2 (80.4 to 89.5, n=10) | 152 (146 to 157, n=10) | 70.4 (69.5 to 75.3, n=10) | 131 (128 to 139, n=10) | 1.87 (1.82 to 2.06, n=10) | sdim vs stim: win 0.65x; sdim vs ultsim: loss 45.08x |
| 3000 | all n generators | prepared | 76.6 (74.5 to 79.7, n=10) | 76.6 (74.5 to 84.1, n=10) | 143 (136 to 146, n=10) | 70 (69.6 to 73.8, n=10) | 127 (124 to 129, n=10) | 1.61 (1.59 to 1.63, n=10) | sdim vs stim: win 0.60x; sdim vs ultsim: loss 47.65x |
| 10000 | all n generators | new | 843 (816 to 866, n=10) | 848 (817 to 896, n=10) | 1.91 s (1.89 s to 1.93 s, n=10) | 742 (718 to 759, n=10) | 1.6 s (1.58 s to 1.64 s, n=10) | 34.1 (31.6 to 37.2, n=10) | sdim vs stim: win 0.53x; sdim vs ultsim: loss 24.72x |
| 10000 | all n generators | prepared | 786 (752 to 833, n=10) | 792 (760 to 833, n=10) | 1.89 s (1.86 s to 2.3 s, n=10) | 738 (727 to 811, n=10) | 1.59 s (1.58 s to 1.64 s, n=10) | 34.6 (33.3 to 38.9, n=10) | sdim vs stim: win 0.49x; sdim vs ultsim: loss 22.70x |

### T9 repetition code, 1 thread

Paper up to 1e6 qubits, here up to 5,999 qubits (time of five runs of four tools).

| Size | Call | Kind | sdim | sdim-avx2 | sdim-symbols | sdim-batched | stim | ultsim | sdim against |
|---:|---|---|---:|---:|---:|---:|---:|---:|---|
| 100 | one shot | new | 1.28 (1.23 to 1.39, n=10) | 1.3 (1.2 to 1.45, n=10) | 0.943 (0.918 to 0.989, n=10) | 0.719 (0.692 to 0.782, n=10) | 0.211 (0.202 to 0.258, n=10) | 0.441 (0.404 to 0.475, n=10) | sdim vs stim: loss 6.10x; sdim vs ultsim: loss 2.91x |
| 100 | one shot | prepared | 0.399 (0.392 to 0.425, n=10) | 0.399 (0.391 to 0.468, n=10) | 0.486 (0.481 to 0.487, n=10) | 0.387 (0.385 to 0.389, n=10) | 0.168 (0.165 to 0.185, n=10) | 0.139 (0.136 to 0.161, n=10) | sdim vs stim: loss 2.37x; sdim vs ultsim: loss 2.87x |
| 100 | 1,000 shots | new | 5.08 (4.97 to 5.17, n=10) | 5.06 (5.03 to 5.18, n=10) | 1.26 (1.19 to 1.36, n=10) | 4.04 (3.98 to 4.11, n=10) | 2.78 (2.73 to 2.81, n=10) | 5.42 (5.33 to 5.45, n=10) | sdim vs stim: loss 1.83x; sdim vs ultsim: win 0.94x |
| 100 | 1,000 shots | prepared | 1.21 (1.21 to 1.43, n=10) | 0.997 (0.991 to 1, n=10) | 0.179 (0.179 to 0.18, n=10) | 1.18 (1.17 to 1.22, n=10) | 2.01 (1.99 to 2.02, n=10) | 0.133 (0.13 to 0.137, n=10) | sdim vs stim: win 0.60x; sdim vs ultsim: loss 9.12x |
| 1000 | one shot | new | 36.6 (35.6 to 38, n=10) | 36.4 (35 to 37.5, n=10) | 25.6 (25.3 to 25.9, n=10) | 33.3 (32.5 to 34, n=10) | 11.4 (11.2 to 11.8, n=10) | 12.6 (12.2 to 13.4, n=10) | sdim vs stim: loss 3.20x; sdim vs ultsim: loss 2.90x |
| 1000 | one shot | prepared | 34 (33.2 to 35.3, n=10) | 33.8 (33.4 to 34.8, n=10) | 22.7 (22.5 to 22.9, n=10) | 32 (31.8 to 32.4, n=10) | 10.8 (10.6 to 11, n=10) | 9.87 (9.73 to 9.95, n=10) | sdim vs stim: loss 3.15x; sdim vs ultsim: loss 3.44x |
| 1000 | 1,000 shots | new | 128 (126 to 130, n=10) | 127 (124 to 129, n=10) | 29.4 (29.1 to 29.6, n=10) | 125 (124 to 130, n=10) | 32.8 (32.7 to 33.4, n=10) | 24.1 (23.3 to 31.7, n=10) | sdim vs stim: loss 3.90x; sdim vs ultsim: loss 5.31x |
| 1000 | 1,000 shots | prepared | 11 (10.9 to 11.6, n=10) | 8.74 (8.67 to 8.92, n=10) | 2.65 (2.64 to 2.66, n=10) | 11.6 (11.1 to 12.5, n=10) | 21 (20.8 to 21.1, n=10) | 3.35 (3.33 to 3.36, n=10) | sdim vs stim: win 0.52x; sdim vs ultsim: loss 3.27x |
| 3000 | one shot | new | 878 (849 to 901, n=10) | 865 (841 to 905, n=10) | 203 (202 to 205, n=10) | 874 (838 to 1.02 s, n=10) | 107 (106 to 110, n=10) | 108 (105 to 111, n=10) | sdim vs stim: loss 8.17x; sdim vs ultsim: loss 8.15x |
| 3000 | one shot | prepared | 872 (849 to 888, n=10) | 870 (839 to 898, n=10) | 199 (198 to 199, n=10) | 855 (826 to 1.13 s, n=10) | 105 (103 to 108, n=10) | 96.5 (95.2 to 98.4, n=10) | sdim vs stim: loss 8.32x; sdim vs ultsim: loss 9.03x |
| 3000 | 1,000 shots | new | 1.42 s (1.42 s to 1.43 s, n=10) | 1.43 s (1.41 s to 1.44 s, n=10) | 219 (217 to 221, n=10) | 1.45 s (1.41 s to 1.5 s, n=10) | 155 (154 to 157, n=10) | 164 (162 to 171, n=10) | sdim vs stim: loss 9.16x; sdim vs ultsim: loss 8.68x |
| 3000 | 1,000 shots | prepared | 1.43 s (1.42 s to 1.44 s, n=10) | 1.43 s (1.41 s to 1.43 s, n=10) | 15.8 (14.8 to 17.5, n=10) | 1.44 s (1.41 s to 2.04 s, n=10) | 63 (62.3 to 64.4, n=10) | 19.8 (19.5 to 19.9, n=10) | sdim vs stim: loss 22.67x; sdim vs ultsim: loss 72.14x |

### T10 surface code, 1 thread

Paper up to d = 301, here up to d = 41 (time of five runs of four tools).

| Size | Call | Kind | sdim | sdim-avx2 | sdim-symbols | sdim-batched | stim | ultsim | sdim against |
|---:|---|---|---:|---:|---:|---:|---:|---:|---|
| 5 | one shot | new | 0.703 (0.637 to 0.783, n=10) | 0.709 (0.628 to 0.935, n=10) | 0.333 (0.314 to 0.378, n=10) | 0.276 (0.264 to 0.324, n=10) | 0.0649 (0.0628 to 0.0963, n=10) | 0.166 (0.15 to 0.206, n=10) | sdim vs stim: loss 10.83x; sdim vs ultsim: loss 4.23x |
| 5 | one shot | prepared | 0.0747 (0.0732 to 0.0758, n=10) | 0.0744 (0.0726 to 0.0792, n=10) | 0.0742 (0.0731 to 0.0758, n=10) | 0.0717 (0.0714 to 0.0723, n=10) | 0.0313 (0.0305 to 0.0321, n=10) | 0.0161 (0.0157 to 0.0165, n=10) | sdim vs stim: loss 2.39x; sdim vs ultsim: loss 4.65x |
| 5 | 1,000 shots | new | 1.95 (1.86 to 2.02, n=10) | 1.97 (1.89 to 2.14, n=10) | 0.408 (0.342 to 0.434, n=10) | 1.23 (1.18 to 1.26, n=10) | 0.691 (0.641 to 0.737, n=10) | 4.88 (4.6 to 5.03, n=10) | sdim vs stim: loss 2.82x; sdim vs ultsim: win 0.40x |
| 5 | 1,000 shots | prepared | 0.337 (0.335 to 0.357, n=10) | 0.355 (0.352 to 0.366, n=10) | 0.0257 (0.0257 to 0.026, n=10) | 0.337 (0.334 to 0.345, n=10) | 0.261 (0.26 to 0.262, n=10) | 0.036 (0.0356 to 0.0365, n=10) | sdim vs stim: loss 1.29x; sdim vs ultsim: loss 9.36x |
| 5 | 100 x 1,000 shots | new | 149 (147 to 157, n=10) | 150 (147 to 152, n=10) | 3.04 (2.97 to 3.07, n=10) | 149 (148 to 150, n=10) | 26.8 (26.7 to 27.1, n=10) | 8.75 (8.7 to 8.8, n=10) | sdim vs stim: loss 5.55x; sdim vs ultsim: loss 17.00x |
| 5 | 100 x 1,000 shots | prepared | 35.6 (35.3 to 36, n=10) | 37 (36.6 to 37.6, n=10) | 2.64 (2.63 to 2.65, n=10) | 35.5 (35.4 to 36.2, n=10) | 26.3 (26.2 to 26.5, n=10) | 3.73 (3.68 to 3.76, n=10) | sdim vs stim: loss 1.35x; sdim vs ultsim: loss 9.54x |
| 9 | one shot | new | 1.37 (1.28 to 1.55, n=10) | 1.36 (1.31 to 1.76, n=10) | 0.793 (0.727 to 0.823, n=10) | 0.72 (0.68 to 0.77, n=10) | 0.209 (0.207 to 0.285, n=10) | 0.371 (0.341 to 0.438, n=10) | sdim vs stim: loss 6.57x; sdim vs ultsim: loss 3.70x |
| 9 | one shot | prepared | 0.385 (0.379 to 0.397, n=10) | 0.391 (0.383 to 0.4, n=10) | 0.271 (0.27 to 0.275, n=10) | 0.365 (0.36 to 0.371, n=10) | 0.171 (0.169 to 0.174, n=10) | 0.0805 (0.0797 to 0.0815, n=10) | sdim vs stim: loss 2.25x; sdim vs ultsim: loss 4.79x |
| 9 | 1,000 shots | new | 5.18 (4.77 to 5.26, n=10) | 5.3 (4.92 to 5.48, n=10) | 1.04 (1.02 to 1.11, n=10) | 4.21 (4.18 to 4.31, n=10) | 2.21 (2.14 to 2.26, n=10) | 5.06 (4.77 to 5.19, n=10) | sdim vs stim: loss 2.35x; sdim vs ultsim: tie 1.02x |
| 9 | 1,000 shots | prepared | 1.58 (1.56 to 1.59, n=10) | 1.54 (1.54 to 1.55, n=10) | 0.131 (0.13 to 0.131, n=10) | 1.51 (1.5 to 1.52, n=10) | 1.5 (1.5 to 1.51, n=10) | 0.103 (0.101 to 0.108, n=10) | sdim vs stim: loss 1.06x; sdim vs ultsim: loss 15.36x |
| 9 | 100 x 1,000 shots | new | 269 (265 to 272, n=10) | 271 (267 to 273, n=10) | 14.8 (14.7 to 15.2, n=10) | 267 (261 to 273, n=10) | 153 (152 to 154, n=10) | 17.7 (17.5 to 18.3, n=10) | sdim vs stim: loss 1.76x; sdim vs ultsim: loss 15.20x |
| 9 | 100 x 1,000 shots | prepared | 153 (150 to 155, n=10) | 154 (153 to 154, n=10) | 13.6 (13.5 to 13.7, n=10) | 150 (148 to 186, n=10) | 152 (152 to 152, n=10) | 12.1 (11.9 to 12.8, n=10) | sdim vs stim: tie 1.01x; sdim vs ultsim: loss 12.68x |
| 15 | one shot | new | 4.12 (3.94 to 4.72, n=10) | 4.13 (3.99 to 4.32, n=10) | 2.54 (2.43 to 2.64, n=10) | 2.84 (2.8 to 2.86, n=10) | 1.14 (1.08 to 1.29, n=10) | 1.2 (1.11 to 1.39, n=10) | sdim vs stim: loss 3.62x; sdim vs ultsim: loss 3.43x |
| 15 | one shot | prepared | 2.08 (2.05 to 2.16, n=10) | 2.11 (2.07 to 2.18, n=10) | 1.21 (1.21 to 1.22, n=10) | 2.03 (2.03 to 2.05, n=10) | 1.03 (1.02 to 1.07, n=10) | 0.418 (0.412 to 0.425, n=10) | sdim vs stim: loss 2.01x; sdim vs ultsim: loss 4.97x |
| 15 | 1,000 shots | new | 24.7 (24.2 to 25.6, n=10) | 25 (24.4 to 26.2, n=10) | 3.59 (3.51 to 3.73, n=10) | 24.1 (23.5 to 24.8, n=10) | 9.38 (9.35 to 9.57, n=10) | 7.12 (6.66 to 7.48, n=10) | sdim vs stim: loss 2.63x; sdim vs ultsim: loss 3.47x |
| 15 | 1,000 shots | prepared | 6.43 (6.12 to 6.47, n=10) | 6.28 (6.25 to 6.39, n=10) | 0.591 (0.589 to 0.594, n=10) | 6.31 (6.08 to 6.48, n=10) | 7.3 (7.29 to 7.32, n=10) | 0.669 (0.648 to 0.679, n=10) | sdim vs stim: win 0.88x; sdim vs ultsim: loss 9.61x |
| 15 | 100 x 1,000 shots | new | 766 (756 to 785, n=10) | 779 (755 to 789, n=10) | 63.8 (63.5 to 64, n=10) | 773 (747 to 866, n=10) | 735 (733 to 737, n=10) | 76.2 (75.2 to 77.5, n=10) | sdim vs stim: loss 1.04x; sdim vs ultsim: loss 10.06x |
| 15 | 100 x 1,000 shots | prepared | 630 (621 to 637, n=10) | 637 (627 to 652, n=10) | 60 (59.9 to 60.2, n=10) | 627 (615 to 656, n=10) | 732 (731 to 733, n=10) | 68.6 (67.6 to 69.2, n=10) | sdim vs stim: win 0.86x; sdim vs ultsim: loss 9.19x |
| 25 | one shot | new | 18.5 (17.5 to 21.3, n=10) | 18.1 (17.9 to 19.3, n=10) | 10.7 (10.2 to 10.8, n=10) | 14.6 (14.4 to 15.2, n=10) | 7.61 (7.51 to 8.03, n=10) | 5.68 (5.62 to 6.25, n=10) | sdim vs stim: loss 2.43x; sdim vs ultsim: loss 3.25x |
| 25 | one shot | prepared | 11.9 (11.8 to 12.3, n=10) | 11.9 (11.8 to 12.1, n=10) | 5.8 (5.78 to 5.81, n=10) | 11.8 (11.7 to 11.9, n=10) | 7.12 (7.05 to 7.48, n=10) | 2.69 (2.67 to 2.72, n=10) | sdim vs stim: loss 1.68x; sdim vs ultsim: loss 4.44x |
| 25 | 1,000 shots | new | 114 (108 to 117, n=10) | 115 (110 to 121, n=10) | 15.3 (14.7 to 15.8, n=10) | 118 (116 to 121, n=10) | 41 (40.5 to 41.5, n=10) | 17.4 (15.5 to 18.4, n=10) | sdim vs stim: loss 2.78x; sdim vs ultsim: loss 6.53x |
| 25 | 1,000 shots | prepared | 32.5 (28.8 to 33.7, n=10) | 31.3 (28.3 to 32.6, n=10) | 2.57 (2.57 to 2.58, n=10) | 33.7 (32.5 to 34.5, n=10) | 31.2 (31.1 to 31.5, n=10) | 2.78 (2.76 to 2.8, n=10) | sdim vs stim: unclear 1.04x; sdim vs ultsim: loss 11.70x |
| 25 | 100 x 1,000 shots | new | 3.19 s (3.03 s to 3.57 s, n=10) | 3.24 s (3 s to 3.45 s, n=10) | 275 (272 to 293, n=10) | 3.58 s (3.52 s to 3.66 s, n=10) | 3.1 s (3.09 s to 3.14 s, n=10) | 272 (267 to 297, n=10) | sdim vs stim: unclear 1.03x; sdim vs ultsim: loss 11.70x |
| 25 | 100 x 1,000 shots | prepared | 2.94 s (2.82 s to 3.29 s, n=10) | 2.95 s (2.8 s to 3.19 s, n=10) | 259 (257 to 300, n=10) | 3.36 s (3.28 s to 3.91 s, n=10) | 3.09 s (3.07 s to 3.12 s, n=10) | 255 (252 to 281, n=10) | sdim vs stim: win 0.95x; sdim vs ultsim: loss 11.55x |
| 41 | one shot | new | 165 (160 to 179, n=10) | 164 (155 to 176, n=10) | 56.4 (51.2 to 58.4, n=10) | 136 (135 to 137, n=10) | 103 (100 to 109, n=10) | 68.8 (66.3 to 70.7, n=10) | sdim vs stim: loss 1.61x; sdim vs ultsim: loss 2.40x |
| 41 | one shot | prepared | 146 (142 to 156, n=10) | 144 (139 to 154, n=10) | 36.3 (34.5 to 37.6, n=10) | 129 (127 to 132, n=10) | 103 (99.8 to 109, n=10) | 55.7 (54 to 57.5, n=10) | sdim vs stim: loss 1.41x; sdim vs ultsim: loss 2.62x |
| 41 | 1,000 shots | new | 443 (435 to 450, n=10) | 449 (440 to 460, n=10) | 72.7 (71.8 to 76.3, n=10) | 463 (449 to 473, n=10) | 233 (230 to 242, n=10) | 115 (108 to 123, n=10) | sdim vs stim: loss 1.90x; sdim vs ultsim: loss 3.84x |
| 41 | 1,000 shots | prepared | 440 (437 to 445, n=10) | 440 (433 to 447, n=10) | 15.3 (14 to 16.5, n=10) | 458 (448 to 464, n=10) | 131 (129 to 135, n=10) | 14.5 (14.1 to 15.9, n=10) | sdim vs stim: loss 3.35x; sdim vs ultsim: loss 30.45x |
| 41 | 100 x 1,000 shots | new | 44.8 s (44.1 s to 47.3 s, n=4) | 44.5 s (44 s to 48.2 s, n=4) | 1.97 s (1.85 s to 2.19 s, n=10) | 45.9 s (45.9 s to 47.6 s, n=3) | 13.3 s (13.1 s to 13.5 s, n=10) | 1.9 s (1.84 s to 2.25 s, n=10) | sdim vs stim: loss 3.38x; sdim vs ultsim: loss 23.58x |
| 41 | 100 x 1,000 shots | prepared | - | - | 1.91 s (1.7 s to 2.37 s, n=10) | - | - | 1.83 s (1.72 s to 2.42 s, n=10) |  |

### T11 Stim paper random circuits, 1 thread

Paper up to n = 30,000, here up to n = 1,000 (circuit text of 3e7 gates).

| Size | Call | Kind | sdim | sdim-avx2 | sdim-symbols | sdim-batched | stim | ultsim | sdim against |
|---:|---|---|---:|---:|---:|---:|---:|---:|---|
| 300 | one shot | new | 56 (54.9 to 58.1, n=10) | 56.3 (55.2 to 58.2, n=10) | 60.6 (59.9 to 63.4, n=10) | 52.4 (52.2 to 57.3, n=10) | 56.2 (55.5 to 57.2, n=10) | 17 (16.7 to 17.3, n=10) | sdim vs stim: tie 1.00x; sdim vs ultsim: loss 3.30x |
| 300 | one shot | prepared | 53.6 (52.4 to 54.6, n=10) | 53.4 (52.7 to 55.5, n=10) | 56 (55.8 to 56.6, n=10) | 50.5 (49.9 to 52.5, n=10) | 56.2 (55.5 to 58, n=10) | 16.7 (16.4 to 17.1, n=10) | sdim vs stim: win 0.96x; sdim vs ultsim: loss 3.22x |
| 1000 | one shot | new | 2.6 s (2.55 s to 2.75 s, n=10) | 2.61 s (2.57 s to 2.69 s, n=10) | 2.01 s (2.01 s to 2.07 s, n=10) | 2.33 s (2.33 s to 2.34 s, n=10) | 2.14 s (2.09 s to 2.23 s, n=10) | 387 (384 to 392, n=10) | sdim vs stim: loss 1.22x; sdim vs ultsim: loss 6.71x |
| 1000 | one shot | prepared | 2.35 s (2.3 s to 2.41 s, n=10) | 2.34 s (2.3 s to 2.41 s, n=10) | 1.96 s (1.96 s to 2.01 s, n=10) | 2.32 s (2.31 s to 2.34 s, n=10) | 2.14 s (2.11 s to 2.18 s, n=10) | 388 (384 to 396, n=10) | sdim vs stim: loss 1.10x; sdim vs ultsim: loss 6.06x |

### T13 largest runs, 1 thread

Paper up to 1e11 qubits, 1e6-qubit states, here up to 1e6-qubit string, 4e6 gates (a 1e6-qubit state needs 500 GB).

| Size | Call | Kind | sdim | sdim-avx2 | sdim-symbols | sdim-batched | stim | ultsim | sdim against |
|---:|---|---|---:|---:|---:|---:|---:|---:|---|
| 1000000 | one string | new | - | - | 415 (402 to 452, n=10) | - | 206 (198 to 216, n=10) | 32.6 (31.8 to 33.3, n=10) |  |
| 1000000 | one string | prepared | - | - | 178 (166 to 195, n=10) | - | 204 (199 to 210, n=10) | 32.6 (32.1 to 33.5, n=10) |  |

### T2 one Pauli string, 4 threads

Paper up to 1e8 qubits, here up to 3e5 qubits (Python-side circuit objects of 2e8 gates).

| Size | Call | Kind | sdim | sdim-avx2 | sdim-symbols | sdim-batched | stim | ultsim | sdim against |
|---:|---|---|---:|---:|---:|---:|---:|---:|---|
| 100 | one string | new | - | - | - | - | 0.075 (0.0737 to 0.0789, n=10) | 0.0496 (0.0478 to 0.0765, n=10) |  |
| 100 | one string | prepared | - | - | - | - | 0.049 (0.0485 to 0.0492, n=10) | 0.0105 (0.0104 to 0.0108, n=10) |  |
| 300 | one string | new | - | - | - | - | 0.266 (0.26 to 0.297, n=10) | 0.0596 (0.0585 to 0.105, n=10) |  |
| 300 | one string | prepared | - | - | - | - | 0.16 (0.159 to 0.16, n=10) | 0.0189 (0.0188 to 0.0193, n=10) |  |
| 1000 | one string | new | - | - | - | - | 0.807 (0.745 to 0.845, n=10) | 0.103 (0.101 to 0.166, n=10) |  |
| 1000 | one string | prepared | - | - | - | - | 0.61 (0.604 to 0.612, n=10) | 0.0504 (0.0499 to 0.0512, n=10) |  |
| 3000 | one string | new | - | - | - | - | 2.21 (2.14 to 2.47, n=10) | 0.214 (0.209 to 0.254, n=10) |  |
| 3000 | one string | prepared | - | - | - | - | 1.93 (1.92 to 2.01, n=10) | 0.168 (0.167 to 0.17, n=10) |  |
| 10000 | one string | new | - | - | - | - | 7.18 (7.07 to 7.79, n=10) | 0.649 (0.608 to 0.687, n=10) |  |
| 10000 | one string | prepared | - | - | - | - | 6.46 (6.43 to 6.47, n=10) | 0.595 (0.592 to 0.601, n=10) |  |
| 30000 | one string | new | - | - | - | - | 23.2 (22.2 to 25.2, n=10) | 2.02 (1.88 to 2.17, n=10) |  |
| 30000 | one string | prepared | - | - | - | - | 19.4 (19.3 to 19.4, n=10) | 1.76 (1.76 to 1.78, n=10) |  |
| 100000 | one string | new | - | - | - | - | 79.6 (78.9 to 82.1, n=10) | 6.99 (6.91 to 7.11, n=10) |  |
| 100000 | one string | prepared | - | - | - | - | 76.3 (74.9 to 77.9, n=10) | 5.84 (5.82 to 5.92, n=10) |  |
| 300000 | one string | new | - | - | - | - | 256 (253 to 259, n=10) | 20.9 (20.7 to 21.3, n=10) |  |
| 300000 | one string | prepared | - | - | - | - | 256 (254 to 261, n=10) | 17.7 (17.5 to 19.3, n=10) |  |

### T3 gates alone, 4 threads

Paper up to 1.2e6 qubits, here up to 20,000 qubits (time of five runs of four tools).

| Size | Call | Kind | sdim | sdim-avx2 | sdim-symbols | sdim-batched | stim | ultsim | sdim against |
|---:|---|---|---:|---:|---:|---:|---:|---:|---|
| 100 | gates alone | new | 0.767 (0.734 to 0.809, n=10) | 0.781 (0.723 to 0.796, n=10) | - | - | 0.0645 (0.0634 to 0.0689, n=10) | 0.0652 (0.0627 to 0.0843, n=10) | sdim vs stim: loss 11.89x; sdim vs ultsim: loss 11.78x |
| 100 | gates alone | prepared | 0.146 (0.145 to 0.152, n=10) | 0.146 (0.146 to 0.147, n=10) | - | - | 0.0451 (0.0448 to 0.0454, n=10) | 0.0229 (0.0227 to 0.023, n=10) | sdim vs stim: loss 3.23x; sdim vs ultsim: loss 6.36x |
| 300 | gates alone | new | 1.56 (1.52 to 1.64, n=10) | 1.56 (1.5 to 1.65, n=10) | - | - | 0.174 (0.17 to 0.216, n=10) | 0.121 (0.119 to 0.141, n=10) | sdim vs stim: loss 8.93x; sdim vs ultsim: loss 12.83x |
| 300 | gates alone | prepared | 0.59 (0.586 to 0.594, n=10) | 0.59 (0.586 to 0.594, n=10) | - | - | 0.148 (0.147 to 0.15, n=10) | 0.0748 (0.0746 to 0.0757, n=10) | sdim vs stim: loss 3.97x; sdim vs ultsim: loss 7.89x |
| 1000 | gates alone | new | 3.97 (3.85 to 4.07, n=10) | 3.92 (3.8 to 4.11, n=10) | - | - | 0.751 (0.717 to 0.779, n=10) | 0.373 (0.339 to 0.405, n=10) | sdim vs stim: loss 5.28x; sdim vs ultsim: loss 10.64x |
| 1000 | gates alone | prepared | 2.58 (2.57 to 2.6, n=10) | 2.58 (2.57 to 2.64, n=10) | - | - | 0.67 (0.666 to 0.673, n=10) | 0.29 (0.289 to 0.292, n=10) | sdim vs stim: loss 3.85x; sdim vs ultsim: loss 8.91x |
| 3000 | gates alone | new | 22.2 (21.1 to 23.5, n=10) | 21.7 (20.4 to 23.6, n=10) | - | - | 6.06 (5.49 to 6.37, n=10) | 3.09 (2.88 to 3.87, n=10) | sdim vs stim: loss 3.67x; sdim vs ultsim: loss 7.18x |
| 3000 | gates alone | prepared | 13.6 (13.4 to 14.2, n=10) | 13.4 (13.3 to 14, n=10) | - | - | 5.06 (4.98 to 5.14, n=10) | 2.54 (2.52 to 2.78, n=10) | sdim vs stim: loss 2.68x; sdim vs ultsim: loss 5.33x |
| 10000 | gates alone | new | 140 (134 to 142, n=10) | 136 (132 to 146, n=10) | - | - | 60.9 (58.2 to 63.3, n=10) | 33 (32.2 to 45, n=10) | sdim vs stim: loss 2.29x; sdim vs ultsim: loss 4.24x |
| 10000 | gates alone | prepared | 120 (115 to 123, n=10) | 117 (111 to 127, n=10) | - | - | 54.2 (51.8 to 56.9, n=10) | 24.6 (24.1 to 28.7, n=10) | sdim vs stim: loss 2.21x; sdim vs ultsim: loss 4.86x |
| 20000 | gates alone | new | - | - | - | - | 290 (278 to 301, n=10) | 124 (121 to 133, n=10) |  |
| 20000 | gates alone | prepared | - | - | - | - | 286 (280 to 301, n=10) | 118 (116 to 122, n=10) |  |

### T4 every qubit measured, 4 threads

Paper up to 5e5 qubits, here up to 10,000 qubits (time of five runs of four tools).

| Size | Call | Kind | sdim | sdim-avx2 | sdim-symbols | sdim-batched | stim | ultsim | sdim against |
|---:|---|---|---:|---:|---:|---:|---:|---:|---|
| 100 | one shot | new | 0.979 (0.934 to 1, n=10) | 0.978 (0.934 to 1.06, n=10) | - | - | 0.17 (0.156 to 0.19, n=10) | 0.184 (0.182 to 0.199, n=10) | sdim vs stim: loss 5.77x; sdim vs ultsim: loss 5.33x |
| 100 | one shot | prepared | 0.299 (0.297 to 0.301, n=10) | 0.299 (0.298 to 0.301, n=10) | - | - | 0.12 (0.12 to 0.121, n=10) | 0.0846 (0.0836 to 0.102, n=10) | sdim vs stim: loss 2.49x; sdim vs ultsim: loss 3.54x |
| 100 | 1,000 shots | new | 3.26 (3.23 to 3.33, n=10) | 3.29 (3.26 to 3.37, n=10) | - | - | 0.805 (0.766 to 0.825, n=10) | 5.45 (5.31 to 5.5, n=10) | sdim vs stim: loss 4.06x; sdim vs ultsim: win 0.60x |
| 100 | 1,000 shots | prepared | 0.487 (0.484 to 0.497, n=10) | 0.499 (0.493 to 0.512, n=10) | - | - | 0.228 (0.226 to 0.231, n=10) | 0.0297 (0.0289 to 0.0304, n=10) | sdim vs stim: loss 2.14x; sdim vs ultsim: loss 16.43x |
| 300 | one shot | new | 2.71 (2.63 to 2.76, n=10) | 2.69 (2.65 to 2.78, n=10) | - | - | 1.03 (1.02 to 1.06, n=10) | 1.15 (1.11 to 1.18, n=10) | sdim vs stim: loss 2.64x; sdim vs ultsim: loss 2.37x |
| 300 | one shot | prepared | 1.91 (1.91 to 1.92, n=10) | 1.92 (1.91 to 1.92, n=10) | - | - | 0.978 (0.977 to 0.98, n=10) | 0.554 (0.549 to 0.56, n=10) | sdim vs stim: loss 1.96x; sdim vs ultsim: loss 3.45x |
| 300 | 1,000 shots | new | 12.1 (12 to 12.3, n=10) | 12.3 (12.2 to 12.4, n=10) | - | - | 2.45 (2.42 to 2.51, n=10) | 6.62 (6.54 to 18.3, n=10) | sdim vs stim: loss 4.96x; sdim vs ultsim: loss 1.83x |
| 300 | 1,000 shots | prepared | 1.21 (1.2 to 1.22, n=10) | 1.26 (1.25 to 1.28, n=10) | - | - | 0.731 (0.727 to 0.736, n=10) | 0.0536 (0.0534 to 0.0549, n=10) | sdim vs stim: loss 1.65x; sdim vs ultsim: loss 22.54x |
| 1000 | one shot | new | 24.8 (24.7 to 24.9, n=10) | 24.8 (24.7 to 25, n=10) | - | - | 13.9 (13.8 to 14.2, n=10) | 3.19 (3.16 to 3.26, n=10) | sdim vs stim: loss 1.78x; sdim vs ultsim: loss 7.77x |
| 1000 | one shot | prepared | 23.4 (23.3 to 23.5, n=10) | 23.4 (23.4 to 23.5, n=10) | - | - | 13.8 (13.8 to 13.8, n=10) | 2.94 (2.93 to 2.95, n=10) | sdim vs stim: loss 1.69x; sdim vs ultsim: loss 7.97x |
| 1000 | 1,000 shots | new | 55.9 (54.8 to 57.6, n=10) | 56.1 (55.5 to 58.3, n=10) | - | - | 18 (17.8 to 18.2, n=10) | 8.78 (8.46 to 9.11, n=10) | sdim vs stim: loss 3.11x; sdim vs ultsim: loss 6.37x |
| 1000 | 1,000 shots | prepared | 3.72 (3.69 to 3.78, n=10) | 3.84 (3.83 to 3.88, n=10) | - | - | 2.46 (2.45 to 2.47, n=10) | 0.13 (0.129 to 0.131, n=10) | sdim vs stim: loss 1.51x; sdim vs ultsim: loss 28.67x |
| 3000 | one shot | new | 413 (408 to 438, n=10) | 410 (409 to 437, n=10) | - | - | 343 (340 to 384, n=10) | 25.8 (25.7 to 26.1, n=10) | sdim vs stim: loss 1.21x; sdim vs ultsim: loss 16.02x |
| 3000 | one shot | prepared | 412 (407 to 437, n=10) | 409 (408 to 436, n=10) | - | - | 342 (340 to 383, n=10) | 24.8 (24.7 to 25.2, n=10) | sdim vs stim: loss 1.20x; sdim vs ultsim: loss 16.62x |
| 3000 | 1,000 shots | new | 588 (575 to 617, n=10) | 592 (581 to 616, n=10) | - | - | 356 (348 to 381, n=10) | 36.5 (35.7 to 39.9, n=10) | sdim vs stim: loss 1.65x; sdim vs ultsim: loss 16.09x |
| 3000 | 1,000 shots | prepared | 561 (556 to 584, n=10) | 566 (559 to 587, n=10) | - | - | 7.07 (7.01 to 7.25, n=10) | 0.519 (0.489 to 0.554, n=10) | sdim vs stim: loss 79.34x; sdim vs ultsim: loss 1080.78x |
| 6000 | one shot | new | 3.6 s (3.5 s to 3.72 s, n=10) | 3.58 s (3.5 s to 3.73 s, n=10) | - | - | 2.6 s (2.46 s to 4.48 s, n=10) | 153 (152 to 155, n=10) | sdim vs stim: loss 1.39x; sdim vs ultsim: loss 23.48x |
| 6000 | one shot | prepared | 3.59 s (3.49 s to 3.71 s, n=10) | 3.57 s (3.5 s to 3.71 s, n=10) | - | - | 2.59 s (2.47 s to 2.78 s, n=10) | 150 (149 to 152, n=10) | sdim vs stim: loss 1.39x; sdim vs ultsim: loss 23.93x |
| 10000 | one shot | new | 15.9 s (15.7 s to 16.7 s, n=10) | 16 s (15.7 s to 16.7 s, n=10) | - | - | 10.6 s (10.4 s to 11.9 s, n=10) | 508 (502 to 525, n=10) | sdim vs stim: loss 1.50x; sdim vs ultsim: loss 31.34x |
| 10000 | one shot | prepared | - | - | - | - | - | 501 (498 to 520, n=10) |  |

### T5 1000 qubits measured, 4 threads

Paper up to 1.2e6 qubits, here up to 20,000 qubits (time of five runs of four tools).

| Size | Call | Kind | sdim | sdim-avx2 | sdim-symbols | sdim-batched | stim | ultsim | sdim against |
|---:|---|---|---:|---:|---:|---:|---:|---:|---|
| 3000 | one shot | new | 117 (113 to 124, n=10) | 114 (113 to 118, n=10) | - | - | 107 (103 to 116, n=10) | 7.63 (7.5 to 8.07, n=10) | sdim vs stim: loss 1.10x; sdim vs ultsim: loss 15.29x |
| 3000 | one shot | prepared | 110 (106 to 114, n=10) | 107 (106 to 111, n=10) | - | - | 106 (102 to 116, n=10) | 7.3 (7.28 to 7.77, n=10) | sdim vs stim: unclear 1.03x; sdim vs ultsim: loss 15.00x |
| 10000 | one shot | new | 228 (222 to 241, n=10) | 229 (220 to 243, n=10) | - | - | 562 (536 to 612, n=10) | 39.3 (37.4 to 42.7, n=10) | sdim vs stim: win 0.41x; sdim vs ultsim: loss 5.81x |
| 10000 | one shot | prepared | 225 (213 to 236, n=10) | 223 (214 to 245, n=10) | - | - | 556 (539 to 605, n=10) | 33.2 (31.9 to 34.5, n=10) | sdim vs stim: win 0.40x; sdim vs ultsim: loss 6.76x |
| 20000 | one shot | new | 690 (653 to 714, n=10) | 674 (647 to 730, n=10) | - | - | 1.51 s (1.46 s to 1.59 s, n=10) | 164 (157 to 168, n=10) | sdim vs stim: win 0.46x; sdim vs ultsim: loss 4.22x |
| 20000 | one shot | prepared | 692 (647 to 730, n=10) | 688 (659 to 729, n=10) | - | - | 1.47 s (1.44 s to 1.56 s, n=10) | 157 (146 to 158, n=10) | sdim vs stim: win 0.47x; sdim vs ultsim: loss 4.41x |

### T6 scrambled state, 4 threads

Paper up to 5e5 qubits, here up to 6,000 qubits (time of five runs of four tools).

| Size | Call | Kind | sdim | sdim-avx2 | sdim-symbols | sdim-batched | stim | ultsim | sdim against |
|---:|---|---|---:|---:|---:|---:|---:|---:|---|
| 300 | one shot | new | 12.1 (11.8 to 12.5, n=10) | 12 (11.9 to 12.2, n=10) | - | - | 2.9 (2.85 to 2.97, n=10) | 2.15 (2.1 to 2.32, n=10) | sdim vs stim: loss 4.16x; sdim vs ultsim: loss 5.60x |
| 300 | one shot | prepared | 10.1 (10.1 to 10.2, n=10) | 10.1 (10.1 to 10.2, n=10) | - | - | 2.79 (2.78 to 2.79, n=10) | 1.97 (1.96 to 1.97, n=10) | sdim vs stim: loss 3.63x; sdim vs ultsim: loss 5.15x |
| 300 | 1,000 shots | new | 48.7 (47.3 to 49.5, n=10) | 48.8 (46.5 to 49.6, n=10) | - | - | 8.87 (8.66 to 9.23, n=10) | 6.8 (6.71 to 7.08, n=10) | sdim vs stim: loss 5.49x; sdim vs ultsim: loss 7.16x |
| 300 | 1,000 shots | prepared | 8.65 (8.6 to 8.88, n=10) | 8.78 (8.69 to 9, n=10) | - | - | 1.7 (1.67 to 1.71, n=10) | 0.0543 (0.0541 to 0.0546, n=10) | sdim vs stim: loss 5.10x; sdim vs ultsim: loss 159.23x |
| 1000 | one shot | new | 126 (126 to 127, n=10) | 127 (126 to 127, n=10) | - | - | 25.7 (25.5 to 25.9, n=10) | 9.43 (9.35 to 9.63, n=10) | sdim vs stim: loss 4.92x; sdim vs ultsim: loss 13.40x |
| 1000 | one shot | prepared | 122 (122 to 122, n=10) | 122 (122 to 123, n=10) | - | - | 25.5 (25.4 to 25.5, n=10) | 9.22 (9.21 to 9.26, n=10) | sdim vs stim: loss 4.78x; sdim vs ultsim: loss 13.22x |
| 1000 | 1,000 shots | new | 169 (168 to 171, n=10) | 170 (168 to 171, n=10) | - | - | 44.8 (43.6 to 45.8, n=10) | 14.9 (14.6 to 15.5, n=10) | sdim vs stim: loss 3.77x; sdim vs ultsim: loss 11.38x |
| 1000 | 1,000 shots | prepared | 30.4 (30 to 31.1, n=10) | 30.4 (29.9 to 30.8, n=10) | - | - | 5.63 (5.6 to 5.69, n=10) | 0.132 (0.131 to 0.134, n=10) | sdim vs stim: loss 5.40x; sdim vs ultsim: loss 230.94x |
| 3000 | one shot | new | 2.51 s (2.5 s to 2.55 s, n=10) | 2.52 s (2.48 s to 2.55 s, n=10) | - | - | 542 (525 to 555, n=10) | 91.7 (90.2 to 92.6, n=10) | sdim vs stim: loss 4.64x; sdim vs ultsim: loss 27.42x |
| 3000 | one shot | prepared | 2.57 s (2.55 s to 2.6 s, n=10) | 2.58 s (2.53 s to 2.61 s, n=10) | - | - | 542 (522 to 554, n=10) | 90.6 (89.3 to 91.8, n=10) | sdim vs stim: loss 4.75x; sdim vs ultsim: loss 28.37x |
| 3000 | 1,000 shots | new | 2.73 s (2.7 s to 2.77 s, n=10) | 2.74 s (2.71 s to 2.78 s, n=10) | - | - | 572 (563 to 625, n=10) | 105 (103 to 110, n=10) | sdim vs stim: loss 4.78x; sdim vs ultsim: loss 26.00x |
| 3000 | 1,000 shots | prepared | 2.73 s (2.71 s to 2.77 s, n=10) | 2.75 s (2.72 s to 2.78 s, n=10) | - | - | 17 (16.9 to 17.3, n=10) | 0.506 (0.485 to 0.536, n=10) | sdim vs stim: loss 160.70x; sdim vs ultsim: loss 5408.17x |
| 6000 | one shot | new | 19.1 s (18.9 s to 20.5 s, n=10) | 19.1 s (18.9 s to 19.7 s, n=10) | - | - | 4.02 s (3.8 s to 4.26 s, n=10) | 508 (502 to 519, n=10) | sdim vs stim: loss 4.76x; sdim vs ultsim: loss 37.66x |
| 6000 | one shot | prepared | - | - | - | - | 4.03 s (3.78 s to 4.25 s, n=10) | 506 (499 to 517, n=10) |  |

### T7 all generators, 4 threads

Paper up to 1.5e6 qubits, here up to 10,000 qubits (time of five runs of four tools).

| Size | Call | Kind | sdim | sdim-avx2 | sdim-symbols | sdim-batched | stim | ultsim | sdim against |
|---:|---|---|---:|---:|---:|---:|---:|---:|---|
| 100 | all n generators | new | 0.874 (0.826 to 0.929, n=10) | 0.871 (0.842 to 0.906, n=10) | - | - | 0.347 (0.34 to 0.381, n=10) | 0.056 (0.0541 to 0.0606, n=10) | sdim vs stim: loss 2.52x; sdim vs ultsim: loss 15.62x |
| 100 | all n generators | prepared | 0.186 (0.185 to 0.187, n=10) | 0.186 (0.185 to 0.188, n=10) | - | - | 0.321 (0.32 to 0.322, n=10) | 0.0303 (0.0298 to 0.0306, n=10) | sdim vs stim: win 0.58x; sdim vs ultsim: loss 6.15x |
| 300 | all n generators | new | 2.22 (2.13 to 2.4, n=10) | 2.25 (2.12 to 2.39, n=10) | - | - | 1.94 (1.91 to 1.97, n=10) | 0.0963 (0.0917 to 0.117, n=10) | sdim vs stim: loss 1.14x; sdim vs ultsim: loss 23.03x |
| 300 | all n generators | prepared | 0.902 (0.898 to 0.907, n=10) | 0.918 (0.902 to 0.931, n=10) | - | - | 1.9 (1.89 to 1.91, n=10) | 0.0726 (0.0723 to 0.0731, n=10) | sdim vs stim: win 0.47x; sdim vs ultsim: loss 12.42x |
| 1000 | all n generators | new | 9.66 (8.37 to 11, n=10) | 8.97 (8.31 to 11.1, n=10) | - | - | 14.6 (14.5 to 14.7, n=10) | 0.273 (0.268 to 0.297, n=10) | sdim vs stim: win 0.66x; sdim vs ultsim: loss 35.37x |
| 1000 | all n generators | prepared | 5.32 (5.3 to 5.34, n=10) | 5.33 (5.29 to 5.36, n=10) | - | - | 14.5 (14.5 to 14.6, n=10) | 0.257 (0.256 to 0.261, n=10) | sdim vs stim: win 0.37x; sdim vs ultsim: loss 20.70x |
| 3000 | all n generators | new | 74.2 (73.2 to 83.4, n=10) | 74.5 (73.8 to 81.4, n=10) | - | - | 126 (125 to 130, n=10) | 4.84 (4.14 to 5.19, n=10) | sdim vs stim: win 0.59x; sdim vs ultsim: loss 15.34x |
| 3000 | all n generators | prepared | 67 (65.2 to 68.7, n=10) | 67.2 (66.1 to 67.7, n=10) | - | - | 124 (123 to 125, n=10) | 6.18 (5.49 to 6.26, n=10) | sdim vs stim: win 0.54x; sdim vs ultsim: loss 10.83x |
| 10000 | all n generators | new | 749 (714 to 778, n=10) | 741 (709 to 777, n=10) | - | - | 1.39 s (1.37 s to 1.41 s, n=10) | 45.8 (42.7 to 50.2, n=10) | sdim vs stim: win 0.54x; sdim vs ultsim: loss 16.34x |
| 10000 | all n generators | prepared | 716 (703 to 726, n=10) | 712 (702 to 715, n=10) | - | - | 1.39 s (1.37 s to 1.42 s, n=10) | 48.1 (47.3 to 50, n=10) | sdim vs stim: win 0.52x; sdim vs ultsim: loss 14.89x |

### T9 repetition code, 4 threads

Paper up to 1e6 qubits, here up to 5,999 qubits (time of five runs of four tools).

| Size | Call | Kind | sdim | sdim-avx2 | sdim-symbols | sdim-batched | stim | ultsim | sdim against |
|---:|---|---|---:|---:|---:|---:|---:|---:|---|
| 100 | one shot | new | 1.13 (1.09 to 1.18, n=10) | 1.13 (1.08 to 1.18, n=10) | - | - | 0.196 (0.192 to 0.237, n=10) | 0.375 (0.356 to 0.398, n=10) | sdim vs stim: loss 5.77x; sdim vs ultsim: loss 3.02x |
| 100 | one shot | prepared | 0.398 (0.39 to 0.406, n=10) | 0.399 (0.395 to 0.409, n=10) | - | - | 0.165 (0.164 to 0.165, n=10) | 0.136 (0.136 to 0.137, n=10) | sdim vs stim: loss 2.42x; sdim vs ultsim: loss 2.92x |
| 100 | 1,000 shots | new | 6.05 (5.68 to 6.24, n=10) | 6.12 (5.81 to 6.3, n=10) | - | - | 2.75 (2.69 to 2.8, n=10) | 5.93 (5.72 to 6.08, n=10) | sdim vs stim: loss 2.20x; sdim vs ultsim: tie 1.02x |
| 100 | 1,000 shots | prepared | 1.21 (0.947 to 1.25, n=10) | 0.997 (0.98 to 1, n=10) | - | - | 2 (1.99 to 2.02, n=10) | 0.132 (0.13 to 0.138, n=10) | sdim vs stim: win 0.61x; sdim vs ultsim: loss 9.18x |
| 1000 | one shot | new | 32.6 (32.2 to 33, n=10) | 32.4 (32 to 33.2, n=10) | - | - | 10.4 (10.3 to 10.5, n=10) | 5.75 (5.51 to 6.09, n=10) | sdim vs stim: loss 3.13x; sdim vs ultsim: loss 5.67x |
| 1000 | one shot | prepared | 30.6 (30.5 to 30.9, n=10) | 30.7 (30.5 to 30.8, n=10) | - | - | 10.2 (10.1 to 10.3, n=10) | 3.92 (3.85 to 4.2, n=10) | sdim vs stim: loss 2.99x; sdim vs ultsim: loss 7.79x |
| 1000 | 1,000 shots | new | 124 (122 to 126, n=10) | 124 (123 to 128, n=10) | - | - | 32.1 (31.8 to 32.4, n=10) | 13.7 (13.2 to 14.6, n=10) | sdim vs stim: loss 3.86x; sdim vs ultsim: loss 9.08x |
| 1000 | 1,000 shots | prepared | 10.7 (10.5 to 10.9, n=10) | 8.6 (8.52 to 8.71, n=10) | - | - | 20.7 (20.5 to 20.8, n=10) | 1.12 (1.1 to 1.15, n=10) | sdim vs stim: win 0.52x; sdim vs ultsim: loss 9.53x |
| 3000 | one shot | new | 866 (841 to 918, n=10) | 838 (833 to 897, n=10) | - | - | 93.6 (92.7 to 95.6, n=10) | 43.3 (42.5 to 44.1, n=10) | sdim vs stim: loss 9.25x; sdim vs ultsim: loss 20.00x |
| 3000 | one shot | prepared | 860 (836 to 1.05 s, n=10) | 834 (829 to 890, n=10) | - | - | 92.6 (92.2 to 94.1, n=10) | 36.7 (36.6 to 37.4, n=10) | sdim vs stim: loss 9.29x; sdim vs ultsim: loss 23.42x |
| 3000 | 1,000 shots | new | 1.42 s (1.37 s to 1.47 s, n=10) | 1.41 s (1.37 s to 1.43 s, n=10) | - | - | 154 (153 to 156, n=10) | 75.1 (72.6 to 82.3, n=10) | sdim vs stim: loss 9.18x; sdim vs ultsim: loss 18.86x |
| 3000 | 1,000 shots | prepared | 1.41 s (1.38 s to 1.46 s, n=10) | 1.38 s (1.37 s to 1.45 s, n=10) | - | - | 63.3 (62.6 to 63.8, n=10) | 4.98 (4.89 to 5.04, n=10) | sdim vs stim: loss 22.26x; sdim vs ultsim: loss 282.50x |

### T10 surface code, 4 threads

Paper up to d = 301, here up to d = 41 (time of five runs of four tools).

| Size | Call | Kind | sdim | sdim-avx2 | sdim-symbols | sdim-batched | stim | ultsim | sdim against |
|---:|---|---|---:|---:|---:|---:|---:|---:|---|
| 5 | one shot | new | 0.65 (0.602 to 0.71, n=10) | 0.655 (0.623 to 0.679, n=10) | - | - | 0.0577 (0.0531 to 0.1, n=10) | 0.138 (0.124 to 0.159, n=10) | sdim vs stim: loss 11.28x; sdim vs ultsim: loss 4.73x |
| 5 | one shot | prepared | 0.0719 (0.0715 to 0.0724, n=10) | 0.0718 (0.0716 to 0.0722, n=10) | - | - | 0.0306 (0.0305 to 0.0306, n=10) | 0.016 (0.0158 to 0.0163, n=10) | sdim vs stim: loss 2.35x; sdim vs ultsim: loss 4.51x |
| 5 | 1,000 shots | new | 2.02 (1.95 to 2.08, n=10) | 2.02 (1.96 to 2.09, n=10) | - | - | 0.674 (0.635 to 0.697, n=10) | 5.43 (5.34 to 5.83, n=10) | sdim vs stim: loss 2.99x; sdim vs ultsim: win 0.37x |
| 5 | 1,000 shots | prepared | 0.338 (0.335 to 0.343, n=10) | 0.355 (0.352 to 0.357, n=10) | - | - | 0.26 (0.259 to 0.261, n=10) | 0.0364 (0.0358 to 0.0368, n=10) | sdim vs stim: loss 1.30x; sdim vs ultsim: loss 9.28x |
| 5 | 100 x 1,000 shots | new | 146 (141 to 147, n=10) | 145 (141 to 147, n=10) | - | - | 26.7 (26.7 to 27.1, n=10) | 9.21 (9.02 to 9.35, n=10) | sdim vs stim: loss 5.46x; sdim vs ultsim: loss 15.85x |
| 5 | 100 x 1,000 shots | prepared | 35.4 (35.1 to 35.5, n=10) | 36.6 (36.4 to 37, n=10) | - | - | 26.3 (26.2 to 26.3, n=10) | 3.72 (3.71 to 3.76, n=10) | sdim vs stim: loss 1.35x; sdim vs ultsim: loss 9.52x |
| 9 | one shot | new | 1.14 (1.06 to 1.23, n=10) | 1.11 (1.07 to 1.15, n=10) | - | - | 0.198 (0.19 to 0.234, n=10) | 0.306 (0.282 to 0.339, n=10) | sdim vs stim: loss 5.75x; sdim vs ultsim: loss 3.72x |
| 9 | one shot | prepared | 0.363 (0.359 to 0.371, n=10) | 0.363 (0.359 to 0.368, n=10) | - | - | 0.166 (0.166 to 0.167, n=10) | 0.0789 (0.0786 to 0.0796, n=10) | sdim vs stim: loss 2.18x; sdim vs ultsim: loss 4.60x |
| 9 | 1,000 shots | new | 5.81 (5.68 to 6.05, n=10) | 5.85 (5.74 to 6.21, n=10) | - | - | 2.12 (2.1 to 2.19, n=10) | 5.51 (5.45 to 5.68, n=10) | sdim vs stim: loss 2.74x; sdim vs ultsim: loss 1.05x |
| 9 | 1,000 shots | prepared | 1.56 (1.48 to 1.59, n=10) | 1.53 (1.51 to 1.6, n=10) | - | - | 1.49 (1.48 to 1.5, n=10) | 0.101 (0.101 to 0.102, n=10) | sdim vs stim: loss 1.05x; sdim vs ultsim: loss 15.42x |
| 9 | 100 x 1,000 shots | new | 268 (261 to 274, n=10) | 267 (265 to 271, n=10) | - | - | 152 (152 to 153, n=10) | 17.8 (17.7 to 18.6, n=10) | sdim vs stim: loss 1.77x; sdim vs ultsim: loss 15.06x |
| 9 | 100 x 1,000 shots | prepared | 151 (148 to 154, n=10) | 152 (152 to 153, n=10) | - | - | 151 (151 to 151, n=10) | 11.5 (11.4 to 11.6, n=10) | sdim vs stim: tie 1.00x; sdim vs ultsim: loss 13.13x |
| 15 | one shot | new | 3.42 (3.3 to 3.62, n=10) | 3.45 (3.31 to 3.51, n=10) | - | - | 1.05 (1.04 to 1.09, n=10) | 7.88 (5.73 to 8.66, n=10) | sdim vs stim: loss 3.24x; sdim vs ultsim: win 0.43x |
| 15 | one shot | prepared | 2 (1.99 to 2.03, n=10) | 2.01 (2 to 2.02, n=10) | - | - | 1 (1 to 1.01, n=10) | 0.455 (0.403 to 0.463, n=10) | sdim vs stim: loss 1.99x; sdim vs ultsim: loss 4.40x |
| 15 | 1,000 shots | new | 25.6 (24.5 to 26.5, n=10) | 26 (24.7 to 27.2, n=10) | - | - | 9.19 (9.12 to 9.31, n=10) | 13.5 (10.6 to 14.6, n=10) | sdim vs stim: loss 2.79x; sdim vs ultsim: loss 1.89x |
| 15 | 1,000 shots | prepared | 6.39 (6.3 to 6.46, n=10) | 6.27 (6.2 to 6.28, n=10) | - | - | 7.25 (7.24 to 7.32, n=10) | 0.647 (0.628 to 0.679, n=10) | sdim vs stim: win 0.88x; sdim vs ultsim: loss 9.89x |
| 15 | 100 x 1,000 shots | new | 756 (743 to 772, n=10) | 759 (754 to 765, n=10) | - | - | 733 (729 to 735, n=10) | 82.6 (76.2 to 86.5, n=10) | sdim vs stim: unclear 1.03x; sdim vs ultsim: loss 9.15x |
| 15 | 100 x 1,000 shots | prepared | 624 (615 to 635, n=10) | 628 (622 to 631, n=10) | - | - | 729 (727 to 731, n=10) | 68.6 (63.9 to 71.6, n=10) | sdim vs stim: win 0.86x; sdim vs ultsim: loss 9.09x |
| 25 | one shot | new | 14.8 (14.3 to 16, n=10) | 14.8 (14.2 to 15.2, n=10) | - | - | 7.25 (7.2 to 7.36, n=10) | 5.2 (4.99 to 5.37, n=10) | sdim vs stim: loss 2.05x; sdim vs ultsim: loss 2.86x |
| 25 | one shot | prepared | 11.6 (11.5 to 11.7, n=10) | 11.6 (11.5 to 11.7, n=10) | - | - | 7.05 (7.04 to 7.08, n=10) | 2.76 (2.73 to 2.78, n=10) | sdim vs stim: loss 1.64x; sdim vs ultsim: loss 4.20x |
| 25 | 1,000 shots | new | 107 (105 to 115, n=10) | 111 (108 to 115, n=10) | - | - | 40.6 (39.5 to 41, n=10) | 13.4 (13 to 13.8, n=10) | sdim vs stim: loss 2.63x; sdim vs ultsim: loss 8.00x |
| 25 | 1,000 shots | prepared | 28.7 (28.2 to 29.3, n=10) | 27.8 (27.4 to 29.6, n=10) | - | - | 30.9 (30.7 to 31.2, n=10) | 0.8 (0.786 to 0.809, n=10) | sdim vs stim: win 0.93x; sdim vs ultsim: loss 35.91x |
| 25 | 100 x 1,000 shots | new | 3.2 s (3.11 s to 3.39 s, n=10) | 3.14 s (3.08 s to 3.43 s, n=10) | - | - | 3.11 s (3.1 s to 3.14 s, n=10) | 96.7 (95.4 to 99, n=10) | sdim vs stim: unclear 1.03x; sdim vs ultsim: loss 33.09x |
| 25 | 100 x 1,000 shots | prepared | 2.99 s (2.89 s to 3.47 s, n=10) | 2.92 s (2.8 s to 3 s, n=10) | - | - | 3.1 s (3.09 s to 3.12 s, n=10) | 81.6 (80.1 to 84.5, n=10) | sdim vs stim: unclear 0.96x; sdim vs ultsim: loss 36.59x |
| 41 | one shot | new | 135 (128 to 142, n=10) | 136 (128 to 144, n=10) | - | - | 97.8 (94.8 to 106, n=10) | 64.2 (62.2 to 65.5, n=10) | sdim vs stim: loss 1.38x; sdim vs ultsim: loss 2.10x |
| 41 | one shot | prepared | 123 (114 to 130, n=10) | 124 (115 to 132, n=10) | - | - | 95.8 (94.1 to 105, n=10) | 52.8 (51 to 53.6, n=10) | sdim vs stim: loss 1.29x; sdim vs ultsim: loss 2.34x |
| 41 | 1,000 shots | new | 458 (438 to 469, n=10) | 456 (446 to 470, n=10) | - | - | 236 (230 to 240, n=10) | 97.7 (96.1 to 103, n=10) | sdim vs stim: loss 1.94x; sdim vs ultsim: loss 4.69x |
| 41 | 1,000 shots | prepared | 447 (437 to 455, n=10) | 446 (438 to 452, n=10) | - | - | 134 (130 to 136, n=10) | 6.28 (6.17 to 7, n=10) | sdim vs stim: loss 3.34x; sdim vs ultsim: loss 71.25x |
| 41 | 100 x 1,000 shots | new | 45.2 s (45.1 s to 45.3 s, n=2) | 45.3 s (45.3 s to 45.3 s, n=2) | - | - | 13.5 s (13.3 s to 13.6 s, n=10) | 864 (831 to 888, n=10) | sdim vs stim: loss 3.34x; sdim vs ultsim: loss 52.30x |
| 41 | 100 x 1,000 shots | prepared | - | - | - | - | - | 775 (716 to 803, n=10) |  |

### T11 Stim paper random circuits, 4 threads

Paper up to n = 30,000, here up to n = 1,000 (circuit text of 3e7 gates).

| Size | Call | Kind | sdim | sdim-avx2 | sdim-symbols | sdim-batched | stim | ultsim | sdim against |
|---:|---|---|---:|---:|---:|---:|---:|---:|---|
| 300 | one shot | new | 52.6 (52.1 to 53.1, n=10) | 52.7 (52.1 to 53.3, n=10) | - | - | 55.8 (55.4 to 56.5, n=10) | 16.5 (16.4 to 16.9, n=10) | sdim vs stim: win 0.94x; sdim vs ultsim: loss 3.18x |
| 300 | one shot | prepared | 49.8 (49.4 to 50.3, n=10) | 49.7 (49.5 to 50.6, n=10) | - | - | 55.8 (55.6 to 56.5, n=10) | 16.2 (16.2 to 16.4, n=10) | sdim vs stim: win 0.89x; sdim vs ultsim: loss 3.07x |
| 1000 | one shot | new | 2.5 s (2.45 s to 2.52 s, n=10) | 2.49 s (2.46 s to 2.53 s, n=10) | - | - | 2.1 s (2.09 s to 2.13 s, n=10) | 168 (167 to 180, n=10) | sdim vs stim: loss 1.19x; sdim vs ultsim: loss 14.86x |
| 1000 | one shot | prepared | 2.29 s (2.29 s to 2.3 s, n=10) | 2.29 s (2.28 s to 2.29 s, n=10) | - | - | 2.1 s (2.08 s to 2.13 s, n=10) | 168 (166 to 179, n=10) | sdim vs stim: loss 1.09x; sdim vs ultsim: loss 13.61x |

### T13 largest runs, 4 threads

Paper up to 1e11 qubits, 1e6-qubit states, here up to 1e6-qubit string, 4e6 gates (a 1e6-qubit state needs 500 GB).

| Size | Call | Kind | sdim | sdim-avx2 | sdim-symbols | sdim-batched | stim | ultsim | sdim against |
|---:|---|---|---:|---:|---:|---:|---:|---:|---|
| 1000000 | one string | new | - | - | - | - | 173 (171 to 176, n=10) | 31.1 (30.9 to 31.5, n=10) |  |
| 1000000 | one string | prepared | - | - | - | - | 173 (172 to 176, n=10) | 30.9 (29.2 to 31.9, n=10) |  |

## sdim's losses, largest gap first

| sdim/other | Threads | Table | Size | Call | Kind | Other | sdim | other |
|---:|---:|---|---:|---|---|---|---:|---:|
| 5408.17 | 4 | T6 scrambled state | 3000 | 1,000 shots | prepared | ultsim | 2.73 s | 0.506 |
| 5275.56 | 1 | T6 scrambled state | 3000 | 1,000 shots | prepared | ultsim | 2.75 s | 0.521 |
| 1080.78 | 4 | T4 every qubit measured | 3000 | 1,000 shots | prepared | ultsim | 561 | 0.519 |
| 1065.75 | 1 | T4 every qubit measured | 3000 | 1,000 shots | prepared | ultsim | 573 | 0.537 |
| 282.50 | 4 | T9 repetition code | 3000 | 1,000 shots | prepared | ultsim | 1.41 s | 4.98 |
| 242.49 | 1 | T6 scrambled state | 1000 | 1,000 shots | prepared | ultsim | 32 | 0.132 |
| 230.94 | 4 | T6 scrambled state | 1000 | 1,000 shots | prepared | ultsim | 30.4 | 0.132 |
| 164.92 | 1 | T6 scrambled state | 300 | 1,000 shots | prepared | ultsim | 8.91 | 0.054 |
| 160.70 | 4 | T6 scrambled state | 3000 | 1,000 shots | prepared | stim | 2.73 s | 17 |
| 160.08 | 1 | T6 scrambled state | 3000 | 1,000 shots | prepared | stim | 2.75 s | 17.2 |
| 159.23 | 4 | T6 scrambled state | 300 | 1,000 shots | prepared | ultsim | 8.65 | 0.0543 |
| 80.79 | 1 | T4 every qubit measured | 3000 | 1,000 shots | prepared | stim | 573 | 7.09 |
| 79.34 | 4 | T4 every qubit measured | 3000 | 1,000 shots | prepared | stim | 561 | 7.07 |
| 72.14 | 1 | T9 repetition code | 3000 | 1,000 shots | prepared | ultsim | 1.43 s | 19.8 |
| 71.25 | 4 | T10 surface code | 41 | 1,000 shots | prepared | ultsim | 447 | 6.28 |
| 52.30 | 4 | T10 surface code | 41 | 100 x 1,000 shots | new | ultsim | 45.2 s | 864 |
| 47.65 | 1 | T7 all generators | 3000 | all n generators | prepared | ultsim | 76.6 | 1.61 |
| 45.08 | 1 | T7 all generators | 3000 | all n generators | new | ultsim | 84.4 | 1.87 |
| 37.66 | 4 | T6 scrambled state | 6000 | one shot | new | ultsim | 19.1 s | 508 |
| 36.59 | 4 | T10 surface code | 25 | 100 x 1,000 shots | prepared | ultsim | 2.99 s | 81.6 |
| 35.91 | 4 | T10 surface code | 25 | 1,000 shots | prepared | ultsim | 28.7 | 0.8 |
| 35.37 | 4 | T7 all generators | 1000 | all n generators | new | ultsim | 9.66 | 0.273 |
| 34.52 | 1 | T7 all generators | 1000 | all n generators | new | ultsim | 12.2 | 0.354 |
| 33.09 | 4 | T10 surface code | 25 | 100 x 1,000 shots | new | ultsim | 3.2 s | 96.7 |
| 31.34 | 4 | T4 every qubit measured | 10000 | one shot | new | ultsim | 15.9 s | 508 |
| 30.45 | 1 | T10 surface code | 41 | 1,000 shots | prepared | ultsim | 440 | 14.5 |
| 28.67 | 4 | T4 every qubit measured | 1000 | 1,000 shots | prepared | ultsim | 3.72 | 0.13 |
| 28.41 | 1 | T4 every qubit measured | 1000 | 1,000 shots | prepared | ultsim | 3.69 | 0.13 |
| 28.37 | 4 | T6 scrambled state | 3000 | one shot | prepared | ultsim | 2.57 s | 90.6 |
| 27.42 | 4 | T6 scrambled state | 3000 | one shot | new | ultsim | 2.51 s | 91.7 |
| 26.00 | 4 | T6 scrambled state | 3000 | 1,000 shots | new | ultsim | 2.73 s | 105 |
| 24.72 | 1 | T7 all generators | 10000 | all n generators | new | ultsim | 843 | 34.1 |
| 24.44 | 1 | T7 all generators | 300 | all n generators | new | ultsim | 3 | 0.123 |
| 23.93 | 4 | T4 every qubit measured | 6000 | one shot | prepared | ultsim | 3.59 s | 150 |
| 23.58 | 1 | T10 surface code | 41 | 100 x 1,000 shots | new | ultsim | 44.8 s | 1.9 s |
| 23.48 | 4 | T4 every qubit measured | 6000 | one shot | new | ultsim | 3.6 s | 153 |
| 23.42 | 4 | T9 repetition code | 3000 | one shot | prepared | ultsim | 860 | 36.7 |
| 23.03 | 4 | T7 all generators | 300 | all n generators | new | ultsim | 2.22 | 0.0963 |
| 22.70 | 1 | T7 all generators | 10000 | all n generators | prepared | ultsim | 786 | 34.6 |
| 22.67 | 1 | T9 repetition code | 3000 | 1,000 shots | prepared | stim | 1.43 s | 63 |
| 22.54 | 4 | T4 every qubit measured | 300 | 1,000 shots | prepared | ultsim | 1.21 | 0.0536 |
| 22.41 | 1 | T4 every qubit measured | 300 | 1,000 shots | prepared | ultsim | 1.21 | 0.0538 |
| 22.26 | 4 | T9 repetition code | 3000 | 1,000 shots | prepared | stim | 1.41 s | 63.3 |
| 20.98 | 1 | T7 all generators | 1000 | all n generators | prepared | ultsim | 5.53 | 0.263 |
| 20.70 | 4 | T7 all generators | 1000 | all n generators | prepared | ultsim | 5.32 | 0.257 |
| 20.00 | 4 | T9 repetition code | 3000 | one shot | new | ultsim | 866 | 43.3 |
| 18.86 | 4 | T9 repetition code | 3000 | 1,000 shots | new | ultsim | 1.42 s | 75.1 |
| 17.00 | 1 | T10 surface code | 5 | 100 x 1,000 shots | new | ultsim | 149 | 8.75 |
| 16.62 | 4 | T4 every qubit measured | 3000 | one shot | prepared | ultsim | 412 | 24.8 |
| 16.45 | 1 | T4 every qubit measured | 100 | 1,000 shots | prepared | ultsim | 0.487 | 0.0296 |
| 16.43 | 4 | T4 every qubit measured | 100 | 1,000 shots | prepared | ultsim | 0.487 | 0.0297 |
| 16.34 | 4 | T7 all generators | 10000 | all n generators | new | ultsim | 749 | 45.8 |
| 16.09 | 4 | T4 every qubit measured | 3000 | 1,000 shots | new | ultsim | 588 | 36.5 |
| 16.02 | 4 | T4 every qubit measured | 3000 | one shot | new | ultsim | 413 | 25.8 |
| 15.85 | 4 | T10 surface code | 5 | 100 x 1,000 shots | new | ultsim | 146 | 9.21 |
| 15.62 | 4 | T7 all generators | 100 | all n generators | new | ultsim | 0.874 | 0.056 |
| 15.42 | 4 | T10 surface code | 9 | 1,000 shots | prepared | ultsim | 1.56 | 0.101 |
| 15.36 | 1 | T10 surface code | 9 | 1,000 shots | prepared | ultsim | 1.58 | 0.103 |
| 15.34 | 4 | T7 all generators | 3000 | all n generators | new | ultsim | 74.2 | 4.84 |
| 15.29 | 4 | T5 1000 qubits measured | 3000 | one shot | new | ultsim | 117 | 7.63 |
| 15.20 | 1 | T10 surface code | 9 | 100 x 1,000 shots | new | ultsim | 269 | 17.7 |
| 15.09 | 1 | T7 all generators | 100 | all n generators | new | ultsim | 1.03 | 0.0681 |
| 15.06 | 4 | T10 surface code | 9 | 100 x 1,000 shots | new | ultsim | 268 | 17.8 |
| 15.00 | 4 | T5 1000 qubits measured | 3000 | one shot | prepared | ultsim | 110 | 7.3 |
| 14.89 | 4 | T7 all generators | 10000 | all n generators | prepared | ultsim | 716 | 48.1 |
| 14.86 | 4 | T11 Stim paper random circuits | 1000 | one shot | new | ultsim | 2.5 s | 168 |
| 13.61 | 4 | T11 Stim paper random circuits | 1000 | one shot | prepared | ultsim | 2.29 s | 168 |
| 13.40 | 4 | T6 scrambled state | 1000 | one shot | new | ultsim | 126 | 9.43 |
| 13.22 | 4 | T6 scrambled state | 1000 | one shot | prepared | ultsim | 122 | 9.22 |
| 13.13 | 4 | T10 surface code | 9 | 100 x 1,000 shots | prepared | ultsim | 151 | 11.5 |
| 12.83 | 4 | T3 gates alone | 300 | gates alone | new | ultsim | 1.56 | 0.121 |
| 12.70 | 1 | T7 all generators | 300 | all n generators | prepared | ultsim | 0.941 | 0.0741 |
| 12.68 | 1 | T10 surface code | 9 | 100 x 1,000 shots | prepared | ultsim | 153 | 12.1 |
| 12.42 | 4 | T7 all generators | 300 | all n generators | prepared | ultsim | 0.902 | 0.0726 |
| 11.99 | 1 | T3 gates alone | 100 | gates alone | new | stim | 0.891 | 0.0743 |
| 11.89 | 4 | T3 gates alone | 100 | gates alone | new | stim | 0.767 | 0.0645 |
| 11.78 | 4 | T3 gates alone | 100 | gates alone | new | ultsim | 0.767 | 0.0652 |
| 11.71 | 1 | T6 scrambled state | 6000 | one shot | new | ultsim | 19.7 s | 1.68 s |
| 11.70 | 1 | T10 surface code | 25 | 1,000 shots | prepared | ultsim | 32.5 | 2.78 |
| 11.70 | 1 | T10 surface code | 25 | 100 x 1,000 shots | new | ultsim | 3.19 s | 272 |
| 11.55 | 1 | T10 surface code | 25 | 100 x 1,000 shots | prepared | ultsim | 2.94 s | 255 |
| 11.38 | 4 | T6 scrambled state | 1000 | 1,000 shots | new | ultsim | 169 | 14.9 |
| 11.28 | 4 | T10 surface code | 5 | one shot | new | stim | 0.65 | 0.0577 |
| 11.06 | 1 | T3 gates alone | 300 | gates alone | new | ultsim | 1.9 | 0.172 |
| 10.83 | 1 | T10 surface code | 5 | one shot | new | stim | 0.703 | 0.0649 |
| 10.83 | 4 | T7 all generators | 3000 | all n generators | prepared | ultsim | 67 | 6.18 |
| 10.64 | 4 | T3 gates alone | 1000 | gates alone | new | ultsim | 3.97 | 0.373 |
| 10.26 | 1 | T3 gates alone | 100 | gates alone | new | ultsim | 0.891 | 0.0868 |
| 10.09 | 1 | T3 gates alone | 300 | gates alone | new | stim | 1.9 | 0.188 |
| 10.06 | 1 | T10 surface code | 15 | 100 x 1,000 shots | new | ultsim | 766 | 76.2 |
| 9.92 | 1 | T6 scrambled state | 3000 | one shot | prepared | ultsim | 2.64 s | 266 |
| 9.89 | 4 | T10 surface code | 15 | 1,000 shots | prepared | ultsim | 6.39 | 0.647 |
| 9.63 | 1 | T6 scrambled state | 3000 | one shot | new | ultsim | 2.57 s | 267 |
| 9.61 | 1 | T10 surface code | 15 | 1,000 shots | prepared | ultsim | 6.43 | 0.669 |
| 9.56 | 1 | T3 gates alone | 1000 | gates alone | new | ultsim | 4.54 | 0.475 |
| 9.54 | 1 | T10 surface code | 5 | 100 x 1,000 shots | prepared | ultsim | 35.6 | 3.73 |
| 9.53 | 4 | T9 repetition code | 1000 | 1,000 shots | prepared | ultsim | 10.7 | 1.12 |
| 9.52 | 4 | T10 surface code | 5 | 100 x 1,000 shots | prepared | ultsim | 35.4 | 3.72 |
| 9.36 | 1 | T10 surface code | 5 | 1,000 shots | prepared | ultsim | 0.337 | 0.036 |
| 9.29 | 4 | T9 repetition code | 3000 | one shot | prepared | stim | 860 | 92.6 |
| 9.28 | 4 | T10 surface code | 5 | 1,000 shots | prepared | ultsim | 0.338 | 0.0364 |
| 9.25 | 4 | T9 repetition code | 3000 | one shot | new | stim | 866 | 93.6 |
| 9.19 | 1 | T10 surface code | 15 | 100 x 1,000 shots | prepared | ultsim | 630 | 68.6 |
| 9.18 | 4 | T9 repetition code | 3000 | 1,000 shots | new | stim | 1.42 s | 154 |
| 9.18 | 4 | T9 repetition code | 100 | 1,000 shots | prepared | ultsim | 1.21 | 0.132 |
| 9.16 | 1 | T9 repetition code | 3000 | 1,000 shots | new | stim | 1.42 s | 155 |
| 9.15 | 4 | T10 surface code | 15 | 100 x 1,000 shots | new | ultsim | 756 | 82.6 |
| 9.12 | 1 | T9 repetition code | 100 | 1,000 shots | prepared | ultsim | 1.21 | 0.133 |
| 9.09 | 4 | T10 surface code | 15 | 100 x 1,000 shots | prepared | ultsim | 624 | 68.6 |
| 9.08 | 4 | T9 repetition code | 1000 | 1,000 shots | new | ultsim | 124 | 13.7 |
| 9.08 | 1 | T6 scrambled state | 3000 | 1,000 shots | new | ultsim | 2.73 s | 301 |
| 9.03 | 1 | T9 repetition code | 3000 | one shot | prepared | ultsim | 872 | 96.5 |
| 8.93 | 1 | T3 gates alone | 1000 | gates alone | prepared | ultsim | 2.61 | 0.292 |
| 8.93 | 4 | T3 gates alone | 300 | gates alone | new | stim | 1.56 | 0.174 |
| 8.91 | 4 | T3 gates alone | 1000 | gates alone | prepared | ultsim | 2.58 | 0.29 |
| 8.68 | 1 | T9 repetition code | 3000 | 1,000 shots | new | ultsim | 1.42 s | 164 |
| 8.33 | 1 | T4 every qubit measured | 10000 | one shot | new | ultsim | 18.3 s | 2.19 s |
| 8.32 | 1 | T9 repetition code | 3000 | one shot | prepared | stim | 872 | 105 |
| 8.17 | 1 | T9 repetition code | 3000 | one shot | new | stim | 878 | 107 |
| 8.15 | 1 | T9 repetition code | 3000 | one shot | new | ultsim | 878 | 108 |
| 8.00 | 4 | T10 surface code | 25 | 1,000 shots | new | ultsim | 107 | 13.4 |
| 7.97 | 4 | T4 every qubit measured | 1000 | one shot | prepared | ultsim | 23.4 | 2.94 |
| 7.91 | 1 | T3 gates alone | 300 | gates alone | prepared | ultsim | 0.599 | 0.0758 |
| 7.89 | 4 | T3 gates alone | 300 | gates alone | prepared | ultsim | 0.59 | 0.0748 |
| 7.79 | 4 | T9 repetition code | 1000 | one shot | prepared | ultsim | 30.6 | 3.92 |
| 7.77 | 4 | T4 every qubit measured | 1000 | one shot | new | ultsim | 24.8 | 3.19 |
| 7.18 | 4 | T3 gates alone | 3000 | gates alone | new | ultsim | 22.2 | 3.09 |
| 7.16 | 4 | T6 scrambled state | 300 | 1,000 shots | new | ultsim | 48.7 | 6.8 |
| 6.76 | 4 | T5 1000 qubits measured | 10000 | one shot | prepared | ultsim | 225 | 33.2 |
| 6.74 | 1 | T4 every qubit measured | 100 | one shot | new | stim | 1.09 | 0.161 |
| 6.71 | 1 | T4 every qubit measured | 6000 | one shot | new | ultsim | 3.64 s | 542 |
| 6.71 | 1 | T11 Stim paper random circuits | 1000 | one shot | new | ultsim | 2.6 s | 387 |
| 6.69 | 1 | T4 every qubit measured | 6000 | one shot | prepared | ultsim | 3.63 s | 542 |
| 6.66 | 1 | T5 1000 qubits measured | 3000 | one shot | new | ultsim | 128 | 19.2 |
| 6.59 | 1 | T5 1000 qubits measured | 3000 | one shot | prepared | ultsim | 117 | 17.8 |
| 6.57 | 1 | T10 surface code | 9 | one shot | new | stim | 1.37 | 0.209 |
| 6.53 | 1 | T10 surface code | 25 | 1,000 shots | new | ultsim | 114 | 17.4 |
| 6.49 | 1 | T3 gates alone | 3000 | gates alone | new | ultsim | 26.5 | 4.08 |
| 6.44 | 1 | T6 scrambled state | 300 | 1,000 shots | new | ultsim | 54.4 | 8.45 |
| 6.41 | 1 | T3 gates alone | 100 | gates alone | prepared | ultsim | 0.147 | 0.0229 |
| 6.37 | 4 | T4 every qubit measured | 1000 | 1,000 shots | new | ultsim | 55.9 | 8.78 |
| 6.36 | 4 | T3 gates alone | 100 | gates alone | prepared | ultsim | 0.146 | 0.0229 |
| 6.34 | 1 | T4 every qubit measured | 3000 | 1,000 shots | new | ultsim | 599 | 94.3 |
| 6.25 | 1 | T7 all generators | 100 | all n generators | prepared | ultsim | 0.189 | 0.0302 |
| 6.15 | 4 | T7 all generators | 100 | all n generators | prepared | ultsim | 0.186 | 0.0303 |
| 6.10 | 1 | T9 repetition code | 100 | one shot | new | stim | 1.28 | 0.211 |
| 6.06 | 1 | T11 Stim paper random circuits | 1000 | one shot | prepared | ultsim | 2.35 s | 388 |
| 5.84 | 1 | T6 scrambled state | 1000 | one shot | new | ultsim | 138 | 23.6 |
| 5.81 | 4 | T5 1000 qubits measured | 10000 | one shot | new | ultsim | 228 | 39.3 |
| 5.77 | 4 | T9 repetition code | 100 | one shot | new | stim | 1.13 | 0.196 |
| 5.77 | 4 | T4 every qubit measured | 100 | one shot | new | stim | 0.979 | 0.17 |
| 5.75 | 4 | T10 surface code | 9 | one shot | new | stim | 1.14 | 0.198 |
| 5.71 | 1 | T6 scrambled state | 1000 | 1,000 shots | new | ultsim | 174 | 30.6 |
| 5.67 | 4 | T9 repetition code | 1000 | one shot | new | ultsim | 32.6 | 5.75 |
| 5.66 | 1 | T6 scrambled state | 1000 | 1,000 shots | prepared | stim | 32 | 5.65 |
| 5.60 | 4 | T6 scrambled state | 300 | one shot | new | ultsim | 12.1 | 2.15 |
| 5.57 | 1 | T6 scrambled state | 300 | 1,000 shots | new | stim | 54.4 | 9.75 |
| 5.56 | 1 | T6 scrambled state | 1000 | one shot | prepared | ultsim | 130 | 23.3 |
| 5.55 | 1 | T10 surface code | 5 | 100 x 1,000 shots | new | stim | 149 | 26.8 |
| 5.53 | 1 | T3 gates alone | 3000 | gates alone | prepared | ultsim | 15.2 | 2.75 |
| 5.49 | 4 | T6 scrambled state | 300 | 1,000 shots | new | stim | 48.7 | 8.87 |
| 5.46 | 4 | T10 surface code | 5 | 100 x 1,000 shots | new | stim | 146 | 26.7 |
| 5.42 | 1 | T4 every qubit measured | 3000 | one shot | prepared | ultsim | 415 | 76.7 |
| 5.40 | 4 | T6 scrambled state | 1000 | 1,000 shots | prepared | stim | 30.4 | 5.63 |
| 5.40 | 1 | T4 every qubit measured | 100 | one shot | new | ultsim | 1.09 | 0.201 |
| 5.34 | 1 | T4 every qubit measured | 3000 | one shot | new | ultsim | 417 | 78.2 |
| 5.33 | 4 | T4 every qubit measured | 100 | one shot | new | ultsim | 0.979 | 0.184 |
| 5.33 | 4 | T3 gates alone | 3000 | gates alone | prepared | ultsim | 13.6 | 2.54 |
| 5.31 | 1 | T6 scrambled state | 300 | 1,000 shots | prepared | stim | 8.91 | 1.68 |
| 5.31 | 1 | T9 repetition code | 1000 | 1,000 shots | new | ultsim | 128 | 24.1 |
| 5.28 | 4 | T3 gates alone | 1000 | gates alone | new | stim | 3.97 | 0.751 |
| 5.22 | 1 | T3 gates alone | 1000 | gates alone | new | stim | 4.54 | 0.87 |
| 5.21 | 1 | T6 scrambled state | 1000 | one shot | new | stim | 138 | 26.4 |
| 5.15 | 4 | T6 scrambled state | 300 | one shot | prepared | ultsim | 10.1 | 1.97 |
| 5.10 | 4 | T6 scrambled state | 300 | 1,000 shots | prepared | stim | 8.65 | 1.7 |
| 5.00 | 1 | T6 scrambled state | 6000 | one shot | new | stim | 19.7 s | 3.94 s |
| 4.97 | 1 | T10 surface code | 15 | one shot | prepared | ultsim | 2.08 | 0.418 |
| 4.96 | 4 | T4 every qubit measured | 300 | 1,000 shots | new | stim | 12.1 | 2.45 |
| 4.92 | 4 | T6 scrambled state | 1000 | one shot | new | stim | 126 | 25.7 |
| 4.91 | 1 | T6 scrambled state | 1000 | one shot | prepared | stim | 130 | 26.4 |
| 4.87 | 1 | T6 scrambled state | 300 | one shot | new | ultsim | 13.1 | 2.69 |
| 4.86 | 4 | T3 gates alone | 10000 | gates alone | prepared | ultsim | 120 | 24.6 |
| 4.79 | 1 | T10 surface code | 9 | one shot | prepared | ultsim | 0.385 | 0.0805 |
| 4.78 | 4 | T6 scrambled state | 1000 | one shot | prepared | stim | 122 | 25.5 |
| 4.78 | 4 | T6 scrambled state | 3000 | 1,000 shots | new | stim | 2.73 s | 572 |
| 4.78 | 1 | T6 scrambled state | 3000 | one shot | prepared | stim | 2.64 s | 553 |
| 4.76 | 4 | T6 scrambled state | 6000 | one shot | new | stim | 19.1 s | 4.02 s |
| 4.75 | 4 | T6 scrambled state | 3000 | one shot | prepared | stim | 2.57 s | 542 |
| 4.73 | 4 | T10 surface code | 5 | one shot | new | ultsim | 0.65 | 0.138 |
| 4.69 | 4 | T10 surface code | 41 | 1,000 shots | new | ultsim | 458 | 97.7 |
| 4.65 | 1 | T10 surface code | 5 | one shot | prepared | ultsim | 0.0747 | 0.0161 |
| 4.64 | 4 | T6 scrambled state | 3000 | one shot | new | stim | 2.51 s | 542 |
| 4.60 | 4 | T10 surface code | 9 | one shot | prepared | ultsim | 0.363 | 0.0789 |
| 4.60 | 1 | T6 scrambled state | 3000 | 1,000 shots | new | stim | 2.73 s | 593 |
| 4.60 | 1 | T6 scrambled state | 3000 | one shot | new | stim | 2.57 s | 558 |
| 4.51 | 4 | T10 surface code | 5 | one shot | prepared | ultsim | 0.0719 | 0.016 |
| 4.44 | 1 | T10 surface code | 25 | one shot | prepared | ultsim | 11.9 | 2.69 |
| 4.41 | 1 | T6 scrambled state | 300 | one shot | new | stim | 13.1 | 2.98 |
| 4.41 | 4 | T5 1000 qubits measured | 20000 | one shot | prepared | ultsim | 692 | 157 |
| 4.40 | 4 | T10 surface code | 15 | one shot | prepared | ultsim | 2 | 0.455 |
| 4.24 | 4 | T3 gates alone | 10000 | gates alone | new | ultsim | 140 | 33 |
| 4.23 | 1 | T10 surface code | 5 | one shot | new | ultsim | 0.703 | 0.166 |
| 4.22 | 4 | T5 1000 qubits measured | 20000 | one shot | new | ultsim | 690 | 164 |
| 4.20 | 4 | T10 surface code | 25 | one shot | prepared | ultsim | 11.6 | 2.76 |
| 4.16 | 4 | T6 scrambled state | 300 | one shot | new | stim | 12.1 | 2.9 |
| 4.11 | 1 | T6 scrambled state | 300 | one shot | prepared | ultsim | 10.2 | 2.48 |
| 4.09 | 1 | T3 gates alone | 10000 | gates alone | prepared | ultsim | 143 | 34.9 |
| 4.07 | 1 | T4 every qubit measured | 1000 | 1,000 shots | new | ultsim | 58.1 | 14.3 |
| 4.06 | 4 | T4 every qubit measured | 100 | 1,000 shots | new | stim | 3.26 | 0.805 |
| 4.01 | 1 | T3 gates alone | 300 | gates alone | prepared | stim | 0.599 | 0.149 |
| 3.97 | 4 | T3 gates alone | 300 | gates alone | prepared | stim | 0.59 | 0.148 |
| 3.90 | 1 | T9 repetition code | 1000 | 1,000 shots | new | stim | 128 | 32.8 |
| 3.87 | 1 | T3 gates alone | 1000 | gates alone | prepared | stim | 2.61 | 0.673 |
| 3.86 | 4 | T9 repetition code | 1000 | 1,000 shots | new | stim | 124 | 32.1 |
| 3.85 | 4 | T3 gates alone | 1000 | gates alone | prepared | stim | 2.58 | 0.67 |
| 3.85 | 1 | T4 every qubit measured | 100 | 1,000 shots | new | stim | 3.28 | 0.851 |
| 3.85 | 1 | T5 1000 qubits measured | 10000 | one shot | prepared | ultsim | 288 | 74.7 |
| 3.84 | 1 | T10 surface code | 41 | 1,000 shots | new | ultsim | 443 | 115 |
| 3.79 | 1 | T6 scrambled state | 1000 | 1,000 shots | new | stim | 174 | 46.1 |
| 3.77 | 4 | T6 scrambled state | 1000 | 1,000 shots | new | stim | 169 | 44.8 |
| 3.72 | 4 | T10 surface code | 9 | one shot | new | ultsim | 1.14 | 0.306 |
| 3.70 | 1 | T10 surface code | 9 | one shot | new | ultsim | 1.37 | 0.371 |
| 3.67 | 4 | T3 gates alone | 3000 | gates alone | new | stim | 22.2 | 6.06 |
| 3.65 | 1 | T6 scrambled state | 300 | one shot | prepared | stim | 10.2 | 2.8 |
| 3.63 | 4 | T6 scrambled state | 300 | one shot | prepared | stim | 10.1 | 2.79 |
| 3.62 | 1 | T10 surface code | 15 | one shot | new | stim | 4.12 | 1.14 |
| 3.54 | 4 | T4 every qubit measured | 100 | one shot | prepared | ultsim | 0.299 | 0.0846 |
| 3.52 | 1 | T4 every qubit measured | 100 | one shot | prepared | ultsim | 0.3 | 0.0854 |
| 3.47 | 1 | T10 surface code | 15 | 1,000 shots | new | ultsim | 24.7 | 7.12 |
| 3.45 | 4 | T4 every qubit measured | 300 | one shot | prepared | ultsim | 1.91 | 0.554 |
| 3.44 | 1 | T9 repetition code | 1000 | one shot | prepared | ultsim | 34 | 9.87 |
| 3.43 | 1 | T10 surface code | 15 | one shot | new | ultsim | 4.12 | 1.2 |
| 3.38 | 1 | T10 surface code | 41 | 100 x 1,000 shots | new | stim | 44.8 s | 13.3 s |
| 3.37 | 1 | T3 gates alone | 3000 | gates alone | new | stim | 26.5 | 7.86 |
| 3.36 | 1 | T4 every qubit measured | 300 | one shot | new | ultsim | 3 | 0.892 |
| 3.35 | 1 | T10 surface code | 41 | 1,000 shots | prepared | stim | 440 | 131 |
| 3.34 | 4 | T10 surface code | 41 | 100 x 1,000 shots | new | stim | 45.2 s | 13.5 s |
| 3.34 | 4 | T10 surface code | 41 | 1,000 shots | prepared | stim | 447 | 134 |
| 3.31 | 1 | T5 1000 qubits measured | 10000 | one shot | new | ultsim | 306 | 92.2 |
| 3.30 | 1 | T11 Stim paper random circuits | 300 | one shot | new | ultsim | 56 | 17 |
| 3.27 | 1 | T9 repetition code | 1000 | 1,000 shots | prepared | ultsim | 11 | 3.35 |
| 3.27 | 1 | T3 gates alone | 10000 | gates alone | new | ultsim | 170 | 52 |
| 3.26 | 1 | T3 gates alone | 100 | gates alone | prepared | stim | 0.147 | 0.045 |
| 3.25 | 1 | T10 surface code | 25 | one shot | new | ultsim | 18.5 | 5.68 |
| 3.24 | 4 | T10 surface code | 15 | one shot | new | stim | 3.42 | 1.05 |
| 3.23 | 4 | T3 gates alone | 100 | gates alone | prepared | stim | 0.146 | 0.0451 |
| 3.22 | 1 | T4 every qubit measured | 1000 | one shot | new | ultsim | 25.7 | 7.96 |
| 3.22 | 1 | T11 Stim paper random circuits | 300 | one shot | prepared | ultsim | 53.6 | 16.7 |
| 3.20 | 1 | T9 repetition code | 1000 | one shot | new | stim | 36.6 | 11.4 |
| 3.19 | 1 | T4 every qubit measured | 1000 | 1,000 shots | new | stim | 58.1 | 18.2 |
| 3.19 | 1 | T4 every qubit measured | 300 | 1,000 shots | new | stim | 8.07 | 2.53 |
| 3.18 | 4 | T11 Stim paper random circuits | 300 | one shot | new | ultsim | 52.6 | 16.5 |
| 3.16 | 1 | T4 every qubit measured | 1000 | one shot | prepared | ultsim | 24 | 7.61 |
| 3.15 | 1 | T9 repetition code | 1000 | one shot | prepared | stim | 34 | 10.8 |
| 3.13 | 4 | T9 repetition code | 1000 | one shot | new | stim | 32.6 | 10.4 |
| 3.11 | 4 | T4 every qubit measured | 1000 | 1,000 shots | new | stim | 55.9 | 18 |
| 3.07 | 4 | T11 Stim paper random circuits | 300 | one shot | prepared | ultsim | 49.8 | 16.2 |
| 3.02 | 4 | T9 repetition code | 100 | one shot | new | ultsim | 1.13 | 0.375 |
| 2.99 | 4 | T9 repetition code | 1000 | one shot | prepared | stim | 30.6 | 10.2 |
| 2.99 | 4 | T10 surface code | 5 | 1,000 shots | new | stim | 2.02 | 0.674 |
| 2.92 | 4 | T9 repetition code | 100 | one shot | prepared | ultsim | 0.398 | 0.136 |
| 2.91 | 1 | T9 repetition code | 100 | one shot | new | ultsim | 1.28 | 0.441 |
| 2.90 | 1 | T9 repetition code | 1000 | one shot | new | ultsim | 36.6 | 12.6 |
| 2.87 | 1 | T9 repetition code | 100 | one shot | prepared | ultsim | 0.399 | 0.139 |
| 2.87 | 1 | T4 every qubit measured | 300 | one shot | new | stim | 3 | 1.05 |
| 2.86 | 1 | T7 all generators | 100 | all n generators | new | stim | 1.03 | 0.359 |
| 2.86 | 4 | T10 surface code | 25 | one shot | new | ultsim | 14.8 | 5.2 |
| 2.85 | 1 | T3 gates alone | 3000 | gates alone | prepared | stim | 15.2 | 5.33 |
| 2.82 | 1 | T10 surface code | 5 | 1,000 shots | new | stim | 1.95 | 0.691 |
| 2.79 | 4 | T10 surface code | 15 | 1,000 shots | new | stim | 25.6 | 9.19 |
| 2.78 | 1 | T10 surface code | 25 | 1,000 shots | new | stim | 114 | 41 |
| 2.74 | 4 | T10 surface code | 9 | 1,000 shots | new | stim | 5.81 | 2.12 |
| 2.68 | 4 | T3 gates alone | 3000 | gates alone | prepared | stim | 13.6 | 5.06 |
| 2.64 | 4 | T4 every qubit measured | 300 | one shot | new | stim | 2.71 | 1.03 |
| 2.63 | 4 | T10 surface code | 25 | 1,000 shots | new | stim | 107 | 40.6 |
| 2.63 | 1 | T10 surface code | 15 | 1,000 shots | new | stim | 24.7 | 9.38 |
| 2.62 | 1 | T10 surface code | 41 | one shot | prepared | ultsim | 146 | 55.7 |
| 2.56 | 1 | T4 every qubit measured | 300 | one shot | prepared | ultsim | 1.93 | 0.753 |
| 2.52 | 4 | T7 all generators | 100 | all n generators | new | stim | 0.874 | 0.347 |
| 2.49 | 1 | T4 every qubit measured | 100 | one shot | prepared | stim | 0.3 | 0.12 |
| 2.49 | 4 | T4 every qubit measured | 100 | one shot | prepared | stim | 0.299 | 0.12 |
| 2.43 | 1 | T10 surface code | 25 | one shot | new | stim | 18.5 | 7.61 |
| 2.42 | 4 | T9 repetition code | 100 | one shot | prepared | stim | 0.398 | 0.165 |
| 2.40 | 1 | T10 surface code | 41 | one shot | new | ultsim | 165 | 68.8 |
| 2.39 | 1 | T10 surface code | 5 | one shot | prepared | stim | 0.0747 | 0.0313 |
| 2.37 | 1 | T9 repetition code | 100 | one shot | prepared | stim | 0.399 | 0.168 |
| 2.37 | 4 | T4 every qubit measured | 300 | one shot | new | ultsim | 2.71 | 1.15 |
| 2.35 | 4 | T10 surface code | 5 | one shot | prepared | stim | 0.0719 | 0.0306 |
| 2.35 | 1 | T10 surface code | 9 | 1,000 shots | new | stim | 5.18 | 2.21 |
| 2.34 | 4 | T10 surface code | 41 | one shot | prepared | ultsim | 123 | 52.8 |
| 2.29 | 4 | T3 gates alone | 10000 | gates alone | new | stim | 140 | 60.9 |
| 2.25 | 1 | T10 surface code | 9 | one shot | prepared | stim | 0.385 | 0.171 |
| 2.21 | 4 | T3 gates alone | 10000 | gates alone | prepared | stim | 120 | 54.2 |
| 2.20 | 4 | T9 repetition code | 100 | 1,000 shots | new | stim | 6.05 | 2.75 |
| 2.18 | 4 | T10 surface code | 9 | one shot | prepared | stim | 0.363 | 0.166 |
| 2.14 | 4 | T4 every qubit measured | 100 | 1,000 shots | prepared | stim | 0.487 | 0.228 |
| 2.12 | 1 | T4 every qubit measured | 100 | 1,000 shots | prepared | stim | 0.487 | 0.23 |
| 2.11 | 1 | T3 gates alone | 10000 | gates alone | new | stim | 170 | 80.4 |
| 2.10 | 4 | T10 surface code | 41 | one shot | new | ultsim | 135 | 64.2 |
| 2.05 | 4 | T10 surface code | 25 | one shot | new | stim | 14.8 | 7.25 |
| 2.01 | 1 | T10 surface code | 15 | one shot | prepared | stim | 2.08 | 1.03 |
| 1.99 | 4 | T10 surface code | 15 | one shot | prepared | stim | 2 | 1 |
| 1.97 | 1 | T4 every qubit measured | 300 | one shot | prepared | stim | 1.93 | 0.98 |
| 1.96 | 4 | T4 every qubit measured | 300 | one shot | prepared | stim | 1.91 | 0.978 |
| 1.94 | 4 | T10 surface code | 41 | 1,000 shots | new | stim | 458 | 236 |
| 1.90 | 1 | T10 surface code | 41 | 1,000 shots | new | stim | 443 | 233 |
| 1.89 | 4 | T10 surface code | 15 | 1,000 shots | new | ultsim | 25.6 | 13.5 |
| 1.86 | 1 | T3 gates alone | 10000 | gates alone | prepared | stim | 143 | 76.7 |
| 1.83 | 4 | T4 every qubit measured | 300 | 1,000 shots | new | ultsim | 12.1 | 6.62 |
| 1.83 | 1 | T9 repetition code | 100 | 1,000 shots | new | stim | 5.08 | 2.78 |
| 1.81 | 1 | T4 every qubit measured | 1000 | one shot | new | stim | 25.7 | 14.1 |
| 1.78 | 4 | T4 every qubit measured | 1000 | one shot | new | stim | 24.8 | 13.9 |
| 1.77 | 4 | T10 surface code | 9 | 100 x 1,000 shots | new | stim | 268 | 152 |
| 1.76 | 1 | T10 surface code | 9 | 100 x 1,000 shots | new | stim | 269 | 153 |
| 1.74 | 1 | T5 1000 qubits measured | 20000 | one shot | prepared | ultsim | 873 | 503 |
| 1.73 | 1 | T4 every qubit measured | 1000 | one shot | prepared | stim | 24 | 13.9 |
| 1.70 | 1 | T5 1000 qubits measured | 20000 | one shot | new | ultsim | 896 | 527 |
| 1.69 | 4 | T4 every qubit measured | 1000 | one shot | prepared | stim | 23.4 | 13.8 |
| 1.68 | 1 | T4 every qubit measured | 3000 | 1,000 shots | new | stim | 599 | 356 |
| 1.68 | 1 | T10 surface code | 25 | one shot | prepared | stim | 11.9 | 7.12 |
| 1.65 | 4 | T4 every qubit measured | 300 | 1,000 shots | prepared | stim | 1.21 | 0.731 |
| 1.65 | 4 | T4 every qubit measured | 3000 | 1,000 shots | new | stim | 588 | 356 |
| 1.64 | 1 | T4 every qubit measured | 300 | 1,000 shots | prepared | stim | 1.21 | 0.734 |
| 1.64 | 4 | T10 surface code | 25 | one shot | prepared | stim | 11.6 | 7.05 |
| 1.61 | 1 | T10 surface code | 41 | one shot | new | stim | 165 | 103 |
| 1.52 | 1 | T7 all generators | 300 | all n generators | new | stim | 3 | 1.97 |
| 1.51 | 4 | T4 every qubit measured | 1000 | 1,000 shots | prepared | stim | 3.72 | 2.46 |
| 1.50 | 4 | T4 every qubit measured | 10000 | one shot | new | stim | 15.9 s | 10.6 s |
| 1.49 | 1 | T4 every qubit measured | 1000 | 1,000 shots | prepared | stim | 3.69 | 2.47 |
| 1.44 | 1 | T4 every qubit measured | 6000 | one shot | new | stim | 3.64 s | 2.52 s |
| 1.44 | 1 | T4 every qubit measured | 6000 | one shot | prepared | stim | 3.63 s | 2.51 s |
| 1.43 | 1 | T4 every qubit measured | 10000 | one shot | new | stim | 18.3 s | 12.8 s |
| 1.41 | 1 | T10 surface code | 41 | one shot | prepared | stim | 146 | 103 |
| 1.39 | 4 | T4 every qubit measured | 6000 | one shot | prepared | stim | 3.59 s | 2.59 s |
| 1.39 | 4 | T4 every qubit measured | 6000 | one shot | new | stim | 3.6 s | 2.6 s |
| 1.38 | 4 | T10 surface code | 41 | one shot | new | stim | 135 | 97.8 |
| 1.35 | 1 | T10 surface code | 5 | 100 x 1,000 shots | prepared | stim | 35.6 | 26.3 |
| 1.35 | 4 | T10 surface code | 5 | 100 x 1,000 shots | prepared | stim | 35.4 | 26.3 |
| 1.34 | 1 | T4 every qubit measured | 300 | 1,000 shots | new | ultsim | 8.07 | 6.01 |
| 1.30 | 4 | T10 surface code | 5 | 1,000 shots | prepared | stim | 0.338 | 0.26 |
| 1.29 | 1 | T10 surface code | 5 | 1,000 shots | prepared | stim | 0.337 | 0.261 |
| 1.29 | 4 | T10 surface code | 41 | one shot | prepared | stim | 123 | 95.8 |
| 1.22 | 1 | T11 Stim paper random circuits | 1000 | one shot | new | stim | 2.6 s | 2.14 s |
| 1.21 | 4 | T4 every qubit measured | 3000 | one shot | new | stim | 413 | 343 |
| 1.20 | 4 | T4 every qubit measured | 3000 | one shot | prepared | stim | 412 | 342 |
| 1.20 | 1 | T4 every qubit measured | 3000 | one shot | prepared | stim | 415 | 347 |
| 1.19 | 1 | T4 every qubit measured | 3000 | one shot | new | stim | 417 | 350 |
| 1.19 | 4 | T11 Stim paper random circuits | 1000 | one shot | new | stim | 2.5 s | 2.1 s |
| 1.16 | 1 | T5 1000 qubits measured | 3000 | one shot | new | stim | 128 | 111 |
| 1.14 | 4 | T7 all generators | 300 | all n generators | new | stim | 2.22 | 1.94 |
| 1.10 | 1 | T11 Stim paper random circuits | 1000 | one shot | prepared | stim | 2.35 s | 2.14 s |
| 1.10 | 4 | T5 1000 qubits measured | 3000 | one shot | new | stim | 117 | 107 |
| 1.09 | 4 | T11 Stim paper random circuits | 1000 | one shot | prepared | stim | 2.29 s | 2.1 s |
| 1.09 | 1 | T5 1000 qubits measured | 3000 | one shot | prepared | stim | 117 | 108 |
| 1.06 | 1 | T10 surface code | 9 | 1,000 shots | prepared | stim | 1.58 | 1.5 |
| 1.05 | 4 | T10 surface code | 9 | 1,000 shots | new | ultsim | 5.81 | 5.51 |
| 1.05 | 4 | T10 surface code | 9 | 1,000 shots | prepared | stim | 1.56 | 1.49 |
| 1.04 | 1 | T10 surface code | 15 | 100 x 1,000 shots | new | stim | 766 | 735 |

## Won, tied, unclear and lost cells by column

| Column | Threads | Kind | Against Stim | Against ultsim |
|---|---:|---|---|---|
| sdim | 1 | new | 5 win, 1 tie, 1 unclear, 46 loss | 3 win, 1 tie, 0 unclear, 49 loss |
| sdim | 1 | prepared | 13 win, 1 tie, 1 unclear, 35 loss | 0 win, 0 tie, 0 unclear, 50 loss |
| sdim | 4 | new | 6 win, 0 tie, 2 unclear, 45 loss | 3 win, 1 tie, 0 unclear, 49 loss |
| sdim | 4 | prepared | 13 win, 1 tie, 2 unclear, 34 loss | 0 win, 0 tie, 0 unclear, 50 loss |
| sdim-avx2 | 1 | new | 5 win, 1 tie, 1 unclear, 46 loss | 3 win, 0 tie, 0 unclear, 50 loss |
| sdim-avx2 | 1 | prepared | 12 win, 2 tie, 2 unclear, 34 loss | 0 win, 0 tie, 0 unclear, 50 loss |
| sdim-avx2 | 4 | new | 6 win, 1 tie, 0 unclear, 46 loss | 3 win, 0 tie, 1 unclear, 49 loss |
| sdim-avx2 | 4 | prepared | 14 win, 2 tie, 1 unclear, 33 loss | 0 win, 0 tie, 0 unclear, 50 loss |
| sdim-symbols | 1 | new | 23 win, 1 tie, 1 unclear, 37 loss | 14 win, 1 tie, 1 unclear, 46 loss |
| sdim-symbols | 1 | prepared | 39 win, 1 tie, 0 unclear, 20 loss | 10 win, 1 tie, 2 unclear, 49 loss |
| sdim-batched | 1 | new | 7 win, 1 tie, 0 unclear, 45 loss | 4 win, 0 tie, 0 unclear, 49 loss |
| sdim-batched | 1 | prepared | 12 win, 3 tie, 0 unclear, 35 loss | 0 win, 0 tie, 0 unclear, 50 loss |

## Worst cells at one thread, with the best sdim column

| Factor | Threads | Cell | Call | Kind | Best sdim | Time | Best other | Time |
|---:|---:|---|---|---|---|---:|---|---:|
| 43.57 | 1 | generators-3000 | all n generators | prepared | sdim-batched | 70 | ultsim | 1.61 |
| 37.59 | 1 | generators-3000 | all n generators | new | sdim-batched | 70.4 | ultsim | 1.87 |
| 29.07 | 1 | generators-1000 | all n generators | new | sdim-batched | 10.3 | ultsim | 0.354 |
| 21.75 | 1 | generators-10000 | all n generators | new | sdim-batched | 742 | ultsim | 34.1 |
| 21.31 | 1 | generators-10000 | all n generators | prepared | sdim-batched | 738 | ultsim | 34.6 |
| 20.98 | 1 | generators-1000 | all n generators | prepared | sdim | 5.53 | ultsim | 0.263 |
| 19.63 | 1 | pauli-300000 | one string | new | sdim-symbols | 423 | ultsim | 21.5 |
| 19.42 | 1 | pauli-30000 | one string | new | sdim-symbols | 42.6 | ultsim | 2.2 |
| 18.40 | 1 | pauli-10000 | one string | new | sdim-symbols | 14.5 | ultsim | 0.789 |
| 17.63 | 1 | pauli-100000 | one string | new | sdim-symbols | 126 | ultsim | 7.12 |
