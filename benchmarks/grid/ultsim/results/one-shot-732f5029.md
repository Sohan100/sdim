Times are in ms unless marked: median of all processes (fastest to slowest, n = processes).

### T4 every qubit measured, 1 thread

Paper up to 5e5 qubits, here up to 10,000 qubits (time of five runs of four tools).

| Size | Call | Kind | sdim | sdim-avx2 | sdim-symbols | sdim-batched | sdim-direct | sdim-direct-signs | sdim-one-shot | stim | ultsim | sdim against |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 3000 | one shot | new | - | - | - | - | - | - | 19.4 (19 to 19.7, n=10) | 353 (346 to 357, n=10) | 79.7 (79.2 to 80.1, n=10) |  |
| 3000 | one shot | prepared | - | - | - | - | - | - | 16 (15.8 to 16.4, n=10) | 353 (346 to 356, n=10) | 78.6 (78.4 to 79, n=10) |  |

### T6 scrambled state, 1 thread

Paper up to 5e5 qubits, here up to 6,000 qubits (time of five runs of four tools).

| Size | Call | Kind | sdim | sdim-avx2 | sdim-symbols | sdim-batched | sdim-direct | sdim-direct-signs | sdim-one-shot | stim | ultsim | sdim against |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 300 | one shot | new | - | - | - | - | - | - | 3.73 (3.61 to 4.15, n=10) | 2.94 (2.9 to 2.97, n=10) | 2.66 (2.59 to 2.72, n=10) |  |
| 300 | one shot | prepared | - | - | - | - | - | - | 1.41 (1.4 to 1.42, n=10) | 2.8 (2.79 to 2.81, n=10) | 2.47 (2.47 to 2.49, n=10) |  |
| 1000 | one shot | new | - | - | - | - | - | - | 14.3 (12.9 to 14.8, n=10) | 26 (25.8 to 26.3, n=10) | 23.7 (23.6 to 23.9, n=10) |  |
| 1000 | one shot | prepared | - | - | - | - | - | - | 5.72 (5.7 to 5.74, n=10) | 25.7 (25.6 to 26, n=10) | 23.4 (23.3 to 23.5, n=10) |  |
| 3000 | one shot | new | - | - | - | - | - | - | 67.3 (65.9 to 68.8, n=10) | 542 (528 to 546, n=10) | 261 (260 to 262, n=10) |  |
| 3000 | one shot | prepared | - | - | - | - | - | - | 41.1 (40.2 to 42, n=10) | 544 (537 to 552, n=10) | 260 (259 to 261, n=10) |  |

### T9 repetition code, 1 thread

Paper up to 1e6 qubits, here up to 5,999 qubits (time of five runs of four tools).

| Size | Call | Kind | sdim | sdim-avx2 | sdim-symbols | sdim-batched | sdim-direct | sdim-direct-signs | sdim-one-shot | stim | ultsim | sdim against |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 100 | one shot | new | - | - | - | - | - | - | 0.53 (0.472 to 0.591, n=10) | 0.204 (0.195 to 0.253, n=10) | 0.374 (0.358 to 0.415, n=10) |  |
| 100 | one shot | prepared | - | - | - | - | - | - | 0.174 (0.171 to 0.2, n=10) | 0.165 (0.165 to 0.165, n=10) | 0.137 (0.136 to 0.137, n=10) |  |
| 1000 | one shot | new | - | - | - | - | - | - | 7.03 (6.91 to 7.38, n=10) | 10.6 (10.5 to 10.9, n=10) | 11.8 (11.6 to 12.1, n=10) |  |
| 1000 | one shot | prepared | - | - | - | - | - | - | 4.72 (4.65 to 4.8, n=10) | 10.2 (10.1 to 10.3, n=10) | 9.73 (9.61 to 9.89, n=10) |  |
| 3000 | one shot | new | - | - | - | - | - | - | 51.6 (50.5 to 56, n=10) | 97.5 (96.4 to 98.8, n=10) | 101 (100 to 176, n=10) |  |
| 3000 | one shot | prepared | - | - | - | - | - | - | 42.9 (41.8 to 46.4, n=10) | 95.1 (94.4 to 98.7, n=10) | 93.3 (92.2 to 170, n=10) |  |

### T10 surface code, 1 thread

Paper up to d = 301, here up to d = 41 (time of five runs of four tools).

| Size | Call | Kind | sdim | sdim-avx2 | sdim-symbols | sdim-batched | sdim-direct | sdim-direct-signs | sdim-one-shot | stim | ultsim | sdim against |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 5 | one shot | new | - | - | - | - | - | - | 0.186 (0.175 to 0.247, n=10) | 0.0653 (0.0615 to 0.0949, n=10) | 0.152 (0.146 to 0.17, n=10) |  |
| 5 | one shot | prepared | - | - | - | - | - | - | 0.0269 (0.0267 to 0.0274, n=10) | 0.0305 (0.0304 to 0.0305, n=10) | 0.0158 (0.0157 to 0.016, n=10) |  |
| 9 | one shot | new | - | - | - | - | - | - | 0.43 (0.41 to 0.495, n=10) | 0.201 (0.197 to 0.248, n=10) | 0.316 (0.3 to 0.351, n=10) |  |
| 9 | one shot | prepared | - | - | - | - | - | - | 0.0886 (0.0884 to 0.0913, n=10) | 0.167 (0.166 to 0.167, n=10) | 0.0787 (0.0785 to 0.0815, n=10) |  |
| 15 | one shot | new | - | - | - | - | - | - | 1.43 (1.37 to 1.54, n=10) | 1.06 (1.06 to 1.08, n=10) | 1.08 (1.02 to 1.12, n=10) |  |
| 15 | one shot | prepared | - | - | - | - | - | - | 0.362 (0.356 to 0.368, n=10) | 1.01 (1 to 1.01, n=10) | 0.406 (0.404 to 0.409, n=10) |  |
| 25 | one shot | new | - | - | - | - | - | - | 6.07 (5.83 to 6.25, n=10) | 7.35 (7.28 to 7.77, n=10) | 5.47 (5.33 to 5.6, n=10) |  |
| 25 | one shot | prepared | - | - | - | - | - | - | 1.74 (1.74 to 1.75, n=10) | 7.06 (7.04 to 7.44, n=10) | 2.71 (2.69 to 2.73, n=10) |  |
| 41 | one shot | new | - | - | - | - | - | - | 24.4 (23.7 to 25.8, n=10) | 99.8 (96.2 to 107, n=10) | 65.6 (63.7 to 74.3, n=10) |  |
| 41 | one shot | prepared | - | - | - | - | - | - | 7.37 (7.22 to 7.5, n=10) | 99.7 (95.9 to 107, n=10) | 54.3 (52.3 to 60.3, n=10) |  |

## sdim's losses, largest gap first

| sdim/other | Threads | Table | Size | Call | Kind | Other | sdim | other |
|---:|---:|---|---:|---|---|---|---:|---:|

## Won, tied, unclear and lost cells by column

| Column | Threads | Kind | Against Stim | Against ultsim |
|---|---:|---|---|---|
| sdim-one-shot | 1 | new | 7 win, 0 tie, 0 unclear, 5 loss | 6 win, 0 tie, 0 unclear, 6 loss |
| sdim-one-shot | 1 | prepared | 11 win, 0 tie, 0 unclear, 1 loss | 9 win, 0 tie, 0 unclear, 3 loss |

## Worst cells at one thread, with the best sdim column

| Factor | Threads | Cell | Call | Kind | Best sdim | Time | Best other | Time |
|---:|---:|---|---|---|---|---:|---|---:|
| 2.85 | 1 | surface-5 | one shot | new | sdim-one-shot | 0.186 | stim | 0.0653 |
| 2.60 | 1 | rep-100 | one shot | new | sdim-one-shot | 0.53 | stim | 0.204 |
| 2.14 | 1 | surface-9 | one shot | new | sdim-one-shot | 0.43 | stim | 0.201 |
| 1.70 | 1 | surface-5 | one shot | prepared | sdim-one-shot | 0.0269 | ultsim | 0.0158 |
| 1.41 | 1 | scrambled-300 | one shot | new | sdim-one-shot | 3.73 | ultsim | 2.66 |
| 1.35 | 1 | surface-15 | one shot | new | sdim-one-shot | 1.43 | stim | 1.06 |
| 1.27 | 1 | rep-100 | one shot | prepared | sdim-one-shot | 0.174 | ultsim | 0.137 |
| 1.13 | 1 | surface-9 | one shot | prepared | sdim-one-shot | 0.0886 | ultsim | 0.0787 |
| 1.11 | 1 | surface-25 | one shot | new | sdim-one-shot | 6.07 | ultsim | 5.47 |
| 0.89 | 1 | surface-15 | one shot | prepared | sdim-one-shot | 0.362 | ultsim | 0.406 |
