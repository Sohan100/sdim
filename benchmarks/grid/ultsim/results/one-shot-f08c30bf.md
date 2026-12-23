Times are in ms unless marked: median of all processes (fastest to slowest, n = processes).

### T4 every qubit measured, 1 thread

Paper up to 5e5 qubits, here up to 10,000 qubits (time of five runs of four tools).

| Size | Call | Kind | sdim | sdim-avx2 | sdim-symbols | sdim-batched | sdim-direct | sdim-direct-signs | sdim-one-shot | stim | ultsim | sdim against |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 3000 | one shot | new | - | - | - | - | - | - | 17.1 (16.7 to 19.1, n=10) | 339 (337 to 407, n=10) | 78.7 (78.4 to 82, n=10) |  |
| 3000 | one shot | prepared | - | - | - | - | - | - | 15.3 (15 to 17, n=10) | 339 (335 to 458, n=10) | 77.7 (77.5 to 81.9, n=10) |  |

### T6 scrambled state, 1 thread

Paper up to 5e5 qubits, here up to 6,000 qubits (time of five runs of four tools).

| Size | Call | Kind | sdim | sdim-avx2 | sdim-symbols | sdim-batched | sdim-direct | sdim-direct-signs | sdim-one-shot | stim | ultsim | sdim against |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 300 | one shot | new | - | - | - | - | - | - | 1.63 (1.55 to 1.69, n=10) | 2.91 (2.88 to 2.95, n=10) | 2.68 (2.66 to 2.7, n=10) |  |
| 300 | one shot | prepared | - | - | - | - | - | - | 1.39 (1.37 to 1.42, n=10) | 2.79 (2.78 to 2.81, n=10) | 2.47 (2.46 to 2.49, n=10) |  |
| 1000 | one shot | new | - | - | - | - | - | - | 6.42 (6.28 to 6.7, n=10) | 26 (25.8 to 26.2, n=10) | 23.7 (23.6 to 24.9, n=10) |  |
| 1000 | one shot | prepared | - | - | - | - | - | - | 5.76 (5.73 to 5.86, n=10) | 25.7 (25.5 to 25.9, n=10) | 23.4 (23.3 to 24.6, n=10) |  |
| 3000 | one shot | new | - | - | - | - | - | - | 43.7 (42.3 to 45.1, n=10) | 537 (530 to 556, n=10) | 260 (259 to 262, n=10) |  |
| 3000 | one shot | prepared | - | - | - | - | - | - | 40.6 (39.6 to 44.5, n=10) | 540 (526 to 555, n=10) | 260 (258 to 261, n=10) |  |

### T9 repetition code, 1 thread

Paper up to 1e6 qubits, here up to 5,999 qubits (time of five runs of four tools).

| Size | Call | Kind | sdim | sdim-avx2 | sdim-symbols | sdim-batched | sdim-direct | sdim-direct-signs | sdim-one-shot | stim | ultsim | sdim against |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 100 | one shot | new | - | - | - | - | - | - | 0.187 (0.175 to 0.229, n=10) | 0.198 (0.191 to 0.23, n=10) | 0.383 (0.36 to 0.416, n=10) |  |
| 100 | one shot | prepared | - | - | - | - | - | - | 0.106 (0.105 to 0.109, n=10) | 0.165 (0.165 to 0.165, n=10) | 0.137 (0.136 to 0.141, n=10) |  |
| 1000 | one shot | new | - | - | - | - | - | - | 2.84 (2.78 to 2.96, n=10) | 10.5 (10.4 to 10.6, n=10) | 11.6 (11.4 to 11.8, n=10) |  |
| 1000 | one shot | prepared | - | - | - | - | - | - | 2.46 (2.45 to 2.47, n=10) | 10.2 (10.1 to 10.2, n=10) | 9.75 (9.68 to 9.93, n=10) |  |
| 3000 | one shot | new | - | - | - | - | - | - | 12.6 (12.4 to 12.8, n=10) | 94.9 (94.4 to 95.9, n=10) | 99.2 (98 to 102, n=10) |  |
| 3000 | one shot | prepared | - | - | - | - | - | - | 11.3 (11.3 to 11.4, n=10) | 93.9 (93.5 to 94.9, n=10) | 92.1 (91.4 to 94.5, n=10) |  |

### T10 surface code, 1 thread

Paper up to d = 301, here up to d = 41 (time of five runs of four tools).

| Size | Call | Kind | sdim | sdim-avx2 | sdim-symbols | sdim-batched | sdim-direct | sdim-direct-signs | sdim-one-shot | stim | ultsim | sdim against |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 5 | one shot | new | - | - | - | - | - | - | 0.0745 (0.0699 to 0.0767, n=10) | 0.0618 (0.0581 to 0.0685, n=10) | 0.143 (0.134 to 0.199, n=10) |  |
| 5 | one shot | prepared | - | - | - | - | - | - | 0.0216 (0.0215 to 0.0221, n=10) | 0.0305 (0.0304 to 0.0306, n=10) | 0.0158 (0.0157 to 0.0161, n=10) |  |
| 9 | one shot | new | - | - | - | - | - | - | 0.165 (0.145 to 0.209, n=10) | 0.201 (0.193 to 0.238, n=10) | 0.299 (0.286 to 0.319, n=10) |  |
| 9 | one shot | prepared | - | - | - | - | - | - | 0.084 (0.0835 to 0.0845, n=10) | 0.166 (0.166 to 0.167, n=10) | 0.0787 (0.0784 to 0.079, n=10) |  |
| 15 | one shot | new | - | - | - | - | - | - | 0.505 (0.492 to 0.571, n=10) | 1.06 (1.05 to 1.09, n=10) | 1.02 (0.98 to 1.06, n=10) |  |
| 15 | one shot | prepared | - | - | - | - | - | - | 0.317 (0.314 to 0.318, n=10) | 1 (1 to 1.01, n=10) | 0.406 (0.405 to 0.412, n=10) |  |
| 25 | one shot | new | - | - | - | - | - | - | 2.37 (2.31 to 2.58, n=10) | 7.42 (7.32 to 7.81, n=10) | 5.29 (5.13 to 5.42, n=10) |  |
| 25 | one shot | prepared | - | - | - | - | - | - | 2 (2 to 2.12, n=10) | 7.13 (7.07 to 7.52, n=10) | 2.68 (2.66 to 2.8, n=10) |  |
| 41 | one shot | new | - | - | - | - | - | - | 9.56 (9.32 to 10.1, n=10) | 99.9 (94.5 to 120, n=10) | 65.3 (63.2 to 82.7, n=10) |  |
| 41 | one shot | prepared | - | - | - | - | - | - | 7.75 (7.59 to 8.14, n=10) | 99.6 (94.3 to 172, n=10) | 54 (52.1 to 71.6, n=10) |  |

## sdim's losses, largest gap first

| sdim/other | Threads | Table | Size | Call | Kind | Other | sdim | other |
|---:|---:|---|---:|---|---|---|---:|---:|

## Won, tied, unclear and lost cells by column

| Column | Threads | Kind | Against Stim | Against ultsim |
|---|---:|---|---|---|
| sdim-one-shot | 1 | new | 11 win, 0 tie, 0 unclear, 1 loss | 12 win, 0 tie, 0 unclear, 0 loss |
| sdim-one-shot | 1 | prepared | 12 win, 0 tie, 0 unclear, 0 loss | 10 win, 0 tie, 0 unclear, 2 loss |

## Worst cells at one thread, with the best sdim column

| Factor | Threads | Cell | Call | Kind | Best sdim | Time | Best other | Time |
|---:|---:|---|---|---|---|---:|---|---:|
| 1.37 | 1 | surface-5 | one shot | prepared | sdim-one-shot | 0.0216 | ultsim | 0.0158 |
| 1.21 | 1 | surface-5 | one shot | new | sdim-one-shot | 0.0745 | stim | 0.0618 |
| 1.07 | 1 | surface-9 | one shot | prepared | sdim-one-shot | 0.084 | ultsim | 0.0787 |
| 0.94 | 1 | rep-100 | one shot | new | sdim-one-shot | 0.187 | stim | 0.198 |
| 0.82 | 1 | surface-9 | one shot | new | sdim-one-shot | 0.165 | stim | 0.201 |
| 0.78 | 1 | surface-15 | one shot | prepared | sdim-one-shot | 0.317 | ultsim | 0.406 |
| 0.78 | 1 | rep-100 | one shot | prepared | sdim-one-shot | 0.106 | ultsim | 0.137 |
| 0.75 | 1 | surface-25 | one shot | prepared | sdim-one-shot | 2 | ultsim | 2.68 |
| 0.61 | 1 | scrambled-300 | one shot | new | sdim-one-shot | 1.63 | ultsim | 2.68 |
| 0.56 | 1 | scrambled-300 | one shot | prepared | sdim-one-shot | 1.39 | ultsim | 2.47 |
