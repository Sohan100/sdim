Times are in ms unless marked: median of all processes (fastest to slowest, n = processes).

### T2 one Pauli string, 1 thread

Paper up to 1e8 qubits, here up to 3e5 qubits (Python-side circuit objects of 2e8 gates).

| Size | Call | Kind | sdim | sdim-avx2 | sdim-symbols | sdim-batched | sdim-direct | sdim-direct-signs | stim | ultsim | sdim against |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 100 | one string | new | - | - | - | - | 0.0248 (0.0232 to 0.077, n=10) | 0.0407 (0.0382 to 0.0431, n=10) | 0.0838 (0.0807 to 0.144, n=10) | 0.0423 (0.0392 to 0.0442, n=10) |  |
| 100 | one string | prepared | - | - | - | - | 0.00232 (0.00226 to 0.00237, n=10) | 0.00425 (0.00416 to 0.00427, n=10) | 0.0488 (0.0485 to 0.0493, n=10) | 0.00713 (0.00704 to 0.00729, n=10) |  |
| 300 | one string | new | - | - | - | - | 0.0379 (0.0345 to 0.0465, n=10) | 0.0568 (0.0527 to 0.0613, n=10) | 0.268 (0.256 to 0.301, n=10) | 0.0523 (0.0494 to 0.0931, n=10) |  |
| 300 | one string | prepared | - | - | - | - | 0.00309 (0.00306 to 0.00314, n=10) | 0.00495 (0.00489 to 0.00508, n=10) | 0.159 (0.159 to 0.16, n=10) | 0.011 (0.0109 to 0.0111, n=10) |  |
| 1000 | one string | new | - | - | - | - | 0.0794 (0.0707 to 0.101, n=10) | 0.0964 (0.0911 to 0.155, n=10) | 0.869 (0.817 to 0.909, n=10) | 0.0943 (0.081 to 0.14, n=10) |  |
| 1000 | one string | prepared | - | - | - | - | 0.0059 (0.0058 to 0.0061, n=10) | 0.0081 (0.00796 to 0.00826, n=10) | 0.607 (0.605 to 0.61, n=10) | 0.0268 (0.0264 to 0.0271, n=10) |  |
| 3000 | one string | new | - | - | - | - | 0.207 (0.188 to 0.272, n=10) | 0.26 (0.216 to 0.304, n=10) | 2.62 (2.52 to 2.68, n=10) | 0.2 (0.18 to 0.244, n=10) |  |
| 3000 | one string | prepared | - | - | - | - | 0.0136 (0.0133 to 0.0138, n=10) | 0.0159 (0.0157 to 0.0162, n=10) | 1.93 (1.93 to 1.94, n=10) | 0.101 (0.1 to 0.102, n=10) |  |
| 10000 | one string | new | - | - | - | - | 0.633 (0.552 to 0.755, n=10) | 0.694 (0.617 to 0.812, n=10) | 8.15 (7.94 to 10.5, n=10) | 0.535 (0.498 to 0.579, n=10) |  |
| 10000 | one string | prepared | - | - | - | - | 0.04 (0.0399 to 0.0404, n=10) | 0.0433 (0.043 to 0.0436, n=10) | 6.51 (6.48 to 7.7, n=10) | 0.377 (0.364 to 0.394, n=10) |  |
| 30000 | one string | new | - | - | - | - | 2.39 (2.23 to 2.83, n=10) | 2.43 (2.33 to 2.69, n=10) | 25.7 (25.2 to 26.9, n=10) | 1.48 (1.45 to 1.9, n=10) |  |
| 30000 | one string | prepared | - | - | - | - | 0.118 (0.118 to 0.121, n=10) | 0.124 (0.123 to 0.127, n=10) | 19.9 (19.6 to 20.5, n=10) | 1.12 (1.11 to 1.13, n=10) |  |
| 100000 | one string | new | - | - | - | - | 7.98 (7.91 to 8.11, n=10) | 8.06 (7.86 to 8.47, n=10) | 87.5 (84.3 to 88.8, n=10) | 4.97 (4.88 to 5.4, n=10) |  |
| 100000 | one string | prepared | - | - | - | - | 0.492 (0.489 to 0.496, n=10) | 0.514 (0.512 to 0.515, n=10) | 85.6 (82.8 to 89.1, n=10) | 3.78 (3.75 to 3.84, n=10) |  |
| 300000 | one string | new | - | - | - | - | 25.5 (25.1 to 26.3, n=10) | 25.5 (24.8 to 26.5, n=10) | 271 (267 to 284, n=10) | 14.7 (14.5 to 14.8, n=10) |  |
| 300000 | one string | prepared | - | - | - | - | 1.83 (1.83 to 1.85, n=10) | 1.89 (1.88 to 1.9, n=10) | 271 (267 to 282, n=10) | 13.3 (12.4 to 14.8, n=10) |  |

### T7 all generators, 1 thread

Paper up to 1.5e6 qubits, here up to 10,000 qubits (time of five runs of four tools).

| Size | Call | Kind | sdim | sdim-avx2 | sdim-symbols | sdim-batched | sdim-direct | sdim-direct-signs | stim | ultsim | sdim against |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 100 | all n generators | new | - | - | - | - | 0.652 (0.588 to 0.672, n=10) | 0.685 (0.62 to 0.75, n=10) | 0.367 (0.344 to 0.42, n=10) | 0.162 (0.135 to 0.173, n=10) |  |
| 100 | all n generators | prepared | - | - | - | - | 0.0139 (0.0138 to 0.0141, n=10) | 0.0177 (0.0176 to 0.0179, n=10) | 0.322 (0.321 to 0.323, n=10) | 0.0297 (0.0293 to 0.03, n=10) |  |
| 300 | all n generators | new | - | - | - | - | 0.679 (0.61 to 0.891, n=10) | 0.7 (0.634 to 0.78, n=10) | 1.96 (1.9 to 1.97, n=10) | 0.179 (0.167 to 0.221, n=10) |  |
| 300 | all n generators | prepared | - | - | - | - | 0.0221 (0.0218 to 0.0225, n=10) | 0.0295 (0.0293 to 0.0297, n=10) | 1.89 (1.88 to 1.89, n=10) | 0.072 (0.0717 to 0.0726, n=10) |  |
| 1000 | all n generators | new | - | - | - | - | 0.84 (0.791 to 0.98, n=10) | 0.888 (0.855 to 1.23, n=10) | 14.6 (14.5 to 14.7, n=10) | 0.459 (0.395 to 0.539, n=10) |  |
| 1000 | all n generators | prepared | - | - | - | - | 0.0745 (0.0743 to 0.0759, n=10) | 0.103 (0.102 to 0.103, n=10) | 14.4 (14.3 to 14.5, n=10) | 0.257 (0.256 to 0.264, n=10) |  |
| 3000 | all n generators | new | - | - | - | - | 2.05 (1.93 to 2.12, n=10) | 2.66 (2.29 to 2.78, n=10) | 127 (125 to 128, n=10) | 2.32 (2.22 to 2.7, n=10) |  |
| 3000 | all n generators | prepared | - | - | - | - | 0.938 (0.93 to 0.944, n=10) | 1.16 (1.15 to 1.19, n=10) | 126 (124 to 127, n=10) | 1.58 (1.54 to 2.68, n=10) |  |
| 10000 | all n generators | new | - | - | - | - | 13.4 (12.9 to 13.8, n=10) | 18.8 (18 to 19.6, n=10) | 1.55 s (1.5 s to 1.59 s, n=10) | 38 (36.9 to 44.5, n=10) |  |
| 10000 | all n generators | prepared | - | - | - | - | 10.2 (9.69 to 11.1, n=10) | 12.6 (12.1 to 13.6, n=10) | 1.55 s (1.52 s to 1.57 s, n=10) | 33.9 (29.3 to 34.9, n=10) |  |

## sdim's losses, largest gap first

| sdim/other | Threads | Table | Size | Call | Kind | Other | sdim | other |
|---:|---:|---|---:|---|---|---|---:|---:|

## Won, tied, unclear and lost cells by column

| Column | Threads | Kind | Against Stim | Against ultsim |
|---|---:|---|---|---|
| sdim-direct | 1 | new | 12 win, 0 tie, 0 unclear, 1 loss | 5 win, 0 tie, 1 unclear, 7 loss |
| sdim-direct | 1 | prepared | 13 win, 0 tie, 0 unclear, 0 loss | 13 win, 0 tie, 0 unclear, 0 loss |
| sdim-direct-signs | 1 | new | 12 win, 0 tie, 0 unclear, 1 loss | 1 win, 1 tie, 1 unclear, 10 loss |
| sdim-direct-signs | 1 | prepared | 13 win, 0 tie, 0 unclear, 0 loss | 13 win, 0 tie, 0 unclear, 0 loss |

## Worst cells at one thread, with the best sdim column

| Factor | Threads | Cell | Call | Kind | Best sdim | Time | Best other | Time |
|---:|---:|---|---|---|---|---:|---|---:|
| 4.04 | 1 | generators-100 | all n generators | new | sdim-direct | 0.652 | ultsim | 0.162 |
| 3.78 | 1 | generators-300 | all n generators | new | sdim-direct | 0.679 | ultsim | 0.179 |
| 1.83 | 1 | generators-1000 | all n generators | new | sdim-direct | 0.84 | ultsim | 0.459 |
| 1.73 | 1 | pauli-300000 | one string | new | sdim-direct | 25.5 | ultsim | 14.7 |
| 1.62 | 1 | pauli-30000 | one string | new | sdim-direct | 2.39 | ultsim | 1.48 |
| 1.61 | 1 | pauli-100000 | one string | new | sdim-direct | 7.98 | ultsim | 4.97 |
| 1.18 | 1 | pauli-10000 | one string | new | sdim-direct | 0.633 | ultsim | 0.535 |
| 1.04 | 1 | pauli-3000 | one string | new | sdim-direct | 0.207 | ultsim | 0.2 |
| 0.88 | 1 | generators-3000 | all n generators | new | sdim-direct | 2.05 | ultsim | 2.32 |
| 0.84 | 1 | pauli-1000 | one string | new | sdim-direct | 0.0794 | ultsim | 0.0943 |
