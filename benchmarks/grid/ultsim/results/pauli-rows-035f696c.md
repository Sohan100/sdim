Times are in ms unless marked: median of all processes (fastest to slowest, n = processes).

### T2 one Pauli string, 1 thread

Paper up to 1e8 qubits, here up to 3e5 qubits (Python-side circuit objects of 2e8 gates).

| Size | Call | Kind | sdim | sdim-avx2 | sdim-symbols | sdim-batched | sdim-direct | sdim-direct-signs | stim | ultsim | sdim against |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 100 | one string | new | - | - | - | - | 0.0283 (0.0242 to 0.0309, n=10) | 0.0423 (0.0363 to 0.119, n=10) | 0.0867 (0.0848 to 0.131, n=10) | 0.0429 (0.0386 to 0.0933, n=10) |  |
| 100 | one string | prepared | - | - | - | - | 0.00234 (0.00229 to 0.00239, n=10) | 0.00424 (0.00417 to 0.0043, n=10) | 0.0489 (0.0485 to 0.0491, n=10) | 0.00709 (0.00702 to 0.00717, n=10) |  |
| 300 | one string | new | - | - | - | - | 0.0359 (0.034 to 0.044, n=10) | 0.0577 (0.0499 to 0.134, n=10) | 0.31 (0.271 to 0.339, n=10) | 0.0515 (0.0475 to 0.0786, n=10) |  |
| 300 | one string | prepared | - | - | - | - | 0.00311 (0.00306 to 0.00319, n=10) | 0.00504 (0.00499 to 0.00519, n=10) | 0.16 (0.159 to 0.16, n=10) | 0.0111 (0.0109 to 0.0113, n=10) |  |
| 1000 | one string | new | - | - | - | - | 0.0794 (0.0694 to 0.084, n=10) | 0.0947 (0.0885 to 0.111, n=10) | 0.964 (0.914 to 1.01, n=10) | 0.0933 (0.0817 to 0.141, n=10) |  |
| 1000 | one string | prepared | - | - | - | - | 0.00597 (0.00587 to 0.00641, n=10) | 0.00813 (0.00804 to 0.00826, n=10) | 0.606 (0.604 to 0.609, n=10) | 0.0267 (0.0263 to 0.0274, n=10) |  |
| 3000 | one string | new | - | - | - | - | 0.23 (0.201 to 0.27, n=10) | 0.245 (0.209 to 0.301, n=10) | 2.96 (2.75 to 3.54, n=10) | 0.205 (0.186 to 0.252, n=10) |  |
| 3000 | one string | prepared | - | - | - | - | 0.0135 (0.0133 to 0.0138, n=10) | 0.016 (0.0158 to 0.0165, n=10) | 1.94 (1.93 to 1.96, n=10) | 0.1 (0.0996 to 0.101, n=10) |  |
| 10000 | one string | new | - | - | - | - | 0.773 (0.694 to 0.84, n=10) | 0.803 (0.716 to 0.86, n=10) | 9.63 (9.42 to 10.1, n=10) | 0.584 (0.498 to 0.609, n=10) |  |
| 10000 | one string | prepared | - | - | - | - | 0.0403 (0.0397 to 0.041, n=10) | 0.0438 (0.0434 to 0.0443, n=10) | 6.54 (6.5 to 6.58, n=10) | 0.361 (0.358 to 0.374, n=10) |  |
| 30000 | one string | new | - | - | - | - | 2.33 (2.25 to 2.41, n=10) | 2.34 (2.25 to 3.39, n=10) | 29.6 (28.1 to 30.1, n=10) | 1.52 (1.44 to 1.83, n=10) |  |
| 30000 | one string | prepared | - | - | - | - | 0.119 (0.118 to 0.12, n=10) | 0.125 (0.124 to 0.127, n=10) | 20.8 (19.9 to 21.6, n=10) | 1.11 (1.1 to 1.11, n=10) |  |
| 100000 | one string | new | - | - | - | - | 7.69 (7.49 to 8.1, n=10) | 7.78 (7.63 to 7.9, n=10) | 97.4 (93.8 to 116, n=10) | 4.98 (4.82 to 5.12, n=10) |  |
| 100000 | one string | prepared | - | - | - | - | 0.494 (0.489 to 0.5, n=10) | 0.516 (0.51 to 0.521, n=10) | 96.7 (93 to 99.5, n=10) | 3.79 (3.74 to 3.8, n=10) |  |
| 300000 | one string | new | - | - | - | - | 24 (23.3 to 27.3, n=10) | 24.4 (23.9 to 25.1, n=10) | 303 (299 to 313, n=10) | 14.8 (14.5 to 15.8, n=10) |  |
| 300000 | one string | prepared | - | - | - | - | 1.82 (1.81 to 1.86, n=10) | 1.88 (1.87 to 1.89, n=10) | 303 (299 to 312, n=10) | 14.7 (12.7 to 15.6, n=10) |  |

### T4 every qubit measured, 1 thread

Paper up to 5e5 qubits, here up to 10,000 qubits (time of five runs of four tools).

| Size | Call | Kind | sdim | sdim-avx2 | sdim-symbols | sdim-batched | sdim-direct | sdim-direct-signs | stim | ultsim | sdim against |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 3000 | one shot | new | - | - | 22.8 (22.3 to 23.9, n=10) | - | - | - | 342 (338 to 449, n=10) | 78.1 (77.3 to 81.6, n=10) |  |
| 3000 | one shot | prepared | - | - | 17.1 (16.7 to 17.5, n=10) | - | - | - | 342 (338 to 447, n=10) | 76.2 (76.1 to 80.5, n=10) |  |

### T6 scrambled state, 1 thread

Paper up to 5e5 qubits, here up to 6,000 qubits (time of five runs of four tools).

| Size | Call | Kind | sdim | sdim-avx2 | sdim-symbols | sdim-batched | sdim-direct | sdim-direct-signs | stim | ultsim | sdim against |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 3000 | one shot | new | - | - | 78.4 (77 to 82.2, n=10) | - | - | - | 541 (525 to 588, n=10) | 268 (266 to 274, n=10) |  |
| 3000 | one shot | prepared | - | - | 43.1 (41.6 to 46.6, n=10) | - | - | - | 540 (525 to 583, n=10) | 267 (265 to 273, n=10) |  |

### T7 all generators, 1 thread

Paper up to 1.5e6 qubits, here up to 10,000 qubits (time of five runs of four tools).

| Size | Call | Kind | sdim | sdim-avx2 | sdim-symbols | sdim-batched | sdim-direct | sdim-direct-signs | stim | ultsim | sdim against |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 100 | all n generators | new | - | - | - | - | 0.0883 (0.0824 to 0.123, n=10) | 0.145 (0.138 to 0.193, n=10) | 0.378 (0.343 to 0.411, n=10) | 0.149 (0.142 to 0.163, n=10) |  |
| 100 | all n generators | prepared | - | - | - | - | 0.0138 (0.0135 to 0.0139, n=10) | 0.0173 (0.0172 to 0.0176, n=10) | 0.324 (0.323 to 0.336, n=10) | 0.0295 (0.0291 to 0.03, n=10) |  |
| 300 | all n generators | new | - | - | - | - | 0.111 (0.105 to 0.119, n=10) | 0.172 (0.163 to 0.24, n=10) | 1.95 (1.91 to 1.99, n=10) | 0.195 (0.183 to 0.238, n=10) |  |
| 300 | all n generators | prepared | - | - | - | - | 0.0219 (0.0215 to 0.0222, n=10) | 0.0294 (0.0293 to 0.0298, n=10) | 1.9 (1.89 to 1.9, n=10) | 0.0722 (0.0718 to 0.0731, n=10) |  |
| 1000 | all n generators | new | - | - | - | - | 0.362 (0.321 to 0.398, n=10) | 0.452 (0.396 to 0.474, n=10) | 14.8 (14.7 to 15.4, n=10) | 0.451 (0.384 to 0.517, n=10) |  |
| 1000 | all n generators | prepared | - | - | - | - | 0.0764 (0.0756 to 0.0775, n=10) | 0.103 (0.102 to 0.104, n=10) | 14.4 (14.4 to 14.6, n=10) | 0.253 (0.252 to 0.255, n=10) |  |
| 3000 | all n generators | new | - | - | - | - | 1.77 (1.73 to 1.9, n=10) | 2.45 (2.34 to 2.77, n=10) | 128 (127 to 129, n=10) | 2.28 (2.24 to 2.46, n=10) |  |
| 3000 | all n generators | prepared | - | - | - | - | 1.22 (1.22 to 1.23, n=10) | 1.4 (1.4 to 1.43, n=10) | 125 (124 to 126, n=10) | 1.55 (1.53 to 1.59, n=10) |  |
| 10000 | all n generators | new | - | - | - | - | 13.2 (12.9 to 15.1, n=10) | 17.9 (17.4 to 19.1, n=10) | 1.5 s (1.45 s to 1.53 s, n=10) | 36.1 (35.6 to 38, n=10) |  |
| 10000 | all n generators | prepared | - | - | - | - | 10 (9.77 to 10.2, n=10) | 12 (11.6 to 12.6, n=10) | 1.5 s (1.46 s to 1.54 s, n=10) | 30.5 (28.3 to 31.2, n=10) |  |

### T9 repetition code, 1 thread

Paper up to 1e6 qubits, here up to 5,999 qubits (time of five runs of four tools).

| Size | Call | Kind | sdim | sdim-avx2 | sdim-symbols | sdim-batched | sdim-direct | sdim-direct-signs | stim | ultsim | sdim against |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 100 | one shot | new | - | - | 0.79 (0.72 to 0.838, n=10) | - | - | - | 0.201 (0.199 to 0.234, n=10) | 0.382 (0.369 to 0.406, n=10) |  |
| 100 | one shot | prepared | - | - | 0.372 (0.369 to 0.376, n=10) | - | - | - | 0.164 (0.164 to 0.169, n=10) | 0.136 (0.136 to 0.137, n=10) |  |
| 1000 | one shot | new | - | - | 19.4 (19 to 19.8, n=10) | - | - | - | 11.1 (10.9 to 11.2, n=10) | 12.1 (11.8 to 20.7, n=10) |  |
| 1000 | one shot | prepared | - | - | 13.9 (13.8 to 14, n=10) | - | - | - | 10.6 (10.6 to 10.6, n=10) | 9.74 (9.63 to 18.1, n=10) |  |
| 3000 | one shot | new | - | - | 180 (179 to 182, n=10) | - | - | - | 101 (99.9 to 102, n=10) | 104 (103 to 105, n=10) |  |
| 3000 | one shot | prepared | - | - | 162 (160 to 163, n=10) | - | - | - | 98.3 (97.1 to 100, n=10) | 93.3 (92.8 to 94.9, n=10) |  |

### T10 surface code, 1 thread

Paper up to d = 301, here up to d = 41 (time of five runs of four tools).

| Size | Call | Kind | sdim | sdim-avx2 | sdim-symbols | sdim-batched | sdim-direct | sdim-direct-signs | stim | ultsim | sdim against |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 5 | one shot | new | - | - | 0.227 (0.214 to 0.277, n=10) | - | - | - | 0.0614 (0.0598 to 0.0628, n=10) | 0.147 (0.14 to 0.173, n=10) |  |
| 5 | one shot | prepared | - | - | 0.0436 (0.0432 to 0.0449, n=10) | - | - | - | 0.0305 (0.0304 to 0.0307, n=10) | 0.0159 (0.0158 to 0.017, n=10) |  |
| 9 | one shot | new | - | - | 0.622 (0.567 to 0.657, n=10) | - | - | - | 0.202 (0.2 to 0.286, n=10) | 0.334 (0.306 to 0.357, n=10) |  |
| 9 | one shot | prepared | - | - | 0.185 (0.184 to 0.189, n=10) | - | - | - | 0.166 (0.166 to 0.168, n=10) | 0.0787 (0.0784 to 0.0798, n=10) |  |
| 15 | one shot | new | - | - | 2.21 (2.04 to 2.32, n=10) | - | - | - | 1.09 (1.06 to 1.14, n=10) | 1.06 (1.02 to 1.1, n=10) |  |
| 15 | one shot | prepared | - | - | 0.841 (0.837 to 0.848, n=10) | - | - | - | 1.01 (1 to 1.02, n=10) | 0.405 (0.403 to 0.408, n=10) |  |
| 25 | one shot | new | - | - | 10.1 (9.84 to 10.9, n=10) | - | - | - | 7.46 (7.37 to 7.85, n=10) | 5.38 (5.27 to 5.64, n=10) |  |
| 25 | one shot | prepared | - | - | 5.48 (5.45 to 5.5, n=10) | - | - | - | 7.08 (7.05 to 7.45, n=10) | 2.7 (2.68 to 2.82, n=10) |  |
| 41 | one shot | new | - | - | 52.6 (51.1 to 53.7, n=10) | - | - | - | 97.6 (95.9 to 99.3, n=10) | 65 (64.2 to 65.7, n=10) |  |
| 41 | one shot | prepared | - | - | 29.6 (28.5 to 31.4, n=10) | - | - | - | 97.3 (95.9 to 99.5, n=10) | 52.8 (51.9 to 53.3, n=10) |  |

## sdim's losses, largest gap first

| sdim/other | Threads | Table | Size | Call | Kind | Other | sdim | other |
|---:|---:|---|---:|---|---|---|---:|---:|

## Won, tied, unclear and lost cells by column

| Column | Threads | Kind | Against Stim | Against ultsim |
|---|---:|---|---|---|
| sdim-symbols | 1 | new | 3 win, 0 tie, 0 unclear, 7 loss | 3 win, 0 tie, 0 unclear, 7 loss |
| sdim-symbols | 1 | prepared | 5 win, 0 tie, 0 unclear, 5 loss | 3 win, 0 tie, 0 unclear, 7 loss |
| sdim-direct | 1 | new | 13 win, 0 tie, 0 unclear, 0 loss | 8 win, 0 tie, 0 unclear, 5 loss |
| sdim-direct | 1 | prepared | 13 win, 0 tie, 0 unclear, 0 loss | 13 win, 0 tie, 0 unclear, 0 loss |
| sdim-direct-signs | 1 | new | 13 win, 0 tie, 0 unclear, 0 loss | 2 win, 1 tie, 3 unclear, 7 loss |
| sdim-direct-signs | 1 | prepared | 13 win, 0 tie, 0 unclear, 0 loss | 13 win, 0 tie, 0 unclear, 0 loss |

## Worst cells at one thread, with the best sdim column

| Factor | Threads | Cell | Call | Kind | Best sdim | Time | Best other | Time |
|---:|---:|---|---|---|---|---:|---|---:|
| 3.94 | 1 | rep-100 | one shot | new | sdim-symbols | 0.79 | stim | 0.201 |
| 3.70 | 1 | surface-5 | one shot | new | sdim-symbols | 0.227 | stim | 0.0614 |
| 3.08 | 1 | surface-9 | one shot | new | sdim-symbols | 0.622 | stim | 0.202 |
| 2.74 | 1 | surface-5 | one shot | prepared | sdim-symbols | 0.0436 | ultsim | 0.0159 |
| 2.73 | 1 | rep-100 | one shot | prepared | sdim-symbols | 0.372 | ultsim | 0.136 |
| 2.35 | 1 | surface-9 | one shot | prepared | sdim-symbols | 0.185 | ultsim | 0.0787 |
| 2.09 | 1 | surface-15 | one shot | new | sdim-symbols | 2.21 | ultsim | 1.06 |
| 2.08 | 1 | surface-15 | one shot | prepared | sdim-symbols | 0.841 | ultsim | 0.405 |
| 2.03 | 1 | surface-25 | one shot | prepared | sdim-symbols | 5.48 | ultsim | 2.7 |
| 1.88 | 1 | surface-25 | one shot | new | sdim-symbols | 10.1 | ultsim | 5.38 |
