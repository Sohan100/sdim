Times are in ms unless marked: median of all processes (fastest to slowest, n = processes).

### T2 one Pauli string, 1 thread

Paper up to 1e8 qubits, here up to 3e5 qubits (Python-side circuit objects of 2e8 gates).

| Size | Call | Kind | sdim | sdim-avx2 | sdim-symbols | sdim-batched | sdim-direct | sdim-direct-signs | stim | ultsim | sdim against |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 100 | one string | new | - | - | - | - | 0.0328 (0.03 to 0.0377, n=10) | 0.0535 (0.0495 to 0.057, n=10) | 0.0927 (0.0882 to 0.0947, n=10) | 0.0543 (0.0478 to 0.0583, n=10) |  |
| 100 | one string | prepared | - | - | - | - | 0.006 (0.00591 to 0.0061, n=10) | 0.00787 (0.00777 to 0.00794, n=10) | 0.0489 (0.0486 to 0.0494, n=10) | 0.00717 (0.00697 to 0.00732, n=10) |  |
| 300 | one string | new | - | - | - | - | 0.055 (0.0473 to 0.0969, n=10) | 0.0741 (0.066 to 0.138, n=10) | 0.333 (0.294 to 0.44, n=10) | 0.0729 (0.0663 to 0.0942, n=10) |  |
| 300 | one string | prepared | - | - | - | - | 0.0152 (0.0151 to 0.0154, n=10) | 0.0171 (0.0169 to 0.0173, n=10) | 0.16 (0.16 to 0.161, n=10) | 0.0112 (0.0111 to 0.0113, n=10) |  |
| 1000 | one string | new | - | - | - | - | 0.101 (0.0922 to 0.165, n=10) | 0.117 (0.106 to 0.173, n=10) | 0.935 (0.842 to 1, n=10) | 0.111 (0.101 to 0.16, n=10) |  |
| 1000 | one string | prepared | - | - | - | - | 0.0469 (0.0468 to 0.049, n=10) | 0.0493 (0.0489 to 0.0509, n=10) | 0.608 (0.606 to 0.612, n=10) | 0.0266 (0.0264 to 0.028, n=10) |  |
| 3000 | one string | new | - | - | - | - | 0.242 (0.209 to 0.283, n=10) | 0.265 (0.234 to 0.335, n=10) | 2.67 (2.63 to 2.81, n=10) | 0.216 (0.194 to 0.26, n=10) |  |
| 3000 | one string | prepared | - | - | - | - | 0.142 (0.141 to 0.146, n=10) | 0.147 (0.146 to 0.157, n=10) | 1.94 (1.93 to 1.95, n=10) | 0.101 (0.0993 to 0.102, n=10) |  |
| 10000 | one string | new | - | - | - | - | 0.84 (0.741 to 0.878, n=10) | 0.858 (0.786 to 0.892, n=10) | 8.68 (8.4 to 9.71, n=10) | 0.554 (0.501 to 0.612, n=10) |  |
| 10000 | one string | prepared | - | - | - | - | 0.504 (0.501 to 0.516, n=10) | 0.519 (0.515 to 0.523, n=10) | 6.53 (6.5 to 6.61, n=10) | 0.366 (0.359 to 0.379, n=10) |  |
| 30000 | one string | new | - | - | - | - | 2.4 (2.35 to 2.53, n=10) | 2.47 (2.4 to 2.69, n=10) | 27.1 (26.4 to 29, n=10) | 1.59 (1.51 to 1.89, n=10) |  |
| 30000 | one string | prepared | - | - | - | - | 1.53 (1.51 to 1.54, n=10) | 1.54 (1.54 to 1.56, n=10) | 21.2 (20.6 to 21.8, n=10) | 1.11 (1.1 to 1.12, n=10) |  |
| 100000 | one string | new | - | - | - | - | 8.09 (7.83 to 9.13, n=10) | 8.1 (8 to 8.24, n=10) | 88.2 (87.3 to 89.2, n=10) | 4.93 (4.86 to 5.8, n=10) |  |
| 100000 | one string | prepared | - | - | - | - | 5.84 (5.52 to 8.02, n=10) | 5.9 (5.54 to 7.2, n=10) | 88 (87.5 to 89.1, n=10) | 3.78 (3.76 to 4.26, n=10) |  |
| 300000 | one string | new | - | - | - | - | 25.4 (24.8 to 25.9, n=10) | 25.5 (24.5 to 26, n=10) | 270 (266 to 273, n=10) | 14.7 (14.6 to 15, n=10) |  |
| 300000 | one string | prepared | - | - | - | - | 24.9 (24.2 to 25.8, n=10) | 25 (23.9 to 25.6, n=10) | 269 (267 to 272, n=10) | 14.3 (12.5 to 14.9, n=10) |  |

### T7 all generators, 1 thread

Paper up to 1.5e6 qubits, here up to 10,000 qubits (time of five runs of four tools).

| Size | Call | Kind | sdim | sdim-avx2 | sdim-symbols | sdim-batched | sdim-direct | sdim-direct-signs | stim | ultsim | sdim against |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 100 | all n generators | new | - | - | - | - | 0.615 (0.595 to 1.02, n=10) | 0.675 (0.629 to 0.891, n=10) | 0.377 (0.347 to 0.384, n=10) | 0.142 (0.128 to 0.167, n=10) |  |
| 100 | all n generators | prepared | - | - | - | - | 0.0139 (0.0138 to 0.0141, n=10) | 0.0178 (0.0175 to 0.0179, n=10) | 0.323 (0.323 to 0.324, n=10) | 0.0296 (0.0292 to 0.0302, n=10) |  |
| 300 | all n generators | new | - | - | - | - | 0.675 (0.636 to 0.786, n=10) | 0.708 (0.66 to 0.753, n=10) | 1.93 (1.92 to 1.98, n=10) | 0.199 (0.187 to 0.229, n=10) |  |
| 300 | all n generators | prepared | - | - | - | - | 0.022 (0.0219 to 0.0226, n=10) | 0.0294 (0.0292 to 0.0299, n=10) | 1.89 (1.89 to 1.9, n=10) | 0.091 (0.0906 to 0.106, n=10) |  |
| 1000 | all n generators | new | - | - | - | - | 0.84 (0.801 to 1.02, n=10) | 0.867 (0.823 to 0.907, n=10) | 14.7 (14.5 to 15.8, n=10) | 0.416 (0.38 to 0.488, n=10) |  |
| 1000 | all n generators | prepared | - | - | - | - | 0.0752 (0.0748 to 0.082, n=10) | 0.102 (0.101 to 0.107, n=10) | 14.5 (14.4 to 14.7, n=10) | 0.261 (0.26 to 0.268, n=10) |  |
| 3000 | all n generators | new | - | - | - | - | 1.82 (1.74 to 1.92, n=10) | 2.23 (2.15 to 2.5, n=10) | 125 (124 to 126, n=10) | 1.86 (1.81 to 2.21, n=10) |  |
| 3000 | all n generators | prepared | - | - | - | - | 0.933 (0.926 to 0.948, n=10) | 1.15 (1.14 to 1.16, n=10) | 123 (122 to 124, n=10) | 1.54 (1.51 to 1.57, n=10) |  |
| 10000 | all n generators | new | - | - | - | - | 12.7 (12.4 to 13, n=10) | 16.9 (15.7 to 19.2, n=10) | 1.43 s (1.4 s to 1.49 s, n=10) | 35.5 (34.9 to 37, n=10) |  |
| 10000 | all n generators | prepared | - | - | - | - | 9.33 (9.06 to 9.65, n=10) | 11.2 (11 to 11.5, n=10) | 1.4 s (1.38 s to 1.44 s, n=10) | 30.4 (27.5 to 31.8, n=10) |  |

## sdim's losses, largest gap first

| sdim/other | Threads | Table | Size | Call | Kind | Other | sdim | other |
|---:|---:|---|---:|---|---|---|---:|---:|

## Won, tied, unclear and lost cells by column

| Column | Threads | Kind | Against Stim | Against ultsim |
|---|---:|---|---|---|
| sdim-direct | 1 | new | 12 win, 0 tie, 0 unclear, 1 loss | 4 win, 0 tie, 1 unclear, 8 loss |
| sdim-direct | 1 | prepared | 13 win, 0 tie, 0 unclear, 0 loss | 6 win, 0 tie, 0 unclear, 7 loss |
| sdim-direct-signs | 1 | new | 12 win, 0 tie, 0 unclear, 1 loss | 1 win, 1 tie, 2 unclear, 9 loss |
| sdim-direct-signs | 1 | prepared | 13 win, 0 tie, 0 unclear, 0 loss | 5 win, 0 tie, 0 unclear, 8 loss |

## Worst cells at one thread, with the best sdim column

| Factor | Threads | Cell | Call | Kind | Best sdim | Time | Best other | Time |
|---:|---:|---|---|---|---|---:|---|---:|
| 4.35 | 1 | generators-100 | all n generators | new | sdim-direct | 0.615 | ultsim | 0.142 |
| 3.39 | 1 | generators-300 | all n generators | new | sdim-direct | 0.675 | ultsim | 0.199 |
| 2.02 | 1 | generators-1000 | all n generators | new | sdim-direct | 0.84 | ultsim | 0.416 |
| 1.76 | 1 | pauli-1000 | one string | prepared | sdim-direct | 0.0469 | ultsim | 0.0266 |
| 1.75 | 1 | pauli-300000 | one string | prepared | sdim-direct | 24.9 | ultsim | 14.3 |
| 1.73 | 1 | pauli-300000 | one string | new | sdim-direct | 25.4 | ultsim | 14.7 |
| 1.64 | 1 | pauli-100000 | one string | new | sdim-direct | 8.09 | ultsim | 4.93 |
| 1.55 | 1 | pauli-100000 | one string | prepared | sdim-direct | 5.84 | ultsim | 3.78 |
| 1.52 | 1 | pauli-10000 | one string | new | sdim-direct | 0.84 | ultsim | 0.554 |
| 1.51 | 1 | pauli-30000 | one string | new | sdim-direct | 2.4 | ultsim | 1.59 |
