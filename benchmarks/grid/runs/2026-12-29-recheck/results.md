# Selected pairs by step and opponent

A lower ratio favors SDIM. For each pair, take the geometric mean of the two order ratios.
The last column is the median of those pair ratios, including wins and losses.

| Mode | Step | Opponent | Won | Level | Lost | Median ratio |
|---|---|---|---:|---:|---:|---:|
| first | dem_first | stim | 0 | 0 | 10 | 4.850 |
| first | dem_first | xtim | 0 | 0 | 13 | 6.846 |
| first | frame_first | stim | 12 | 0 | 8 | 0.425 |
| first | frame_first | xtim | 3 | 0 | 0 | 0.590 |
| first | frame_setup | stim | 12 | 0 | 0 | 0.366 |
| first | frame_setup | xtim | 2 | 0 | 0 | 0.018 |
| first | All | All | 29 | 0 | 31 | 1.121 |
| warm | dem_first | stim | 2 | 0 | 0 | 0.713 |
| warm | dem_sample | xtim | 2 | 0 | 0 | 0.757 |
| warm | dem_setup | stim | 2 | 0 | 0 | 0.747 |
| warm | frame_first | stim | 0 | 0 | 6 | 1.448 |
| warm | frame_sample | stim | 0 | 0 | 6 | 1.116 |
| warm | frame_sample | xtim | 3 | 0 | 0 | 0.380 |
| warm | frame_setup | stim | 0 | 0 | 5 | 1.491 |
| warm | loop_dem | stim | 0 | 0 | 2 | 101.429 |
| warm | one_shot | stim | 0 | 0 | 1 | 1.146 |
| warm | read | stim | 0 | 0 | 1 | 1.184 |
| warm | script | pymatching | 0 | 0 | 1 | 1.130 |
| warm | All | All | 9 | 0 | 22 | 1.130 |

## First calls still behind (31)

Output shows SDIM followed by the other tool in orders 0 and 1. A dash means the step has no such field.
Three ratios cover the original run and each new order. The last column combines the two new orders.

| Circuit | Step | Shots | Opponent | Output | Original | Order 0 | Order 1 | Combined |
|---|---|---:|---|---|---:|---:|---:|---:|
| rot-d3 | dem_first | 1 | xtim | packed → packed, packed | 19.722 | 17.015 | 18.660 | 17.818 |
| rep-d9 | dem_first | 1 | xtim | packed → packed, packed | 22.955 | 18.068 | 17.447 | 17.755 |
| rep-d9 | dem_first | 1024 | xtim | packed → packed, packed | 22.364 | 18.087 | 16.407 | 17.227 |
| rot-d3 | dem_first | 1024 | xtim | packed → packed, packed | 19.531 | 16.750 | 15.517 | 16.122 |
| rot-d3 | frame_first | 1024 | stim | packed → packed, packed | 9.316 | 9.549 | 9.428 | 9.489 |
| rep-d9 | frame_first | 1024 | stim | packed → packed, packed | 8.020 | 8.131 | 8.171 | 8.151 |
| rot-d5 | frame_first | 1024 | stim | packed → packed, packed | 6.971 | 7.129 | 7.622 | 7.372 |
| rot-d5 | dem_first | 1 | xtim | packed → packed, packed | 8.910 | 7.568 | 7.177 | 7.370 |
| rot-d5 | dem_first | 1024 | xtim | packed → packed, packed | 8.818 | 7.653 | 7.041 | 7.341 |
| fresh-rot-d5 | frame_first | 1024 | stim | packed → packed, packed | 6.842 | 7.134 | 7.223 | 7.178 |
| rot-d3 | dem_first | 1 | stim | packed → packed, packed | 8.292 | 7.081 | 6.962 | 7.021 |
| rot-d3 | dem_first | 65536 | xtim | packed → packed, packed | 8.332 | 7.201 | 6.508 | 6.846 |
| rep-d9 | dem_first | 1 | stim | packed → packed, packed | 8.315 | 6.962 | 6.717 | 6.838 |
| rot-d3 | dem_first | 1024 | stim | packed → packed, packed | 7.524 | 6.314 | 6.561 | 6.436 |
| rot-d5 | dem_first | 1 | stim | packed → packed, packed | 6.874 | 5.886 | 5.509 | 5.695 |
| rep-d9 | dem_first | 1024 | stim | packed → packed, packed | 6.514 | 5.489 | 5.521 | 5.505 |
| rep-d9 | dem_first | 65536 | xtim | packed → packed, packed | 5.900 | 5.037 | 4.502 | 4.762 |
| rot-d5 | dem_first | 1024 | stim | packed → packed, packed | 4.997 | 4.165 | 4.223 | 4.194 |
| rot-d5 | dem_first | 65536 | xtim | packed → packed, packed | 3.024 | 2.641 | 2.484 | 2.561 |
| rot-d11 | frame_first | 1024 | stim | packed → packed, packed | 1.852 | 1.902 | 1.914 | 1.908 |
| fresh-rot-d11 | frame_first | 1024 | stim | packed → packed, packed | 1.808 | 1.830 | 1.834 | 1.832 |
| rot-d11-biased | dem_first | 1 | stim | packed → packed, packed | 1.908 | 1.660 | 1.651 | 1.655 |
| rep-d81 | dem_first | 1024 | xtim | packed → packed, packed | 1.782 | 1.562 | 1.557 | 1.559 |
| rep-d81 | dem_first | 1 | stim | packed → packed, packed | 1.743 | 1.488 | 1.546 | 1.516 |
| rot-d11-biased | dem_first | 1 | xtim | packed → packed, packed | 1.751 | 1.496 | 1.496 | 1.496 |
| rep-d81 | dem_first | 1 | xtim | packed → packed, packed | 1.697 | 1.460 | 1.505 | 1.482 |
| rot-d11-biased | dem_first | 1024 | xtim | packed → packed, packed | 1.741 | 1.484 | 1.452 | 1.468 |
| rot-d11-biased | frame_first | 1024 | stim | packed → packed, packed | 1.559 | 1.410 | 1.413 | 1.412 |
| rot-d11-p0.01 | frame_first | 1024 | stim | packed → packed, packed | 1.308 | 1.139 | 1.198 | 1.168 |
| rot-d11-p0.01 | dem_first | 1 | stim | packed → packed, packed | 1.309 | 1.179 | 1.157 | 1.168 |
| rot-d11 | dem_first | 1 | stim | packed → packed, packed | 1.227 | 1.084 | 1.063 | 1.073 |

## Warm calls still behind (22)

Output shows SDIM followed by the other tool in orders 0 and 1. A dash means the step has no such field.
Three ratios cover the original run and each new order. The last column combines the two new orders.

| Circuit | Step | Shots | Opponent | Output | Original | Order 0 | Order 1 | Combined |
|---|---|---:|---|---|---:|---:|---:|---:|
| rot-d3-r5000 | loop_dem | - | stim | - | 170.228 | 192.343 | 167.196 | 179.329 |
| rot-d5-r1000 | loop_dem | - | stim | - | 24.402 | 23.322 | 23.739 | 23.529 |
| rot-d3 | frame_setup | - | stim | - | 2.455 | 2.135 | 1.935 | 2.033 |
| rot-d3 | frame_first | 1 | stim | packed → packed, packed | 2.379 | 2.042 | 1.961 | 2.001 |
| rep-d9 | frame_first | 1 | stim | packed → packed, packed | 2.015 | 1.885 | 1.703 | 1.792 |
| rep-d9 | frame_setup | - | stim | - | 2.045 | 1.841 | 1.700 | 1.769 |
| fresh-rot-d5 | frame_setup | - | stim | - | 1.581 | 1.489 | 1.492 | 1.491 |
| rot-d5 | frame_setup | - | stim | - | 1.708 | 1.472 | 1.449 | 1.460 |
| fresh-rot-d5 | frame_first | 1 | stim | packed → packed, packed | 1.492 | 1.449 | 1.451 | 1.450 |
| rot-d5 | frame_first | 1 | stim | packed → packed, packed | 1.643 | 1.444 | 1.448 | 1.446 |
| rot-d3 | frame_sample | 1 | stim | default → packed, default | 1.448 | 1.319 | 1.261 | 1.290 |
| rot-d3 | frame_sample | 1 | stim | packed → packed, packed | 1.414 | 1.325 | 1.232 | 1.278 |
| rot-d3-r5000 | read | - | stim | - | 1.227 | 1.266 | 1.106 | 1.184 |
| rep-d9 | one_shot | - | stim | - | 1.198 | 1.214 | 1.082 | 1.146 |
| rot-d11-p0.01 | frame_setup | - | stim | - | 1.104 | 1.184 | 1.108 | 1.145 |
| rot-d11-biased | script | - | pymatching | - | 1.179 | 1.193 | 1.069 | 1.130 |
| rep-d9 | frame_sample | 1 | stim | packed → packed, packed | 1.210 | 1.137 | 1.098 | 1.117 |
| rep-d9 | frame_sample | 1 | stim | default → packed, packed | 1.282 | 1.134 | 1.098 | 1.115 |
| rot-d11-p0.01 | frame_first | 1 | stim | packed → packed, packed | 1.107 | 1.108 | 1.094 | 1.101 |
| rot-d3 | frame_first | 1024 | stim | packed → packed, packed | 1.119 | 1.124 | 1.055 | 1.089 |
| rot-d11-p0.01 | frame_sample | 1 | stim | default → packed, packed | 1.066 | 1.096 | 1.046 | 1.071 |
| rot-d11-p0.01 | frame_sample | 1 | stim | packed → packed, packed | 1.057 | 1.090 | 1.043 | 1.066 |
