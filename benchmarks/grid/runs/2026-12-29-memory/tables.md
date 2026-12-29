# Frame and measurement memory by cell

All sizes are MiB, except the final column of the payload tables. See the [methods and limitations](README.md).
The original fields use the two tool orders. The main cell tables report medians from three fresh workers per cell.
The order of a pair of values is reset, then peak. A smaller peak than a simultaneous sum of resident pages can
occur because Linux updates the process status counters in batches.

## Imports, in separate workers

The change column takes the median of the changes within each worker. File pages exclude anonymous copies.

| After | All pages | Change | NumPy files | SDIM extension | Python runtime | Anonymous | Other files |
|---|---:|---:|---:|---:|---:|---:|---:|
| worker | 14.984 | - | 0.000 | 0.000 | 2.844 | 9.691 | 2.447 |
| numpy | 31.590 | 16.623 | 3.955 | 0.000 | 3.359 | 20.301 | 4.018 |
| sdim | 31.613 | 0.023 | 3.955 | 0.000 | 3.383 | 20.301 | 4.018 |
| native | 48.107 | 16.576 | 3.955 | 6.086 | 3.469 | 30.807 | 4.018 |
| versions | 48.330 | 0.191 | 3.955 | 6.117 | 3.633 | 30.834 | 4.018 |
| reset | 51.562 | 3.250 | 5.750 | 6.117 | 4.164 | 31.609 | 4.018 |
| setup | 65.162 | 13.742 | 5.875 | 6.117 | 4.211 | 44.961 | 4.018 |

## Memory at reset and with the output live

Each cell contributes once to a group median. The two stages use separate file and anonymous page counts.
Direct Python counts come from traced allocations in different workers. They overlap with the page totals.

| Circuit | Step | Stage | All pages | NumPy files | SDIM extension | Anonymous | Direct Python | Python with SDIM caller |
|---|---|---|---:|---:|---:|---:|---:|---:|
| rot-d3 | frame_sample | reset | 51.086 | 5.750 | 5.891 | 31.598 | 0.234 | 0.008 |
| rot-d3 | frame_sample | live | 65.895 | 5.875 | 6.938 | 45.191 | 0.741 | 0.058 |
| rot-d3 | measure_sample | reset | 51.133 | 5.723 | 5.816 | 31.598 | 0.234 | 0.008 |
| rot-d3 | measure_sample | live | 66.918 | 5.848 | 7.449 | 45.223 | 0.720 | 0.057 |
| rot-d11 | frame_sample | reset | 51.459 | 5.723 | 5.881 | 31.916 | 0.234 | 0.008 |
| rot-d11 | frame_sample | live | 67.533 | 5.848 | 6.875 | 46.572 | 1.129 | 0.058 |
| rot-d11 | measure_sample | reset | 51.330 | 5.662 | 5.875 | 31.918 | 0.234 | 0.008 |
| rot-d11 | measure_sample | live | 68.404 | 5.787 | 7.502 | 47.141 | 1.108 | 0.057 |

## rot-d3 frame_sample

The first three pairs are Linux process counters. The next three entries use mapped resident pages.
Returned bytes follow the actual array shapes. The last column is selected capacity reported by the native plan.

| Shots | Layout | Original 0 | Original 1 | Probe | Setup minus reset | Live minus setup | Released minus setup | Output | Plan KiB |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | default | 46.00 / 62.00 | 46.00 / 62.00 | 48.00 / 64.00 | 13.727 | 0.902 | 0.910 | 0.000024 | 6.19 |
| 1 | packed | 46.00 / 62.00 | 46.00 / 62.00 | 48.00 / 64.00 | 13.715 | 0.965 | 0.973 | 0.000004 | 6.19 |
| 1 | int64 | 46.00 / 62.00 | 48.00 / 64.00 | 48.00 / 64.00 | 13.695 | 0.855 | 0.863 | 0.000191 | 6.19 |
| 64 | default | 48.00 / 64.00 | 46.00 / 62.00 | 48.00 / 64.00 | 13.727 | 0.840 | 0.848 | 0.001526 | 6.19 |
| 64 | packed | 46.00 / 62.00 | 46.00 / 62.00 | 50.00 / 64.00 | 13.656 | 0.902 | 0.910 | 0.000244 | 6.19 |
| 64 | int64 | 46.00 / 62.00 | 46.00 / 62.00 | 48.00 / 64.00 | 13.664 | 0.965 | 0.977 | 0.012207 | 6.19 |
| 1,024 | default | 46.00 / 62.00 | 46.00 / 62.00 | 48.00 / 64.00 | 13.730 | 0.973 | 0.980 | 0.024414 | 12.47 |
| 1,024 | packed | 46.00 / 62.00 | 46.00 / 62.00 | 48.00 / 64.00 | 13.723 | 0.906 | 0.914 | 0.003906 | 12.47 |
| 1,024 | int64 | 46.00 / 62.00 | 46.00 / 62.00 | 48.00 / 64.00 | 13.777 | 1.105 | 1.113 | 0.195312 | 12.47 |
| 65,536 | default | 46.00 / 62.00 | 46.00 / 62.00 | 48.00 / 66.00 | 13.730 | 2.543 | 2.551 | 1.562500 | 12.47 |
| 65,536 | packed | 46.00 / 62.00 | 46.00 / 62.00 | 48.00 / 64.00 | 13.723 | 1.293 | 1.301 | 0.250000 | 12.47 |
| 65,536 | int64 | 46.00 / 70.14 | 46.00 / 70.48 | 48.00 / 77.48 | 13.727 | 13.484 | 13.492 | 12.500000 | 12.47 |
| 1,048,576 | default | 46.00 / 83.71 | 46.00 / 83.65 | 48.00 / 88.57 | 13.777 | 25.922 | 25.930 | 25.000000 | 12.47 |
| 1,048,576 | packed | 46.00 / 63.09 | 46.00 / 62.00 | 50.00 / 68.27 | 13.777 | 4.734 | 4.742 | 4.000000 | 12.47 |
| 1,048,576 | int64 | 46.00 / 258.13 | 48.00 / 258.35 | 48.00 / 263.79 | 13.715 | 201.012 | 201.020 | 200.000000 | 12.47 |

## rot-d3 measure_sample

The first three pairs are Linux process counters. The next three entries use mapped resident pages.
Returned bytes follow the actual array shapes. The last column is selected capacity reported by the native plan.

| Shots | Layout | Original 0 | Original 1 | Probe | Setup minus reset | Live minus setup | Released minus setup | Output | Plan KiB |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | default | 46.00 / 62.00 | 46.00 / 62.00 | 48.00 / 64.00 | 13.777 | 1.523 | 1.531 | 0.000063 | 5.97 |
| 1 | packed | 46.00 / 62.00 | 46.00 / 62.00 | 48.00 / 64.00 | 13.758 | 1.582 | 1.590 | 0.000009 | 5.97 |
| 1 | int64 | 46.00 / 62.00 | 46.00 / 62.00 | 48.00 / 64.00 | 13.668 | 1.680 | 1.691 | 0.000504 | 5.97 |
| 64 | default | 46.00 / 62.00 | 48.00 / 64.00 | 48.00 / 64.00 | 13.777 | 1.727 | 1.734 | 0.004028 | 5.97 |
| 64 | packed | 46.00 / 62.00 | 46.00 / 62.00 | 48.00 / 64.00 | 13.730 | 1.582 | 1.594 | 0.000549 | 5.97 |
| 64 | int64 | 46.00 / 62.00 | 46.00 / 62.00 | 48.00 / 64.00 | 13.727 | 1.461 | 1.469 | 0.032227 | 5.97 |
| 1,024 | default | 46.00 / 62.00 | 48.00 / 64.00 | 48.00 / 64.00 | 13.723 | 1.492 | 1.500 | 0.064453 | 11.93 |
| 1,024 | packed | 46.00 / 62.00 | 46.00 / 62.00 | 48.00 / 64.00 | 13.730 | 1.273 | 1.281 | 0.008789 | 11.93 |
| 1,024 | int64 | 46.00 / 62.00 | 46.00 / 62.00 | 48.00 / 64.00 | 13.730 | 2.234 | 2.242 | 0.515625 | 11.93 |
| 65,536 | default | 46.00 / 62.53 | 46.00 / 62.73 | 48.00 / 67.91 | 13.727 | 5.840 | 5.848 | 4.125000 | 11.93 |
| 65,536 | packed | 48.00 / 64.00 | 46.00 / 62.00 | 48.00 / 64.00 | 13.762 | 2.227 | 2.234 | 0.562500 | 11.93 |
| 65,536 | int64 | 46.00 / 93.35 | 48.00 / 92.66 | 48.00 / 100.02 | 13.777 | 36.332 | 36.340 | 33.000000 | 11.93 |
| 1,048,576 | default | 46.00 / 125.87 | 46.00 / 125.70 | 48.00 / 132.02 | 13.727 | 68.922 | 68.930 | 66.000000 | 11.93 |
| 1,048,576 | packed | 46.00 / 66.45 | 46.00 / 67.04 | 48.00 / 73.65 | 13.727 | 10.660 | 10.668 | 9.000000 | 11.93 |
| 1,048,576 | int64 | 46.00 / 588.00 | 46.00 / 587.69 | 48.00 / 594.32 | 13.727 | 531.035 | 531.086 | 528.000000 | 11.93 |

## rot-d11 frame_sample

The first three pairs are Linux process counters. The next three entries use mapped resident pages.
Returned bytes follow the actual array shapes. The last column is selected capacity reported by the native plan.

| Shots | Layout | Original 0 | Original 1 | Probe | Setup minus reset | Live minus setup | Released minus setup | Output | Plan KiB |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | default | 46.00 / 62.00 | 46.00 / 62.00 | 50.00 / 66.00 | 15.500 | 1.188 | 1.195 | 0.001260 | 249.13 |
| 1 | packed | 46.00 / 62.00 | 46.00 / 62.00 | 48.00 / 64.00 | 13.953 | 0.953 | 0.961 | 0.000158 | 249.13 |
| 1 | int64 | 46.00 / 62.00 | 46.00 / 62.00 | 48.00 / 66.00 | 15.531 | 1.090 | 1.098 | 0.010078 | 249.13 |
| 64 | default | 46.00 / 62.00 | 46.00 / 62.00 | 48.00 / 64.00 | 13.961 | 1.203 | 1.211 | 0.080627 | 249.13 |
| 64 | packed | 46.00 / 62.00 | 46.00 / 62.00 | 48.00 / 64.00 | 14.016 | 1.012 | 1.020 | 0.010132 | 249.13 |
| 64 | int64 | 46.00 / 62.00 | 46.00 / 62.00 | 48.00 / 66.00 | 13.609 | 1.742 | 1.754 | 0.645020 | 249.13 |
| 1,024 | default | 46.00 / 62.00 | 48.00 / 64.00 | 48.00 / 66.00 | 13.531 | 2.316 | 2.324 | 1.290039 | 498.95 |
| 1,024 | packed | 46.00 / 62.00 | 46.00 / 62.00 | 48.00 / 64.00 | 13.938 | 1.020 | 1.027 | 0.162109 | 498.95 |
| 1,024 | int64 | 46.00 / 68.98 | 46.00 / 68.71 | 48.00 / 75.36 | 13.527 | 11.172 | 11.180 | 10.320312 | 498.95 |
| 65,536 | default | 46.00 / 142.11 | 46.00 / 142.43 | 48.00 / 149.19 | 13.938 | 84.629 | 84.637 | 82.562500 | 498.95 |
| 65,536 | packed | 48.00 / 69.55 | 46.00 / 68.97 | 48.00 / 75.20 | 14.004 | 11.359 | 11.367 | 10.375000 | 498.95 |
| 65,536 | int64 | 46.00 / 721.23 | 48.00 / 721.18 | 48.00 / 727.43 | 13.938 | 662.035 | 662.086 | 660.500000 | 498.95 |
| 1,048,576 | default | 46.00 / 1381.21 | 46.00 / 1381.27 | 48.00 / 1387.57 | 13.531 | 1323.230 | 1323.281 | 1321.000000 | 498.95 |
| 1,048,576 | packed | 46.00 / 225.76 | 46.00 / 225.76 | 48.00 / 233.30 | 13.953 | 168.441 | 168.449 | 166.000000 | 498.95 |

## rot-d11 measure_sample

The first three pairs are Linux process counters. The next three entries use mapped resident pages.
Returned bytes follow the actual array shapes. The last column is selected capacity reported by the native plan.

| Shots | Layout | Original 0 | Original 1 | Probe | Setup minus reset | Live minus setup | Released minus setup | Output | Plan KiB |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | default | 46.00 / 62.00 | 46.00 / 62.00 | 48.00 / 64.00 | 13.523 | 1.770 | 1.777 | 0.002748 | 286.84 |
| 1 | packed | 46.00 / 62.00 | 46.00 / 62.00 | 48.00 / 64.00 | 13.562 | 1.645 | 1.652 | 0.000344 | 286.84 |
| 1 | int64 | 46.00 / 62.00 | 46.00 / 62.00 | 48.00 / 66.00 | 15.500 | 1.703 | 1.711 | 0.021988 | 286.84 |
| 64 | default | 46.00 / 62.00 | 46.00 / 62.00 | 48.00 / 66.00 | 15.500 | 1.961 | 1.969 | 0.175903 | 286.84 |
| 64 | packed | 46.00 / 62.00 | 46.00 / 62.00 | 48.00 / 64.00 | 12.977 | 1.707 | 1.715 | 0.022034 | 286.84 |
| 64 | int64 | 46.00 / 62.00 | 46.00 / 62.00 | 48.00 / 66.00 | 13.539 | 3.344 | 3.352 | 1.407227 | 286.84 |
| 1,024 | default | 46.00 / 62.00 | 46.00 / 62.00 | 48.00 / 67.11 | 13.031 | 4.227 | 4.234 | 2.814453 | 543.42 |
| 1,024 | packed | 46.00 / 62.00 | 46.00 / 62.00 | 48.00 / 66.00 | 15.484 | 1.652 | 1.660 | 0.352539 | 543.42 |
| 1,024 | int64 | 46.00 / 81.75 | 46.00 / 82.10 | 48.00 / 87.60 | 12.969 | 24.648 | 24.656 | 22.515625 | 543.42 |
| 65,536 | default | 46.00 / 239.63 | 46.00 / 240.12 | 48.00 / 246.50 | 13.551 | 182.816 | 182.824 | 180.125000 | 543.42 |
| 65,536 | packed | 46.00 / 82.46 | 46.00 / 82.22 | 48.00 / 88.55 | 13.938 | 24.949 | 24.957 | 22.562500 | 543.42 |
| 65,536 | int64 | 46.00 / 1501.79 | 46.00 / 1501.40 | 48.00 / 1507.14 | 12.988 | 1444.133 | 1444.141 | 1441.000000 | 543.42 |
| 1,048,576 | default | 46.00 / 2941.36 | 48.00 / 2942.83 | 48.00 / 2948.54 | 15.500 | 2884.156 | 1.711 | 2882.000000 | 543.42 |
| 1,048,576 | packed | 46.00 / 421.22 | 48.00 / 421.39 | 48.00 / 427.11 | 13.520 | 363.719 | 363.727 | 361.000000 | 543.42 |

## Output allocation after two calls

A separate worker holds the program while releasing each result. The table shows the ordinary pool and
spare capacities, Linux LazyFree, the RSS decrease after disabling the pool and the second call’s reuse count.
Capacity is a virtual size. The size of the reclaimable subset depends on memory pressure.

| Circuit | Step | Shots | Layout | Ordinary | Spare | LazyFree | RSS decrease | Hits |
|---|---|---:|---|---:|---:|---:|---:|---:|
| rot-d3 | frame_sample | 65,536 | packed | 0.250 | 0.000 | 0.000 | 0.250 | 2 |
| rot-d3 | measure_sample | 65,536 | packed | 0.562 | 0.000 | 0.000 | 0.562 | 1 |
| rot-d3 | frame_sample | 1,048,576 | default | 25.000 | 0.000 | 0.000 | 25.000 | 2 |
| rot-d3 | measure_sample | 1,048,576 | default | 72.000 | 0.000 | 0.000 | 67.793 | 1 |
| rot-d11 | frame_sample | 65,536 | default | 88.062 | 0.000 | 0.000 | 83.598 | 2 |
| rot-d11 | measure_sample | 65,536 | default | 192.000 | 0.000 | 0.000 | 182.066 | 1 |
| rot-d11 | frame_sample | 1,048,576 | packed | 177.000 | 0.000 | 0.000 | 167.098 | 2 |
| rot-d11 | measure_sample | 1,048,576 | packed | 384.000 | 0.000 | 0.000 | 361.320 | 1 |
| rot-d11 | frame_sample | 262,144 | default | 352.250 | 0.000 | 0.000 | 330.691 | 2 |
| rot-d11 | measure_sample | 262,144 | default | 0.000 | 768.000 | 721.863 | 721.863 | 1 |
| rot-d11 | frame_sample | 1,048,576 | default | 1.000 | 1408.000 | 1321.113 | 1322.113 | 2 |
| rot-d11 | measure_sample | 1,048,576 | default | 0.000 | 0.000 | 0.000 | 0.000 | 0 |
