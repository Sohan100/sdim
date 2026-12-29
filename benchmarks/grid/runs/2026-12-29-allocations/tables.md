# Allocation and mapping checks

## Requests over 64 KiB

Each row covers four fresh workers. The two profiler modes observe overlapping work. A blank release event means the observed interval ended without a matching release in that trace.

| Profiler | Phase | Source read | Compilation | Arena maps | Module init | Circuit growth | Total | Without observed release |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| system | native | 8 | 484 | 16 | 4 | 0 | 512 | 20 |
| system | setup | 16 | 1084 | 16 | 0 | 32 | 1148 | 19 |
| Python | native | 8 | 484 | 0 | 4 | 0 | 496 | 4 |
| Python | setup | 16 | 1084 | 0 | 0 | 32 | 1132 | 4 |

## Loading Python source and setting up the case

Medians in KiB from 12 fresh workers per group. Segment, loader and source-file rows describe the same interval at different levels. Compare the control and instrumented workers separately.

| Phase | Worker | Scope | Point | Anonymous | Heap | Unnamed | RSS |
|---|---|---|---|---:|---:|---:|---:|
| native | control | phase | total | 10,720 | 6,356 | 4,344 | 16,770 |
| native | maps | phase | total | 9,826 | 6,472 | 3,340 | 16,108 |
| native | maps | segment | backend_import | 9,794 | 6,472 | 3,328 | 9,834 |
| native | maps | segment | backend_call | 32 | 0 | 12 | 6,312 |
| native | maps | loader | import | 32 | 0 | 12 | 6,304 |
| native | maps | loader | get_code | 0 | 0 | 0 | 0 |
| native | maps | loader | source_to_code | 9,794 | 6,472 | 3,328 | 9,802 |
| native | maps | loader | outside | 0 | 0 | 0 | 8 |
| native | maps | source_to_code | sdim.circuit | 9,784 | 6,472 | 3,318 | 9,792 |
| setup | control | phase | total | 13,870 | 10,628 | 3,288 | 14,046 |
| setup | maps | phase | total | 14,864 | 10,530 | 4,304 | 15,040 |
| setup | maps | segment | program_import | 14,864 | 10,530 | 4,304 | 15,024 |
| setup | maps | segment | to_sdim | 0 | 0 | 0 | 16 |
| setup | maps | segment | program_case | 0 | 0 | 0 | 0 |
| setup | maps | loader | import | 12 | 0 | 12 | 156 |
| setup | maps | loader | get_code | 0 | 0 | 0 | 0 |
| setup | maps | loader | source_to_code | 14,852 | 10,530 | 4,292 | 14,868 |
| setup | maps | loader | outside | 0 | 0 | 0 | 16 |
| setup | maps | source_to_code | sdim.program | 14,812 | 10,530 | 4,282 | 14,820 |

## Traced Python allocations

Independent tracemalloc workers. Values are medians in MiB. Peak and live bytes overlap.

| Phase | Live at the end | Peak during the interval |
|---|---:|---:|
| native | 1.751 | 14.184 |
| setup | 2.583 | 22.570 |

## Changing which Python modules have cached bytecode

Each row gives the medians of 24 fresh processes, in MiB. C denotes circuit, P denotes program and F denotes _frame_forward. The last two columns match the same distance, step, repetition and order to a source-only worker.

| Cached | Native phase | Setup phase | From lazy import through setup | Paired change | Lower than source |
|---|---:|---:|---:|---:|---:|
| None | 10.434 | 13.578 | 24.834 | +0.000 | 0/24 |
| C | 0.410 | 21.930 | 24.754 | -0.061 | 20/24 |
| P | 10.434 | 0.418 | 11.758 | -13.270 | 24/24 |
| CP | 0.416 | 5.961 | 9.008 | -16.053 | 24/24 |
| F | 10.434 | 13.656 | 24.838 | +0.000 | 9/24 |
| CF | 0.410 | 21.930 | 24.754 | -0.049 | 19/24 |
| PF | 10.434 | 0.328 | 11.713 | -13.291 | 24/24 |
| CPF | 0.414 | 4.432 | 7.480 | -17.576 | 24/24 |

## Reclaimable anonymous memory

Separate endpoint workers. Values are median changes in MiB, with eight matched comparisons per row. A negative change means fewer pages were reclaimable at the later endpoint.

| Revision | Bytecode | Phase | Extra reclaimable | Of which on the heap |
|---|---|---|---:|---:|
| 7cc27865 | source | native | +5.297 | +5.297 |
| 7cc27865 | source | setup | +8.900 | +8.900 |
| 7cc27865 | compiled | native | -0.730 | -0.730 |
| 7cc27865 | compiled | setup | -0.605 | -0.605 |
| 3def83e3 | source | native | +5.281 | +5.281 |
| 3def83e3 | source | setup | +9.691 | +9.691 |
| 3def83e3 | compiled | native | -0.742 | -0.742 |
| 3def83e3 | compiled | setup | -0.598 | -0.598 |
