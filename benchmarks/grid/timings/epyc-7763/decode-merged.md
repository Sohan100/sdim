# decode-merged

SDIM revision `b27a61e3371556af69daf5a9064c52b188c7ae4c`.

Run the grid with `--threads 1 --tools sdim,pymatching --circuits rot-d5,rot-d11,rot-d11-p0.01,rot-d21 --steps decoder_setup,decode --batches 64,1024,65536`. The [protocol](README.md) describes the common flags and environment.

Across both orders there were 64 measurements, 0 unsupported cases and 0 cases above the size limit.

| Circuit | Threads | Step | Shots | Form | Tool | Unit | SDIM first | SDIM last |
|---|---:|---|---:|---|---|---|---:|---:|
| rot-d11 | 1 | decode | 1024 | — | pymatching | µs/shot | 5.002896 | 5.049177 |
| rot-d11 | 1 | decode | 1024 | — | sdim | µs/shot | 2.000877 | 2.021345 |
| rot-d11 | 1 | decode | 64 | — | pymatching | µs/shot | 4.674036 | 4.672395 |
| rot-d11 | 1 | decode | 64 | — | sdim | µs/shot | 7.193323 | 7.20756 |
| rot-d11 | 1 | decode | 65536 | — | pymatching | µs/shot | 5.084998 | 5.077369 |
| rot-d11 | 1 | decode | 65536 | — | sdim | µs/shot | 1.953891 | 1.954663 |
| rot-d11 | 1 | decoder_setup | — | — | pymatching | µs/call | 25949.27 | 24603.85 |
| rot-d11 | 1 | decoder_setup | — | — | sdim | µs/call | 7049.172 | 7099.526 |
| rot-d11-p0.01 | 1 | decode | 1024 | — | pymatching | µs/shot | 114.203 | 113.7128 |
| rot-d11-p0.01 | 1 | decode | 1024 | — | sdim | µs/shot | 42.36831 | 44.28727 |
| rot-d11-p0.01 | 1 | decode | 64 | — | pymatching | µs/shot | 115.5362 | 115.5783 |
| rot-d11-p0.01 | 1 | decode | 64 | — | sdim | µs/shot | 42.96654 | 46.56955 |
| rot-d11-p0.01 | 1 | decode | 65536 | — | pymatching | µs/shot | 114.4017 | 114.3002 |
| rot-d11-p0.01 | 1 | decode | 65536 | — | sdim | µs/shot | 42.41659 | 42.33216 |
| rot-d11-p0.01 | 1 | decoder_setup | — | — | pymatching | µs/call | 24271.12 | 24296.04 |
| rot-d11-p0.01 | 1 | decoder_setup | — | — | sdim | µs/call | 6996.753 | 7413.689 |
| rot-d21 | 1 | decode | 1024 | — | pymatching | µs/shot | 40.81905 | 40.91486 |
| rot-d21 | 1 | decode | 1024 | — | sdim | µs/shot | 15.79128 | 15.59995 |
| rot-d21 | 1 | decode | 64 | — | pymatching | µs/shot | 41.05219 | 40.73973 |
| rot-d21 | 1 | decode | 64 | — | sdim | µs/shot | 58.02237 | 58.23326 |
| rot-d21 | 1 | decode | 65536 | — | pymatching | µs/shot | 41.37889 | 41.54785 |
| rot-d21 | 1 | decode | 65536 | — | sdim | µs/shot | 15.39454 | 15.11986 |
| rot-d21 | 1 | decoder_setup | — | — | pymatching | µs/call | 189318.3 | 186859.3 |
| rot-d21 | 1 | decoder_setup | — | — | sdim | µs/call | 84215.43 | 83905.95 |
| rot-d5 | 1 | decode | 1024 | — | pymatching | µs/shot | 0.3631597 | 0.3593068 |
| rot-d5 | 1 | decode | 1024 | — | sdim | µs/shot | 0.08383884 | 0.08430113 |
| rot-d5 | 1 | decode | 64 | — | pymatching | µs/shot | 0.3482241 | 0.344676 |
| rot-d5 | 1 | decode | 64 | — | sdim | µs/shot | 0.5530829 | 0.5457717 |
| rot-d5 | 1 | decode | 65536 | — | pymatching | µs/shot | 0.3690604 | 0.3617226 |
| rot-d5 | 1 | decode | 65536 | — | sdim | µs/shot | 0.1200418 | 0.1200198 |
| rot-d5 | 1 | decoder_setup | — | — | pymatching | µs/call | 1863.261 | 1864.477 |
| rot-d5 | 1 | decoder_setup | — | — | sdim | µs/call | 708.9848 | 706.1769 |

## Comparison with each tool

The verdict uses unrounded times in both orders. A tie includes cases that switched order.

| Threads | Tool | Faster | Tie | Slower | No SDIM time | One order |
|---:|---|---:|---:|---:|---:|---:|
| 1 | pymatching | 13 | 0 | 3 | 0 | 0 |
