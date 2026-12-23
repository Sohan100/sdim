# decode-base

SDIM revision `750c0bfead752161ee872453d38aab1239e8a3a5`.

Run the grid with `--threads 1 --tools sdim,pymatching --circuits rot-d5,rot-d11,rot-d11-p0.01,rot-d21 --steps decoder_setup,decode --batches 64,1024,65536`. The [protocol](README.md) describes the common flags and environment.

Across both orders there were 64 measurements, 0 unsupported cases and 0 cases above the size limit.

| Circuit | Threads | Step | Shots | Form | Tool | Unit | SDIM first | SDIM last |
|---|---:|---|---:|---|---|---|---:|---:|
| rot-d11 | 1 | decode | 1024 | — | pymatching | µs/shot | 5.059412 | 5.066924 |
| rot-d11 | 1 | decode | 1024 | — | sdim | µs/shot | 1.974922 | 1.971227 |
| rot-d11 | 1 | decode | 64 | — | pymatching | µs/shot | 4.684714 | 4.76006 |
| rot-d11 | 1 | decode | 64 | — | sdim | µs/shot | 7.173918 | 7.130477 |
| rot-d11 | 1 | decode | 65536 | — | pymatching | µs/shot | 5.123299 | 5.13288 |
| rot-d11 | 1 | decode | 65536 | — | sdim | µs/shot | 1.930164 | 1.924576 |
| rot-d11 | 1 | decoder_setup | — | — | pymatching | µs/call | 25747.65 | 26010.05 |
| rot-d11 | 1 | decoder_setup | — | — | sdim | µs/call | 4742.31 | 4653.849 |
| rot-d11-p0.01 | 1 | decode | 1024 | — | pymatching | µs/shot | 113.3947 | 113.6191 |
| rot-d11-p0.01 | 1 | decode | 1024 | — | sdim | µs/shot | 41.84569 | 42.2316 |
| rot-d11-p0.01 | 1 | decode | 64 | — | pymatching | µs/shot | 116.8637 | 115.6416 |
| rot-d11-p0.01 | 1 | decode | 64 | — | sdim | µs/shot | 42.33166 | 42.70728 |
| rot-d11-p0.01 | 1 | decode | 65536 | — | pymatching | µs/shot | 114.2215 | 114.2719 |
| rot-d11-p0.01 | 1 | decode | 65536 | — | sdim | µs/shot | 41.83777 | 42.05515 |
| rot-d11-p0.01 | 1 | decoder_setup | — | — | pymatching | µs/call | 24235.01 | 24326.63 |
| rot-d11-p0.01 | 1 | decoder_setup | — | — | sdim | µs/call | 4634.255 | 4619.288 |
| rot-d21 | 1 | decode | 1024 | — | pymatching | µs/shot | 41.06374 | 40.99705 |
| rot-d21 | 1 | decode | 1024 | — | sdim | µs/shot | 15.04441 | 15.01071 |
| rot-d21 | 1 | decode | 64 | — | pymatching | µs/shot | 40.78637 | 40.53651 |
| rot-d21 | 1 | decode | 64 | — | sdim | µs/shot | 57.51413 | 57.99257 |
| rot-d21 | 1 | decode | 65536 | — | pymatching | µs/shot | 41.21616 | 41.49812 |
| rot-d21 | 1 | decode | 65536 | — | sdim | µs/shot | 14.69068 | 14.87599 |
| rot-d21 | 1 | decoder_setup | — | — | pymatching | µs/call | 188401.7 | 187203.6 |
| rot-d21 | 1 | decoder_setup | — | — | sdim | µs/call | 43542.44 | 43967.32 |
| rot-d5 | 1 | decode | 1024 | — | pymatching | µs/shot | 0.3615501 | 0.3634123 |
| rot-d5 | 1 | decode | 1024 | — | sdim | µs/shot | 0.08806337 | 0.0863982 |
| rot-d5 | 1 | decode | 64 | — | pymatching | µs/shot | 0.3552811 | 0.3430552 |
| rot-d5 | 1 | decode | 64 | — | sdim | µs/shot | 0.5409278 | 0.5534339 |
| rot-d5 | 1 | decode | 65536 | — | pymatching | µs/shot | 0.364279 | 0.3676718 |
| rot-d5 | 1 | decode | 65536 | — | sdim | µs/shot | 0.1206883 | 0.1204352 |
| rot-d5 | 1 | decoder_setup | — | — | pymatching | µs/call | 1862.795 | 1857.333 |
| rot-d5 | 1 | decoder_setup | — | — | sdim | µs/call | 502.8436 | 506.1683 |

## Comparison with each tool

The verdict uses unrounded times in both orders. A tie includes cases that switched order.

| Threads | Tool | Faster | Tie | Slower | No SDIM time | One order |
|---:|---|---:|---:|---:|---:|---:|
| 1 | pymatching | 13 | 0 | 3 | 0 | 0 |
