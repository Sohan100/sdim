# decoder-sweep

SDIM revision `bdfe4c9d2692a55e6a1a6bdddadd2c7ff8c1edfa`.

Run the grid with `--threads 1,4,16,64 --circuits rot-d5,rot-d11 --steps decoder_setup,decode --batches 1024,65536 --tools sdim,pymatching`. The [protocol](README.md) describes the common flags and environment.

Across both orders there were 96 measurements, 0 unsupported cases and 0 cases above the size limit.

| Circuit | Threads | Step | Shots | Form | Tool | Unit | SDIM first | SDIM last |
|---|---:|---|---:|---|---|---|---:|---:|
| rot-d11 | 1 | decode | 1024 | — | pymatching | µs/shot | 5.027746 | 5.091497 |
| rot-d11 | 1 | decode | 1024 | — | sdim | µs/shot | 2.073918 | 2.045471 |
| rot-d11 | 1 | decode | 65536 | — | pymatching | µs/shot | 5.117169 | 5.114823 |
| rot-d11 | 1 | decode | 65536 | — | sdim | µs/shot | 1.973491 | 1.995002 |
| rot-d11 | 1 | decoder_setup | — | — | pymatching | µs/call | 24034.55 | 25853.18 |
| rot-d11 | 1 | decoder_setup | — | — | sdim | µs/call | 4719.808 | 4726.599 |
| rot-d11 | 16 | decode | 1024 | — | pymatching | µs/shot | 5.046767 | 5.05718 |
| rot-d11 | 16 | decode | 1024 | — | sdim | µs/shot | 2.042005 | 2.047784 |
| rot-d11 | 16 | decode | 65536 | — | pymatching | µs/shot | 5.170506 | 5.175934 |
| rot-d11 | 16 | decode | 65536 | — | sdim | µs/shot | 1.972801 | 1.972141 |
| rot-d11 | 16 | decoder_setup | — | — | pymatching | µs/call | 25809.57 | 25739.25 |
| rot-d11 | 16 | decoder_setup | — | — | sdim | µs/call | 4781.062 | 5444.097 |
| rot-d11 | 4 | decode | 1024 | — | pymatching | µs/shot | 5.068865 | 5.082818 |
| rot-d11 | 4 | decode | 1024 | — | sdim | µs/shot | 2.054956 | 2.043361 |
| rot-d11 | 4 | decode | 65536 | — | pymatching | µs/shot | 5.17745 | 5.175872 |
| rot-d11 | 4 | decode | 65536 | — | sdim | µs/shot | 1.96392 | 1.979086 |
| rot-d11 | 4 | decoder_setup | — | — | pymatching | µs/call | 25707.34 | 25961.37 |
| rot-d11 | 4 | decoder_setup | — | — | sdim | µs/call | 4702.32 | 4785.872 |
| rot-d11 | 64 | decode | 1024 | — | pymatching | µs/shot | 5.042447 | 5.0498 |
| rot-d11 | 64 | decode | 1024 | — | sdim | µs/shot | 2.065905 | 2.035289 |
| rot-d11 | 64 | decode | 65536 | — | pymatching | µs/shot | 5.137764 | 5.14547 |
| rot-d11 | 64 | decode | 65536 | — | sdim | µs/shot | 1.989529 | 1.980074 |
| rot-d11 | 64 | decoder_setup | — | — | pymatching | µs/call | 25810.32 | 25744.9 |
| rot-d11 | 64 | decoder_setup | — | — | sdim | µs/call | 4737.213 | 4835.369 |
| rot-d5 | 1 | decode | 1024 | — | pymatching | µs/shot | 0.3637311 | 0.3638733 |
| rot-d5 | 1 | decode | 1024 | — | sdim | µs/shot | 0.3945888 | 0.4789045 |
| rot-d5 | 1 | decode | 65536 | — | pymatching | µs/shot | 0.3659647 | 0.3640444 |
| rot-d5 | 1 | decode | 65536 | — | sdim | µs/shot | 0.1212295 | 0.1303796 |
| rot-d5 | 1 | decoder_setup | — | — | pymatching | µs/call | 1843.291 | 1870.846 |
| rot-d5 | 1 | decoder_setup | — | — | sdim | µs/call | 499.7259 | 500.5847 |
| rot-d5 | 16 | decode | 1024 | — | pymatching | µs/shot | 0.3630624 | 0.3704278 |
| rot-d5 | 16 | decode | 1024 | — | sdim | µs/shot | 0.423588 | 0.4532474 |
| rot-d5 | 16 | decode | 65536 | — | pymatching | µs/shot | 0.3627052 | 0.3621808 |
| rot-d5 | 16 | decode | 65536 | — | sdim | µs/shot | 0.1218919 | 0.1221959 |
| rot-d5 | 16 | decoder_setup | — | — | pymatching | µs/call | 1876.348 | 1868.294 |
| rot-d5 | 16 | decoder_setup | — | — | sdim | µs/call | 505.3 | 501.9234 |
| rot-d5 | 4 | decode | 1024 | — | pymatching | µs/shot | 0.3605792 | 0.3569828 |
| rot-d5 | 4 | decode | 1024 | — | sdim | µs/shot | 0.4137776 | 0.3943093 |
| rot-d5 | 4 | decode | 65536 | — | pymatching | µs/shot | 0.3599591 | 0.3623216 |
| rot-d5 | 4 | decode | 65536 | — | sdim | µs/shot | 0.1224895 | 0.1213755 |
| rot-d5 | 4 | decoder_setup | — | — | pymatching | µs/call | 1870.447 | 1866.689 |
| rot-d5 | 4 | decoder_setup | — | — | sdim | µs/call | 507.2506 | 504.1742 |
| rot-d5 | 64 | decode | 1024 | — | pymatching | µs/shot | 0.3644006 | 0.3640962 |
| rot-d5 | 64 | decode | 1024 | — | sdim | µs/shot | 0.4133016 | 0.4149205 |
| rot-d5 | 64 | decode | 65536 | — | pymatching | µs/shot | 0.3668255 | 0.366996 |
| rot-d5 | 64 | decode | 65536 | — | sdim | µs/shot | 0.1218146 | 0.1225265 |
| rot-d5 | 64 | decoder_setup | — | — | pymatching | µs/call | 1875.074 | 1856.489 |
| rot-d5 | 64 | decoder_setup | — | — | sdim | µs/call | 505.5098 | 495.3676 |

## Comparison with each tool

The verdict uses unrounded times in both orders. A tie includes cases that switched order.

| Threads | Tool | Faster | Tie | Slower | No SDIM time | One order |
|---:|---|---:|---:|---:|---:|---:|
| 1 | pymatching | 5 | 0 | 1 | 0 | 0 |
| 4 | pymatching | 5 | 0 | 1 | 0 | 0 |
| 16 | pymatching | 5 | 0 | 1 | 0 | 0 |
| 64 | pymatching | 5 | 0 | 1 | 0 | 0 |
