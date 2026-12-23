# decode-matching

SDIM revision `bdfe4c9d2692a55e6a1a6bdddadd2c7ff8c1edfa`.

Run the grid with `--threads 1 --tools sdim,pymatching --circuits rot-d5,rot-d11,rot-d11-p0.01,rot-d21 --steps decoder_setup,decode --batches 64,1024,65536`. The [protocol](README.md) describes the common flags and environment.

Across both orders there were 64 measurements, 0 unsupported cases and 0 cases above the size limit.

| Circuit | Threads | Step | Shots | Form | Tool | Unit | SDIM first | SDIM last |
|---|---:|---|---:|---|---|---|---:|---:|
| rot-d11 | 1 | decode | 1024 | — | pymatching | µs/shot | 5.040372 | 5.027911 |
| rot-d11 | 1 | decode | 1024 | — | sdim | µs/shot | 2.022939 | 2.024308 |
| rot-d11 | 1 | decode | 64 | — | pymatching | µs/shot | 4.749662 | 4.665719 |
| rot-d11 | 1 | decode | 64 | — | sdim | µs/shot | 7.195727 | 7.159331 |
| rot-d11 | 1 | decode | 65536 | — | pymatching | µs/shot | 5.206554 | 5.100488 |
| rot-d11 | 1 | decode | 65536 | — | sdim | µs/shot | 1.970305 | 1.968648 |
| rot-d11 | 1 | decoder_setup | — | — | pymatching | µs/call | 25919.03 | 25734.65 |
| rot-d11 | 1 | decoder_setup | — | — | sdim | µs/call | 4712.625 | 4684.405 |
| rot-d11-p0.01 | 1 | decode | 1024 | — | pymatching | µs/shot | 114.0245 | 113.7736 |
| rot-d11-p0.01 | 1 | decode | 1024 | — | sdim | µs/shot | 42.50975 | 42.59572 |
| rot-d11-p0.01 | 1 | decode | 64 | — | pymatching | µs/shot | 115.9473 | 115.9319 |
| rot-d11-p0.01 | 1 | decode | 64 | — | sdim | µs/shot | 43.30094 | 43.14397 |
| rot-d11-p0.01 | 1 | decode | 65536 | — | pymatching | µs/shot | 114.5188 | 114.0492 |
| rot-d11-p0.01 | 1 | decode | 65536 | — | sdim | µs/shot | 42.66091 | 42.63119 |
| rot-d11-p0.01 | 1 | decoder_setup | — | — | pymatching | µs/call | 24272.36 | 24342.14 |
| rot-d11-p0.01 | 1 | decoder_setup | — | — | sdim | µs/call | 4687.339 | 5355.36 |
| rot-d21 | 1 | decode | 1024 | — | pymatching | µs/shot | 41.06897 | 40.69709 |
| rot-d21 | 1 | decode | 1024 | — | sdim | µs/shot | 15.97757 | 15.74272 |
| rot-d21 | 1 | decode | 64 | — | pymatching | µs/shot | 40.95594 | 41.17733 |
| rot-d21 | 1 | decode | 64 | — | sdim | µs/shot | 57.9068 | 58.12059 |
| rot-d21 | 1 | decode | 65536 | — | pymatching | µs/shot | 41.25585 | 41.24818 |
| rot-d21 | 1 | decode | 65536 | — | sdim | µs/shot | 15.42353 | 15.30291 |
| rot-d21 | 1 | decoder_setup | — | — | pymatching | µs/call | 186572.1 | 190470.4 |
| rot-d21 | 1 | decoder_setup | — | — | sdim | µs/call | 43720.34 | 43635.36 |
| rot-d5 | 1 | decode | 1024 | — | pymatching | µs/shot | 0.3605986 | 0.3615195 |
| rot-d5 | 1 | decode | 1024 | — | sdim | µs/shot | 0.08645191 | 0.08533538 |
| rot-d5 | 1 | decode | 64 | — | pymatching | µs/shot | 0.3404452 | 0.3445622 |
| rot-d5 | 1 | decode | 64 | — | sdim | µs/shot | 0.5479381 | 0.5493289 |
| rot-d5 | 1 | decode | 65536 | — | pymatching | µs/shot | 0.3608992 | 0.3635291 |
| rot-d5 | 1 | decode | 65536 | — | sdim | µs/shot | 0.1233051 | 0.1210281 |
| rot-d5 | 1 | decoder_setup | — | — | pymatching | µs/call | 1869.2 | 1867.26 |
| rot-d5 | 1 | decoder_setup | — | — | sdim | µs/call | 495.8171 | 496.4582 |

## Comparison with each tool

The verdict uses unrounded times in both orders. A tie includes cases that switched order.

| Threads | Tool | Faster | Tie | Slower | No SDIM time | One order |
|---:|---|---:|---:|---:|---:|---:|
| 1 | pymatching | 13 | 0 | 3 | 0 | 0 |
