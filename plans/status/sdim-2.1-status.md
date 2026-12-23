# SDIM 2.1 public status

Snapshot of 2026-12-23, 04:18 UTC, written by the planner. Measurements are in
`next-progress.md` next to this file. Rows marked local belong to commits that aren't pushed yet. Nothing here
authorizes a merge, and no speed is promised.

## Reference commits

| Ref | Commit | Note |
|---|---|---|
| `main`, both repositories | `daaece1f5a7d84cf083b400da4bb8ff70fa97afc` | Release 2.0.1 |
| `upgrades-2.1`, events555/sdim | `750c0bfead752161ee872453d38aab1239e8a3a5` | Integration reference, contains 2.0.1. All CI jobs passed except the advisory speed check |

Comparisons for equal output stay against 2.0.0.

## Pushed branches of Sohan100/sdim that aren't integrated

| Branch | Commit | Topic | Has 2.0.1 | Open before a merge |
|---|---|---|---|---|
| `merged-upgrades` | `b27a61e3371556af69daf5a9064c52b188c7ae4c` | `upgrades-2.1` with eight finished parts, see below | yes | All suites passed on Linux. CI on every platform, review, full grid |
| `faster-matching-rows` | `bdfe4c9d2692a55e6a1a6bdddadd2c7ff8c1edfa` | Decoding from sparse detector rows | yes | Reviewed, no required change. Passed in the test tree. One timing test failed on the Intel Mac runner, 5 % over its limit |
| `flat-circuit-storage` | `4c373608f5aa002545c1d0792568cd4605f4e66d` | Flat error models | yes | Not alone. It slows the decoder set-up, and the next commit on this branch corrects that. Reviewed, ready. CI |
| `faster-t-gate-circuits` | `2c6c7887d5708cd0e8d324a33b848a672568bb67` | T gate circuits at every prime q | yes | CI, review, repeats on a quiet machine |
| `forward-frame-start` | `770d586cf27c61178ae15d7e3c061bc81d6bed0e` | Forward frame run, off by default, and a faster backward sweep | no | With `SDIM_FRAME_EVENTS=1` an empty circuit in a new process crashes, the correction is under way. Otherwise the review is good so far. CI. Windows CI fails on one test that `upgrades-2.1` corrects |
| `poisson-sampler-tables` | `b3a87e14e1afff5914c7592bd3ba25516a45c089` | Event sampler, q = 2, off by default | no | Review, test tree, CI |
| `poisson-sampler-qudits` | `1c7d193b02e708c6ae8d408a23c8003433e38668` | Event sampler, q > 2, off by default | no | Review, test tree, CI |
| `stim-text-reader-writer` | `257967ef9a71c4a17ee27a3f39a42953e524a59b` | Native text readers and writers | yes | All suites passed, also in the test tree. The review found one wrong acceptance and one slow case, both are being fixed. CI |
| `native-128-bit-on-windows` | `6577b6ecdf4d162923e9dbdb06c6d1340202f91c` | Native xdem files on Windows | no | Windows CI fails on the same test |
| `benchmark-grid` | `9ad9dcda2ac8bdd8692ce74cb6ababd5df7cd151` | Benchmark grid | yes | Full run |

`merged-upgrades` starts from 750c0bfe and holds `2906202c`, `4c373608`, `1c7d193b` with `b3a87e14`, `bdfe4c9d`, `257967ef`,
`6577b6ec` and `c88910c9`. The full suites, the stored results and the comparison with 2.0.0 passed on it, with AVX-512 on Linux.
The next round takes `2c6c7887`, the correction for empty circuits, the next commit of `flat-circuit-storage` and two fixes of the
text reader.

## Tasks

101 tasks. The ids are those of `plans/next-version.md` on this branch.

| Area | Integrated | Pushed, finished | Pushed, checks open | Under way, not pushed | Not started | Dropped |
|---|---|---|---|---|---|---|
| A. Measurements | A1, A2, A3, A4, A5, A6, A8 | none | none | A7 | none | none |
| B. Event sampler | none | B1, B3, B4 | B2, B5, B8, B12 | B6, B7, B9, B10, B11 | B13 | none |
| C. Odd q, one point | C1, C2, C3, C4, C7 | none | none | C5, C6 | C8 | none |
| D. Frame direction | none | none | D1, D2, D3 | D6 | none | D4, D5 |
| E. Folded loops | none | none | none | E1, E2, E3, E5, E7 | E4, E6 | none |
| F. Tableau | none | none | none | F1, F2, F3, F5, F6 | none | F4 |
| G. Reading and building | G3 | G2, G6, G7 | G1, G4 | G8 | G5 | none |
| H. T gates | H9 | none | H1, H2, H5, H6, H7, H8 | H3, H4, H10 | none | none |
| I. xdem files | I1, I2, I4 | none | I3 | none | none | none |
| J. Decoders | J1, J2 | none | J5 | J3, J4, J6 | none | none |
| K. Reviews | none | none | none | K1 | K2 | none |
| L. Features, platforms | none | none | none | L1, L2, L6, L7, L8 | L3, L4, L5, L9 | none |
| M. Parity with ultsim | none | none | none | M1, M2, M4, M5, M6 | M3, M7, M8, M9, M10, M11 | none |
| N. Final proof | none | none | none | N1 | N2, N3 | none |
| Total | 19 | 6 | 17 | 38 | 18 | 3 |

## Regular DEM and xDEM

| Step | Regular DEM | xDEM |
|---|---|---|
| Build or export | G7 pushed, newest part of D3 local | H2 pushed, export waits for G1 |
| Read and write | G6 and G2 pushed | I1 and I4 integrated |
| Loops kept folded | E1, E2 and E3 under way | not planned |
| Sampling | B4 and B8 pushed, off by default | I2 integrated, I3 pushed |
| Decoding | J1 and J2 integrated, J5 pushed and reviewed | not applicable |

## Next

1. Structural work first. Folded loops (E2) are in C++ for one loop, text with `repeat` follows. The batched tableau (F2, F3) is in C++
   for every prime q and in its test suites.
2. CI, the full grid and an independent review of `merged-upgrades`, then its next round.
3. Merges into `upgrades-2.1` only on the owner's direction.

ETA of 2.1 is unknown. 18 tasks haven't started, since they wait for others.
