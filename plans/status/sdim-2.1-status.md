# SDIM 2.1 public status

Snapshot of 2026-12-23, 02:17 UTC, written by the planner. Measurements are in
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
| `faster-matching-rows` | `bdfe4c9d2692a55e6a1a6bdddadd2c7ff8c1edfa` | Decoding from sparse detector rows | yes | Reviewed, no required change. Full sdim suites in the test tree, Mac CI |
| `flat-circuit-storage` | `4c373608f5aa002545c1d0792568cd4605f4e66d` | Flat error models | yes | Review, test tree, CI |
| `faster-t-gate-circuits` | `4df393881c9b6fe0b57d8948f7ca680c983c2b52` | T gate circuits | yes | Review, repeats on a quiet machine |
| `forward-frame-start` | `2906202c1fe9e034c7c36f2e5231cc3330bbed33` | Forward frame run, off by default | no | Review, test tree. Windows CI fails on one test that `upgrades-2.1` corrects |
| `poisson-sampler-tables` | `b3a87e14e1afff5914c7592bd3ba25516a45c089` | Event sampler, q = 2, off by default | no | Review, test tree, CI |
| `poisson-sampler-qudits` | `1c7d193b02e708c6ae8d408a23c8003433e38668` | Event sampler, q > 2, off by default | no | Review, test tree, CI |
| `stim-text-reader-writer` | `257967ef9a71c4a17ee27a3f39a42953e524a59b` | Native text readers and writers | yes | Full suites, review, test tree, CI |
| `native-128-bit-on-windows` | `6577b6ecdf4d162923e9dbdb06c6d1340202f91c` | Native xdem files on Windows | no | Windows CI fails on the same test |
| `benchmark-grid` | `d23f45cb2a2af45110ec7f17e8670ce7936c6883` | Benchmark grid | yes | Full run |

A local test tree starts from 750c0bfe and takes these branches one by one. It isn't pushed. So far it holds an earlier
tip of the text branch (`fbf34cac`), then `2906202c`, `4c373608`, `1c7d193b` and `bdfe4c9d`. No suite has failed on it.
`bdfe4c9d` merged without a conflict and shepherd passes with it. The full sdim suites with `bdfe4c9d` are still to run.

## Tasks

100 tasks. The ids are those of `plans/next-version.md` on this branch.

| Area | Integrated | Pushed, finished | Pushed, checks open | Under way, not pushed | Not started | Dropped |
|---|---|---|---|---|---|---|
| A. Measurements | A1, A2, A3, A4, A5, A6, A8 | none | none | A7 | none | none |
| B. Event sampler | none | B1, B3, B4 | B2, B5, B8, B12 | none | B6, B7, B9, B10, B11, B13 | none |
| C. Odd q, one point | C1, C2, C3, C4, C7 | none | none | none | C5, C6 | none |
| D. Frame direction | none | none | D1, D2, D3 | none | D6 | D4, D5 |
| E. Folded loops | none | none | none | E2 | E1, E3, E4, E5, E6, E7 | none |
| F. Tableau | none | none | none | F1, F2, F3 | F4, F5, F6 | none |
| G. Reading and building | G3 | G2, G6, G7 | G1, G4 | G8 | G5 | none |
| H. T gates | H9 | none | H1, H2, H6 | H3, H5, H7, H8, H10 | H4 | none |
| I. xdem files | I1, I2, I4 | none | I3 | none | none | none |
| J. Decoders | J1, J2 | none | J5 | J3 | J4, J6 | none |
| K. Reviews | none | none | none | K1 | K2 | none |
| L. Features, platforms | none | none | none | none | L1, L2, L3, L4, L5, L6, L7, L8, L9 | none |
| M. Parity with ultsim | none | none | none | M1 | M2, M3, M4, M5, M6, M7, M8, M9, M10, M11 | none |
| N. Final proof | none | none | none | none | N1, N2, N3 | none |
| Total | 19 | 6 | 14 | 14 | 45 | 2 |

## Regular DEM and xDEM

| Step | Regular DEM | xDEM |
|---|---|---|
| Build or export | G7 and D3 pushed | H2 pushed, export waits for G1 |
| Read and write | G6 and G2 pushed | I1 and I4 integrated |
| Loops kept folded | E2 under way, E1 and E3 not started | not planned |
| Sampling | B4 and B8 pushed, off by default | I2 integrated, I3 pushed |
| Decoding | J1 and J2 integrated, J5 pushed and reviewed | not applicable |

## Next

1. Structural work first. Folded loops (E2) go from a Python prototype to C++. The batched tableau (F2) is in C++ at q = 2
   and in its test suites, q > 2 follows.
2. The local test tree, then an independent review of each branch.
3. Merges into `upgrades-2.1` only on the owner's direction.

ETA of 2.1 is unknown. More than 40 tasks haven't started.
