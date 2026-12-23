# sdim at b27a61e3 (merged-upgrades)

One thread, 4-core Xeon with AVX-512. Clifft is 0.15.0 with `sharing=True` or its default,
whichever is faster. Tsim is 1.1.0. Data in `native_reader_first.jsonl` and
`native_reader_losses.jsonl`.

## Parsing

The native reader takes all 17 T gate circuits with no fallback to Python. The first parse of a
fresh process, where it is slower than Clifft:

| circuit | sdim | Clifft | sdim, repeated parse | Clifft, repeated parse |
|---|---:|---:|---:|---:|
| ch_cultivation | 331 us | 35 us | 33 us | 15 us |
| memory_d3_t3 | 606 us | 113 us | 60 us | 62 us |
| mirror_n12_t8 | 432 us | 137 us | 107 us | 94 us |
| random_n12_t8 | 481 us | 163 us | 118 us | 106 us |
| cultivation_d3 | 467 us | 219 us | 98 us | 134 us |
| random_n20_t12 | 619 us | 423 us | 247 us | 318 us |

So the gap is one-time set-up on the first call. On d = 7 cultivation the first parse is 871 us
against 1.66 ms.

## Post-selected cells

| circuit | accepted | sdim per shot | Clifft per shot | sdim per accepted shot | Clifft per accepted shot |
|---|---:|---:|---:|---:|---:|
| surface_d11_no_t | 6.55e-5 | 856 ns | 397 ns | 13.1 ms | 6.4 ms |
| built_cultivation_d7_fixed | 0.1844 | 782 ns | 197 ns | 4.24 us | 1.07 us |
| surface_d5_no_t | 0.423 | 19 ns | 147 ns | 45 ns | 348 ns |
| cultivation_d3_no_t | 0.687 | 10 ns | 46 ns | 15 ns | 68 ns |

A shot in which a masked detector that no axis touches is not zero is rejected before its gauge
coins are used, and its row is not made. Its faults are still drawn. Every other shot is computed
in full and then tested on the whole mask (`native/src/magic_kept.hpp`).

## The three sampling losses of the earlier list

All go through `sdim.magic`, also without T gates. `SDIM_FRAME_EVENTS=1` changes nothing beyond the
spread. `SDIM_DEM_EVENTS` does not exist at this commit. The frame sampler was not timed.

| cell | sdim | Clifft | ratio |
|---|---:|---:|---:|
| surface_d11_no_t, post-selected | 856 ns | 397 ns | 2.16 |
| surface_d5_no_t, 1,000 shots | 113 ns | 85 ns | 1.33 |
| cultivation_d3_no_t, 1,000 shots | 58 ns | 49 ns | 1.20 |

## First shot at odd q against lagsim

Compile plus one draw, medians of 7 fresh processes, `phase_space`:

| circuit | sdim compile | sdim first draw | lagsim first draw |
|---|---:|---:|---:|
| surface_d3_q3 | 15.4 ms | 1.35 ms | 2.2 ms |
| surface_d5_q3 | 15.9 ms | 1.41 ms | 9.2 ms |
| surface_d11_q3 | 21.2 ms | 2.38 ms | 97 ms |
| surface_d11_q65537 | 21.7 ms | 2.36 ms | 97 ms |
| random_n50_q5 | 17.3 ms | 1.45 ms | 10 ms |

The loss with `phase_space` is set-up. A second circuit object in the same process compiles in
0.3 to 6 ms. The rows for the default method stay in `tables.md`.
