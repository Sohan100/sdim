# Four builds timed alternately in one sitting

One thread, both orders, three rounds. Times are medians. Builds: A is `19c0a72f`, B is `8d437a0b`, C is
`2c2fc3ba`, D is `9ebc1bf9` merged into `2c2fc3ba`. "D state" forces the state engine on D. Data in
`builds.jsonl`. Commuting circuits ran on `MagicSampler` in every build. The random circuit ran on
`StateSampler`.

| cell | A | B | C | D | D state |
|---|---:|---:|---:|---:|---:|
| random_n12_t40_m60_2, whole 1 (engine only) | 3.15 ms | 3.35 ms | 3.19 ms | 3.19 ms | 3.19 ms |
| random_n12_t40_m60_2, whole 1,000 (engine only) | 5.19 ms | 5.40 ms | 5.27 ms | 5.24 ms | 5.24 ms |
| random_n12_t40_m60_2, prepared 1,024 | 1.03 ms | 1.09 ms | 1.01 ms | 1.04 ms | 1.07 ms |
| random_n12_t40_m60_2, prepared 65,536 | 60.0 ms | 60.6 ms | 55.5 ms | 57.4 ms | 57.3 ms |
| tdag_cycle, whole 1 | 324 us | 326 us | 369 us | 502 us | 430 us |
| tdag_cycle, whole 1,000 | 390 us | 387 us | 414 us | 529 us | 500 us |
| mirror_n12_t8, whole 1 | 823 us | 820 us | 848 us | 859 us | 1.09 ms |
| mirror_n12_t8, whole 20,000 | 2.26 ms | 2.45 ms | 2.08 ms | 2.16 ms | 1.84 ms |
| surface_d11_no_t, whole 1 | 17.0 ms | 17.5 ms | 15.4 ms | 15.4 ms | 479 ms |
| surface_d11_no_t, prepared 65,536 | 39.1 ms | 39.6 ms | 37.4 ms | 36.6 ms | 90.9 ms |
| color5_cultivation, whole 1 | 7.02 ms | 6.47 ms | 6.91 ms | 6.75 ms | 21.8 ms |
| color5_cultivation, prepared 65,536 | 17.0 ms | 16.1 ms | 15.4 ms | 16.1 ms | 41.2 ms |
| cultivation_d5, whole 1 | 7.36 ms | 7.30 ms | 7.15 ms | 7.48 ms | 27.0 ms |
| cultivation_d5, prepared 65,536 | 19.0 ms | 19.9 ms | 18.5 ms | 20.1 ms | 61.0 ms |
| miniature_oracle, whole 20,000 | 512 us | 517 us | 533 us | 544 us | 832 us |

The "engine only" rows time `StateSampler` from the text in every build. The tdag_cycle rows come from a
second run of five alternated processes per build, with a spread under 9 %.

## The two commits

| commit | step in the first draw of a new sampler | where the time goes |
|---|---|---|
| `7eb77727` | toy2obs 75.6 to 95.8 us, and about as much on every small circuit | `MagicSampler._draw_cost` (about 14 us, with a `np.diff`), one more call of `_native_magic_walk`, and more work in `_draw` |
| `fd1d500b` | tdag_cycle 86 to 188 us | `MagicSampler._lane_plan` now makes a plan on the first call of one shot (`_make_kept_plan`, then `draw_lanes`) |
