# Comparisons still lost on 51fc1caa, 1 January 2027

We timed again every comparison that the run of 29 December lost or tied against Stim, xtim
and PyMatching, now on commit `51fc1caae9bfb9e7f4ea42cb53373dda2b027fe5`. Four things matter
for the next work.

1. With sdim's default columns, on the same comparisons with equal work, sdim loses 37 first
   calls (was 109), 29 repeated calls (was 47) and 433 peak memory figures (was 541). The memory
   figures have NumPy loaded for both tools. With the columns Stim writes (`sdim_measured`), the
   measurement steps lose 53 first calls (was 49) and 41 repeated calls (was 36). In all, 20
   comparisons that were won are now lost, and "Won before and lost now" explains them.
2. The large one-shot losses appear only without the RESET columns. With default columns sdim
   loses 1 of 48 one-shot timings (`one_shot` first call on rep-d9, 49 us against 42 us). With
   `_reset_columns=False`, the option `sdim_measured` sets, it loses 35 of the same 48, by up to
   9.4 times. The records do not show why.
3. Building a measurement sampler and drawing (`measure_first`) is lost in both forms. Of the
   59 timings lost with measured columns, 33 are lost with default columns too.
4. Memory is lost by a smaller factor. In the columns Stim writes, the largest ratio is 1.46
   with NumPy loaded for both and 1.92 with Stim as it is.

These counts leave out first calls of `frame_sample` and `measure_sample`. Stim and xtim
compile their sampler before the clock starts there and sdim compiles inside it. Those rows are
in `comparisons.csv` with `work` set to `unequal` and in their own tables below.

## Commit, machine and packages

- sdim `51fc1caae9bfb9e7f4ea42cb53373dda2b027fe5`, built here in Release mode. It picks its
  AVX-512 code on this machine.
- The grid at `1d031c9238bae23653047f5b088f091a0b0b01a7` with the changes in `grid.patch`.
- Intel Xeon at 2.30 GHz (family 6, model 167), 4 virtual CPUs under KVM, 16 GB, Linux
  6.18.44, x86-64. The processor has SSE4.2, AVX2 and AVX-512 (F, BW, VL).
- CPython 3.12.13 and NumPy 2.5.5 for every tool, numba 0.68.1.
- Stim 1.16.0, PyMatching 2.4.0 and xtim 4.4.0 (engine 19) from wheels, each in its own virtual
  environment. The Stim wheel loads its SSE2 build, as in the old run.

## How it ran

- The work list holds every comparison that the December run lost or tied, one batch size for
  each won cell of `one_shot`, `one_shot_again`, `dem`, `frame_first`, `dem_first` and
  `decoder_setup`, the `measure_first` comparisons with Stim of the run in
  `../2027-01-01-records`, and `frame_first`, `dem_first` and `measure_first` on rot-d3, rot-d5,
  rot-d11, rep-d9 and rep-d81 at 1, 1,024 and 65,536 shots. QuickQudits lost nothing and is not
  here. Won comparisons outside this list were not timed again.
- Both run orders, one thread, pinned to one core. Each order has five samples, except repeated
  calls at 1 shot on a step with nothing to prepare, where one value is the mean over many calls.
- A first call is measured in a new process, and that process also gives peak memory. Repeated
  calls are mode `warm`.
- We ran one cell at a time. In a trial of 8 cells with sdim and Stim (`side-by-side/`), two
  cells side by side read up to 80 % away from one cell alone (median 46 %). Two repeats alone
  differed by up to 9 % (median 2 %). The full run was noisier: between the two orders of one
  cell, the figures differ by a median of about 6 % for first calls and 5 % for repeated calls,
  and one figure in ten differs by more than 20 %.
- A second pass ran Stim without NumPy loaded in its process. A third ran `stages.py` on the
  lost memory cells. Two Stim memory figures have no reading without NumPy, `dem_first` and
  `frame_first` on rot-d3-r5000 at 65,536 packed shots, because one call took more than 60 s
  there. sdim wins both with NumPy loaded.
- The three passes ran from 12:50 to 20:50 UTC, the commit comparison from 21:05 to 21:08, and the
  extra cells of the second pass after that.
- No cell was left out on purpose. The grid's limits are 2 GB for a cell, 60 s for one call and
  300 s for a cell. "Old comparisons without a result" lists what they stopped.

Changes to the grid, all in `grid.patch`:

- The timed process asks each tool for its versions, as the December grid did. The newer grid
  asks in a separate process, which moved sdim's imports into the first timed call.
- `gc.collect(0)` runs just before the clock, for every tool. The next section says why.
- sdim's environment has no Stim, so Stim's environment draws the input shots ahead of time.
- The OS page cache is kept.
- `GRID_NO_NUMPY` keeps NumPy out of a rival's process.

## A fault in the timer that the December numbers probably share

Python 3.12 runs a scheduled garbage collection at the next function call. The objects that a
cell's `prepare` creates can leave one due, and it then runs just after the clock starts. sdim
creates the most objects there, so it paid the most. `dem_first` on rep-d9 at 1 shot read about
1 ms for sdim and reads 138 us with a young-generation collection before the clock. In the same
cell Stim and xtim read 17 to 27 % higher before it than after. Over all `dem_first` cells, the median of the reading
before over the reading after is 1.48 for sdim, 1.12 for Stim and 1.09 for xtim. Over
`dem_setup` it is 2.11, 0.98 and 0.99. The December run used Python 3.12 and the same timing
code, so its first-call figures for these two steps were probably too high for sdim. The files
in `before-repair/` are the `dem_first` and `dem_setup` cells timed without the collection.

## How a row is judged

A comparison is won or lost when the difference is at least 3 % in both run orders, and level
otherwise. The ratio is sdim over the rival, so above 1 means sdim is behind, and the table
gives the geometric mean of both orders. Times compare sdim's `default` output with the rival's
fastest form, and memory compares the same form. For measurement steps `sdim_measured` writes
the same columns as Stim, with no columns for RESET. The largest-loss lists use it where it
exists and show sdim with RESET columns beside it. The old ratios come from another processor,
so read them for orientation only.

## Totals

"Old, all" is every equal-work comparison of the December run, plus the `measure_first`
comparisons of the records run. It differs from December's own figures of 31 repeated, 307 first
and 502 memory losses for two reasons. It adds 16 repeated and 40 memory losses from
`measure_first`, and it leaves out 198 first calls with unequal work. "Old, those timed again"
and "New" cover the comparisons in this folder. "New" also has `measure_first` batches that had
no old result, so it can differ from the same-comparison figures above.

Cells in the tables read won / level / lost for sdim. "Untimed" counts comparisons where sdim
has no time, because the batch was too large.

| Kind | Columns | Old, all | Old, those timed again | New |
|---|---|---:|---:|---:|
| first calls | default | 406 / 25 / 109 (+4 untimed) | 297 / 25 / 109 (+3 untimed) | 388 / 16 / 37 (+3 untimed) |
| first calls | measured | 14 / 1 / 49 | 14 / 1 / 49 | 19 / 2 / 53 |
| repeated calls | default | 818 / 10 / 47 (+9 untimed) | 155 / 10 / 47 (+8 untimed) | 184 / 9 / 29 (+8 untimed) |
| repeated calls | measured | 137 / 2 / 36 (+1 untimed) | 26 / 2 / 36 (+1 untimed) | 32 / 1 / 41 (+1 untimed) |
| peak memory | default | 197 / 26 / 542 | 55 / 26 / 541 | 144 / 47 / 441 |
| peak memory | measured | 22 / 1 / 152 | 10 / 1 / 152 | 23 / 0 / 150 |

The default rows hold every step. The measured rows hold the measurement steps again with
`sdim_measured`, so do not add the two.

## First calls by step and rival

| Step | Rival | Old, all | Old, those timed again | New |
|---|---|---:|---:|---:|
| measure_first | stim | 32 / 8 / 0 | 32 / 8 / 0 | 26 / 8 / 16 |
| dem_sample | xtim | 73 / 7 / 13 (+3 untimed) | 55 / 7 / 13 (+3 untimed) | 58 / 3 / 14 (+3 untimed) |
| frame_first | stim | 16 / 0 / 20 | 16 / 0 / 20 | 32 / 0 / 4 |
| one_shot | stim | 6 / 2 / 4 | 6 / 2 / 4 | 10 / 1 / 1 |
| read | stim | 0 / 0 / 2 | 0 / 0 / 2 | 0 / 1 / 1 |
| script | pymatching | 9 / 0 / 1 | 0 / 0 / 1 | 0 / 0 / 1 |
| build | stim | 8 / 0 / 4 | 8 / 0 / 4 | 11 / 1 / 0 |
| build | xtim | 10 / 0 / 2 | 7 / 0 / 2 | 9 / 0 / 0 |
| decode | pymatching | 39 / 0 / 5 | 10 / 0 / 5 | 15 / 0 / 0 |
| decoder_setup | pymatching | 10 / 0 / 0 | 10 / 0 / 0 | 9 / 1 / 0 |
| dem | stim | 10 / 0 / 0 | 10 / 0 / 0 | 10 / 0 / 0 |
| dem | xtim | 10 / 0 / 0 | 10 / 0 / 0 | 10 / 0 / 0 |
| dem_first | stim | 19 / 1 / 10 | 19 / 1 / 10 | 30 / 0 / 0 |
| dem_first | xtim | 17 / 0 / 13 | 13 / 0 / 13 | 26 / 0 / 0 |
| dem_sample | stim | 91 / 0 / 0 (+1 untimed) | 66 / 0 / 0 | 66 / 0 / 0 |
| dem_setup | stim | 3 / 0 / 7 | 3 / 0 / 7 | 10 / 0 / 0 |
| dem_setup | xtim | 5 / 0 / 5 | 2 / 0 / 5 | 7 / 0 / 0 |
| frame_first | xtim | 28 / 5 / 3 | 20 / 5 / 3 | 28 / 0 / 0 |
| frame_setup | stim | 0 / 0 / 12 | 0 / 0 / 12 | 12 / 0 / 0 |
| frame_setup | xtim | 9 / 1 / 2 | 3 / 1 / 2 | 6 / 0 / 0 |
| loop_dem | stim | 0 / 0 / 2 | 0 / 0 / 2 | 2 / 0 / 0 |
| loop_dem | xtim | 2 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| one_shot_again | stim | 7 / 1 / 4 | 7 / 1 / 4 | 11 / 1 / 0 |
| read | xtim | 2 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| measure_first, measured columns | stim | 12 / 1 / 27 | 12 / 1 / 27 | 17 / 2 / 31 |
| one_shot, measured columns | stim | 1 / 0 / 11 | 1 / 0 / 11 | 1 / 0 / 11 |
| one_shot_again, measured columns | stim | 1 / 0 / 11 | 1 / 0 / 11 | 1 / 0 / 11 |

## Repeated calls by step and rival

| Step | Rival | Old, all | Old, those timed again | New |
|---|---|---:|---:|---:|
| measure_first | stim | 24 / 0 / 16 | 24 / 0 / 16 | 31 / 2 / 17 |
| frame_first | stim | 30 / 0 / 6 | 18 / 0 / 6 | 18 / 2 / 4 |
| frame_setup | stim | 7 / 0 / 5 | 0 / 0 / 5 | 1 / 0 / 4 |
| frame_sample | stim | 99 / 6 / 6 (+1 untimed) | 0 / 6 / 6 (+1 untimed) | 6 / 3 / 3 (+1 untimed) |
| script | pymatching | 9 / 0 / 1 | 0 / 0 / 1 | 0 / 0 / 1 |
| build | stim | 12 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| build | xtim | 12 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| decode | pymatching | 44 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| decoder_setup | pymatching | 10 / 0 / 0 | 10 / 0 / 0 | 10 / 0 / 0 |
| dem | stim | 10 / 0 / 0 | 10 / 0 / 0 | 10 / 0 / 0 |
| dem | xtim | 10 / 0 / 0 | 10 / 0 / 0 | 10 / 0 / 0 |
| dem_first | stim | 28 / 0 / 2 | 18 / 0 / 2 | 20 / 0 / 0 |
| dem_first | xtim | 30 / 0 / 0 | 20 / 0 / 0 | 20 / 0 / 0 |
| dem_sample | stim | 91 / 0 / 0 (+1 untimed) | 0 / 0 / 0 | 0 / 0 / 0 |
| dem_sample | xtim | 89 / 2 / 2 (+3 untimed) | 0 / 2 / 2 (+3 untimed) | 4 / 0 / 0 (+3 untimed) |
| dem_setup | stim | 8 / 0 / 2 | 0 / 0 / 2 | 1 / 1 / 0 |
| dem_setup | xtim | 10 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| frame_first | xtim | 36 / 0 / 0 | 22 / 0 / 0 | 22 / 0 / 0 |
| frame_sample | xtim | 108 / 2 / 3 (+3 untimed) | 0 / 2 / 3 (+3 untimed) | 5 / 0 / 0 (+3 untimed) |
| frame_setup | xtim | 12 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| loop_dem | stim | 0 / 0 / 2 | 0 / 0 / 2 | 2 / 0 / 0 |
| loop_dem | xtim | 2 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| measure_sample | stim | 111 / 0 / 0 (+1 untimed) | 0 / 0 / 0 (+1 untimed) | 0 / 0 / 0 (+1 untimed) |
| one_shot | stim | 11 / 0 / 1 | 11 / 0 / 1 | 12 / 0 / 0 |
| one_shot_again | stim | 12 / 0 / 0 | 12 / 0 / 0 | 12 / 0 / 0 |
| read | stim | 1 / 0 / 1 | 0 / 0 / 1 | 0 / 1 / 0 |
| read | xtim | 2 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| measure_first, measured columns | stim | 17 / 2 / 21 | 17 / 2 / 21 | 22 / 0 / 28 |
| one_shot, measured columns | stim | 1 / 0 / 11 | 1 / 0 / 11 | 1 / 1 / 10 |
| one_shot_again, measured columns | stim | 8 / 0 / 4 | 8 / 0 / 4 | 9 / 0 / 3 |
| measure_sample, measured columns | stim | 111 / 0 / 0 (+1 untimed) | 0 / 0 / 0 (+1 untimed) | 0 / 0 / 0 (+1 untimed) |

## Peak memory by step and rival

These rows have NumPy loaded in Stim's process too. The next table has Stim as it is.

| Step | Rival | Old, all | Old, those timed again | New |
|---|---|---:|---:|---:|
| measure_sample | stim | 11 / 1 / 99 | 0 / 1 / 98 | 1 / 7 / 91 |
| frame_sample | stim | 31 / 0 / 80 | 0 / 0 / 80 | 0 / 3 / 77 |
| measure_first | stim | 0 / 0 / 40 | 0 / 0 / 40 | 0 / 2 / 48 |
| dem_sample | stim | 25 / 0 / 66 | 0 / 0 / 66 | 20 / 0 / 46 |
| frame_first | stim | 8 / 0 / 28 | 8 / 0 / 28 | 8 / 3 / 25 |
| dem_sample | xtim | 11 / 2 / 35 | 3 / 2 / 35 | 12 / 8 / 20 |
| dem_first | stim | 7 / 4 / 19 | 7 / 4 / 19 | 14 / 0 / 16 |
| frame_sample | xtim | 26 / 3 / 29 | 16 / 3 / 29 | 28 / 6 / 14 |
| dem_first | xtim | 7 / 1 / 22 | 3 / 1 / 22 | 11 / 3 / 12 |
| build | stim | 0 / 1 / 11 | 0 / 1 / 11 | 1 / 0 / 11 |
| frame_setup | stim | 0 / 0 / 12 | 0 / 0 / 12 | 0 / 1 / 11 |
| one_shot | stim | 0 / 0 / 12 | 0 / 0 / 12 | 0 / 1 / 11 |
| one_shot_again | stim | 0 / 0 / 12 | 0 / 0 / 12 | 0 / 1 / 11 |
| frame_first | xtim | 17 / 1 / 18 | 9 / 1 / 18 | 16 / 2 / 10 |
| dem | stim | 0 / 0 / 10 | 0 / 0 / 10 | 0 / 3 / 7 |
| dem_setup | stim | 0 / 2 / 8 | 0 / 2 / 8 | 3 / 0 / 7 |
| decoder_setup | pymatching | 3 / 0 / 7 | 3 / 0 / 7 | 5 / 0 / 5 |
| build | xtim | 3 / 1 / 8 | 0 / 1 / 8 | 1 / 4 / 4 |
| dem | xtim | 3 / 0 / 7 | 3 / 0 / 7 | 4 / 2 / 4 |
| dem_setup | xtim | 3 / 0 / 7 | 0 / 0 / 7 | 3 / 0 / 4 |
| frame_setup | xtim | 6 / 0 / 6 | 0 / 0 / 6 | 2 / 1 / 3 |
| loop_dem | stim | 0 / 0 / 2 | 0 / 0 / 2 | 0 / 0 / 2 |
| read | stim | 0 / 0 / 2 | 0 / 0 / 2 | 0 / 0 / 2 |
| decode | pymatching | 32 / 10 / 2 | 3 / 10 / 2 | 15 / 0 / 0 |
| loop_dem | xtim | 2 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| read | xtim | 2 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| measure_sample, measured columns | stim | 22 / 1 / 88 | 10 / 1 / 88 | 19 / 0 / 80 |
| measure_first, measured columns | stim | 0 / 0 / 40 | 0 / 0 / 40 | 4 / 0 / 46 |
| one_shot, measured columns | stim | 0 / 0 / 12 | 0 / 0 / 12 | 0 / 0 / 12 |
| one_shot_again, measured columns | stim | 0 / 0 / 12 | 0 / 0 / 12 | 0 / 0 / 12 |

## Stim memory as it is and with NumPy loaded

"Stim as it is" preloads nothing, so NumPy is there only if the step loads it. "NumPy loaded"
imports NumPy in Stim's process before the cell, as the tables above do. Some steps load NumPy
themselves and still read higher with it loaded first, because Stim imports it after its own
peak. Rows are the default columns.

| Step | Stim loads NumPy itself | Stim as it is | Same cells, NumPy loaded |
|---|---|---:|---:|
| build | no | 0 / 0 / 12 | 1 / 0 / 11 |
| dem | no | 0 / 0 / 10 | 0 / 3 / 7 |
| dem_first | yes | 13 / 0 / 16 | 13 / 0 / 16 |
| dem_sample | yes | 9 / 11 / 46 | 20 / 0 / 46 |
| dem_setup | yes | 3 / 0 / 7 | 3 / 0 / 7 |
| frame_first | yes | 7 / 2 / 26 | 7 / 3 / 25 |
| frame_sample | yes | 0 / 2 / 78 | 0 / 3 / 77 |
| frame_setup | yes | 0 / 1 / 11 | 0 / 1 / 11 |
| loop_dem | no | 0 / 0 / 2 | 0 / 0 / 2 |
| measure_first | yes | 0 / 1 / 49 | 0 / 2 / 48 |
| measure_sample | yes | 1 / 1 / 97 | 1 / 7 / 91 |
| one_shot | no | 0 / 0 / 12 | 0 / 1 / 11 |
| one_shot_again | no | 0 / 0 / 12 | 0 / 1 / 11 |
| read | no | 0 / 0 / 2 | 0 / 0 / 2 |
| measure_first, measured columns | yes | 4 / 0 / 46 | 4 / 0 / 46 |
| measure_sample, measured columns | yes | 19 / 0 / 80 | 19 / 0 / 80 |
| one_shot, measured columns | no | 0 / 0 / 12 | 0 / 0 / 12 |
| one_shot_again, measured columns | no | 0 / 0 / 12 | 0 / 0 / 12 |
| all | | 33 / 18 / 380 | 45 / 21 / 365 |
| all, measured columns | | 23 / 0 / 150 | 23 / 0 / 150 |

## First calls with unequal work

Stim and xtim have a compiled sampler before the clock and sdim compiles inside it. These do
not count above and are not in the lists below.

| Step | Rival | sdim columns | New won / level / lost |
|---|---|---|---:|
| frame_sample | stim | default | 58 / 7 / 15 (+1 untimed) |
| frame_sample | xtim | default | 58 / 5 / 30 (+3 untimed) |
| measure_sample | stim | default | 47 / 4 / 49 |
| measure_sample | stim | measured | 43 / 1 / 56 |

The ten largest of them:

| # | Circuit | Step | Batch | Output | Kind | Rival | Ratio | Old ratio | sdim, both orders | Rival, both orders | sdim with RESET columns |
|---:|---|---|---:|---|---|---|---:|---:|---:|---:|---:|
| 1 | rot-d21 | measure_sample | 1 | packed, measured columns | first | stim | 6.87 | 5.50 | 8.19 ms / 10.1 ms | 1.17 ms / 1.49 ms | 4.76 ms / 5.12 ms, ratio 3.74 |
| 2 | rot-d21 | measure_sample | 1 | default, measured columns | first | stim | 6.62 | 5.37 | 8.45 ms / 9.05 ms | 1.17 ms / 1.49 ms | 4.55 ms / 5.08 ms, ratio 3.64 |
| 3 | rot-d5-r1000 | measure_sample | 1 | default, measured columns | first | stim | 6.00 | 4.22 | 16.6 ms / 16.6 ms | 2.56 ms / 2.99 ms | 10.5 ms / 10.6 ms, ratio 3.80 |
| 4 | fresh-rot-d11 | measure_sample | 1 | default, measured columns | first | stim | 5.92 | 3.13 | 3.15 ms / 4.36 ms | 598 us / 656 us | 2.55 ms / 2.52 ms, ratio 4.05 |
| 5 | rot-d5-r1000 | measure_sample | 1 | packed, measured columns | first | stim | 5.16 | 4.39 | 14.5 ms / 14.1 ms | 2.56 ms / 2.99 ms | 8.47 ms / 8.93 ms, ratio 3.14 |
| 6 | rot-d3-r5000 | measure_sample | 1 | default, measured columns | first | stim | 4.96 | 3.47 | 29.9 ms / 29.8 ms | 5.9 ms / 6.13 ms | 24.5 ms / 21.5 ms, ratio 3.82 |
| 7 | fresh-rot-d11 | measure_sample | 64 | packed, measured columns | first | stim | 4.89 | 2.49 | 58.8 us / 71.2 us | 12.1 us / 14.5 us | 45.8 us / 40.2 us, ratio 3.24 |
| 8 | rot-d11-p0.01 | measure_sample | 1 | default, measured columns | first | stim | 4.77 | 1.90 | 2.59 ms / 2.15 ms | 513 us / 477 us | 1.28 ms / 1.35 ms, ratio 2.66 |
| 9 | rot-d11 | measure_sample | 1 | default, measured columns | first | stim | 4.61 | 1.75 | 2.72 ms / 2.41 ms | 529 us / 584 us | 1.14 ms / 1.28 ms, ratio 2.18 |
| 10 | fresh-rot-d11 | measure_sample | 64 | default, measured columns | first | stim | 4.56 | 2.56 | 58.8 us / 54.8 us | 12.1 us / 12.8 us | 49.4 us / 41.5 us, ratio 3.64 |

## Old comparisons without a result

Five comparisons that were lost or untimed in December have no figure for both tools now. They are
in `comparisons.csv` with the verdict `no result`, and no count includes them.

- `measure_sample` on fresh-rot-d11 at 1,048,576 shots, peak memory against Stim. December lost
  it, 2,942 MiB against 1,809 MiB. Stim now takes more than 60 s for one call with default
  output. sdim peaks at 2,929 MiB with default columns and 1,489 MiB with measured columns.
- `dem_sample` on rot-d3-r5000 at 65,536 shots, first and repeated calls against Stim, and
  `measure_sample` there, first calls with both column forms. December had no sdim time for them
  and neither do we, because the batch is too large.

## Won before and lost now

Apart from the unequal rows, only `measure_first` against Stim has comparisons that were won
and are now lost, 20 of them. No memory figure turned. The old wins come from the records run,
which used commit `637af054` on an AMD EPYC 7763. We built `637af054` here and timed those cells
on it and again on `51fc1caa`, one pass after the other. The ratios below are sdim over Stim.

| Circuit | Batch | Output | Columns | Calls | Records run, 637af054 | 637af054 here | 51fc1caa here, again | 51fc1caa here, main run |
|---|---:|---|---|---|---:|---:|---:|---:|
| rep-d9 | 1 | packed | default | first | 0.92 | 1.05 | 1.07 | 1.07 |
| rep-d9 | 1024 | default | default | first | 0.96 | 1.00 | 1.11 | 1.10 |
| rep-d9 | 64 | default | default | first | 0.90 | 1.00 | 1.04 | 1.13 |
| rep-d9 | 64 | packed | default | first | 0.87 | 1.06 | 1.08 | 1.08 |
| rot-d11 | 1 | default | default | repeated | 0.89 | 1.21 | 1.18 | 1.24 |
| rot-d11 | 1 | packed | default | repeated | 0.73 | 1.11 | 1.21 | 1.14 |
| rot-d11 | 64 | default | default | first | 0.93 | 1.08 | 1.01 | 1.11 |
| rot-d11 | 64 | packed | default | first | 0.89 | 0.94 | 0.97 | 1.28 |
| rot-d3 | 1024 | packed | default | first | 0.95 | 1.04 | 1.19 | 1.16 |
| rot-d3 | 64 | packed | default | first | 0.88 | 1.10 | 1.26 | 1.21 |
| rot-d5 | 64 | packed | default | first | 0.95 | 1.05 | 1.19 | 1.07 |
| rep-d81 | 64 | default | measured | first | 0.92 | 1.23 | 1.19 | 1.25 |
| rep-d81 | 64 | default | measured | repeated | 0.75 | 1.18 | 1.21 | 1.35 |
| rep-d81 | 64 | packed | measured | first | 0.88 | 1.17 | 1.17 | 1.19 |
| rep-d81 | 64 | packed | measured | repeated | 0.70 | 1.21 | 1.17 | 1.10 |
| rot-d21 | 1 | default | measured | repeated | 0.90 | 1.28 | 1.31 | 1.43 |
| rot-d21 | 64 | default | measured | repeated | 0.78 | 1.21 | 1.22 | 1.22 |
| rot-d21 | 64 | packed | measured | repeated | 0.90 | 0.97 | 1.14 | 1.06 |
| rot-d5 | 1024 | default | measured | first | 0.94 | 1.25 | 1.24 | 1.29 |
| rot-d5 | 1024 | packed | measured | first | 0.88 | 1.08 | 1.13 | 1.22 |

On this machine `637af054` loses 14 of the 20, levels 5 and wins 1, so the change of processor
accounts for most of them. sdim's own time on `51fc1caa` over `637af054` has a median of 1.03
and runs from 0.89 to 1.19. A few packed first calls and one rot-d21 packed row read 10 to 19 %
slower. That is within what two orders of one cell can differ, so these passes cannot tell
whether it is a real cost. The wins of December on first `measure_sample` calls are in the
unequal rows, and the records run already lost most of those calls.

## Where sdim's time and memory go

Memory comes from `stages.jsonl`, medians over the lost memory cells. Python with NumPy takes
29.2 MiB in every process and the two packages then differ in what comes after. sdim's import
adds 0.1 MiB, Stim's 4.8 and xtim's 6.8. "First use" is what a first call of the same step on a
tiny circuit loads, and "step" is what the cell's own input and call add. No sdim cell loaded
numba.

The records do not split a call's time. Where they hold a first and a repeated call of the same
lost cell, the table gives both medians.

| Step | sdim memory after NumPy, MiB (import, first use, step) | Rival's | Time |
|---|---|---|---|
| build | 0.1, 8.2, 1.5 | Stim 4.8, 1.2, 1.6 | no loss left |
| decoder_setup | 0.1, 49.8, 0.8 | PyMatching 45.7, 0.5, 0.7 | no loss left |
| dem | 0.1, 13.1, 10.0 | Stim 4.8, 1.3, 7.9 | no loss left |
| dem_first | 0.1, 13.7, 7.7 | Stim 4.8, 1.5, 9.1 | no loss left |
| dem_sample | 0.1, 13.7, 7.8 | Stim 4.8, 1.3, 6.5 | first calls lost to xtim, one with a repeated call: 23.0 ms then 8.8 ms (xtim 15.9 then 13.1) |
| dem_setup | 0.1, 13.7, 7.8 | Stim 4.8, 1.4, 6.7 | no loss left |
| frame_first | 0.1, 12.0, 2.5 | Stim 4.8, 1.3, 2.8 | first 925 us, repeated 108 us (Stim 639 and 242) |
| frame_sample | 0.1, 12.0, 2.5 | Stim 4.8, 1.3, 2.1 | three repeated calls at 1 and 64 shots, about 1 us behind |
| frame_setup | 0.1, 12.0, 2.0 | Stim 4.8, 1.3, 1.8 | four repeated calls, about 8 us behind |
| loop_dem, read | 0.1, 9.1 to 13.7, 76 | Stim 4.8, 1.2 to 1.3, 76 | `read` first call 8 % behind |
| measure_first | 0.1, 12.6, 2.5 | Stim 4.8, 1.4, 2.5 | measured columns: first 929 us, repeated 242 us (Stim 545 and 114) |
| measure_sample | 0.1, 12.6, 5.9 | Stim 4.8, 1.4, 3.9 | unequal first calls, no repeated loss |
| one_shot | 0.1, 11.1, 2.2 | Stim 4.8, 1.2, 2.0 | lost without RESET columns only, except one first call: measured columns, first 979 us, repeated 533 us (Stim 383 and 357) |
| one_shot_again | 0.1, 11.1, 2.2 | Stim 4.8, 1.3, 2.0 | lost without RESET columns only: first 1,009 us, repeated 237 us (Stim 403 and 342) |
| script | no memory comparison | | 977 ms and 1,010 ms, first and repeated alike (PyMatching 520 and 511) |

## The 40 largest losses left

Equal work only. Times with a batch are per shot, and the two numbers are the two run orders.
The gap table after it gives the difference per call, which is the time per shot times the batch,
as the mean of both orders. No memory loss is large enough to appear here, so memory has its own
lists further down. For a row with measured columns, "sdim with RESET columns" is the same
comparison with the default columns.

We timed five of the ten largest rows again (`retime/`). Rows 1, 4, 9 and 10 gave 9.21, 7.61,
4.16 and 4.48 against 9.42, 7.52, 4.40 and 4.36. Row 7, repeated `one_shot` on rot-d3, gave 3.08
to 3.74 over four passes against 4.92 here. Its two orders in the main run read 70 us and 109 us.
It is still a loss, and 4.92 is too high.

| # | Circuit | Step | Batch | Output | Kind | Rival | Ratio | Old ratio | sdim, both orders | Rival, both orders | sdim with RESET columns |
|---:|---|---|---:|---|---|---|---:|---:|---:|---:|---:|
| 1 | rep-d9 | one_shot_again |  | measured columns | first | stim | 9.42 | 10.40 | 424 us / 437 us | 45.1 us / 46.2 us | 40.3 us / 50.8 us, ratio 0.99 |
| 2 | rep-d9 | one_shot |  | measured columns | first | stim | 9.41 | 10.95 | 409 us / 389 us | 41.5 us / 43.2 us | 49 us / 48.9 us, ratio 1.15 |
| 3 | rot-d3 | one_shot_again |  | measured columns | first | stim | 7.57 | 8.39 | 496 us / 482 us | 64.4 us / 64.7 us | 58.3 us / 57.8 us, ratio 0.90 |
| 4 | rot-d3 | one_shot |  | measured columns | first | stim | 7.52 | 8.45 | 377 us / 431 us | 57.3 us / 50.2 us | 52.3 us / 52.5 us, ratio 0.98 |
| 5 | rot-d5 | one_shot_again |  | measured columns | first | stim | 6.06 | 5.22 | 438 us / 421 us | 71 us / 70.6 us | 49.8 us / 50.5 us, ratio 0.71 |
| 6 | rot-d5 | one_shot |  | measured columns | first | stim | 5.49 | 5.46 | 410 us / 412 us | 71.2 us / 78.9 us | 55.9 us / 65.1 us, ratio 0.80 |
| 7 | rot-d3 | one_shot |  | measured columns | repeated | stim | 4.92 | 4.27 | 70.3 us / 109 us | 17.8 us / 17.8 us | 6.58 us / 6.42 us, ratio 0.37 |
| 8 | rep-d9 | one_shot |  | measured columns | repeated | stim | 4.55 | 6.58 | 63.1 us / 64.7 us | 15.1 us / 13.1 us | 8.16 us / 10.3 us, ratio 0.65 |
| 9 | rep-d81 | one_shot_again |  | measured columns | first | stim | 4.40 | 2.89 | 2.7 ms / 2.66 ms | 609 us / 607 us | 449 us / 472 us, ratio 0.76 |
| 10 | rot-d3 | measure_first | 1 | packed, measured columns | repeated | stim | 4.36 | 4.70 | 122 us / 105 us | 26.1 us / 26 us | 63.7 us / 70.2 us, ratio 2.57 |
| 11 | rep-d9 | measure_first | 1 | default, measured columns | repeated | stim | 4.35 | 4.70 | 117 us / 120 us | 27.2 us / 27.4 us | 73.6 us / 75 us, ratio 2.72 |
| 12 | fresh-rot-d5 | one_shot_again |  | measured columns | first | stim | 4.31 | 3.59 | 514 us / 432 us | 112 us / 107 us | 77.6 us / 70.1 us, ratio 0.67 |
| 13 | fresh-rot-d5 | one_shot |  | measured columns | first | stim | 4.24 | 3.71 | 459 us / 417 us | 101 us / 105 us | 65.7 us / 74.2 us, ratio 0.68 |
| 14 | rep-d81 | one_shot |  | measured columns | first | stim | 4.04 | 2.76 | 2.33 ms / 2.38 ms | 592 us / 575 us | 498 us / 447 us, ratio 0.81 |
| 15 | rep-d9 | measure_first | 1 | packed, measured columns | repeated | stim | 4.01 | 4.73 | 108 us / 111 us | 27.3 us / 27.5 us | 73.9 us / 79.1 us, ratio 2.79 |
| 16 | rep-d9 | one_shot_again |  | measured columns | repeated | stim | 4.00 | 4.93 | 37.2 us / 40.3 us | 9.75 us / 9.64 us | 2.82 us / 2.74 us, ratio 0.29 |
| 17 | rot-d3 | measure_first | 64 | default, measured columns | repeated | stim | 3.97 | 4.12 | 1.77 us / 1.95 us | 469.0 ns / 467.9 ns | 1.1 us / 1.01 us, ratio 2.25 |
| 18 | rot-d3 | measure_first | 1 | default, measured columns | repeated | stim | 3.89 | 4.69 | 104 us / 97.5 us | 25.8 us / 26 us | 63.2 us / 62.2 us, ratio 2.42 |
| 19 | rot-d3 | measure_first | 64 | packed, measured columns | repeated | stim | 3.64 | 4.07 | 1.85 us / 1.97 us | 529.4 ns / 522.7 ns | 1.02 us / 1.02 us, ratio 1.94 |
| 20 | rot-d3-r5000 | one_shot |  | measured columns | first | stim | 3.59 | 3.32 | 25.1 ms / 23.5 ms | 6.59 ms / 6.94 ms | 5.27 ms / 4.63 ms, ratio 0.73 |
| 21 | rot-d3-r5000 | one_shot_again |  | measured columns | first | stim | 3.29 | 3.21 | 21.1 ms / 21.1 ms | 6.33 ms / 6.5 ms | 4.22 ms / 4.06 ms, ratio 0.65 |
| 22 | rep-d9 | measure_first | 64 | default, measured columns | repeated | stim | 3.20 | 3.48 | 1.79 us / 2.07 us | 615.5 ns / 584.2 ns | 1.42 us / 1.21 us, ratio 2.19 |
| 23 | rot-d5 | measure_first | 1 | default, measured columns | repeated | stim | 3.05 | 3.02 | 186 us / 161 us | 56.6 us / 56.7 us | 114 us / 151 us, ratio 2.31 |
| 24 | fresh-rot-d5 | measure_first | 1 | default, measured columns | repeated | stim | 3.05 | 2.47 | 226 us / 344 us | 92.5 us / 90.5 us | 215 us / 183 us, ratio 2.17 |
| 25 | rot-d3-r5000 | one_shot |  | measured columns | repeated | stim | 3.04 | 2.47 | 20.5 ms / 21 ms | 6.97 ms / 6.67 ms | 4.27 ms / 3.93 ms, ratio 0.60 |
| 26 | rot-d5 | measure_first | 1 | packed, measured columns | repeated | stim | 2.91 | 3.00 | 166 us / 163 us | 56.6 us / 56.7 us | 111 us / 116 us, ratio 2.01 |
| 27 | rot-d5-r1000 | one_shot |  | measured columns | first | stim | 2.91 | 2.26 | 10.9 ms / 10.8 ms | 3.91 ms / 3.57 ms | 2.24 ms / 2.29 ms, ratio 0.61 |
| 28 | rep-d9 | measure_first | 64 | packed, measured columns | repeated | stim | 2.87 | 3.42 | 1.87 us / 1.93 us | 654.8 ns / 667.7 ns | 1.57 us / 1.23 us, ratio 2.09 |
| 29 | rot-d5-r1000 | one_shot_again |  | measured columns | first | stim | 2.83 | 2.34 | 11.3 ms / 9.78 ms | 3.64 ms / 3.77 ms | 2.03 ms / 1.78 ms, ratio 0.51 |
| 30 | rot-d5 | measure_first | 64 | default, measured columns | repeated | stim | 2.78 | 2.34 | 3.37 us / 2.84 us | 1.08 us / 1.14 us | 2.01 us / 2.08 us, ratio 1.84 |
| 31 | rot-d11 | one_shot |  | measured columns | first | stim | 2.77 | 1.76 | 1.2 ms / 1.03 ms | 397 us / 404 us | 292 us / 287 us, ratio 0.72 |
| 32 | rot-d11 | one_shot_again |  | measured columns | first | stim | 2.74 | 1.65 | 1.05 ms / 965 us | 374 us / 362 us | 296 us / 279 us, ratio 0.78 |
| 33 | rep-d81 | one_shot |  | measured columns | repeated | stim | 2.65 | 2.11 | 1.38 ms / 1.81 ms | 600 us / 592 us | 368 us / 412 us, ratio 0.65 |
| 34 | rot-d5 | one_shot |  | measured columns | repeated | stim | 2.64 | 2.63 | 86.3 us / 113 us | 39.5 us / 35.2 us | 15.3 us / 19.1 us, ratio 0.46 |
| 35 | rot-d11-p0.01 | one_shot_again |  | measured columns | first | stim | 2.64 | 1.68 | 1.1 ms / 1.03 ms | 399 us / 406 us | 319 us / 304 us, ratio 0.77 |
| 36 | rot-d5 | measure_first | 64 | packed, measured columns | repeated | stim | 2.62 | 2.34 | 2.95 us / 3.42 us | 1.22 us / 1.2 us | 2.01 us / 2.17 us, ratio 1.72 |
| 37 | rot-d11-p0.01 | one_shot |  | measured columns | first | stim | 2.56 | 1.79 | 974 us / 984 us | 367 us / 400 us | 293 us / 321 us, ratio 0.80 |
| 38 | rot-d11-biased | one_shot |  | measured columns | first | stim | 2.50 | 1.78 | 953 us / 948 us | 361 us / 401 us | 295 us / 302 us, ratio 0.78 |
| 39 | rot-d5-r1000 | one_shot |  | measured columns | repeated | stim | 2.42 | 1.80 | 8.87 ms / 9.18 ms | 3.73 ms / 3.74 ms | 1.74 ms / 2 ms, ratio 0.50 |
| 40 | rot-d3 | one_shot_again |  | measured columns | repeated | stim | 2.41 | 3.22 | 35.7 us / 37.8 us | 15.3 us / 15.2 us | 2.91 us / 2.71 us, ratio 0.18 |

### Absolute gaps of the same rows

| # | Circuit | Step | Batch | Output | Kind | Rival | Gap |
|---:|---|---|---:|---|---|---|---:|
| 1 | rep-d9 | one_shot_again |  | measured columns | first | stim | 385 us |
| 2 | rep-d9 | one_shot |  | measured columns | first | stim | 357 us |
| 3 | rot-d3 | one_shot_again |  | measured columns | first | stim | 424 us |
| 4 | rot-d3 | one_shot |  | measured columns | first | stim | 351 us |
| 5 | rot-d5 | one_shot_again |  | measured columns | first | stim | 358 us |
| 6 | rot-d5 | one_shot |  | measured columns | first | stim | 336 us |
| 7 | rot-d3 | one_shot |  | measured columns | repeated | stim | 71.8 us |
| 8 | rep-d9 | one_shot |  | measured columns | repeated | stim | 49.8 us |
| 9 | rep-d81 | one_shot_again |  | measured columns | first | stim | 2,068 us |
| 10 | rot-d3 | measure_first | 1 | packed, measured columns | repeated | stim | 87.9 us |
| 11 | rep-d9 | measure_first | 1 | default, measured columns | repeated | stim | 91.5 us |
| 12 | fresh-rot-d5 | one_shot_again |  | measured columns | first | stim | 364 us |
| 13 | fresh-rot-d5 | one_shot |  | measured columns | first | stim | 335 us |
| 14 | rep-d81 | one_shot |  | measured columns | first | stim | 1,770 us |
| 15 | rep-d9 | measure_first | 1 | packed, measured columns | repeated | stim | 82.4 us |
| 16 | rep-d9 | one_shot_again |  | measured columns | repeated | stim | 29.1 us |
| 17 | rot-d3 | measure_first | 64 | default, measured columns | repeated | stim | 89.2 us |
| 18 | rot-d3 | measure_first | 1 | default, measured columns | repeated | stim | 74.7 us |
| 19 | rot-d3 | measure_first | 64 | packed, measured columns | repeated | stim | 88.8 us |
| 20 | rot-d3-r5000 | one_shot |  | measured columns | first | stim | 17,552 us |
| 21 | rot-d3-r5000 | one_shot_again |  | measured columns | first | stim | 14,709 us |
| 22 | rep-d9 | measure_first | 64 | default, measured columns | repeated | stim | 84.8 us |
| 23 | rot-d5 | measure_first | 1 | default, measured columns | repeated | stim | 117 us |
| 24 | fresh-rot-d5 | measure_first | 1 | default, measured columns | repeated | stim | 194 us |
| 25 | rot-d3-r5000 | one_shot |  | measured columns | repeated | stim | 13,920 us |
| 26 | rot-d5 | measure_first | 1 | packed, measured columns | repeated | stim | 108 us |
| 27 | rot-d5-r1000 | one_shot |  | measured columns | first | stim | 7,123 us |
| 28 | rep-d9 | measure_first | 64 | packed, measured columns | repeated | stim | 79.1 us |
| 29 | rot-d5-r1000 | one_shot_again |  | measured columns | first | stim | 6,829 us |
| 30 | rot-d5 | measure_first | 64 | default, measured columns | repeated | stim | 128 us |
| 31 | rot-d11 | one_shot |  | measured columns | first | stim | 712 us |
| 32 | rot-d11 | one_shot_again |  | measured columns | first | stim | 641 us |
| 33 | rep-d81 | one_shot |  | measured columns | repeated | stim | 997 us |
| 34 | rot-d5 | one_shot |  | measured columns | repeated | stim | 62.1 us |
| 35 | rot-d11-p0.01 | one_shot_again |  | measured columns | first | stim | 661 us |
| 36 | rot-d5 | measure_first | 64 | packed, measured columns | repeated | stim | 126 us |
| 37 | rot-d11-p0.01 | one_shot |  | measured columns | first | stim | 595 us |
| 38 | rot-d11-biased | one_shot |  | measured columns | first | stim | 570 us |
| 39 | rot-d5-r1000 | one_shot |  | measured columns | repeated | stim | 5,293 us |
| 40 | rot-d3 | one_shot_again |  | measured columns | repeated | stim | 21.5 us |

## Largest memory losses

The 20 largest ratios, taking the larger of the two Stim figures, with each figure named. MiB
are the mean of both orders. sdim is in the columns Stim writes for measurement steps.

| # | Circuit | Step | Batch | Output | Rival | sdim | Rival, NumPy loaded | Ratio | Gap | Rival as it is | Ratio as it is | Gap as it is |
|---:|---|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | rot-d11-biased | dem |  |  | stim | 56.3 MiB | 39.7 MiB | 1.42 | 16.6 MiB | 29.3 MiB | 1.92 | 27.0 MiB |
| 2 | rep-d81 | dem |  |  | stim | 68.1 MiB | 46.6 MiB | 1.46 | 21.5 MiB | 36.1 MiB | 1.89 | 32.0 MiB |
| 3 | rep-d9 | dem |  |  | stim | 44.6 MiB | 34.6 MiB | 1.29 | 10.0 MiB | 24.3 MiB | 1.84 | 20.3 MiB |
| 4 | rot-d3 | dem |  |  | stim | 44.4 MiB | 34.5 MiB | 1.28 | 9.8 MiB | 24.2 MiB | 1.84 | 20.2 MiB |
| 5 | rot-d5 | dem |  |  | stim | 45.0 MiB | 34.9 MiB | 1.29 | 10.0 MiB | 24.6 MiB | 1.83 | 20.4 MiB |
| 6 | fresh-rot-d5 | one_shot_again |  | measured columns | stim | 43.1 MiB | 34.5 MiB | 1.25 | 8.6 MiB | 24.2 MiB | 1.78 | 18.9 MiB |
| 7 | rot-d3 | one_shot_again |  | measured columns | stim | 42.9 MiB | 34.4 MiB | 1.25 | 8.5 MiB | 24.1 MiB | 1.78 | 18.8 MiB |
| 8 | rot-d3 | one_shot |  | measured columns | stim | 42.9 MiB | 34.5 MiB | 1.24 | 8.4 MiB | 24.2 MiB | 1.78 | 18.8 MiB |
| 9 | rep-d9 | one_shot_again |  | measured columns | stim | 43.0 MiB | 34.5 MiB | 1.25 | 8.5 MiB | 24.2 MiB | 1.78 | 18.8 MiB |
| 10 | rot-d5 | one_shot_again |  | measured columns | stim | 43.0 MiB | 34.5 MiB | 1.25 | 8.5 MiB | 24.2 MiB | 1.77 | 18.8 MiB |
| 11 | rep-d9 | one_shot |  | measured columns | stim | 43.0 MiB | 34.6 MiB | 1.24 | 8.4 MiB | 24.2 MiB | 1.77 | 18.7 MiB |
| 12 | rot-d5 | one_shot |  | measured columns | stim | 43.1 MiB | 34.6 MiB | 1.25 | 8.5 MiB | 24.3 MiB | 1.77 | 18.8 MiB |
| 13 | fresh-rot-d5 | one_shot |  | measured columns | stim | 43.1 MiB | 34.6 MiB | 1.25 | 8.5 MiB | 24.3 MiB | 1.77 | 18.7 MiB |
| 14 | rot-d11-biased | one_shot_again |  | measured columns | stim | 45.6 MiB | 36.3 MiB | 1.25 | 9.2 MiB | 26.0 MiB | 1.75 | 19.6 MiB |
| 15 | rot-d11-p0.01 | one_shot_again |  | measured columns | stim | 45.6 MiB | 36.3 MiB | 1.25 | 9.2 MiB | 26.0 MiB | 1.75 | 19.5 MiB |
| 16 | rot-d11 | one_shot_again |  | measured columns | stim | 45.5 MiB | 36.3 MiB | 1.25 | 9.2 MiB | 26.0 MiB | 1.75 | 19.5 MiB |
| 17 | rot-d11-biased | one_shot |  | measured columns | stim | 45.6 MiB | 36.4 MiB | 1.25 | 9.2 MiB | 26.1 MiB | 1.74 | 19.5 MiB |
| 18 | rot-d11-p0.01 | one_shot |  | measured columns | stim | 45.5 MiB | 36.4 MiB | 1.25 | 9.2 MiB | 26.1 MiB | 1.74 | 19.4 MiB |
| 19 | rot-d11 | one_shot |  | measured columns | stim | 45.5 MiB | 36.4 MiB | 1.25 | 9.2 MiB | 26.1 MiB | 1.74 | 19.4 MiB |
| 20 | rep-d81 | dem_sample | 64 | default | stim | 68.7 MiB | 47.6 MiB | 1.44 | 21.1 MiB | 40.5 MiB, loads NumPy itself | 1.70 | 28.2 MiB |

## Memory losses with the most MiB at stake

Ranked with NumPy loaded for both.

| # | Circuit | Step | Batch | Output | Kind | Rival | Ratio | Old ratio | sdim, both orders | Rival, both orders | sdim with RESET columns | Stim as it is |
|---:|---|---|---:|---|---|---|---:|---:|---:|---:|---:|---|
| 1 | rot-d3-r5000 | one_shot |  | measured columns | memory | stim | 1.24 | 1.34 | 151.4 MiB / 151.4 MiB | 121.9 MiB / 121.9 MiB | 123.9 MiB / 123.8 MiB, ratio 1.02 | 111.6 MiB / 111.6 MiB, ratio 1.36 |
| 2 | rot-d3-r5000 | one_shot_again |  | measured columns | memory | stim | 1.24 | 1.34 | 151.4 MiB / 151.3 MiB | 121.9 MiB / 121.9 MiB | 123.9 MiB / 123.9 MiB, ratio 1.02 | 111.6 MiB / 111.6 MiB, ratio 1.36 |
| 3 | rot-d3-r5000 | measure_sample | 1024 | default, measured columns | memory | stim | 1.17 | 1.26 | 168.9 MiB / 168.9 MiB | 144.6 MiB / 144.7 MiB | 219.2 MiB / 219.2 MiB, ratio 1.51 | 140.4 MiB / 140.5 MiB, ratio 1.20, Stim loads NumPy itself |
| 4 | rep-d81 | dem_sample | 1024 | default | memory | stim | 1.41 | 1.91 | 74.7 MiB / 74.8 MiB | 53.0 MiB / 53.0 MiB |  | 49.1 MiB / 49.1 MiB, ratio 1.52, Stim loads NumPy itself |
| 5 | rep-d81 | dem_sample | 1024 | packed | memory | stim | 1.45 | 2.04 | 69.2 MiB / 69.2 MiB | 47.6 MiB / 47.6 MiB |  | 43.4 MiB / 43.4 MiB, ratio 1.60, Stim loads NumPy itself |
| 6 | rep-d81 | dem |  |  | memory | stim | 1.46 | 1.99 | 68.0 MiB / 68.1 MiB | 46.6 MiB / 46.6 MiB |  | 36.1 MiB / 36.1 MiB, ratio 1.89 |
| 7 | rep-d81 | dem_sample | 64 | default | memory | stim | 1.44 | 2.04 | 68.7 MiB / 68.7 MiB | 47.6 MiB / 47.6 MiB |  | 40.5 MiB / 40.6 MiB, ratio 1.70, Stim loads NumPy itself |
| 8 | rep-d81 | dem_sample | 1 | default | memory | stim | 1.43 | 2.04 | 68.2 MiB / 68.1 MiB | 47.6 MiB / 47.7 MiB |  | 40.5 MiB / 40.5 MiB, ratio 1.68, Stim loads NumPy itself |
| 9 | rep-d81 | dem_sample | 1 | packed | memory | stim | 1.43 | 2.04 | 68.1 MiB / 68.1 MiB | 47.6 MiB / 47.6 MiB |  | 40.5 MiB / 40.5 MiB, ratio 1.68, Stim loads NumPy itself |
| 10 | rep-d81 | dem_sample | 64 | packed | memory | stim | 1.43 | 2.04 | 68.0 MiB / 68.0 MiB | 47.6 MiB / 47.6 MiB |  | 40.4 MiB / 40.5 MiB, ratio 1.68, Stim loads NumPy itself |

## Files

- `comparisons.csv` has one row per comparison: `reference` (`sdim` or `sdim_measured`), the
  cell, the rival, `verdict` (`win`, `tie`, `loss`), `ratio`, `ratio_0` and `ratio_1` for the two
  orders, both tools' figures in both orders, `work`, `stim_process`, `old_verdict`, `old_ratio`
  and `old_source`.
- `main/` has the raw files of the timing pass, one per mode, step and circuit. Files whose names
  start with `x-` hold the extra circuits and batch sizes. The repeated `frame_sample` and
  `loop_dem` pieces ran before `gc.collect(0)` was added, and their cells have no `prepare` step.
  In these files `imported_in_call` lists every module loaded during the cell, `prepare`
  included.
- `asis/` is the Stim memory pass and `stages.jsonl` the memory stages.
- `before-repair/` has `dem_first` and `dem_setup` without the collection.
- `side-by-side/` is the trial of two cells at once, with its script, and `retime/` the second
  timing of five large losses.
- `ab-637af054/` and `ab-51fc1caa/` are the two passes of the commit comparison.
- `scripts/` has the work lists, the driver and the analysis. To repeat a run, check out the
  grid at `1d031c92` with `grid.patch`, set the interpreters as in `env.sh`, and run
  these from this folder, with `GRID_DIR` and `GRID_REPO` pointing at the grid and the built
  sdim. First `WORKLIST=scripts/worklist-extra.json PREFIX=x- python scripts/driver.py OUTDIR/main`, then
  `WORKLIST=scripts/worklist.json python scripts/driver.py OUTDIR/main`. Then the same work list under
  `GRID_NO_NUMPY=1` with `python scripts/driver.py OUTDIR/asis --asis`, and once more with
  `WORKLIST=scripts/worklist-asis-extra.json PREFIX=x-`. `python scripts/analyze.py OUTDIR` writes
  `comparisons.csv` and the tables, and reads `OUTDIR/main/` and `OUTDIR/asis/`.
