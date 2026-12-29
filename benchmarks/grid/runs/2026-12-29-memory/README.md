# Where memory goes in the December grid

**The archived 46 MiB at reset and 70 MiB at peak are medians across 1,546 tool-order comparisons.** Restricting the same table to rotated distance 3 or 11 and either sampling step gives 46 MiB at reset and 62 MiB at peak in each group. Those four groups contain 100 order records from 80 distinct SDIM observations. Different tools can contribute the same SDIM observation more than once.

[Measured stages and all 58 cells](tables.md) · [Machine-readable cell table](cells.csv) · [Original paired memory data](../2026-12-29/memory-by-order.csv)

This study measures the original SDIM base `7cc2786520121e1f93e1bfab7aa5b87921217a70` and grid `3183f292114a6513f854a1379b9302ac9192cd43`. The probes use Linux x86-64, two AMD EPYC 7763 sockets with 64 cores each (128 cores, 256 logical CPUs), CPython 3.12.15 and NumPy 2.5.5. CPU features include SSE2, SSE4.2, AVX, AVX2 and BMI2. Each worker uses the native AVX2 backend and one pinned logical CPU. Each size uses independent processes. These are baseline measurements. No implementation change is being evaluated.

## What the counters show

| Question | Observation |
|---|---|
| What is present before the first draw? | In 12 separate import probes, the harness already held 14.98 MiB of resident pages. Importing NumPy added a median 16.62 MiB. The lazy SDIM package added 0.02 MiB. Selecting the native backend added 16.58 MiB. |
| How much is directly mapped from libraries? | At reset, median resident file pages across the four groups were 5.66–5.75 MiB from NumPy and 5.82–5.89 MiB from the native extension. Anonymous pages account for another 31.60–31.92 MiB. The table also reports Python runtime and other mapped files. |
| How much is Python code from SDIM holding? | A separate tracing run attributes 0.234 MiB directly to lines in SDIM at reset. After setup this rises to about 0.715 MiB at distance 3 and 1.103 MiB at distance 11. These are traced allocations. They omit untraced native allocations. Traced extension allocations can be attributed to the calling Python code. |
| What stays after setup? | Setting up the program and case added a median 13.73 MiB of resident pages across the 58 cells. Sampling builds additional plans. Their native capacity counter covered 6,116–556,464 bytes, depending on circuit, step and batch. It includes circuit, run and applicable table storage. |
| How large are outputs? | At distance 11 and 1,048,576 shots, detector and observable arrays total 1,321 MiB by default or 166 MiB packed. The record array takes 2,882 MiB by default or 361 MiB packed. |
| What stays after output release? | In a separate two-call test for that default frame case, the pool retained 1 MiB of ordinary capacity and a 1,408 MiB virtual spare. Linux marked 1,321.11 MiB reclaimable. The next call reused both buffers. A 2,882 MiB measurement array exceeded the spare limit and its storage was returned. |

Import increments include file pages and anonymous memory. The mapped pages are part of those increments. **Keep the traced allocations, plan sizes, pool capacities and output byte counts separate from the resident page totals.** A Python array can reference a buffer owned by the native extension. The same storage can appear in multiple descriptions.

### Why the worker estimate can be low

The grid checks measurement output against the count of measurement records. The SDIM result also includes RESET columns for these two circuits. At distance 3 the result has 33 measurement and 33 RESET columns. At distance 11 it has 1,441 of each. Packed output also rounds up each array separately to a whole byte per shot.

For example, the distance-11 default measurement case at 1,048,576 shots passed the screen with an estimate of 1,510,998,016 bytes. It returned 3,021,996,032 bytes. All three detailed repetitions exceeded two billion bytes for this one cell. Across the 174 detailed workers, 117 estimates differed from returned sizes. The two distance-11 int64 cases at the largest batch were excluded by the original screen and stay excluded here. All original peaks are preserved.

## What was measured

1. The [archived first-call records](../2026-12-29/first.jsonl) give five workers per tool order. For each order, the table takes the median peak and the median of each worker’s peak less its reported increase.
2. The [resident counters](resident.csv) cover 432 new workers and 2,238 snapshots. A separate process read Linux process status and memory mappings while each worker paused. It subtracted anonymous pages within each mapping before assigning the rest to file groups. The 174 anchor workers use the ordinary one-call measurement and release the result. The 174 detail workers keep it alive for a snapshot. Another 72 workers made four calls at 1 or 1,024 shots with snapshots at calls one, three and four. Resident memory grew by a median 8 KiB from the first release to the fourth and 16 KiB between the first and fourth live snapshots. Twelve import workers isolate the startup sequence.
3. The [payload and plan counters](outputs.csv) use actual array shapes, dtypes and byte counts. The frame plan counter is the extension’s `bytes()` for the forward plan or its record noise plan. It covers selected native allocations after sampling. Setup can also keep program objects, allocators and imported modules live. The per-cell CSV records the change in resident pages after the draw minus the output payload. This residual can include scratch space, mapping changes, allocator rounding and untouched pages.
4. The [allocation data](allocations.csv) come from 696 additional interpreters. Each captures one terminal snapshot using Python tracing with four stack frames. The categories are direct SDIM Python, another Python site with an SDIM caller, other Python, the NumPy data domain and other domains. Direct attribution places the innermost recorded frame inside SDIM. Caller attribution finds SDIM only in an earlier frame. The setup, live and release peaks reset the tracing high-water counter immediately before that phase. The tracer’s bookkeeping is separate. The largest difference between the sum of all categories and the immediately preceding live counter was 124 bytes.
5. The [pool counters](retention.csv) compare normal reuse, fresh allocation and disabled reuse across 36 further workers, one per scenario and pool mode. The probes checked both draws and released every returned array. The final trim disables the pool in that process. Linux can reclaim pages reported as LazyFree under pressure. These observations describe this allocator and system.

The original processes exited. The new workers use additional instrumentation and have their own baselines. In the fresh detail workers the typical status reading at reset was 48 MiB. Linux reports coarse `VmRSS` and `VmHWM` counters and a more detailed page sum from `smaps`. The totals can differ by several MiB. An exact owner for every anonymous page at the earlier high-water instant cannot be inferred. The live-output snapshot is the closest measured breakdown, and the original high-water numbers stay beside it.

## Replay the tables

Run in this directory with Python 3.11 or later and the adjacent December results.

```sh
sha256sum -c SHA256SUMS
python -IB replay.py
```

The replay verifies the four new data files and two archived inputs, checks completeness and byte arithmetic, then reproduces the derived tables. Use `python -IB replay.py --write` to regenerate them. Columns in `cells.csv` use MiB unless marked `_bytes`. In `resident.csv`, `rss_kib` and `hwm_kib` are status counters and `total_kib` is the resident page sum. In `retention.csv`, `rss_kib` comes from the page sum and `peak_kib` is the status high-water value.
