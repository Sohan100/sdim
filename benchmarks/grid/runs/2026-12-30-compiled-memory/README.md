# Where resident memory changes with precompiled bytecode

**One packed frame shot used 44.74 MiB in SDIM and 31.48 MiB in Stim with results live.** Of the 13.26 MiB difference, 10.05 MiB appeared before setup, 2.39 MiB during setup and 0.82 MiB in the call. These are means across rotated distances 3, 5 and 11. Each circuit has four paired measurements. The [per-circuit tables](one-shot.md) also include unpacked output and both record policies.

The largest individual differences occur while the benchmark reads versions and creates the runner. Those two intervals contribute 6.59 MiB together in the frame test. They include imports and work done by the adapters. A useful next experiment would isolate version lookup and runner construction before changing the kernels. The NumPy increments are similar. Loading the simulator extension is 1.87 MiB larger on the SDIM side.

## One packed shot

All entries below are MiB. Each column averages 12 fresh workers per tool. A positive difference means SDIM used more memory during that interval. The measurements-only columns use the grid's `sdim_measured` adapter to return the same number of measurement bits as Stim.

| Interval | SDIM frames | Stim frames | Difference | SDIM measurements | Stim measurements | Difference |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Initial worker | 14.062 | 13.939 | +0.123 | 14.056 | 13.941 | +0.114 |
| NumPy | 11.725 | 11.761 | −0.035 | 11.716 | 11.699 | +0.017 |
| Package excluding extension | 1.766 | 0.041 | +1.724 | 1.760 | 0.041 | +1.719 |
| Extension loader | 6.544 | 4.671 | +1.873 | 6.523 | 4.692 | +1.831 |
| Version lookup | 3.046 | 0.000 | +3.046 | 3.043 | 0.000 | +3.043 |
| Circuit input | 0.311 | 0.542 | −0.230 | 0.315 | 0.542 | −0.227 |
| Runner creation | 3.544 | 0.000 | +3.544 | 6.047 | 0.000 | +6.047 |
| Collection and counter reset | 0.014 | 0.004 | +0.010 | 0.012 | 0.005 | +0.007 |
| Setup | 2.748 | 0.359 | +2.388 | 0.240 | 0.447 | −0.208 |
| First call | 0.980 | 0.163 | +0.817 | 2.136 | 0.184 | +1.952 |
| **Live total** | **44.740** | **31.480** | **+13.260** | **45.848** | **31.552** | **+14.296** |

We subtract before rounding. SDIM's default record output also includes resets. With that policy the mean live total was 45.513 MiB, including 2.742 MiB in setup and 1.762 MiB in the call. The measurements-only adapter loads some code earlier when preparing the runner. Comparing the two setup increments in isolation would overstate the difference in preparation cost.

## Live memory and peak memory can give different answers

For 1,048,576 shots at rotated distance 11 the packed measurements have 1,441 bits per shot. Each row needs 181 whole bytes. All three rows below use the same circuit. The table gives four-worker means in MiB.

| Tool | Returned arrays | Live resident pages | Worker `VmHWM` |
| --- | ---: | ---: | ---: |
| SDIM measurements only | 181 | 229.502 | 227.768 |
| Stim measurements | 181 | 214.071 | 604.976 |
| SDIM with 1,441 additional reset bits per shot | 361 | 409.562 | 408.025 |

Stim has the smaller live footprint for the matched output. SDIM has the smaller measured peak. The gap between the returned array and the peak can include scratch space released before the result is read. The live resident total and the peak use different kernel counters.

## How to read the intervals

- A fresh child waited for its parent at each boundary. The parent summed the resident pages in Linux `smaps`. The initial worker includes Python, the benchmark worker and the loaded adapter stub. Neither simulator nor NumPy was imported at this point.
- The main split imports NumPy first. We recorded entry and return of each package-owned extension loader's `create_module` and `exec_module`. SDIM selected its native backend after importing the package. Stim loaded its architecture helper and SSE2 extension during package import. The intervals were disjoint. Their sum is the extension column, including initialization. Subtracting it from the growth between NumPy and completed native selection gives the package column.
- The worker then retrieved versions, built the input circuit, constructed the adapter runner and collected garbage before resetting the high-water mark. Setup created the callable for the requested batch and layout. Call covers the first execution up to the point where its returned arrays were still live. Each entry is the change in total resident pages across that interval. Negative changes are possible. Their sum, including the initial worker, equals the live total for every worker.
- The file-backed columns in [the stage table](stages.csv) provide another view of those same pages. Each mapping contributes its resident size less anonymous pages. Anonymous pages, including private copies of file pages, count once in the anonymous column. Adding the library mappings to the stage totals would double count memory.
- The grid's held and peak columns use the child's `VmRSS` at reset and `VmHWM` after the draw. These counters can lag changes to resident pages. In 2,152 of 2,200 workers the point-in-time `smaps` sum exceeded the reported peak. The parent observed the same high-water value as the child for all 2,200 calls. Its reset RSS was 2 MiB higher for 430 workers. The report uses the child's status readings for both grid counters. The [compiled grid](../2026-12-30-compiled/README.md) remains the primary peak comparison.
- A frame call returns separate detector and observable arrays. Packed lengths round each array up to whole bytes per shot. A measurement call returns one array. In the raw table, `grid_estimate_bytes` is the harness budget estimate before rounding and before SDIM reset records. `result_bytes` is the sum of the actual array sizes.

## Coverage and controls

The runs used SDIM revision `3def83e362389202f3b4f41a23c0149e8bb8426f` (native AVX2), Stim 1.16.0 (SSE2), Python 3.12.15 and NumPy 2.5.5. The grid harness came from `3183f292114a6513f854a1379b9302ac9192cd43`. The same compiled source inventory was checked before and after the experiment. Each child used one pinned CPU, one thread and seed 12345. Within each repetition the compared workers ran sequentially on one core. Both tool orders and both preparation orders ran twice. Repetitions could use different cores.

Seven circuit inputs covered frame and record sampling, default and packed arrays and batches from one to 1,048,576 where supported. The main split used 920 workers. Another 920 used the original adapter order with the standard loaders. For the three principal circuits through 1,024 shots we also ran 360 workers with NumPy first and the standard loaders. Median live differences between instrumented and plain NumPy-first workers were −20 KiB for SDIM, −22 KiB for measurements-only SDIM and −12 KiB for Stim. Individual differences were larger. These are process-level measurements on one system.

## Replay

Run `python3 -IB verify.py` here with Python 3.11 or later. Only the standard library is needed. The verifier checks the scheduled order, shapes, units and accounting identities, rebuilds the following summaries and verifies the file digests.

- [Endpoints](endpoints.csv) retain absolute readings in KiB except for the two byte counts. `beginN` and `endN` are the extension loader boundaries in observed order. Empty fields mark an uninstrumented interval. `released` and `done` follow removal of references to the arrays and then the callable.
- [Stages](stages.csv) gives means for the 230 circuit, operation, size, layout and adapter combinations under the main split.
- [Differences](differences.csv) contains both means and medians of per-pair SDIM minus Stim differences for 138 comparisons. Medians need not add up.
- [Controls](controls.csv) gives the paired differences between the main split and each control group. [One-shot tables](one-shot.md) give all the components for the three principal circuits.
