# What uses memory during packed frame setup?

**One packed frame shot used 41.87 MiB with the revised adapter and 44.67 MiB in the archive control.** The difference was 2.80 MiB with results live. Separating version discovery and letting the worker load dependencies as needed reduced the mean by 2.71 MiB. Using the smaller circuit conversion module reduced the mean by another 0.09 MiB.

The new adapter starts setup with a smaller footprint. It loads the native extension during setup, so that interval grows even as the live total falls. The extra pages belong largely to imports. Constructing the `Program` object itself accounts for little of the change.

## One packed frame shot

Each row gives means in MiB across rotated distances 3, 5 and 11. Each distance has four repetitions in fresh workers. Reset is the resident level after runner creation and garbage collection. Setup covers building the callable. First call ends while both arrays are live. The first three columns add to the live level before rounding.

| Worker preparation | At reset | Setup | First call | Live total |
| --- | ---: | ---: | ---: | ---: |
| Archive control | 40.955 | 2.707 | 1.007 | 44.669 |
| Separate versions | 30.273 | 10.601 | 1.084 | 41.957 |
| Revised adapter | 30.147 | 10.667 | 1.056 | 41.869 |

The separate version check reduced live memory in 12 of 12 pairs. The smaller conversion module reduced it in 10 of 12 pairs. Its effect ranged from 184 KiB higher to 268 KiB lower.

The archive control uses the earlier NumPy-first order with normal loaders. It selects the native backend and reads versions, including Git metadata, before constructing the runner. Separate versions uses that same adapter with the version record supplied by a separate process. The revised adapter also takes circuit conversion from a small module instead of importing the comparison harness. All three had identical version records. The tables measure the sample worker alone. They exclude the memory of the separate version process.

## Which part of setup grows?

Fresh workers repeated the steps of the adapter separately. They imported `Program`, converted the benchmark input into an SDIM circuit and constructed a program. They then called the original adapter method with its circuit and program caches populated. The direct workers above called that method with empty caches. The [control table](controls.csv) gives their differences, including the largest absolute difference in each group of four pairs.

All entries are MiB. The final column is the file-backed part of the SDIM extension within the import column. Adding it again would double count those pages.

| Worker preparation | Import | Convert | Construct | Make callable | Split setup | Native file within import |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Archive control | 2.471 | 0.215 | 0.021 | 0.000 | 2.707 | 0.000 |
| Separate versions | 10.308 | 0.288 | 0.021 | 0.000 | 10.618 | 6.042 |
| Revised adapter | 10.308 | 0.284 | 0.016 | 0.000 | 10.607 | 6.031 |

Importing `Program` added 31 modules in the archive control and 45 with the revised adapter. Of the latter, 43 belonged to SDIM. The archive control already had `sdim.circuit`, `sdim._backend` and `sdim._native` in memory. The other two groups first loaded them during this import. In this SDIM revision, the end of `sdim/program.py` imports several simulation modules and calls `_extension.load()`.

## Allocation measurements

Independent workers traced allocations with Python's `tracemalloc`. Each entry below is a mean in KiB across six one-shot workers per interval, two at each distance. Each trace started immediately before its interval. The table counts allocations from that interval still live at its end. The frozen importlib column is the part of setup whose innermost recorded allocation site belonged to the frozen import machinery. Import, conversion and construction each used their own workers. Their sum can differ from the direct setup measurement.

| Worker preparation | Setup | Frozen importlib within setup | Import | Convert | Construct |
| --- | ---: | ---: | ---: | ---: | ---: |
| Archive control | 2498.918 | 1740.945 | 2288.344 | 209.378 | 0.656 |
| Separate versions | 3735.248 | 2772.039 | 3523.868 | 210.175 | 0.656 |
| Revised adapter | 3736.861 | 2773.796 | 3525.561 | 210.175 | 0.656 |

In the archive control, the traced bytes retained during conversion rose from 32.0 KiB at distance 3 to 88.5 KiB at distance 5 and 507.6 KiB at distance 11. The separate constructor snapshots averaged 672 bytes.

Another six workers per preparation recorded the change in traced live bytes during each Python import lookup. The table gives KiB per worker after subtracting child lookups. A lookup on an already loaded module can still register a small allocation. The [complete list](imports.csv) also gives inclusive values and the number of workers that acquired each module.

| Module | Archive control | Separate versions | Revised adapter |
| --- | ---: | ---: | ---: |
| `sdim.program` | 936.804 | 968.738 | 969.535 |
| `sdim.circuit` | 0.062 | 485.394 | 485.420 |
| `sdim._native` | 0.000 | 363.755 | 363.924 |
| `sdim._frame_forward` | 230.440 | 231.451 | 231.533 |
| `sdim._measurement_records` | 111.205 | 111.812 | 111.799 |
| `sdim.tableau.tableau_runner` | 110.204 | 110.885 | 110.998 |
| `sdim.dem_fast` | 89.471 | 90.824 | 90.874 |

These estimates include the cost of observing imports. Traced bytes can miss native allocations. The allocator and resident-page measurements cover some of the same memory. Keep those three views separate. The figures cannot establish the savings of deferring a module, since another operation might immediately load it.

## Coverage and calibration

The study ran on Linux x86-64 with SDIM `3def83e362389202f3b4f41a23c0149e8bb8426f`, the native AVX2 backend, Python 3.12.15 and NumPy 2.5.5. The grid came from `3183f292114a6513f854a1379b9302ac9192cd43`. The revised harness patch has SHA-256 `a8e85615874490a94e28020e922e1435651150171916b09915664eaef63b712f`. Both harness copies used precompiled bytecode and the same SDIM binary. Each child used one pinned CPU and a single thread. Each circuit and batch combination stayed on one core, and the order of preparations and direct versus split calls reversed on alternating repetitions.

The earlier NumPy-first controls with regular loaders used 2.732 MiB during setup and 44.721 MiB with results live. Instrumenting the loaders in that study gave 2.748 MiB and 44.740 MiB. Here the corresponding archive control used 2.707 MiB and 44.669 MiB. The [reference levels](reference.csv) retain 108 SDIM controls from `2026-12-30-compiled-memory`. The earlier `plain` and `split` groups both loaded NumPy first, with loader callbacks recorded only for `split`. The earlier `original` group used the ordinary version-discovery order. In the new [resident measurements](endpoints.csv), `split` instead refers to the separate setup steps. The parent read Linux `smaps` while each child waited at a boundary. These checkpoints measure resident memory. The experiment does not measure throughput or peak memory.

## Replay

Run `python3 -IB verify.py` here with Python 3.11 or later and the standard library. The verifier checks the panels, units, module inventory, nested import accounting, allocation totals and digests. It rebuilds four CSV summaries and checks the reported figures.

- [Endpoints](endpoints.csv) cover 216 workers for batches of 1, 64 and 1,024. Absolute readings are KiB. Resident memory equals anonymous pages plus five file-backed categories. The heap and private counts overlap the other categories. [Stages](stages.csv) gives means for each case, batch and preparation.
- [Modules](modules.csv) and [allocator readings](allocator.csv) cover 18 separate workers each. The module list retains all setup additions, plus SDIM and adapter names before setup. The initial count includes modules already present. The allocator records Python block counts and glibc `mallinfo2` byte counts. Used and free bytes sum to the arena. The allocator deltas in [allocations](allocations.csv) use the sum of used and mapped bytes.
- [Traces](traces.csv) and [allocation sites](sites.csv) cover the same 90 workers. A trace records the current and maximum traced bytes, then takes a snapshot. A few bytes can be allocated between readings. The site table groups snapshot blocks by innermost module or category and tracing domain. The summary uses snapshot bytes.
- [Import calls](calls.csv) cover 18 more workers. Each row records one return from Python's import lookup, with nested calls preceding their parent. Inclusive bytes include child calls. Exclusive bytes subtract the inclusive changes of immediate children.
