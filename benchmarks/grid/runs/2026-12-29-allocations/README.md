# What allocates memory before the first sample

**Compiling Python source accounts for most of the increase in anonymous memory at both boundaries.** In the observed setup, the native phase includes importing `sdim.circuit`. Setup imports `sdim.program`. The operating system can keep pages resident after the parser releases temporary allocations. Both phases finish before the first sample is drawn.

This follows the [first memory split](../2026-12-29-memory/README.md). The [tables](tables.md) separate the four measurements below. The [mapping inventory](MAPS.md) also covers the integrated revision.

## Where the two increases occur

| Phase | Anonymous growth, control | Instrumented phase | Largest compiler contribution | Next operation |
|---|---:|---:|---:|---|
| Native | 10.47 MiB | 9.60 MiB | 9.55 MiB while compiling circuit.py | Selecting the native backend added 32 KiB anonymous and 6.16 MiB total RSS |
| Setup | 13.54 MiB | 14.52 MiB | 14.46 MiB while compiling program.py | Converting the circuit and constructing the Program and Case each had a median of zero additional anonymous pages |

Each figure is the median of 12 workers. Instrumentation can move about a MiB between phases. Measure the total with the control and read the call breakdown within the instrumented process. The 218,731-byte circuit module and the 469,110-byte program module each require considerably more memory to compile than their size on disk.

In fresh tracemalloc processes, the tracked peak was 14.18 MiB during the native phase and 22.57 MiB during setup. The corresponding live allocations at those boundaries totaled 1.75 MiB and 2.58 MiB. RSS counts resident pages, including file mappings, allocator space, and pages shared between processes. These quantities overlap.

## What changes with cached bytecode

Eight combinations cover the three modules `circuit`, `program` and `_frame_forward`. A checked-hash bytecode file lets the same CPython interpreter verify the source and skip compilation. Each combination ran in 24 new workers, half in each order. No sampler code changed. These cases stop after setup, before a draw.

| Precompiled files | Median anonymous increase from the end of lazy import through setup | Median paired change from source |
|---|---:|---:|
| None | 24.83 MiB | 0.00 MiB |
| circuit.py | 24.75 MiB | −0.06 MiB |
| program.py | 11.76 MiB | −13.27 MiB |
| circuit.py and program.py | 9.01 MiB | −16.05 MiB |
| All three | 7.48 MiB | −17.58 MiB |

All 24 matched comparisons used less anonymous memory with the three files cached. Caching the circuit module alone cut about 10 MiB in the native interval, then more pages became resident during setup. The two savings cannot be added. The measured change spans lazy import through setup. The grid still uses its original peak measurements, including the draw.

A separate diagnostic on glibc 2.38 compared a single allocator trim with a sham operation in disposable processes. Across the two source-only phases on the base, an additional 5.30 MiB and 8.90 MiB of anonymous heap pages became reclaimable, respectively. The change was near or below zero with all SDIM modules precompiled. This estimates allocator retention under these conditions. It gives no reason to trim a caller's heap in the sampler.

## Allocation and map inventory

- [Individual requests](requests.csv) and [caller stacks](callers.csv) contain every recorded request strictly above 65,536 bytes in the two Memray profiles on the base. Join by `caller`. Python frames and the first 16 available native frames run from inner to outer. The Python list omits the diagnostic wrapper. Unknown native symbols are preserved. A memory request may resize an existing buffer. Summing requests would double-count memory.
- [Worker totals](workers.csv) and [live sites](live-sites.csv) give the profiler's end-of-interval view. A live site sums all live allocations grouped by caller and allocator, so it can exceed 64 KiB through several smaller requests. In the individual list a release event records a matching free or unmap. Its absence alone cannot establish a leak.
- In four system-allocator workers, the native phase recorded 484 large compilation requests, eight source-read requests and sixteen 1 MiB Python arena mappings. All sixteen mappings went through `_PyMem_ArenaAlloc` during source compilation. Each worker also requested 131,904 bytes once through aligned C++ allocation under extension initialization. That call is consistent with nanobind's per-interpreter state. During setup, the system traces show 1,084 compilation requests, sixteen source reads, sixteen 1 MiB compiler arena mappings and 32 circuit growth requests. Two 171,222-byte buffers per distance-11 case came from `Circuit.add_gates`.
- [Traced totals](traced-totals.csv) and [individual live Python blocks](python-retained.csv) use separate tracemalloc workers. One 415,088-byte block per native-phase snapshot had a source compilation stack under the circuit import. Two 171,222-byte blocks remained at the end of distance-11 setup. There were no individual live blocks above the threshold in distance-3 setup.
- [Map pairs](maps.csv) include every region larger than 64 KiB at either endpoint in the map workers. [Totals](map-totals.csv) include smaller mappings. The kernel supplies a backing and counters without a Python or C++ call stack. The caller field for these snapshots is unassigned. Use the separate allocation profiles for observed call stacks, including transient requests and the Python arena mappings. There is no one-to-one match between a request and a region from another process. All map snapshots had one thread. No stack growth occurred at either phase.

## Conditions and reproduction

The base is `7cc2786520121e1f93e1bfab7aa5b87921217a70`, tree `726742deddbbad128b28b86e1aabb0eef59f5c9c`. The map and allocator retention controls also cover local revision `3def83e362389202f3b4f41a23c0149e8bb8426f`, tree `f95619ee1125b01d49c772c0e88c15ad84f1354a`. The [public review snapshot](https://github.com/Sohan100/sdim/commit/d90d7e2d28d5c9696ecdf3d93a78ba25b0b1cb7b) has that same tree. The comparison harness is `3183f292114a6513f854a1379b9302ac9192cd43`.

Measurements used Linux x86-64, AMD EPYC 7763, Python 3.12.15, NumPy 2.5.5 and the AVX2 extension. The circuit inputs were rotated distances 3 and 11, frame and measurement cases, seed 12345, one packed shot requested, one thread per worker. The native interval starts after importing NumPy and lazy SDIM. It ends after importing the backend and checking its selection. The setup interval starts after building the grid circuit and runner, collection and peak reset. It ends when the grid returns the case holding the program. Module execution and circuit conversion can therefore precede any sampling.

| Files | Method |
|---|---|
| [Loader calls](loader-calls.csv) and [medians](loader-medians.csv) | Separate control and instrumented workers. The parent reads memory counters at entry and exit. Nested loader work is assigned to the innermost operation. Module rows are subsets of the compiler row. |
| [Bytecode trials](source-parse.csv) | Order, distance, step, repetition and module selection identify the 192 workers. The 16 loader audits each apply to 12 workers. Four workers can run together. The schedule rank is independent of finish time. |
| [Base](reclaim-1.csv) and [integrated](reclaim-2.csv) retention | Matched endpoint processes for lazy import, backend selection, reset and setup. Compare released anonymous KiB after trim with the sham, then subtract the previous endpoint. Each value covers one worker pair at each endpoint. |
| [Allocation profiles](requests.csv) | Memray 1.21.1 with native stacks. Each system trace and each Python allocator trace ran in a separate worker. They overlap. The profiler reported symbol corrections for malloc and free. The native and Python views agree on the large non-arena request counts. |
| [Map method](MAPS.md) | Before and after readings from paused workers. Each revision has 12 independent workers. |

Run `python -IB replay.py` with Python 3.11 or later to check the manifest, event and stack coverage, phase counts, loader medians, mapping totals, paired results and Markdown. Use `python -IB replay.py --write` to regenerate the tables. The replay works from the published counters. It does not recollect memory traces.

## Next measurement

Keep the source-only grid as a control and add a separate ordinary installation with validated bytecode. Measure through the first draw with identical records, both tool orders and both cold and warm timings. For source-only callers, first test deferring imports of unused program functionality, then repeat the same end-to-end check. The [first DEM profile](../2026-12-29-dem-first/README.md) also shows substantial compilation time, at a later point when the sampler is made. Its timing fraction and these memory changes measure different quantities.
