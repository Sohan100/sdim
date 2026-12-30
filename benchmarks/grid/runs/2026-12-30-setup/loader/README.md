# Which pages account for the native import cost?

**The SDIM extension loader used 1.873 MiB more resident memory than Stim.** SDIM mapped 2.687 MiB more file-backed extension pages. It used 0.786 MiB less anonymous memory and 0.027 MiB less file-backed interpreter memory.

## Matched comparison

These are the same 12 pairs as the packed one-shot frame comparison in the compiled memory study. Rotated distances 3, 5 and 11 each contributed four pairs. Each pair ran on one core. Entries are means in MiB. We subtract before rounding.

| Tool | Total | Anonymous | Extension file | Interpreter file | Other files |
| --- | ---: | ---: | ---: | ---: | ---: |
| SDIM | 6.544 | 0.426 | 6.071 | 0.047 | 0.000 |
| Stim | 4.671 | 1.212 | 3.384 | 0.074 | 0.000 |
| SDIM minus Stim | +1.873 | −0.786 | +2.687 | −0.027 | 0.000 |

The [paired data](paired.csv) sum the changes during each extension loader's `create_module` and `exec_module` callbacks, including initialization. SDIM used its AVX2 backend. Stim 1.16.0 loaded its architecture helper and SSE2 extension. The rest of package import falls outside these intervals.

## Fresh SDIM imports

A separate experiment used 36 fresh workers on one pinned CPU. Each of the six possible orders of three import modes ran twice. Plain used the ordinary loaders. Split recorded the native loader callbacks during ordinary backend selection. Direct loaded the native extension before importing the backend. Each row gives component medians across 12 workers in MiB. Component medians can differ from the median total.

| Interval | Total | Anonymous | Extension file | Interpreter file | Other files |
| --- | ---: | ---: | ---: | ---: | ---: |
| Plain, after NumPy through backend selection | 8.232 | 2.098 | 6.021 | 0.113 | 0.000 |
| Split, after NumPy through backend selection | 8.223 | 2.098 | 6.012 | 0.113 | 0.000 |
| Direct, after NumPy through backend selection | 8.568 | 2.340 | 6.115 | 0.113 | 0.000 |
| Split, module creation | 0.492 | 0.031 | 0.461 | 0.000 | 0.000 |
| Split, module execution | 6.002 | 0.398 | 5.562 | 0.043 | 0.000 |
| Split, both callbacks | 6.479 | 0.430 | 6.006 | 0.043 | 0.000 |
| Direct, both callbacks | 7.203 | 1.070 | 6.086 | 0.047 | 0.000 |

The [import endpoints](imports.csv) stop before version discovery, circuit setup and sampling. The loader intervals sit inside the full import interval. These measurements describe resident pages at checkpoints. They cannot determine peak memory or speed.

## Where the SDIM shared library was resident

After each callback the parent read the present and file-backed flags for pages in the SDIM library mappings. We intersected their file ranges with the ELF sections. The table gives cumulative medians in MiB, plus counts of contiguous resident file ranges and occupied 1 MiB bins. The [section data](sections.csv) use zero-based file offsets. For example, `mib_4_kib` counts KiB resident from byte 4 MiB up to 5 MiB. A page crossing two sections contributes only its overlapping bytes to each.

| Mode and endpoint | File | Code (.text) | Constants (.rodata) | Remaining | Ranges | Bins |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Split, creation | 0.461 | 0.228 | 0.100 | 0.136 | 6 | 4 |
| Split, execution | 6.006 | 5.553 | 0.307 | 0.138 | 49 | 20 |
| Direct, creation | 0.467 | 0.232 | 0.098 | 0.138 | 6 | 4 |
| Direct, execution | 6.086 | 5.647 | 0.307 | 0.140 | 48.5 | 20 |

Code pages account for most of the SDIM library footprint. Linux can map neighboring pages when handling a fault. Residency alone cannot identify executed functions or predict the saving from moving initialization code together.

## Source imports and objects

Two additional SDIM workers recorded [nested imports](source.csv). One measured anonymous page changes. The other used `tracemalloc` for net Python-traced bytes. These are single observations from separate processes. Each row includes nested imports, so adding rows would double count child modules. The parent index is −1 for a top-level callback.

| SDIM module or callback | Anonymous KiB | Python-traced bytes |
| --- | ---: | ---: |
| `_backend` | 1,636 | 1,426,281 |
| `_tls` | 36 | 1,291 |
| `_extension` | 20 | 13,682 |
| `_signals` | 4 | 6,390 |
| `_lazy_jit` | 20 | 23,653 |
| `_locks` | 4 | 3,516 |
| `circuit` | 1,312 | 1,177,887 |
| `gatedata` | 544 | 631,516 |
| `pauli_channel` | 464 | 92,390 |
| `_records` | 12 | 21,218 |
| `_ancilla` | 20 | 37,439 |
| `_native.create_module` | 32 | 317 |
| `_native.exec_module` | 412 | 383,330 |

After native selection, [all 38 workers](bindings.csv) counted 57 types, 391 module callables, 2 other module objects, 314 callable type members and 61 other type members. The census counted each object once and found 31 aliases. Its shallow `sys.getsizeof` sum was 177,504 bytes. The census skips double-underscore module names and the standard class dictionary, weak reference, documentation and module attributes. It omits referenced storage and underlying C++ allocations. Its bytes may already contribute to the resident and traced totals.

## Method and replay

Both experiments used Linux x86-64 with 4 KiB pages, CPython 3.12.15, NumPy 2.5.5 and a single thread per worker. The SDIM revision was `3def83e362389202f3b4f41a23c0149e8bb8426f`. The grid revision was `3183f292114a6513f854a1379b9302ac9192cd43`. The compiled Python file inventory was checked before and after the fresh imports. Results depend on the build, architecture, runtime, import order and kernel paging behavior.

At each checkpoint the child paused while its parent summed Linux `smaps` resident sizes. Each file contributes resident size less anonymous pages. The anonymous column includes private copies of file-backed pages. One KiB is 1,024 bytes and one MiB is 1,048,576 bytes.

Run `python3.11 -IB verify.py` in this directory. The standard-library verifier checks the five CSVs, rebuilds this report and checks the file digests. Replay requires no simulator or machine-specific files.
