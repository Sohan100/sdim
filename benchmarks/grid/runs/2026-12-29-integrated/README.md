# SDIM benchmark grid, 29 December 2026

Full rerun on the integrated tree. The measured local commit and the public review snapshot `d90d7e2d28d5c9696ecdf3d93a78ba25b0b1cb7b` have identical Git trees. Both tool orders used the same Linux x86-64 node. These numbers apply to this checkout and hardware. Only the full set contributes to the main totals.

| Run detail | Value |
|---|---|
| SDIM | `3def83e362389202f3b4f41a23c0149e8bb8426f` |
| SDIM tree | `f95619ee1125b01d49c772c0e88c15ad84f1354a` |
| Grid | `3183f292114a6513f854a1379b9302ac9192cd43` |
| Processor | AMD EPYC 7763, two sockets, 64 physical cores per socket, 128 physical cores, 256 logical CPUs |
| Instruction sets | SSE2, SSE4.2, AVX, AVX2 and BMI2. SDIM used native AVX2. The Stim wheel reported SSE2. |
| Packages | Python 3.12.15, NumPy 2.5.5, Stim 1.16.0, PyMatching 2.4.0, xtim 4.4.0 from PyPI, QuickQudits 1.0.1 |
| Execution | Exclusive node with 16 independent circuit lanes. One physical core per active lane and one lane per last-level cache. One thread per tool. |
| Controls | Seed 12345, both run orders, five requested repetitions, 2 GB estimated output threshold, 60 s limit per repetition, 300 s per cell |
| Cache | System file cache retained. Numba disk caches persisted. |

## Changes from the earlier run

[Comparison with the December baseline](changes.md) groups changes by tool and by the fastest rival for each input. [All changes](changes.csv) includes the earlier and current medians in both orders. [Fastest rivals](fastest.csv) shows which tool and output format set each comparison. To verify the numbers from the paired datasets, run `python -IB replay.py` with the [earlier files](../2026-12-29/) beside this directory.

## Results

The [step tables](by-step.md) show each opponent separately, both for the full grid and the comparisons with five values on each side in both orders. The same counts are available [as CSV](by-step.csv).

Each comparison pairs SDIM with one tool on one circuit, step, batch and output. The win margin is 3% in both run orders. A loss requires SDIM to be at least 3% slower or larger in both orders. Smaller or inconsistent differences count as level. Missing and one-order results are separate. A tool without a time cannot be beaten by default.

Ratios are SDIM divided by the other tool. A ratio of 0.50 means SDIM used half the time or memory. For each comparison the two ratios are combined by geometric mean. The summary gives the median across won or lost comparisons separately. The loss list also shows the arithmetic mean of the two ratios, following the archived script. The two original ratios determine the verdict.

| Measurement | Compared with | Won | Level | Lost | Missing time | One order | Median win ratio | Median loss ratio |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Warm | All | 855 | 8 | 20 | 9 | 0 | 0.134 | 1.431 |
| Warm | Stim | 429 | 5 | 17 | 3 | 0 | 0.103 | 1.506 |
| Warm | xtim | 316 | 2 | 2 | 6 | 0 | 0.231 | 1.445 |
| Warm | PyMatching | 62 | 1 | 1 | 0 | 0 | 0.291 | 1.226 |
| Warm | QuickQudits | 48 | 0 | 0 | 0 | 0 | 0.001 | - |
| First | All | 683 | 15 | 185 | 9 | 0 | 0.239 | 1.878 |
| First | Stim | 339 | 3 | 109 | 3 | 0 | 0.183 | 1.781 |
| First | xtim | 238 | 12 | 70 | 6 | 0 | 0.343 | 2.693 |
| First | PyMatching | 58 | 0 | 6 | 0 | 0 | 0.313 | 1.273 |
| First | QuickQudits | 48 | 0 | 0 | 0 | 0 | 0.002 | - |
| Peak MiB | All | 251 | 27 | 495 | 0 | 0 | 0.595 | 1.857 |
| Peak MiB | Stim | 91 | 8 | 352 | 0 | 0 | 0.623 | 2.032 |
| Peak MiB | xtim | 73 | 12 | 135 | 0 | 0 | 0.598 | 1.503 |
| Peak MiB | PyMatching | 39 | 7 | 8 | 0 | 0 | 0.920 | 1.306 |
| Peak MiB | QuickQudits | 48 | 0 | 0 | 0 | 0 | 0.319 | - |

The three quick warm circuits finished with 110 wins, 2 level and 11 losses. [The quick records](quick.jsonl) stay outside the full-set totals. [Comparisons](comparisons.csv) includes both timings, units, both ratios, the chosen rival outputs and qualifications. [The complete table](wins-sdim.md) and [loss list](lost.md) use the archived grid rules.

## Five measurements in each order

| Measurement | Compared with | Won | Level | Lost | Missing time | One order | Median win ratio | Median loss ratio |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Warm | All | 704 | 5 | 16 | 0 | 0 | 0.148 | 1.514 |
| Warm | Stim | 366 | 2 | 13 | 0 | 0 | 0.100 | 1.519 |
| Warm | xtim | 250 | 2 | 2 | 0 | 0 | 0.292 | 1.445 |
| Warm | PyMatching | 52 | 1 | 1 | 0 | 0 | 0.248 | 1.226 |
| Warm | QuickQudits | 36 | 0 | 0 | 0 | 0 | 0.001 | - |
| First | All | 683 | 15 | 185 | 0 | 0 | 0.239 | 1.878 |
| First | Stim | 339 | 3 | 109 | 0 | 0 | 0.183 | 1.781 |
| First | xtim | 238 | 12 | 70 | 0 | 0 | 0.343 | 2.693 |
| First | PyMatching | 58 | 0 | 6 | 0 | 0 | 0.313 | 1.273 |
| First | QuickQudits | 48 | 0 | 0 | 0 | 0 | 0.002 | - |
| Peak MiB | All | 251 | 27 | 495 | 0 | 0 | 0.595 | 1.857 |
| Peak MiB | Stim | 91 | 8 | 352 | 0 | 0 | 0.623 | 2.032 |
| Peak MiB | xtim | 73 | 12 | 135 | 0 | 0 | 0.598 | 1.503 |
| Peak MiB | PyMatching | 39 | 7 | 8 | 0 | 0 | 0.920 | 1.306 |
| Peak MiB | QuickQudits | 48 | 0 | 0 | 0 | 0 | 0.319 | - |

## When the fastest available rival also uses the same format

| Measurement | Compared with | Won | Level | Lost | Missing time | One order | Median win ratio | Median loss ratio |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Warm | All | 469 | 4 | 13 | 0 | 0 | 0.133 | 1.519 |
| Warm | Stim | 224 | 2 | 12 | 0 | 0 | 0.062 | 1.716 |
| Warm | xtim | 175 | 1 | 0 | 0 | 0 | 0.250 | - |
| Warm | PyMatching | 52 | 1 | 1 | 0 | 0 | 0.248 | 1.226 |
| Warm | QuickQudits | 18 | 0 | 0 | 0 | 0 | 0.001 | - |
| First | All | 474 | 8 | 88 | 0 | 0 | 0.231 | 2.793 |
| First | Stim | 218 | 2 | 42 | 0 | 0 | 0.098 | 3.208 |
| First | xtim | 174 | 6 | 40 | 0 | 0 | 0.307 | 3.819 |
| First | PyMatching | 58 | 0 | 6 | 0 | 0 | 0.313 | 1.273 |
| First | QuickQudits | 24 | 0 | 0 | 0 | 0 | 0.003 | - |
| Peak MiB | All | 217 | 25 | 372 | 0 | 0 | 0.623 | 1.833 |
| Peak MiB | Stim | 81 | 6 | 229 | 0 | 0 | 0.586 | 1.992 |
| Peak MiB | xtim | 73 | 12 | 135 | 0 | 0 | 0.598 | 1.503 |
| Peak MiB | PyMatching | 39 | 7 | 8 | 0 | 0 | 0.920 | 1.306 |
| Peak MiB | QuickQudits | 24 | 0 | 0 | 0 | 0 | 0.290 | - |

## With the output format fixed before timing comparisons

This second view always pairs default with default and packed with packed. It includes the rival’s default time even when packed output was faster. Each pair has five values for both tools in both orders. The same RESET exclusions apply. These [comparisons](fixed-comparisons.csv) and [totals](fixed-layout.csv) overlap with the rows above. A matching format label does not guarantee an identical data type. For steps without an output choice the original comparison is unchanged.

| Measurement | Compared with | Won | Level | Lost | Missing time | One order | Median win ratio | Median loss ratio |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Warm | All | 502 | 4 | 13 | 0 | 0 | 0.126 | 1.519 |
| Warm | Stim | 257 | 2 | 12 | 0 | 0 | 0.061 | 1.716 |
| Warm | xtim | 175 | 1 | 0 | 0 | 0 | 0.250 | - |
| Warm | PyMatching | 52 | 1 | 1 | 0 | 0 | 0.248 | 1.226 |
| Warm | QuickQudits | 18 | 0 | 0 | 0 | 0 | 0.001 | - |
| First | All | 521 | 8 | 95 | 0 | 0 | 0.230 | 2.567 |
| First | Stim | 265 | 2 | 49 | 0 | 0 | 0.121 | 1.996 |
| First | xtim | 174 | 6 | 40 | 0 | 0 | 0.307 | 3.819 |
| First | PyMatching | 58 | 0 | 6 | 0 | 0 | 0.313 | 1.273 |
| First | QuickQudits | 24 | 0 | 0 | 0 | 0 | 0.003 | - |
| Peak MiB | All | 217 | 25 | 372 | 0 | 0 | 0.623 | 1.833 |
| Peak MiB | Stim | 81 | 6 | 229 | 0 | 0 | 0.586 | 1.992 |
| Peak MiB | xtim | 73 | 12 | 135 | 0 | 0 | 0.598 | 1.503 |
| Peak MiB | PyMatching | 39 | 7 | 8 | 0 | 0 | 0.920 | 1.306 |
| Peak MiB | QuickQudits | 24 | 0 | 0 | 0 | 0 | 0.290 | - |

## Sampling details

- The operating system page cache, per-lane JIT caches and saved input rows can survive across processes. This run did not precompile the packages. The [stage breakdown](stage-pairs.csv) uses separate workers after the warm measurements and helps locate costs. It does not replace any first-call result.
- First calls run in fresh Python workers. Version checks, input construction and runner initialization precede case creation. Lazy imports can happen later. A `script` includes startup. `frame_first` and `dem_first` include setup and the first draw together. Batched sampling and decoding use seconds per shot. Other steps use seconds per call.
- The size screen estimates one byte per default value. Additional RESET columns, wider element types and packed padding can make actual allocations larger. In each mode nine timing comparisons lack a default SDIM result because of this screen. Packed SDIM output completed for the underlying cases.
- The QuickQudits adapter checks version metadata first and imports QuickQudits inside the timed first build. Its sampling cases can load the library after the memory reset, before timing. Interpret the first build result as including that startup cost.
- The standard warm run discards a primer and requests five samples. For individual one-shot calls the harness uses the mean of up to 20,000 calls and also reports the median call. Some long measurements stop early. [Five-value totals](five-values.csv) include only rows with five values for each tool in each order.
- Peak memory compares the same output formats only, using resident process peaks in MiB from first-mode workers. Scripts have no peak measurement. [Memory stages](stages.jsonl) separate Python and NumPy, package imports, first use and the requested step for the cells selected by the harness. In a separate probe the archived loss classifier labels 494 of the 522 level or lost memory comparisons as W13. In these cases SDIM’s increase after priming was at most the other tool’s increase plus 3% of the other tool’s peak. SDIM’s increase was smaller in 336, equal in 155 and slightly larger in 3. In 28 cases the excess was larger (W12). The classifier uses one new worker per tool and case. These labels help locate costs but cannot prove the cause. The [stage pairs](stage-pairs.csv) include the four signed readings and the post-reset peak in MiB. Each row retains the original five-run verdict. In the loss list [these 41 comparisons](ungrouped.csv) have no named group in the archived classifier. They include 0 memory comparisons and remain in the totals.
- An SDIM default-output time is compared with the fastest available rival format in each order. Packed-output rows compare packed results. In raw measurement and one-shot work, SDIM can also emit RESET columns. [Measured-only results](wins-sdim_measured.md) address those columns. [Same-layout totals](same-layout.csv) further restrict the five-value set by excluding possible RESET differences and default-to-packed comparisons.
- xtim consumes text and parses it inside the setup interval for frame and DEM sampling. The `decode` input uses the same shot identifiers for both sides, with bytes for SDIM and packed bits for PyMatching.
- [Method phase](wins-sdim_method_phase.md) and [reference phase](wins-sdim_reference_phase.md) use the other SDIM options. Their rows stay out of the main score.

## Memory before the measured step

The grid resets the kernel high-water counter after version checks, circuit construction, runner initialization and garbage collection. It then creates and measures the case. Deferred imports can fall on either side of the timer. The peak includes memory still held at reset. An earlier transient peak can disappear. The table uses only scored pairs and counts each tool, circuit, step, batch, output and order once. This removes repeated SDIM readings when several opponents supplied a result.

| Tool | Unique orders | Held at reset (MiB) | Peak (MiB) | Added (MiB) | Held / peak |
|---|---:|---:|---:|---:|---:|
| SDIM | 1066 | 48.00 | 71.67 | 25.33 | 65.4% |
| Stim | 902 | 30.00 | 38.61 | 6.00 | 83.3% |
| xtim | 440 | 32.00 | 58.00 | 26.00 | 55.2% |
| PyMatching | 108 | 80.00 | 91.00 | 11.63 | 87.3% |
| QuickQudits | 96 | 30.00 | 181.53 | 151.30 | 16.6% |

For each of five workers, held memory is its peak minus its recorded increase. Held / peak is computed in the same worker. Each column gives the median of the per-order medians. Column medians need not add up. Zero measured increase can reflect counter resolution. See [all scored pairs by order](memory-by-order.csv) and [medians by step](memory-by-step.csv).

## Memory at import

All sizes are in MiB. Each row summarizes 12 fresh Python processes making the named import directly. The grid peak comes from the regular first-mode workers. The [measurements](import-memory.jsonl) and [medians](import-memory.csv) also include 12 processes per row that import NumPy before the package.

| Import | RSS after import | Added RSS | VmHWM through import | Typical grid peak | Import peak / grid peak |
|---|---:|---:|---:|---:|---:|
| SDIM | 8.88 | 0.25 | 6.00 | 71.63 | 8.4% |
| Stim | 14.95 | 6.78 | 12.00 | 38.61 | 31.1% |
| xtim | 34.99 | 26.87 | 32.00 | 58.00 | 55.2% |
| PyMatching | 79.22 | 71.10 | 76.00 | 91.00 | 83.5% |
| QuickQudits | 128.56 | 120.39 | 126.00 | 181.53 | 69.4% |
| Stim + PyMatching | 84.05 | 75.92 | 82.00 | 91.00 | 90.1% |

Added RSS is the median change from the same process before import. RSS uses the Linux process memory map rollup. Peak uses the kernel's high-water counter throughout, so the displayed RSS and peak come from different counters. On this host VmHWM often moves in 2 MiB increments and trailed the map rollup in all 144 observations after import. Direct SDIM imports loaded neither NumPy nor the native extension.

The typical grid peak uses the post-reset VmHWM and takes the median across both order medians of the scored memory comparisons for that tool. The SDIM column pools all comparison partners. The percentage divides two independent medians. It is a scale comparison, and cannot assign that fraction of a workload's memory to a library. Stim plus PyMatching uses PyMatching's grid peak. The [stage medians](stage-medians.csv) summarize only the first-mode cases picked by the archived stage worker. It records resident memory after NumPy and after package import. For PyMatching it imports Stim too. It then primes a small workload, resets the high-water counter and measures the requested call. The later peak can differ from the lifetime peak. The separate 144 import workers cover all five packages, including QuickQudits, which has no selected stage cells.

Run the [import probe](import-peak.py) in an isolated Linux session with the same SDIM checkout, wheels and interpreters. Set `GRID_PYTHON_SDIM`, `GRID_PYTHON_STIM`, `GRID_PYTHON_XTIM`, `GRID_PYTHON_PYMATCHING` and `GRID_PYTHON_QUICKQUDITS` to the corresponding Python executables. Use one CPU and one thread per library. Pass the absolute SDIM checkout path and a new JSON Lines filename as arguments. The import experiment used the same CPU model and binaries as the grid, on a separate allocation. Each tool occupied each of the six positions twice. The six sequences and their reversals run in 12 rounds.

## Coverage

Every scheduled tool record has either a measurement or [a reason](unavailable.csv). Tool records count both orders separately. The number of comparisons differs because a comparison needs reference and rival records. quickqudits had 16 records marked memory. stim had 4 records marked crashed. Process exit codes and size limits are kept in the raw records.

| Outcome | Tool records in both orders |
|---|---:|
| crashed | 4 |
| memory | 16 |
| not supported | 17824 |
| ok | 7584 |
| over the limit | 52 |
| too large | 520 |

## Reproduction

Build the public review snapshot `d90d7e2d28d5c9696ecdf3d93a78ba25b0b1cb7b` in one checkout. Use the grid commit in a separate checkout and its package environments. Run the quick set followed by the full set in first and warm modes and then the stage probes. The original argument vectors are in the JSON Lines headers. Local paths have been replaced with `SDIM_CHECKOUT` and filenames. Each header also states the revisions and CPU topology.

The comparison commands below assume `G` points to the archived `benchmarks/grid` directory and the working directory contains these results. The raw harness calls logical CPUs cores. The prose and win tables clarify the physical count. The loss-list command filters out explicit ISA switches. To retain the actual settings, these results use its `report` and `read_stages` functions directly on the unmodified `wins.table` rows.

```sh
python "$G/wins.py" warm.jsonl first.jsonl --every-row
python "$G/stages.py" --table stages.jsonl
PYTHONPATH="$G" python - <<'PY'
import lost, results, wins
rows = {}
for filename in ("warm.jsonl", "first.jsonl"):
    data = results.load(filename)
    when = max(h["time"] for h in data["header"])
    revision = data["versions"]["sdim"]["commit"][:8]
    for row in wins.table(data):
        if row["tool"] in lost.RIVALS:
            key = tuple(row[k] for k in ("circuit","step","batch","output","mode","threads","tool"))
            rows[key] = (row, when, revision, filename)
print(lost.report(rows, lost.read_stages(["stages.jsonl"]))[0], end="")
PY
```
