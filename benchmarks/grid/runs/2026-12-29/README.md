# SDIM benchmark grid, 29 December 2026

Complete run on the base used for the December changes. Both tool orders used the same Linux x86-64 node. These numbers apply to this checkout and hardware. Only the full set contributes to the main totals.

| Run detail | Value |
|---|---|
| SDIM | `7cc2786520121e1f93e1bfab7aa5b87921217a70` |
| SDIM tree | `726742deddbbad128b28b86e1aabb0eef59f5c9c` |
| Grid | `3183f292114a6513f854a1379b9302ac9192cd43` |
| Processor | AMD EPYC 7763, two sockets, 64 physical cores per socket, 128 physical cores, 256 logical CPUs |
| Instruction sets | SSE2, SSE4.2, AVX, AVX2 and BMI2. SDIM used native AVX2. The Stim wheel reported SSE2. |
| Packages | Python 3.12.15, NumPy 2.5.5, Stim 1.16.0, PyMatching 2.4.0, xtim 4.4.0 from PyPI, QuickQudits 1.0.1 |
| Execution | Exclusive node with 16 independent circuit lanes. One physical core per active lane and one lane per last-level cache. One thread per tool. |
| Controls | Seed 12345, both run orders, five requested repetitions, 2 GB estimated output threshold, 60 s limit per repetition, 300 s per cell |
| Cache | System file cache retained. Numba disk caches persisted. |

## Results

The [one-shot guide](one-shot.md) separates sampler setup, a draw from an existing sampler and peak memory. It includes the code to reproduce the breakdown.

The [step tables](by-step.md) show each opponent separately, both for the full grid and the comparisons with five values on each side in both orders. The same counts are available [as CSV](by-step.csv).

Each comparison pairs SDIM with one tool on one circuit, step, batch and output. The win margin is 3% in both run orders. A loss requires SDIM to be at least 3% slower or larger in both orders. Smaller or inconsistent differences count as level. Missing and one-order results are separate. A tool without a time cannot be beaten by default.

Ratios are SDIM divided by the other tool. A ratio of 0.50 means SDIM used half the time or memory. For each comparison the two ratios are combined by geometric mean. The summary gives the median across won or lost comparisons separately. The loss list also shows the arithmetic mean of the two ratios, following the archived script. The two original ratios determine the verdict.

| Measurement | Compared with | Won | Level | Lost | No SDIM time | One order | Median win ratio | Median loss ratio |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Warm | All | 842 | 10 | 31 | 9 | 0 | 0.140 | 1.261 |
| Warm | Stim | 420 | 6 | 25 | 3 | 0 | 0.103 | 1.286 |
| Warm | xtim | 311 | 4 | 5 | 6 | 0 | 0.280 | 1.226 |
| Warm | PyMatching | 63 | 0 | 1 | 0 | 0 | 0.297 | 1.179 |
| Warm | QuickQudits | 48 | 0 | 0 | 0 | 0 | 0.001 | - |
| First | All | 551 | 25 | 307 | 9 | 0 | 0.192 | 3.156 |
| First | Stim | 261 | 5 | 185 | 3 | 0 | 0.096 | 3.034 |
| First | xtim | 184 | 20 | 116 | 6 | 0 | 0.403 | 3.966 |
| First | PyMatching | 58 | 0 | 6 | 0 | 0 | 0.309 | 1.310 |
| First | QuickQudits | 48 | 0 | 0 | 0 | 0 | 0.005 | - |
| Peak MiB | All | 245 | 26 | 502 | 0 | 0 | 0.556 | 1.778 |
| Peak MiB | Stim | 82 | 8 | 361 | 0 | 0 | 0.530 | 1.938 |
| Peak MiB | xtim | 80 | 8 | 132 | 0 | 0 | 0.673 | 1.484 |
| Peak MiB | PyMatching | 35 | 10 | 9 | 0 | 0 | 0.897 | 1.293 |
| Peak MiB | QuickQudits | 48 | 0 | 0 | 0 | 0 | 0.312 | - |

The three quick warm circuits finished with 106 wins, 2 level and 15 losses. [The quick records](quick.jsonl) stay outside the full-set totals. [Comparisons](comparisons.csv) includes both timings, units, both ratios, the chosen rival outputs and qualifications. [The complete table](wins-sdim.md) and [loss list](lost.md) use the archived grid rules.

## Five measurements in each order

| Measurement | Compared with | Won | Level | Lost | No SDIM time | One order | Median win ratio | Median loss ratio |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Warm | All | 695 | 6 | 25 | 0 | 0 | 0.153 | 1.261 |
| Warm | Stim | 361 | 2 | 19 | 0 | 0 | 0.101 | 1.492 |
| Warm | xtim | 245 | 4 | 5 | 0 | 0 | 0.361 | 1.226 |
| Warm | PyMatching | 53 | 0 | 1 | 0 | 0 | 0.256 | 1.179 |
| Warm | QuickQudits | 36 | 0 | 0 | 0 | 0 | 0.001 | - |
| First | All | 551 | 25 | 307 | 0 | 0 | 0.192 | 3.156 |
| First | Stim | 261 | 5 | 185 | 0 | 0 | 0.096 | 3.034 |
| First | xtim | 184 | 20 | 116 | 0 | 0 | 0.403 | 3.966 |
| First | PyMatching | 58 | 0 | 6 | 0 | 0 | 0.309 | 1.310 |
| First | QuickQudits | 48 | 0 | 0 | 0 | 0 | 0.005 | - |
| Peak MiB | All | 245 | 26 | 502 | 0 | 0 | 0.556 | 1.778 |
| Peak MiB | Stim | 82 | 8 | 361 | 0 | 0 | 0.530 | 1.938 |
| Peak MiB | xtim | 80 | 8 | 132 | 0 | 0 | 0.673 | 1.484 |
| Peak MiB | PyMatching | 35 | 10 | 9 | 0 | 0 | 0.897 | 1.293 |
| Peak MiB | QuickQudits | 48 | 0 | 0 | 0 | 0 | 0.312 | - |

## When the fastest available rival also uses the same format

| Measurement | Compared with | Won | Level | Lost | No SDIM time | One order | Median win ratio | Median loss ratio |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Warm | All | 461 | 3 | 20 | 0 | 0 | 0.148 | 1.389 |
| Warm | Stim | 216 | 2 | 18 | 0 | 0 | 0.075 | 1.537 |
| Warm | xtim | 174 | 1 | 1 | 0 | 0 | 0.306 | 1.083 |
| Warm | PyMatching | 53 | 0 | 1 | 0 | 0 | 0.256 | 1.179 |
| Warm | QuickQudits | 18 | 0 | 0 | 0 | 0 | 0.001 | - |
| First | All | 394 | 12 | 167 | 0 | 0 | 0.202 | 6.594 |
| First | Stim | 164 | 2 | 99 | 0 | 0 | 0.071 | 7.112 |
| First | xtim | 148 | 10 | 62 | 0 | 0 | 0.393 | 5.853 |
| First | PyMatching | 58 | 0 | 6 | 0 | 0 | 0.309 | 1.310 |
| First | QuickQudits | 24 | 0 | 0 | 0 | 0 | 0.007 | - |
| Peak MiB | All | 210 | 25 | 379 | 0 | 0 | 0.665 | 1.722 |
| Peak MiB | Stim | 71 | 7 | 238 | 0 | 0 | 0.464 | 1.944 |
| Peak MiB | xtim | 80 | 8 | 132 | 0 | 0 | 0.673 | 1.484 |
| Peak MiB | PyMatching | 35 | 10 | 9 | 0 | 0 | 0.897 | 1.293 |
| Peak MiB | QuickQudits | 24 | 0 | 0 | 0 | 0 | 0.280 | - |

## With the output format fixed before timing comparisons

This second view always pairs default with default and packed with packed. It includes the rival’s default time even when packed output was faster. Each pair has five values for both tools in both orders. The same RESET exclusions apply. These [comparisons](fixed-comparisons.csv) and [totals](fixed-layout.csv) overlap with the rows above. A matching format label does not guarantee an identical data type. For steps without an output choice the original comparison is unchanged.

| Measurement | Compared with | Won | Level | Lost | No SDIM time | One order | Median win ratio | Median loss ratio |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Warm | All | 497 | 3 | 20 | 0 | 0 | 0.138 | 1.389 |
| Warm | Stim | 252 | 2 | 18 | 0 | 0 | 0.076 | 1.537 |
| Warm | xtim | 174 | 1 | 1 | 0 | 0 | 0.306 | 1.083 |
| Warm | PyMatching | 53 | 0 | 1 | 0 | 0 | 0.256 | 1.179 |
| Warm | QuickQudits | 18 | 0 | 0 | 0 | 0 | 0.001 | - |
| First | All | 423 | 12 | 189 | 0 | 0 | 0.180 | 6.514 |
| First | Stim | 193 | 2 | 121 | 0 | 0 | 0.070 | 6.874 |
| First | xtim | 148 | 10 | 62 | 0 | 0 | 0.393 | 5.853 |
| First | PyMatching | 58 | 0 | 6 | 0 | 0 | 0.309 | 1.310 |
| First | QuickQudits | 24 | 0 | 0 | 0 | 0 | 0.007 | - |
| Peak MiB | All | 210 | 25 | 379 | 0 | 0 | 0.665 | 1.722 |
| Peak MiB | Stim | 71 | 7 | 238 | 0 | 0 | 0.464 | 1.944 |
| Peak MiB | xtim | 80 | 8 | 132 | 0 | 0 | 0.673 | 1.484 |
| Peak MiB | PyMatching | 35 | 10 | 9 | 0 | 0 | 0.897 | 1.293 |
| Peak MiB | QuickQudits | 24 | 0 | 0 | 0 | 0 | 0.280 | - |

## Sampling details

- First calls run in fresh Python workers. Version checks, input construction and runner initialization precede case creation. Lazy imports can happen later. A `script` includes startup. `frame_first` and `dem_first` include setup and the first draw together. Batched sampling and decoding use seconds per shot. Other steps use seconds per call.
- The size screen estimates one byte per default value. Additional RESET columns, wider element types and packed padding can make actual allocations larger. In each mode nine timing comparisons lack a default SDIM result because of this screen. Packed SDIM output completed for the underlying cases.
- The QuickQudits adapter checks version metadata first and imports QuickQudits inside the timed first build. Its sampling cases can load the library after the memory reset, before timing. Interpret the first build result as including that startup cost.
- The standard warm run discards a primer and requests five samples. For individual one-shot calls the harness uses the mean of up to 20,000 calls and also reports the median call. Some long measurements stop early. [Five-value totals](five-values.csv) include only rows with five values for each tool in each order.
- Peak memory compares the same output formats only, using resident process peaks in MiB from first-mode workers. Scripts have no peak measurement. [Memory stages](stages.jsonl) separate Python and NumPy, package imports, first use and the requested step for the cells selected by the harness. In a separate probe the archived loss classifier labels 498 of the 528 level or lost memory comparisons as W13. In these cases SDIM’s increase after priming was at most the other tool’s increase plus 3% of the other tool’s peak. SDIM’s increase was smaller in 331, equal in 156 and slightly larger in 11. In 30 cases the excess was larger (W12). The classifier uses one new worker per tool and case. These labels help locate costs but cannot prove the cause. The [stage pairs](stage-pairs.csv) include the four signed readings and the post-reset peak in MiB. Each row retains the original five-run verdict. In the loss list [these 60 comparisons](ungrouped.csv) have no named group in the archived classifier. They include 0 memory comparisons and remain in the totals.
- An SDIM default-output time is compared with the fastest available rival format in each order. Packed-output rows compare packed results. In raw measurement and one-shot work, SDIM can also emit RESET columns. [Measured-only results](wins-sdim_measured.md) address those columns. [Same-layout totals](same-layout.csv) further restrict the five-value set by excluding possible RESET differences and default-to-packed comparisons.
- xtim consumes text and parses it inside the setup interval for frame and DEM sampling. The `decode` input uses the same shot identifiers for both sides, with bytes for SDIM and packed bits for PyMatching.
- [Method phase](wins-sdim_method_phase.md) and [reference phase](wins-sdim_reference_phase.md) use the other SDIM options. Their rows stay out of the main score.

## Memory before the measured step

The grid resets the kernel high-water counter after version checks, circuit construction, runner initialization and garbage collection. It then creates and measures the case. Deferred imports can fall on either side of the timer. The peak includes memory still held at reset. An earlier transient peak can disappear. The table uses only scored pairs and counts each tool, circuit, step, batch, output and order once. This removes repeated SDIM readings when several opponents supplied a result.

| Tool | Unique orders | Held at reset (MiB) | Peak (MiB) | Added (MiB) | Held / peak |
|---|---:|---:|---:|---:|---:|
| SDIM | 1066 | 46.00 | 70.00 | 24.00 | 65.7% |
| Stim | 902 | 30.00 | 38.61 | 6.00 | 83.3% |
| xtim | 440 | 32.00 | 58.00 | 26.00 | 55.2% |
| PyMatching | 108 | 80.00 | 91.09 | 11.17 | 87.8% |
| QuickQudits | 96 | 30.00 | 181.56 | 151.30 | 16.5% |

For each of five workers, held memory is its peak minus its recorded increase. Held / peak is computed in the same worker. Each column gives the median of the per-order medians. Column medians need not add up. Zero measured increase can reflect counter resolution. See [all scored pairs by order](memory-by-order.csv) and [medians by step](memory-by-step.csv).

## Memory at import

All sizes are in MiB. Each row summarizes 12 fresh Python processes making the named import directly. The grid peak comes from the regular first-mode workers. The [measurements](import-memory.jsonl) and [medians](import-memory.csv) also include 12 processes per row that import NumPy before the package.

| Import | RSS after import | Added RSS | VmHWM through import | Typical grid peak | Import peak / grid peak |
|---|---:|---:|---:|---:|---:|
| SDIM | 8.87 | 0.24 | 6.00 | 70.00 | 8.6% |
| Stim | 14.89 | 6.66 | 12.00 | 38.61 | 31.1% |
| xtim | 35.04 | 26.89 | 32.00 | 58.00 | 55.2% |
| PyMatching | 79.26 | 71.07 | 76.00 | 91.09 | 83.4% |
| QuickQudits | 128.47 | 120.32 | 126.00 | 181.56 | 69.4% |
| Stim + PyMatching | 84.05 | 75.89 | 82.00 | 91.09 | 90.0% |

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

Build the SDIM commit above in one checkout. Use the grid commit in a separate checkout and its package environments. Run the quick set followed by the full set in first and warm modes and then the stage probes. The original argument vectors are in the JSON Lines headers. Local paths have been replaced with `SDIM_CHECKOUT` and filenames. Each header also states the revisions and CPU topology.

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
