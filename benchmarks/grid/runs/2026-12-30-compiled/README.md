# First calls and peak memory with precompiled Python bytecode

SDIM won **716 of 883 completed first-call comparisons** and **285 of 773 peak-memory comparisons**. Nine additional first-call comparisons lacked a timed SDIM result. Against the fastest available rival for each input, SDIM won 394 of 543 completed first-call comparisons and 141 of 533 memory comparisons.

[Changes from the ordinary checkout](changes.md) · [Results by step](by-step.md) · [Times and ratios](comparisons.csv) · [Fastest rivals](fastest.csv) · [Import controls](imports/README.md)

## What changed

We used the same SDIM source, native binary, wheels, versions, inputs and schedule as the [ordinary checkout](../2026-12-29-integrated/README.md). Before this run we compiled Python modules for **all tools** in their individual environments and the shared harness. Compilation time and cache storage fall outside the measurement. This is an environment comparison. Both sets of rival timings were measured independently.

- First-call wins increased from 683 to 716. Of the direct reversals, 35 losses became wins and seven wins became losses. All seven reversals against SDIM were frame sampling against Stim.
- Peak-memory wins increased from 251 to 285. Twenty losses became wins. No memory win became a loss.
- The median SDIM peak fell from 71.67 to 52.00 MiB. Of 1,066 distinct orders in the scored comparisons, 1,060 had lower peaks. All six increases occurred in decoding. The median of the paired differences was −20.00 MiB.
- First DEM setup plus sampling took less time on all 60 comparable SDIM orders, with a median paired time ratio of 0.349. DEM construction alone took more time in 19 of 20 comparable orders, with a median ratio of 1.252. These steps have different starting points. The separate construction step builds the model from a circuit. A sampling setup starts from a prepared model.

The [paired observations](environment.csv) and [summary by step](environment-by-step.csv) count each SDIM case and order once when it has a rival. Ratios here divide precompiled by ordinary times or peaks. Each side is a median of five measurements. The separate medians and the median of their differences need not agree. There are no combined absolute times across different units.

## Results against each tool

One comparison covers both execution orders. A win requires at least 3% less time or memory in both orders, and a loss requires at least 3% more in both. Level includes smaller and mixed differences. Missing results stay separate. A case can have several rivals. A ratio below 1 favors SDIM. The two ratio columns give the median of the geometric means of the two SDIM-to-rival ratios within wins or losses.

| Measurement | Compared with | Won | Level | Lost | Missing time | One order | Median win ratio | Median loss ratio |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| First | All | 716 | 16 | 151 | 9 | 0 | 0.233 | 1.674 |
| First | Stim | 350 | 7 | 94 | 3 | 0 | 0.148 | 1.753 |
| First | xtim | 260 | 9 | 51 | 6 | 0 | 0.373 | 1.515 |
| First | PyMatching | 58 | 0 | 6 | 0 | 0 | 0.320 | 1.307 |
| First | QuickQudits | 48 | 0 | 0 | 0 | 0 | 0.003 | - |
| Peak MiB | All | 285 | 28 | 460 | 0 | 0 | 0.588 | 1.439 |
| Peak MiB | Stim | 97 | 13 | 341 | 0 | 0 | 0.558 | 1.571 |
| Peak MiB | xtim | 100 | 7 | 113 | 0 | 0 | 0.668 | 1.235 |
| Peak MiB | PyMatching | 40 | 8 | 6 | 0 | 0 | 0.784 | 1.117 |
| Peak MiB | QuickQudits | 48 | 0 | 0 | 0 | 0 | 0.251 | - |

The first-call grid compares default SDIM output with the fastest available rival format in each order. Packed output competes against packed output. Memory comparisons require the same format. SDIM can include extra RESET columns for measurements and tableau shots. See the [separate measurement-only comparisons](changes.md#measurement-columns-only), [per-case timings](wins-sdim_measured.md) and [all default comparisons](wins-sdim.md). With RESET columns removed and output formats matched, SDIM won 3 and lost 11 first-call comparisons against the fastest available tool for each of the two tableau steps. Both use one draw. The second step constructs the program before the timer starts.

## Matching formats

The [fixed-layout comparison](fixed-comparisons.csv) pairs default with default and packed with packed, with five measurements for both tools in each order. It excludes Stim and QuickQudits cases with possible RESET differences. Matching layout names can still allow different element types. These results overlap the preceding table.

| Measurement | Compared with | Won | Level | Lost | Missing time | One order | Median win ratio | Median loss ratio |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| First | All | 553 | 6 | 65 | 0 | 0 | 0.201 | 1.463 |
| First | Stim | 279 | 2 | 35 | 0 | 0 | 0.118 | 1.487 |
| First | xtim | 192 | 4 | 24 | 0 | 0 | 0.330 | 1.563 |
| First | PyMatching | 58 | 0 | 6 | 0 | 0 | 0.320 | 1.307 |
| First | QuickQudits | 24 | 0 | 0 | 0 | 0 | 0.002 | - |
| Peak MiB | All | 250 | 27 | 337 | 0 | 0 | 0.668 | 1.375 |
| Peak MiB | Stim | 86 | 12 | 218 | 0 | 0 | 0.504 | 1.552 |
| Peak MiB | xtim | 100 | 7 | 113 | 0 | 0 | 0.668 | 1.235 |
| Peak MiB | PyMatching | 40 | 8 | 6 | 0 | 0 | 0.784 | 1.117 |
| Peak MiB | QuickQudits | 24 | 0 | 0 | 0 | 0 | 0.231 | - |

## Memory before the measured step

The grid resets the kernel high-water counter after version checks, circuit construction, runner initialization and garbage collection. It then creates and measures the case. Deferred imports can fall on either side of the timer. The peak includes memory still held at reset. An earlier transient peak can disappear. The table uses only scored pairs and counts each tool, circuit, step, batch, output and order once. This removes repeated SDIM readings when several opponents supplied a result.

| Tool | Unique orders | Held at reset (MiB) | Peak (MiB) | Added (MiB) | Held / peak |
|---|---:|---:|---:|---:|---:|
| SDIM | 1066 | 38.00 | 52.00 | 14.00 | 74.4% |
| Stim | 902 | 28.00 | 36.00 | 8.00 | 79.6% |
| xtim | 440 | 28.00 | 56.00 | 28.00 | 50.0% |
| PyMatching | 108 | 70.00 | 88.79 | 17.79 | 79.9% |
| QuickQudits | 96 | 26.00 | 175.33 | 149.24 | 14.5% |

For each of five workers, held memory is its peak minus its recorded increase. Held / peak is computed in the same worker. Each column gives the median of the per-order medians. Column medians need not add up. Zero measured increase can reflect counter resolution. See [all scored pairs by order](memory-by-order.csv) and [medians by step](memory-by-step.csv).

In the [stage experiment](memory.md), 966 separate workers covered 392 cases with a memory loss or tie. SDIM’s increase after priming exceeded the rival’s increase by more than 3% of the rival’s peak in 80 of 488 paired comparisons. In the other 408 the increase was smaller in 196, equal in 201 and slightly larger in 11. Each [stage pair](stage-pairs.csv) uses one worker per tool and keeps the original five-run verdict. This breakdown indicates where memory was used. It cannot establish a cause.

The [import study](imports/README.md) covers 432 process observations across three configurations. The precompiled environments had 15,811 verified bytecode headers. Thirteen selected verbose controls and two child traces recorded 3,946 relevant bytecode matches and no misses. This audit samples the loading behavior. We did not trace each timed child.

## Coverage and limitations

| Outcome | Tool records in both orders |
|---|---:|
| crashed | 2 |
| memory | 8 |
| not supported | 8912 |
| ok | 3792 |
| over the limit | 26 |
| too large | 260 |

All 13,000 scheduled tool records have matching statuses in both environments. The tool records count both orders. The grid requires a timed rival to make a comparison. [Unavailable records](unavailable.csv) include eight QuickQudits memory failures and two Stim crashes on a packed DEM sample. Six SDIM decode orders exceeded the time limit. The size screen assumes one byte per default value. Additional RESET columns, wider types and packed padding can increase actual allocations. Nine default-output timings were unavailable because of the size screen, with packed results available for the corresponding inputs.

- Each first call has a fresh process. Version checks, circuit construction and runner initialization can precede timing. A script includes startup. Deferred imports can occur during a timed step. QuickQudits loads during the first build, and xtim parses text during frame and DEM sampling setup. The system page cache, input rows and lane-local JIT caches can persist between processes.
- Sampling and decoding times use seconds per shot. Other steps use seconds per call. Scripts have no memory peaks. Decode comparisons use matching shot identifiers. The timing data alone do not verify numerical correctness.
- The three-input [warm check](quick.jsonl) produced 110 wins, one level result and 12 losses. We did not repeat the full warm grid for this environment. The [full earlier warm results](../2026-12-29-integrated/by-step.md) remain available.
- The archived [loss list](lost.md) leaves [17 results](ungrouped.csv) outside its named groups. All remain in the totals. The alternate [method phase](wins-sdim_method_phase.md) and [reference phase](wins-sdim_reference_phase.md) results stay separate.

## Reproduction

The full first-call grid began on 29 December 2026 UTC. This report was prepared on 30 December. The measured commit `3def83e362389202f3b4f41a23c0149e8bb8426f` and public snapshot `d90d7e2d28d5c9696ecdf3d93a78ba25b0b1cb7b` share tree `f95619ee1125b01d49c772c0e88c15ad84f1354a`. The separate benchmark revision was `3183f292114a6513f854a1379b9302ac9192cd43`.

We used Linux x86-64 on two AMD EPYC 7763 processors with 128 physical cores and 256 logical CPUs. The schedule used one pinned thread per process, 16 concurrent lanes, 18 circuits, two execution orders and five fresh workers per order for completed calls. SDIM used the native AVX2 backend. Package versions appear in [the grid record](first.jsonl). Stim and PyMatching shared an environment. Each of the four Python 3.12.15 environments ran `python -IB -m compileall --invalidation-mode timestamp -q -f` on its package directories. The SDIM environment included the source and the grid and comparison directories. The [inventories](imports/inputs/) record the locations relative to each private installation. Run the quick check, the full first grid and the stage probes using the recorded arguments with `SDIM_CHECKOUT` replaced by the checkout path.

To replay the comparisons without running simulators, keep the neighboring `2026-12-29-integrated` directory and run these commands here with Python 3.11 or later.

```sh
sha256sum -c SHA256SUMS
python -IB replay.py
(cd imports && python -IB replay.py)
```

The replay checks both measurement files, the grid and fixed comparisons, totals, fastest-rival selection and changes between environments. For the archived scorer, set `G` to the benchmark revision’s `benchmarks/grid` directory and run `python "$G/wins.py" first.jsonl --every-row` and `python "$G/stages.py" --table stages.jsonl`.
