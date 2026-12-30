# First calls and peak memory with version checks in separate processes

With a 3% margin against the fastest available rival, SDIM won **381 first-call cases in both benchmark setups**. It lost 72 in both. The revised benchmark alone gave 450 wins, including many cases where a rival first loaded dependencies during the timed call. The two benchmarks use the same SDIM source and binary.

[Results by step](by-step.md) · [Individual timings](comparisons.csv) · [Changes by rival](changes.md) · [Consistent results](both-runs.csv) · [Setup measurements](../2026-12-30-setup/README.md)

## What held up in both runs

For every input, select the fastest available rival in each order in each run. The rival can change across orders and tied tools can share the minimum. A win requires at least 3% less time or peak memory in **all four readings**. A loss requires at least 3% more in all four. Mixed includes smaller margins and any change of direction. Incomplete inputs stay outside those counts. The two views overlap.

| View | Metric | Won | Mixed | Lost | Incomplete | Median smallest winning margin | Median smallest losing margin |
|---|---|---:|---:|---:|---:|---:|---:|
| Grid | First call | 381 | 90 | 72 | 7 | 59.6% | 53.3% |
| Grid | Peak memory | 141 | 34 | 358 | 0 | 27.0% | 42.9% |
| Fixed layout | First call | 333 | 25 | 38 | 0 | 65.1% | 49.5% |
| Fixed layout | Peak memory | 118 | 32 | 236 | 0 | 24.3% | 41.0% |

Each margin uses the rival as denominator. The last two columns take the closest of the four ratios to parity for each consistent win or loss, then take the median across those cases. [Totals by step](both-runs-totals.csv) also show the uniform fractional reduction in SDIM time or memory that would reach the win threshold with rival readings held fixed. That calculation uses the *largest* of the four ratios. For the 72 first-call losses the median required reduction is 47.1%. For the 358 peak losses it is 38.3%. These are targets at the observed timings. They do not predict a change in the simulator.

Frame sampling accounts for 30 of the 72 consistent first-call losses. DEM setup, first sample including setup, and sampling account for another 20. Frame and measurement sampling together account for 182 of the 358 consistent peak losses.

## What the worker change measured

The [earlier run](../2026-12-30-compiled/README.md) read package versions in the worker. In this run a separate process collected versions for each tool. SDIM also used a smaller circuit converter. All 13,000 scheduled records kept their previous status. Both sides were timed again.

- The revised run recorded **782 wins, 12 mixed and 89 losses** in 883 completed first-call comparisons. There were nine missing SDIM results. Against the fastest rival per input, the counts were 450, 12 and 81 with seven missing.
- Of the 78 direct first-call reversals from loss to win, all were against Stim. For each, substituting only the revised rival medians into the earlier comparison also yielded a win. Substituting only the revised SDIM medians never did. The selected rival layout changed in 25 of the 78 cases. The same rival-only result holds for all 27 loss-to-win reversals in the fixed-layout view.
- Thirteen first-call wins became losses. Eleven were builds. The other two were frame sampling at distance 3 with 64 shots. Across 1,086 distinct SDIM order readings, the median revised-to-earlier time ratio was 1.014. The median paired build increase across the 28 scored build orders was 6.76 ms.
- SDIM's median peak fell from 52 to 48 MiB across 1,066 distinct scored order readings. There were 1,045 decreases, 15 unchanged and six increases. Against the fastest rival the revised peak counts were 148 wins, 19 mixed and 366 losses.

The [substitutions](cross-check.csv) and [reversal counts](reversals.csv) change one side at a time in the timing arithmetic. Deferred imports can move substantial work between setup and the first call. The substitutions alone cannot establish a cause. See [paired SDIM measurements](environment.csv) and [changes by step](environment-by-step.csv).

## Revised results by rival

A comparison covers both execution orders. Winning or losing requires the full 3% margin in the same direction in both orders. A case can have several rivals. For a default-output timing, the grid allows a rival to return packed output if that is faster. Peak memory uses matching layouts. The two ratio columns give the median of the geometric means of the two SDIM-to-rival ratios within wins or losses. Smaller ratios favor SDIM.

| Measurement | Compared with | Won | Level | Lost | Missing time | One order | Median win ratio | Median loss ratio |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| First | All | 782 | 12 | 89 | 9 | 0 | 0.061 | 1.697 |
| First | Stim | 426 | 4 | 21 | 3 | 0 | 0.028 | 2.415 |
| First | xtim | 250 | 8 | 62 | 6 | 0 | 0.370 | 1.626 |
| First | PyMatching | 58 | 0 | 6 | 0 | 0 | 0.320 | 1.313 |
| First | QuickQudits | 48 | 0 | 0 | 0 | 0 | 0.003 | - |
| Peak MiB | All | 302 | 21 | 450 | 0 | 0 | 0.589 | 1.412 |
| Peak MiB | Stim | 100 | 6 | 345 | 0 | 0 | 0.543 | 1.431 |
| Peak MiB | xtim | 112 | 9 | 99 | 0 | 0 | 0.679 | 1.118 |
| Peak MiB | PyMatching | 42 | 6 | 6 | 0 | 0 | 0.778 | 1.108 |
| Peak MiB | QuickQudits | 48 | 0 | 0 | 0 | 0 | 0.227 | - |

## Matching formats

The [fixed-layout comparison](fixed-comparisons.csv) pairs default with default and packed with packed, requiring five observations per tool in each order. It excludes Stim and QuickQudits cases with possible RESET differences. Matching layout names can still allow different element types. The [measurement-only view](changes.md) compares the corresponding SDIM columns in the excluded cases. Against the fastest rival its 147 first-call inputs yielded 71 consistent wins, 54 mixed results and 22 consistent losses. All 22 losses were in the one-shot tableau steps.

| Measurement | Compared with | Won | Level | Lost | Missing time | One order | Median win ratio | Median loss ratio |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| First | All | 571 | 1 | 52 | 0 | 0 | 0.046 | 1.821 |
| First | Stim | 303 | 0 | 13 | 0 | 0 | 0.022 | 2.415 |
| First | xtim | 186 | 1 | 33 | 0 | 0 | 0.313 | 1.658 |
| First | PyMatching | 58 | 0 | 6 | 0 | 0 | 0.320 | 1.313 |
| First | QuickQudits | 24 | 0 | 0 | 0 | 0 | 0.004 | - |
| Peak MiB | All | 267 | 19 | 328 | 0 | 0 | 0.641 | 1.333 |
| Peak MiB | Stim | 89 | 4 | 223 | 0 | 0 | 0.491 | 1.429 |
| Peak MiB | xtim | 112 | 9 | 99 | 0 | 0 | 0.679 | 1.118 |
| Peak MiB | PyMatching | 42 | 6 | 6 | 0 | 0 | 0.778 | 1.108 |
| Peak MiB | QuickQudits | 24 | 0 | 0 | 0 | 0 | 0.203 | - |

## Memory before the measured step

The grid resets the kernel high-water counter after receiving the version record from a separate process, circuit construction, runner initialization and garbage collection. It then creates and measures the case. Deferred imports can fall on either side of the timer. The peak includes memory still held at reset. An earlier transient peak can disappear. The table uses only scored pairs and counts each tool, circuit, step, batch, output and order once. This removes repeated SDIM readings when several opponents supplied a result.

| Tool | Unique orders | Held at reset (MiB) | Peak (MiB) | Added (MiB) | Held / peak |
|---|---:|---:|---:|---:|---:|
| SDIM | 1066 | 26.00 | 48.00 | 22.00 | 55.6% |
| Stim | 902 | 12.00 | 32.00 | 20.00 | 42.9% |
| xtim | 440 | 12.00 | 56.00 | 44.00 | 21.4% |
| PyMatching | 108 | 12.00 | 88.76 | 75.76 | 13.8% |
| QuickQudits | 96 | 12.00 | 175.56 | 163.56 | 6.8% |

For each of five workers, held memory is its peak minus its recorded increase. Held / peak is computed in the same worker. Each column gives the median of the per-order medians. Column medians need not add up. Zero measured increase can reflect counter resolution. See [all scored pairs by order](memory-by-order.csv) and [medians by step](memory-by-step.csv).

In a separate probe the archived classifier labels 398 of the 471 level or lost memory comparisons as W13. In these cases SDIM’s increase after priming was at most the other tool’s increase plus 3% of the other tool’s peak. SDIM’s increase was smaller in 184, equal in 205 and slightly larger in 9. In 73 cases the excess was larger (W12). The classifier uses one new worker per tool and case. These labels help locate costs but cannot prove the cause. The [stage pairs](stage-pairs.csv) include the four signed readings and the post-reset peak in MiB. Each row retains the original verdict from five observations per tool in each order. The W13 threshold alone does not show that loading explains a loss. See [the stage table](memory.md) and [the separate memory comparison](../2026-12-30-isolated-memory/README.md).

## Coverage and limits

| Outcome | Tool records in both orders |
|---|---:|
| crashed | 2 |
| memory | 8 |
| not supported | 8912 |
| ok | 3792 |
| over the limit | 26 |
| too large | 260 |

The 13,000 records count both orders. A comparison requires a timed rival. The [unavailable rows](unavailable.csv) include eight QuickQudits memory failures and two Stim crashes on a packed DEM sample. Six SDIM decoding orders exceeded the time limit. The nine missing SDIM times correspond to seven distinct default-output inputs over the size threshold. All seven completed with packed output.

- Each first call has a fresh process. Circuit construction and runner setup may precede timing. Even `one_shot_again` starts in a fresh worker with a prepared program. Script timings include startup. Sampling and decoding use seconds per shot. Other steps use seconds per call. Scripts have no memory peaks. Decoding uses matching input identifiers.
- The three-circuit [warm check](quick.jsonl) had 110 wins, two mixed and 11 losses. The [full earlier warm grid](../2026-12-29-integrated/by-step.md) used a different setup.
- The [loss report](lost.md) leaves eight rows [outside its named groups](ungrouped.csv). All eight involve the first DEM sample including setup. The archived loss report averages the two order ratios arithmetically. The comparison CSV uses their geometric mean. Nine rounded values differ, with no changes to the verdicts. The eight ungrouped comparisons remain in the totals. Alternate [method phase](wins-sdim_method_phase.md) and [reference phase](wins-sdim_reference_phase.md) measurements remain separate. The timings alone cannot establish numerical correctness.

## Reproduction

Use SDIM `3def83e362389202f3b4f41a23c0149e8bb8426f` with the native AVX2 backend and grid `3183f292114a6513f854a1379b9302ac9192cd43`. The [setup study](../2026-12-30-setup/README.md) supplies the exact worker change. In a clean grid checkout, with `R` pointing to this results directory, run the following.

```sh
python3.11 -IB "$R/../2026-12-30-setup/isolate.py" . > isolated.patch
echo "a8e85615874490a94e28020e922e1435651150171916b09915664eaef63b712f  isolated.patch" | sha256sum -c -
git apply isolated.patch
```

We used Linux x86-64 with two AMD EPYC 7763 processors, 128 physical cores and 256 logical CPUs. Each child ran on one pinned thread. The schedule covered 18 circuits across 16 lanes. We used two tool orders and five fresh workers per order for each completed first call. See [first.jsonl](first.jsonl) for per-tool versions and arguments. The installed Stim 1.16.0 build uses SSE2. Stim and PyMatching shared a Python environment.

Use the four Python 3.12.15 environments in the [compiled comparison](../2026-12-30-compiled/README.md). Run `python -IB -m compileall --invalidation-mode timestamp -q -f` over their package directories, including the revised harness and SDIM sources in the SDIM environment. Use the recorded grid arguments with `SDIM_CHECKOUT` replaced by the checkout location. Keep the page cache and lane-local compilation caches between processes.

To check the tables without running a simulator, retain the neighboring `2026-12-30-compiled` directory. From this directory, use Python 3.11 or later.

```sh
sha256sum -c SHA256SUMS
python -IB replay.py
```

The replay checks both first-call records, comparison tables, totals, fastest rivals, changes in verdicts, the timing substitutions and all 948 memory-stage records. The original grid scorer can also read these records. With `G` set to the grid revision's `benchmarks/grid` directory, run `python "$G/wins.py" first.jsonl --every-row` and `python "$G/stages.py" --table stages.jsonl`.
