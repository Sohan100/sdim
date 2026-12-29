# Retesting the December losses

Of the 60 selected first calls that were slower in the [original grid](../2026-12-29/README.md), **29 now win and 31 still lose**. Of the original 31 warm losses, **9 now win and 22 still lose** under the December comparison rules. This targeted run excludes earlier wins, ties, and most first calls. Use the full grid for overall results.

[All 53 remaining losses by circuit, step, opponent and layout](results.md) · [91 paired timings](comparisons.csv) · [53 losses as CSV](remaining.csv) · [Same requested output layout](same-output.csv)

| Selected group | Won | Level | Lost | Unavailable |
|---|---:|---:|---:|---:|
| First `frame_setup` | 14 | 0 | 0 | 0 |
| First `frame_first` | 15 | 0 | 8 | 0 |
| First `dem_first` | 0 | 0 | 23 | 0 |
| Warm, December layout rule | 9 | 0 | 22 | 0 |
| Warm, same layout | 5 | 2 | 20 | 4 |
| Warm, five values and December layout rule | 9 | 0 | 16 | 0 |
| Warm, five values and same layout | 5 | 0 | 16 | 4 |

The warm rows are alternative readings of the same measurements. The last two omit the six single-shot comparisons measured as means. The first-call results are unchanged by either restriction.

## What remains slow

* All eight remaining first-frame losses are packed 1,024-shot calls against Stim. The 23 first DEM losses split between Stim (10) and xtim (13).
* Stim accounts for 21 of 22 remaining warm losses. The two largest are `loop_dem` on `rot-d3-r5000` and `rot-d5-r1000`. Here SDIM took 179.33 and 23.53 times the corresponding Stim times. These time parsing text with REPEAT blocks and constructing a DEM.
* PyMatching leads by a smaller margin on the warm `script` step of `rot-d11-biased`. SDIM took 1.13 times as long on that step. Each timed script starts a fresh process, imports the packages, builds the model and decoder, then decodes the same single row. SDIM uses Shepherd’s PyMatching backend. This measures end-to-end script time.

## How to read the comparison

A ratio is SDIM time divided by the other time. For each tool order we take the median of its recorded values. A win needs ratios at or below 0.97 in both orders, a loss needs at least 1.03 in both. Other pairs are level. The combined ratio is the geometric mean of the two ratios. The CSV includes seconds per call or per shot, both ratios and the earlier ratio. A switch from a loss to a win describes two runs on different revisions. Opponent timings and worker history can also change.

* **Output format.** For SDIM default output the grid chooses the faster available default or packed output of the opponent separately in each order. Seven warm pairs use packed instead of default at least once. Requiring identical formats removes four xtim pairs where default is unavailable and moves two losses to level.
* **First.** Each of five values in each order comes from one fresh worker and one timed call after the driver's setup. For these three steps the timer excludes interpreter startup and separate preparation. The SDIM frame steps time Program construction and a draw. The SDIM DEM step times sampler compilation and a draw from an already prepared DEM. For two `frame_setup` comparisons xtim parses inside the timer.
* **Warm.** One worker runs the selected steps per circuit, tool and order. The shortened sequence affects what has already run. The script step starts its own interpreter on each call. For 25 pairs the statistic uses five values per side per order. Six pairs each have one mean of 20,000 individually timed single calls per side per order. Using the stored call medians for these six leaves all six behind. The `one_shot` comparison with Stim can cover different numbers of RESET outputs.
* **Coverage.** The selection contains all warm losses and all losses in the three specified first steps at the [December results](../2026-12-29/comparisons.csv) revision `53deedd4649a77ee60b93d05c7d981f1c82eb31d`. Adding packed alternatives for default outputs gives 47 first cells on 12 circuits and 34 warm cells on nine circuits. The four tools in forward and reverse order give 648 cell records. Of these, 468 contain timings and 180 report an unsupported operation. Missing times confer no win.

## Run and verification

| Item | Value |
|---|---|
| Original SDIM | `7cc2786520121e1f93e1bfab7aa5b87921217a70` |
| Local SDIM integration measured | `3def83e362389202f3b4f41a23c0149e8bb8426f` |
| Integration tree | `f95619ee1125b01d49c772c0e88c15ad84f1354a` |
| Benchmark grid | `3183f292114a6513f854a1379b9302ac9192cd43` |
| Machine | Exclusive Linux AMD EPYC 7763 node, two 64-core sockets, 128 physical cores and 256 logical CPUs. SSE2, SSE4.2, AVX, AVX2 and BMI2 |
| Placement | One thread per tool and one pinned core per active circuit on distinct last-level caches, 12 lanes for first and nine for warm |
| Packages | CPython 3.12.15, NumPy 2.5.5, SDIM native AVX2, Stim 1.16.0 SSE2, xtim 4.4.0, PyMatching 2.4.0 |
| Orders | SDIM, PyMatching, Stim, xtim and the reverse, with the system file cache retained |

The integration identifies a local measurement. This directory contains the [timing fields](timings.jsonl) and an offline calculation. From this directory run the following with Python 3.11 or later and the original results beside it.

```sh
sha256sum -c SHA256SUMS
python -IB replay.py
```

The replay checks both input hashes, reconstructs the requested keys, verifies units, orders and counts, and recalculates the CSV files and the loss table. It reads the earlier comparisons directly. The raw file includes alternative outputs and unused tool cells, so some individual call counts outside the selected pairs can differ. Use `python -IB replay.py --write` to regenerate the four derived files.
