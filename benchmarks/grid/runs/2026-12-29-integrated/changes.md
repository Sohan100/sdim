# Where the results changed

The same archived grid ran on the December baseline and the integrated tree. Each run has its own rival timings.
A changed result can reflect a change on either side. Times and peak memory are separate.
Each group lists wins / level / losses / missing SDIM results / one-order results.
A win requires at least 3% less time or memory in both orders. A loss requires at least 3% more in both orders.
Level covers smaller gaps and differences that change direction. The two incomplete categories are unscored.

## Against each tool

| Measurement | Opponent | Earlier | New | Loss to win | Win to loss |
|---|---|---:|---:|---:|---:|
| First call | All | 551/25/307/9/0 | 683/15/185/9/0 | 116 | 0 |
| First call | Stim | 261/5/185/3/0 | 339/3/109/3/0 | 76 | 0 |
| First call | xtim | 184/20/116/6/0 | 238/12/70/6/0 | 40 | 0 |
| First call | PyMatching | 58/0/6/0/0 | 58/0/6/0/0 | 0 | 0 |
| First call | QuickQudits | 48/0/0/0/0 | 48/0/0/0/0 | 0 | 0 |
| Warm | All | 842/10/31/9/0 | 855/8/20/9/0 | 7 | 0 |
| Warm | Stim | 420/6/25/3/0 | 429/5/17/3/0 | 4 | 0 |
| Warm | xtim | 311/4/5/6/0 | 316/2/2/6/0 | 3 | 0 |
| Warm | PyMatching | 63/0/1/0/0 | 62/1/1/0/0 | 0 | 0 |
| Warm | QuickQudits | 48/0/0/0/0 | 48/0/0/0/0 | 0 | 0 |
| Peak memory | All | 245/26/502/0/0 | 251/27/495/0/0 | 4 | 3 |
| Peak memory | Stim | 82/8/361/0/0 | 91/8/352/0/0 | 4 | 0 |
| Peak memory | xtim | 80/8/132/0/0 | 73/12/135/0/0 | 0 | 3 |
| Peak memory | PyMatching | 35/10/9/0/0 | 39/7/8/0/0 | 0 | 0 |
| Peak memory | QuickQudits | 48/0/0/0/0 | 48/0/0/0/0 | 0 | 0 |

## Same layout with five measurements in both orders

This view fixes the format on both sides. It drops the measurement and one-shot comparisons with
Stim and QuickQudits where SDIM can include extra RESET columns. The number of complete pairs can change.

| Measurement | Opponent | Earlier | New | Loss to win | Win to loss |
|---|---|---:|---:|---:|---:|
| First call | All | 423/12/189/0/0 | 521/8/95/0/0 | 91 | 0 |
| First call | Stim | 193/2/121/0/0 | 265/2/49/0/0 | 72 | 0 |
| First call | xtim | 148/10/62/0/0 | 174/6/40/0/0 | 19 | 0 |
| First call | PyMatching | 58/0/6/0/0 | 58/0/6/0/0 | 0 | 0 |
| First call | QuickQudits | 24/0/0/0/0 | 24/0/0/0/0 | 0 | 0 |
| Warm | All | 497/3/20/0/0 | 502/4/13/0/0 | 4 | 0 |
| Warm | Stim | 252/2/18/0/0 | 257/2/12/0/0 | 4 | 0 |
| Warm | xtim | 174/1/1/0/0 | 175/1/0/0/0 | 0 | 0 |
| Warm | PyMatching | 53/0/1/0/0 | 52/1/1/0/0 | 0 | 0 |
| Warm | QuickQudits | 18/0/0/0/0 | 18/0/0/0/0 | 0 | 0 |
| Peak memory | All | 210/25/379/0/0 | 217/25/372/0/0 | 4 | 3 |
| Peak memory | Stim | 71/7/238/0/0 | 81/6/229/0/0 | 4 | 0 |
| Peak memory | xtim | 80/8/132/0/0 | 73/12/135/0/0 | 0 | 3 |
| Peak memory | PyMatching | 35/10/9/0/0 | 39/7/8/0/0 | 0 | 0 |
| Peak memory | QuickQudits | 24/0/0/0/0 | 24/0/0/0/0 | 0 | 0 |

## Measurement columns only

Here the separate SDIM option omits RESET columns. Its measurement and one-shot rows use the same
layout and five measurements per order against Stim and QuickQudits. They stay outside the main counts.

| Measurement | Opponent | Earlier | New | Loss to win | Win to loss |
|---|---|---:|---:|---:|---:|
| First call | All | 102/3/54/0/0 | 105/0/54/0/0 | 4 | 1 |
| First call | Stim | 78/3/54/0/0 | 81/0/54/0/0 | 4 | 1 |
| First call | QuickQudits | 24/0/0/0/0 | 24/0/0/0/0 | 0 | 0 |
| Warm | All | 113/0/15/0/0 | 113/0/15/0/0 | 0 | 0 |
| Warm | Stim | 95/0/15/0/0 | 95/0/15/0/0 | 0 | 0 |
| Warm | QuickQudits | 18/0/0/0/0 | 18/0/0/0/0 | 0 | 0 |
| Peak memory | All | 46/1/112/0/0 | 46/1/112/0/0 | 0 | 0 |
| Peak memory | Stim | 22/1/112/0/0 | 22/1/112/0/0 | 0 | 0 |
| Peak memory | QuickQudits | 24/0/0/0/0 | 24/0/0/0/0 | 0 | 0 |

## Against the fastest available rival

Each circuit, step, batch size and layout counts once. The fastest rival can differ between orders.
Only the available tools in this grid compete. A single ratio is the geometric mean of the two order ratios.

| Measurement | View | Earlier | New | Median ratio in wins | Median ratio in losses |
|---|---|---:|---:|---:|---:|
| First call | grid | 293/15/235/7/0 | 378/12/153/7/0 | 0.384 | 1.758 |
| Warm | grid | 502/10/31/7/0 | 515/8/20/7/0 | 0.264 | 1.431 |
| Peak memory | grid | 113/25/395/0/0 | 123/22/388/0/0 | 0.787 | 1.944 |
| First call | fixed | 248/5/143/0/0 | 319/5/72/0/0 | 0.339 | 2.091 |
| Warm | fixed | 316/3/20/0/0 | 322/4/13/0/0 | 0.223 | 1.519 |
| Peak memory | fixed | 90/24/272/0/0 | 101/20/265/0/0 | 0.855 | 1.944 |
| First call | measurements | 90/3/54/0/0 | 93/0/54/0/0 | 0.160 | 2.338 |
| Warm | measurements | 104/0/15/0/0 | 104/0/15/0/0 | 0.096 | 1.768 |
| Peak memory | measurements | 34/1/112/0/0 | 34/1/112/0/0 | 0.481 | 2.062 |

## Wins that became losses

The ratios divide SDIM time or peak memory by the other tool's value. The table shows each comparison once
when the grid and fixed views agree. All other changes, including missing cases, remain in the CSV.

| View | Measurement | Circuit | Step | Batch | Output | Rival | Earlier | New |
|---|---|---|---|---:|---|---|---:|---:|
| grid | Peak memory | rot-d11 | frame_sample | 65536 | packed | xtim | 0.963 | 1.038 |
| grid | Peak memory | rot-d11-p0.01 | frame_first | 65536 | packed | xtim | 0.959 | 1.036 |
| grid | Peak memory | rot-d11-p0.01 | frame_sample | 65536 | packed | xtim | 0.960 | 1.034 |
| measurements | First call | fresh-rot-d5 | measure_sample | 64 | packed | Stim | 0.952 | 1.098 |

[All changes](changes.csv) · [Fastest rivals by input](fastest.csv) · [Run details](README.md)

Use Python 3.11 or later to run `python -IB replay.py` from this directory with the neighboring earlier
results present. The replay checks both sets of original measurements, reconstructs both comparison tables,
checks their totals and verifies these three files. It checks memory stage decisions separately. It does not execute the simulators or verify output equality.
