# Where the results changed

We compared the compiled benchmark and the compiled benchmark with version checks in separate processes and a smaller converter on the same SDIM tree. Each run has its own rival timings.
A changed result can reflect a change on either side. Times and peak memory are separate.
Each group lists wins / level / losses / missing SDIM results / one-order results.
A win requires at least 3% less time or memory in both orders. A loss requires at least 3% more in both orders.
Level covers smaller gaps and differences that change direction. The two incomplete categories are unscored.

## Against each tool

| Measurement | Opponent | Earlier | New | Loss to win | Win to loss |
|---|---|---:|---:|---:|---:|
| First call | All | 716/16/151/9/0 | 782/12/89/9/0 | 78 | 13 |
| First call | Stim | 350/7/94/3/0 | 426/4/21/3/0 | 78 | 5 |
| First call | xtim | 260/9/51/6/0 | 250/8/62/6/0 | 0 | 8 |
| First call | PyMatching | 58/0/6/0/0 | 58/0/6/0/0 | 0 | 0 |
| First call | QuickQudits | 48/0/0/0/0 | 48/0/0/0/0 | 0 | 0 |
| Peak memory | All | 285/28/460/0/0 | 302/21/450/0/0 | 7 | 0 |
| Peak memory | Stim | 97/13/341/0/0 | 100/6/345/0/0 | 0 | 0 |
| Peak memory | xtim | 100/7/113/0/0 | 112/9/99/0/0 | 7 | 0 |
| Peak memory | PyMatching | 40/8/6/0/0 | 42/6/6/0/0 | 0 | 0 |
| Peak memory | QuickQudits | 48/0/0/0/0 | 48/0/0/0/0 | 0 | 0 |

## Same layout with five measurements in both orders

This view fixes the format on both sides. It drops the measurement and one-shot comparisons with
Stim and QuickQudits where SDIM can include extra RESET columns. The number of complete pairs can change.

| Measurement | Opponent | Earlier | New | Loss to win | Win to loss |
|---|---|---:|---:|---:|---:|
| First call | All | 553/6/65/0/0 | 571/1/52/0/0 | 27 | 12 |
| First call | Stim | 279/2/35/0/0 | 303/0/13/0/0 | 27 | 5 |
| First call | xtim | 192/4/24/0/0 | 186/1/33/0/0 | 0 | 7 |
| First call | PyMatching | 58/0/6/0/0 | 58/0/6/0/0 | 0 | 0 |
| First call | QuickQudits | 24/0/0/0/0 | 24/0/0/0/0 | 0 | 0 |
| Peak memory | All | 250/27/337/0/0 | 267/19/328/0/0 | 7 | 0 |
| Peak memory | Stim | 86/12/218/0/0 | 89/4/223/0/0 | 0 | 0 |
| Peak memory | xtim | 100/7/113/0/0 | 112/9/99/0/0 | 7 | 0 |
| Peak memory | PyMatching | 40/8/6/0/0 | 42/6/6/0/0 | 0 | 0 |
| Peak memory | QuickQudits | 24/0/0/0/0 | 24/0/0/0/0 | 0 | 0 |

## Measurement columns only

Here the separate SDIM option omits RESET columns. Its measurement and one-shot rows use the same
layout and five measurements per order against Stim and QuickQudits. They stay outside the main counts.

| Measurement | Opponent | Earlier | New | Loss to win | Win to loss |
|---|---|---:|---:|---:|---:|
| First call | All | 83/4/72/0/0 | 137/0/22/0/0 | 50 | 0 |
| First call | Stim | 59/4/72/0/0 | 113/0/22/0/0 | 50 | 0 |
| First call | QuickQudits | 24/0/0/0/0 | 24/0/0/0/0 | 0 | 0 |
| Peak memory | All | 50/5/104/0/0 | 54/1/104/0/0 | 0 | 0 |
| Peak memory | Stim | 26/5/104/0/0 | 30/1/104/0/0 | 0 | 0 |
| Peak memory | QuickQudits | 24/0/0/0/0 | 24/0/0/0/0 | 0 | 0 |

## Against the fastest available rival

Each circuit, step, batch size and layout counts once. The fastest rival can differ between orders.
Only the available tools in this grid compete. A single ratio is the geometric mean of the two order ratios.

| Measurement | View | Earlier | New | Median ratio in wins | Median ratio in losses |
|---|---|---:|---:|---:|---:|
| First call | grid | 394/14/135/7/0 | 450/12/81/7/0 | 0.237 | 1.697 |
| Peak memory | grid | 141/25/367/0/0 | 148/19/366/0/0 | 0.725 | 1.429 |
| First call | fixed | 339/4/53/0/0 | 351/1/44/0/0 | 0.164 | 1.821 |
| Peak memory | fixed | 118/24/244/0/0 | 125/17/244/0/0 | 0.737 | 1.423 |
| First call | measurements | 71/4/72/0/0 | 125/0/22/0/0 | 0.049 | 3.535 |
| Peak memory | measurements | 38/5/104/0/0 | 42/1/104/0/0 | 0.561 | 1.462 |

## Wins that became losses

The ratios divide SDIM time or peak memory by the other tool's value. The table shows each comparison once
when the grid and fixed views agree. All other changes, including missing cases, remain in the CSV.

| View | Measurement | Circuit | Step | Batch | Output | Rival | Earlier | New |
|---|---|---|---|---:|---|---|---:|---:|
| grid | First call | fresh-rot-d11 | build | — | — | Stim | 0.627 | 1.836 |
| grid | First call | fresh-rot-d11 | build | — | — | xtim | 0.413 | 1.157 |
| grid | First call | fresh-rot-d5 | build | — | — | xtim | 0.704 | 6.647 |
| grid | First call | rep-d81 | build | — | — | Stim | 0.724 | 1.041 |
| grid | First call | rot-d11 | build | — | — | Stim | 0.633 | 1.866 |
| grid | First call | rot-d11 | build | — | — | xtim | 0.413 | 1.200 |
| grid | First call | rot-d11-biased | build | — | — | Stim | 0.726 | 1.830 |
| grid | First call | rot-d11-biased | build | — | — | xtim | 0.469 | 1.157 |
| grid | First call | rot-d11-p0.01 | build | — | — | Stim | 0.614 | 1.812 |
| grid | First call | rot-d11-p0.01 | build | — | — | xtim | 0.406 | 1.149 |
| grid | First call | rot-d3 | frame_sample | 64 | default | xtim | 0.888 | 1.078 |
| grid | First call | rot-d3 | frame_sample | 64 | packed | xtim | 0.886 | 1.078 |
| grid | First call | rot-d5 | build | — | — | xtim | 0.733 | 6.932 |

[All changes](changes.csv) · [Fastest rivals by input](fastest.csv) · [Run details](README.md)

Use Python 3.11 or later to run `python -IB replay.py` from this directory with the neighboring earlier
results present. The replay checks both sets of original measurements, reconstructs both comparison tables,
checks their totals and verifies the environment comparison by input and step. It does not execute the simulators or verify output equality.
