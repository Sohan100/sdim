# Where the results changed

The same archived grid ran on the ordinary checkout and the same tree after precompiling all tools. Each run has its own rival timings.
A changed result can reflect a change on either side. Times and peak memory are separate.
Each group lists wins / level / losses / missing SDIM results / one-order results.
A win requires at least 3% less time or memory in both orders. A loss requires at least 3% more in both orders.
Level covers smaller gaps and differences that change direction. The two incomplete categories are unscored.

## Against each tool

| Measurement | Opponent | Earlier | New | Loss to win | Win to loss |
|---|---|---:|---:|---:|---:|
| First call | All | 683/15/185/9/0 | 716/16/151/9/0 | 35 | 7 |
| First call | Stim | 339/3/109/3/0 | 350/7/94/3/0 | 21 | 7 |
| First call | xtim | 238/12/70/6/0 | 260/9/51/6/0 | 14 | 0 |
| First call | PyMatching | 58/0/6/0/0 | 58/0/6/0/0 | 0 | 0 |
| First call | QuickQudits | 48/0/0/0/0 | 48/0/0/0/0 | 0 | 0 |
| Peak memory | All | 251/27/495/0/0 | 285/28/460/0/0 | 20 | 0 |
| Peak memory | Stim | 91/8/352/0/0 | 97/13/341/0/0 | 0 | 0 |
| Peak memory | xtim | 73/12/135/0/0 | 100/7/113/0/0 | 20 | 0 |
| Peak memory | PyMatching | 39/7/8/0/0 | 40/8/6/0/0 | 0 | 0 |
| Peak memory | QuickQudits | 48/0/0/0/0 | 48/0/0/0/0 | 0 | 0 |

## Same layout with five measurements in both orders

This view fixes the format on both sides. It drops the measurement and one-shot comparisons with
Stim and QuickQudits where SDIM can include extra RESET columns. The number of complete pairs can change.

| Measurement | Opponent | Earlier | New | Loss to win | Win to loss |
|---|---|---:|---:|---:|---:|
| First call | All | 521/8/95/0/0 | 553/6/65/0/0 | 33 | 7 |
| First call | Stim | 265/2/49/0/0 | 279/2/35/0/0 | 21 | 7 |
| First call | xtim | 174/6/40/0/0 | 192/4/24/0/0 | 12 | 0 |
| First call | PyMatching | 58/0/6/0/0 | 58/0/6/0/0 | 0 | 0 |
| First call | QuickQudits | 24/0/0/0/0 | 24/0/0/0/0 | 0 | 0 |
| Peak memory | All | 217/25/372/0/0 | 250/27/337/0/0 | 20 | 0 |
| Peak memory | Stim | 81/6/229/0/0 | 86/12/218/0/0 | 0 | 0 |
| Peak memory | xtim | 73/12/135/0/0 | 100/7/113/0/0 | 20 | 0 |
| Peak memory | PyMatching | 39/7/8/0/0 | 40/8/6/0/0 | 0 | 0 |
| Peak memory | QuickQudits | 24/0/0/0/0 | 24/0/0/0/0 | 0 | 0 |

## Measurement columns only

Here the separate SDIM option omits RESET columns. Its measurement and one-shot rows use the same
layout and five measurements per order against Stim and QuickQudits. They stay outside the main counts.

| Measurement | Opponent | Earlier | New | Loss to win | Win to loss |
|---|---|---:|---:|---:|---:|
| First call | All | 105/0/54/0/0 | 83/4/72/0/0 | 0 | 18 |
| First call | Stim | 81/0/54/0/0 | 59/4/72/0/0 | 0 | 18 |
| First call | QuickQudits | 24/0/0/0/0 | 24/0/0/0/0 | 0 | 0 |
| Peak memory | All | 46/1/112/0/0 | 50/5/104/0/0 | 3 | 0 |
| Peak memory | Stim | 22/1/112/0/0 | 26/5/104/0/0 | 3 | 0 |
| Peak memory | QuickQudits | 24/0/0/0/0 | 24/0/0/0/0 | 0 | 0 |

## Against the fastest available rival

Each circuit, step, batch size and layout counts once. The fastest rival can differ between orders.
Only the available tools in this grid compete. A single ratio is the geometric mean of the two order ratios.

| Measurement | View | Earlier | New | Median ratio in wins | Median ratio in losses |
|---|---|---:|---:|---:|---:|
| First call | grid | 378/12/153/7/0 | 394/14/135/7/0 | 0.400 | 1.729 |
| Peak memory | grid | 123/22/388/0/0 | 141/25/367/0/0 | 0.727 | 1.529 |
| First call | fixed | 319/5/72/0/0 | 339/4/53/0/0 | 0.339 | 1.487 |
| Peak memory | fixed | 101/20/265/0/0 | 118/24/244/0/0 | 0.752 | 1.467 |
| First call | measurements | 93/0/54/0/0 | 71/4/72/0/0 | 0.109 | 2.574 |
| Peak memory | measurements | 34/1/112/0/0 | 38/5/104/0/0 | 0.499 | 1.500 |

## Wins that became losses

The ratios divide SDIM time or peak memory by the other tool's value. The table shows each comparison once
when the grid and fixed views agree. All other changes, including missing cases, remain in the CSV.

| View | Measurement | Circuit | Step | Batch | Output | Rival | Earlier | New |
|---|---|---|---|---:|---|---|---:|---:|
| grid | First call | rot-d11-p0.01 | frame_sample | 64 | default | Stim | 0.604 | 1.164 |
| grid | First call | rot-d21 | frame_sample | 1 | default | Stim | 0.611 | 1.457 |
| grid | First call | rot-d21 | frame_sample | 1 | packed | Stim | 0.622 | 1.669 |
| grid | First call | rot-d3-r5000 | frame_sample | 1 | default | Stim | 0.912 | 1.735 |
| grid | First call | rot-d3-r5000 | frame_sample | 1 | packed | Stim | 0.913 | 1.729 |
| grid | First call | rot-d5-r1000 | frame_sample | 1 | default | Stim | 0.930 | 1.766 |
| grid | First call | rot-d5-r1000 | frame_sample | 1 | packed | Stim | 0.927 | 1.761 |
| fixed | First call | rot-d11-p0.01 | frame_sample | 64 | default | Stim | 0.604 | 1.159 |
| fixed | First call | rot-d21 | frame_sample | 1 | default | Stim | 0.583 | 1.412 |
| fixed | First call | rot-d3-r5000 | frame_sample | 1 | default | Stim | 0.893 | 1.692 |
| fixed | First call | rot-d5-r1000 | frame_sample | 1 | default | Stim | 0.893 | 1.726 |
| measurements | First call | fresh-rot-d5 | measure_sample | 1024 | default | Stim | 0.843 | 1.050 |
| measurements | First call | fresh-rot-d5 | measure_sample | 1024 | packed | Stim | 0.804 | 1.061 |
| measurements | First call | rep-d9 | measure_sample | 1 | default | Stim | 0.887 | 1.386 |
| measurements | First call | rep-d9 | measure_sample | 1 | packed | Stim | 0.865 | 1.417 |
| measurements | First call | rep-d9 | measure_sample | 1024 | default | Stim | 0.780 | 1.085 |
| measurements | First call | rep-d9 | measure_sample | 1024 | packed | Stim | 0.715 | 1.041 |
| measurements | First call | rep-d9 | measure_sample | 64 | default | Stim | 0.902 | 1.400 |
| measurements | First call | rep-d9 | measure_sample | 64 | packed | Stim | 0.871 | 1.395 |
| measurements | First call | rot-d3 | measure_sample | 1 | default | Stim | 0.923 | 1.424 |
| measurements | First call | rot-d3 | measure_sample | 1 | packed | Stim | 0.868 | 1.397 |
| measurements | First call | rot-d3 | measure_sample | 1024 | default | Stim | 0.847 | 1.200 |
| measurements | First call | rot-d3 | measure_sample | 1024 | packed | Stim | 0.805 | 1.260 |
| measurements | First call | rot-d3 | measure_sample | 64 | default | Stim | 0.884 | 1.395 |
| measurements | First call | rot-d3 | measure_sample | 64 | packed | Stim | 0.848 | 1.335 |
| measurements | First call | rot-d5 | measure_sample | 1 | default | Stim | 0.949 | 1.631 |
| measurements | First call | rot-d5 | measure_sample | 1 | packed | Stim | 0.960 | 1.624 |
| measurements | First call | rot-d5 | measure_sample | 64 | default | Stim | 0.946 | 1.607 |
| measurements | First call | rot-d5 | measure_sample | 64 | packed | Stim | 0.946 | 1.578 |

[All changes](changes.csv) · [Fastest rivals by input](fastest.csv) · [Run details](README.md)

Use Python 3.11 or later to run `python -IB replay.py` from this directory with the neighboring earlier
results present. The replay checks both sets of original measurements, reconstructs both comparison tables,
checks their totals and verifies the environment comparison by input and step. It does not execute the simulators or verify output equality.
