# Loop conversion timings

Times are milliseconds per call. See [what each method returns](README.md).

## Archived comparison

Both times are geometric means of the two tool-order medians. The ratio is SDIM time divided by Stim time.

| Revision | Circuit | SDIM | Stim | Ratio |
|---|---|---:|---:|---:|
| 7cc27865 | rot-d3-r5000 | 138.55943 | 0.81396 | 170.23 |
| 7cc27865 | rot-d5-r1000 | 74.27200 | 3.04368 | 24.40 |
| 3def83e3 | rot-d3-r5000 | 149.86168 | 0.83568 | 179.33 |
| 3def83e3 | rot-d5-r1000 | 77.51880 | 3.29455 | 23.53 |

## Folded and expanded models beside the archived Stim results

Each row uses one repeated circuit. The SDIM diagnostic reverses method order.
Stim comes from the corresponding archived grid, which reverses tool order.
Each value is the geometric mean of the two order medians in milliseconds per warm call.
These separate experiments do not give a paired speedup.

| Revision | Circuit | Shepherd folded | Shepherd then expand | Stim in the grid |
|---|---|---:|---:|---:|
| 7cc27865 | rot-d3-r5000 | 0.05987 | 47.65034 | 0.81396 |
| 7cc27865 | rot-d5-r1000 | 0.10940 | 29.95648 | 3.04368 |
| 3def83e3 | rot-d3-r5000 | 0.05734 | 49.04927 | 0.83568 |
| 3def83e3 | rot-d5-r1000 | 0.10672 | 30.71173 | 3.29455 |

## Separate SDIM measurements

The second worker reverses the method order. Each column gives a median of five repeats.
The combined column takes the geometric mean of the two medians. Each method is a full timed call.

| Revision | Circuit | Method | Forward | Reverse | Combined |
|---|---|---|---:|---:|---:|
| 7cc27865 | rot-d3-r5000 | Public flat model | 194.19605 | 160.79200 | 176.70646 |
| 7cc27865 | rot-d3-r5000 | Read circuit | 0.02591 | 0.02618 | 0.02604 |
| 7cc27865 | rot-d3-r5000 | Shepherd folded model | 0.05841 | 0.06137 | 0.05987 |
| 7cc27865 | rot-d3-r5000 | Shepherd with circuit held | 0.02634 | 0.02633 | 0.02634 |
| 7cc27865 | rot-d3-r5000 | Folded constructor | 1.24935 | 1.26195 | 1.25563 |
| 7cc27865 | rot-d3-r5000 | Expand existing folded model | 44.75797 | 48.82465 | 46.74711 |
| 7cc27865 | rot-d3-r5000 | Shepherd then expand | 46.86259 | 48.45133 | 47.65034 |
| 7cc27865 | rot-d3-r5000 | Shepherd then line sections | 0.22742 | 0.21228 | 0.21972 |
| 7cc27865 | rot-d5-r1000 | Public flat model | 90.32197 | 88.56413 | 89.43873 |
| 7cc27865 | rot-d5-r1000 | Read circuit | 0.03603 | 0.03567 | 0.03585 |
| 7cc27865 | rot-d5-r1000 | Shepherd folded model | 0.10855 | 0.11025 | 0.10940 |
| 7cc27865 | rot-d5-r1000 | Shepherd with circuit held | 0.06359 | 0.06396 | 0.06377 |
| 7cc27865 | rot-d5-r1000 | Folded constructor | 2.28099 | 2.30499 | 2.29296 |
| 7cc27865 | rot-d5-r1000 | Expand existing folded model | 30.24105 | 30.08806 | 30.16446 |
| 7cc27865 | rot-d5-r1000 | Shepherd then expand | 29.42332 | 30.49930 | 29.95648 |
| 7cc27865 | rot-d5-r1000 | Shepherd then line sections | 0.49077 | 0.46165 | 0.47599 |
| 3def83e3 | rot-d3-r5000 | Public flat model | 156.14120 | 146.55467 | 151.27202 |
| 3def83e3 | rot-d3-r5000 | Read circuit | 0.02472 | 0.02468 | 0.02470 |
| 3def83e3 | rot-d3-r5000 | Shepherd folded model | 0.05761 | 0.05707 | 0.05734 |
| 3def83e3 | rot-d3-r5000 | Shepherd with circuit held | 0.02573 | 0.02578 | 0.02576 |
| 3def83e3 | rot-d3-r5000 | Folded constructor | 1.29752 | 1.28336 | 1.29042 |
| 3def83e3 | rot-d3-r5000 | Expand existing folded model | 49.76570 | 50.40125 | 50.08247 |
| 3def83e3 | rot-d3-r5000 | Shepherd then expand | 45.01323 | 53.44719 | 49.04927 |
| 3def83e3 | rot-d3-r5000 | Shepherd then line sections | 0.22405 | 0.21815 | 0.22108 |
| 3def83e3 | rot-d5-r1000 | Public flat model | 78.19587 | 76.56241 | 77.37483 |
| 3def83e3 | rot-d5-r1000 | Read circuit | 0.03427 | 0.03611 | 0.03518 |
| 3def83e3 | rot-d5-r1000 | Shepherd folded model | 0.10606 | 0.10738 | 0.10672 |
| 3def83e3 | rot-d5-r1000 | Shepherd with circuit held | 0.06396 | 0.06361 | 0.06379 |
| 3def83e3 | rot-d5-r1000 | Folded constructor | 2.38394 | 2.39265 | 2.38829 |
| 3def83e3 | rot-d5-r1000 | Expand existing folded model | 27.15847 | 33.32349 | 30.08346 |
| 3def83e3 | rot-d5-r1000 | Shepherd then expand | 27.92602 | 33.77533 | 30.71173 |
| 3def83e3 | rot-d5-r1000 | Shepherd then line sections | 0.45616 | 0.45763 | 0.45689 |

## Representation sizes

The two revisions agreed on all counts. Walk bytes and column bytes cover different objects.
Neither count includes the full resident memory of the worker.

| Circuit | Core rows | Expanded rows | Noise gates visited | Interior repeats | Walk bytes | Mechanisms | Flat column bytes |
|---|---:|---:|---:|---:|---:|---:|---:|
| rot-d3-r5000 | 101 | 160,004 | 246 | 4,997 | 29,612 | 205,005 | 33,959,192 |
| rot-d5-r1000 | 149 | 48,004 | 758 | 997 | 85,548 | 129,017 | 22,500,696 |
