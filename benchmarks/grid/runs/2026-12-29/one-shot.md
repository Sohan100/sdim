# Where the first shot costs time

The [December grid](README.md) measured SDIM `7cc2786520121e1f93e1bfab7aa5b87921217a70` with grid
`3183f292114a6513f854a1379b9302ac9192cd43` on an AMD EPYC 7763 with 128 physical cores across
two sockets. SDIM used AVX2 and the Stim wheel reported SSE2. See the [run details](README.md)
for instruction sets, packages and placement. These results precede the sampling changes.

- **Frames.** Compiling and drawing one packed shot took a median 8.53 times as long as Stim.
  SDIM lost all 12 comparisons. Against xtim the median ratio was 0.169 and SDIM won nine of 12.
- **DEM.** Drawing one packed shot from an existing sampler won all 20 first calls against Stim
  and xtim. Including sampler setup reduced that to eight of 20. The model was already available.
- **Memory.** SDIM lost 68 of the 88 packed frame and DEM comparisons below. The
  [memory tables](memory.md) show how much of the peak was already present at import.

Each entry gives **won/level/lost · median ratio**. A ratio of 0.25 means SDIM took a quarter
of the other tool's time or peak memory. Each comparison needs a margin of at least 3% in both
orders to count as won or lost. The ratio combines the two orders by geometric mean. Each
table entry gives the median of those ratios across all its comparisons, including level ones.
Totals give each comparison equal weight. The packed subset counts four steps,
`frame_first`, `frame_sample`, `dem_first` and `dem_sample`.

## What the clocks cover

- **First** starts each measurement in a fresh Python worker. Process launch, version checks and
  building the input precede the timer. Lazy imports can still occur. The host file cache persists.
  **Warm** runs use a process that has already made a call. For 152 of the 174 warm batch-one
  comparisons at least one side uses a mean of individually timed calls. See the
  [five-value subset](five-values.csv) for the stricter repetition rule across the grid.
- The two `_first` steps compile the sampler and draw one packed shot together. The three
  `_sample` steps time sampling. SDIM prepares a Program or a DEM sampler before that timer.
  The first frame or measurement draw can still build its plan. The warm column for a `_first`
  step still includes sampler setup. xtim parses text inside its setup and `_first` timers.
  Adding medians from separate steps would mix measurements from different workers.
- For a default output the grid selects the rival's faster available layout in each order.
  Packed rows compare packed outputs. Measurement samples and noiseless shots can have
  [different RESET columns](wins-sdim_measured.md). Decoding uses the same shot identifiers,
  with bytes for SDIM and packed bits for PyMatching.
- **Peak** is the process high-water mark for resident memory in the first runs. The grid
  resets the counter just before case creation. Memory already resident still counts.
  The grid omits default-to-packed comparisons for memory. A dash in a measurement column
  means there was no eligible comparison.
- The four steps under **Other steps** have no batch field and stay outside both totals. The
  two setup steps include a draw and allow different output layouts. For noiseless tableau shots,
  `one_shot` prepares a fresh circuit per call. `one_shot_again` prepares one circuit or Program
  for reuse. Only warm runs have already called it. An external script that includes interpreter
  launch is a separate workload in the [step tables](by-step.md).

## Totals

| Step | SDIM output | Opponent | First | Warm | Peak |
|---|---|---|---:|---:|---:|
| Batch 1 | — | all | 79/4/91 · 1.3 | 157/4/13 · 0.125 | 34/4/114 · 1.7 |
| Frame and DEM | packed | all | 39/3/46 · 1.26 | 76/2/10 · 0.116 | 18/2/68 · 1.64 |

## Batch 1

| Step | SDIM output | Opponent | First | Warm | Peak |
|---|---|---|---:|---:|---:|
| decode | — | pymatching | 10/0/0 · 0.127 | 10/0/0 · 0.353 | 8/2/0 · 0.901 |
| dem_first | packed | stim | 3/0/7 · 1.53 | 8/0/2 · 0.244 | 0/2/8 · 1.86 |
| dem_first | packed | xtim | 5/0/5 · 1.31 | 10/0/0 · 0.0995 | 3/0/7 · 1.48 |
| dem_sample | default | stim | 10/0/0 · 0.0371 | 10/0/0 · 0.00145 | 0/0/10 · 1.94 |
| dem_sample | default | xtim | 10/0/0 · 0.213 | 10/0/0 · 0.00934 | — |
| dem_sample | packed | stim | 10/0/0 · 0.0379 | 10/0/0 · 0.00128 | 0/0/10 · 1.94 |
| dem_sample | packed | xtim | 10/0/0 · 0.212 | 10/0/0 · 0.00826 | 3/0/7 · 1.46 |
| frame_first | packed | stim | 0/0/12 · 8.53 | 7/0/5 · 0.795 | 0/0/12 · 2.07 |
| frame_first | packed | xtim | 9/2/1 · 0.169 | 12/0/0 · 0.00479 | 6/0/6 · 0.99 |
| frame_sample | default | quickqudits | 4/0/0 · 0.0739 | 4/0/0 · 0.000184 | 4/0/0 · 0.334 |
| frame_sample | default | stim | 0/0/12 · 9.31 | 7/2/3 · 0.527 | 0/0/12 · 2.07 |
| frame_sample | default | xtim | 2/1/9 · 6.49 | 12/0/0 · 0.0686 | — |
| frame_sample | packed | stim | 0/0/12 · 9.12 | 7/2/3 · 0.523 | 0/0/12 · 2.07 |
| frame_sample | packed | xtim | 2/1/9 · 6.64 | 12/0/0 · 0.0668 | 6/0/6 · 0.994 |
| measure_sample | default | quickqudits | 4/0/0 · 0.0128 | 4/0/0 · 8.87e-05 | 4/0/0 · 0.335 |
| measure_sample | default | stim | 0/0/12 · 2 | 12/0/0 · 0.187 | 0/0/12 · 2.07 |
| measure_sample | packed | stim | 0/0/12 · 1.98 | 12/0/0 · 0.178 | 0/0/12 · 2.07 |

## Other steps

| Step | SDIM output | Opponent | First | Warm | Peak |
|---|---|---|---:|---:|---:|
| dem_setup | — | stim | 3/0/7 · 1.55 | 8/0/2 · 0.239 | 0/2/8 · 1.84 |
| dem_setup | — | xtim | 5/0/5 · 1.31 | 10/0/0 · 0.099 | 3/0/7 · 1.46 |
| frame_setup | — | quickqudits | 4/0/0 · 0.0741 | 4/0/0 · 0.00046 | 4/0/0 · 0.335 |
| frame_setup | — | stim | 0/0/12 · 8.51 | 7/0/5 · 0.804 | 0/0/12 · 2.07 |
| frame_setup | — | xtim | 9/1/2 · 0.154 | 12/0/0 · 0.00474 | 6/0/6 · 0.997 |
| one_shot | — | quickqudits | 4/0/0 · 0.000545 | 4/0/0 · 0.00151 | 4/0/0 · 0.353 |
| one_shot | — | stim | 6/2/4 · 0.946 | 11/0/1 · 0.676 | 0/0/12 · 1.94 |
| one_shot_again | — | quickqudits | 4/0/0 · 0.000534 | 4/0/0 · 0.00103 | 4/0/0 · 0.352 |
| one_shot_again | — | stim | 7/1/4 · 0.907 | 12/0/0 · 0.422 | 0/0/12 · 1.94 |

## Reproduce the tables

Run this Python 3 snippet beside [comparisons.csv](comparisons.csv). It reads the order times
and peaks, checks the archived verdicts and ratios, and prints the three tables above.

```python
import csv
import math
import statistics
from collections import Counter, defaultdict

sections = defaultdict(list)
with open("comparisons.csv", encoding="utf-8", newline="") as data:
    for row in csv.DictReader(data):
        step = row["step"]
        if row["batch"] == "1":
            group = "Batch 1"
        elif step in {"frame_setup", "dem_setup", "one_shot", "one_shot_again"} and not row["batch"]:
            group = "Other steps"
        else:
            continue
        a, b = [float(row[f"sdim_{i}"]) / float(row[f"other_{i}"]) for i in (0, 1)]
        verdict = "win" if max(a, b) <= 0.97 else "loss" if min(a, b) >= 1.03 else "tie"
        ratio = math.sqrt(a * b)
        assert row["verdict"] == verdict and math.isclose(float(row["ratio"]), ratio)
        cells = [(group, step, row["output"], row["tool"])]
        if group == "Batch 1":
            cells.append(("Totals", group, "", "all"))
            if step in {"frame_first", "dem_first", "frame_sample", "dem_sample"} and row["output"] == "packed":
                cells.append(("Totals", "Frame and DEM", "packed", "all"))
        for key in cells:
            sections[key, row["mode"]].append((verdict, ratio))


def summary(values):
    if not values:
        return "—"
    counts = Counter(v for v, _ in values)
    score = "/".join(str(counts[k]) for k in ("win", "tie", "loss"))
    return f"{score} · {statistics.median(r for _, r in values):.3g}"


for section in ("Totals", "Batch 1", "Other steps"):
    print(f"## {section}\n")
    print("| Step | SDIM output | Opponent | First | Warm | Peak |")
    print("|---|---|---|---:|---:|---:|")
    for key in sorted({k for k, _ in sections if k[0] == section}):
        _, step, output, tool = key
        measures = [summary(sections[key, mode]) for mode in ("first", "warm", "memory")]
        print("|", " | ".join([step, output or "—", tool, *measures]), "|")
    print()
```
