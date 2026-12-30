# Live memory after separating version checks

With NumPy loaded first and loader intervals recorded for **one packed frame shot**, SDIM used **42.036 MiB** with the result live and Stim used **31.534 MiB**. Across the same 12 pairs the gap fell from 13.260 MiB in the [earlier study](../2026-12-30-compiled-memory/README.md) to **10.502 MiB**. With ordinary imports the revised gap was 10.468 MiB. For matched measurement records the corresponding differences were 11.397 and 11.661 MiB.

The benchmark now obtains tool versions in separate processes and imports the circuit converter from a smaller module. The simulator revision was identical in both runs. For packed frames, the SDIM reading fell by 2.704 MiB while the Stim reading rose by 0.054 MiB. Together those changes narrow the gap by 2.758 MiB. The [separate setup study](../2026-12-30-setup/README.md) isolates the two changes and identifies the modules and mapped pages behind setup and loading.

## One packed shot at distances 3, 5 and 11

Each entry averages four fresh workers per tool at each distance. All sizes are MiB. The gap is SDIM minus Stim. The last column is the revised gap minus the earlier gap, calculated before rounding.

| Returned data | Preparation | Earlier gap | SDIM | Stim | Revised gap | Change |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Detectors and observables | Ordinary | 13.239 | 41.883 | 31.415 | 10.468 | −2.770 |
| Detectors and observables | NumPy first | 13.264 | 41.906 | 31.519 | 10.388 | −2.876 |
| Detectors and observables | NumPy first, loader intervals | 13.260 | 42.036 | 31.534 | 10.502 | −2.758 |
| Measurements only | Ordinary | 14.170 | 43.062 | 31.401 | 11.661 | −2.509 |
| Measurements only | NumPy first | 14.312 | 43.093 | 31.689 | 11.405 | −2.907 |
| Measurements only | NumPy first, loader intervals | 14.296 | 43.139 | 31.742 | 11.397 | −2.898 |

Every one of these 72 matched gaps narrowed. The 12 frame pairs with loader intervals include 7.217 MiB more memory on the SDIM side before setup, another 2.402 MiB during setup and 0.883 MiB during execution. Checking supplied metadata now adds zero at the displayed precision. Runner creation still adds an extra 3.504 MiB. See the [per-circuit breakdown](one-shot.md).

Classifying the same live pages by mapping gives a second view. With loader intervals, the frame gap includes 4.394 MiB of anonymous pages, 3.448 MiB of file-backed simulator pages and 1.937 MiB of file-backed NumPy pages. The remaining 0.723 MiB covers the interpreter, support libraries and other mappings. The simulator file difference changed by only −0.023 MiB between runs. The timing of an import and the files behind resident pages answer different questions. Adding the two breakdowns would count some pages twice.

Ordinary imports move work across the measurement boundary. On the frame panel, SDIM's ordinary setup grew from 2.708 to 10.405 MiB and Stim's from 0.347 to 6.842 MiB. Stim's first execution grew from 0.158 to 10.165 MiB. These figures measure resident growth in each interval. They do not measure time. With ordinary imports the SDIM frame adapter and Stim both defer native loading past reset. The adapter returning matched SDIM measurements already has native pages at reset.

## How the comparison works

- The [preparation script](../2026-12-30-setup/isolate.py) applies to grid `3183f292114a6513f854a1379b9302ac9192cd43`. The measured grid patch has SHA-256 `a8e85615874490a94e28020e922e1435651150171916b09915664eaef63b712f`. Both runs used SDIM `3def83e362389202f3b4f41a23c0149e8bb8426f`, tree `f95619ee1125b01d49c772c0e88c15ad84f1354a`, CPython 3.12.15, NumPy 2.5.5 and Stim 1.16.0.
- The host used two 64-core AMD EPYC 7763 CPUs with 256 logical CPUs and SSE2, SSE4.2, AVX, AVX2 and BMI2. Each fresh process used one pinned hardware thread. SDIM used AVX2 and Stim used SSE2. Each repetition ran the tools sequentially on one core. Across four repetitions the tool order and preparation order were balanced. We checked 15,812 compiled entries before and after the run, followed by 13 separate import checks across all eight adapters.
- The schedule has 368 panels across seven inputs, two layouts and batches from 1 to 1,048,576 where supported. In each run 920 workers used ordinary imports (`original`), 920 loaded NumPy first and recorded loader intervals (`split`), and 360 loaded NumPy first without loader instrumentation (`plain`). The last control covers the three principal inputs through 1,024 shots. The median split minus plain live difference was −2 KiB for SDIM, +32 KiB for measurements-only SDIM and +22 KiB for Stim. Individual differences varied.
- A parent summed resident pages in Linux `smaps` while each child waited at each boundary. The worker reading includes the interpreter, adapter stub and supplied version data. In the split condition the extension column sums disjoint `create_module` and `exec_module` intervals for SDIM's extension or Stim's architecture helper and SSE2 extension. The package column is the remaining growth from NumPy through native selection. The next intervals check metadata, build the input, create the runner, collect garbage and reset the high-water mark. Setup creates the callable. Call ends with its first result still live. Signed interval changes plus initial memory sum to the live reading.
- The grid also records the child's `VmRSS` at reset and `VmHWM` after the first execution. These coarser counters can lag live resident pages. The live `smaps` total exceeded this peak in 2,152 of 2,200 workers. Parent and child agreed on the reset RSS and the post-call high-water counter in every worker. A live measurement cannot recover all transient allocations.
- Frames return separate detector and observable arrays. Measurements return one array. Packing rounds each array up to bytes per shot. The `sdim_measured` adapter matches Stim's measurement columns. Standard SDIM measurement output also includes reset records. We keep all 440 additional-column pairs separate from the 880 pairs with matching columns. Checks covered array shapes, types and sizes. This experiment retained no sample values and provides no test of numerical equivalence.

## Replay and data

Run `python3 -IB verify.py` from this directory with Python 3.11 or later and the [archived endpoints](../2026-12-30-compiled-memory/endpoints.csv) in the neighboring directory. The standard-library replay verifies the archived input digest, generated schedule, page and mapping totals, result widths and byte counts, summaries and [file digests](SHA256SUMS).

| File | Contents |
| --- | --- |
| [Endpoints](endpoints.csv) | 2,200 worker readings in KiB, except the byte estimate and actual returned bytes. Loader entry and return readings are blank outside the split condition. |
| [Pairs](pairs.csv) | 1,320 paired readings, column policies and signed gaps for all three preparations. |
| [Changes](changes.csv) | Revised minus archived values for each worker key. |
| [One-shot comparison](summary.csv) | 180 means for both layouts, all three preparations and both measurement policies as well as frames. |
| [Stages](stages.csv) | Means for 230 combinations of input, operation, batch, layout and adapter with loader intervals. |
| [Differences](differences.csv) | Means and medians of paired differences for 138 comparisons with loader intervals. |
| [Controls](controls.csv) | Differences between the instrumented workers and each control group. |
