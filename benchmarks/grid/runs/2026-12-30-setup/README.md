# First frame setup and native import costs

Moving version checks to separate processes and loading a smaller circuit converter **reduced mean live memory by 2.80 MiB** on one packed frame shot. The earlier 6.59 MiB estimate added the costs of version discovery and runner creation. Some of those imports are still needed later. The simulator binary, inputs and outputs stayed the same.

This [setup study](setup/README.md) uses 360 fresh SDIM workers. The [loader study](loader/README.md) combines 12 earlier SDIM and Stim pairs with 38 fresh SDIM imports. Each study includes its inputs for replay, a standard-library verifier and checksums.

## Where the memory goes

| Question | Observation | Interpretation |
| --- | --- | --- |
| What changed after moving version checks? | Live memory went from 44.669 to 41.957 MiB. All 12 pairs used less. | The sampling worker avoided some imports. Other imports moved into setup. |
| How much did the smaller converter save on top of that? | Live memory fell another 0.088 MiB to 41.869 MiB. Ten of 12 pairs used less. | The standalone converter had a small, variable effect once the version probe was separate. |
| Why does setup look larger? | The revised worker started setup 10.808 MiB lower. Importing `Program` then added 10.308 MiB, including 6.031 MiB of native file pages. | Charging the time and memory when first needed exposes work previously done by the version check. |
| What used the original setup allocation? | The `Program` import added 2.471 MiB in the split control. Constructing an instance retained 672 traced bytes on average. | The largest import contributions included `sdim.program`, `_frame_forward`, `_measurement_records`, `tableau_runner` and `dem_fast`. |
| Why was loading the extension 1.873 MiB higher than Stim? | SDIM accounted for 2.687 MiB more file-backed extension pages, offset by 0.786 MiB less anonymous memory and 0.027 MiB less interpreter memory. | In the new SDIM-only probe, a median 5.553 MiB of resident file pages overlapped the code section after module execution. Nearby pages can be loaded together. |

The setup rows are means for four fresh workers at each of rotated distances 3, 5 and 11. The [earlier matched comparison](../2026-12-30-compiled-memory/README.md) used separate workers and the old benchmark preparation. Its 44.74 MiB SDIM result and 31.48 MiB Stim result are the reference for the **loader** difference. A new paired run is needed to compare the revised preparation across tools. Live memory is resident memory with results held. Peak memory is a different measure.

## Reproduce the checks

The CPU was an AMD EPYC 7763 with two 64-core sockets and 256 logical CPUs. Each worker used a single hardware thread. The host supports SSE2, SSE4.2, AVX, AVX2 and BMI2. SDIM selected AVX2. Stim 1.16.0 used SSE2 in the matched sample. The software was Linux x86-64, CPython 3.12.15 and NumPy 2.5.5, with precompiled Python bytecode.

| Source | Revision |
| --- | --- |
| SDIM | `3def83e362389202f3b4f41a23c0149e8bb8426f` |
| SDIM tree | `f95619ee1125b01d49c772c0e88c15ad84f1354a` |
| Comparison grid | `3183f292114a6513f854a1379b9302ac9192cd43` |
| Revised grid patch, SHA-256 | `a8e85615874490a94e28020e922e1435651150171916b09915664eaef63b712f` |

From this directory, run the following commands to check the archived numbers.

```sh
sha256sum -c SHA256SUMS
(cd setup && python3.11 -IB verify.py)
(cd loader && python3.11 -IB verify.py)
```

To inspect the benchmark change, point `GRID_CHECKOUT` to a clean checkout of the comparison grid revision. [isolate.py](isolate.py) reads those sources and prints the measured patch. It verifies the original source inventory, the revised inventory and the patch digest. The following commands check whether it applies without changing that checkout.

```sh
python3.11 -IB isolate.py "$GRID_CHECKOUT" > isolated.patch
git -C "$GRID_CHECKOUT" apply --check < isolated.patch
```

The grid driver requests version records using each tool's interpreter and passes those records to its workers. Standalone workers still accept jobs without a version record for compatibility. Use the grid driver when repeating the isolated measurement.
