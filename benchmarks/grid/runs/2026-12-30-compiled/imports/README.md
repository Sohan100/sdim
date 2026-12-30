# Import memory and bytecode controls

Run `python3 -IB replay.py` here with Python 3.9 or later. It checks the input digests, reconstructs the probe order and compares both CSVs byte for byte. Use `--output new-directory` to regenerate the CSVs separately. The replay uses only the standard library and runs no simulator.

## Matched imports

The primary pair compares matched stock and precompiled environments. The postflight probes ran after the full first-call grid under its allocator and address-space limits. Each run measured six import choices, two scopes and 12 rotations, using one fresh process per observation. All three used Python 3.12.15 and SDIM tree `f95619ee1125`. The same 144 stock observations anchor both comparisons.

| SDIM median in KiB | Stock | Precompiled | Grid postflight |
| --- | ---: | ---: | ---: |
| Direct, after import | 9,092 | 8,558 | 8,564 |
| Direct, added by import | 252 | 80 | 80 |
| NumPy first, baseline | 29,716 | 23,968 | 23,944 |
| NumPy first, after import | 29,740 | 24,062 | 24,038 |
| NumPy first, added by import | 24 | 94 | 92 |

Post-import RSS fell in all 144 pairs in each comparison across all tools. In the NumPy-first case, the lower baseline explains SDIM's smaller total despite a larger import increment. Direct SDIM imports left NumPy and the native extension unloaded. The direct SDIM high-water counter stayed at 6,144 KiB in all three sets of medians.

In `comparison.csv`, baseline and after are Linux smaps_rollup RSS snapshots. Added is their difference in each process. The coarser VmHWM high-water counter is reported separately as hwm. The paired delta is the median of probe minus stock at matching rotation, position, tool and scope. Lower, equal and higher count signed changes. These data measure import memory only.

## Loader checks

Four environments gained 15,811 timestamp-valid bytecode files. Stim and PyMatching shared one environment. The two compiled runs produced identical inventories and loader reports, stored once. In `loaders.csv`, 13 separate verbose controls cover eight adapters. Eleven recorded peaks. Two script controls also trace their child processes. The 15 traces show 3,946 relevant bytecode matches and zero recorded misses. Counts include repeated loads across processes and exclude other paths and 215 native extension observations. The sample covers selected calls. No stock loader trace was collected.

`inputs/provenance.csv` records the SDIM tree and SHA-256 digests of the named archive files. The JSONL probes and JSON reports are included verbatim. Other digests document shared build inputs. Full build artifacts and verbose logs are outside this replay.
