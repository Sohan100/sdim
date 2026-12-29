# Memory maps during native import and case setup

Run `python3 check_maps.py` beside the two CSV files. It checks their digests, coverage, event labels, page counts and component sums. It also prints the medians below. It uses the Python standard library.

Each revision has 12 independent workers covering the distance 3 and 11 rotated circuits, frame and measurement sampling, and three repetitions. The grid used one thread pinned to one CPU, seed 12345, one shot and packed output. A parent read its own paused child's Linux smaps counters at each boundary. The import worker ran unchanged in these repeat measurements. Its separate self-observation controls are excluded. The measurements end before sampling.

* `native` spans the end of lazy SDIM import through loading the backend and confirming native dispatch.
* `setup` starts after building the benchmark circuit representation, constructing the runner, garbage collection and peak reset. It ends after the grid method creates the case, including the SDIM circuit and program. The worker has yet to call the sampler.

| Revision | Step | Anonymous | Heap | Unnamed | Small extension | RSS |
|---|---|---:|---:|---:|---:|---:|
| 7cc27865 | Native | 10,686 | 6,332 | 4,334 | 20 | 16,724 |
| 7cc27865 | Setup | 13,972 | 10,670 | 3,302 | 0 | 14,158 |
| 3def83e3 | Native | 10,738 | 6,368 | 4,350 | 20 | 16,932 |
| 3def83e3 | Setup | 15,944 | 11,454 | 4,384 | 0 | 16,126 |

Each number is the median of 12 within-worker changes in KiB. Component medians can sum to a different value than the median total. Anonymous pages count toward RSS. The heap, unnamed and small extension columns account for the net change in anonymous pages in each worker. Other mapped regions can acquire additional file-backed resident pages.

## Reading the data

`maps.csv` pairs the two snapshots of every virtual mapping whose **Size exceeds 64 KiB** at either endpoint. Mappings enter the table even if resident size is zero. Each pair has a revision, circuit, step, zero-based repetition, phase and local region number. Region numbers follow the published labels and counters and have no meaning across phases. The unit for each counter is KiB. A new mapping has zero before counters.

A match requires overlapping virtual ranges, the same backing, permissions and file offset. Every large mapping present before these transitions had one such successor. There were 76 newly observed large mappings, 72 that grew, 226 with counter changes only and 1,319 with unchanged range and published counters. A pair of snapshots can miss transient activity, unmapping and reuse between markers.

`map-totals.csv` reports all maps at each endpoint. Columns prefixed `small_` contain the subset at or below 64 KiB. The extension subtotal is included in that subset. Adding the individual large mappings to the small subtotal recovers each all-map counter. RSS is the sum of private and shared clean and dirty pages. Sharing classifications can change with activity in other processes.

The backing labels identify a mapped file family, the process heap, stack or an unnamed region. The caller field is unassigned throughout because smaps records no calling stack. A named file can contain anonymous pages after a private write. An unnamed mapping can combine multiple allocations and part of a zero-filled image segment. Individual mappings cannot be joined to callers recorded in other processes. No addresses, paths, file offsets or process identifiers are included.
