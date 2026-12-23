# CPU timing grid · 23 December 2026

The tables show what each revision took on an exclusive CPU node. Each group includes the tools in forward and reverse order on the same node. Separate groups can use different nodes of the same type, so changes between revisions need another measurement with the two revisions interleaved.

## Revisions

| Label | Commit |
|---|---|
| Grid | `9ad9dcda2ac8bdd8692ce74cb6ababd5df7cd151` |
| Base | `750c0bfead752161ee872453d38aab1239e8a3a5` |
| Matching | `bdfe4c9d2692a55e6a1a6bdddadd2c7ff8c1edfa` |
| Integrated | `b27a61e3371556af69daf5a9064c52b188c7ae4c` |

## Where the integrated decoder spent more time

In the [one-core decoder group](decode-merged.md), SDIM won 13 of 16 comparisons including setup. Its three losses were 64-shot batches at distances 5, 11 and 21 in the lower-noise circuits. On the rotated distance-21 circuit, SDIM took 58.02 / 58.23 µs per shot at 64 shots, compared with 41.05 / 40.74 for PyMatching. At 65,536 shots those values were 15.39 / 15.12 for SDIM and 41.38 / 41.55 for PyMatching.

Batch order also matters. For the rotated distance-5 circuit at 1,024 shots, SDIM took 0.084 / 0.084 µs per shot in that group, after the 64-shot cell. In the [thread sweep](sweep-merged.md), where 1,024 shots came first, it took 0.393 / 0.452 µs per shot on one core. The two groups used the same integrated revision.

## Reading the tables

Each line of timings gives the result in the order with SDIM first and then the order with SDIM last. Times are microseconds per shot or per call as labeled. Smaller is faster.

- The warm grid discards a first call and uses a second to set the calls per sample. The table shows the median of five timed samples. A first call over 30 seconds stands alone. A one-shot step with no separate preparation instead reports the mean of 20,000 individual calls after one warm-up. Where the median of those calls changes a verdict, the group lists that separately.
- A worker can reuse models or a decoder across batch sizes within one tool, circuit, thread count and order. Earlier calls can pay setup costs for later ones. An isolated first call or an application that constructs a decoder for each batch can behave differently.
- The grid counts a win or loss when SDIM takes at least 3% less or more time, respectively, in both orders. Other complete pairs tie. Comparisons use unrounded times. For unpacked automatic output the comparison takes the faster of the other tool’s unpacked and packed forms in each order. Packed output compares only with packed output. SDIM’s explicit int64 output is separate. The grid label `default` for sampling means automatic dtype selection. The public sampling API defaults to int64. One packed timing can enter both a packed and an unpacked comparison.
- The adapters build the same circuit specification. SDIM samples its own detector model, and PyMatching uses a graph decomposed by Stim and packed inputs sampled by Stim. The adapters use the same seed setting and can draw different syndromes. Setup and sampling are outside the decode timer. These timings do not establish equivalent predictions or logical error rates.
- Each record is one requested operation for one tool in one order. Totals include unsupported and size-limited operations, which have no measured times. Some groups repeat a workload or change the preceding batch sizes. Summing group verdicts would weight those workloads multiple times.

## Hardware and software

Linux x86-64 on two AMD EPYC 7763 processors, 64 physical cores each, with AVX2 and without AVX-512. The outer affinity mask selected 64 distinct physical cores with one hardware thread each. Workers selected the last 1, 4, 16 or 64 processors in that mask. Thread counts bound available CPUs. A tool may use fewer.

Python 3.12.15, NumPy 2.5.5, GNU C++ 13.2.1. SDIM used the native release build. The other tools came from Linux wheels.

| Tool | SIMD evidence |
|---|---|
| SDIM | The runtime reported AVX2. Scalar and SSE2 implementations were also present. |
| Stim 1.16.0 | The loaded module was `_stim_sse2`. |
| PyMatching 2.4.0 | The compiled extension contained XMM instructions. Its disassembly showed no YMM or ZMM register use. There was no runtime ISA report. |
| xtim 4.4.0, engine 19 | The extension contained AVX2 integer instructions with YMM operands and no ZMM register use. Runtime dispatch for individual calls was unreported. |

An instruction present in a wheel need not run in every measured operation.

## Reproduction

Use the grid revision above. Build the selected SDIM checkout with the native extension required using GNU C++ and Ninja. Keep the matching Shepherd Python sources with that checkout. Set the grid’s three tool interpreter variables to a Python environment containing the versions listed above. Set `SDIM_TREE` to that built checkout and `CPU_LIST` to 64 logical processors on separate physical cores. Use a new output file for each group. From the grid directory, add the arguments at the top of the chosen table to the following command.

```sh
taskset -c "$CPU_LIST" python run.py --sdim-repo "$SDIM_TREE" --out "$OUTPUT" --timeout 100 --mode warm --orders 2 --repeats 5 --one-shot-calls 20000 --seed 12345 --max-gb 2
```

Set `GRID_PYTHON_STIM`, `GRID_PYTHON_PYMATCHING` and `GRID_PYTHON_XTIM` to the chosen interpreter. The grid sets thread limits per worker. The output limit is the grid’s estimate of array size and does not limit process memory. To reproduce the comparisons, run `python wins.py "$OUTPUT"` on each result.

## Groups

There are 8,492 records across 12 groups, including 5,380 timings, 3,096 unsupported operations and 16 outputs above the 2 GB limit. The last four columns count comparisons with a timed competitor. The group pages break these down by competitor and allowed core count.

| Group | Revision | Timed | Unsupported | Too large | Faster | Tie | Slower | No SDIM time |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| [pinned-merged](pinned-merged.md) | Integrated | 338 | 204 | 0 | 46 | 0 | 53 | 0 |
| [pinned](pinned.md) | Base | 338 | 204 | 0 | 43 | 0 | 56 | 0 |
| [decode-merged](decode-merged.md) | Integrated | 64 | 0 | 0 | 13 | 0 | 3 | 0 |
| [decode-base](decode-base.md) | Base | 64 | 0 | 0 | 13 | 0 | 3 | 0 |
| [decode-matching](decode-matching.md) | Matching | 64 | 0 | 0 | 13 | 0 | 3 | 0 |
| [sweep-merged](sweep-merged.md) | Integrated | 416 | 288 | 0 | 97 | 1 | 54 | 0 |
| [sweep-base](sweep-base.md) | Base | 416 | 288 | 0 | 97 | 1 | 54 | 0 |
| [decoder-sweep](decoder-sweep.md) | Matching | 96 | 0 | 0 | 20 | 0 | 4 | 0 |
| [larger-merged](larger-merged.md) | Integrated | 440 | 240 | 8 | 105 | 2 | 37 | 0 |
| [larger-base](larger-base.md) | Base | 440 | 240 | 8 | 102 | 2 | 40 | 0 |
| [quick-sweep-merged](quick-sweep-merged.md) | Integrated | 1,352 | 816 | 0 | 194 | 0 | 202 | 0 |
| [quick-sweep](quick-sweep.md) | Base | 1,352 | 816 | 0 | 182 | 0 | 214 | 0 |
